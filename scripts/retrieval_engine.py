"""Local hybrid retrieval engine (FastEmbed ONNX + Okapi BM25 + RRF + optional reranker).

Runs fully on CPU inside Cloud Run with zero external API keys or billing quotas.
- Dense embeddings: FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) when installed,
  with automatic graceful fallback to L2-normalized 384-dim hashed n-gram vectors
  so the service never crashes if `fastembed` is not yet in the container image.
- Lexical matching: Built-in pure-Python Okapi BM25 preserving exact IDs, dates,
  file numbers, and technical tokens.
- Fusion: Reciprocal Rank Fusion (RRF, k=60) combining dense + BM25 rankings,
  with optional lightweight FastEmbed cross-encoder reranking.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_EMBED_MODEL = os.environ.get("RETRIEVAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_RERANK_MODEL = os.environ.get("RETRIEVAL_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
FALLBACK_DIM = 384
MAX_BATCH_TEXTS = 128
MAX_TEXT_CHARS = 8000

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "of", "to",
    "in", "on", "at", "by", "an", "is", "it", "or", "be", "as", "are", "was",
    "were", "been", "has", "have", "had", "not", "but", "if", "so",
})

_MODEL_LOCK = threading.Lock()
# Avoid hammering disk/network on every request if ONNX model initialization fails.
_INIT_RETRY_COOLDOWN_SEC = 300.0
_EMBEDDER: Any = None
_EMBEDDER_LAST_FAIL_TS: float = 0.0
_EMBEDDER_ERROR: Optional[str] = None

_RERANKER: Any = None
_RERANKER_LAST_FAIL_TS: float = 0.0
_RERANKER_ERROR: Optional[str] = None


def _has_fastembed() -> bool:
    """Return `True` if `fastembed` is importable in the current environment."""
    try:
        import fastembed  # noqa: F401
        return True
    except Exception:
        return False


def _get_cache_dir() -> str:
    """Return the configured FastEmbed ONNX cache directory (baked in Docker image)."""
    return os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")


def _get_embedder():
    """Lazily initialize the singleton FastEmbed `TextEmbedding` model with retry cooldown.

    Uses double-checked locking around `_MODEL_LOCK` and records failure
    timestamps so callers fall back to hashed vectors for `_INIT_RETRY_COOLDOWN_SEC`
    instead of stalling every request.

    Returns:
        Loaded `TextEmbedding` instance, or `None` if unavailable/in cooldown.
    """
    global _EMBEDDER, _EMBEDDER_LAST_FAIL_TS, _EMBEDDER_ERROR
    if _EMBEDDER is not None:
        return _EMBEDDER
    now = time.monotonic()
    if _EMBEDDER_LAST_FAIL_TS > 0.0 and (now - _EMBEDDER_LAST_FAIL_TS) < _INIT_RETRY_COOLDOWN_SEC:
        return None
    with _MODEL_LOCK:
        if _EMBEDDER is not None:
            return _EMBEDDER
        now = time.monotonic()
        if _EMBEDDER_LAST_FAIL_TS > 0.0 and (now - _EMBEDDER_LAST_FAIL_TS) < _INIT_RETRY_COOLDOWN_SEC:
            return None
        try:
            from fastembed import TextEmbedding

            _EMBEDDER = TextEmbedding(model_name=DEFAULT_EMBED_MODEL, cache_dir=_get_cache_dir())
            _EMBEDDER_ERROR = None
            _EMBEDDER_LAST_FAIL_TS = 0.0
        except Exception as exc:
            _EMBEDDER = None
            _EMBEDDER_ERROR = str(exc)[:200]
            _EMBEDDER_LAST_FAIL_TS = time.monotonic()
    return _EMBEDDER


def _get_reranker():
    """Lazily initialize the singleton FastEmbed `TextCrossEncoder` with retry cooldown.

    Returns:
        Loaded `TextCrossEncoder` instance, or `None` if unavailable/in cooldown.
    """
    global _RERANKER, _RERANKER_LAST_FAIL_TS, _RERANKER_ERROR
    if _RERANKER is not None:
        return _RERANKER
    now = time.monotonic()
    if _RERANKER_LAST_FAIL_TS > 0.0 and (now - _RERANKER_LAST_FAIL_TS) < _INIT_RETRY_COOLDOWN_SEC:
        return None
    with _MODEL_LOCK:
        if _RERANKER is not None:
            return _RERANKER
        now = time.monotonic()
        if _RERANKER_LAST_FAIL_TS > 0.0 and (now - _RERANKER_LAST_FAIL_TS) < _INIT_RETRY_COOLDOWN_SEC:
            return None
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _RERANKER = TextCrossEncoder(model_name=DEFAULT_RERANK_MODEL, cache_dir=_get_cache_dir())
            _RERANKER_ERROR = None
            _RERANKER_LAST_FAIL_TS = 0.0
        except Exception as exc:
            _RERANKER = None
            _RERANKER_ERROR = str(exc)[:200]
            _RERANKER_LAST_FAIL_TS = time.monotonic()
    return _RERANKER


def get_retrieval_capabilities() -> Dict[str, Any]:
    """Report FastEmbed availability, cache status, and active model slugs for `/api/health`."""
    fe_installed = _has_fastembed()
    cache_dir = _get_cache_dir()
    cache_populated = False
    try:
        cache_populated = os.path.isdir(cache_dir) and any(os.scandir(cache_dir))
    except Exception:
        cache_populated = False
    return {
        "fastembed": fe_installed,
        "cache_dir": cache_dir,
        "cache_populated": cache_populated,
        "embedder_loaded": _EMBEDDER is not None,
        "embedder_error": _EMBEDDER_ERROR,
        "reranker_loaded": _RERANKER is not None,
        "reranker_error": _RERANKER_ERROR,
        "embed_model": DEFAULT_EMBED_MODEL if fe_installed else "numpy-hash-384-fallback",
        "rerank_model": DEFAULT_RERANK_MODEL if fe_installed else None,
        "bm25": True,
        "fusion": "rrf",
        "dim": FALLBACK_DIM,
        "endpoints": [
            "POST /api/retrieval/embed",
            "POST /api/retrieval/search",
        ],
    }


def _tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric/dotted/hyphenated tokens, dropping stop words."""
    tokens = _TOKEN_RE.findall(str(text or "").lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOP_WORDS]


def _hash_embed_one(text: str, dim: int = FALLBACK_DIM) -> List[float]:
    """Compute a deterministic L2-normalized signed-hash fallback vector via BLAKE2b.

    Uses the same 384-dim shape as `BAAI/bge-small-en-v1.5` so downstream
    cosine-similarity storage stays dimensionally compatible even without ONNX.

    Args:
        text: Input string (clamped to `MAX_TEXT_CHARS`).
        dim: Output vector dimension (default 384).

    Returns:
        List of `dim` floats rounded to 5 decimal places.
    """
    vec = np.zeros(dim, dtype=np.float32)
    clean = str(text or "").lower()[:MAX_TEXT_CHARS]
    tokens = _tokenize(clean)
    if not tokens:
        return vec.tolist()

    # Combine whole tokens (higher weight) and char 3-grams (morphological tolerance)
    features: List[Tuple[str, float]] = []
    for tok in tokens:
        features.append(("w:" + tok, 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(("c:" + tok[i : i + 3], 0.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return [round(float(x), 5) for x in vec]


def _encode_texts(texts: List[str]) -> Tuple[List[List[float]], str, str]:
    """Encode a list of strings via FastEmbed, falling back to `_hash_embed_one`.

    Returns:
        Tuple `(vectors, engine_name, model_name)`.
    """
    global _EMBEDDER_ERROR
    clean_texts = [str(t or "")[:MAX_TEXT_CHARS] for t in texts]
    embedder = _get_embedder()
    if embedder is not None:
        try:
            raw_vecs = list(embedder.embed(clean_texts))
            out = [[round(float(x), 5) for x in np.asarray(v, dtype=np.float32)] for v in raw_vecs]
            return out, "fastembed", DEFAULT_EMBED_MODEL
        except Exception as exc:
            _EMBEDDER_ERROR = str(exc)[:200]
    out = [_hash_embed_one(t) for t in clean_texts]
    return out, "numpy_hash_fallback", "numpy-hash-384-fallback"


def embed_texts(body: Dict[str, Any]) -> Dict[str, Any]:
    """Handle `POST /api/retrieval/embed` for single `text` or batch `texts` (<= 128).

    Args:
        body: Request JSON containing either `text` (str) or `texts` (list[str]).

    Returns:
        Response dictionary with `ok`, `engine`, `model`, `dim`, and
        `embedding` (single) or `embeddings` + `count` (batch).
    """
    if not isinstance(body, dict):
        return {"ok": False, "error": "JSON object body is required."}

    if isinstance(body.get("texts"), list):
        texts = [str(t or "") for t in body["texts"]]
        if not texts:
            return {"ok": False, "error": "texts must be a non-empty list."}
        if len(texts) > MAX_BATCH_TEXTS:
            return {"ok": False, "error": f"Maximum {MAX_BATCH_TEXTS} texts per batch."}
        vectors, engine, model = _encode_texts(texts)
        dim = len(vectors[0]) if vectors else FALLBACK_DIM
        return {
            "ok": True,
            "engine": engine,
            "model": model,
            "dim": dim,
            "count": len(vectors),
            "embeddings": vectors,
        }

    text = body.get("text")
    if text is None or not str(text).strip():
        return {"ok": False, "error": "text or texts is required."}

    vectors, engine, model = _encode_texts([str(text)])
    vec = vectors[0]
    return {
        "ok": True,
        "engine": engine,
        "model": model,
        "dim": len(vec),
        "embedding": vec,
    }


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two equal-length 1-D arrays, or `0.0` on mismatch/zero."""
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _bm25_scores(query_tokens: List[str], docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> List[float]:
    """Compute Okapi BM25 relevance scores for `query_tokens` across tokenized documents."""
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_lens = [len(d) for d in docs_tokens]
    avgdl = (sum(doc_lens) / n_docs) if n_docs else 1.0
    if avgdl == 0.0:
        return [0.0] * n_docs

    df: Counter = Counter()
    tfs: List[Counter] = []
    for toks in docs_tokens:
        c = Counter(toks)
        tfs.append(c)
        for term in c.keys():
            df[term] += 1

    unique_q = list(dict.fromkeys(query_tokens))
    scores: List[float] = []
    for idx, tf in enumerate(tfs):
        dl = doc_lens[idx]
        s = 0.0
        for q in unique_q:
            freq = tf.get(q, 0)
            if freq == 0:
                continue
            n_q = df.get(q, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            s += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(s)
    return scores


def hybrid_search(body: Dict[str, Any]) -> Dict[str, Any]:
    """Handle `POST /api/retrieval/search` (Dense + Okapi BM25 + RRF + optional rerank).

    Fuses pre-computed item embeddings (when dimensionally compatible with the
    query vector) and BM25 lexical scores via Reciprocal Rank Fusion (`k=60`),
    adds a small exact-substring bonus, and optionally reranks the top candidate
    pool with a FastEmbed cross-encoder normalized through a clamped sigmoid.

    Args:
        body: Request JSON with `query`, `items`, and optional `topK`,
            `minScore`, and `rerank` flags.

    Returns:
        Response dictionary with `ok`, `mode`, `engine`, `model`, `reranked`,
        `count`, and ranked `matches`.
    """
    if not isinstance(body, dict):
        return {"ok": False, "error": "JSON object body is required."}

    query = str(body.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "query is required."}

    items = body.get("items")
    if not isinstance(items, list):
        return {"ok": False, "error": "items (list) is required."}

    top_k = max(1, min(int(body.get("topK", 5)), 50))
    min_score = float(body.get("minScore", 0.0))
    use_rerank = bool(body.get("rerank", False))
    rrf_k = 60.0

    if not items:
        return {
            "ok": True,
            "mode": "hybrid_bm25_rrf",
            "query": query,
            "count": 0,
            "matches": [],
        }

    q_vecs, engine, model = _encode_texts([query])
    q_vec = np.asarray(q_vecs[0], dtype=np.float32)

    q_tokens = _tokenize(query)
    docs_tokens: List[List[str]] = []
    dense_scores: List[float] = []
    valid_dense_count = 0

    for item in items:
        rec = item.get("record") or {}
        title = str(item.get("title") or rec.get("Topic Title") or rec.get("Title") or "").strip()
        source_text = str(item.get("sourceText") or "")
        # Boost title tokens slightly by repeating title once in lexical representation
        docs_tokens.append(_tokenize(f"{title} {title} {source_text}"))

        emb = item.get("embedding")
        if isinstance(emb, list) and len(emb) == q_vec.size:
            d_score = _cosine_similarity(q_vec, np.asarray(emb, dtype=np.float32))
            valid_dense_count += 1
        else:
            d_score = 0.0
        dense_scores.append(d_score)

    bm25 = _bm25_scores(q_tokens, docs_tokens)

    # Compute 1-based ranks for RRF
    dense_order = sorted(range(len(items)), key=lambda i: dense_scores[i], reverse=True)
    bm25_order = sorted(range(len(items)), key=lambda i: bm25[i], reverse=True)

    dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

    max_bm25 = max(bm25) if bm25 else 0.0
    q_lower = query.lower()

    candidates: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        rec = item.get("record") or {}
        title = str(item.get("title") or rec.get("Topic Title") or rec.get("Title") or "").strip()
        source_text = str(item.get("sourceText") or "")

        d_score = max(0.0, dense_scores[idx])
        b_score = bm25[idx]
        b_norm = (b_score / max_bm25) if max_bm25 > 0.0 else 0.0

        rrf = 0.0
        if valid_dense_count > 0 and d_score > 0.0:
            rrf += 1.0 / (rrf_k + dense_rank[idx])
        if b_score > 0.0:
            rrf += 1.0 / (rrf_k + bm25_rank[idx])

        # Normalize combined score into [0, 1] for compatibility with minScore thresholds
        max_possible_rrf = (2.0 / (rrf_k + 1.0)) if valid_dense_count > 0 else (1.0 / (rrf_k + 1.0))
        rrf_norm = min(1.0, rrf / max_possible_rrf) if max_possible_rrf > 0 else 0.0
        phrase_bonus = 0.05 if (len(q_lower) >= 4 and q_lower in source_text.lower()) else 0.0

        if valid_dense_count > 0:
            combined = min(0.9999, 0.50 * rrf_norm + 0.30 * d_score + 0.20 * b_norm + phrase_bonus)
        else:
            combined = min(0.9999, 0.65 * b_norm + 0.35 * rrf_norm + phrase_bonus)

        candidates.append({
            "score": round(float(combined), 4),
            "denseScore": round(float(d_score), 4),
            "bm25Score": round(float(b_score), 4),
            "rrfScore": round(float(rrf), 5),
            "rowIndex": item.get("rowIndex"),
            "title": title,
            "summary": source_text[:400],
            "record": rec,
            "_fullText": source_text[:1500],
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)

    global _RERANKER_ERROR
    reranked = False
    if use_rerank and len(candidates) > 1:
        reranker = _get_reranker()
        if reranker is not None:
            try:
                pool = candidates[: max(top_k * 3, 15)]
                docs_for_rr = [c["_fullText"] for c in pool]
                rr_scores = list(reranker.rerank(query, docs_for_rr))
                for c, s in zip(pool, rr_scores):
                    c["rerankScore"] = round(float(s), 4)
                    # Sigmoid normalize cross-encoder logit into (0, 1)
                    c["score"] = round(float(1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, float(s)))))), 4)
                pool.sort(key=lambda c: c["score"], reverse=True)
                candidates = pool
                reranked = True
            except Exception as exc:
                _RERANKER_ERROR = str(exc)[:200]

    matches = []
    for c in candidates:
        if c["score"] < min_score:
            continue
        c.pop("_fullText", None)
        matches.append(c)
        if len(matches) >= top_k:
            break

    mode = (
        f"hybrid_{engine}_bm25_rerank"
        if reranked
        else (f"hybrid_{engine}_bm25" if valid_dense_count > 0 else "bm25_only")
    )

    return {
        "ok": True,
        "mode": mode,
        "engine": engine,
        "model": model,
        "reranked": reranked,
        "query": query,
        "count": len(matches),
        "matches": matches,
    }
