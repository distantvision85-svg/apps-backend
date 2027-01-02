"""AI Memory Web App bridge and TTL-cached context injector.

Forwards authenticated requests under `/api/memory/*` to the configured AI
Memory Apps Script web app (`AI_MEMORY_URL` + `AI_MEMORY_TOKEN`) and builds
compact system-instruction prefixes for `/api/ai/generate` when `useMemory`
is enabled.
"""

import datetime
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_CACHE = {}
_CACHE_LOCK = threading.Lock()
CACHE_TTL_SEC = 300


def _get_memory_config():
    """Return `(AI_MEMORY_URL, AI_MEMORY_TOKEN)` stripped from environment variables."""
    url = os.environ.get("AI_MEMORY_URL", "").strip()
    token = os.environ.get("AI_MEMORY_TOKEN", "").strip()
    return url, token


def call_memory_app(payload: dict, timeout: int = 35) -> dict:
    """POST a JSON action payload to the AI Memory Apps Script endpoint.

    Injects `AI_MEMORY_TOKEN` into a copy of `payload` so callers never handle
    the shared secret directly.

    Args:
        payload: Action dictionary (must include `"action"`).
        timeout: HTTP timeout in seconds.

    Returns:
        Parsed JSON response dict, or `{"ok": False, "error": ...}` on failure.
    """
    url, token = _get_memory_config()
    if not url or not token:
        return {
            "ok": False,
            "error": "AI_MEMORY_URL or AI_MEMORY_TOKEN not configured on Cloud Run.",
        }
    req_payload = dict(payload or {})
    req_payload["token"] = token
    data = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw.startswith("{") or raw.startswith("[") else {"ok": True, "raw": raw}
    except urllib.error.HTTPError as he:
        detail = he.read().decode("utf-8", errors="replace")[:300]
        return {"ok": False, "error": f"AI Memory HTTP {he.code}", "detail": detail}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def get_app_memory_context(app_id: str, query: str = "", force_refresh: bool = False) -> dict:
    """Retrieve learned preferences and top semantic matches for `app_id`.

    Caches results per `(app_id, query[:80])` for `CACHE_TTL_SEC` seconds to
    avoid redundant Apps Script round-trips on bursty AI calls.

    Args:
        app_id: Logical frontend app identifier (defaults to `"global"`).
        query: Optional search query to bias semantic retrieval.
        force_refresh: When `True`, bypasses the in-memory TTL cache.

    Returns:
        Dict with `ok`, `appId`, `prefs`, and `matches`.
    """
    app_id = (app_id or "global").strip().lower()
    cache_key = f"{app_id}::{(query or '').strip().lower()[:80]}"
    now = time.time()
    if not force_refresh:
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit and (now - hit["ts"] < CACHE_TTL_SEC):
                return hit["data"]

    prefs = call_memory_app({
        "action": "loadFile",
        "fileName": "learned_prefs.json",
        "folder": "processing",
        "appId": app_id,
    })
    search_q = query.strip() if query.strip() else f"{app_id} preferences rules updates"
    sem = call_memory_app({
        "action": "semanticSearch",
        "query": search_q,
        "topK": 4,
        "minScore": 0.45,
        "includeArchived": False,
    })
    result = {
        "ok": True,
        "appId": app_id,
        "prefs": prefs.get("content") if isinstance(prefs, dict) and prefs.get("ok") else None,
        "matches": (sem.get("results") or sem.get("matches") or []) if isinstance(sem, dict) and sem.get("ok") else [],
    }
    with _CACHE_LOCK:
        _CACHE[cache_key] = {"ts": now, "data": result}
    return result


def build_memory_system_prefix(app_id: str, prompt: str = "") -> str:
    """Format cached AI Memory preferences and snippets as a system-prompt prefix.

    Returns an empty string when AI Memory is unconfigured, `app_id` is blank,
    or no relevant preferences/matches are found.

    Args:
        app_id: Logical frontend app identifier.
        prompt: User prompt text (first 160 chars used for semantic lookup).

    Returns:
        Prompt prefix string ending with a blank line, or `""`.
    """
    url, token = _get_memory_config()
    if not url or not token or not app_id:
        return ""
    ctx = get_app_memory_context(app_id, query=prompt[:160])
    chunks = []
    if ctx.get("prefs"):
        chunks.append(f"Saved {app_id} preferences: {json.dumps(ctx['prefs'])[:1200]}")
    for m in (ctx.get("matches") or [])[:3]:
        if isinstance(m, dict):
            title = m.get("title") or m.get("name") or m.get("docTitle") or ""
            snip = m.get("summary") or m.get("snippet") or m.get("text") or ""
            if snip:
                chunks.append(f"- {title}: {str(snip)[:300]}")
    if not chunks:
        return ""
    return "Relevant learned user context from AI Memory:\n" + "\n".join(chunks) + "\n\n"


def handle_memory_get(handler, path: str, query_str: str):
    """Handle authenticated `GET /api/memory/ping` and `GET /api/memory/context`."""
    qs = urllib.parse.parse_qs(query_str or "")
    if path == "/api/memory/ping":
        res = call_memory_app({"action": "ping"})
        return handler._send_json(res, 200 if res.get("ok") else 502)

    if path == "/api/memory/context":
        app_id = (qs.get("app") or qs.get("appId") or ["global"])[0]
        q = (qs.get("q") or [""])[0]
        refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
        res = get_app_memory_context(app_id, query=q, force_refresh=refresh)
        return handler._send_json(res, 200)

    return handler._send_json({"error": f"Unknown memory GET route: {path}"}, 404)


def handle_memory_post(handler, path: str, body: dict):
    """Handle authenticated `POST /api/memory/dispatch` and `POST /api/memory/log`."""
    if path == "/api/memory/dispatch":
        action = str(body.get("action") or "").strip()
        if not action:
            return handler._send_json({"ok": False, "error": "Missing action"}, 400)
        res = call_memory_app(body)
        return handler._send_json(res, 200 if res.get("ok") else 502)

    if path == "/api/memory/log":
        app_id = str(body.get("appId") or body.get("app") or "unknown-app").strip()
        event_type = str(body.get("eventType") or "edit").strip()
        summary = str(body.get("summary") or "").strip()
        if not summary:
            return handler._send_json({"ok": False, "error": "Missing summary"}, 400)
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        details = body.get("details")
        tags = body.get("tags") or [app_id, event_type]

        # Append milestone row to Action Queue tab in Control Hub
        row = [
            ts,
            app_id,
            event_type,
            summary[:400],
            json.dumps(details)[:1000] if details is not None else "",
            ",".join(str(t) for t in tags) if isinstance(tags, list) else str(tags),
            "pending_review",
        ]
        res = call_memory_app({
            "action": "appendRow",
            "tabName": body.get("tabName") or "Action Queue",
            "row": row,
        })
        # Clear cached context for this app so next AI call sees updates
        with _CACHE_LOCK:
            for k in [k for k in _CACHE if k.startswith(f"{app_id.lower()}::")]:
                _CACHE.pop(k, None)
        return handler._send_json(res, 200 if res.get("ok") else 502)

    return handler._send_json({"error": f"Unknown memory POST route: {path}"}, 404)
