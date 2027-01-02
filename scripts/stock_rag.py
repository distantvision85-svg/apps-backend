"""RAG benchmark selector and schema-grounded prompt builder for AI Stock Designer.

Used by `POST /api/stock/design` to classify a natural-language stock request
into `vintage`, `traditional`, or `modern`, select matching reference
benchmarks, and assemble a strict JSON-schema prompt for Gemini.
"""

import json
import re
from pathlib import Path
from stock_audit import CATEGORY_RULES

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_MODERN_KW = ("chassis", "mdt", "krg", "cadex", "xlr", "prs", "m-lok", "mlok", "arca", "v-block", "ar-15", "folding", "aluminum", "6061")
_VINTAGE_KW = ("vintage", "milsurp", "military", "m95", "mauser", "98k", "k98", "enfield", "smle", "mosin", "k31", "mannlicher", "handguard", "barrel band", "bayonet", "iron sight", "english straight", "garand")


def infer_stock_category(prompt: str = "", requested: str | None = None) -> str:
    """Resolve the target stock category (`vintage`, `traditional`, or `modern`).

    Honors an explicit valid `requested` category first, then falls back to
    keyword matching on `prompt`, defaulting to `"traditional"`.
    """
    if requested and str(requested).strip().lower() in CATEGORY_RULES:
        return str(requested).strip().lower()
    low = (prompt or "").lower()
    if any(k in low for k in _MODERN_KW):
        return "modern"
    if any(k in low for k in _VINTAGE_KW):
        return "vintage"
    return "traditional"


def select_benchmarks(category: str, prompt: str = "", limit: int = 3) -> list[dict]:
    """Select up to `limit` reference benchmarks from `data/stock_benchmarks.json`.

    Filters by `category` and ranks candidates by token overlap with `prompt`.
    """
    p = DATA_DIR / "stock_benchmarks.json"
    if not p.exists():
        return []
    items = json.loads(p.read_text(encoding="utf-8"))
    matched = [b for b in items if b.get("category") == category] or items
    toks = set(re.findall(r"[a-z0-9]+", (prompt or "").lower()))
    matched.sort(key=lambda b: sum(1 for t in toks if t in f"{b.get('id','')} {b.get('label','')} {b.get('style_id','')}".lower()), reverse=True)
    return matched[:limit]


def build_stock_design_prompt(prompt: str, category: str, action_datums: dict | None = None, benchmarks: list[dict] | None = None) -> tuple[str, str]:
    """Build `(system_instruction, user_prompt)` grounded in the category JSON schema.

    Args:
        prompt: User's natural-language stock design request.
        category: Target category (`"vintage"`, `"traditional"`, or `"modern"`).
        action_datums: Optional firearm action measurements to constrain inletting.
        benchmarks: Optional pre-selected benchmark list (auto-selected if omitted).

    Returns:
        Tuple `(system_instruction, user_prompt)` ready for Gemini `generateContent`.
    """
    action_datums = action_datums or {}
    benchmarks = benchmarks if benchmarks is not None else select_benchmarks(category, prompt)
    sp = DATA_DIR / "stock_grammar_schema.json"
    schema = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    defs = schema.get("$defs", {})
    key = {"vintage": "vintageStock", "traditional": "traditionalStock", "modern": "modernChassis"}[category]
    cat_schema = {k: defs.get(k, {}) for k in ("sharedErgonomics", "actionOffsets", "stationProfile", key)}
    sys_inst = (
        f"You are a gunsmithing CAD engineer for Gun-Smith Studio. Return ONLY valid JSON matching the `{category}` schema "
        "(no markdown fences). Anchor stations to X=0 breech face, Y=0 bore centerline, Z=0 symmetry plane. "
        "Respect action_datums (sidewall_margin_in >= 0.27 wood, >= 0.125 aluminum). "
        "Enforce traditional stockmaking craft: (1) anchor wood lines to steel datums (bore centerline, breech face, recoil lug, guard screws, trigger); "
        "(2) preserve flat vertical receiver cheeks with a crisp top wood-line rail all the way to the rear bridge before blending into an oval wrist; "
        "(3) drop belly depth flush to bottom-metal flanges (0.06-0.10in recess) with a zero-gap rear trigger-guard tang; "
        "(4) use angular stepped right-rail clearance for straight-pull actions vs teardrop recess for turn-bolts; "
        "(5) keep grain/wrist cross-section strong (>=1.55 sq in) and match comb/heel drop to iron sights (vintage) vs optics (traditional/modern).\n"
        f"SCHEMA:\n{json.dumps(cat_schema, separators=(',', ':'))}"
    )
    user_p = f"REQUEST:\n{prompt}\n\nACTION_DATUMS:\n{json.dumps(action_datums)}\n\nBENCHMARKS:\n{json.dumps(benchmarks)}\n\nOutput JSON only."
    return sys_inst, user_p
