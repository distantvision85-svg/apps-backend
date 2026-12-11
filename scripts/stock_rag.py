import json
import re
from pathlib import Path
from stock_audit import CATEGORY_RULES

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_MODERN_KW = ("chassis", "mdt", "krg", "cadex", "xlr", "prs", "m-lok", "mlok", "arca", "v-block", "ar-15", "folding", "aluminum", "6061")
_VINTAGE_KW = ("vintage", "milsurp", "military", "m95", "mauser", "98k", "k98", "enfield", "smle", "mosin", "k31", "mannlicher", "handguard", "barrel band", "bayonet", "iron sight", "english straight", "garand")


def infer_stock_category(prompt: str = "", requested: str | None = None) -> str:
    if requested and str(requested).strip().lower() in CATEGORY_RULES:
        return str(requested).strip().lower()
    low = (prompt or "").lower()
    if any(k in low for k in _MODERN_KW):
        return "modern"
    if any(k in low for k in _VINTAGE_KW):
        return "vintage"
    return "traditional"


def select_benchmarks(category: str, prompt: str = "", limit: int = 3) -> list[dict]:
    p = DATA_DIR / "stock_benchmarks.json"
    if not p.exists():
        return []
    items = json.loads(p.read_text(encoding="utf-8"))
    matched = [b for b in items if b.get("category") == category] or items
    toks = set(re.findall(r"[a-z0-9]+", (prompt or "").lower()))
    matched.sort(key=lambda b: sum(1 for t in toks if t in f"{b.get('id','')} {b.get('label','')} {b.get('style_id','')}".lower()), reverse=True)
    return matched[:limit]


def build_stock_design_prompt(prompt: str, category: str, action_datums: dict | None = None, benchmarks: list[dict] | None = None) -> tuple[str, str]:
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
        "Respect action_datums (sidewall_margin_in >= 0.27 wood, >= 0.125 aluminum).\n"
        f"SCHEMA:\n{json.dumps(cat_schema, separators=(',', ':'))}"
    )
    user_p = f"REQUEST:\n{prompt}\n\nACTION_DATUMS:\n{json.dumps(action_datums)}\n\nBENCHMARKS:\n{json.dumps(benchmarks)}\n\nOutput JSON only."
    return sys_inst, user_p
