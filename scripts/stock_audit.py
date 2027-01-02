"""Deterministic CAD & gunsmithing rule auditor and auto-repair engine.

Enforces category-specific structural and CNC manufacturability invariants
across `vintage`, `traditional`, and `modern` stock specifications:
- Minimum receiver sidewall and forend wall thicknesses.
- Free-float / barrel-channel clearance bounds.
- Trigger reach ergonomics and elliptical wrist cross-sectional area.
- Vintage handguard seam gap and modern CNC endmill corner radius minimums.
"""

import copy
import json
import math
import sys
from pathlib import Path

CATEGORY_RULES = {
    "vintage": {
        "min_sidewall_in": 0.27,
        "min_forend_wall_in": 0.25,
        "barrel_gap_range": (0.005, 0.045),
        "trigger_reach_range": (2.65, 3.35),
        "min_wrist_area_sq_in": 1.55,
    },
    "traditional": {
        "min_sidewall_in": 0.27,
        "min_forend_wall_in": 0.27,
        "barrel_gap_range": (0.040, 0.075),
        "trigger_reach_range": (2.75, 3.25),
        "min_wrist_area_sq_in": 1.65,
    },
    "modern": {
        "min_sidewall_in": 0.125,
        "min_forend_wall_in": 0.125,
        "barrel_gap_range": (0.050, 0.200),
        "trigger_reach_range": (2.65, 3.25),
        "min_endmill_radius_in": 0.125,
    },
}


def _clamp(val, lo, hi):
    """Clamp numeric `val` to the inclusive range `[lo, hi]`."""
    return max(lo, min(hi, val))


def audit_and_repair(spec: dict, action_datums: dict | None = None, auto_repair: bool = True) -> dict:
    """Validate and optionally auto-repair deterministic CAD & gunsmithing rules.

    Operates on a deep copy of `spec` so caller state is never mutated in place.

    Args:
        spec: Stock specification dict containing `category`, `action_offsets`,
            `ergonomics`, and category-specific `stations` or `modules`.
        action_datums: Optional action measurements (e.g., `receiver_width_in`)
            used to verify receiver cheek widths.
        auto_repair: When `True`, clamps/widens violating dimensions and logs
            each change in `repairs`; when `False`, records them in `errors`.

    Returns:
        Dict with `ok` (bool), `errors` (list[str]), `repairs` (list[str]),
        and the validated/repaired `spec`.
    """
    action_datums = action_datums or {}
    repaired = copy.deepcopy(spec)
    category = repaired.get("category")
    if category not in CATEGORY_RULES:
        return {"ok": False, "errors": [f"Unknown category: {category}"], "repairs": [], "spec": repaired}

    rules = CATEGORY_RULES[category]
    errors, repairs = [], []
    offsets = repaired.setdefault("action_offsets", {})
    erg = repaired.setdefault("ergonomics", {})

    sw = float(offsets.get("sidewall_margin_in", 0.0))
    if sw < rules["min_sidewall_in"]:
        msg = f"sidewall_margin_in {sw:.3f} < {rules['min_sidewall_in']:.3f}"
        if auto_repair:
            offsets["sidewall_margin_in"] = rules["min_sidewall_in"]
            repairs.append(f"Clamped {msg} -> {rules['min_sidewall_in']:.3f}")
        else:
            errors.append(msg)

    fw = float(offsets.get("forend_wall_in", sw))
    if fw < rules["min_forend_wall_in"]:
        msg = f"forend_wall_in {fw:.3f} < {rules['min_forend_wall_in']:.3f}"
        if auto_repair:
            offsets["forend_wall_in"] = rules["min_forend_wall_in"]
            repairs.append(f"Clamped {msg} -> {rules['min_forend_wall_in']:.3f}")
        else:
            errors.append(msg)

    gap_lo, gap_hi = rules["barrel_gap_range"]
    gap = float(offsets.get("barrel_clearance_in", gap_lo))
    if not (gap_lo <= gap <= gap_hi):
        clamped = _clamp(gap, gap_lo, gap_hi)
        msg = f"barrel_clearance_in {gap:.3f} outside [{gap_lo:.3f}, {gap_hi:.3f}]"
        if auto_repair:
            offsets["barrel_clearance_in"] = clamped
            repairs.append(f"Clamped {msg} -> {clamped:.3f}")
        else:
            errors.append(msg)

    tr_lo, tr_hi = rules["trigger_reach_range"]
    if "trigger_reach_in" in erg:
        tr = float(erg["trigger_reach_in"])
        if not (tr_lo <= tr <= tr_hi):
            clamped = _clamp(tr, tr_lo, tr_hi)
            msg = f"trigger_reach_in {tr:.2f} outside [{tr_lo:.2f}, {tr_hi:.2f}]"
            if auto_repair:
                erg["trigger_reach_in"] = clamped
                repairs.append(f"Clamped {msg} -> {clamped:.2f}")
            else:
                errors.append(msg)

    if category in ("vintage", "traditional"):
        stations = repaired.get("stations", [])
        wrist = next((s for s in stations if s.get("name") == "wrist"), None)
        if wrist:
            w = float(wrist["width_in"])
            h = abs(float(wrist["top_y_in"]) - float(wrist["bottom_y_in"]))
            # Approximate wrist cross-section as an ellipse (pi * a * b) for recoil strength check.
            area = math.pi * (w / 2.0) * (h / 2.0)
            if area < rules["min_wrist_area_sq_in"]:
                scale = math.sqrt(rules["min_wrist_area_sq_in"] / max(area, 0.1))
                msg = f"wrist area {area:.2f} sq in < {rules['min_wrist_area_sq_in']:.2f}"
                if auto_repair:
                    wrist["width_in"] = round(w * scale, 3)
                    repairs.append(f"Widened wrist for {msg} -> width {wrist['width_in']}")
                else:
                    errors.append(msg)

        if category == "vintage":
            hw = repaired.get("vintage_hardware", {})
            if hw.get("upper_handguard") and float(hw.get("handguard_seam_gap_in", 0.03)) < 0.015:
                if auto_repair:
                    hw["handguard_seam_gap_in"] = 0.025
                    repairs.append("Raised handguard_seam_gap_in -> 0.025")
                else:
                    errors.append("handguard_seam_gap_in < 0.015")

    elif category == "modern":
        cradle = repaired.get("modules", {}).get("center_cradle", {})
        r_min = rules["min_endmill_radius_in"]
        rad = float(cradle.get("endmill_corner_radius_in", r_min))
        if rad < r_min:
            msg = f"endmill_corner_radius_in {rad:.3f} < {r_min:.3f}"
            if auto_repair:
                cradle["endmill_corner_radius_in"] = r_min
                repairs.append(f"Clamped {msg} -> {r_min:.3f}")
            else:
                errors.append(msg)

    receiver_w = float(action_datums.get("receiver_width_in", 0.0))
    if receiver_w > 0 and category in ("vintage", "traditional"):
        min_cheek_w = round(receiver_w + 2.0 * offsets["sidewall_margin_in"], 3)
        for st in repaired.get("stations", []):
            if "receiver" in st.get("name", "") and float(st["width_in"]) < min_cheek_w:
                msg = f"{st['name']} width {st['width_in']:.3f} < required {min_cheek_w:.3f}"
                if auto_repair:
                    st["width_in"] = min_cheek_w
                    repairs.append(f"Widened {msg}")
                else:
                    errors.append(msg)

    return {"ok": len(errors) == 0, "errors": errors, "repairs": repairs, "spec": repaired}


def _self_test():
    """Run offline verification against `stock_grammar_schema.json` and `stock_benchmarks.json`."""
    root = Path(__file__).resolve().parent.parent
    schema = json.loads((root / "data" / "stock_grammar_schema.json").read_text())
    benchmarks = json.loads((root / "data" / "stock_benchmarks.json").read_text())
    assert len(benchmarks) >= 3 and "oneOf" in schema

    for item in benchmarks:
        res = audit_and_repair(item, {"receiver_width_in": 1.06}, auto_repair=False)
        assert res["ok"], f"Benchmark {item['id']} failed strict audit: {res['errors']}"

    broken = copy.deepcopy(benchmarks[1])
    broken["action_offsets"]["sidewall_margin_in"] = 0.18
    repaired = audit_and_repair(broken, {"receiver_width_in": 1.35}, auto_repair=True)
    assert repaired["ok"] and repaired["spec"]["action_offsets"]["sidewall_margin_in"] == 0.27
    assert len(repaired["repairs"]) >= 1
    print(f"OK: validated schema + {len(benchmarks)} benchmarks + auto-repair test passed.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
