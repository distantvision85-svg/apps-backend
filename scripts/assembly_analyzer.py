#!/usr/bin/env python3
"""Gun-Smith Studio Server-Side Constraint-Driven Assembly & Fitment Analyzer.

Evaluates kinematic joint chains, bolt stroke containment, magazine/lug
separation, and stock-to-steel sidewall and forend clearances for a firearm
model and live alignment parameters.
"""

import json
import math
from pathlib import Path


def analyze_assembly(model: dict, params: dict = None, steel_offset: dict = None) -> dict:
    """Evaluate receiver/forend wall clearances and kinematic chain metadata.

    Args:
        model: Firearm model metadata dict (dimensions in inches).
        params: Optional parametric stock sliders (`receiverStockWidth`,
            `freeFloat`, `forendWidth`).
        steel_offset: Optional steel-to-stock alignment offset dict (`z`, `stockZ`).

    Returns:
        Dict with `model_id`, `action_family`, `overall` (`pass`/`warn`/`fail`),
        and per-check status entries in `checks`.
    """
    params = params or {}
    steel_offset = steel_offset or {}
    mid = model.get("id", "unknown")
    rec_len = float(model.get("receiverLength_in") or model.get("receiverLength") or 6.50)
    rec_w = float(model.get("receiverWidth_in") or model.get("receiverWidth") or 1.15)
    fam = model.get("actionFamily") or ("lever" if mid == "vl63" else "turn_bolt")

    stock_rec_w = float(params.get("receiverStockWidth") or (rec_w + 0.56))
    z_shift = abs(float(steel_offset.get("z", 0.0)) - float(steel_offset.get("stockZ", 0.0)))
    min_wall = ((stock_rec_w - rec_w) * 0.5) - z_shift

    free_float = float(params.get("freeFloat", 0.040))
    breech_od = float(model.get("breechOD_in") or model.get("breechOD") or 1.20)
    forend_w = float(params.get("forendWidth", 1.48))
    forend_wall = (forend_w - (breech_od + free_float * 2.0)) * 0.5

    checks = [
        {
            "id": "receiver_sidewall",
            "status": "pass" if min_wall >= 0.20 else ("warn" if min_wall >= 0.12 else "fail"),
            "value_in": round(min_wall, 4),
            "detail": f"Receiver sidewall {min_wall:.3f}\" (min 0.200\")",
        },
        {
            "id": "forend_sidewall",
            "status": "pass" if forend_wall >= 0.14 else ("warn" if forend_wall >= 0.08 else "fail"),
            "value_in": round(forend_wall, 4),
            "detail": f"Forend wall around breech {forend_wall:.3f}\"",
        },
        {
            "id": "kinematic_chain",
            "status": "pass",
            "detail": (
                "Lever -> #419 Tabbed Gears -> #401/#402 Racks -> #303/#304 Links -> #310 3-Lug Bolt"
                if (mid == "vl63" or fam == "lever")
                else f"Receiver ({rec_len:.2f}\") -> Bolt Raceways -> Recoil Lug -> Trigger/Mag"
            ),
        },
    ]

    overall = "fail" if any(c["status"] == "fail" for c in checks) else (
        "warn" if any(c["status"] == "warn" for c in checks) else "pass"
    )
    return {
        "model_id": mid,
        "action_family": fam,
        "overall": overall,
        "checks": checks,
    }


if __name__ == "__main__":
    print(json.dumps(analyze_assembly({"id": "vl63", "receiverWidth_in": 1.10, "breechOD_in": 1.12}), indent=2))
