"""Generator and audit verifier for Gun-Smith Studio RAG stock benchmarks.

Constructs 18 calibrated reference specifications spanning `vintage`,
`traditional`, and `modern` stock categories, validates every benchmark with
`audit_and_repair(..., auto_repair=False)`, and writes `data/stock_benchmarks.json`.
"""

import json
from pathlib import Path
from stock_audit import audit_and_repair

ROOT = Path(__file__).resolve().parent.parent


def _st(names_xyw):
    """Expand `(name, x, top_y, bottom_y, width, z_offset, flat_cheek_h)` tuples into station dicts."""
    return [{"name": n, "x_in": x, "top_y_in": yt, "bottom_y_in": yb, "width_in": w, "z_offset_in": z, "flat_cheek_height_in": fh} for n, x, yt, yb, w, z, fh in names_xyw]


def _vintage(id_, label, style, ref, constr, grip, butt, lop, dc, dh, hg, bands, fg, rod, nose):
    """Build a `vintage` (organic B-Rep, iron-sight) stock benchmark spec."""
    return {
        "id": id_, "label": label, "category": "vintage", "engine": "organic_brep", "style_id": style, "ref_image": ref,
        "construction": constr, "material": "walnut", "sight_plane": "iron_sights", "grip_style": grip, "buttplate_style": butt,
        "ergonomics": {"lop_in": lop, "drop_at_comb_in": dc, "drop_at_heel_in": dh, "pitch_deg": 3.0, "cast_off_in": 0.0, "trigger_reach_in": 2.95, "buttplate_width_in": 1.64},
        "action_offsets": {"sidewall_margin_in": 0.30, "forend_wall_in": 0.28, "barrel_clearance_in": 0.02, "comb_bolt_clearance_in": 0.22, "receiver_flat_blend_len_in": 1.4},
        "vintage_hardware": {"upper_handguard": hg, "handguard_seam_gap_in": 0.03, "barrel_band_stations_x_in": bands, "stepped_barrel_channel": hg, "finger_grooves": fg, "cleaning_rod_channel": rod, "crossbolts_x_in": [-0.35] if hg else [], "nosecap_style": nose},
        "stations": _st([("buttplate", -17.3, -dh, -dh - 4.9, 1.64, 0.0, 0.0), ("comb_nose", -9.2, -dc, -4.6, 1.50, 0.0, 0.0), ("wrist", -6.8, -1.45, -3.15, 1.40, 0.0, 0.0), ("receiver_rear", -5.8, -0.35, -2.35, 1.72, 0.0, 1.05), ("breech", 0.0, 0.05, -2.05, 1.85, 0.0, 0.90), ("forend_mid", 8.5, 0.0, -1.55, 1.52, 0.0, 0.0), ("forend_tip", 17.5 if hg else 11.5, -0.05, -1.25, 1.28, 0.0, 0.0)]),
    }


def _trad(id_, label, style, ref, mat, lop, dc, dh, cast, cheek, proj, undercut, rake, tip, core=False):
    """Build a `traditional` (organic B-Rep, scoped sporter/laminate) stock benchmark spec."""
    return {
        "id": id_, "label": label, "category": "traditional", "engine": "organic_brep", "style_id": style, "ref_image": ref, "material": mat,
        "ergonomics": {"lop_in": lop, "drop_at_comb_in": dc, "drop_at_heel_in": dh, "pitch_deg": 4.0, "cast_off_in": cast, "trigger_reach_in": 3.00, "buttplate_width_in": 1.80},
        "action_offsets": {"sidewall_margin_in": 0.32, "forend_wall_in": 0.30, "barrel_clearance_in": 0.05, "comb_bolt_clearance_in": 0.18, "receiver_flat_blend_len_in": 1.8},
        "sculpt_ops": {"cheekpiece_style": cheek, "cheekpiece_projection_in": proj, "shadowline_undercut_in": undercut, "palm_swell_in": 0.16, "grip_rake_deg": rake, "wrist_width_in": 1.48, "wrist_height_in": 1.74, "forend_tip_style": tip, "recoil_pad_thickness_in": 0.85},
        "core_hardware": {"enabled": core, "aluminum_v_block": core, "arca_insert": core},
        "stations": _st([("buttplate", -18.0, -dh, -6.1, 1.80, cast, 0.0), ("comb_rear", -14.2, -dc, -4.85, 1.72, cast * 0.6, 0.0), ("comb_nose", -8.9, -dc, -4.25, 1.56, cast * 0.3, 0.0), ("wrist", -6.9, -1.30, -3.04, 1.48, 0.02, 0.0), ("receiver_mid", -3.2, -0.15, -2.35, 1.98, 0.0, 1.15), ("breech", 0.0, 0.0, -2.10, 1.90, 0.0, 0.85), ("forend_tip", 10.5, -0.12, -1.35, 1.42 if tip != "beavertail" else 2.25, 0.0, 0.0)]),
    }


def _mod(id_, label, style, ref, mat, lop, flen, fw, arca, mlok, nv, fold, bag):
    """Build a `modern` (prismatic modular CNC chassis) benchmark spec."""
    return {
        "id": id_, "label": label, "category": "modern", "engine": "prismatic_modular", "style_id": style, "ref_image": ref, "material": mat,
        "ergonomics": {"lop_in": lop, "drop_at_comb_in": 0.10, "drop_at_heel_in": 0.25, "pitch_deg": 0.0, "cast_off_in": 0.0, "trigger_reach_in": 2.90, "buttplate_width_in": 1.95},
        "action_offsets": {"sidewall_margin_in": 0.18, "forend_wall_in": 0.15, "barrel_clearance_in": 0.08, "comb_bolt_clearance_in": 0.15, "receiver_flat_blend_len_in": 0.5},
        "modules": {
            "center_cradle": {"v_block_angle_deg": 90.0, "magwell_standard": "aics_short", "recoil_lug_pocket_clearance_in": 0.015, "endmill_corner_radius_in": 0.125},
            "forend": {"length_in": flen, "width_in": fw, "arca_dovetail": arca, "mlok_slots": mlok, "nv_bridge": nv},
            "grip_interface": {"standard": "ar15_beavertail", "rake_deg": 84.0},
            "buttstock": {"folding_hinge": fold, "cheek_riser_travel_in": 1.5, "bag_rider": bag},
        },
    }


BENCHMARKS = [
    _vintage("vintage_m95m_military", "Steyr M95M Military Full Stock", "milsurp_full_stock", None, "one_piece", "semi_pistol", "cupped_steel", 13.1, 1.65, 2.45, True, [8.5, 16.2], True, True, "military_bayonet"),
    _vintage("vintage_mauser_98k", "Mauser K98k Military Stock", "mauser_98k", None, "one_piece", "semi_pistol", "cupped_steel", 13.0, 1.55, 2.35, True, [8.0, 15.8], True, True, "military_bayonet"),
    _vintage("vintage_mannlicher_stutzen", "Mannlicher-Schoenauer Stutzen", "mannlicher_stutzen", "refs/stock_style_examples/mannlicher_stutzen.jpg", "one_piece", "pistol_classic", "flat_steel", 13.75, 1.10, 1.85, False, [10.0], False, False, "mannlicher_steel"),
    _vintage("vintage_english_straight", "Classic English Straight-Grip Sporter", "english_straight", None, "one_piece", "straight_english", "horn", 14.25, 1.45, 2.15, False, [], False, False, "horn_cap"),
    _vintage("vintage_lee_enfield_smle", "Lee-Enfield SMLE Two-Piece Military", "smle_two_piece", None, "two_piece", "semi_pistol", "trapdoor_steel", 13.2, 1.60, 2.40, True, [7.5, 16.5], True, False, "military_bayonet"),
    _trad("traditional_monte_carlo_sporter", "Classic Scoped Monte Carlo Sporter", "monte_carlo_sporter", None, "walnut", 13.75, 0.55, 0.95, 0.18, "monte_carlo", 0.32, 0.08, 56.0, "schnabel"),
    _trad("traditional_bavarian_hogback", "Bavarian Hogback Shadowline Sporter", "bavarian_hogback", "refs/stock_style_examples/bavarian_hogback.jpg", "walnut", 14.0, 0.65, 1.45, 0.22, "bavarian_hogback", 0.42, 0.12, 54.0, "schnabel"),
    _trad("traditional_adjustable_grs", "GRS Ergonomic Laminate Adjustable", "adjustable_composite_grs", "refs/stock_style_examples/adjustable_composite_grs.jpg", "laminate", 13.8, 0.20, 0.35, 0.10, "adjustable_kydex", 0.25, 0.0, 74.0, "beavertail"),
    _trad("traditional_fclass_benchrest", "F-Class Benchrest Flat-Forend", "fclass_benchrest", "refs/stock_style_examples/fclass_benchrest.png", "laminate", 13.75, 0.15, 0.20, 0.0, "none", 0.0, 0.0, 78.0, "beavertail"),
    _trad("traditional_thumbhole_sporter", "Ergonomic Thumbhole Sporter", "thumbhole_sporter", "refs/stock_style_examples/thumbhole_sporter.jpg", "laminate", 13.75, 0.45, 0.80, 0.15, "shadowline_pancake", 0.30, 0.06, 72.0, "sporter_rounded"),
    _trad("traditional_mdt_xrs_hybrid", "MDT XRS Hybrid Mini-Chassis Stock", "mdt_xrs", "refs/stock_style_examples/mdt_xrs.jpg", "carbon_composite", 13.5, 0.15, 0.30, 0.0, "adjustable_kydex", 0.20, 0.0, 80.0, "beavertail", core=True),
    _trad("traditional_sako_vl63", "Sako VL63 Finnwolf Monte Carlo", "sako_vl63_finnwolf", None, "walnut", 13.6, 0.50, 0.90, 0.12, "monte_carlo", 0.28, 0.06, 55.0, "tulip"),
    _mod("modern_mdt_acc_elite", "MDT ACC Elite PRS Chassis", "mdt_acc_elite", "refs/stock_style_examples/mdt_acc_elite.jpg", "6061_t6_aluminum", 13.6, 18.5, 1.95, True, 8, True, False, True),
    _mod("modern_billet_mdt", "MDT Billet Competition Chassis", "billet_chassis_mdt", "refs/stock_style_examples/billet_chassis_mdt.jpg", "6061_t6_aluminum", 13.6, 15.5, 1.85, True, 6, False, True, True),
    _mod("modern_krg_whiskey3", "KRG Whiskey-3 Modular Chassis", "krg_whiskey3", "refs/stock_style_examples/krg_whiskey3.jpg", "7075_t6_aluminum", 13.5, 14.0, 1.80, True, 5, True, True, True),
    _mod("modern_cadex_dual_strike", "Cadex Dual Strike Folding Chassis", "cadex_dual_strike", "refs/stock_style_examples/cadex_dual_strike.webp", "6061_t6_aluminum", 13.7, 16.0, 2.05, False, 6, True, True, True),
    _mod("modern_mdt_hnt26", "MDT HNT26 Ultralight Hunting Chassis", "mdt_hnt26", "refs/stock_style_examples/mdt_hnt26.jpg", "magnesium_alloy", 13.5, 11.5, 1.60, True, 3, False, True, False),
    _mod("modern_xlr_element4", "XLR Element 4.0 Magnesium Chassis", "xlr_element4", "refs/stock_style_examples/xlr_element4.jpg", "magnesium_alloy", 13.6, 14.5, 1.75, True, 5, False, True, True),
]

for b in BENCHMARKS:
    res = audit_and_repair(b, {"receiver_width_in": 1.06}, auto_repair=False)
    assert res["ok"], f"{b['id']} failed audit: {res['errors']}"

out = json.dumps(BENCHMARKS, indent=2) + "\n"
(ROOT / "data" / "stock_benchmarks.json").write_text(out, encoding="utf-8")
print(f"OK: generated and verified {len(BENCHMARKS)} benchmarks.")
