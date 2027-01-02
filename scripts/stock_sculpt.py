"""Stage-2 `build123d` sculpt operations and modular prismatic chassis builder.

Bridges AI Stock Designer `stock_spec` JSON payloads into `cad_engine`:
- `normalize_stock_spec`: Maps `x_in`/`top_y_in`/`width_in` stations to `cad_engine` keys.
- `build_modern_chassis_solid`: Constructs CNC aluminum/magnesium chassis geometry
  (cradle, forend, ARCA dovetail, M-LOK slots, grip tang, butt beam, bag rider).
- `apply_organic_sculpt_ops`: Carves cheek flats, cheekpiece/shadowline undercuts,
  comb flutes, and vintage military hardware cutouts on lofted wood blanks.
"""

INCH_TO_MM = 25.4


def normalize_stock_spec(recipe: dict) -> dict:
    """Adapt a Vintage/Traditional/Modern `stock_spec` payload into `cad_engine` station format.

    Returns `recipe` unchanged if no `stock_spec` dict is present; otherwise
    returns a merged copy with normalized `stations`, `category`, `engine`,
    `free_float_in`, and `two_piece` flags.
    """
    spec = recipe.get("stock_spec")
    if not isinstance(spec, dict):
        return recipe
    merged = dict(recipe)
    merged["category"] = spec.get("category", merged.get("category", "traditional"))
    merged["engine"] = spec.get("engine", "prismatic_modular" if merged["category"] == "modern" else "organic_brep")
    offsets = spec.get("action_offsets") or {}
    if "barrel_clearance_in" in offsets:
        merged["free_float_in"] = float(offsets["barrel_clearance_in"])
    if spec.get("construction") == "two_piece":
        merged["two_piece"] = True
    raw_st = spec.get("stations") or []
    if raw_st and "x_in" in raw_st[0]:
        merged["stations"] = [
            {
                "x": float(st["x_in"]),
                "y_top": float(st["top_y_in"]),
                "y_bot": float(st["bottom_y_in"]),
                "half_w": float(st["width_in"]) * 0.5,
                "z_off": float(st.get("z_offset_in", 0.0)),
                "flat_cheek_h": float(st.get("flat_cheek_height_in", 0.0)),
            }
            for st in raw_st
        ]
    return merged


def build_modern_chassis_solid(bd, recipe: dict, s: float = INCH_TO_MM):
    """Build a modular prismatic CNC chassis solid in `build123d` (scaled by `s` mm/in).

    Args:
        bd: Imported `build123d` module.
        recipe: Normalized CAD recipe containing `stock_spec.modules`.
        s: Unit scale factor from inches to millimeters (default `25.4`).

    Returns:
        Combined `build123d` solid ready for barrel/receiver boolean inletting.
    """
    spec = recipe.get("stock_spec") or {}
    mods = spec.get("modules") or {}
    fore = mods.get("forend") or {}
    butt = mods.get("buttstock") or {}
    erg = spec.get("ergonomics") or {}

    recv_len = float(recipe.get("receiver_length_in", 7.2))
    recv_w = float(recipe.get("receiver_width_in", 1.35))
    sw = float((spec.get("action_offsets") or {}).get("sidewall_margin_in", 0.18))
    cradle_w = (recv_w + 2.0 * sw) * s
    cradle_h = 2.35 * s
    cradle = bd.Pos(-recv_len * 0.5 * s, -1.15 * s, 0.0) * bd.Box(recv_len * s, cradle_h, cradle_w)

    f_len = float(fore.get("length_in", 15.0)) * s
    f_w = float(fore.get("width_in", 1.85)) * s
    forend = bd.Pos(f_len * 0.5, -0.95 * s, 0.0) * bd.Box(f_len, 1.75 * s, f_w)
    solid = cradle + forend

    if fore.get("arca_dovetail", True):
        arca = bd.Pos(f_len * 0.5, -1.92 * s, 0.0) * bd.Box(f_len * 0.92, 0.22 * s, 1.50 * s)
        solid = solid + arca

    slots = int(fore.get("mlok_slots", 6))
    for i in range(max(0, min(slots, 10))):
        sx = (2.0 + i * 1.45) * s
        if sx + 0.65 * s < f_len:
            slot_cut = bd.Pos(sx, -0.95 * s, 0.0) * bd.Box(1.26 * s, 0.28 * s, f_w + 6.0)
            solid = solid - slot_cut

    lop = float(erg.get("lop_in", 13.6)) * s
    grip_tang = bd.Pos(-(recv_len + 0.9) * s, -2.1 * s, 0.0) * bd.Box(1.8 * s, 2.2 * s, 1.15 * s)
    beam_len = max(6.0 * s, lop - recv_len * 0.6 * s)
    butt_beam = bd.Pos(-(recv_len + beam_len * 0.5) * s, -0.95 * s, 0.0) * bd.Box(beam_len, 1.45 * s, 1.25 * s)
    butt_pad = bd.Pos(-(recv_len + beam_len) * s, -2.1 * s, 0.0) * bd.Box(1.1 * s, 4.6 * s, 1.85 * s)
    solid = solid + grip_tang + butt_beam + butt_pad

    if butt.get("bag_rider", True):
        rider = bd.Pos(-(recv_len + beam_len * 0.6) * s, -3.9 * s, 0.0) * bd.Box(beam_len * 0.7, 0.55 * s, 0.95 * s)
        solid = solid + rider
    return solid


def apply_organic_sculpt_ops(bd, stock_solid, recipe: dict, s: float = INCH_TO_MM):
    """Apply Stage-2 sculpt and hardware boolean ops onto the lofted wood blank.

    Best-effort wrapper: if an OpenCASCADE boolean fails on extreme user
    dimensions, returns the last valid solid rather than aborting compilation.
    """
    spec = recipe.get("stock_spec") or {}
    cat = recipe.get("category", spec.get("category", "traditional"))
    sculpt = spec.get("sculpt_ops") or {}
    vhw = spec.get("vintage_hardware") or {}

    try:
        # 1. Planar receiver cheek flats
        recv_st = [st for st in (recipe.get("stations") or []) if float(st.get("flat_cheek_h", 0.0)) > 0.0]
        if recv_st:
            x_min = min(st["x"] for st in recv_st) * s
            x_max = max(st["x"] for st in recv_st) * s
            max_hw = max(st["half_w"] for st in recv_st) * s
            span = max(35.0, (x_max - x_min) + 25.0)
            cx = 0.5 * (x_min + x_max)
            for sign in (-1.0, 1.0):
                slab = bd.Pos(cx, -0.75 * s, sign * (max_hw + 12.0)) * bd.Box(span, 3.2 * s, 24.0)
                stock_solid = stock_solid - slab

        # 2. Traditional cheekpiece pad + shadowline undercut
        if cat == "traditional" and sculpt.get("cheekpiece_style") not in (None, "none"):
            proj = max(0.08, float(sculpt.get("cheekpiece_projection_in", 0.28))) * s
            cp_plane = bd.Plane(origin=(-12.5 * s, -1.85 * s, -0.55 * s), x_dir=(1, 0, 0), z_dir=(0, 0, -1))
            with bd.BuildSketch(cp_plane) as csk:
                bd.Ellipse(x_radius=3.1 * s, y_radius=1.25 * s)
            cp_pad = bd.extrude(csk.sketch.faces()[0], amount=proj + 0.35 * s)
            stock_solid = stock_solid + cp_pad
            undercut = float(sculpt.get("shadowline_undercut_in", 0.0)) * s
            if undercut > 0.5:
                groove = bd.Pos(-12.5 * s, -3.05 * s, -(0.85 * s + proj * 0.5)) * bd.Box(5.6 * s, undercut * 1.4, undercut * 1.6)
                stock_solid = stock_solid - groove

        # 2b. Craft comb-nose flutes (1.5in toe-aimed) + Shelhamer chinstrap fillet
        if cat in ("traditional", "vintage"):
            for sign in (-1.0, 1.0):
                flute = bd.Pos(-10.1 * s, -0.78 * s, sign * 0.62 * s) * bd.Rot(0, 0, 18) * bd.Box(1.5 * s, 0.24 * s, 0.14 * s)
                stock_solid = stock_solid - flute
        if cat == "traditional":
            chin = bd.Pos(-9.2 * s, -2.55 * s, 0.0) * bd.Box(0.85 * s, 0.12 * s, 1.25 * s)
            stock_solid = stock_solid + chin

        # 3. Vintage hardware ops: finger grooves, cleaning-rod bore, crossbolts
        if cat == "vintage":
            if vhw.get("finger_grooves"):
                for sign in (-1.0, 1.0):
                    fg = bd.Pos(4.8 * s, -0.65 * s, sign * 0.78 * s) * bd.Box(5.5 * s, 0.32 * s, 0.14 * s)
                    stock_solid = stock_solid - fg
            if vhw.get("cleaning_rod_channel"):
                rod_p = bd.Plane(origin=(1.0 * s, -0.95 * s, 0.0), x_dir=(0, 0, 1), z_dir=(1, 0, 0))
                rod_cut = bd.Solid.make_cylinder(0.14 * s, 16.5 * s, plane=rod_p)
                stock_solid = stock_solid - rod_cut
            for cx_in in vhw.get("crossbolts_x_in") or []:
                cb_p = bd.Plane(origin=(float(cx_in) * s, -1.25 * s, -2.0 * s), x_dir=(1, 0, 0), z_dir=(0, 0, 1))
                cb_cut = bd.Solid.make_cylinder(0.16 * s, 4.0 * s, plane=cb_p)
                stock_solid = stock_solid - cb_cut
    except Exception:
        pass
    return stock_solid
