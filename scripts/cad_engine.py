#!/usr/bin/env python3
"""Gun-Smith Studio Precision CAD/CAM Engine.

Primary kernel: `build123d` (OpenCASCADE B-Rep / NURBS) -> STEP, STL, GLB, DXF.
Fast fallback: pure-Python watertight binary STL loft compiler when `build123d`
is not installed, plus `manifold3d` watertight boolean subtraction for mesh
cutters.

Shared Coordinate System (inches):
    X = 0.0 -> Receiver front face / breech face (+X toward muzzle, -X toward buttstock)
    Y = 0.0 -> Bore centerline (+Y up, -Y down)
    Z = 0.0 -> Plane of symmetry (+Z right, -Z left)
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

INCH_TO_MM = 25.4


def _has_module(name: str) -> bool:
    """Return `True` if Python module `name` is discoverable without importing it."""
    return importlib.util.find_spec(name) is not None


def get_cad_capabilities() -> dict:
    """Report installed CAD/mesh export libraries for `/api/health`."""
    return {
        "build123d": _has_module("build123d"),
        "manifold3d": _has_module("manifold3d"),
        "trimesh": _has_module("trimesh"),
        "step_export": _has_module("build123d"),
        "glb_export": _has_module("trimesh"),
        "dxf_export": _has_module("build123d") or _has_module("ezdxf"),
    }


def recipe_hash(recipe: dict) -> str:
    """Compute a deterministic 12-hex-character content hash for a CAD recipe dict."""
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def _default_stock_stations(recipe: dict) -> List[dict]:
    """Build anatomically anchored cross-section stations from parametric sliders.

    Follows the Gun-Smith Studio v66+ convention `xButt = triggerX - lop` along
    the shared bore-centerline coordinate system (inches).
    """
    lop = float(recipe.get("lop_in", 13.5))
    trigger_x = float(recipe.get("trigger_x_in", -6.25))
    x_butt = trigger_x - lop
    forend_len = float(recipe.get("forend_length_in", 11.5))
    drop_comb = float(recipe.get("drop_comb_in", 0.55))
    drop_heel = float(recipe.get("drop_heel_in", 1.15))
    cast_off = float(recipe.get("cast_off_in", 0.125))
    max_width = float(recipe.get("stock_width_in", 1.80))

    return [
        {"x": forend_len, "y_top": -0.15, "y_bot": -1.35, "half_w": max_width * 0.34, "z_off": 0.0},
        {"x": forend_len * 0.45, "y_top": -0.05, "y_bot": -1.65, "half_w": max_width * 0.44, "z_off": 0.0},
        {"x": 0.0, "y_top": 0.05, "y_bot": -1.95, "half_w": max_width * 0.50, "z_off": 0.0},
        {"x": trigger_x, "y_top": -0.15, "y_bot": -2.35, "half_w": max_width * 0.48, "z_off": 0.0},
        {"x": trigger_x - 2.4, "y_top": -0.65, "y_bot": -2.95, "half_w": max_width * 0.37, "z_off": cast_off * 0.35},
        {"x": trigger_x - 4.8, "y_top": -drop_comb, "y_bot": -3.10, "half_w": max_width * 0.44, "z_off": cast_off * 0.65},
        {"x": x_butt, "y_top": -drop_heel, "y_bot": -drop_heel - 5.10, "half_w": max_width * 0.46, "z_off": cast_off},
    ]


def _compile_with_build123d(recipe: dict, out_dir: Path, stem: str, formats: List[str]) -> dict:
    """Compile an OpenCASCADE B-Rep solid via `build123d` (converted to mm for STEP).

    Lofts organic stock stations (or builds a prismatic modern chassis), applies
    Stage-2 sculpt operations, subtracts barrel channel, receiver mortise,
    recoil lug pocket, bedding pillar bores, and optional two-piece/thumbhole
    features, then exports requested STEP/STL/GLB artifacts.
    """
    import build123d as bd

    s = INCH_TO_MM
    from stock_sculpt import apply_organic_sculpt_ops, build_modern_chassis_solid, normalize_stock_spec
    recipe = normalize_stock_spec(recipe)
    stations = recipe.get("stations") or _default_stock_stations(recipe)

    # 1. Loft parametric stock solid across Y-Z cross-section planes along X
    profiles = []
    for st in sorted(stations, key=lambda item: item["x"]):
        x_mm = st["x"] * s
        y_top = st["y_top"] * s
        y_bot = st["y_bot"] * s
        y_mid = 0.5 * (y_top + y_bot)
        h = max(6.0, abs(y_top - y_bot))
        w = max(8.0, float(st["half_w"]) * 2.0 * s)
        z_off = float(st.get("z_off", 0.0)) * s

        plane = bd.Plane(origin=(x_mm, y_mid, z_off), x_dir=(0, 0, 1), z_dir=(1, 0, 0))
        with bd.BuildSketch(plane) as sk:
            bd.Ellipse(x_radius=w * 0.5, y_radius=h * 0.5)
        profiles.append(sk.sketch.faces()[0])

    if recipe.get("engine") == "prismatic_modular" or recipe.get("category") == "modern":
        stock_solid = build_modern_chassis_solid(bd, recipe, s)
    else:
        stock_solid = bd.loft(profiles, ruled=False)
        stock_solid = apply_organic_sculpt_ops(bd, stock_solid, recipe, s)

    # Steel-seat transform (v88: syncs live Steel/Stock alignment sliders 1:1 with viewport)
    so = recipe.get("steel_offset") or {}
    ox_mm = float(so.get("x", 0.0) or 0.0) * s
    oy_mm = float(so.get("y", 0.0) or 0.0) * s
    oz_mm = float(so.get("z", 0.0) or 0.0) * s
    pitch_deg = float(so.get("pitch", 0.0) or 0.0)
    steel_loc = bd.Pos(ox_mm, oy_mm, oz_mm) * bd.Rot(0, 0, pitch_deg)

    # 2. Subtract tapered free-floated barrel channel (+X from breech face X=0)
    breech_od = float(recipe.get("breech_od_in", 1.20))
    muzzle_od = float(recipe.get("muzzle_od_in", 0.72))
    free_float = float(recipe.get("free_float_in", 0.040))
    forend_len = float(recipe.get("forend_length_in", 11.5))

    r_breech = (breech_od * 0.5 + free_float) * s
    r_forend = (muzzle_od * 0.5 + free_float) * s
    barrel_plane = bd.Plane(origin=(0.0, 0.0, 0.0), x_dir=(0, 0, 1), z_dir=(1, 0, 0))
    barrel_cut = steel_loc * bd.Solid.make_cone(r_breech, r_forend, (forend_len + 1.0) * s, plane=barrel_plane)
    stock_solid = stock_solid - barrel_cut

    # 3. Subtract receiver inlet mortise (-X from X=0 to -receiver_length)
    recv_len = float(recipe.get("receiver_length_in", 6.5))
    recv_w = float(recipe.get("receiver_width_in", 1.10)) + 0.030
    recv_depth = float(recipe.get("receiver_depth_in", 1.15))
    recv_box = steel_loc * bd.Pos(-recv_len * 0.5 * s, -recv_depth * 0.5 * s + 0.15 * s, 0.0) * bd.Box(
        recv_len * s, (recv_depth + 0.30) * s, recv_w * s
    )
    stock_solid = stock_solid - recv_box

    # 3b. v110 Browser-to-STEP Parity: Two-Piece Receiver Split & Thumbhole Cutout
    if recipe.get("two_piece") or recipe.get("twoPiece"):
        split_len = max(3.5, recv_len - 0.15)
        split_box = bd.Pos((-split_len * 0.5 + 0.15) * s, -0.5 * s, 0.0) * bd.Box(
            split_len * s, 8.0 * s, 6.0 * s
        )
        stock_solid = stock_solid - split_box
    if recipe.get("thumbhole"):
        th_plane = bd.Plane(origin=(-10.0 * s, -2.35 * s, -3.0 * s), x_dir=(1, 0, 0), z_dir=(0, 0, 1))
        with bd.BuildSketch(th_plane) as th_sk:
            bd.Ellipse(x_radius=1.18 * s, y_radius=0.82 * s)
        th_cut = bd.extrude(th_sk.sketch.faces()[0], amount=6.0 * s)
        stock_solid = stock_solid - th_cut

    # 4. Subtract recoil lug pocket & 3/8" OD bedding pillars
    lug_x = float(recipe.get("recoil_lug_x_in", -0.65))
    lug_thick = float(recipe.get("recoil_lug_thick_in", 0.32)) + 0.04
    lug_depth = float(recipe.get("recoil_lug_depth_in", 0.85))
    lug_box = steel_loc * bd.Pos(lug_x * s, -lug_depth * 0.5 * s - 0.35 * s, 0.0) * bd.Box(
        lug_thick * s, lug_depth * s, (recv_w + 0.08) * s
    )
    stock_solid = stock_solid - lug_box

    screw_spacing = float(recipe.get("action_screw_spacing_in", 6.50))
    front_screw_x = float(recipe.get("front_screw_x_in", -0.65))
    rear_screw_x = float(recipe.get("rear_screw_x_in", front_screw_x - screw_spacing))
    pillar_r = (0.375 * 0.5) * s
    for px in (front_screw_x, rear_screw_x):
        pillar_plane = bd.Plane(origin=(px * s, -2.5 * s, 0.0), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
        pillar_cyl = steel_loc * bd.Solid.make_cylinder(pillar_r, 3.0 * s, plane=pillar_plane)
        stock_solid = stock_solid - pillar_cyl

    # 5. Compile any attached calibrated part_contours.json components
    component_solids = []
    for comp in recipe.get("components", []):
        pts = comp.get("outer_contour") or []
        if len(pts) < 3:
            continue
        thick = max(0.05, float(comp.get("thickness_z", 0.25))) * s
        pts_mm = [(float(p[0]) * s, float(p[1]) * s) for p in pts]
        with bd.BuildSketch(bd.Plane.XY) as csk:
            bd.Polygon(*pts_mm)
        csolid = bd.extrude(csk.sketch, amount=thick, both=True)
        component_solids.append(csolid)

    exported = {}
    if "step" in formats:
        step_path = out_dir / f"{stem}.step"
        bd.export_step(stock_solid, str(step_path))
        exported["step"] = str(step_path)

    if "stl" in formats or "glb" in formats:
        stl_path = out_dir / f"{stem}.stl"
        bd.export_stl(stock_solid, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        if "stl" in formats:
            exported["stl"] = str(stl_path)

        if "glb" in formats and _has_module("trimesh"):
            import trimesh
            mesh = trimesh.load_mesh(str(stl_path))
            glb_path = out_dir / f"{stem}.glb"
            mesh.export(str(glb_path))
            exported["glb"] = str(glb_path)

            # Fast-drag LOD preview (~35% face budget when decimation available)
            lod_path = out_dir / f"{stem}_lod_preview.glb"
            try:
                target_faces = max(500, int(len(mesh.faces) * 0.35))
                if hasattr(mesh, "simplify_quadric_decimation"):
                    lod_mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
                    lod_mesh.export(str(lod_path))
                    exported["glb_preview"] = str(lod_path)
            except Exception:
                pass

    bb = stock_solid.bounding_box()
    return {
        "engine": "build123d_occt",
        "model_id": recipe.get("id", stem),
        "hash": recipe_hash(recipe),
        "component_count": len(component_solids),
        "bounds_in": {
            "length_x": round((bb.max.X - bb.min.X) / s, 3),
            "height_y": round((bb.max.Y - bb.min.Y) / s, 3),
            "width_z": round((bb.max.Z - bb.min.Z) / s, 3),
        },
        "cnc_bed_pass": (
            (bb.max.X - bb.min.X) / s <= 46.0
            and (bb.max.Y - bb.min.Y) / s <= 35.0
            and (bb.max.Z - bb.min.Z) / s <= 8.0
        ),
        "files": exported,
    }


def _compile_fallback_mesh(recipe: dict, out_dir: Path, stem: str, formats: List[str]) -> dict:
    """Generate a watertight lofted binary STL preview when `build123d` is unavailable.

    Samples 24-segment elliptical rings at each parametric station, stitches
    quad strips with outward-facing end caps, and computes 3-axis CNC bed bounds.
    """
    import struct

    stations = sorted(recipe.get("stations") or _default_stock_stations(recipe), key=lambda item: item["x"])
    n_seg = 24
    rings = []
    for st in stations:
        x = float(st["x"])
        y_mid = 0.5 * (float(st["y_top"]) + float(st["y_bot"]))
        ry = max(0.25, 0.5 * abs(float(st["y_top"]) - float(st["y_bot"])))
        rz = max(0.25, float(st["half_w"]))
        z_off = float(st.get("z_off", 0.0))
        ring = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            ring.append((x, y_mid + ry * math.sin(ang), z_off + rz * math.cos(ang)))
        rings.append(ring)

    tris = []
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((r0[k], r1[k], r1[kn]))
            tris.append((r0[k], r1[kn], r0[kn]))

    # End caps with opposite winding on min-X vs max-X faces to keep normals outward.
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        cx = sum(p[0] for p in ring) / n_seg
        cy = sum(p[1] for p in ring) / n_seg
        cz = sum(p[2] for p in ring) / n_seg
        center = (cx, cy, cz)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            tris.append((center, ring[kn], ring[k]) if flip else (center, ring[k], ring[kn]))

    exported = {}
    stl_path = out_dir / f"{stem}_preview.stl"
    with open(stl_path, "wb") as f:
        header = b"Gun-Smith Studio Fallback Mesh (install build123d for STEP)".ljust(80, b"\x00")
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            mag = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            f.write(struct.pack("<3f", nx / mag, ny / mag, nz / mag))
            for p in (a, b, c):
                f.write(struct.pack("<3f", p[0], p[1], p[2]))
            f.write(struct.pack("<H", 0))
    exported["stl"] = str(stl_path)

    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    zs = [p[2] for r in rings for p in r]
    lx, ly, lz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)

    return {
        "engine": "fallback_stl_loft",
        "notice": "Install build123d (pip install build123d trimesh) to unlock exact B-Rep boolean inletting and STEP/GLB export.",
        "model_id": recipe.get("id", stem),
        "hash": recipe_hash(recipe),
        "bounds_in": {"length_x": round(lx, 3), "height_y": round(ly, 3), "width_z": round(lz, 3)},
        "cnc_bed_pass": lx <= 46.0 and ly <= 35.0 and lz <= 8.0,
        "files": exported,
    }


def compile_recipe(recipe: dict, output_dir: str = "data/meshes", formats: Optional[List[str]] = None) -> dict:
    """Compile a Gun-Smith Studio JSON feature recipe with content-hash output naming.

    Args:
        recipe: Parametric stock/action recipe dictionary.
        output_dir: Destination directory for exported CAD files.
        formats: Requested export formats (defaults to `["step", "glb", "stl"]`).

    Returns:
        Compilation result dict with `engine`, `hash`, `bounds_in`, `cnc_bed_pass`, and `files`.
    """
    formats = [f.lower() for f in (formats or ["step", "glb", "stl"])]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = str(recipe.get("id", "custom_stock")).replace(":", "_")
    h = recipe_hash(recipe)
    stem = f"{model_id}_{h}"

    if _has_module("build123d"):
        return _compile_with_build123d(recipe, out_dir, stem, formats)
    return _compile_fallback_mesh(recipe, out_dir, stem, formats)




def boolean_subtract_meshes(stock: dict, cutters: List[dict]) -> dict:
    """Perform watertight boolean subtraction via `manifold3d` with spatial vertex welding.

    Accepts flat float `positions` (`[x0, y0, z0, ...]`) and optional int
    `indices` for the base stock and each cutter mesh, welds coincident vertices
    at `1e-4` in tolerance so Three.js `BufferGeometry` inputs form closed
    manifolds, subtracts all cutters, and returns flat `positions` + `indices`.

    Args:
        stock: Base mesh dictionary (`positions`, optional `indices`).
        cutters: List of cutter mesh dictionaries to subtract from `stock`.

    Returns:
        Dict with `ok`, `engine`, `cutters_applied`, `vertex_count`,
        `triangle_count`, `positions`, and `indices` (or `error` on failure).
    """
    if not _has_module("manifold3d"):
        return {"ok": False, "error": "manifold3d not installed on server"}
    import numpy as np
    import manifold3d

    def _to_manifold(mesh_dict: dict):
        pos = np.asarray(mesh_dict.get("positions", []), dtype=np.float32).reshape(-1, 3)
        if len(pos) < 3:
            return None
        raw_idx = mesh_dict.get("indices")
        if raw_idx is not None and len(raw_idx) >= 3:
            tris = np.asarray(raw_idx, dtype=np.uint32).reshape(-1, 3)
        else:
            tris = np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)

        # Quantize & weld coincident vertices (1e-4 in tolerance) for watertight topology
        quant = np.round(pos * 10000.0).astype(np.int64)
        _, unique_idx, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)
        welded_pos = pos[unique_idx].astype(np.float32)
        welded_tris = inv_idx[tris].astype(np.uint32)
        # Drop degenerate triangles
        valid = (welded_tris[:, 0] != welded_tris[:, 1]) & (welded_tris[:, 1] != welded_tris[:, 2]) & (welded_tris[:, 0] != welded_tris[:, 2])
        welded_tris = welded_tris[valid]
        m_mesh = manifold3d.Mesh(vert_properties=welded_pos, tri_verts=welded_tris)
        m_mesh.merge()
        return manifold3d.Manifold(m_mesh)

    solid = _to_manifold(stock)
    if solid is None or solid.is_empty():
        return {"ok": False, "error": "Stock mesh could not be converted to a watertight manifold"}

    applied = 0
    for c in (cutters or []):
        cm = _to_manifold(c)
        if cm is not None and not cm.is_empty():
            solid = solid - cm
            applied += 1

    out_mesh = solid.to_mesh()
    verts = np.asarray(out_mesh.vert_properties, dtype=np.float32)[:, :3].reshape(-1).tolist()
    idxs = np.asarray(out_mesh.tri_verts, dtype=np.uint32).reshape(-1).tolist()
    return {
        "ok": True,
        "engine": "manifold3d_cloudrun",
        "cutters_applied": applied,
        "vertex_count": len(verts) // 3,
        "triangle_count": len(idxs) // 3,
        "positions": verts,
        "indices": idxs,
    }


if __name__ == "__main__":
    sample = {
        "id": "vl63",
        "lop_in": 13.75,
        "trigger_x_in": -6.20,
        "forend_length_in": 11.2,
        "breech_od_in": 1.120,
        "muzzle_od_in": 0.650,
        "receiver_length_in": 6.20,
        "receiver_width_in": 1.100,
        "action_screw_spacing_in": 6.500,
    }
    print(json.dumps(compile_recipe(sample, output_dir="/tmp/gss_cad_test"), indent=2))
