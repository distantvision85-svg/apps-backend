"""Visual critique and bounded parametric refinement for compiled stock meshes.

Renders a lightweight CPU-only 2x2 orthographic + 3/4 isometric point-cloud
sheet of a compiled STL mesh (`render_4view_sheet`), submits it to Gemini
Vision for stockmaking rubric scoring (`critique_and_refine`), clamps suggested
ergonomic/sidewall deltas, and re-runs deterministic `audit_and_repair`.
"""

import base64
import io
import json
import os
import urllib.request
from pathlib import Path
from stock_audit import audit_and_repair


def render_4view_sheet(mesh_path: str) -> bytes:
    """Render a 960x640 2x2 orthographic + 3/4 isometric sheet with a 1-inch datum grid.

    Uses PIL point-plotting directly on decimated mesh vertices so rendering
    works reliably on headless Cloud Run containers without OpenGL/EGL.

    Args:
        mesh_path: Path to a compiled `.stl` mesh (millimeters).

    Returns:
        PNG-encoded bytes of the 4-view inspection sheet.
    """
    import trimesh
    from PIL import Image, ImageDraw

    mesh = trimesh.load_mesh(mesh_path)
    verts = mesh.vertices / 25.4  # mm -> inches
    img = Image.new("RGB", (960, 640), (18, 24, 34))
    draw = ImageDraw.Draw(img)
    views = [
        ("LEFT (X,Y)", 0, 0, lambda v: (v[:, 0], -v[:, 1])),
        ("RIGHT (-X,Y)", 480, 0, lambda v: (-v[:, 0], -v[:, 1])),
        ("TOP (X,Z)", 0, 320, lambda v: (v[:, 0], v[:, 2])),
        ("3/4 ISO", 480, 320, lambda v: (v[:, 0] * 0.85 + v[:, 2] * 0.5, -v[:, 1] + v[:, 2] * 0.35)),
    ]
    for title, ox, oy, proj in views:
        draw.rectangle([ox + 4, oy + 4, ox + 476, oy + 316], outline=(55, 70, 92))
        draw.text((ox + 12, oy + 10), title, fill=(148, 163, 184))
        px, py = proj(verts)
        span = max(float(px.max() - px.min()), float(py.max() - py.min()), 1.0)
        sc = 410.0 / span
        cx, cy = ox + 240 - float(px.mean()) * sc, oy + 165 - float(py.mean()) * sc
        for g in range(-20, 21):
            gx = cx + g * sc
            if ox + 8 < gx < ox + 472:
                draw.line([(gx, oy + 24), (gx, oy + 312)], fill=(30, 41, 59))
        step = max(1, len(verts) // 3500)
        for x, y in zip(px[::step], py[::step]):
            ix, iy = int(cx + x * sc), int(cy + y * sc)
            if ox + 6 < ix < ox + 474 and oy + 22 < iy < oy + 314:
                draw.point((ix, iy), fill=(214, 174, 122))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def critique_and_refine(spec: dict, action_datums: dict, mesh_path: str, model: str = "gemini-3.5-flash-lite") -> dict:
    """Critique a compiled stock mesh via Gemini Vision and apply clamped parameter deltas.

    Clamps ergonomic deltas to `[-0.25, 0.25]` in and `sidewall_margin_in`
    deltas to `[-0.08, 0.08]` in before re-validating with `audit_and_repair`.
    Falls back to the first available Flash model if `model` returns HTTP 404.

    Args:
        spec: Stock specification dict to refine.
        action_datums: Action measurements passed to `audit_and_repair`.
        mesh_path: Path to the compiled STL mesh.
        model: Preferred Gemini model slug.

    Returns:
        Dict with `ok`, `critique`, refined `spec`, and `audit` summary.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not Path(mesh_path).exists():
        return {"ok": False, "error": "Missing GEMINI_API_KEY or mesh_path"}
    png_b64 = base64.b64encode(render_4view_sheet(mesh_path)).decode("ascii")
    rubric = (
        "Inspect this 4-view orthographic stock sheet (1in grid). Check: (1) flat receiver cheeks & crisp top rail, "
        "(2) wrist pinch & grip flow, (3) forend taper, (4) bottom-metal belly flushness. "
        "Return JSON ONLY: {\"scores\":{\"rail\":1-10,\"wrist\":1-10,\"forend\":1-10,\"belly\":1-10},"
        "\"deltas\":{\"lop_in\":0,\"drop_at_comb_in\":0,\"drop_at_heel_in\":0,\"sidewall_margin_in\":0},\"notes\":\"...\"} "
        "Clamp all numeric deltas to [-0.25, 0.25]."
    )
    rb = {"contents": [{"parts": [{"text": rubric}, {"inlineData": {"mimeType": "image/png", "data": png_b64}}]}], "generationConfig": {"responseMimeType": "application/json"}}
    import urllib.error
    def _post(m):
        rq = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}", data=json.dumps(rb).encode(), headers={"Content-Type": "application/json"}, method="POST")
        return json.loads(urllib.request.urlopen(rq, timeout=45).read().decode())
    try:
        gr = _post(model)
    except urllib.error.HTTPError as e:
        if e.code != 404: raise
        ms = json.loads(urllib.request.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=15).read().decode()).get("models", [])
        cand = next((m["name"].split("/")[-1] for m in ms if "flash" in m.get("name", "") and "generateContent" in (m.get("supportedGenerationMethods") or [])), model)
        gr = _post(cand)
    parts = (((gr.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
    crit = json.loads("".join(pt.get("text", "") for pt in parts).strip())
    deltas = crit.get("deltas") or {}
    erg = spec.setdefault("ergonomics", {})
    off = spec.setdefault("action_offsets", {})
    for k in ("lop_in", "drop_at_comb_in", "drop_at_heel_in"):
        if k in deltas and k in erg:
            erg[k] = round(float(erg[k]) + max(-0.25, min(0.25, float(deltas[k]))), 3)
    if "sidewall_margin_in" in deltas and "sidewall_margin_in" in off:
        off["sidewall_margin_in"] = round(float(off["sidewall_margin_in"]) + max(-0.08, min(0.08, float(deltas["sidewall_margin_in"]))), 3)
    audited = audit_and_repair(spec, action_datums, auto_repair=True)
    return {"ok": audited["ok"], "critique": crit, "spec": audited["spec"], "audit": {"ok": audited["ok"], "errors": audited["errors"], "repairs": audited["repairs"]}}
