#!/usr/bin/env python3
"""Unified Vision Analytics Engine for Apps Backend (CPU-only Cloud Run compatible).

Capabilities:
    1. Printable 4-corner ArUco calibration mat generator (PNG).
    2. Automatic ArUco scale + 4-corner perspective rectification (OpenCV 4.x).
    3. Calibrated 2D outer contour + inner hole extraction -> JSON, SVG, R12 DXF.
    4. Hybrid object recognition (Gemini Vision structured boxes + OpenCV refinement).
    5. Calibrated frame-by-frame analytical video / keyframe measurement (Lucas-Kanade).
    6. Two-view orthographic Visual Hull 3D mesh reconstruction (trimesh / manifold).
"""

import base64
import io
import json
import math
import os
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
    HAS_ARUCO = hasattr(cv2, "aruco")
except ImportError:
    cv2 = None
    HAS_CV2 = False
    HAS_ARUCO = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    trimesh = None
    HAS_TRIMESH = False


def get_vision_capabilities() -> Dict[str, Any]:
    """Report installed vision/geometry dependencies and mounted endpoints for `/api/health`."""
    return {
        "opencv": HAS_CV2,
        "opencv_version": getattr(cv2, "__version__", None) if HAS_CV2 else None,
        "aruco": HAS_ARUCO,
        "trimesh": HAS_TRIMESH,
        "gemini_vision": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "endpoints": [
            "GET /api/vision/calibration-mat",
            "POST /api/vision/detect",
            "POST /api/vision/contour",
            "POST /api/vision/measure-frames",
            "POST /api/vision/visual-hull",
        ],
    }


def _decode_base64_image(b64: str) -> np.ndarray:
    """Decode a base64 image string (with or without data-URI header) to a BGR ndarray.

    Uses OpenCV when available and falls back to PIL (converting RGB -> BGR) so
    downstream helpers always receive OpenCV channel order.

    Raises:
        ValueError: If OpenCV fails to decode the image buffer.
    """
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    if HAS_CV2:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unable to decode image payload")
        return img
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(pil)[:, :, ::-1].copy()


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Simplify a 2D polyline with Ramer-Douglas-Peucker (explicit 2D cross product for NumPy 2.x)."""
    if len(points) < 3 or eps <= 0:
        return points
    start, end = points[0], points[-1]
    vec = end - start
    length = float(np.linalg.norm(vec))
    if length < 1e-9:
        dists = np.linalg.norm(points - start, axis=1)
    else:
        rel = points - start
        dists = np.abs(vec[0] * rel[:, 1] - vec[1] * rel[:, 0]) / length
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _polygon_area(pts: List[List[float]]) -> float:
    """Compute unsigned 2D polygon area using the shoelace formula."""
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    return 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)))


def _build_svg(outer: List[List[float]], holes: List[List[List[float]]]) -> str:
    """Export calibrated outer contour and inner holes as an `evenodd` SVG path.

    Flips Y coordinates (`-p[1]`) to convert CAD Y-up coordinates into SVG Y-down
    screen space.
    """
    all_pts = outer + [p for h in holes for p in h]
    xs = [p[0] for p in all_pts]
    ys = [-p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad = max(max_x - min_x, max_y - min_y, 1.0) * 0.05
    vb = f"{min_x - pad:.4f} {min_y - pad:.4f} {(max_x - min_x) + 2*pad:.4f} {(max_y - min_y) + 2*pad:.4f}"

    def to_path(pts):
        return "M " + " L ".join(f"{p[0]:.4f},{-p[1]:.4f}" for p in pts) + " Z"

    d_parts = [to_path(outer)] + [to_path(h) for h in holes]
    sw = max((max_x - min_x) * 0.004, 0.005)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">\n'
        f'  <path d="{" ".join(d_parts)}" fill="none" stroke="#0f172a" stroke-width="{sw:.4f}" fill-rule="evenodd"/>\n'
        f'</svg>\n'
    )


def _build_dxf(outer: List[List[float]], holes: List[List[List[float]]]) -> str:
    """Export calibrated contours as an AutoCAD R12 ASCII DXF (`OUTER` and `HOLES` layers)."""
    lines = ["0", "SECTION", "2", "ENTITIES"]

    def add_poly(pts, layer):
        lines.extend(["0", "POLYLINE", "8", layer, "66", "1", "70", "1"])
        for x, y in pts:
            lines.extend(["0", "VERTEX", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0"])
        lines.extend(["0", "SEQEND"])

    add_poly(outer, "OUTER")
    for h in holes:
        add_poly(h, "HOLES")
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


def generate_calibration_mat_png(
    width_mm: float = 200.0,
    height_mm: float = 140.0,
    marker_mm: float = 24.0,
    dpi: int = 150,
) -> bytes:
    """Generate a printable PNG calibration mat with 4 `DICT_4X4_50` ArUco markers (IDs 0..3).

    Args:
        width_mm: Active inner mat width in millimeters.
        height_mm: Active inner mat height in millimeters.
        marker_mm: Side length of each square corner marker in millimeters.
        dpi: Print resolution in dots per inch.

    Returns:
        Raw PNG bytes ready for HTTP response or disk export.

    Raises:
        RuntimeError: If OpenCV ArUco is unavailable or PNG encoding fails.
    """
    if not (HAS_CV2 and HAS_ARUCO):
        raise RuntimeError("OpenCV ArUco is required to generate calibration mats")
    px_per_mm = dpi / 25.4
    margin_mm = 12.0
    total_w = int(round((width_mm + 2 * margin_mm) * px_per_mm))
    total_h = int(round((height_mm + 2 * margin_mm) * px_per_mm))
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m_px = max(24, int(round(marker_mm * px_per_mm)))
    ox = int(round(margin_mm * px_per_mm))
    oy = int(round(margin_mm * px_per_mm))
    w_px = int(round(width_mm * px_per_mm))
    h_px = int(round(height_mm * px_per_mm))

    positions = [
        (0, ox, oy),
        (1, ox + w_px - m_px, oy),
        (2, ox + w_px - m_px, oy + h_px - m_px),
        (3, ox, oy + h_px - m_px),
    ]
    for mid, x, y in positions:
        marker = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        canvas[y : y + m_px, x : x + m_px] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    cv2.rectangle(canvas, (ox, oy), (ox + w_px, oy + h_px), (200, 200, 200), 1)
    label = f"Calibration Mat: {width_mm:.0f}mm x {height_mm:.0f}mm | ArUco 4x4_50 (IDs 0-3, {marker_mm:.0f}mm) | Print 100% Scale"
    cv2.putText(canvas, label, (ox + m_px + 12, oy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to encode calibration mat PNG")
    return buf.tobytes()


def detect_aruco_calibration(
    img_bgr: np.ndarray,
    mat_width_mm: float = 200.0,
    mat_height_mm: float = 140.0,
    marker_mm: float = 24.0,
    px_per_mm: float = 6.0,
) -> Dict[str, Any]:
    """Detect `DICT_4X4_50` ArUco markers for automatic mm/px scale and 4-corner rectification.

    When all four corner markers (IDs 0..3) are visible, warps `img_bgr` into a
    metric orthographic view at `px_per_mm`; otherwise estimates scale from the
    mean detected marker edge length.

    Returns:
        Dict containing `detected`, `marker_ids`, `marker_count`, `rectified`,
        `scale_mm_per_px`, and optional `rectified_img` ndarray.
    """
    if not (HAS_CV2 and HAS_ARUCO):
        return {"detected": False, "reason": "aruco_unavailable"}
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return {"detected": False, "marker_count": 0}

    id_map = {int(ids[i][0]): corners[i].reshape(4, 2) for i in range(len(ids))}
    edge_lengths = []
    for c in id_map.values():
        for k in range(4):
            edge_lengths.append(float(np.linalg.norm(c[(k + 1) % 4] - c[k])))
    avg_marker_px = float(np.mean(edge_lengths)) if edge_lengths else 0.0
    scale_mm_per_px = (marker_mm / avg_marker_px) if avg_marker_px > 1.0 else None

    rectified_img = None
    rectified = False
    if all(mid in id_map for mid in (0, 1, 2, 3)):
        src = np.array([
            id_map[0][0],  # TL outer corner of marker 0
            id_map[1][1],  # TR outer corner of marker 1
            id_map[2][2],  # BR outer corner of marker 2
            id_map[3][3],  # BL outer corner of marker 3
        ], dtype=np.float32)
        out_w = max(64, int(round(mat_width_mm * px_per_mm)))
        out_h = max(64, int(round(mat_height_mm * px_per_mm)))
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        rectified_img = cv2.warpPerspective(img_bgr, M, (out_w, out_h))
        scale_mm_per_px = 1.0 / px_per_mm
        rectified = True

    return {
        "detected": True,
        "marker_ids": sorted(id_map.keys()),
        "marker_count": len(id_map),
        "rectified": rectified,
        "scale_mm_per_px": round(scale_mm_per_px, 6) if scale_mm_per_px else None,
        "rectified_img": rectified_img,
    }


def extract_calibrated_contour(body: Dict[str, Any]) -> Dict[str, Any]:
    """Extract calibrated 2D outer contour and inner holes as JSON, SVG, and R12 DXF.

    Calibration priority:
        1. `auto_aruco` (4-corner rectification or marker-edge scale in mm).
        2. Manual 4-point perspective rectification (`rectify_px` + `rectify_real`).
        3. Linear datum scale (`datum_px` / `datum_real`).

    Args:
        body: Request JSON with `image_base64` and optional calibration,
            thresholding (`method`, `threshold`, `invert`), and `simplify` options.

    Returns:
        Dict containing calibration metadata, bounding box, `net_area`,
        `outer_contour`, `holes`, `svg`, and `dxf`.
    """
    if not HAS_CV2:
        raise RuntimeError("OpenCV is required for /api/vision/contour")
    if not body.get("image_base64"):
        raise ValueError("Missing image_base64")

    img = _decode_base64_image(body["image_base64"])
    units = str(body.get("units") or "mm")
    cal_info: Dict[str, Any] = {"mode": "manual"}

    if body.get("auto_aruco", False):
        aruco = detect_aruco_calibration(
            img,
            mat_width_mm=float(body.get("mat_width_mm", 200.0)),
            mat_height_mm=float(body.get("mat_height_mm", 140.0)),
            marker_mm=float(body.get("marker_mm", 24.0)),
        )
        if aruco.get("detected") and aruco.get("scale_mm_per_px"):
            if aruco.get("rectified") and aruco.get("rectified_img") is not None:
                img = aruco["rectified_img"]
            scale = float(aruco["scale_mm_per_px"])
            units = "mm"
            cal_info = {
                "mode": "aruco_rectified" if aruco["rectified"] else "aruco_scale",
                "marker_ids": aruco["marker_ids"],
                "scale_units_per_px": scale,
            }
            ox, oy = 0.0, float(img.shape[0])
        else:
            cal_info = {"mode": "aruco_fallback_manual", "marker_count": aruco.get("marker_count", 0)}

    if "scale_units_per_px" not in cal_info:
        if body.get("rectify_px") and body.get("rectify_real"):
            src = np.array(body["rectify_px"], dtype=np.float32).reshape(4, 2)
            rw, rh = float(body["rectify_real"][0]), float(body["rectify_real"][1])
            px_per_u = 100.0
            ow, oh = max(32, int(round(rw * px_per_u))), max(32, int(round(rh * px_per_u)))
            dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], dtype=np.float32)
            img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (ow, oh))
            scale = 1.0 / px_per_u
            ox, oy = 0.0, float(oh)
            cal_info = {"mode": "manual_rectified", "scale_units_per_px": scale}
        else:
            datum_px = float(body.get("datum_px", 100.0))
            datum_real = float(body.get("datum_real", 100.0))
            scale = datum_real / max(datum_px, 1e-6)
            origin = body.get("origin_px") or [0.0, float(img.shape[0])]
            ox, oy = float(origin[0]), float(origin[1])
            cal_info = {"mode": "manual_datum", "scale_units_per_px": round(scale, 6)}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    method = str(body.get("method") or "otsu").lower()
    invert = bool(body.get("invert", False))
    threshold = int(body.get("threshold", 180))

    if method == "adaptive":
        flag = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV
        mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, 31, 5)
    elif method == "fixed":
        flag = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(blur, threshold, 255, flag)
    else:
        flag = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(blur, 0, 255, flag | cv2.THRESH_OTSU)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # If ArUco mat was rectified, mask out corner marker squares so only the central part is traced
    if cal_info.get("mode") == "aruco_rectified":
        pad_px = int(round((float(body.get("marker_mm", 24.0)) + 4.0) / scale))
        h, w = mask.shape[:2]
        mask[:pad_px, :pad_px] = 0
        mask[:pad_px, max(0, w - pad_px) :] = 0
        mask[max(0, h - pad_px) :, :pad_px] = 0
        mask[max(0, h - pad_px) :, max(0, w - pad_px) :] = 0

    # RETR_CCOMP produces a 2-level hierarchy: top-level outer boundaries and immediate child holes.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return {"ok": False, "error": "No contours detected; try adjusting method/threshold/invert"}

    hier = hierarchy[0]
    outer_ids = [i for i in range(len(contours)) if hier[i][3] == -1]
    if not outer_ids:
        return {"ok": False, "error": "No outer boundary detected"}
    main_idx = max(outer_ids, key=lambda i: cv2.contourArea(contours[i]))
    simplify = float(body.get("simplify", 0.02))
    min_hole_area = float(body.get("min_hole_area_px", 25.0))

    def to_real(c_px: np.ndarray) -> List[List[float]]:
        pts = c_px.reshape(-1, 2).astype(float)
        real = np.column_stack([(pts[:, 0] - ox) * scale, (oy - pts[:, 1]) * scale])
        simp = _rdp(real, simplify)
        return [[round(float(x), 4), round(float(y), 4)] for x, y in simp]

    outer = to_real(contours[main_idx])
    holes: List[List[List[float]]] = []
    child = hier[main_idx][2]
    while child != -1:
        if cv2.contourArea(contours[child]) >= min_hole_area:
            h_pts = to_real(contours[child])
            if len(h_pts) >= 3:
                holes.append(h_pts)
        child = hier[child][0]

    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    net_area = round(_polygon_area(outer) - sum(_polygon_area(h) for h in holes), 4)
    return {
        "ok": True,
        "units": units,
        "calibration": cal_info,
        "point_count": len(outer),
        "hole_count": len(holes),
        "bbox": {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)},
        "width": round(max(xs) - min(xs), 4),
        "height": round(max(ys) - min(ys), 4),
        "net_area": net_area,
        "outer_contour": outer,
        "holes": holes,
        "svg": _build_svg(outer, holes),
        "dxf": _build_dxf(outer, holes),
    }


def detect_objects_hybrid(body: Dict[str, Any]) -> Dict[str, Any]:
    """Run Gemini Vision structured detection with optional ArUco scaling and OpenCV contour refinement.

    Args:
        body: Request JSON with `image_base64`, optional `classes`, `prompt`,
            `model`, `auto_aruco` or `datum_px`/`datum_real`, and `refine_contours`.

    Returns:
        Dict with `ok`, `image_size`, `units`, `scale_units_per_px`, and
        enriched `detections` (pixel boxes, optional real-world dimensions and polygons).
    """
    if not body.get("image_base64"):
        raise ValueError("Missing image_base64")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error": "GEMINI_API_KEY not configured on Cloud Run"}

    b64 = body["image_base64"]
    mime = "image/png"
    if "," in b64:
        header, b64 = b64.split(",", 1)
        if "jpeg" in header or "jpg" in header:
            mime = "image/jpeg"
        elif "webp" in header:
            mime = "image/webp"

    img = _decode_base64_image(b64)
    h, w = img.shape[:2]

    scale = None
    units = str(body.get("units") or "px")
    if body.get("auto_aruco", False) and HAS_ARUCO:
        aruco = detect_aruco_calibration(img, marker_mm=float(body.get("marker_mm", 24.0)))
        if aruco.get("detected") and aruco.get("scale_mm_per_px"):
            scale = float(aruco["scale_mm_per_px"])
            units = "mm"
    elif body.get("datum_px") and body.get("datum_real"):
        scale = float(body["datum_real"]) / max(float(body["datum_px"]), 1e-6)
        units = str(body.get("units") or "mm")

    classes = body.get("classes")
    target_hint = f" Focus on: {', '.join(classes)}." if isinstance(classes, list) and classes else ""
    user_prompt = str(body.get("prompt") or f"Detect all distinct physical objects or components.{target_hint}")
    model = str(body.get("model") or "gemini-2.5-flash").strip()

    req_body = {
        "contents": [{
            "parts": [
                {"text": f"{user_prompt} Return a JSON array of objects with keys: label (string), confidence (0-1 number), box_2d ([ymin, xmin, ymax, xmax] normalized 0..1000)."},
                {"inline_data": {"mime_type": mime, "data": b64}},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(url, data=json.dumps(req_body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    raw_res = json.loads(urllib.request.urlopen(req, timeout=45).read().decode("utf-8"))
    parts = ((raw_res.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    raw_text = "".join(p.get("text", "") for p in parts).strip()
    detections = json.loads(raw_text) if raw_text else []
    if isinstance(detections, dict):
        detections = detections.get("detections") or detections.get("objects") or []

    enriched = []
    refine = bool(body.get("refine_contours", False)) and HAS_CV2
    for item in detections:
        box = item.get("box_2d")
        if not isinstance(box, list) or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in box]
        x1, y1 = int(round(xmin * w / 1000.0)), int(round(ymin * h / 1000.0))
        x2, y2 = int(round(xmax * w / 1000.0)), int(round(ymax * h / 1000.0))
        entry: Dict[str, Any] = {
            "label": str(item.get("label") or "object"),
            "confidence": round(float(item.get("confidence", 0.5)), 3),
            "box_px": [x1, y1, x2, y2],
            "width_px": max(0, x2 - x1),
            "height_px": max(0, y2 - y1),
        }
        if scale is not None:
            entry["width_real"] = round(entry["width_px"] * scale, 3)
            entry["height_real"] = round(entry["height_px"] * scale, 3)
            entry["units"] = units
        if refine and x2 > x1 + 4 and y2 > y1 + 4:
            crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(cv2.GaussianBlur(crop, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                best = max(cnts, key=cv2.contourArea).reshape(-1, 2)
                entry["polygon_px"] = [[int(p[0] + x1), int(p[1] + y1)] for p in best[:64]]
        enriched.append(entry)

    return {"ok": True, "image_size": {"width": w, "height": h}, "units": units, "scale_units_per_px": scale, "detections": enriched}


def measure_frames_optical_flow(body: Dict[str, Any]) -> Dict[str, Any]:
    """Track one or more target points across frames or video via Lucas-Kanade optical flow.

    Computes calibrated displacement (`dx`, `dy`, Euclidean distance) and
    instantaneous speed per target point across consecutive frames.

    Args:
        body: Request JSON containing `frames_base64` or `video_base64`,
            `points_px` (`[[x, y], ...]`), and optional `fps`, `max_frames`,
            `auto_aruco`, or `datum_px`/`datum_real`.

    Returns:
        Dict with `ok`, `fps`, `frames_processed`, `units`, `scale_units_per_px`,
        and per-target peak/time-series `targets`.
    """
    if not HAS_CV2:
        raise RuntimeError("OpenCV is required for /api/vision/measure-frames")

    frames: List[np.ndarray] = []
    fps = float(body.get("fps", 30.0))

    if isinstance(body.get("frames_base64"), list) and body["frames_base64"]:
        frames = [_decode_base64_image(f) for f in body["frames_base64"]]
    elif body.get("video_base64"):
        vb64 = body["video_base64"]
        if "," in vb64:
            vb64 = vb64.split(",", 1)[1]
        fd, tmp_vid = tempfile.mkstemp(suffix=".mp4", prefix="vision_vid_")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(base64.b64decode(vb64))
            cap = cv2.VideoCapture(tmp_vid)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
            max_frames = int(body.get("max_frames", 180))
            while len(frames) < max_frames:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
        finally:
            if os.path.exists(tmp_vid):
                os.remove(tmp_vid)
    else:
        raise ValueError("Provide frames_base64 (non-empty list) or video_base64")

    if len(frames) < 2:
        raise ValueError("At least 2 frames are required for motion measurement")

    raw_pts = body.get("points_px")
    if not isinstance(raw_pts, list) or not raw_pts:
        raise ValueError("Provide points_px as [[x, y], ...]")

    units = str(body.get("units") or "mm")
    scale = None
    if body.get("auto_aruco", False) and HAS_ARUCO:
        aruco = detect_aruco_calibration(frames[0], marker_mm=float(body.get("marker_mm", 24.0)))
        if aruco.get("detected") and aruco.get("scale_mm_per_px"):
            scale = float(aruco["scale_mm_per_px"])
            units = "mm"
    if scale is None:
        datum_px = float(body.get("datum_px", 100.0))
        datum_real = float(body.get("datum_real", 100.0))
        scale = datum_real / max(datum_px, 1e-6)

    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    p0 = np.array([[[float(p[0]), float(p[1])]] for p in raw_pts], dtype=np.float32)
    origins = [(float(p[0]), float(p[1])) for p in raw_pts]
    prev_coords = list(origins)

    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    tracks = [[{"frame": 0, "time_s": 0.0, "dx": 0.0, "dy": 0.0, "displacement": 0.0, "speed": 0.0}] for _ in raw_pts]
    peaks = [{"peak_displacement": 0.0, "peak_speed_per_s": 0.0} for _ in raw_pts]

    for idx in range(1, len(frames)):
        gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
        if p1 is None:
            break
        for t_idx in range(len(raw_pts)):
            if st[t_idx][0] == 0:
                continue
            cx, cy = float(p1[t_idx][0][0]), float(p1[t_idx][0][1])
            ox, oy = origins[t_idx]
            px, py = prev_coords[t_idx]
            dx = (cx - ox) * scale
            dy = (oy - cy) * scale
            disp = math.hypot(dx, dy)
            speed = math.hypot((cx - px) * scale, (py - cy) * scale) * fps
            peaks[t_idx]["peak_displacement"] = max(peaks[t_idx]["peak_displacement"], disp)
            peaks[t_idx]["peak_speed_per_s"] = max(peaks[t_idx]["peak_speed_per_s"], speed)
            tracks[t_idx].append({
                "frame": idx,
                "time_s": round(idx / fps, 4),
                "dx": round(dx, 4),
                "dy": round(dy, 4),
                "displacement": round(disp, 4),
                "speed": round(speed, 4),
            })
            prev_coords[t_idx] = (cx, cy)
        prev_gray = gray
        p0 = p1

    return {
        "ok": True,
        "fps": round(fps, 3),
        "frames_processed": len(frames),
        "units": units,
        "scale_units_per_px": round(scale, 6),
        "targets": [
            {
                "index": i,
                "origin_px": list(origins[i]),
                "peak_displacement": round(peaks[i]["peak_displacement"], 4),
                "peak_speed_per_s": round(peaks[i]["peak_speed_per_s"], 4),
                "samples": tracks[i],
            }
            for i in range(len(raw_pts))
        ],
    }


def reconstruct_visual_hull(body: Dict[str, Any]) -> Dict[str, Any]:
    """Intersect two calibrated orthographic silhouettes (XY side + XZ top) into a 3D mesh.

    Extrudes both 2D polygons along their orthogonal axes with 20% padding and
    intersects them using `trimesh`'s `manifold` boolean backend.

    Args:
        body: Request JSON with `xy_contour`, `xz_contour`, and optional
            `include_stl` (default `True`).

    Returns:
        Dict with `ok`, `watertight`, `vertex_count`, `face_count`, `bounds`,
        `vertices`, `faces`, and optional base64 `stl_base64`.
    """
    if not HAS_TRIMESH:
        return {"ok": False, "error": "trimesh is required for /api/vision/visual-hull"}
    xy = body.get("xy_contour")
    xz = body.get("xz_contour")
    if not (isinstance(xy, list) and len(xy) >= 3 and isinstance(xz, list) and len(xz) >= 3):
        raise ValueError("Provide xy_contour and xz_contour as 2D coordinate lists (>= 3 points each)")

    from shapely.geometry import Polygon

    ys = [p[1] for p in xy]
    zs = [p[1] for p in xz]
    span_z = max(abs(max(zs) - min(zs)), 1.0) * 1.2
    span_y = max(abs(max(ys) - min(ys)), 1.0) * 1.2

    # buffer(0) repairs minor self-intersections before extrusion.
    poly_xy = Polygon(xy).buffer(0)
    poly_xz = Polygon(xz).buffer(0)
    if poly_xy.is_empty or poly_xz.is_empty:
        return {"ok": False, "error": "Invalid self-intersecting or empty contour polygon"}

    mesh_xy = trimesh.creation.extrude_polygon(poly_xy, height=span_z)
    mesh_xy.apply_translation([0.0, 0.0, -span_z * 0.5])

    mesh_xz = trimesh.creation.extrude_polygon(poly_xz, height=span_y)
    mesh_xz.apply_translation([0.0, 0.0, -span_y * 0.5])
    # Rotate XZ prism so its extrusion axis aligns with Y
    rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
    mesh_xz.apply_transform(rot)

    hull = trimesh.boolean.intersection([mesh_xy, mesh_xz], engine="manifold")
    stl_b64 = base64.b64encode(hull.export(file_type="stl")).decode("ascii") if body.get("include_stl", True) else None
    return {
        "ok": True,
        "watertight": bool(getattr(hull, "is_watertight", False)),
        "vertex_count": int(len(hull.vertices)),
        "face_count": int(len(hull.faces)),
        "bounds": hull.bounds.tolist(),
        "vertices": hull.vertices.tolist(),
        "faces": hull.faces.tolist(),
        "stl_base64": stl_b64,
    }
