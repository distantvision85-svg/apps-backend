#!/usr/bin/env python3
"""Gun-Smith Studio Photo Segmentation & Depth Relief Pipeline.

Automatic segmentation backend cascade:
    1. SAM 2 (`sam2` + `SAM2_CHECKPOINT`) -> highest accuracy foreground matting.
    2. BiRefNet via `rembg` (ONNX)        -> zero-threshold matting for wood & blued steel.
    3. OpenCV CLAHE + GrabCut + Contours  -> zero-ML computer-vision fallback.
    4. PIL grayscale threshold            -> minimal dependency fallback.

Optional: Depth Anything V2 surface-relief profile sampling for cheekpiece and
stock lofting when `transformers` + `torch` are installed.
"""

import importlib.util
import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


def _has_module(name: str) -> bool:
    """Return `True` if Python module `name` is installed without importing it."""
    return importlib.util.find_spec(name) is not None


def get_segmentation_capabilities() -> dict:
    """Report installed photo-segmentation and depth-estimation backends for `/api/health`."""
    return {
        "sam2": _has_module("sam2"),
        "rembg_birefnet": _has_module("rembg"),
        "opencv": _has_module("cv2"),
        "depth_anything_v2": _has_module("transformers") and _has_module("torch"),
    }


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Simplify a 2D polyline using Ramer-Douglas-Peucker within tolerance `eps`."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    vec = end - start
    length = float(np.linalg.norm(vec))
    if length < 1e-9:
        dists = np.linalg.norm(points - start, axis=1)
    else:
        dists = np.abs(vec[0] * (start[1] - points[:, 1]) - vec[1] * (start[0] - points[:, 0])) / length
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _mask_with_rembg(image_path: str) -> np.ndarray:
    """Segment foreground via `rembg` (preferring `birefnet-general`, falling back to `u2net`)."""
    from rembg import new_session, remove

    with open(image_path, "rb") as f:
        raw = f.read()
    # Prefer birefnet-general when cached, gracefully fall back to default u2net
    try:
        session = new_session("birefnet-general")
        out = remove(raw, session=session, only_mask=True)
    except Exception:
        out = remove(raw, only_mask=True)

    import io
    mask_img = Image.open(io.BytesIO(out)).convert("L")
    return (np.array(mask_img) > 127).astype(np.uint8)


def _mask_with_sam2(image_path: str) -> np.ndarray:
    """Run SAM 2 with a 4%-inset center-box foreground prompt when `SAM2_CHECKPOINT` is set."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ckpt = os.environ.get("SAM2_CHECKPOINT", "")
    cfg = os.environ.get("SAM2_CONFIG", "sam2_hiera_s.yaml")
    if not ckpt or not os.path.exists(ckpt):
        raise RuntimeError("SAM2_CHECKPOINT env var not configured.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2(cfg, ckpt, device=device)
    predictor = SAM2ImagePredictor(model)

    rgb = np.array(Image.open(image_path).convert("RGB"))
    h, w = rgb.shape[:2]
    predictor.set_image(rgb)
    box = np.array([int(w * 0.04), int(h * 0.04), int(w * 0.96), int(h * 0.96)])
    masks, scores, _ = predictor.predict(box=box[None, :], multimask_output=True)
    best = masks[int(np.argmax(scores))]
    return (best > 0).astype(np.uint8)


def _mask_with_opencv(image_path: str, threshold: int = 180, invert: bool = False) -> np.ndarray:
    """Segment foreground using LAB CLAHE contrast enhancement + GrabCut with threshold fallback."""
    import cv2

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # CLAHE contrast boost for blued steel / walnut grain separation
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    h, w = enhanced.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    rect = (max(2, int(w * 0.03)), max(2, int(h * 0.03)), max(4, int(w * 0.94)), max(4, int(h * 0.94)))

    try:
        cv2.grabCut(enhanced, mask, rect, bg_model, fg_model, 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
        if fg.sum() > (h * w * 0.01):
            return fg
    except Exception:
        pass

    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return ((gray > threshold) if invert else (gray < threshold)).astype(np.uint8)


def _mask_with_pil_threshold(image_path: str, threshold: int = 180, invert: bool = False) -> np.ndarray:
    """Generate a binary foreground mask via simple PIL grayscale thresholding."""
    arr = np.array(Image.open(image_path).convert("L"))
    return ((arr > threshold) if invert else (arr < threshold)).astype(np.uint8)


def _extract_largest_contour_px(mask: np.ndarray) -> np.ndarray:
    """Extract the largest external contour in pixel coordinates `(x, y)`.

    Uses OpenCV `findContours` when available, otherwise traces 4-connected
    boundary pixels via nearest-neighbor chaining in pure NumPy.
    """
    if _has_module("cv2"):
        import cv2
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.empty((0, 2), dtype=float)
        largest = max(contours, key=cv2.contourArea)
        return largest.reshape(-1, 2).astype(float)

    # Pure-NumPy border-pixel fallback
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
    edges = np.argwhere(
        (padded[1:-1, 1:-1] == 1)
        & (
            (padded[:-2, 1:-1] == 0)
            | (padded[2:, 1:-1] == 0)
            | (padded[1:-1, :-2] == 0)
            | (padded[1:-1, 2:] == 0)
        )
    )
    if len(edges) == 0:
        return np.empty((0, 2), dtype=float)
    pts = edges[:, ::-1].astype(float)
    visited = np.zeros(len(pts), dtype=bool)
    ordered = [pts[0]]
    visited[0] = True
    for _ in range(len(pts) - 1):
        cur = ordered[-1]
        dists = np.sum((pts - cur) ** 2, axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] > 16.0:
            break
        visited[nxt] = True
        ordered.append(pts[nxt])
    return np.array(ordered)


def extract_relief_profile(image_path: str, mask: np.ndarray, stations: int = 12) -> Optional[List[dict]]:
    """Sample normalized relative surface relief along X using Depth Anything V2.

    Args:
        image_path: Path to the source RGB image.
        mask: Binary foreground mask (`1` = part).
        stations: Number of evenly spaced X sample columns.

    Returns:
        List of `{"u": float, "relative_relief": float}` samples, or `None` if
        depth estimation dependencies are unavailable or inference fails.
    """
    if not (_has_module("transformers") and _has_module("torch")):
        return None
    try:
        from transformers import pipeline
        pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
        depth_out = pipe(Image.open(image_path).convert("RGB"))
        depth_arr = np.array(depth_out["depth"], dtype=float)
        ys, xs = np.where(mask > 0)
        if len(xs) < 10:
            return None
        x_min, x_max = int(xs.min()), int(xs.max())
        d_vals = depth_arr[mask > 0]
        d_lo, d_hi = float(np.percentile(d_vals, 5)), float(np.percentile(d_vals, 95))
        span = max(1e-6, d_hi - d_lo)

        samples = []
        for i in range(stations):
            u = i / max(1, stations - 1)
            col = int(round(x_min + u * (x_max - x_min)))
            col_mask = mask[:, col] > 0
            if not np.any(col_mask):
                continue
            rel_depth = float(np.median(depth_arr[col_mask, col]) - d_lo) / span
            samples.append({"u": round(u, 3), "relative_relief": round(max(0.0, min(1.0, rel_depth)), 4)})
        return samples
    except Exception:
        return None


def trace_photo_contour(
    image_path: str,
    datum_px: float,
    datum_real: float,
    origin_px: Tuple[float, float] = (0.0, 0.0),
    plane: str = "xy",
    backend: str = "auto",
    simplify: float = 0.015,
    threshold: int = 180,
    invert: bool = False,
    extract_depth: bool = False,
) -> dict:
    """Segment a foreground component, calibrate its contour, and optionally sample depth relief.

    Args:
        image_path: Local path to the image file.
        datum_px: Pixel length corresponding to `datum_real`.
        datum_real: Physical length in real-world units (typically inches).
        origin_px: `(x, y)` pixel coordinates of the CAD origin.
        plane: Target CAD plane (`"xy"` -> `outer_contour`, `"xz"` -> `top_contour`).
        backend: `"auto"` or explicit backend (`"sam2"`, `"rembg"`, `"opencv"`, `"pil"`).
        simplify: Ramer-Douglas-Peucker tolerance in real-world units.
        threshold: Grayscale threshold for OpenCV/PIL fallback masking.
        invert: Invert foreground polarity for light objects on dark backgrounds.
        extract_depth: When `True`, attach Depth Anything V2 relief samples.

    Returns:
        Dict with `backend`, `plane`, `scale_unit_per_px`, `point_count`,
        contour coordinates (`outer_contour` or `top_contour`), and optional `relief_profile`.

    Raises:
        ValueError: If fewer than 3 contour points are detected.
    """
    used_backend = backend
    mask = None

    order = [backend] if backend != "auto" else ["sam2", "rembg", "opencv", "pil"]
    for candidate in order:
        try:
            if candidate == "sam2" and _has_module("sam2"):
                mask = _mask_with_sam2(image_path)
                used_backend = "sam2"
                break
            if candidate in ("rembg", "birefnet") and _has_module("rembg"):
                mask = _mask_with_rembg(image_path)
                used_backend = "rembg_birefnet"
                break
            if candidate == "opencv" and _has_module("cv2"):
                mask = _mask_with_opencv(image_path, threshold=threshold, invert=invert)
                used_backend = "opencv_grabcut"
                break
            if candidate == "pil":
                mask = _mask_with_pil_threshold(image_path, threshold=threshold, invert=invert)
                used_backend = "pil_threshold"
                break
        except Exception:
            continue

    if mask is None:
        mask = _mask_with_pil_threshold(image_path, threshold=threshold, invert=invert)
        used_backend = "pil_threshold"

    raw_pts = _extract_largest_contour_px(mask)
    if len(raw_pts) < 3:
        raise ValueError("No foreground contour detected; check image contrast, threshold, or invert flag.")

    scale = float(datum_real) / float(datum_px)
    ox, oy = float(origin_px[0]), float(origin_px[1])
    real_pts = np.column_stack([(raw_pts[:, 0] - ox) * scale, (oy - raw_pts[:, 1]) * scale])
    simplified = _rdp(real_pts, simplify)
    coords = [[round(float(x), 4), round(float(y), 4)] for x, y in simplified]

    key = "top_contour" if plane == "xz" else "outer_contour"
    result = {
        "backend": used_backend,
        "plane": plane,
        "scale_unit_per_px": round(scale, 6),
        "point_count": len(coords),
        key: coords,
    }
    if extract_depth:
        result["relief_profile"] = extract_relief_profile(image_path, mask)
    return result
