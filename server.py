#!/usr/bin/env python3
"""Apps Backend — Shared Cloud Run API, CAD/CV Engine, and AI Proxy.

Serves static ES modules (with Windows-safe MIME types for `.js`, `.mjs`,
`.wasm`, `.glb`, and `.stl`) alongside a multi-app JSON/SSE REST API on
Cloud Run. Long-running CAD, validation, and photo-tracing tasks run in a
`ProcessPoolExecutor` managed by `JobManager` and stream progress via
Server-Sent Events (SSE).

Mounted route groups:
    GET  /api/health                  -> Service version and subsystem capabilities
    GET  /api/dvg/proxy/*             -> Cached OSINT/geospatial proxies (public)
    POST /api/dvg/gemini/*            -> Gemini OSINT & SSE global scan routes
    GET/POST /api/ultra-amp/chat/*    -> Session-token E2EE chat (legacy /api/retro-amp/chat/*)
    GET  /api/vision/calibration-mat  -> Printable 4-corner ArUco PNG mat (public)
    POST /api/vision/*                -> Hybrid detect, contour/DXF, optical flow, visual hull
    GET/POST /api/memory/*            -> AI Memory bridge (context, dispatch, milestone log)
    POST /api/retrieval/*             -> Local FastEmbed + BM25 + RRF embedding/search
    POST /api/ai/generate             -> Shared Gemini proxy with 404 model fallback
    POST /api/cad/*, /api/trace, /api/assembly/analyze, /api/validate/global,
         /api/propagate/footprint, /api/stock/*, /api/catalog/upsert
    POST /api/jobs/submit, GET /api/jobs/<id>, GET /api/jobs/<id>/stream
"""

import argparse
import base64
import hmac
import json
import os
import queue
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vision_analytics import (
    detect_objects_hybrid,
    extract_calibrated_contour,
    generate_calibration_mat_png,
    get_vision_capabilities,
    measure_frames_optical_flow,
    reconstruct_visual_hull,
)

import cad_engine
from cad_engine import compile_recipe, get_cad_capabilities
from global_validator import propagate_footprint_local, run_global_validation
from assembly_analyzer import analyze_assembly
from photo_segmentation import get_segmentation_capabilities, trace_photo_contour
from stock_audit import audit_and_repair
from visual_critic import critique_and_refine
from dvg_routes import handle_dvg_get, handle_dvg_post
from memory_bridge import build_memory_system_prefix, handle_memory_get, handle_memory_post
from stock_rag import build_stock_design_prompt, infer_stock_category, select_benchmarks
from retrieval_engine import embed_texts, get_retrieval_capabilities, hybrid_search
from ultra_amp_chat import get_ultra_amp_chat_capabilities, handle_ultra_amp_chat_get, handle_ultra_amp_chat_post


def _execute_job_worker(job_type: str, payload: dict) -> dict:
    """Dispatch an asynchronous job inside a `ProcessPoolExecutor` worker.

    Must remain a module-level function so `multiprocessing` can pickle it
    across spawn/fork worker processes.

    Args:
        job_type: Job kind (`compile_cad`, `validate_global`,
            `propagate_footprint`, or `trace_photo`).
        payload: JSON-serializable arguments for the selected job.

    Returns:
        Result dictionary produced by the target subsystem.

    Raises:
        ValueError: If `job_type` is not recognized.
    """
    if job_type == "compile_cad":
        return compile_recipe(
            payload.get("recipe", {}),
            output_dir=payload.get("output_dir", str(ROOT_DIR / "data" / "meshes")),
            formats=payload.get("formats", ["step", "glb", "stl"]),
        )
    if job_type == "validate_global":
        return run_global_validation(
            data_dir=payload.get("data_dir", str(ROOT_DIR / "data")),
            min_sidewall=float(payload.get("min_sidewall", 0.20)),
            max_workers=int(payload.get("workers", 4)),
        )
    if job_type == "propagate_footprint":
        return propagate_footprint_local(
            data_dir=payload.get("data_dir", str(ROOT_DIR / "data")),
            footprint_id=payload["footprintId"],
            source_model_id=payload.get("sourceModelId"),
        )
    if job_type == "trace_photo":
        return trace_photo_contour(
            image_path=payload["image_path"],
            datum_px=float(payload["datum_px"]),
            datum_real=float(payload["datum_real"]),
            origin_px=tuple(payload.get("origin_px", [0.0, 0.0])),
            plane=payload.get("plane", "xy"),
            backend=payload.get("backend", "auto"),
            simplify=float(payload.get("simplify", 0.015)),
            threshold=int(payload.get("threshold", 180)),
            invert=bool(payload.get("invert", False)),
            extract_depth=bool(payload.get("extract_depth", False)),
        )
    raise ValueError(f"Unsupported job type: {job_type}")


class JobManager:
    """Thread-safe async job registry backed by `ProcessPoolExecutor`.

    Maintains in-memory job records with a 30-minute eviction window and fans
    out state transitions to active SSE subscriber queues.
    """

    def __init__(self, max_workers: int = 4):
        """Initialize the worker pool and job state lock.

        Args:
            max_workers: Maximum number of concurrent worker processes (clamped >= 1).
        """
        self.max_workers = max(1, max_workers)
        self.pool = ProcessPoolExecutor(max_workers=self.max_workers)
        self._lock = threading.Lock()
        self._jobs = {}
        self._subscribers = {}

    def submit(self, job_type: str, payload: dict) -> dict:
        """Queue a background job and return its initial status record.

        Evicts stale job records older than 30 minutes before inserting the new
        entry to keep container memory bounded across long-lived instances.

        Args:
            job_type: Supported worker job identifier.
            payload: Serializable job payload dictionary.

        Returns:
            Shallow copy of the newly created job record.
        """
        job_id = uuid.uuid4().hex[:12]
        record = {
            "id": job_id,
            "type": job_type,
            "status": "queued",
            "progress": 0,
            "created_at": time.time(),
            "updated_at": time.time(),
            "result": None,
            "error": None,
        }
        with self._lock:
            cutoff = time.time() - 1800
            for old_id in [k for k, v in self._jobs.items() if v.get("updated_at", 0) < cutoff]:
                self._jobs.pop(old_id, None)
                self._subscribers.pop(old_id, None)
            self._jobs[job_id] = record
            self._subscribers[job_id] = []

        future = self.pool.submit(_execute_job_worker, job_type, payload)
        self._update(job_id, status="running", progress=15)

        def _done(fut):
            try:
                res = fut.result()
                self._update(job_id, status="completed", progress=100, result=res)
            except Exception as exc:
                self._update(job_id, status="failed", progress=100, error=str(exc))

        future.add_done_callback(_done)
        return dict(record)

    def _update(self, job_id: str, **fields):
        """Update a job record under lock and notify SSE subscribers non-blockingly."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            rec.update(fields)
            rec["updated_at"] = time.time()
            snapshot = dict(rec)
            subs = list(self._subscribers.get(job_id, []))
        # Push outside the lock so slow or disconnected SSE consumers never stall updates.
        for q in subs:
            try:
                q.put_nowait(snapshot)
            except queue.Full:
                pass

    def get(self, job_id: str):
        """Return a snapshot dict of `job_id`, or `None` if unknown/evicted."""
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec else None

    def subscribe(self, job_id: str):
        """Attach a bounded queue to receive SSE updates for `job_id`.

        Immediately seeds the queue with the current job snapshot so clients
        that connect after completion still receive the terminal event.

        Args:
            job_id: Target job identifier.

        Returns:
            A `queue.Queue` yielding job snapshots, or `None` if `job_id` does not exist.
        """
        q = queue.Queue(maxsize=32)
        with self._lock:
            if job_id not in self._jobs:
                return None
            self._subscribers.setdefault(job_id, []).append(q)
            q.put_nowait(dict(self._jobs[job_id]))
        return q

    def unsubscribe(self, job_id: str, q):
        """Remove a previously registered subscriber queue for `job_id`."""
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    def shutdown(self):
        """Stop accepting new jobs and cancel pending futures without blocking."""
        self.pool.shutdown(wait=False, cancel_futures=True)


JOB_MANAGER = None


class StudioHandler(SimpleHTTPRequestHandler):
    """Static ES-module server (Windows-safe MIME types) + JSON/SSE REST API."""

    # Override default MIME map because Windows registries often serve .js as text/plain,
    # which breaks strict ES module loading in browsers.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".wasm": "application/wasm",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".stl": "model/stl",
        ".step": "application/step",
        ".stp": "application/step",
        ".dxf": "application/dxf",
        ".json": "application/json; charset=utf-8",
    }

    ALLOWED_ORIGINS = {
        "https://distantvision85-svg.github.io",
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    }

    def end_headers(self):
        """Inject CORS, COOP/COEP isolation, and cache-control headers before flushing."""
        origin = (self.headers.get("Origin") or "").strip()
        extra_origins = [o.strip() for o in (os.environ.get("APPS_ALLOWED_ORIGINS", "") + "," + os.environ.get("GSS_ALLOWED_ORIGINS", "")).split(",") if o.strip()]
        allowed = {*self.ALLOWED_ORIGINS, "https://distantvision85-svg.github.io", *extra_origins}
        # Only permit arbitrary localhost ports during local development (K_SERVICE is set on Cloud Run).
        is_prod = bool(os.environ.get("K_SERVICE"))
        if origin in allowed or (not is_prod and origin.startswith(("http://localhost:", "http://127.0.0.1:"))):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        else:
            self.send_header("Access-Control-Allow-Origin", "https://distantvision85-svg.github.io")
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Chat-Token")
        # COOP + COEP enable SharedArrayBuffer for client-side WASM CAD/audio workers.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        if self.path.split("?")[0].endswith((".js", ".html", "/")):
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        """Respond to CORS preflight requests with HTTP 204."""
        self.send_response(204)
        self.end_headers()

    def _send_json(self, obj: dict, status: int = 200):
        """Serialize `obj` as UTF-8 JSON and write the HTTP response."""
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        """Read and parse the request body as JSON, enforcing a 25 MB size cap.

        Returns:
            Parsed JSON dictionary (defaults to `{}` on empty bodies).

        Raises:
            ValueError: If `Content-Length` exceeds 25 MB or JSON decoding fails.
        """
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 25 * 1024 * 1024:
            raise ValueError("Payload exceeds 25 MB limit")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _check_basic_auth(self) -> bool:
        """Enforce HTTP Basic or Bearer token authentication for protected routes.

        Fails closed with HTTP 503 on Cloud Run (`K_SERVICE` set) whenever both
        `GSS_AUTH_PASS` and `GSS_API_TOKEN` are unset, unless explicitly
        overridden with `GSS_ALLOW_UNAUTHENTICATED=1`. Uses constant-time
        `hmac.compare_digest` for all secret comparisons.

        Returns:
            `True` if the request is authorized; `False` after sending a 401 or 503 response.
        """
        expected_pass = os.environ.get("GSS_AUTH_PASS", "").strip()
        expected_token = os.environ.get("GSS_API_TOKEN", "").strip()
        if not expected_pass and not expected_token:
            if os.environ.get("K_SERVICE") and os.environ.get("GSS_ALLOW_UNAUTHENTICATED", "") != "1":
                print("ERROR: GSS_AUTH_PASS and GSS_API_TOKEN are unset in production; rejecting request.", flush=True)
                self.send_response(503)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Server authentication not configured")
                return False
            return True
        expected_user = os.environ.get("GSS_AUTH_USER", "admin")
        auth = self.headers.get("Authorization", "")
        if expected_token and auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), expected_token):
            return True
        if expected_pass and auth.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
                user, _, pwd = decoded.partition(":")
                if hmac.compare_digest(user, expected_user) and hmac.compare_digest(pwd, expected_pass):
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Apps Backend", charset="UTF-8"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Authentication required")
        return False

    def do_GET(self):
        """Route GET requests across public endpoints, authenticated APIs, and static files."""
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/api/health":
            return self._send_json({
                "status": "ok",
                "vision": get_vision_capabilities(),
                "service": "apps-backend",
                "version": "71.3.9",
                "workers": JOB_MANAGER.max_workers if JOB_MANAGER else 0,
                "cad": get_cad_capabilities(),
                "segmentation": get_segmentation_capabilities(),
                "retrieval": get_retrieval_capabilities(),
                "ultra_amp_chat": get_ultra_amp_chat_capabilities(),
            })
        # Public/self-authenticated routes bypass Basic/Bearer auth below.
        if path.startswith("/api/dvg/proxy/"):
            return handle_dvg_get(self, path, parsed.query)
        if path.startswith("/api/ultra-amp/chat/") or path.startswith("/api/retro-amp/chat/"):
            return handle_ultra_amp_chat_get(self, path, parsed.query)

        if path == "/api/vision/calibration-mat":
            qs = parse_qs(parsed.query)
            try:
                w_mm = float(qs.get("width_mm", ["200"])[0])
                h_mm = float(qs.get("height_mm", ["140"])[0])
                m_mm = float(qs.get("marker_mm", ["24"])[0])
                dpi = int(qs.get("dpi", ["150"])[0])
            except (ValueError, TypeError):
                return self._send_json({"ok": False, "error": "Invalid numeric query parameter"}, status=400)
            png = generate_calibration_mat_png(w_mm, h_mm, m_mm, dpi)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Disposition", f'inline; filename="aruco-mat-{int(w_mm)}x{int(h_mm)}mm.png"')
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)
            return
        if not self._check_basic_auth():
            return

        if path.startswith("/api/memory/"):
            return handle_memory_get(self, path, parsed.query)

        if path.startswith("/api/jobs/") and path.endswith("/stream"):
            job_id = path.split("/")[3]
            return self._stream_job_sse(job_id)

        if path.startswith("/api/jobs/"):
            job_id = path.split("/")[3]
            rec = JOB_MANAGER.get(job_id) if JOB_MANAGER else None
            if not rec:
                return self._send_json({"error": f"Job not found: {job_id}"}, status=404)
            return self._send_json(rec)

        return super().do_GET()

    def _stream_job_sse(self, job_id: str):
        """Stream job status snapshots as Server-Sent Events until completion or disconnect."""
        q = JOB_MANAGER.subscribe(job_id) if JOB_MANAGER else None
        if q is None:
            return self._send_json({"error": f"Job not found: {job_id}"}, status=404)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                try:
                    event = q.get(timeout=15.0)
                    chunk = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if event.get("status") in ("completed", "failed"):
                        break
                except queue.Empty:
                    # Emit SSE comment keepalive so Cloud Run/proxies don't drop idle streams.
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            JOB_MANAGER.unsubscribe(job_id, q)

    def do_POST(self):
        """Route POST requests to chat, memory, DVG, CAD, vision, retrieval, and AI handlers."""
        parsed = urlparse(self.path)
        path = parsed.path
        # Ultra-Amp chat enforces its own per-device X-Chat-Token session auth.
        if path.startswith("/api/ultra-amp/chat/") or path.startswith("/api/retro-amp/chat/"):
            try:
                body = self._read_json()
            except Exception as exc:
                return self._send_json({"ok": False, "error": f"Invalid JSON payload: {exc}"}, status=400)
            try:
                return handle_ultra_amp_chat_post(self, path, body)
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, status=500)
        if not self._check_basic_auth():
            return
        try:
            body = self._read_json()
        except Exception as exc:
            return self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)

        try:
            if path.startswith("/api/memory/"):
                return handle_memory_post(self, path, body)

            if path.startswith("/api/dvg/gemini/"):
                return handle_dvg_post(self, path, body)

            if path == "/api/assembly/analyze":
                return self._send_json(analyze_assembly(body.get("model", {}), body.get("params"), body.get("steelOffset")))

            if path == "/api/trace":
                return self._handle_trace(body)

            if path == "/api/cad/union":
                import trimesh, numpy as np
                raw_meshes = body.get("meshes") or []
                tms = [trimesh.Trimesh(vertices=np.asarray(m["vertices"], dtype=float), faces=np.asarray(m["faces"], dtype=int), process=True) for m in raw_meshes if m.get("vertices") and m.get("faces")]
                if not tms:
                    return self._send_json({"ok": False, "error": "No meshes provided"}, 422)
                try:
                    unioned = trimesh.boolean.union(tms, engine="manifold") if len(tms) > 1 else tms[0]
                except Exception:
                    unioned = trimesh.util.concatenate(tms)
                return self._send_json({
                    "ok": True,
                    "watertight": bool(getattr(unioned, "is_watertight", False)),
                    "vertices": unioned.vertices.tolist(),
                    "faces": unioned.faces.tolist()
                })

            if path == "/api/cad/boolean":
                stock_mesh = body.get("stock") or {}
                cutters = body.get("cutters") or []
                result = cad_engine.boolean_subtract_meshes(stock_mesh, cutters)
                return self._send_json(result, 200 if result.get("ok") else 422)

            if path == "/api/cad/compile":
                if body.get("async"):
                    job = JOB_MANAGER.submit("compile_cad", body)
                    return self._send_json(job, status=202)
                result = compile_recipe(
                    body.get("recipe", {}),
                    output_dir=body.get("output_dir", str(ROOT_DIR / "data" / "meshes")),
                    formats=body.get("formats", ["step", "glb", "stl"]),
                )
                if body.get("inline_glb"):
                    gp = (result.get("exported") or {}).get("glb") or (result.get("exported") or {}).get("glb_preview")
                    if gp and Path(gp).exists():
                        result["glb_base64"] = base64.b64encode(Path(gp).read_bytes()).decode("ascii")
                return self._send_json(result)

            if path == "/api/validate/global":
                if isinstance(body.get("stock_spec"), dict):
                    return self._send_json(audit_and_repair(body["stock_spec"], body.get("action_datums") or {}, auto_repair=bool(body.get("auto_repair", True))))
                if body.get("async", True):
                    job = JOB_MANAGER.submit("validate_global", body)
                    return self._send_json(job, status=202)
                result = run_global_validation(
                    data_dir=body.get("data_dir", str(ROOT_DIR / "data")),
                    min_sidewall=float(body.get("min_sidewall", 0.20)),
                )
                return self._send_json(result)

            if path == "/api/propagate/footprint":
                if not body.get("footprintId"):
                    return self._send_json({"error": "Missing footprintId"}, status=400)
                if body.get("async"):
                    job = JOB_MANAGER.submit("propagate_footprint", body)
                    return self._send_json(job, status=202)
                result = propagate_footprint_local(
                    data_dir=body.get("data_dir", str(ROOT_DIR / "data")),
                    footprint_id=body["footprintId"],
                    source_model_id=body.get("sourceModelId"),
                )
                return self._send_json(result)

            if path == "/api/ai/generate":
                import urllib.request as _ureq, urllib.error as _uerr
                api_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if not api_key:
                    return self._send_json({"ok": False, "error": "GEMINI_API_KEY not configured on Cloud Run"}, status=503)
                model = str(body.get("model") or "gemini-2.5-flash").strip()
                prompt = str(body.get("prompt") or "").strip()
                contents = body.get("contents")
                if not contents and not prompt:
                    return self._send_json({"ok": False, "error": "Missing prompt or contents"}, status=400)
                parts = [{"text": prompt}] if prompt else []
                if body.get("imageBase64"):
                    parts.insert(0, {"inline_data": {"mime_type": str(body.get("mimeType") or "image/jpeg"), "data": str(body["imageBase64"])}})
                req_body = {"contents": contents if contents else [{"parts": parts}]}
                mem_prefix = build_memory_system_prefix(str(body.get("appId") or body.get("app") or ""), prompt) if body.get("useMemory") else ""
                if mem_prefix or body.get("systemInstruction"):
                    si = body.get("systemInstruction")
                    if isinstance(si, dict):
                        req_body["systemInstruction"] = si
                    else:
                        req_body["systemInstruction"] = {"parts": [{"text": f"{mem_prefix}{str(si or '')}".strip()}]}
                if isinstance(body.get("generationConfig"), dict):
                    req_body["generationConfig"] = body["generationConfig"]
                def _call_ai_gemini(m):
                    req = _ureq.Request(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}",
                        data=json.dumps(req_body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    return json.loads(_ureq.urlopen(req, timeout=45).read().decode("utf-8"))
                try:
                    try:
                        g_res = _call_ai_gemini(model)
                    except _uerr.HTTPError as he404:
                        # Auto-fallback to the newest available Gemini Flash model if a pinned slug is retired.
                        if he404.code != 404:
                            raise
                        ml = json.loads(_ureq.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=15).read().decode()).get("models", [])
                        cands_m = [x["name"].split("/")[-1] for x in ml if "generateContent" in (x.get("supportedGenerationMethods") or []) and "gemini" in x.get("name", "")]
                        flash_m = [m for m in cands_m if "flash" in m and "lite" not in m and "tts" not in m and "image" not in m and "live" not in m] or cands_m
                        if not flash_m:
                            raise
                        model = flash_m[-1]
                        g_res = _call_ai_gemini(model)
                    text = ""
                    cands = g_res.get("candidates") or []
                    if cands:
                        parts = (cands[0].get("content") or {}).get("parts") or []
                        text = "".join(p.get("text", "") for p in parts)
                    return self._send_json({"ok": True, "model": model, "text": text, "raw": g_res})
                except _uerr.HTTPError as he:
                    return self._send_json({"ok": False, "error": f"Gemini HTTP {he.code}", "detail": he.read().decode("utf-8", "replace")[:400]}, status=502)

            if path == "/api/stock/critique":
                spec = body.get("spec")
                if not isinstance(spec, dict):
                    return self._send_json({"ok": False, "error": "Missing spec"}, status=400)
                datums = body.get("action_datums") or {}
                comp = compile_recipe({**datums, "stock_spec": spec}, output_dir=str(ROOT_DIR / "data" / "meshes"), formats=["stl"])
                mp = (comp.get("exported") or {}).get("stl")
                return self._send_json(critique_and_refine(spec, datums, mp or "", model=str(body.get("model") or "gemini-3.5-flash-lite")))

            if path == "/api/stock/audit":
                if not isinstance(body.get("spec"), dict):
                    return self._send_json({"ok": False, "error": "Missing spec object"}, status=400)
                return self._send_json(audit_and_repair(body["spec"], body.get("action_datums") or {}, auto_repair=bool(body.get("auto_repair", True))))

            if path == "/api/stock/design":
                import urllib.request as _ureq, urllib.error as _uerr
                api_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if not api_key:
                    return self._send_json({"ok": False, "error": "GEMINI_API_KEY not configured"}, status=503)
                prompt = str(body.get("prompt") or "").strip()
                if not prompt:
                    return self._send_json({"ok": False, "error": "Missing prompt"}, status=400)
                model = str(body.get("model") or "gemini-3.5-flash-lite").strip()
                datums = body.get("action_datums") if isinstance(body.get("action_datums"), dict) else {}
                cat = infer_stock_category(prompt, body.get("category"))
                benches = select_benchmarks(cat, prompt, limit=int(body.get("max_benchmarks", 3)))
                si, up = build_stock_design_prompt(prompt, cat, datums, benches)
                rb = {"systemInstruction": {"parts": [{"text": si}]}, "contents": [{"parts": [{"text": up}]}], "generationConfig": {"responseMimeType": "application/json"}}
                def _call_gemini(m):
                    r = _ureq.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}", data=json.dumps(rb).encode(), headers={"Content-Type": "application/json"}, method="POST")
                    return json.loads(_ureq.urlopen(r, timeout=45).read().decode())
                try:
                    try:
                        gr = _call_gemini(model)
                    except _uerr.HTTPError as he404:
                        if he404.code != 404:
                            raise
                        ml = json.loads(_ureq.urlopen(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=15).read().decode()).get("models", [])
                        cands_m = [x["name"].split("/")[-1] for x in ml if "generateContent" in (x.get("supportedGenerationMethods") or []) and "gemini" in x.get("name", "")]
                        flash_m = [m for m in cands_m if "flash" in m and "lite" not in m and "tts" not in m and "image" not in m and "live" not in m] or cands_m
                        if not flash_m:
                            raise
                        model = flash_m[-1]
                        gr = _call_gemini(model)
                    parts = (((gr.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                    raw_t = "".join(pt.get("text", "") for pt in parts).strip()
                    aud = audit_and_repair(json.loads(raw_t), datums, auto_repair=bool(body.get("auto_repair", True)))
                    return self._send_json({"ok": aud["ok"], "model": model, "category": cat, "benchmarks_used": [b.get("id") for b in benches], "spec": aud["spec"], "audit": {"ok": aud["ok"], "errors": aud["errors"], "repairs": aud["repairs"]}})
                except json.JSONDecodeError as je:
                    return self._send_json({"ok": False, "error": f"Invalid JSON: {je}", "raw_text": raw_t[:500]}, status=502)
                except _uerr.HTTPError as he:
                    return self._send_json({"ok": False, "error": f"Gemini HTTP {he.code}", "detail": he.read().decode("utf-8", "replace")[:400]}, status=502)

            if path == "/api/catalog/upsert":
                import re as _re, urllib.request as _ureq, urllib.error as _uerr
                make = str(body.get("make") or "").strip()
                model = str(body.get("model") or "").strip()
                caliber = str(body.get("caliber") or "").strip()
                if not make or not model:
                    return self._send_json({"ok": False, "error": "Missing required fields: make and model"}, status=400)
                raw_id = str(body.get("id") or f"{make}_{model}").lower()
                mid = _re.sub(r"[^a-z0-9]+", "_", raw_id).strip("_")
                entry = dict(body)
                entry.update({
                    "id": mid,
                    "make": make,
                    "model": model,
                    "caliber": caliber or "TBD",
                    "category": str(body.get("category") or "Modern Centerfire Bolt").strip(),
                    "actionFamily": str(body.get("actionFamily") or "turn_bolt").strip(),
                    "footprintId": str(body.get("footprintId") or "CUSTOM").strip(),
                    "fidelity_status": str(body.get("fidelity_status") or "needs_trace").strip(),
                })
                gh_token = os.environ.get("GITHUB_SYNC_TOKEN", "").strip()
                gh_repo = os.environ.get("GITHUB_SYNC_REPO", "distantvision85-svg/gun-smith-studio").strip()
                gh_branch = os.environ.get("GITHUB_SYNC_BRANCH", "main").strip()
                if not gh_token:
                    return self._send_json({"ok": False, "error": "GITHUB_SYNC_TOKEN not configured on Cloud Run"}, status=503)
                api_url = f"https://api.github.com/repos/{gh_repo}/contents/data/models/{mid}.json"
                gh_headers = {
                    "Authorization": f"Bearer {gh_token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "GunSmithStudio-CloudRun/1.0",
                }
                existing_sha = None
                try:
                    get_req = _ureq.Request(f"{api_url}?ref={gh_branch}", headers=gh_headers)
                    existing_sha = json.loads(_ureq.urlopen(get_req, timeout=10).read().decode()).get("sha")
                except _uerr.HTTPError as he:
                    if he.code != 404:
                        raise
                content_b64 = base64.b64encode((json.dumps(entry, indent=2) + "\n").encode("utf-8")).decode("ascii")
                put_payload = {
                    "message": f"Catalog upsert: {make} {model} ({mid})",
                    "content": content_b64,
                    "branch": gh_branch,
                }
                if existing_sha:
                    put_payload["sha"] = existing_sha
                put_req = _ureq.Request(
                    api_url,
                    data=json.dumps(put_payload).encode("utf-8"),
                    headers={**gh_headers, "Content-Type": "application/json"},
                    method="PUT",
                )
                put_res = json.loads(_ureq.urlopen(put_req, timeout=15).read().decode())
                return self._send_json({
                    "ok": True,
                    "id": mid,
                    "path": f"data/models/{mid}.json",
                    "commit": put_res.get("commit", {}).get("sha"),
                })

            if path == "/api/retrieval/embed":
                res = embed_texts(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            if path == "/api/retrieval/search":
                res = hybrid_search(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            if path == "/api/jobs/submit":
                job_type = body.get("type")
                if not job_type:
                    return self._send_json({"error": "Missing job type"}, status=400)
                job = JOB_MANAGER.submit(job_type, body.get("payload", {}))
                return self._send_json(job, status=202)

            if path == "/api/vision/detect":
                res = detect_objects_hybrid(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            if path == "/api/vision/contour":
                res = extract_calibrated_contour(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            if path == "/api/vision/measure-frames":
                res = measure_frames_optical_flow(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            if path == "/api/vision/visual-hull":
                res = reconstruct_visual_hull(body)
                return self._send_json(res, status=200 if res.get("ok") else 422)

            return self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=500)

    def _handle_trace(self, body: dict):
        """Decode an uploaded or local image and run calibrated contour tracing.

        Writes base64 uploads to a temporary PNG file and guarantees cleanup in
        a `finally` block so Cloud Run's ephemeral `/tmp` filesystem does not fill up.
        """
        temp_path = None
        try:
            image_path = body.get("image_path")
            if not image_path and body.get("image_base64"):
                b64 = body["image_base64"]
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                fd, temp_path = tempfile.mkstemp(suffix=".png", prefix="gss_trace_")
                with os.fdopen(fd, "wb") as f:
                    f.write(base64.b64decode(b64))
                image_path = temp_path

            if not image_path or not os.path.exists(image_path):
                return self._send_json({"error": "Provide a valid image_path or image_base64"}, status=400)

            result = trace_photo_contour(
                image_path=image_path,
                datum_px=float(body.get("datum_px", 100.0)),
                datum_real=float(body.get("datum_real", 1.0)),
                origin_px=tuple(body.get("origin_px", [0.0, 0.0])),
                plane=body.get("plane", "xy"),
                backend=body.get("backend", "auto"),
                simplify=float(body.get("simplify", 0.015)),
                threshold=int(body.get("threshold", 180)),
                invert=bool(body.get("invert", False)),
                extract_depth=bool(body.get("extract_depth", False)),
            )
            return self._send_json(result)
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


def main():
    """Parse CLI arguments, initialize `JobManager`, and run the HTTP server."""
    global JOB_MANAGER
    ap = argparse.ArgumentParser(description="Gun-Smith Studio v70 Backend Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    os.chdir(ROOT_DIR)
    JOB_MANAGER = JobManager(max_workers=args.workers)
    httpd = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    if not os.environ.get("GSS_AUTH_PASS", "").strip():
        print("WARNING: GSS_AUTH_PASS is unset; production Cloud Run requests will fail closed unless configured.", flush=True)
    print(f"Gun-Smith Studio v70 Server running on http://{args.host}:{args.port} ({args.workers} workers)")
    print("Capabilities:", json.dumps({"cad": get_cad_capabilities(), "segmentation": get_segmentation_capabilities()}))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        JOB_MANAGER.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
