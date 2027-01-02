# Apps Backend

Shared Cloud Run REST/SSE API, CAD/CV compute engine, local hybrid retrieval service, E2EE chat relay, and Gemini AI proxy serving GitHub Pages web apps under `https://distantvision85-svg.github.io/`.

- **Live Base URL:** `https://apps-backend-659234514529.us-west1.run.app`
- **Health Check:** `GET /api/health`
- **Current Version:** `71.3.9`

## Architecture & Module Layout

| Path | Responsibility |
| --- | --- |
| `server.py` | Multi-threaded HTTP/SSE server (`StudioHandler`), `ProcessPoolExecutor` job queue (`JobManager`), CORS/COOP/COEP headers, Basic/Bearer auth gate, and route dispatcher. |
| `scripts/cad_engine.py` | `build123d` OpenCASCADE B-Rep compiler (STEP/STL/GLB/LOD), pure-Python STL loft fallback, and `manifold3d` watertight mesh boolean subtraction. |
| `scripts/stock_sculpt.py` | Stage-2 organic stock sculpt ops (cheek flats, cheekpiece/shadowline, vintage hardware) and modern prismatic CNC chassis builder. |
| `scripts/stock_audit.py` | Deterministic CAD & gunsmithing rule validator and auto-repair engine (`vintage`, `traditional`, `modern`). |
| `scripts/stock_rag.py` | Category inference, RAG benchmark selection, and schema-grounded Gemini prompt builder for AI Stock Designer. |
| `scripts/visual_critic.py` | CPU-only 2x2 orthographic/isometric STL renderer + Gemini Vision rubric critique with bounded parameter refinement. |
| `scripts/assembly_analyzer.py` | Receiver/forend sidewall clearance and kinematic chain fitment analyzer. |
| `scripts/global_validator.py` | Parallel catalog validator (`ProcessPoolExecutor`), footprint contour propagator, and optional Apps Script queue sync worker. |
| `scripts/photo_segmentation.py` | Automatic foreground segmentation cascade (SAM 2 -> BiRefNet/`rembg` -> OpenCV GrabCut -> PIL) + optional Depth Anything V2 relief sampling. |
| `scripts/vision_analytics.py` | Printable ArUco calibration mats, 4-corner perspective rectification, calibrated JSON/SVG/R12 DXF contours, hybrid Gemini+OpenCV object detection, Lucas-Kanade optical flow, and 2-view Visual Hull 3D reconstruction. |
| `scripts/retrieval_engine.py` | CPU-only FastEmbed ONNX (`BAAI/bge-small-en-v1.5`) + Okapi BM25 + RRF fusion + optional cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) with 384-dim BLAKE2b hash fallback and 300s init retry cooldown. |
| `scripts/memory_bridge.py` | TTL-cached bridge to the AI Memory Apps Script web app (`/api/memory/*`) and system-instruction context injector for `/api/ai/generate`. |
| `scripts/dvg_routes.py` | Rate-limit-aware cached OSINT proxies (`/api/dvg/proxy/*`) and Gemini OSINT / SSE global scan routes (`/api/dvg/gemini/*`). |
| `scripts/ultra_amp_chat.py` | Hardened SQLite WAL chat & E2EE DM relay (`/api/ultra-amp/chat/*` + `/api/retro-amp/chat/*` legacy alias) with SHA-256-hashed 256-bit `X-Chat-Token` session auth, EC P-256 public-key directory, and sliding-window rate limiting. |
| `scripts/build_benchmarks.py` | Offline generator and strict audit verifier for `data/stock_benchmarks.json`. |
| `tests/test_server.py` | `unittest` integration suite covering `/api/health`, `/favicon.ico`, query validation, Cloud Run fail-closed auth, and Bearer token enforcement. |

## API Endpoints

### Public & Self-Authenticated Routes
- `GET /api/health` — Service version, worker count, and live capabilities across CAD, vision, segmentation, retrieval, and chat.
- `GET /favicon.ico` — Returns `204 No Content`.
- `GET /api/vision/calibration-mat?width_mm=200&height_mm=140&marker_mm=24&dpi=150` — Printable 4-corner `DICT_4X4_50` ArUco PNG mat.
- `GET /api/dvg/proxy/{celestrak,opensky,rainviewer,gdelt,openaq}` — Cached geospatial/telemetry feeds with rate-limit backoff and static fallbacks.
- `GET/POST /api/ultra-amp/chat/*` (legacy alias `/api/retro-amp/chat/*`) — `health`, `rooms`, `register`, `presence`, `rooms/create`, `messages`, and `dms` (authenticated endpoints enforce per-device `X-Chat-Token`).

### Protected Routes (HTTP Basic or Bearer Token)
- **Async Jobs:** `POST /api/jobs/submit`, `GET /api/jobs/<id>`, `GET /api/jobs/<id>/stream` (SSE).
- **AI & Memory:** `POST /api/ai/generate` (with 404 model fallback and optional `useMemory`), `GET /api/memory/{ping,context}`, `POST /api/memory/{dispatch,log}`.
- **Local Retrieval:** `POST /api/retrieval/embed`, `POST /api/retrieval/search`.
- **DVG Intelligence:** `POST /api/dvg/gemini/{analyze-region,discover-cameras,global-scan}`.
- **Vision & Photogrammetry:** `POST /api/vision/{detect,contour,measure-frames,visual-hull}`, `POST /api/trace`.
- **Gun-Smith Studio CAD/CAM:** `POST /api/cad/{compile,union,boolean}`, `POST /api/assembly/analyze`, `POST /api/validate/global`, `POST /api/propagate/footprint`, `POST /api/stock/{design,audit,critique}`, `POST /api/catalog/upsert`.

## Security, Auth & CORS Model

- **Fail-Closed Cloud Run Auth:** When `K_SERVICE` is set (Cloud Run), protected endpoints return `503` if both `GSS_AUTH_PASS` and `GSS_API_TOKEN` are unset (unless `GSS_ALLOW_UNAUTHENTICATED=1`). Secret comparisons use `hmac.compare_digest`.
- **CORS:** Allows `https://distantvision85-svg.github.io`, configured origins in `APPS_ALLOWED_ORIGINS` / `GSS_ALLOWED_ORIGINS`, and local dev ports only when `K_SERVICE` is unset. Always emits `Vary: Origin`.
- **Cross-Origin Isolation:** Emits `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` for browser WASM workers.
- **Payload Cap:** `POST` JSON bodies are capped at 25 MB.

## Configuration (Environment Variables)

| Variable | Purpose |
| --- | --- |
| `GSS_AUTH_USER` / `GSS_AUTH_PASS` | HTTP Basic Auth credentials for protected routes. |
| `GSS_API_TOKEN` | HTTP `Authorization: Bearer <token>` alternative for protected routes. |
| `GSS_ALLOW_UNAUTHENTICATED` | Set to `1` only for explicit unauthenticated testing on Cloud Run. |
| `GEMINI_API_KEY` | Google Gemini API key for `/api/ai/generate`, `/api/dvg/gemini/*`, `/api/vision/detect`, and `/api/stock/{design,critique}`. |
| `AI_MEMORY_URL` / `AI_MEMORY_TOKEN` | AI Memory Apps Script Web App URL and shared token for `/api/memory/*`. |
| `GITHUB_SYNC_TOKEN` / `GITHUB_SYNC_REPO` / `GITHUB_SYNC_BRANCH` | GitHub Contents API config for `/api/catalog/upsert`. |
| `OPENAQ_API_KEY` | Optional OpenAQ v3 API key (falls back to keyless Open-Meteo PM2.5 when unset). |
| `APPS_ALLOWED_ORIGINS` / `GSS_ALLOWED_ORIGINS` | Comma-separated extra allowed CORS origins. |
| `FASTEMBED_CACHE_PATH` | Path to pre-baked ONNX models (baked at `/app/.fastembed_cache` in Docker). |
| `RETRIEVAL_EMBED_MODEL` / `RETRIEVAL_RERANK_MODEL` | Override default FastEmbed embedding/reranker model slugs. |
| `ULTRA_AMP_CHAT_DB` | SQLite database path for Ultra-Amp chat (default `/tmp/ultra_amp_chat.db`). |

## Local Development & Testing

```bash
# Run syntax validation and unit tests
python3 -m py_compile server.py scripts/*.py tests/*.py
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Start local server (unauthenticated by default when K_SERVICE is unset)
python3 server.py --host 127.0.0.1 --port 8000 --workers 2
```

## Connected Frontend Apps

- `insulation-pro-web` (`https://distantvision85-svg.github.io/insulation-pro-web/`)
- `gun-smith-studio` (`https://distantvision85-svg.github.io/gun-smith-studio/`)
- `RockID-Pro` (`https://distantvision85-svg.github.io/RockID-Pro/`)
- `Distant-Vision-Global` (`https://distantvision85-svg.github.io/Distant-Vision-Global/`)
- `Ultra-Amp` / `Retro-Amp` (`https://distantvision85-svg.github.io/Ultra-Amp/`)

## Deployment

Pushing to `main` triggers `.github/workflows/deploy.yml`, which validates Python 3.11 syntax, runs `tests/test_server.py`, and deploys `apps-backend` to Cloud Run (`us-west1`, 2 GiB RAM, 2 vCPU) using Workload Identity Federation.
