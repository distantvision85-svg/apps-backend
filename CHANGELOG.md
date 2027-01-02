# Changelog

All notable changes to `apps-backend` are documented in this file.

## [71.3.9] - 2027-01-02
### Documentation
- Added Google-style docstrings (`Args`, `Returns`, `Raises`) and targeted inline rationale comments across `server.py`, `tests/test_server.py`, and all 14 modules in `scripts/`.
- Documented `Dockerfile`, `.github/workflows/deploy.yml`, and `.github/dependabot.yml` with concise header comments.
- Expanded `README.md` with full module architecture, public vs. protected API endpoint catalog, fail-closed auth/CORS security model, environment variables, and local testing instructions.
- Added `CHANGELOG.md` and bumped service version to `71.3.9`.

## [71.3.8] - 2027-01-01
### CI
- Added explicit `actions/setup-python@v5` (`3.11`) step to `.github/workflows/deploy.yml`.

## [71.3.6 - 71.3.7] - 2027-01-01
### Testing & Maintenance
- Added `tests/test_server.py` covering `/api/health`, `/favicon.ico`, calibration mat parameter validation, Cloud Run fail-closed auth (`503`), and Bearer token enforcement (`401`/`404`).
- Added `.github/dependabot.yml` for weekly `pip` and `github-actions` updates and integrated `unittest` into the Cloud Run deploy workflow.

## [71.3.5] - 2026-12-31
### Added & Fixed
- Added `GET /api/dvg/proxy/openaq` with OpenAQ v3 primary fetch, keyless Open-Meteo PM2.5 fallback, and static `OPENAQ_FALLBACK`.
- Added `Vary: Origin` header on default CORS responses.
- Fixed HTTP Basic Auth branch in `StudioHandler._check_basic_auth` to require `expected_pass` before evaluating Basic credentials.

## [71.3.3] - 2026-12-30
### Changed
- Renamed `scripts/retro_amp_chat.py` to `scripts/ultra_amp_chat.py` and mounted `/api/ultra-amp/chat/*` while retaining `/api/retro-amp/chat/*` as a legacy alias.

## [71.3.2] - 2026-12-30
### Performance & Reliability
- Pre-baked FastEmbed ONNX models (`BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2`) into `/app/.fastembed_cache` in `Dockerfile`.
- Added a 300-second initialization retry cooldown (`_INIT_RETRY_COOLDOWN_SEC`) in `scripts/retrieval_engine.py`.

## [71.3.1] - 2026-12-30
### Security
- Hardened Cloud Run CORS handling by disabling wildcard `localhost` origins when `K_SERVICE` is set.
- Made `StudioHandler._check_basic_auth` fail closed (`503`) on Cloud Run when both `GSS_AUTH_PASS` and `GSS_API_TOKEN` are unset unless `GSS_ALLOW_UNAUTHENTICATED=1`.

## [71.3.0] - 2026-12-29
### Security
- Hardened Ultra-Amp chat backend with 256-bit SHA-256-hashed session tokens (`X-Chat-Token`), EC P-256 public key directory for client-side ECDH E2EE DMs, AES-256-GCM ciphertext relay, and SQLite WAL schema migration.
