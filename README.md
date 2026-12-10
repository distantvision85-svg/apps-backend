# Apps Backend

Shared Cloud Run API & AI proxy serving all GitHub Pages web apps under `https://distantvision85-svg.github.io/`.

- **Live Base URL:** `https://apps-backend-659234514529.us-west1.run.app`
- **Health Check:** `GET /api/health`
- **Shared Gemini AI Proxy:** `POST /api/ai/generate` (HTTP Basic Auth)
- **Gun-Smith Studio CAD/CV Endpoints:** `/api/trace`, `/api/cad/compile`, `/api/cad/union`, `/api/cad/boolean`, `/api/validate/global`, `/api/propagate/footprint`, `/api/assembly/analyze`, `/api/catalog/upsert`, `/api/jobs/*`

## Connected Frontend Apps
- `insulation-pro-web` (`https://distantvision85-svg.github.io/insulation-pro-web/`)
- `gun-smith-studio` (`https://distantvision85-svg.github.io/gun-smith-studio/`)
- `RockID-Pro` (`https://distantvision85-svg.github.io/RockID-Pro/`)

## Deployment
Pushing to `main` automatically validates Python syntax and deploys the `apps-backend` Cloud Run service in `us-west1` using Workload Identity Federation.
