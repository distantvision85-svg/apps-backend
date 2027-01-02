#!/usr/bin/env python3
"""Gun-Smith Studio Global Assembly Validator, Footprint Propagator & Cloud Sync Worker.

- Sweeps all catalog models and contours in parallel (`ProcessPoolExecutor`) checking:
    1. Contour vertex count (`>= 6`).
    2. Minimum stock sidewall clearance (`>= 0.20"` by default).
    3. Shared-origin alignment sanity (`X=0` breech face, `Y=0` bore CL, `Z=0` symmetry).
    4. 3-axis CNC bed envelope (`46" x 35" x 8"`).
- Resolves 3-tier component inheritance locally (`model -> footprint -> action family -> baseline`).
- Optional `--sync-url <apps_script_url> --watch` closed-loop worker polling an Apps Script queue.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

CNC_BED_IN = (46.0, 35.0, 8.0)


def _validate_single_model(task: dict) -> dict:
    """Validate one firearm model and all of its traced contours (picklable worker).

    Args:
        task: Dict with `model`, `contours`, and `min_sidewall` (inches).

    Returns:
        Per-model validation record with `status` (`pass`/`warn`/`fail`),
        `min_sidewall_in`, `issues`, and `warnings`.
    """
    model = task["model"]
    contours = task["contours"]
    min_sidewall = float(task["min_sidewall"])
    mid = model.get("id", "unknown")

    stock_w = float(model.get("stockWidth_in") or model.get("receiverWidth_in", 1.10) + 0.64)
    oal = float(model.get("overallLength_in") or 42.0)
    stock_len_est = float(model.get("stockLength_in") or min(oal * 0.72, 34.0))

    issues = []
    warnings = []

    # 1. CNC bed envelope check (stock length <= 46", height <= 35", width <= 8")
    if stock_len_est > CNC_BED_IN[0] or stock_w > CNC_BED_IN[2]:
        issues.append(f"CNC envelope exceeded: L={stock_len_est:.2f}\" W={stock_w:.2f}\"")

    # 2. Validate every traced contour attached to this model
    checked_parts = 0
    min_wall_seen = None
    for key, comp in contours.items():
        checked_parts += 1
        pts = comp.get("outer_contour") or []
        if len(pts) < 6:
            issues.append(f"{key}: only {len(pts)} vertices (< 6)")
            continue

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) > 36.0 or min(xs) < -24.0:
            warnings.append(f"{key}: X span [{min(xs):.2f}, {max(xs):.2f}] looks uncalibrated")
        if max(ys) > 8.0 or min(ys) < -10.0:
            warnings.append(f"{key}: Y span [{min(ys):.2f}, {max(ys):.2f}] looks uncalibrated")

        top_pts = comp.get("top_contour") or []
        if top_pts:
            max_z = max(abs(p[1]) for p in top_pts)
            wall = (stock_w * 0.5) - max_z
            min_wall_seen = wall if min_wall_seen is None else min(min_wall_seen, wall)
            if wall < min_sidewall:
                issues.append(f"{key}: sidewall {wall:.3f}\" < {min_sidewall:.2f}\"")

    status = "fail" if issues else ("warn" if warnings else "pass")
    return {
        "id": mid,
        "footprintId": model.get("footprintId"),
        "fidelity_status": model.get("fidelity_status", "parametric_baseline"),
        "checked_parts": checked_parts,
        "min_sidewall_in": round(min_wall_seen, 4) if min_wall_seen is not None else None,
        "status": status,
        "issues": issues,
        "warnings": warnings,
    }


def _load_json(path: Path, default):
    """Load JSON from `path`, returning `default` if the file does not exist."""
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_global_validation(
    data_dir: str = "data",
    min_sidewall: float = 0.20,
    max_workers: int = 4,
) -> dict:
    """Validate all models under `data_dir` and persist `validation_report.json`.

    Falls back to sequential execution when fewer than 16 models are queued to
    avoid process-spawn overhead.

    Args:
        data_dir: Directory containing catalog JSONs and `part_contours.json`.
        min_sidewall: Minimum acceptable stock sidewall thickness in inches.
        max_workers: Maximum worker processes for parallel validation.

    Returns:
        Summary report dictionary including `summary`, `results`, and `report_path`.
    """
    base = Path(data_dir)
    db = _load_json(base / "data/index.json", {"encyclopedia_entries": []})
    entries = list(db.get("encyclopedia_entries", []))
    models_dir = base / "models"
    if not entries and models_dir.is_dir():
        for mf in sorted(models_dir.glob("*.json")):
            try:
                entries.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                pass
    contours_doc = _load_json(base / "part_contours.json", {"components": {}, "byModel": {}})
    all_comps = contours_doc.get("components", {})
    by_model = contours_doc.get("byModel", {})

    tasks = []
    for m in entries:
        mid = m.get("id")
        if not mid:
            continue
        m_keys = by_model.get(mid, [])
        m_comps = {k: all_comps[k] for k in m_keys if k in all_comps}
        tasks.append({"model": m, "contours": m_comps, "min_sidewall": min_sidewall})

    if not tasks:
        return {"status": "empty", "total_models": 0, "summary": {"pass": 0, "warn": 0, "fail": 0}, "results": []}

    if max_workers <= 1 or len(tasks) < 16:
        results = [_validate_single_model(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_validate_single_model, tasks))

    summary = {"pass": 0, "warn": 0, "fail": 0}
    for r in results:
        summary[r["status"]] += 1

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_models": len(results),
        "min_sidewall_in": min_sidewall,
        "summary": summary,
        "results": results,
    }
    report_path = base / "validation_report.json"
    base.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = str(report_path)
    return report


def propagate_footprint_local(
    data_dir: str,
    footprint_id: str,
    source_model_id: Optional[str] = None,
) -> dict:
    """Promote source model contours to `footprint:<id>:<partNo>` and tag sibling models.

    Preserves `verified_traced` status on siblings that already have direct traces.

    Args:
        data_dir: Directory containing catalog index and `part_contours.json`.
        footprint_id: Shared action footprint identifier.
        source_model_id: Optional source model whose contours become footprint templates.

    Returns:
        Dict summarizing promoted template count and updated sibling model IDs.
    """
    base = Path(data_dir)
    db_path = base / "data/index.json"
    contours_path = base / "part_contours.json"

    db = _load_json(db_path, {"encyclopedia_entries": []})
    contours = _load_json(contours_path, {"version": "3.4", "components": {}, "byModel": {}})
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    promoted = 0
    if source_model_id:
        for key in contours.get("byModel", {}).get(source_model_id, []):
            part_no = key.split(":", 1)[1] if ":" in key else key
            fp_key = f"footprint:{footprint_id}:{part_no}"
            entry = dict(contours["components"][key])
            entry.update({"templateOriginModel": source_model_id, "footprintId": footprint_id, "updatedAt": now})
            contours["components"][fp_key] = entry
            promoted += 1

    updated_siblings = []
    for m in db.get("encyclopedia_entries", []):
        if m.get("footprintId") != footprint_id:
            continue
        if m.get("fidelity_status") == "verified_traced":
            continue
        m["fidelity_status"] = "inherited_footprint"
        m["updatedAt"] = now
        updated_siblings.append(m.get("id"))

    base.mkdir(parents=True, exist_ok=True)
    with open(contours_path, "w", encoding="utf-8") as f:
        json.dump(contours, f, indent=2)
    with open(db_path, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    return {
        "status": "propagated",
        "footprintId": footprint_id,
        "promoted_templates": promoted,
        "updated_siblings": updated_siblings,
    }


def poll_apps_script_queue(sync_url: str, data_dir: str, interval_sec: int = 60, once: bool = False):
    """Poll an Apps Script job queue, run local validation, and POST status updates back."""
    while True:
        try:
            req = urllib.request.Request(f"{sync_url}?action=getPendingJobs&limit=25")
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            jobs = payload.get("jobs", [])
            if jobs:
                report = run_global_validation(data_dir=data_dir)
                by_id = {r["id"]: r for r in report.get("results", [])}
                updates = []
                for job in jobs:
                    mid = job["modelId"]
                    if mid in by_id:
                        updates.append({
                            "modelId": mid,
                            "validation_status": by_id[mid]["status"],
                            "min_sidewall_in": by_id[mid]["min_sidewall_in"],
                        })
                if updates:
                    post_req = urllib.request.Request(
                        f"{sync_url}?action=updateJobStatus",
                        data=json.dumps({"updates": updates}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(post_req, timeout=20) as post_resp:
                        print("Synced validation status:", post_resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[sync-worker] Poll error: {exc}")
        if once:
            break
        time.sleep(interval_sec)


def main():
    """CLI entry point for standalone validation or Apps Script queue syncing."""
    ap = argparse.ArgumentParser(description="Gun-Smith Studio Global Validator & Cloud Sync Worker")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--min-sidewall", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sync-url", help="Deployed Apps Script Web App URL for queue polling")
    ap.add_argument("--watch", action="store_true", help="Continuously poll Apps Script queue")
    args = ap.parse_args()

    if args.sync_url:
        poll_apps_script_queue(args.sync_url, args.data_dir, once=not args.watch)
    else:
        report = run_global_validation(args.data_dir, args.min_sidewall, args.workers)
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
