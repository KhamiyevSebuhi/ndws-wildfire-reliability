"""Package verified validation predictions and generate the draft evaluation roster."""
import csv
import shutil
import tempfile
import zipfile
from pathlib import Path

from tools.phase4.verify_handoff import verify
from tools.phase5d.preflight import read_json, sha256
from tools.phase5f.preflight import write_json

OUT = Path("results/phase6a")
ARCHIVE = Path("handoff/ndws_validation_v2_25runs.zip")
BASELINES = Path("results/baselines_val.csv")


def file_info(path):
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def selection(row):
    root = Path(row["run_dir"])
    return {
        "run_id": row["run_id"], "configuration": row["configuration"], "seed": row["seed"],
        "architecture": row["architecture"], "best_epoch": row["best_epoch"], "code_commit": row["code_commit"],
        "checkpoint": {"path": (root / "best.pt").as_posix(), "sha256": row["hashes"]["best.pt"]},
        "configuration_file": {"path": (root / "config.yaml").as_posix(), "sha256": row["hashes"]["config.yaml"]},
        "resolved_config": row["config"],
    }


def freeze_draft(data):
    runs = data["runs"]
    primary = [r for r in runs if r["configuration"] == "Standard U-Net"]
    main = [r for r in runs if r["category"] in ("A", "B")]
    exploratory = [r for r in runs if r not in main]
    with BASELINES.open(newline="", encoding="utf-8") as stream:
        baselines = list(csv.DictReader(stream))
    draft = {
        "status": "DRAFT_PENDING_TEAM_APPROVAL", "scope": "proposed one-time final evaluation; not executed",
        "dataset_fingerprint": data["dataset_fingerprint"],
        "primary_reference_run_ids": [r["run_id"] for r in primary],
        "proposed_main_roster": [selection(r) for r in main],
        "optional_exploratory_roster": [selection(r) for r in exploratory],
        "blocked": data["blocked"],
        "seed_policy": "Use every prespecified seed (42, 43, 44) of every included multi-seed family; report each seed and mean/sample SD. No validation-seed selection. Keep optional seed-42 screens separate.",
        "val_pass_time_proxy_seconds": {"main": sum(r["mean_val_seconds"] for r in main),
                                        "all": sum(r["mean_val_seconds"] for r in runs)},
        "checkpoint_rule": "Use the existing first maximum validation AP checkpoint; freeze exact paths and SHA-256s before access.",
        "populations": {"overall": "observed target, label != -1",
                        "new_fire": "overall mask intersected with raw observed previous fire == 0",
                        "distance_bins": "pending team freeze; proposed previous-fire distance and no observed previous fire as separate groups"},
        "metrics": {"primary": "valid-pixel stepwise average precision (src.metrics.average_precision)",
                    "secondary": ["new-fire AP", "precision/recall/F1/IoU at frozen thresholds",
                                  "descriptive top 0.5%, 1%, 2% alert-budget metrics and per-tile false-alert burden"],
                    "budget_ties": "analytically allocate the expected fraction of the tied group at the boundary; no coordinate-based tie breaking"},
        "classical_baselines": {"source": BASELINES.as_posix(), "historical_validation_rows": baselines,
                               "policy": "Persistence uses the previous-fire mask at 0.5. Logistic fits use training only, with features and thresholds frozen from validated recipes before evaluation."},
        "calibration": {"status": "pending", "parameters": None, "operating_thresholds": None,
                        "requirement": "Predefine calibration fit and diagnostic evaluation groups within validation. Freeze method, inputs and parameters before opening final evaluation."},
        "failure_analysis": ["previous-fire distance", "new-fire versus existing footprint",
                             "tile prevalence", "weather and missingness", "ecoregion if available"],
        "uncertainty": "Pending team freeze. Propose paired event-level bootstrap (tile-level fallback), repeated seeds summarized separately; lock grouping, repeats and interval method.",
        "reproduction": "Verify checksums; strictly restore checkpoint offline; record environment, code and evaluator hashes, FP32 math settings and exact sequential validation alignment; mask before computing metrics.",
        "authorization_required": ["freeze roster and baselines", "freeze populations, strata and metrics",
                                   "freeze seed and checkpoint policy", "freeze calibration method and parameters",
                                   "freeze threshold policy and values", "freeze uncertainty design",
                                   "leakage-review evaluator", "team approval before test access"],
    }
    write_json(OUT / "draft_evaluation_manifest.json", draft)


def bundle(data):
    original = read_json(Path("results/phase5a_handoff_receipt.json"))
    assert file_info(Path(original["archive"])) == {k: original[k] for k in ("bytes", "sha256")}
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    sources = {"README.md": Path("docs/phase6a_validation_handoff.md"),
               "verify_handoff.py": Path("tools/phase4/verify_handoff.py")}
    for row in data["runs"]:
        root = Path(row["run_dir"])
        paths = {name: (root / name).as_posix() for name in ("config.yaml", "metrics.json", "val_pred.npy", "provenance.json")}
        for name, path in paths.items():
            assert sha256(Path(path)) == row["hashes"][name]
            sources[path] = Path(path)
        runs.append({**selection(row), "artifacts": paths, "dataset_fingerprint": row["dataset_fingerprint"],
                     "prediction_shape": row["prediction_shape"], "prediction_dtype": row["prediction_dtype"],
                     "official_metrics_score_precision": "float32",
                     "float16_minus_float32_ap": row["float16_delta_ap"],
                     "verification": row["diagnostics"], "artifact_sha256": row["hashes"]})
    manifest = {
        "schema_version": 2, "scope": "validation", "dataset": "NDWS v2",
        "dataset_fingerprint": data["dataset_fingerprint"],
        "validation_reconstruction_hashes": data["validation_reconstruction_hashes"],
        "sequence": "Original validation sample index order; sequential sampler; no shuffle; no drop_last.",
        "distribution": "Local internal noncommercial research handoff; checkpoints, source weights and dataset excluded.",
        "runs": runs, "files": {path: file_info(source) for path, source in sorted(sources.items())},
    }
    manifest_path = OUT / "validation_handoff_manifest.json"
    write_json(manifest_path, manifest)
    with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as folder:
        root = Path(folder)
        candidate = root / ARCHIVE.name
        extract_to = root / "extracted"
        with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path, source in sorted(sources.items()):
                archive.write(source, arcname=path)
            archive.write(manifest_path, arcname="manifest.json")
        with zipfile.ZipFile(candidate) as archive:
            assert len(archive.namelist()) == len(set(archive.namelist())) == len(sources) + 1
            archive.extractall(extract_to)
        checked = verify(extract_to)
        assert checked == len(sources)
        if ARCHIVE.exists():
            # A rerun verifies the existing bundle and preserves its bytes.
            with zipfile.ZipFile(ARCHIVE) as archive:
                assert archive.read("manifest.json") == manifest_path.read_bytes()
                actual = root / "existing"
                archive.extractall(actual)
            assert verify(actual) == checked
        else:
            shutil.move(candidate, ARCHIVE)
    write_json(OUT / "verification_receipt.json", {
        "scope": "validation", "completed_runs": len(runs), "checkpoint_replay_runs": data["replayed_run_ids"],
        "archive": ARCHIVE.as_posix(), **file_info(ARCHIVE), "files_verified_against_manifest": checked,
        "archive_members": checked + 1, "manifest": manifest_path.as_posix(),
        "manifest_sha256": sha256(manifest_path), "original_handoff_verified_archive_sha256": original["sha256"],
        "source_artifacts": {r["run_id"]: r["artifact_sha256"] for r in runs},
        "extraction_verification": "passed",
    })


if __name__ == "__main__":
    data = read_json(OUT / "experiment_registry.json")
    assert len(data["runs"]) == 25
    freeze_draft(data)
    bundle(data)
