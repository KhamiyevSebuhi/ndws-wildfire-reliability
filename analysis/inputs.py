"""Validate NDWS v2 row order and Phase 6A artifacts before joining arrays."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.constants import PREV_FIRE_IDX
from src.metrics import compute_metrics

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/phase6a/validation_handoff_manifest.json"
BASELINES = ("persistence", "logreg", "logreg_nbr")


def check_replay(p, y, name):
    """Sanity-check FP32 maps against full-validation results before diagnostics."""
    if p.dtype != np.float32:
        raise ValueError("FP32 replay must contain float32 scores")
    if name == "unet_focal_distance_aux_count":
        # origin/feat/sanan-unet dd5a523, runs/unet_focal_distance_aux_count/metrics.json
        tp, fp, ap = 9816, 6607, 0.311944144615829
    else:
        with (MANIFEST.parent / "per_run.csv").open(encoding="utf-8", newline="") as stream:
            runs = {row["run_id"]: row for row in csv.DictReader(stream)}
        row = runs[name]
        tp, fp, ap = int(row["fixed_tp"]), int(row["fixed_fp"]), float(row["overall_ap"])
    observed = compute_metrics(p, y, threshold=0.5)
    if ((observed["tp"], observed["fp"]) != (tp, fp)
            or not np.isclose(observed["auc_pr"], ap, atol=1e-8, rtol=0)):
        raise ValueError(f"{name}: FP32 validation metrics differ. Check row order and checkpoint.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_array(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path}: SHA-256 mismatch. Check export, split and row order.")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_validation(data):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    hashes = manifest["validation_reconstruction_hashes"]
    arrays = [checked_array(data / name, hashes[f"data/processed/{name}"]["sha256"])
              for name in ("val_x.npy", "val_y.npy")]
    x, y = arrays
    return x[:, PREV_FIRE_IDX], y, manifest


def load_prediction(directory, name, manifest, source):
    """Only load validation files. The local manifest determines Phase 6A paths."""
    runs = {run["run_id"]: run for run in manifest["runs"]}
    if source == "handoff":
        if name not in runs:
            raise ValueError(f"{name}: unknown Phase 6A run")
        run = runs[name]
        path = directory / run["artifacts"]["val_pred.npy"]
        expected = run["artifact_sha256"]["val_pred.npy"]
        p = checked_array(path, expected)
        if p.dtype.name != run["prediction_dtype"] or list(p.shape) != run["prediction_shape"]:
            raise ValueError(f"{name}: unexpected handoff dtype or shape")
    elif source == "baseline":
        if name not in BASELINES:
            raise ValueError(f"{name}: unknown baseline")
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        if receipt["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
            raise ValueError("Baseline dataset fingerprint mismatch")
        expected = receipt["prediction_sha256"][name]
        p = checked_array(directory / name / "val_pred.npy", expected)
        if p.dtype != np.float32:
            raise ValueError(f"{name}: expected FP32 baseline")
    elif source == "replay":
        if name not in runs and name != "unet_focal_distance_aux_count":
            raise ValueError(f"{name}: unknown FP32 replay")
        path = directory / name / "val_pred.npy"
        expected = digest(path)
        p = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        raise ValueError("Expected baseline, replay or handoff")
    return p, expected
