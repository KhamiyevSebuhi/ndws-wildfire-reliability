"""Tiny deterministic checks. No raw data or model weights required."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from analysis import inputs, unpack
from analysis.inputs import checked_array, digest, load_prediction
from analysis.reliability import calibration, diagnose, partition, sweep, validate
from src.metrics import compute_metrics


def test_partition_matches_existing_validation_protocol():
    fit, assessment = partition(1877)
    assert (len(fit), len(assessment)) == (1252, 625)
    np.testing.assert_array_equal(np.sort(np.r_[fit, assessment]), np.arange(1877))
    np.testing.assert_array_equal(assessment, np.sort(np.random.default_rng(2026).permutation(1877)[:625]))


def test_hand_calculated_binary_calibration_and_boundaries():
    p = np.array([0., .25, .5, 1.])
    y = np.array([0, 1, 1, 1])
    stats, bins = calibration(p, y, n_bins=4)
    assert [r["pixels"] for r in bins] == [1, 1, 1, 1]
    assert stats["ece"] == pytest.approx(1.25 / 4)
    assert stats["brier"] == pytest.approx((.75**2 + .5**2) / 4)
    perfect, bins = calibration(y.astype(float), y)
    assert perfect["ece"] == perfect["brier"] == 0
    assert bins[1]["pixels"] == 0 and bins[1]["fire_rate"] is None


def test_sweep_matches_shared_metrics_including_ties():
    p = np.array([0., .09, .09, .5, .5, 1.])
    y = np.array([1, 0, 1, 1, 0, 1])
    for r in sweep(p, y, .09):
        expected = compute_metrics(p, y, threshold=r["threshold"])
        for key, value in r.items():
            assert value == pytest.approx(expected[key])


def test_fit_excludes_assessment_and_unknown_targets():
    p = np.tile([[[.8, .6, .35, .2, .99]]], (9, 1, 1))
    y = np.tile([[[1, 1, 0, 0, -1]]], (9, 1, 1))
    prev = np.tile([[[0, -1, 1, 0, 0]]], (9, 1, 1))
    _, assess = partition(len(y))
    p[assess, 0, :2] = .4  # Would choose .4 on assessment.
    rows, bins, curve = diagnose(p[:, None], y, prev, n_boot=30)
    overall, new = [r for r in rows if r["policy"] == "fit_f1"]
    assert overall["threshold"] == new["threshold"] == .6
    assert overall["pixels"] == 12 and new["pixels"] == 6
    assert overall["fn"] == 6 and new["fn"] == 3
    assert new["recall_hi"] == 0
    assert sum(r["pixels"] for r in bins) == 18
    assert all(r["tp"] + r["fn"] in (3, 6) for r in curve)


def test_persistence_never_alerts_on_new_fire():
    prev = np.tile([[[0, -1, 1]]], (6, 1, 1))
    labels = np.ones_like(prev)
    rows, _, _ = diagnose((prev == 1).astype(float), labels, prev, persistence=True, n_boot=20)
    assert len(rows) == 2
    assert rows[1]["pixels"] == 2 and rows[1]["recall"] == 0


@pytest.mark.parametrize("value", [-.01, 1.01, np.inf, np.nan])
def test_invalid_probabilities_fail_closed(value):
    y = np.zeros((2, 3, 4))
    with pytest.raises(ValueError, match="probabilities"):
        validate(np.full_like(y, value), y, y)


def test_shape_label_and_all_unknown_guards():
    y = np.zeros((6, 3, 4))
    with pytest.raises(ValueError, match="matching"):
        validate(y.reshape(6, 4, 3), y, y)
    with pytest.raises(ValueError, match="raw fire"):
        validate(y, y, y + 2)
    with pytest.raises(ValueError, match="No fire"):
        diagnose(y, y - 1, y)


def test_handoff_integrity_and_wrong_split(tmp_path):
    raw = np.arange(12, dtype=np.float16).reshape(3, 2, 2) / 12
    path = tmp_path / "val_pred.npy"
    np.save(path, raw)
    run = {"run_id": "example", "artifacts": {path.name: path.name},
           "artifact_sha256": {path.name: digest(path)},
           "prediction_shape": list(raw.shape), "prediction_dtype": "float16"}
    manifest = {"runs": [run]}
    result, expected = load_prediction(tmp_path, "example", manifest, "handoff")
    np.testing.assert_array_equal(result, raw)
    del result
    with pytest.raises(ValueError, match="unknown Phase"):
        load_prediction(tmp_path, "test", manifest, "handoff")
    np.save(path, raw[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        checked_array(path, expected)


def test_baseline_fingerprint(tmp_path):
    (tmp_path / "receipt.json").write_text(json.dumps({"dataset_fingerprint": "wrong"}))
    with pytest.raises(ValueError, match="fingerprint"):
        load_prediction(tmp_path, "logreg", {"runs": [], "dataset_fingerprint": "ok"}, "baseline")


def test_zip_extracts_only_verified_scores(tmp_path, monkeypatch):
    member = "runs/tiny/val_pred.npy"
    scores = tmp_path / "tiny.npy"
    np.save(scores, np.zeros((3, 1, 1), dtype=np.float16))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": [{"artifacts": {"val_pred.npy": member},
                                              "artifact_sha256": {"val_pred.npy": digest(scores)}}]}))
    zip_path = tmp_path / "bundle.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.write(manifest, "manifest.json")
        archive.write(scores, member)
        archive.writestr("other.txt", "ignore")
    receipt = {"bytes": zip_path.stat().st_size, "sha256": digest(zip_path)}
    (tmp_path / "verification_receipt.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(unpack, "MANIFEST", manifest)
    unpack.unpack(zip_path, tmp_path / "out")
    assert digest(tmp_path / "out" / member) == digest(scores)
    assert not (tmp_path / "out/other.txt").exists()
    zip_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        unpack.unpack(zip_path, tmp_path / "out")


def test_fp32_replay_must_match_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "MANIFEST", tmp_path / "manifest.json")
    (tmp_path / "per_run.csv").write_text("run_id,fixed_tp,fixed_fp,overall_ap\ntiny,1,0,1\n")
    p = np.array([.1, .9], dtype=np.float32)
    y = np.array([0, 1])
    inputs.check_replay(p, y, "tiny")
    with pytest.raises(ValueError, match="metrics differ"):
        inputs.check_replay(p[::-1], y, "tiny")
    with pytest.raises(ValueError, match="float32"):
        inputs.check_replay(p.astype(np.float16), y, "tiny")
