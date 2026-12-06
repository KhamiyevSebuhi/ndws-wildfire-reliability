"""End-to-end checks on fake TFRecords: reader -> prepare -> dataloader -> baselines -> EDA."""

import json

import numpy as np
import pytest
import yaml

from src import baselines, eda, prepare_data
from src.constants import (INPUT_CHANNELS, MISSING_TEMP_K, PREV_FIRE_IDX, TARGET, TMMX_IDX,
                           WEATHER_IDX)
from src.data import load_split, load_stats, normalize
from src.fake_data import fake_example, write_fake
from src.tfrecord_io import iter_examples, write_examples


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("ndws")
    sizes = write_fake(root / "raw", tiles=40, seed=1)
    prepare_data.main(["--raw-dir", str(root / "raw"), "--out-dir", str(root / "proc"),
                       "--notes", str(root / "notes.md")])
    return root, sizes


def test_tfrecord_roundtrip(tmp_path):
    ex = fake_example(np.random.default_rng(0))
    write_examples(tmp_path / "a.tfrecord", [ex, ex])
    back = list(iter_examples(tmp_path / "a.tfrecord"))
    assert len(back) == 2
    for k in INPUT_CHANNELS + [TARGET]:
        np.testing.assert_array_equal(back[1][k], ex[k].ravel())


def test_prepare_shapes_counts_and_order(prepared):
    root, sizes = prepared
    for split, n in sizes.items():
        x, y = load_split(split, root / "proc")
        assert x.shape == (n, 12, 64, 64) and x.dtype == np.float32
        assert y.shape == (n, 64, 64) and set(np.unique(y)) <= {-1, 0, 1}
    # channel order: re-read the first raw train record and compare channel by channel
    first = next(iter_examples(sorted((root / "raw").glob("*_train_*"))[0]))
    x, y = load_split("train", root / "proc")
    for c, name in enumerate(INPUT_CHANNELS):
        np.testing.assert_array_equal(x[0, c], first[name].reshape(64, 64))
    np.testing.assert_array_equal(y[0], first[TARGET].reshape(64, 64))
    meta = json.loads((root / "proc" / "meta.json").read_text())
    assert all(v == 0 for v in meta["overlap"].values())
    assert (root / "notes.md").read_text(encoding="utf-8").startswith("# Data notes")


def test_stats_use_train_only(prepared):
    root, _ = prepared
    xtr, _ = load_split("train", root / "proc")
    st = json.loads((root / "proc" / "stats.json").read_text())["stats"]
    lo, hi = st["vs"]["lo"], st["vs"]["hi"]
    present = np.asarray(xtr[:, TMMX_IDX]) >= MISSING_TEMP_K  # missing weather pixels excluded
    assert (~present).any(), "fake data should contain missing weather pixels"
    expected = np.clip(np.asarray(xtr[:, 2], np.float64), lo, hi)[present].mean()
    assert st["vs"]["mean"] == pytest.approx(expected, rel=1e-6)
    assert st["tmmn"]["lo"] > 200  # 0 K placeholders must not set the clip range


def test_missing_weather_becomes_mean():
    stats = {k: np.zeros((12, 1, 1), np.float32) for k in ["lo", "mean"]}
    stats["hi"] = np.full((12, 1, 1), 1e9, np.float32); stats["std"] = np.ones((12, 1, 1), np.float32)
    stats["mean"][:] = 5.0
    x = np.full((2, 12, 4, 4), 300.0, np.float32)
    x[1, WEATHER_IDX, 0, 0] = 0.0          # missing pixel in tile 1
    xn = normalize(x, stats)
    assert np.all(xn[1, WEATHER_IDX, 0, 0] == 0.0)
    assert np.all(xn[1, WEATHER_IDX, 1, 1] == 295.0) and np.all(xn[0, 0] == 295.0)
    assert np.array_equal(normalize(x[1], stats), xn[1])  # same result for a single (12, H, W) tile


def test_normalize(prepared):
    root, _ = prepared
    stats = load_stats(root / "proc")
    xtr, _ = load_split("train", root / "proc")
    xn = normalize(xtr[:], stats)
    for c in range(12):
        if c != PREV_FIRE_IDX:
            assert abs(xn[:, c].mean()) < 0.05 and abs(xn[:, c].std() - 1) < 0.05
    assert set(np.unique(xn[:, PREV_FIRE_IDX])) <= {0.0, 1.0}  # -1 mapped to 0
    assert np.isfinite(xn).all()


def test_dataloader_interface(prepared):
    torch = pytest.importorskip("torch")
    from src.data import get_dataloaders
    root, sizes = prepared
    loaders = get_dataloaders(root / "proc", batch_size=8, num_workers=0)
    assert set(loaders) == {"train", "val"}
    x, y, v = next(iter(loaders["val"]))
    assert x.shape == (8, 12, 64, 64) and x.dtype == torch.float32
    assert y.shape == (8, 1, 64, 64) and v.shape == (8, 1, 64, 64) and v.dtype == torch.bool
    raw_y = load_split("val", root / "proc")[1][:8]
    assert torch.equal(v[:, 0], torch.from_numpy(raw_y != -1))
    assert torch.equal(y[:, 0], torch.from_numpy((raw_y == 1).astype(np.float32)))
    # crops + reproducible shuffling
    a = next(iter(get_dataloaders(root / "proc", batch_size=4, num_workers=0, crop_size=32, seed=3)["train"]))
    b = next(iter(get_dataloaders(root / "proc", batch_size=4, num_workers=0, crop_size=32, seed=3)["train"]))
    assert a[0].shape == (4, 12, 32, 32) and torch.equal(a[0], b[0])
    assert "test" in get_dataloaders(root / "proc", batch_size=4, num_workers=0, include_test=True)
    sub = get_dataloaders(root / "proc", batch_size=4, num_workers=0, channels=[0, 11])
    assert next(iter(sub["val"]))[0].shape[1] == 2
    # worker processes (spawn on Windows / forkserver on Linux) must be able to pickle everything
    w1 = [t[0] for t in get_dataloaders(root / "proc", batch_size=4, num_workers=2, crop_size=32, seed=5)["train"]]
    w2 = [t[0] for t in get_dataloaders(root / "proc", batch_size=4, num_workers=2, crop_size=32, seed=5)["train"]]
    assert len(w1) == sizes["train"] // 4 and all(torch.equal(p, q) for p, q in zip(w1, w2))


def test_baselines_and_eda(prepared, tmp_path):
    pytest.importorskip("torch")
    root, _ = prepared
    cfg = yaml.safe_load(open("configs/baselines.yaml"))
    cfg.update(data_dir=str(root / "proc"), runs_dir=str(tmp_path / "runs"), results_dir=str(tmp_path / "res"))
    cfg["logreg"]["max_iter"] = 50
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(cfg))
    baselines.main(["--config", str(tmp_path / "b.yaml")])
    for name in ["persistence", "logreg", "logreg_nbr"]:
        d = tmp_path / "runs" / name
        m = json.loads((d / "metrics.json").read_text())
        assert 0 <= m["val"]["f1"] <= 1
        assert np.load(d / "val_pred.npy").shape[1:] == (64, 64)
    m_nbr = json.loads((tmp_path / "runs" / "logreg_nbr" / "metrics.json").read_text())["val"]
    m_lr = json.loads((tmp_path / "runs" / "logreg" / "metrics.json").read_text())["val"]
    assert m_nbr["auc_pr"] > m_lr["auc_pr"]  # spatial context must help on this data
    # persistence sanity: its predictions are exactly today's fire mask
    xva, _ = load_split("val", root / "proc")
    np.testing.assert_array_equal(np.load(tmp_path / "runs" / "persistence" / "val_pred.npy"),
                                  (xva[:, PREV_FIRE_IDX] == 1).astype(np.float16))
    # final test reuses the validation threshold and writes test outputs
    baselines.main(["--config", str(tmp_path / "b.yaml"), "--final-test"])
    m = json.loads((tmp_path / "runs" / "logreg" / "metrics.json").read_text())
    assert m["test"]["threshold"] == m["selected_threshold"] and "ci95" in m["test"]
    assert (tmp_path / "res" / "baselines_test.md").exists()

    eda.main(["--data-dir", str(root / "proc"), "--fig-dir", str(tmp_path / "fig"),
              "--results-dir", str(tmp_path / "res"), "--gen-dir", str(tmp_path / "gen")])
    assert len(list((tmp_path / "fig").glob("eda_*.png"))) == 5
    assert "\\newcommand{\\NTrain}" in (tmp_path / "gen" / "dataset_stats.tex").read_text()

def test_reflection_preserves_wind_and_labels():
    from src.data import reflect_east_west

    x = np.full((12, 1, 4), 300, dtype=np.float32)
    x[INPUT_CHANNELS.index("th")] = [90, 0, 270, 17]
    x[TMMX_IDX, 0, 3] = 0
    x[PREV_FIRE_IDX] = [0, 1, -1, 0]
    y = np.array([[1, 0, -1, 0]])
    flipped, label = reflect_east_west(x, y)
    np.testing.assert_array_equal(flipped[INPUT_CHANNELS.index("th")], [[17, 90, 0, 270]])
    np.testing.assert_array_equal(flipped[PREV_FIRE_IDX], x[PREV_FIRE_IDX, :, ::-1])
    np.testing.assert_array_equal(label, y[:, ::-1])


def test_spread_audit(prepared, monkeypatch, tmp_path, capsys):
    from src import evaluate_spread

    root, _ = prepared
    _, y = load_split("val", root / "proc")
    np.save(tmp_path / "val_pred.npy", (y == 1).astype(np.float32))
    monkeypatch.setattr("sys.argv", ["audit", "--data-dir", str(root / "proc"), str(tmp_path)])
    evaluate_spread.main()
    output = capsys.readouterr().out
    assert "AP-new=1.0000 F1-new=1.0000" in output
    assert "distance:" in output and "outside_center" in output

    second_run = tmp_path / "second"
    second_run.mkdir()
    np.save(second_run / "val_pred.npy", np.zeros(y.shape, dtype=np.float32))
    report = evaluate_spread.compare

    def check_far_scores(name, scores, labels, groups, tie_order):
        if name.startswith("far_ensemble"):
            assert np.any(labels & groups["over_5px"])
            np.testing.assert_array_equal(
                scores, labels * np.where(groups["over_5px"], 0.25, 0.5),
            )
        report(name, scores, labels, groups, tie_order)

    monkeypatch.setattr(evaluate_spread, "compare", check_far_scores)
    monkeypatch.setattr("sys.argv", ["audit", "--data-dir", str(root / "proc"),
                                     "--mean-ensemble", str(tmp_path), str(second_run),
                                     "--ensemble-weights", "1", "3",
                                     "--far-ensemble-weights", "1", "3"])
    evaluate_spread.main()
    output = capsys.readouterr().out
    assert "mean_ensemble: AP-new=1.0000 F1-new=1.0000 threshold=0.500000" in output
    assert "weighted_ensemble (1.0, 3.0): AP-new=1.0000 F1-new=1.0000 threshold=0.250000" in output

def test_far_spread_focal_only_upweights_eligible_positives():
    torch = pytest.importorskip("torch")
    from src.data import fire_distances
    from src.train import focal_per_pixel, masked_spread_focal

    today = np.zeros((2, 8, 8), dtype=np.float32)
    today[0, 0, 0] = 1
    distance = fire_distances(today)
    assert distance[0, 3, 4] == 5
    assert distance[0, 4, 4] > 5
    assert np.isinf(distance[1]).all()

    target = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
    valid = torch.tensor([True, True, True, False, True])
    spread = torch.tensor([True, True, True, True, False])
    far = torch.tensor([True, False, True, True, True])
    logits = torch.zeros_like(target)
    base = masked_spread_focal(logits, target, valid, spread, spread_weight=1)
    weighted = masked_spread_focal(logits, target, valid, spread, far, spread_weight=1,
                                   far_positive_multiplier=2)
    added = focal_per_pixel(logits, target)[0] * (1 + 4 / 3) / 2
    torch.testing.assert_close(weighted, base + added)

def test_fire_features_distance_and_downwind_alignment():
    from src.data import fire_features

    raw = np.zeros((len(INPUT_CHANNELS), 3, 5), dtype=np.float32)
    raw[TMMX_IDX] = 300
    raw[INPUT_CHANNELS.index("th")] = 270
    raw[INPUT_CHANNELS.index("vs")] = 5
    assert not fire_features(raw, "distance_wind").any()
    raw[PREV_FIRE_IDX, 1, 2] = 1
    proximity, alignment = fire_features(raw, "distance_wind")
    np.testing.assert_array_equal(proximity, fire_features(raw, "distance")[0])
    np.testing.assert_allclose(proximity[1], [1/3, 0.5, 1, 0.5, 1/3])
    np.testing.assert_allclose(alignment[1], [-1, -1, 0, 1, 1])
    raw[TMMX_IDX, 1, 4] = 0
    assert fire_features(raw, "distance_wind")[1, 1, 4] == 0

def test_distance_heads_route_prediction_and_gradient():
    torch = pytest.importorskip("torch")
    from src.train import routed_fire_logits

    logits = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]], requires_grad=True)
    far = torch.tensor([[[[False, True]]]])
    prediction = routed_fire_logits(logits, far)
    torch.testing.assert_close(prediction, torch.tensor([[[[1.0, 4.0]]]]))
    prediction.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]]))
