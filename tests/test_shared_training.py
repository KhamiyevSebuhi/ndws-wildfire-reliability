"""Run the actual shared trainer on temporary train and validation fixtures."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src import prepare_data
from src.fake_data import write_fake
from src.metrics import compute_metrics
from src import train


CONFIGS = ("unet_focal", "segformer_b0_scratch", "resnet18_unet_scratch",
           "resnet18_unet_pretrained", "resnet18_unet_frozen")


@pytest.fixture(scope="module")
def arrays(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared")
    write_fake(root / "raw", tiles=5)
    prepare_data.main(["--raw-dir", str(root / "raw"), "--out-dir", str(root),
                       "--notes", str(root / "notes.md"), "--train-val-only"])
    assert set(json.loads((root / "meta.json").read_text())["splits"]) == {"train", "val"}
    assert not (root / "test_x.npy").exists() and not (root / "test_y.npy").exists()
    return root


@pytest.mark.parametrize("name", CONFIGS)
def test_shared_training(name, arrays, tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and name != "unet_focal" and torch.cuda.is_bf16_supported()
    cfg.update(data_dir=str(arrays), run_dir=str(tmp_path), epochs=1, batch_size=3,
               num_workers=2 if name == "segformer_b0_scratch" else 0,
               device=str(device), amp=amp)
    if name.endswith(("_pretrained", "_frozen")):
        from torchvision.models import ResNet18_Weights, resnet18
        # Use actual cached official weights when explicitly requested.
        if not os.getenv("NDWS_VERIFY_IMAGENET"):
            source = resnet18(weights=None).state_dict()
            monkeypatch.setattr(ResNet18_Weights, "get_state_dict", lambda *a, **k: source)

    step = torch.optim.AdamW.step
    steps = []

    def checked_step(optimizer, *args, **kwargs):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        assert all(p.requires_grad for p in parameters)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        if name.endswith("_frozen"):
            assert sum(p.numel() for p in parameters) == 11831713
        steps.append(True)
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", checked_step)
    train.train(cfg)
    assert len(steps) == 1
    if name.endswith("_frozen"):
        from torchvision.models import ResNet18_Weights

        def forbidden(*args, **kwargs):
            pytest.fail("Resume requested pretrained source weights")

        monkeypatch.setattr(ResNet18_Weights, "get_state_dict", forbidden)
        cfg["epochs"] = 2
        train.train(cfg, resume=True)
        assert len(steps) == 2

    model = train.build_model(cfg, restore=True).to(device)
    state = torch.load(tmp_path / "best.pt", weights_only=True)
    model.load_state_dict(state)
    labels = np.load(arrays / "val_y.npy")
    loaders = train.make_loaders(cfg, list(range(12)), device, 1)
    reference, scores = train.validate(model, loaders["val"], labels, device, amp, train.masked_focal)
    stored = np.load(tmp_path / "val_pred.npy")
    assert stored.shape == (4, 64, 64) and stored.dtype == np.float16
    assert np.isfinite(stored).all() and stored.min() >= 0 and stored.max() <= 1
    np.testing.assert_array_equal(stored, reference.astype(np.float16))
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["val"] == scores
    quantized = compute_metrics(stored, labels)
    assert abs(quantized["auc_pr"] - scores["auc_pr"]) < .01
    print(name, "serialization deltas", {k: quantized[k] - scores[k] for k in ("auc_pr", "f1")})


def test_resnet_matched_initialization(monkeypatch):
    from torchvision.models import ResNet18_Weights, resnet18

    if not os.getenv("NDWS_VERIFY_IMAGENET"):
        source = resnet18(weights=None).state_dict()
        monkeypatch.setattr(ResNet18_Weights, "get_state_dict", lambda *a, **k: source)
    states = []
    for name in CONFIGS[2:]:
        torch.manual_seed(42)
        states.append(train.build_model({"model": name}).state_dict())
    c, d, e = states
    assert {k: v.shape for k, v in c.items()} == {k: v.shape for k, v in d.items()}
    for key in d:
        torch.testing.assert_close(d[key], e[key], rtol=0, atol=0)
        if key.startswith(("decoder.", "head.")):
            torch.testing.assert_close(c[key], d[key], rtol=0, atol=0)
    assert not torch.equal(c["encoder.conv1.weight"], d["encoder.conv1.weight"])


@pytest.mark.parametrize("options", [{"distance_heads": True}, {"channels": ["th"]},
                                     {"fire_feature_mode": "distance"}, {"crop_size": 16}])
def test_reject_incompatible_options(options):
    with pytest.raises(ValueError):
        train.build_model({"model": "segformer_b0_scratch", **options})
