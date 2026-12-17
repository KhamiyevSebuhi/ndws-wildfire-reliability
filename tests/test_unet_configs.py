"""Exercise all tracked shared U-Net configurations on synthetic inputs only."""
from pathlib import Path

import pytest
import torch
import yaml

from src.data import FIRE_FEATURE_MODES
from src.train import build_model

ROOT = Path(__file__).resolve().parents[1]


def unet_configs():
    patterns = ("unet*.yaml", "phase4/unet*.yaml", "phase5d/l*.yaml")
    paths = [path for pattern in patterns for path in (ROOT / "configs").glob(pattern)]
    for path in sorted(paths):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if isinstance(cfg, dict) and cfg.get("model", "unet") == "unet" and "features" in cfg:
            yield pytest.param(cfg, id=path.relative_to(ROOT).as_posix())


@pytest.mark.parametrize("cfg", unet_configs())
@torch.inference_mode()
def test_unet_config_forward(cfg):
    model = build_model(cfg, restore=True).cpu().eval()
    side = cfg.get("crop_size") or 64
    channels = len(cfg.get("channels") or range(12))
    channels += FIRE_FEATURE_MODES.get(cfg.get("fire_feature_mode"), 0)
    logits = model(torch.zeros(1, channels, side, side))
    assert logits.shape == (1, 2 if cfg.get("distance_heads") else 1, side, side)
    assert torch.isfinite(logits).all()
