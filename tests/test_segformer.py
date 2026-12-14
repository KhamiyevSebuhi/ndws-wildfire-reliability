"""Offline synthetic checks; no real dataset or pretrained artifacts are used."""

import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.constants import INPUT_CHANNELS, N_CHANNELS
from src.data import get_dataloaders, load_split
from src.fake_data import write_fake
from src.metrics import compute_metrics
from src.models.segformer import SegFormerB0
from src import prepare_data


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Pretrained loading/network access is forbidden in model tests")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(SegformerForSemanticSegmentation, "from_pretrained", forbidden)
    monkeypatch.setattr(SegformerConfig, "from_pretrained", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    # Small CPU tensors are faster with bounded thread counts. Restore global state.
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        yield
    torch.set_num_threads(threads)


def masked_bce(logits, target, valid):
    """Test-only loss until Senan supplies the shared loss and all-invalid policy."""
    safe_target = torch.where(valid, target, 0.0)
    per_pixel = F.binary_cross_entropy_with_logits(logits, safe_target, reduction="none")
    return per_pixel.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


def assert_gradients(model):
    for part in (model.model.segformer.encoder, model.model.decode_head):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) > 0 for g in grads)


def test_construction():
    model = SegFormerB0()
    cfg = model.model.config
    canonical = SegformerConfig()
    for name in ("num_encoder_blocks", "hidden_sizes", "depths", "num_attention_heads",
                 "sr_ratios", "patch_sizes", "strides", "mlp_ratios", "decoder_hidden_size",
                 "hidden_act", "hidden_dropout_prob", "attention_probs_dropout_prob",
                 "classifier_dropout_prob", "drop_path_rate", "layer_norm_eps", "initializer_range"):
        assert getattr(cfg, name) == getattr(canonical, name)
    assert cfg.num_channels == N_CHANNELS == 12 and cfg.num_labels == 1
    assert model.model.segformer.encoder.patch_embeddings[0].proj.in_channels == 12
    assert all(p.requires_grad for p in model.parameters())


def test_forward_raw_logits():
    model = SegFormerB0().eval()
    x = torch.randn(2, N_CHANNELS, 64, 64)
    with torch.no_grad():
        output = model(x)
        expected = F.interpolate(model.model(pixel_values=x).logits, size=(64, 64),
                                 mode="bilinear", align_corners=False)
        assert output.shape == (2, 1, 64, 64)
        assert output.is_floating_point() and torch.isfinite(output).all()
        torch.testing.assert_close(output, expected)
        # Force an out-of-probability-range logit, independent of random initialization.
        model.model.decode_head.classifier.weight.zero_()
        model.model.decode_head.classifier.bias.fill_(-2)
        torch.testing.assert_close(model(x), torch.full_like(output, -2))


def test_backward():
    model = SegFormerB0().train()
    logits = model(torch.randn(2, N_CHANNELS, 64, 64))
    target = torch.randint(0, 2, logits.shape).float()
    valid = torch.rand_like(target) > 0.1
    loss = masked_bce(logits, target, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert_gradients(model)


def test_invalid_pixel_masking():
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    target = torch.randint(0, 2, logits.shape).float()
    valid = torch.rand_like(target) > 0.5
    expected = masked_bce(logits, target, valid)
    for value in (-1.0, 100.0, float("nan"), float("inf")):
        changed = target.masked_fill(~valid, value)
        torch.testing.assert_close(masked_bce(logits, changed, valid), expected)
    expected.backward()
    assert torch.count_nonzero(logits.grad[~valid]) == 0
    logits.grad = None
    loss = masked_bce(logits, torch.full_like(target, float("nan")), torch.zeros_like(valid))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad) == 0


def test_checkpoint_roundtrip(tmp_path):
    model = SegFormerB0().eval()
    x = torch.randn(2, N_CHANNELS, 64, 64)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = SegFormerB0().eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


def test_seed_reproducibility():
    torch.manual_seed(42)
    a = SegFormerB0()
    torch.manual_seed(42)
    b = SegFormerB0()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_synthetic_dataloader_integration(tmp_path):
    raw, proc = tmp_path / "raw", tmp_path / "proc"
    write_fake(raw, tiles=8, seed=1)
    proc.mkdir()
    files = prepare_data.find_files(raw)
    # Convert only synthetic train/val; no test arrays are needed by this test.
    for split in ("train", "val"):
        prepare_data.convert_split(files[split], proc, split)
    stats = prepare_data.train_stats(proc)
    (proc / "stats.json").write_text(json.dumps({"channels": INPUT_CHANNELS, "stats": stats}))
    loaders = get_dataloaders(proc, batch_size=2, num_workers=0, crop_size=None, seed=42)
    assert set(loaders) == {"train", "val"}
    model = SegFormerB0().train()
    x, y, valid = next(iter(loaders["train"]))
    logits = model(x)
    assert logits.shape == y.shape == valid.shape == (2, 1, 64, 64)
    loss = masked_bce(logits, y, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert_gradients(model)
    model.eval()
    probs, labels, masks = [], [], []
    with torch.no_grad():
        for x, y, valid in loaders["val"]:
            probs.append(model(x).sigmoid())
            labels.append(y)
            masks.append(valid)
    prob, y, valid = map(torch.cat, (probs, labels, masks))
    raw_y = load_split("val", proc)[1]
    np.testing.assert_array_equal(y[:, 0].numpy(), raw_y == 1)
    np.testing.assert_array_equal(valid[:, 0].numpy(), raw_y != -1)
    metrics = compute_metrics(prob, y, valid)
    assert all(np.isfinite(metrics[k]) for k in ("precision", "recall", "f1", "iou", "auc_pr"))
    saved = prob[:, 0].numpy().astype(np.float16)
    assert saved.shape == (len(raw_y), 64, 64) and np.isfinite(saved).all()


@pytest.mark.parametrize("shape", [(2, 12, 28, 64), (2, 12, 64, 28), (2, 3, 64, 64),
                                 (12, 64, 64), (0, 12, 64, 64)])
def test_unsupported_dimensions(shape):
    with pytest.raises(ValueError, match="crop_size=None|Expected nonempty"):
        SegFormerB0()(torch.empty(shape))


def test_integer_input():
    with pytest.raises(TypeError, match="floating-point"):
        SegFormerB0()(torch.zeros(2, 12, 64, 64, dtype=torch.int64))


@pytest.mark.parametrize("size", [(32, 32), (29, 29), (65, 61)])
def test_additional_dimensions(size):
    model = SegFormerB0().train()
    output = model(torch.randn(2, N_CHANNELS, *size))
    assert output.shape == (2, 1, *size) and torch.isfinite(output).all()
    output.mean().backward()
    assert_gradients(model)
