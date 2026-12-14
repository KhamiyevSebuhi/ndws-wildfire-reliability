"""Offline ResNet checks. Real ImageNet initialization is verified separately."""
import pytest
import torch
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights

from src.models import resnet_unet as module
from src.models.resnet_unet import ResNetUNet, adapt_input_weight
from src.metrics import compute_metrics


@pytest.fixture(autouse=True)
def bounded_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network forbidden")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield
    torch.set_num_threads(old)


def loss_fn(logits, y, valid):
    # Test-only masked loss; no shared loss exists yet.
    safe = torch.where(valid, y, 0.)
    return F.binary_cross_entropy_with_logits(logits, safe, reduction="none").masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


@pytest.mark.parametrize("size", [32, 64, 65])
def test_forward_backward(size):
    model = ResNetUNet()
    out = model(torch.randn(2, 12, size, size + (size == 65)))
    assert out.shape == (2, 1, size, size + (size == 65)) and torch.isfinite(out).all()
    y = torch.randint(0, 2, out.shape).float()
    loss = loss_fn(out, y, torch.ones_like(y, dtype=torch.bool))
    loss.backward()
    for part in (model.encoder, model.decoder):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in part.parameters())
    assert all(torch.isfinite(torch.tensor(v)) for v in compute_metrics(out.sigmoid(), y).values())
    model.eval()
    with torch.no_grad():
        model.head.weight.zero_(); model.head.bias.fill_(-2)
        assert torch.allclose(model(torch.randn(1, 12, size, size)), torch.full((1, 1, size, size), -2.))


def test_adaptation_exact():
    w = torch.arange(6.).reshape(2, 3, 1, 1)
    expected = torch.tensor([.25, 1.]).reshape(2, 1, 1, 1).expand(2, 12, 1, 1)
    torch.testing.assert_close(adapt_input_weight(w), expected, rtol=0, atol=0)


def test_mock_pretrained_variants(monkeypatch):
    reference = resnet18(weights=None).state_dict()
    def fake(weights):
        m = resnet18(weights=None)
        m.load_state_dict(reference)
        return m
    monkeypatch.setattr(module, "resnet18", fake)
    torch.manual_seed(7); d = ResNetUNet(ResNet18_Weights.IMAGENET1K_V1)
    torch.manual_seed(7); e = ResNetUNet(ResNet18_Weights.IMAGENET1K_V1, True)
    c = ResNetUNet()
    assert sum(p.numel() for p in c.parameters()) == sum(p.numel() for p in d.parameters()) == sum(p.numel() for p in e.parameters())
    for k, v in d.state_dict().items():
        torch.testing.assert_close(v, e.state_dict()[k], rtol=0, atol=0)
    for k, v in reference.items():
        if k.startswith('fc.'):
            continue
        expected = adapt_input_weight(v) if k == 'conv1.weight' else v
        torch.testing.assert_close(d.encoder.state_dict()[k], expected)
    assert not torch.equal(c.encoder.conv1.weight, d.encoder.conv1.weight)


def test_freezing_optimizer_and_checkpoint(tmp_path):
    model = ResNetUNet(freeze_early=True).train()
    assert model.encoder.conv1.weight.requires_grad
    for name, p in model.named_parameters():
        assert p.requires_grad == (not name.startswith(('encoder.layer1.', 'encoder.layer2.')))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
    out = model(torch.randn(2, 12, 32, 32))
    y = torch.randint(0, 2, out.shape).float()
    loss_fn(out, y, torch.ones_like(y, dtype=torch.bool)).backward()
    assert all(p.grad is None for name in model.frozen_names for p in getattr(model.encoder, name).parameters())
    opt.step()
    for k, v in model.state_dict().items():
        if k.startswith(('encoder.layer1.', 'encoder.layer2.')):
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    assert not torch.equal(model.head.weight, before['head.weight'])
    path = tmp_path / 'state.pt'; torch.save(model.state_dict(), path)
    restored = ResNetUNet(freeze_early=True)
    restored.load_state_dict(torch.load(path, weights_only=True))
    restored.train()
    assert not restored.encoder.layer1.training and not restored.encoder.layer2.training
    model.eval(); restored.eval(); x = torch.randn(1, 12, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


def test_seed_and_small_batch():
    torch.manual_seed(7); a = ResNetUNet()
    torch.manual_seed(7); b = ResNetUNet()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    with pytest.raises(ValueError, match='BatchNorm'):
        a(torch.randn(1, 12, 32, 32))
    assert a(torch.randn(1, 12, 64, 64)).shape == (1, 1, 64, 64)
    with pytest.raises(ValueError, match='Expected'):
        a(torch.randn(2, 3, 64, 64))
    with pytest.raises(ValueError, match='Expected'):
        a(torch.randn(2, 12, 31, 31))
    with pytest.raises(TypeError):
        a(torch.zeros(2, 12, 64, 64, dtype=torch.int64))


def test_masking():
    z = torch.randn(2, 1, 4, 4, requires_grad=True)
    y = torch.randint(0, 2, z.shape).float(); v = torch.rand_like(y) > .5
    torch.testing.assert_close(loss_fn(z, y, v), loss_fn(z, y.masked_fill(~v, float('nan')), v))
    loss = loss_fn(z, y, torch.zeros_like(v)); loss.backward()
    assert loss.item() == 0 and z.grad.abs().sum() == 0


def test_synthetic_loader(tmp_path):
    import json
    from src.fake_data import write_fake
    from src import prepare_data
    from src.constants import INPUT_CHANNELS
    from src.data import get_dataloaders
    raw = tmp_path / 'raw'; proc = tmp_path / 'proc'; proc.mkdir()
    write_fake(raw, tiles=8, seed=1)
    files = prepare_data.find_files(raw)
    for s in ('train', 'val'):
        prepare_data.convert_split(files[s], proc, s)
    (proc / 'stats.json').write_text(json.dumps({'channels': INPUT_CHANNELS, 'stats': prepare_data.train_stats(proc)}))
    loader = get_dataloaders(proc, batch_size=2, num_workers=0, crop_size=32)
    model = ResNetUNet()
    x, y, v = next(iter(loader['train'])); z = model(x)
    loss_fn(z, y, v).backward()
    assert torch.isfinite(z).all() and compute_metrics(z.sigmoid(), y, v)['n_valid'] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_step(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unsupported')
    model = ResNetUNet().cuda()
    opt = torch.optim.AdamW(model.parameters())
    # Default 65536 overflows this small-batch BN gradient on this GPU.
    # Explicit conservative scale for a bounded correctness check, not a training policy.
    scaler = torch.amp.GradScaler('cuda', init_scale=128, enabled=dtype == torch.float16)
    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        z = model(torch.randn(2, 12, 32, 32, device='cuda'))
        y = torch.randint(0, 2, z.shape, device='cuda').float()
        loss = loss_fn(z, y, torch.ones_like(y, dtype=torch.bool))
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    scaler.step(opt); scaler.update()
