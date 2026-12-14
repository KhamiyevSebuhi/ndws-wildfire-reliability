"""Bounded synthetic comparison, not a trainer. Prints JSON; no dataset access."""
import argparse
import json
import statistics
import time

import torch

from .models.segformer import SegFormerB0
from .models.resnet_unet import ResNetUNet


def measure(kind, size, batch, precision, device):
    torch.manual_seed(42)
    model = (SegFormerB0() if kind == 'segformer' else ResNetUNet(freeze_early=kind == 'resnet_frozen')).to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=128, enabled=device == 'cuda' and precision == 'fp16')
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
    x = torch.randn(batch, 12, size, size, device=device)
    y = torch.randint(0, 2, (batch, 1, size, size), device=device).float()
    valid = torch.rand_like(y) > .05
    def sync():
        if device == 'cuda': torch.cuda.synchronize()
    def step(training):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device, dtype=dtype, enabled=precision != 'fp32'):
                z = model(x)
                if not training:
                    return
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.where(valid, y, 0.), reduction='none')
                loss = loss.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                scaler.step(opt); scaler.update()
            assert torch.isfinite(z).all()
    result = dict(model=kind, device=device, resolution=size, batch=batch, precision=precision,
                  warmups=2, iterations=3, parameters=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    for name, training in [('forward', False), ('training_step', True)]:
        model.train(training)
        for _ in range(2): step(training)
        sync()
        if device == 'cuda': torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            sync(); start = time.perf_counter(); step(training); sync()
            times.append((time.perf_counter() - start) * 1000)
        ms = statistics.median(times)
        result[name] = dict(ms=ms, samples_per_second=batch * 1000 / ms,
                            allocated=torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                            reserved=torch.cuda.max_memory_reserved() if device == 'cuda' else None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = p.parse_args()
    torch.set_num_threads(2)
    # Increase batch gradually at 32px; paired 64px controls at B=2 only.
    precisions = ['fp32']
    if a.device == 'cuda' and torch.cuda.is_bf16_supported(): precisions.append('bf16')
    for size, batches in [(32, [2, 8, 16, 32]), (64, [2])]:
        for batch in batches:
            for precision in precisions:
                for kind in ['segformer', 'resnet', 'resnet_frozen']:
                    if size == 32 and batch != 2 and (precision != precisions[-1] or kind != 'segformer'): continue
                    try:
                        result = measure(kind, size, batch, precision, a.device)
                        print(json.dumps(result), flush=True)
                        if a.device == 'cuda' and result['training_step']['reserved'] > .75 * torch.cuda.get_device_properties(0).total_memory:
                            return
                    except torch.cuda.OutOfMemoryError:
                        print(json.dumps(dict(model=kind, batch=batch, resolution=size, status='OOM')), flush=True)
                        return
                    if a.device == 'cuda':
                        torch.cuda.empty_cache()
                        if torch.cuda.memory_reserved() > .75 * torch.cuda.get_device_properties(0).total_memory: return


if __name__ == '__main__': main()
