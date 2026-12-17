"""H6: sparse active-patch to destination message passing using batched PyTorch."""
import torch
from torch import nn
from torch.nn import functional as F

from .unet import UNET


def distance_groups(d2):
    """Disjoint distance bands in squared input-pixel units, excluding empty sources."""
    return torch.stack((d2 <= 25, (d2 > 25) & (d2 <= 225),
                        (d2 > 225) & d2.isfinite()), dim=2)


def source_edges(x, k, *, hour=False, distance_bands=False, priority=None, cuts=None):
    """Return nearest active patches, edge attributes and validity, per sample."""
    b, _, h, w = x.shape
    if h % 8 or w % 8:
        raise ValueError("Expected dimensions divisible by 8")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        rr, cc = torch.meshgrid(torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
        coords = torch.stack((rr, cc)).float().unsqueeze(0)
        active = x[:, :1]
        def pool(a):
            return F.avg_pool2d(a, 8).flatten(2).transpose(1, 2)
        mass = pool(active)
        centers = pool(coords * active) / mass.clamp_min(1/64)
        wind = pool(x[:, 6:8] * active) / mass.clamp_min(1/64)
        dest = pool(coords)
        d2 = (dest[None, :, :, 0].transpose(1, 2) - centers[:, None, :, 0]).square()
        d2 += (dest[None, :, :, 1].transpose(1, 2) - centers[:, None, :, 1]).square()
        d2.masked_fill_(mass.transpose(1, 2) == 0, torch.inf)
        if distance_bands:
            # Select independently before truncation so near patches cannot crowd out far ones.
            if cuts is None:
                bands = distance_groups(d2)
            else:
                lo,hi = cuts.detach().square().unbind()
                bands = torch.stack((d2<=lo,(d2>lo)&(d2<=hi),(d2>hi)&d2.isfinite()),2)
            rank = d2 if priority is None else d2.sqrt()-priority[:,None,:]
            grouped = rank.unsqueeze(2).masked_fill(~bands, torch.inf)
            dist2, idx = grouped.topk(min(k, mass.size(1)), largest=False)
            dist2, idx = dist2.flatten(2), idx.flatten(2)
        else:
            dist2, idx = d2.topk(min(k, mass.size(1)), largest=False)
        valid = dist2.isfinite()
        batch = torch.arange(b, device=x.device)[:, None, None]
        delta = dest[:, :, None] - centers[batch, idx]
        distance = delta.norm(dim=-1, keepdim=True)
        along = (delta * wind[batch, idx]).sum(-1, keepdim=True) / distance.clamp_min(1e-6)
        edge = torch.cat((delta/max(h,w), distance/max(h,w), along), dim=-1)
        if hour:
            time = pool(x[:, 9:10] * active) / mass.clamp_min(1/64)
            edge = torch.cat((edge, time[batch, idx]), dim=-1)
        return idx, edge, valid


class GraphUNet(UNET):
    def __init__(self, mode="graph"):
        super().__init__(in_channels=10, features=(16, 32, 64))
        self.mode = mode
        self.embed = nn.Conv2d(128, 16, 1)
        if mode == "local":
            self.mix = nn.Sequential(nn.Conv2d(16, 11, 1), nn.ReLU(), nn.Conv2d(11, 16, 3, padding=1))
        elif mode in ("graph", "nearest", "timed", "attention", "concat"):
            self.mix = nn.Sequential(nn.Linear(36, 32), nn.ReLU(), nn.Linear(32, 17))
        else:
            raise ValueError(mode)
        self.project = nn.Conv2d(16, 128, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        if mode == "concat":
            self.daily = nn.Sequential(
                nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(),
            )
            self.history = nn.Sequential(nn.Conv2d(80, 143, 1), nn.ReLU(),
                                         nn.Conv2d(143, 16, 1), nn.Conv2d(16, 128, 1, bias=False))
            nn.init.zeros_(self.history[-1].weight)
        if mode == "timed":
            # Match H6 initialization on all shared features.
            layer = self.mix[0]
            expanded = nn.Linear(37, 32)
            with torch.no_grad():
                expanded.weight[:, :36].copy_(layer.weight)
                expanded.weight[:, 36].zero_()
                expanded.bias.copy_(layer.bias)
            self.mix[0] = expanded

    def messages(self, features, inputs):
        if self.mode == "local":
            return self.mix(features)
        idx, edge, valid = source_edges(inputs, 1 if self.mode == "nearest" else 4, hour=self.mode == "timed")
        nodes = features.flatten(2).transpose(1, 2)
        source = nodes[torch.arange(len(nodes), device=nodes.device)[:, None, None], idx]
        dest = nodes[:, :, None].expand_as(source)
        raw = self.mix(torch.cat((source, dest, edge.to(source.dtype)), -1))
        if self.mode == "attention":
            # Competition across valid source patches, with zero contribution on empty tiles.
            logits = raw[..., 16].float().masked_fill(~valid, torch.finfo(torch.float32).min)
            weights = logits.softmax(dim=2).masked_fill(~valid, 0)
            msg = raw[..., :16] * weights[..., None].to(raw.dtype)
        else:
            msg = raw[..., :16] * raw[..., 16:].sigmoid()
        out = msg.masked_fill(~valid[..., None], 0).sum(2)
        return out.transpose(1, 2).reshape_as(features)

    def forward(self, x):
        return self.forward_graph(x, x)

    def forward_graph(self, x, inputs):
        skips = []
        for block in self.downs:
            skips.append(block(x))
            x = self.pool(skips[-1])
        x = self.bottleneck(x)
        x = x + self.project(self.messages(self.embed(x), inputs))
        if self.mode == "concat":
            masks = inputs[:, [2, 3, 4, 5, 0]]
            daily = self.daily(masks.flatten(0, 1).unsqueeze(1))
            x = x + self.history(daily.unflatten(0, (len(x), 5)).flatten(1, 2))
        for i, skip in enumerate(reversed(skips)):
            x = self.ups[2*i](x)
            x = self.ups[2*i+1](torch.cat((skip, x), 1))
        return self.output_logits(x, skips[0])

    def output_logits(self, decoder, fine):
        return self.final_conv(decoder)
