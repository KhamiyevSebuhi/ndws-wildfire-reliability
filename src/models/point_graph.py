"""Single-pass PointRend-inspired refinement for the fixed-band fire graph."""
import torch
from torch import nn
from .band_graph import BandGraph


class PointGraph(BandGraph):
    def __init__(self):
        super().__init__()
        self.refine = True
        # Keep the backbone dropout stream aligned with standard initialization.
        with torch.random.fork_rng(devices=[]):
            self.head = nn.Sequential(nn.Linear(33, 32), nn.ReLU(),
                                      nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def output_logits(self, decoder, fine):
        base = self.final_conv(decoder)
        if not self.refine:
            return base
        flat = base.flatten(1)
        # Rank by proximity to zero in weighted-logit space per window.
        count = max(1, flat.size(1) // 20)
        index = flat.detach().abs().topk(count, largest=False, sorted=False).indices

        def sample(t):
            coords = index.unsqueeze(1).expand(-1, t.size(1), -1)
            return t.flatten(2).gather(2, coords).transpose(1, 2)

        points = torch.cat([sample(fine), sample(decoder), sample(base)], dim=-1)
        delta = self.head(points).squeeze(-1).to(flat.dtype)
        return flat.scatter(1, index, flat.gather(1, index) + delta).view_as(base)
