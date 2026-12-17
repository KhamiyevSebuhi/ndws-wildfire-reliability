"""NDWS adaptation of the WSTS distance-band attention at encoder stride eight."""
import torch
from torch import nn
from .band_graph import BandGraph
from .fire_graph import source_edges
from ..constants import PREV_FIRE_IDX


class NDWSBandContext(nn.Module):
    # Share message computation, but build edges from the NDWS fire channel only.
    messages = BandGraph.messages
    source_features = BandGraph.source_features
    edge_gate = BandGraph.edge_gate

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Conv2d(width, 16, 1)
        self.mix = nn.Sequential(nn.Linear(36, 32), nn.ReLU(), nn.Linear(32, 17))
        self.score = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        self.bias = nn.Parameter(torch.zeros(3))
        self.audit = None
        self.project = nn.Conv2d(16, width, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def edges(self, inputs):
        # The original routine expects fire at 0 and wind components at 6:8.
        # No synthetic wind is inferred from the normalized NDWS channels.
        fire = inputs[:, PREV_FIRE_IDX:PREV_FIRE_IDX + 1]
        geometry = torch.cat((fire, fire.new_zeros(len(fire), 7, *fire.shape[-2:])), 1)
        return source_edges(geometry, 4, distance_bands=True)

    def forward(self, features, inputs):
        if inputs.shape[-2:] != tuple(8*n for n in features.shape[-2:]):
            raise ValueError("The NDWS graph requires an encoder stride of eight")
        return features + self.project(self.messages(self.embed(features), inputs))
