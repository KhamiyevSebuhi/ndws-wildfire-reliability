"""H4 scales the aggregate graph message at each bottleneck destination."""
import torch
from torch import nn
from .band_graph import BandGraph


class ResidualGate(BandGraph):
    def __init__(self, constant=False):
        super().__init__()
        self.requires_grad_(False)
        self.constant = constant
        self.gain = nn.Conv2d(16,1,1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.gain.weight.requires_grad_(not constant)
        self.gain_audit = None
        self.train()

    def train(self, mode=True):
        super().train(False)
        self.gain.train(mode)
        self.training = mode
        return self

    def scale(self, features):
        if self.constant:
            raw = self.gain.bias.reshape(1,1,1,1).expand_as(features[:,:1])
        else:
            with torch.autocast(device_type=features.device.type,enabled=False):
                raw = self.gain(features.float())
        return 2*torch.sigmoid(raw)

    def messages(self, features, inputs):
        msg = super().messages(features,inputs)
        scale = self.scale(features)
        if self.gain_audit is not None:
            self.gain_audit.append(scale.detach().cpu())
        return (msg.float()*scale).to(msg.dtype)
