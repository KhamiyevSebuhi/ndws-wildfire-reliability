"""Frozen distance-band network with a shared, gated second source set."""
import torch
from torch import nn
from torch.nn import functional as F
from .band_graph import BandGraph
from .fire_graph import source_edges


class HistoricalGraph(BandGraph):
    def __init__(self, control=False):
        super().__init__()
        self.control = control
        self.requires_grad_(False)
        self.gain = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.train()

    def train(self, mode=True):
        # Freeze running statistics as well as all pretrained parameters.
        super().train(False)
        self.gain.train(mode)
        self.training = mode
        return self

    @staticmethod
    def extra_inputs(inputs, control):
        current = inputs[:,0] > 0
        active = current if control else (inputs[:,2:6]>0).any(1) & ~current
        extra = torch.zeros_like(inputs)
        extra[:,0] = active
        return extra

    def weight_messages(self, msg, inputs, active, idx):
        return msg

    def extra_messages(self, features, inputs):
        # Same four-neighbour operator in both arms. Historical wind is unknown.
        extra = self.extra_inputs(inputs,self.control)
        idx,edge,valid = source_edges(extra,4)
        nodes = features.flatten(2).transpose(1,2)
        src = nodes[torch.arange(len(nodes),device=nodes.device)[:,None,None],idx]
        dst = nodes[:,:,None].expand_as(src)
        raw = self.mix(torch.cat((src,dst,edge.to(src.dtype)),-1))
        msg = raw[...,:16]*self.edge_gate(raw,edge)
        msg = self.weight_messages(msg, inputs, extra[:, :1], idx)
        msg = msg.masked_fill(~valid[...,None],0).sum(2)
        return msg.transpose(1,2).reshape_as(features)

    def messages(self,features,inputs):
        base = super().messages(features,inputs)
        # Require all four pixels around the patch center to be beyond 5 px.
        center = F.max_pool2d(inputs[:,1:2,3:,3:],2,stride=8)
        gate = self.gain(features).tanh() * (center < 1/6)
        return base + gate * self.extra_messages(features,inputs)
