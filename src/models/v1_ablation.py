"""V1 graph neighbourhood and auxiliary count ablations."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .fire_graph import GraphUNet, source_edges


def count_loss(logits, labels, inputs):
    """Compare log counts after correcting the weighted BCE logit offset."""
    valid = (labels != -1) & (inputs[:,1] < (1/6)) & ~(inputs[:,2:6] > 0).any(1)
    expected = ((logits.float() - math.log(20)).sigmoid() * valid).sum((1,2))
    actual = (valid & (labels == 1)).sum((1,2))
    return .01 * F.smooth_l1_loss(expected.log1p(), actual.float().log1p())


def spaced_ranks(valid):
    """Pick four distinct source ranks if available, including a more distant patch."""
    n = valid.sum(2,keepdim=True)
    ranks = torch.tensor([0,1,3,7],device=valid.device)
    fallback = torch.tensor([0,1,2,3],device=valid.device)
    return torch.where(n >= 5, ranks.minimum(n-1), fallback).clamp_max(valid.size(2)-1)


class V1Ablation(GraphUNet):
    def __init__(self, mode):
        super().__init__("graph")
        if mode not in ("adaptive","multiscale","count","graph"):
            raise ValueError(mode)
        self.variant = mode
        if mode == "adaptive":
            self.router = nn.Linear(16,4)

    def messages(self, features, inputs):
        if self.variant in ("count","graph"):
            return super().messages(features,inputs)
        idx, edge, valid = source_edges(inputs,8)
        nodes = features.flatten(2).transpose(1,2)
        if self.variant=="multiscale":
            ranks = spaced_ranks(valid)[:,:,:min(4,valid.size(2))]
            idx = idx.gather(2,ranks)
            valid = valid.gather(2,ranks)
            edge = edge.gather(2,ranks[...,None].expand(-1,-1,-1,4))
        source = nodes[torch.arange(len(nodes),device=nodes.device)[:,None,None],idx]
        dest = nodes[:,:,None].expand_as(source)
        raw = self.mix(torch.cat((source,dest,edge.to(source.dtype)),dim=-1))
        msg = raw[...,:16] * raw[...,16:].sigmoid()
        msg = msg.masked_fill(~valid[...,None],0)
        if self.variant=="adaptive":
            weights = self.router(nodes).float().softmax(-1)
            sums = torch.stack([msg[:,:,:k].sum(2) for k in (1,2,4,8)],2)
            out = (sums * weights[...,None].to(sums.dtype)).sum(2)
        else:
            out = msg.sum(2)
        return out.transpose(1,2).reshape_as(features)
