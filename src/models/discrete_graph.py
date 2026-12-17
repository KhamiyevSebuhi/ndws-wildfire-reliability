"""Discrete destination-specific routing for V1."""
import torch
from torch import nn
from torch.nn import functional as F
from .fire_graph import GraphUNet, source_edges


def route(logits, valid):
    # For 3, 5, 6 or 7 available sources, the last choice uses all of them.
    n = valid.sum(-1,keepdim=True)
    caps = n.new_tensor([1,2,4,8])
    allowed = n > n.new_tensor([-1,1,2,4])
    probs = logits.float().masked_fill(~allowed,-torch.inf).softmax(-1)
    index = probs.argmax(-1)
    hard = F.one_hot(index,4).float()
    weights = hard + (probs - probs.detach())
    return weights, caps[index].minimum(n.squeeze(-1))


class DiscreteGraph(GraphUNet):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(16,4)
        nn.init.zeros_(self.router.weight)
        with torch.no_grad():
            self.router.bias.copy_(torch.tensor([0.,0.,.02,0.]))
        self.audit = None

    def messages(self,features,inputs):
        idx,edge,valid = source_edges(inputs,8)
        nodes = features.flatten(2).transpose(1,2)
        source = nodes[torch.arange(len(nodes),device=nodes.device)[:,None,None],idx]
        dest = nodes[:,:,None].expand_as(source)
        raw = self.mix(torch.cat((source,dest,edge.to(source.dtype)),dim=-1))
        msg = (raw[...,:16]*raw[...,16:].sigmoid()).masked_fill(~valid[...,None],0)
        weights,degree = route(self.router(nodes),valid)
        if self.audit is not None:
            self.audit.append(torch.stack((valid.sum(-1),degree),-1).detach().cpu())
        sums = torch.stack([msg[:,:,:k].sum(2) for k in (1,2,4,8)],2)
        out = (sums * weights[...,None].to(sums.dtype)).sum(2)
        return out.transpose(1,2).reshape_as(features)
