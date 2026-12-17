"""Attention over short, medium and long range fire graph messages."""
import torch
from torch import nn
from .fire_graph import GraphUNet, source_edges


class BandGraph(GraphUNet):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
        self.bias = nn.Parameter(torch.zeros(3))
        self.audit = None

    def edges(self,inputs):
        return source_edges(inputs,4,distance_bands=True)

    def source_features(self,nodes,inputs):
        return nodes

    def edge_gate(self,raw,edge):
        return raw[...,16:].sigmoid()

    def messages(self,features,inputs):
        idx,edge,valid = self.edges(inputs)
        nodes = features.flatten(2).transpose(1,2)
        source = self.source_features(nodes,inputs)[torch.arange(len(nodes),device=nodes.device)[:,None,None],idx]
        dest = nodes[:,:,None].expand_as(source)
        raw = self.mix(torch.cat((source,dest,edge[...,:4].to(source.dtype)),dim=-1))
        msg = (raw[...,:16]*self.edge_gate(raw,edge)).masked_fill(~valid[...,None],0)
        sums = msg.unflatten(2,(3,-1)).sum(3)
        present = valid.unflatten(2,(3,-1)).any(-1)
        query = nodes[:,:,None].expand_as(sums)
        logits = self.score(torch.cat((query,sums),-1)).squeeze(-1).float()+self.bias
        logits = logits.masked_fill(~present,torch.finfo(torch.float32).min)
        weights = logits.softmax(-1).masked_fill(~present,0)
        if self.audit is not None:
            self.audit.append((present.detach().cpu(),weights.detach().cpu()))
        out = (sums*weights[...,None].to(sums.dtype)).sum(2)
        return out.transpose(1,2).reshape_as(features)
