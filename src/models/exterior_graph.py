"""Packed exterior nodes for the existing 8-pixel bottleneck grid."""
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from .band_graph import BandGraph


def exterior_edges(active,wind,hour,r,c,size):
    """Four nearest active pixels outside the crop per destination, input day only."""
    outside = active.copy()
    outside[r:r+size,c:c+size] = False
    points = np.argwhere(outside)
    packed = np.zeros((size,size),np.float32)
    if not len(points):
        return packed
    axis = np.arange(0,size,8)+3.5
    dest = np.stack(np.meshgrid(axis+r,axis+c,indexing="ij"),-1).reshape(-1,2)
    dist,idx = cKDTree(points).query(dest,k=4)
    valid = np.isfinite(dist)
    src = points[np.where(valid,idx,0)]
    a,b = src[...,0],src[...,1]
    delta = dest[:,None]-src
    along = (delta*wind[:2,a,b].transpose(1,2,0)).sum(-1)/dist
    edges = np.stack((delta[...,0]/size,delta[...,1]/size,dist/size,along,
                      hour[a,b]/24,wind[2,a,b],1/(1+dist),valid),-1)
    packed.reshape(-1,64)[:,:32] = np.where(valid[...,None],edges,0).reshape(-1,32)
    return packed


class ExteriorGraph(BandGraph):
    def __init__(self,edge_dropout=0.):
        super().__init__()
        self.edge_dropout = nn.Dropout(edge_dropout)
        self.exterior = nn.Sequential(nn.Linear(23,24),nn.ReLU(),nn.Linear(24,17))
        nn.init.zeros_(self.exterior[-1].weight)
        nn.init.zeros_(self.exterior[-1].bias)

    def forward(self,x):
        if x.shape[1]!=11:
            raise ValueError("Expected ten raster channels and one packed edge plane")
        return self.forward_graph(x[:,:10],x)

    def messages(self,features,inputs):
        local = super().messages(features,inputs[:,:10])
        nodes = features.flatten(2).transpose(1,2)
        edges = inputs[:,10].reshape(len(nodes),nodes.size(1),64)[...,:32].unflatten(-1,(4,8))
        query = nodes[:,:,None].expand(-1,-1,4,-1)
        raw = self.exterior(torch.cat((query,edges[...,:7].to(query.dtype)),-1))
        msg = raw[...,:16]*self.edge_dropout(raw[...,16:].sigmoid())
        msg = msg.masked_fill(edges[...,7:]==0,0).sum(2)
        return local+msg.transpose(1,2).reshape_as(features)
