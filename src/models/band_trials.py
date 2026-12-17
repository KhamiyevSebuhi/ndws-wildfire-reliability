"""Independent distance-band hypotheses. All temporal inputs end today."""
import math
import torch
from .fire_graph import source_edges
from torch import nn
from torch.nn import functional as F
from .band_graph import BandGraph


def tracks(inputs):
    """Trace nearest active centroid links back through consecutive days within 16 px."""
    with torch.autocast(device_type=inputs.device.type,enabled=False):
        fire = inputs[:,[2,3,4,5,0]].float()
        b,_,h,w = fire.shape
        xy = torch.stack(torch.meshgrid(torch.arange(h,device=fire.device),
                         torch.arange(w,device=fire.device),indexing="ij")).float()
        mass = F.avg_pool2d(fire,8).flatten(2)
        sums = F.avg_pool2d((fire[:,:,None]*xy).flatten(1,2),8).reshape(b,5,2,-1)
        centers = sums.transpose(2,3)/mass.clamp_min(1/64).unsqueeze(-1)
        d = torch.cdist(centers[:,1:],centers[:,:-1],compute_mode="donot_use_mm_for_euclid_dist")
        lengths,links = d.masked_fill(mass[:,:-1,None]==0,torch.inf).min(-1)
        batch = torch.arange(b,device=fire.device)[:,None]
        node = torch.arange(mass.size(2),device=fire.device)[None,:].expand(b,-1)
        alive = mass[:,-1]>0
        result = []
        for t in range(3,-1,-1):
            alive = alive & (lengths[batch,t,node]<=16)
            prev = links[batch,t,node]
            delta = (centers[batch,t+1,node]-centers[batch,t,prev])/16
            change = mass[batch,t+1,node]-mass[batch,t,prev]
            step = torch.cat((delta,change[...,None],alive.float()[...,None]),-1)
            result.append(step*alive[...,None])
            node = prev
        return torch.cat(result,-1)


class TemporalGraph(BandGraph):
    def __init__(self):
        super().__init__()
        self.motion = nn.Linear(16,16,bias=False)

    def source_features(self,nodes,inputs):
        return nodes+self.motion(tracks(inputs)).to(nodes.dtype)




class WindGraph(BandGraph):
    """Add an explicit positive downwind bias to the existing edge gate."""
    def __init__(self):
        super().__init__()
        self.strength = nn.Parameter(torch.tensor(0.))

    def edge_gate(self,raw,edge):
        bias = F.softplus(self.strength)*edge[...,3:4]
        return (raw[...,16:].float()+bias).sigmoid().to(raw.dtype)


class LearnedGraph(BandGraph):
    """Hard band membership with a smooth surrogate gradient on selected edges."""
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(2))

    def cuts(self):
        return self.offset.new_tensor([5.,15.])+self.offset.new_tensor([4.,5.])*torch.tanh(4*self.offset)

    def edges(self,inputs):
        idx,edge,valid = source_edges(inputs,4,distance_bands=True,cuts=self.cuts())
        scale = max(inputs.shape[-2:])
        return idx,torch.cat((edge,edge[...,2:3]*scale),-1),valid

    def edge_gate(self,raw,edge):
        lo,hi = self.cuts().unbind()
        d = edge[...,4].unflatten(-1,(3,-1))
        left = (lo-d).sigmoid()
        right = (hi-d).sigmoid()
        prob = torch.stack((left[:,:,0],right[:,:,1]-left[:,:,1],1-right[:,:,2]),2)
        soft = prob.flatten(2)[...,None]
        return raw[...,16:].sigmoid()*(1+(soft-soft.detach())).to(raw.dtype)


def priority(inputs):
    # Activity and one-day growth buy up to one patch of distance within a band.
    counts = F.avg_pool2d(inputs[:,[0,5]].float(),8).flatten(2)*64
    today,yesterday = counts.unbind(1)
    return 4*torch.log1p(today)/math.log(65) + 4*torch.tanh((today-yesterday)/4)


class DynamicGraph(BandGraph):
    def edges(self,inputs):
        return source_edges(inputs,4,distance_bands=True,priority=priority(inputs))
