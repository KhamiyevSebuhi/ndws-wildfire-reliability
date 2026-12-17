"""H8 integer translations and low-pass encoder downsampling."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from .models.band_graph import BandGraph

DIRECTIONS = ((1,0),(-1,0),(0,1),(0,-1))


def translate(x, dy, dx, fill=0):
    """Translate the final two dimensions without wrapping."""
    h,w = x.shape[-2:]
    if abs(dy)>=h or abs(dx)>=w:
        raise ValueError("No overlap")
    z = torch.full_like(x, fill)
    z[...,max(0,dy):h+min(0,dy),max(0,dx):w+min(0,dx)] = x[
        ...,max(0,-dy):h-max(0,dy),max(0,-dx):w-max(0,dx)]
    return z


class ShiftWindows(Dataset):
    def __init__(self,dataset,seed):
        self.dataset = dataset
        self.rng = np.random.default_rng(seed+7000)
        self.counts = [0]*5

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        x,y = self.dataset[index]
        i = int(self.rng.integers(8))
        self.counts[min(i,4)] += 1
        if i>=4:
            return x,y
        d = DIRECTIONS[i]
        return translate(x,*d),translate(y,*d,fill=-1)


class BlurPool(nn.Module):
    def __init__(self):
        super().__init__()
        v = torch.tensor([1.,2.,1.])/4
        self.register_buffer("kernel",torch.outer(v,v)[None,None])

    def forward(self,x):
        z = F.max_pool2d(x,2,1)
        c = x.shape[1]
        return F.conv2d(F.pad(z,(1,1,1,1),mode="reflect"),
                        self.kernel.to(z).expand(c,1,3,3),stride=2,groups=c)


class BlurGraph(BandGraph):
    def __init__(self):
        super().__init__()
        self.pool = BlurPool()
