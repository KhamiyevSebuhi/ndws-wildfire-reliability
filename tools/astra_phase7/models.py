"""Astra ablations. No external initialization or changes to the shared factory."""
import torch
from torch import nn
import torch.nn.functional as F
from src.models.unet import UNET
from src.models.resnet_unet import ResNetUNet

CONTROLS={'unet':None,'resnet':None,'stride1':'resnet','nopool':'resnet',
          'density':'unet','route':'unet','propagate':'density','local':'unet','attention':'local'}

class Neighborhood(UNET):
    """Separate persistence residual on observed positives, otherwise use shared logits."""
    def __init__(self, mode):
        super().__init__()
        self.density=mode in ('density','propagate')
        self.route=mode in ('route','propagate')
        if self.density:
            self.project=nn.Conv2d(2,12,1,bias=False)
            nn.init.zeros_(self.project.weight)
        if self.route:
            self.persistence=nn.Conv2d(32,1,1)
            self.persistence.load_state_dict(self.final_conv.state_dict())
            # Environmental modulation only on the expansion/background path.
            self.condition=nn.Sequential(nn.Conv2d(11,16,1),nn.SiLU(),nn.Conv2d(16,32,1))
            nn.init.zeros_(self.condition[-1].weight)
            nn.init.zeros_(self.condition[-1].bias)

    def forward(self,x):
        detected=(x[:,11:12]==1)
        z=x
        if self.density:
            counts=[F.avg_pool2d(detected.float(),k,1,k//2) for k in (3,9)]
            z=z+self.project(torch.cat(counts,1))
        skips=[]
        for layer in self.downs:
            z=layer(z)
            skips.append(z)
            z=self.pool(z)
        z=self.bottleneck(z)
        for i,skip in enumerate(reversed(skips)):
            z=self.ups[2*i+1](torch.cat((skip,self.ups[2*i](z)),1))
        if not self.route:
            return self.final_conv(z)
        gain=1+.5*torch.tanh(self.condition(x[:,:11]))
        return torch.where(detected,self.persistence(z),self.final_conv(z*gain))

class Mix(nn.Module):
    """Matched pointwise QKV-sized local alternative at 8x8."""
    def __init__(self, attention):
        super().__init__()
        self.reduce=nn.Conv2d(256,64,1)
        self.expand=nn.Conv2d(64,256,1)
        self.spatial=nn.Conv2d(64,64,3,padding=1,groups=64)
        self.norm=nn.LayerNorm(64)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True) if attention else None
        if not attention:
            self.local=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))

    def forward(self,z):
        h=self.reduce(z)
        q=self.norm((h+self.spatial(h)).flatten(2).transpose(1,2))
        v=self.attn(q,q,q,need_weights=False)[0] if self.attn is not None else self.local(q)
        return z+.1*self.expand(v.transpose(1,2).reshape_as(h))

def build(name):
    if name not in CONTROLS:
        raise ValueError(name)
    if name in ('resnet','stride1','nopool'):
        net=ResNetUNet()
        if name=='stride1':
            net.encoder.conv1.stride=(1,1)
        if name=='nopool':
            net.encoder.maxpool=nn.Identity()
        return net
    if name in ('density','route','propagate'):
        return Neighborhood(name)
    net=UNET()
    if name in ('attention','local'):
        net.context_level=3
        net.encoder_context=Mix(name=='attention')
    return net

