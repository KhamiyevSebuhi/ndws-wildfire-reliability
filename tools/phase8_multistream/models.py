"""Scratch variants of the team's full-resolution U-Net."""
import copy
import torch
from torch import nn
from src.models.unet import UNET

def route(prev,persist,expand,fallback):
    return torch.where(prev==1,persist,torch.where(prev==0,expand,fallback))

def decode(z,layers,skips):
    for i,skip in enumerate(skips):
        z=layers[2*i](z)
        z=layers[2*i+1](torch.cat([skip,z],1))
    return z

class TaskNet(UNET):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode in ('heads','pe','pe_plain'):
            self.persist=copy.deepcopy(self.final_conv)
            self.unknown=copy.deepcopy(self.final_conv)
        if mode in ('pe','pe_plain'):
            self.persist_decoder=copy.deepcopy(self.ups[4:])
        if mode=='capacity':
            # Match the number of extra PE weights at one common scale.
            self.refine=nn.Sequential(nn.Conv2d(64,156,3,padding=1,bias=False),
                nn.BatchNorm2d(156),nn.ReLU(),nn.Conv2d(156,64,3,padding=1,bias=False))
            nn.init.zeros_(self.refine[-1].weight)

    def forward(self,x):
        skips=[]
        z=x
        for block in self.downs:
            z=block(z)
            skips.append(z)
            z=self.pool(z)
        shared=decode(self.bottleneck(z),self.ups,skips[:1:-1])
        if self.mode=='capacity':
            h=decode(shared,self.ups[4:],skips[1:0:-1])
            h=h+self.refine(h)
            return self.final_conv(decode(h,self.ups[6:],skips[:1]))
        expand=decode(shared,self.ups[4:],skips[1::-1])
        persist=expand if self.mode=='heads' else decode(shared,self.persist_decoder,skips[1::-1])
        return route(x[:,11:12],self.persist(persist),self.final_conv(expand),self.unknown((expand+persist)*.5))

class Streams(UNET):
    """Semantic streams versus a dense input mixer with the same downstream blocks."""
    def __init__(self,mixed):
        super().__init__()
        self.mixer=nn.Conv2d(12,12,1,bias=False) if mixed else nn.Identity()
        if mixed:
            nn.init.orthogonal_(self.mixer.weight)
        self.fire=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU())
        self.env=nn.ModuleList(nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(n,12,3,padding=1),
                              nn.SiLU(),nn.Conv2d(12,12,3,padding=1),nn.SiLU()) for n in [6,3,2])
        self.film=nn.Conv2d(36,32,1)
        self.inject=nn.Conv2d(16,32,1,bias=False)
        nn.init.zeros_(self.inject.weight)

    def forward(self,x):
        raw=self.mixer(x)
        groups=[raw[:,1:7],raw[:,[7,8,10]],raw[:,[0,9]]]
        env=torch.cat([layer(t) for layer,t in zip(self.env,groups)],1)
        gain,bias=nn.functional.interpolate(self.film(env),scale_factor=2,mode='bilinear',align_corners=False).chunk(2,1)
        residual=self.fire(raw[:,11:12])*(1+.5*gain.tanh())+bias
        z=self.downs[0](x)+self.inject(residual)
        skips=[z]
        for block in self.downs[1:]:
            z=block(self.pool(z))
            skips.append(z)
        return self.final_conv(decode(self.bottleneck(self.pool(z)),self.ups,skips[::-1]))

def build(name):
    if name in ('unet','binary','strata'):return UNET()
    if name in ('pe','pe_plain','heads','capacity'):return TaskNet(name)
    if name in ('ems','mixed'):return Streams(name=='mixed')
    raise ValueError(name)

