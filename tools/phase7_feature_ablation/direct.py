"""Conditional density control, registered after internal screening only."""
from . import engine
from .models import UNET,F,nn,torch
from .common import read,save,R,RUN
from .registry import spec
import sys

class Direct(UNET):
    """Identical pooled detections, unrestricted added 3x3 input kernels."""
    def __init__(self):
        super().__init__()
        layer=self.downs[0].conv[0]
        wider=nn.Conv2d(14,32,3,padding=1,bias=False)
        with torch.no_grad():
            wider.weight.zero_()
            wider.weight[:,:12].copy_(layer.weight)
        self.downs[0].conv[0]=wider

    def forward(self,x):
        detected=(x[:,11:12]==1).float()
        return super().forward(torch.cat([x]+[F.avg_pool2d(detected,k,1,k//2) for k in (3,9)],1))

def enroll():
    assert read(R/'selection.json')['leader']=='density'
    a=[]
    for s in [42,43,44]:
        c=spec('ablate','unet',s,'P1',blocks=14)
        c.update(id=c['id'].replace('_unet_','_direct_'),model='direct',control='density',inputs='same 12 and 3x3,9x9 detection means',changed_variables='free added input kernels vs two-channel pointwise residual projection',hypothesis='H6 localization of benefit',promotion='ineligible for promotion',rejection='report all three')
        a.append(c)
    save(R/'same_feature_registry.json',a)
def main():
    if 'enroll' in sys.argv:
        enroll();return
    candidates=read(R/'same_feature_registry.json')
    torch.manual_seed(42)
    net=Direct().cuda()
    x=torch.randn(32,12,64,64,device='cuda')
    x[:,11]=(x[:,11]>1).float()
    loss=net(x).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    print('direct smoke',torch.cuda.max_memory_allocated()/2**20,flush=True)
    del net,x,loss
    engine.build=lambda k:Direct() if k=='direct' else None
    pack=engine.data('P1')
    for c in candidates:
        engine.run(c,pack,resume='--resume' in sys.argv and (RUN/c['id']/'last.pt').exists())
if __name__=='__main__':main()

