from .models import *
from .common import *
from src.train import masked_focal
from src.data import load_stats,normalize
x,y=split('train')
idx=read(R/'deduplication_manifest.json')['partitions']['fit'][:32]
batch=torch.tensor(normalize(x[idx],load_stats(R/'internal')),device='cuda')
t=torch.tensor(y[idx,None],device='cuda')
records=[]
for name in CONTROLS:
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 torch.manual_seed(42)
 model=build(name).cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 out=model(batch)
 assert out.shape==t.shape and torch.isfinite(out).all()
 loss=masked_focal(out,(t==1).float(),t!=-1)/(t!=-1).sum()
 loss.backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 opt.step()
 peak=torch.cuda.max_memory_allocated()/2**20
 assert peak<6000
 model.eval()
 u=batch[:2].detach().requires_grad_()
 grad=torch.autograd.grad(model(u)[:,:,32,32].sum(),u)[0].abs().sum((0,1))
 i=torch.arange(64,device='cuda')-32
 r=torch.sqrt(i[:,None]**2+i[None,:]**2)
 radius=r.flatten().sort().values[torch.searchsorted(grad.flatten()[r.flatten().argsort()].cumsum(0),.9*grad.sum())]
 records.append(dict(model=name,params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),encoder=sum(p.numel() for p in (model.encoder if hasattr(model,'encoder') else model.downs).parameters()),peak_mib=peak,radius90=float(radius),loss=float(loss.detach())))
 del model,opt,out,u,loss
table(R/'smoke.csv',records)

