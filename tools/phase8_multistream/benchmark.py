"""Matched Phase 6C resident workload. Ensembles run sequentially with all weights resident."""
import time,random
from .evaluate import groups
from .train import build,torch
from .common import *
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
assert torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
q=torch.randn(32,12,64,64,generator=torch.Generator().manual_seed(606))
a=rows(R/'refits.csv')+rows(R/'followup.csv')
leader=read(R/'selection.json')['leader']
by_id={r['id']:r for r in a}
ids={r['model']:[r['id']] for r in a if r['protocol']=='P1' and r['stage'] in ('paired','ablate','followup') and r['seed']=='42'}
ids['historical']=['historical']
for g in groups(a,leader):
    if g['group'].startswith('P2'):continue
    ids[g['group']]=g['ids']
trials=[]
errors={}
def model(k):
    if k=='historical':
        net=build('unet')
        path=ROOT/'runs/phase4_unet_focal_fp32_seed42/best.pt'
    else:
        net=build(by_id[k]['model'])
        path=RUN/k/'best.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()

@torch.inference_mode()
def measure(k,device,n,r):
    cuda=device=='cuda'
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    nets=[model(t).to(device) for t in ids[k]]
    x=q[:n].to(device)
    def forward():
        if len(nets)==1:return nets[0](x)
        out=nets[0](x).sigmoid()
        for net in nets[1:]:out.add_(net(x).sigmoid())
        return out.div_(len(nets))
    for _ in range(20 if cuda else 6):forward()
    if cuda:
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(64)]
        for first,last in events:first.record();last.record()
        torch.cuda.synchronize()
        for first,last in events:
            first.record();forward();last.record()
        torch.cuda.synchronize()
        times=[first.elapsed_time(last) for first,last in events]
    else:
        times=[]
        for _ in range(15):
            t=time.perf_counter();forward();times.append(1000*(time.perf_counter()-t))
    for j,ms in enumerate(times):
        trials.append(dict(case=k,device=device,batch=n,round=r,trial=j,ms=ms,
            allocated=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
            reserved=torch.cuda.max_memory_reserved()/2**20 if cuda else None))
    if cuda and r==0 and n==1:
        z=forward()
        assert torch.equal(z,forward())
        x=x.cpu()
        for net in nets:net.cpu()
        errors[k]=float((z.cpu()-forward()).abs().max())

def main():
    for device,bs,seed in [('cuda',[1,32],20600),('cpu',[1,8],20700)]:
        for i in range(3):
            cases=[(k,n) for k in ids for n in bs]
            random.Random(seed+i).shuffle(cases)
            for k,n in cases:measure(k,device,n,i)
            print(device,i,flush=True)
    table(R/'timings.csv',trials)
    stats=[]
    for k,members in ids.items():
        net=model(members[0])
        u=dict(case=k,members=len(members),params=sum(p.numel() for p in net.parameters())*len(members),
               trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)*len(members),max_abs_error=errors[k])
        if k!='historical':
            g=[by_id[t] for t in members]
            u['params']=u['trainable']=sum(int(t['params']) for t in g)
            for col in ['seconds','train_seconds','model_bytes','checkpoint_bytes']:
                u[col]=sum(float(t[col]) for t in g)
            u['train_tps']=sum(int(t['samples']) for t in g)/u['train_seconds']
            for col in ('peak','reserved'):u['train_'+col]=max(float(t[col]) for t in g)
        else:
            d=ROOT/'runs/phase4_unet_focal_fp32_seed42'
            u['model_bytes']=(d/'best.pt').stat().st_size
            u['checkpoint_bytes']=(d/'last.pt').stat().st_size
        for dev,batch in [('cuda',1),('cuda',32),('cpu',1),('cpu',8)]:
            g=[v for v in trials if v['case']==k and v['batch']==batch and v['device']==dev]
            values=[v['ms'] for v in g]
            prefix=dev+str(batch)
            u[prefix+'_ms']=np.median(values)
            u[prefix+'_p95']=np.percentile(values,95)
            u[prefix+'_tps']=1000*batch/np.mean(values)
            if dev=='cuda':
                for col in ('allocated','reserved'):u[prefix+'_'+col]=max(v[col] for v in g)
        stats.append(u)
    table(R/'efficiency_summary.csv',stats)
if __name__=='__main__':main()

