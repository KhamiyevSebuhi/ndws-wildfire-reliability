"""Phase 6C resident model-only subset, with matched seed-42 checkpoints."""
from .models import *
from .common import *
import random,time,statistics
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
q=torch.randn(32,12,64,64,generator=torch.Generator().manual_seed(606))
assert not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
from .direct import Direct
tasks=read(R/'experiment_registry.json')['conditional_templates']+read(R/'same_feature_registry.json')
def source(m):
    a=[RUN/r['id'] for r in tasks if r['model']==m and r['seed']==42 and r['protocol'] in ('internal','P1') and r['stage'] in ('screen','confirm','ablate') and (RUN/r['id']/'result.json').exists()]
    return a[-1]
trials=[];errors={}
@torch.inference_mode()
def measure(m,device,n,round_id):
    cuda=device=='cuda'
    d=source(m)
    net=Direct() if m=='direct' else build(m)
    state=torch.load(d/'last.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(state['model'])
    del state
    net.eval()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    a=q[:n].to(device)
    net.to(device)
    for _ in range(20 if cuda else 6):net(a)
    if cuda:
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(64)]
        for a0,b0 in events:a0.record();b0.record()
        torch.cuda.synchronize()
        for start,end in events:
            start.record()
            net(a)
            end.record()
        torch.cuda.synchronize()
        durations=[a0.elapsed_time(b0) for a0,b0 in events]
    else:
        durations=[]
        for _ in range(15):
            t=time.perf_counter()
            net(a)
            durations.append(1000*(time.perf_counter()-t))
    for j,ms in enumerate(durations):
        trials.append(dict(model=m,source=d.name,device=device,batch=n,round=round_id,trial=j,ms=ms,allocated=torch.cuda.max_memory_allocated()/2**20 if cuda else None,reserved=torch.cuda.max_memory_reserved()/2**20 if cuda else None))
    if cuda and round_id==0 and n==1:
        z=net(a)
        assert torch.equal(net(a),z)
        err=(z.cpu()-net.cpu()(q[:1])).abs()
        errors[m]=(float(err.max()),float(err.mean()))
for device,batches,seed in [('cuda',[1,32],20600),('cpu',[1,8],20700)]:
    for r in range(3):
        cases=[(m,n) for m in [*CONTROLS,'direct'] for n in batches]
        random.Random(seed+r).shuffle(cases)
        for m,n in cases:measure(m,device,n,r)
        print(device,r,flush=True)
table(R/'inference_trials.csv',trials)
results=[]
direct=Direct()
extra=dict(model='direct',params=sum(p.numel() for p in direct.parameters()),trainable=sum(p.numel() for p in direct.parameters()))
for a in rows(R/'smoke.csv')+[extra]:
    m=a['model'];d=source(m)
    score=read(d/'result.json')
    v=dict(**a,source=d.name,model_bytes=score['model_bytes'],checkpoint_bytes=score['checkpoint_bytes'],train_peak=score['peak_mib'],train_reserved=score['reserved_mib'],train_tps=score['presentations']/score['train_seconds'],train_seconds=score['train_seconds'],block_seconds=score['wall_seconds']/len(rows(d/'history.csv')),max_cpu_gpu_error=errors[m][0],mean_cpu_gpu_error=errors[m][1])
    for device,n in [('cpu',1),('cpu',8),('cuda',1),('cuda',32)]:
        b=[t for t in trials if t['model']==m and t['batch']==n and t['device']==device]
        ms=np.array([t['ms'] for t in b])
        key=device+str(n)
        v.update({key+'_ms':np.median(ms),key+'_tps':1000*n/np.mean(ms),key+'_p95':np.percentile(ms,95)})
        if device=='cuda':
            for k in ('allocated','reserved'):v[key+'_'+k]=max(t[k] for t in b)
    results.append(v)
table(R/'efficiency_summary.csv',results)

