"""Independent order, provenance, quantization and environment diagnostics."""
from .common import *
from .score import rank,metrics
import subprocess,platform,ctypes
import torch
from src.train import build_model,make_loaders
from src.data import load_stats,normalize
from src.metrics import compute_metrics
from src.models.unet import UNET
from torch import nn
from collections import Counter
from importlib.metadata import version
def main():
 a=read(ROOT/'results/phase6a/validation_handoff_manifest.json')['runs']
 x,y=split('val')
 xx=normalize(x[:3],load_stats(DATA))
 data=[]
 for r in a:
    run=(ROOT/r['checkpoint']['path']).parent
    cfg=dict(r['resolved_config'],data_dir=str(DATA))
    p=np.load(RUN/'replay'/(r['run_id']+'.npy'),mmap_mode='r')
    prov=read(run/'provenance.json')
    assert prov['dataset_fingerprint']==r['dataset_fingerprint']
    assert subprocess.check_output(['git','cat-file','-t',r['code_commit']],text=True).strip()=='commit'
    z=read(run/'metrics.json')['val']
    v=y!=-1
    t=torch.from_numpy(p[v].copy())
    half=np.load(run/'val_pred.npy',mmap_mode='r')
    assert np.array_equal(p.astype('f2'),half)
    pred=half>=.5
    rec=read(RUN/'replay'/(r['run_id']+'.json'))['scores']
    assert all(rec[k]==z[k] for k in ('tp','fp','tn','fn'))
    assert max(abs(rec[k]-z[k]) for k in ('precision','recall','f1','iou'))<1e-12
    assert abs(rec['half_delta']-r['float16_minus_float32_ap'])<1e-9
    data.append(dict(run=r['run_id'],half_ap=rec['ap']+rec['half_delta'],flips_05=int(np.sum(v&(pred!=(p>=.5)))),p50=t.median().item(),p99=t.kthvalue(int(.99*t.numel())).values.item(),above05=int((t>=.5).sum()),valid=len(t)))
 table(R/'quantization.csv',data)
 cfg=dict(next(r['resolved_config'] for r in a if r['architecture']=='unet'),data_dir=str(DATA))
 net=build_model(cfg,restore=True)
 assert sum(t.numel() for t in net.parameters())==7765633 and not any(isinstance(v,nn.MultiheadAttention) for v in net.modules())
 for seed,epoch in [(42,2),(43,1),(42,1)]:
    loader=make_loaders(dict(cfg,seed=seed),list(range(12)),torch.device('cpu'),epoch)
    assert isinstance(loader['val'].sampler,torch.utils.data.SequentialSampler)
    g=loader['train'].generator
    torch.empty((),dtype=torch.int64).random_(generator=g)
    order=list(loader['train'].sampler)
    if seed==42 and epoch==2:ref=order
    else:assert (ref==order)==(seed==43)
 ensemble=sum(np.load(RUN/'replay'/f'phase4_unet_focal_fp32_seed{s}.npy',mmap_mode='r') for s in (42,43,44))/3
 baseline=metrics((x[:,11]==1).astype('f4'),x,y)
 assert abs(baseline['f1']-read(ROOT/'runs/persistence/metrics.json')['val']['f1'])<1e-12
 save(R/'baseline_check.json',dict(ensemble=metrics(ensemble,x,y),persistence=baseline,logistic_archived=read(ROOT/'runs/logreg_nbr/metrics.json')['val_at_0.5'],sampler_shift=True,versions={n:version(n) for n in ('torch','torchvision','transformers','numpy','scipy')},os=platform.platform()))
if __name__=='__main__':main()

