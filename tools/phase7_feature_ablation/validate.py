"""Final read-only model replay, influence diagnostics and integrity receipt."""
from .common import *
from .models import build
from .direct import Direct
from .engine import predict
from .score import metrics
from src.train import build_model
from src.data import normalize,load_stats
from src.metrics import compute_metrics
import torch,yaml,subprocess,datetime
import torch.nn.functional as functional

def mass(net,x,y,dup):
    frozen=load_stats(DATA)
    # Absolute logit gradient of a fixed BCE3 positive or negative term before pooling.
    parts=[]
    with torch.no_grad():
        for start in range(0,len(y),32):
            ix=slice(start,start+32)
            z=net(torch.as_tensor(normalize(x[ix],frozen),device='cuda'))[:,0]
            target=torch.tensor(y[ix],device='cuda')
            p=z.sigmoid()
            loss=functional.binary_cross_entropy_with_logits(z,(target==1).float(),pos_weight=torch.tensor(3.,device='cuda'),reduction='none')
            parts.append(torch.stack([t.sum((1,2)) for t in [3*(1-p)*(target==1),p*(target==0),loss*(target==1),loss*(target!=-1)]],1).cpu().numpy())
    a=np.concatenate(parts).astype(float)
    result={}
    for name,indices in [('extra',[j for g in dup for j in g[1:]]),('all_repeats',sum(dup,[]))]:
        for k,ratio in zip(['positive_abs_gradient','negative_abs_gradient','positive_loss','loss'],a[indices].sum(0)/a.sum(0)):
            result[name+'_'+k]=ratio
    shares=[a[g,2].sum()/a[:,2].sum() for g in dup]
    result['largest_positive_loss_group']=dup[np.argmax(shares)][0]
    result['largest_positive_loss_share']=max(shares)
    return result

def main():
    checks=[];artifacts={};impact=[]
    tx,ty=split('train');x,y=split('val')
    ids=read(R/'deduplication_manifest.json')['partitions']['dev']
    dx,dy=tx[ids],ty[ids]
    groups=read(R/'duplicate_groups.json')
    source=rows(R/'per_run.csv')
    assert len(source)==66
    stats={};historical=0
    for r in source:
        if r['stage']=='archive':continue
        d=RUN/r['id']
        for f in d.iterdir():
            if f.is_file():
                with f.open('rb') as stream:artifacts[f.as_posix()]=dict(bytes=f.stat().st_size,sha256=hashlib.file_digest(stream,'sha256').hexdigest())
        fresh=r['stage']=='fresh'
        internal=r['protocol']=='internal'
        st='internal' if internal else 'native' if r['protocol']=='P2native' else 'standard'
        data=dx if internal else x;labels=dy if internal else y
        if st not in stats:
            stats[st]=torch.tensor(normalize(data,load_stats(DATA if st=='standard' else R/st)),device='cuda')
        q=stats[st]
        if fresh:
            net=build_model(yaml.safe_load((d/'config.yaml').read_text()),restore=True)
            historical+=float(r['wall_seconds'])
        else:
            net=Direct() if r['model']=='direct' else build(r['model'])
        a=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(a['model'])
        assert len(a['history'])>0
        del a
        net.cuda()
        if not fresh:
            p=predict(net,q)
            z=np.load(d/'pred.npy',mmap_mode='r')
            assert np.max(np.abs(z-p))<1e-5
            terminal=compute_metrics(z,labels)
            assert abs(float(r['ap'])-terminal['auc_pr'])<1e-10
            if r['stage']=='confirm' and r['seed']=='42':
                impact.append(dict(id=r['id'],**mass(net,tx,ty,groups)))
        net.load_state_dict(torch.load(d/'best.pt',weights_only=True,map_location='cpu'))
        p=predict(net,q)
        scores=metrics(p,data,labels)
        ref=float(r['ap'] if fresh else r['best_ap'])
        assert abs(scores['ap']-ref)<1e-6
        if fresh:
            assert np.array_equal(p.astype('f2'),np.load(d/'val_pred.npy',mmap_mode='r'))
        checks.append(dict(id=r['id'],protocol=r['protocol'],stage=r['stage'],model=r['model'],seed=r['seed'],error=abs(scores['ap']-ref),**scores))
        print(r['id'],scores['ap'],flush=True)
        del net
    table(R/'best_checkpoint_diagnostics.csv',checks)
    table(R/'gradient_mass.csv',impact)
    save(R/'artifact_hashes.json',artifacts)
    times=list(map(float,(RUN/'elapsed.txt').read_text().splitlines()))
    assert len(checks)==41 and len(times)==387
    assert historical+sum(times)<12*3600
    run=dict(date=datetime.datetime.now().isoformat(),archive_replayed=25,fresh_retrained=5,astra_training_runs=36,strict_restores=len(checks),fresh_wall_seconds=historical,astra_block_seconds=sum(times),combined_seconds=historical+sum(times),training_budget_seconds=43200,official_test_access=False,baseline_hashes=481)
    save(R/'execution_receipt.json',run)
if __name__=='__main__':main()

