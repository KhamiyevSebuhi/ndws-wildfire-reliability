"""Fixed update protocol. Execute stages in order from a clean Astra checkout."""
from .common import *
from .models import build,CONTROLS
from .score import metrics,rank
from src.train import masked_focal,masked_bce,save_checkpoint
from src.data import normalize,load_stats
import torch,time,sys,datetime,math,subprocess
from torch import nn
from pathlib import Path

def guard():
    if datetime.datetime.now()>=datetime.datetime(2026,12,17,23,30):
        raise RuntimeError('Code freeze')
    if sum(float(line) for line in (RUN/'elapsed.txt').read_text().splitlines())>=6*3600:
        raise RuntimeError('Astra allocation reached')

def data(protocol):
    x,y=split('train')
    manifest=read(R/'deduplication_manifest.json')
    scope=manifest['partitions']
    if protocol=='internal':
        ids=scope['fit']; val=scope['dev']
        vx,vy=x[val],y[val]
        stats=load_stats(R/'internal')
    else:
        assert protocol in ('P1','P2','P2native')
        ids=list(range(len(x))) if protocol=='P1' else manifest['representatives']
        vx,vy=split('val')
        stats=load_stats(R/'native' if protocol=='P2native' else DATA)
    xx=torch.empty((len(ids),12,64,64),device='cuda')
    for i in range(0,len(ids),256):
        xx[i:i+256].copy_(torch.from_numpy(normalize(x[ids[i:i+256]],stats)))
    yy=torch.tensor(y[ids,None],device='cuda')
    return xx,yy,torch.tensor(normalize(vx,stats),device='cuda'),vx,vy

def order(n,seed,steps):
    batches=[]
    for epoch in range(1+steps//(n//32)):
        rng=np.random.default_rng(np.random.SeedSequence([7107,seed,epoch]))
        batches.append(rng.permutation(n)[:n//32*32].reshape(-1,32))
    return np.concatenate(batches)[:steps]

@torch.no_grad()
def predict(net,q):
    net.eval()
    p=torch.cat([net(a).sigmoid() for a in q.split(32)])[:,0].cpu().numpy()
    assert np.isfinite(p).all()
    return p

def run(c,pack,resume=False):
    d=RUN/c['id']
    if (d/'result.json').exists():
        assert read(d/'config.json')==c
        return read(d/'result.json')
    guard()
    if not resume:
        d.mkdir()
        save(d/'config.json',c)
    elif read(d/'config.json')!=c:raise ValueError('Incompatible resume')
    x,y,q,vx,vy=pack
    seed=c['seed']; torch.manual_seed(seed)
    net=build(c['model']).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    blocks=c['blocks']; steps=c['updates_per_block']
    plan=order(len(x),seed,steps*blocks)
    idx=torch.tensor(plan,device='cuda')
    # Empty tiles can be present. Prove every planned batch has supervision.
    assert (y!=-1).flatten(1).any(1)[idx].any(1).all()
    weight=torch.tensor(3.,device='cuda')
    history=[]; best=-1
    if resume:
        state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        history=state['history'];best=max(a['ap'] for a in history)
        torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['gpu'])
        del state
    torch.cuda.reset_peak_memory_stats()
    for k in range(len(history),blocks):
        guard()
        start=time.perf_counter()
        if c['scheduler']=='cosine':
            opt.param_groups[0]['lr']=c['lr']*(.1+.9*(1+math.cos(math.pi*k/(blocks-1)))/2)
        net.train();loss_sum=torch.zeros((),device='cuda')
        for indices in idx[k*steps:(k+1)*steps].unbind():
            a=x.index_select(0,indices); b=y.index_select(0,indices)
            v=b!=-1;t=(b==1).float()
            opt.zero_grad(set_to_none=True)
            z=net(a)
            numerator=masked_focal(z,t,v) if c['loss']=='focal' else masked_bce(z,t,v,weight)
            loss=numerator/v.sum()
            loss.backward();opt.step()
            loss_sum+=loss.detach()
        torch.cuda.synchronize()
        training=time.perf_counter()-start
        assert torch.isfinite(loss_sum)
        p=predict(net,q)
        ap=rank(p,vy)['ap']
        if ap>best:
            best=ap; save_checkpoint(net.state_dict(),d/'best.pt')
        h=dict(block=k+1,updates=(k+1)*steps,ap=ap,loss=loss_sum.item()/steps,lr=opt.param_groups[0]['lr'],train_seconds=training,seconds=time.perf_counter()-start)
        history.append(h)
        save_checkpoint(dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),d/'last.pt')
        with (RUN/'elapsed.txt').open('a') as f:print(time.perf_counter()-start,file=f)
        print(c['id'],k+1,round(ap,6),round(h['seconds'],2),flush=True)
    p=predict(net,q)
    np.save(d/'pred.npy',p)
    scores=metrics(p,vx,vy)
    assert abs(scores['ap']-history[-1]['ap'])<1e-10
    table(d/'history.csv',history)
    n=steps*blocks*32
    result=dict(**{k:c[k] for k in ['id','stage','protocol','model','seed','loss','scheduler']},updates=steps*blocks,presentations=n,complete_epochs=steps*blocks//(len(x)//32),fractional_epochs=steps*blocks/(len(x)//32),unique_indices=len(np.unique(plan)),order_hash=digest(plan),best_ap=best,peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,train_seconds=sum(a['train_seconds'] for a in history),wall_seconds=sum(a['seconds'] for a in history),checkpoint_bytes=(d/'last.pt').stat().st_size,model_bytes=(d/'best.pt').stat().st_size,**scores)
    save(d/'result.json',result)
    return result

def select(a):
    base=a['unet']
    margin=lambda r:r['new_ap']>=base['new_ap']-.005 and r['recall_0.01']>=base['recall_0.01']-.01
    options=[r for m,r in a.items() if m not in ('unet','resnet')]
    qualified=[r for r in options if margin(r)]
    best=max(qualified or options,key=lambda r:(r['ap'],r['new_ap'],r['model']))
    return dict(leader=best['model'],qualified=bool(qualified),exploratory=True)

def main():
    registry=read(R/'experiment_registry.json')['conditional_templates']
    (RUN/'elapsed.txt').touch(exist_ok=True)
    cache=None
    for stage in ['screen','recipe','confirm','ablate','native']:
        if stage!='screen':leader=read(R/'selection.json')['leader']
        tasks=[c for c in registry if c['stage']==stage]
        if stage=='ablate':
            components={'propagate':['route','density'],'attention':['local'],'stride1':['resnet'],'nopool':['resnet']}
            tasks=[c for c in tasks if c['model'] in components.get(leader,[])]
        elif stage!='screen':
            tasks=[c for c in tasks if c['model'] in ('unet',leader)]
        for protocol in dict.fromkeys(c['protocol'] for c in tasks):
            batch=[c for c in tasks if c['protocol']==protocol]
            if all((RUN/c['id']/'result.json').exists() for c in batch):continue
            if cache!=protocol:
                if cache is not None:del pack
                torch.cuda.empty_cache()
                pack=data(protocol);cache=protocol
            for c in batch:
                run(c,pack,resume='--resume' in sys.argv and (RUN/c['id']/'last.pt').exists())
        if stage=='screen' and not (R/'selection.json').exists():
            decision=select({c['model']:read(RUN/c['id']/'result.json') for c in tasks})
            save(R/'selection.json',decision)
            print(decision,flush=True)
            assess=read(R/'deduplication_manifest.json')['partitions']['assessment']
            x,y=split('train')
            a,b=x[assess],y[assess]
            q=torch.tensor(normalize(a,load_stats(R/'internal')),device='cuda')
            rows=[]
            for c in tasks:
                if c['model'] in ('unet',decision['leader']):
                    net=build(c['model']).cuda()
                    net.load_state_dict(torch.load(RUN/c['id']/'last.pt',map_location='cpu',weights_only=True)['model'])
                    rows.append(dict(model=c['model'],**metrics(predict(net,q),a,b)))
                    del net
            table(R/'assessment.csv',rows)
            del a,b,q
if __name__=='__main__':main()

