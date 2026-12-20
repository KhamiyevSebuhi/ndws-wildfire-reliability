"""Fit/dev only during model choice. Full refits do not evaluate validation until frozen."""
import torch,time,datetime,math,copy,sys,subprocess
import torch.nn.functional as fn
from .common import *
from .models import build
from .registry import specification,ARMS
from src.data import load_stats,normalize
from src.train import focal_per_pixel
from tools.phase7_feature_ablation.engine import order

def prepare(a,stats,binary=False):
    z=normalize(a,stats)
    if not binary:z[:,11]=a[:,11]
    return z

def load(protocol):
    assert protocol in ('fit','P1','P2')
    x,y=split('train')
    m=read(RESULT/'deduplication_manifest.json')
    ids=m['partitions']['fit'] if protocol=='fit' else list(range(len(x))) if protocol=='P1' else m['representatives']
    stats=load_stats(RESULT/'internal' if protocol=='fit' else DATA)
    a=torch.empty(len(ids),12,64,64,device='cuda')
    for i in range(0,len(ids),192):
        a[i:i+192].copy_(torch.from_numpy(prepare(x[ids[i:i+192]],stats)))
    b=torch.tensor(y[ids,None],device='cuda')
    if protocol=='fit':
        ix=m['partitions']['dev']
        vx,vy=x[ix],y[ix]
    else:vx,vy=split('val')
    return a,b,torch.tensor(prepare(vx,stats),device='cuda'),vx,vy

def objective(z,b,prev,loss,weighted):
    valid=b!=-1
    t=(b==1).float()
    if loss=='bce3':
        per=fn.binary_cross_entropy_with_logits(z,t,reduction='none')*(1+2*t)
    elif loss=='focal':per=focal_per_pixel(z,t)
    else:raise ValueError(loss)
    if weighted:
        w=1+.5*((prev==0)&(b==1)).float()
        per=per*w
    return per.masked_fill(~valid,0).sum()/valid.sum().clamp_min(1)

def lr(c,k):
    return c['lr']*(.1+.9*(1+math.cos(math.pi*k/(c['blocks']-1)))/2)

@torch.no_grad()
def update(shadow,net,n):
    # Every 4 steps. Effective decay .998 per update, warm start.
    torch._foreach_lerp_(list(shadow.parameters()),list(net.parameters()),max(1-.998**4,4/n))

@torch.no_grad()
def refresh(net,x,cal):
    bn=[m for m in net.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    for m in bn:m.reset_running_stats();m.momentum=None
    net.train()
    for ix in cal.unbind():net(x.index_select(0,ix))
    net.eval()

@torch.no_grad()
def predict(net,x):
    net.eval()
    return torch.cat([net(t).sigmoid() for t in x.split(32)])[:,0].cpu().numpy()

def control():
    now=datetime.datetime.now()
    if now>=datetime.datetime(2026,12,17,23):raise RuntimeError('freeze guard')
    if sum(read(p)['seconds'] for p in RUN.glob('*/timer.json'))>20800:raise RuntimeError('compute guard')

def save_pt(p,state):
    atomic(p,lambda f:torch.save(state,f),True)

def train(c,pack,resume=False):
    d=RUN/c['id']
    if (d/'result.json').exists():
        assert read(d/'config.json')==c
        return read(d/'result.json')
    control()
    start=time.monotonic()
    if resume and (d/'last.pt').exists():
        assert c==read(d/'config.json')
        checkpoint=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
        start-=read(d/'timer.json')['seconds']
    else:
        d.mkdir()
        save(d/'config.json',c)
        checkpoint=None
    seed=c['seed']
    torch.manual_seed(seed)
    x,b,q,vx,vy=pack
    if c['model']=='binary':
        # Avoid a second full GPU cache. Convert per batch and clone only the evaluation set.
        q=q.clone()
        q[:,11].clamp_(min=0)
    net=build(c['model']).cuda()
    shadow=copy.deepcopy(net).requires_grad_(False) if c['policy']!='raw' else None
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['decay'])
    plan=order(len(x),seed,c['updates'])
    idx=torch.tensor(plan,device='cuda')
    assert (b!=-1).flatten(1).any(1)[idx].any(1).all()
    cal=torch.tensor(order(len(x),907,64),device='cuda')
    history=[]
    if checkpoint:
        net.load_state_dict(checkpoint['net'])
        opt.load_state_dict(checkpoint['optimizer'])
        if shadow is not None:shadow.load_state_dict(checkpoint['shadow'])
        torch.set_rng_state(checkpoint['cpu']);torch.cuda.set_rng_state(checkpoint['gpu'])
        history=checkpoint['history']
        del checkpoint
    fit=c['protocol']=='fit'
    torch.cuda.reset_peak_memory_stats()
    for k in range(len(history),c['blocks']):
        control()
        net.train()
        opt.param_groups[0]['lr']=lr(c,k)
        t=time.monotonic()
        total=torch.zeros((),device='cuda')
        steps=c['block_steps']
        for n,ix in enumerate(idx[k*steps:(k+1)*steps].unbind(),k*steps+1):
            a=x.index_select(0,ix)
            if c['model']=='binary':a[:,11].clamp_(min=0)
            y=b.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            loss=objective(net(a),y,a[:,11:12],c['loss'],c['weighted'])
            loss.backward()
            opt.step()
            total+=loss.detach()
            if shadow is not None and n%4==0:update(shadow,net,n)
        torch.cuda.synchronize()
        assert torch.isfinite(total)
        row=dict(block=k+1,steps=(k+1)*steps,lr=lr(c,k),loss=total.item()/steps,seconds=time.monotonic()-t)
        if fit and ((k+1)%2==0 or k+1==c['blocks']):
            if c['policy']!='ema':row['raw']=rank(predict(net,q),vy)['ap']
            if shadow is not None:
                calibrate(shadow,x,cal,c)
                row['ema']=rank(predict(shadow,q),vy)['ap']
        history.append(row)
        save_pt(d/'last.pt',dict(history=history,net=net.state_dict(),optimizer=opt.state_dict(),
            shadow=shadow.state_dict() if shadow is not None else None,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        save(d/'timer.json',dict(seconds=time.monotonic()-start),True)
        if k%4==3:print(c['id'],k+1,round(row['seconds'],2),flush=True)
    policies=['raw','ema'] if c['policy']=='both' else [c['policy']]
    scores=[]
    for policy in policies:
        model=net if policy=='raw' else shadow
        if policy=='ema':calibrate(model,x,cal,c)
        p=predict(model,q)
        assert np.isfinite(p).all()
        key='best' if len(policies)==1 else policy
        save_pt(d/(key+'.pt'),model.state_dict())
        atomic(d/(key+'.npy'),lambda f:np.save(f,p),True)
        z=metrics(p,vx,vy)
        scores.append(dict(policy=policy,**z))
        print(c['id'],policy,z['ap'],z['new_ap'],flush=True)
    if len(policies)==2:
        # Recipe screens retain both fixed endpoints. This alias uses the raw reference.
        save_pt(d/'best.pt',net.state_dict())
    table(d/'history.csv',history,True)
    seconds=time.monotonic()-start
    result=dict(id=c['id'],stage=c['stage'],protocol=c['protocol'],model=c['model'],recipe=c['recipe'],
        seed=seed,updates=c['updates'],samples=c['presentations'],order_hash=digest(plan),unique=len(np.unique(plan)),
        train_seconds=sum(t['seconds'] for t in history),seconds=seconds,peak=torch.cuda.max_memory_allocated()/2**20,
        reserved=torch.cuda.max_memory_reserved()/2**20,params=sum(p.numel() for p in net.parameters()),
        checkpoint_bytes=(d/'last.pt').stat().st_size,model_bytes=(d/'best.pt').stat().st_size,scores=scores)
    save(d/'timer.json',dict(seconds=seconds),True)
    save(d/'result.json',result)
    return result

@torch.no_grad()
def calibrate(net,x,cal,c):
    if c['model']=='binary':
        tmp=x.index_select(0,cal.flatten())
        tmp[:,11].clamp_(min=0)
        refresh(net,tmp,torch.arange(len(tmp),device=x.device).reshape_as(cal))
    else:refresh(net,x,cal)

def execute(tasks):
    out=[]
    for pr in dict.fromkeys(c['protocol'] for c in tasks):
        selected=[c for c in tasks if c['protocol']==pr]
        pack=load(pr)
        for c in selected:
            r=train(c,pack,'--resume' in sys.argv)
            out.extend([{**{k:v for k,v in r.items() if k!='scores'},**s} for s in r['scores']])
        del pack
        torch.cuda.empty_cache()
    return out

def summarize(a,keys):
    out=[]
    for key in sorted(set(tuple(t[k] for k in keys) for t in a)):
        g=[r for r in a if tuple(r[k] for k in keys)==key]
        z=dict(zip(keys,key));z['n']=len(g)
        for k in ('ap','new_ap','recall_0.01','f1'):
            v=np.array([float(r[k]) for r in g])
            z[k]=v.mean();z[k+'_sd']=v.std(ddof=1) if len(v)>1 else 0
        out.append(z)
    return out

def choose(g,base):
    valid=[v for v in g if v['new_ap']>=base['new_ap']-.005 and v['recall_0.01']>=base['recall_0.01']-.01]
    return max(valid or g,key=lambda r:(r['ap']-.25*r['ap_sd'],r['new_ap'])),bool(valid)
def opt():
    a=execute(read(R/'experiment_registry.json')['initial'])
    table(R/'optimization_runs.csv',a)
    g=summarize(a,['recipe','policy'])
    table(R/'optimization_summary.csv',g)
    base=next(t for t in g if t['recipe']=='standard' and t['policy']=='raw')
    win,_=choose(g,base)
    save(R/'recipe.json',win)
    print(win)
if __name__=='__main__':opt()

