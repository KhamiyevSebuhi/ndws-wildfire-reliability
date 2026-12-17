"""Resolve the registered conditional design. No historical validation used for selection."""
from .train import train,execute,build,load,summarize,choose,objective,specification,ARMS
from .common import *
import sys,torch
def register(path,a):
    if path.exists():assert read(path)==a
    else:save(path,a)
def smoke():
    x,y=split('train')
    fit=read(RESULT/'deduplication_manifest.json')['partitions']['fit']
    from .train import prepare,load_stats
    a=torch.tensor(prepare(x[fit[:32]],load_stats(RESULT/'internal')),device='cuda')
    t=torch.tensor(y[fit[:32],None],device='cuda')
    out=[]
    for k in ARMS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42)
        net=build(k).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        v=a.clone()
        if k=='binary':v[:,11].clamp_(min=0)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            pred=net(v)
            assert pred.shape==t.shape
            loss=objective(pred,t,v[:,11:12],'bce3',ARMS[k][1])
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            opt.step()
        peak=torch.cuda.max_memory_allocated()/2**20
        assert peak<2100
        out.append(dict(model=k,params=sum(p.numel() for p in net.parameters()),peak_mib=peak))
        del opt,net,pred,loss,v
    table(R/'smoke.csv',out)
def screen():
    win=read(R/'recipe.json')
    tasks=[specification('screen',model,'fit',seed,win['recipe'],win['policy']) for model in ARMS if model!='unet' for seed in (42,43)]
    register(R/'screen_registry.json',tasks)
    if not (R/'smoke.csv').exists():smoke()
    a=execute(tasks)
    base=[t for t in rows(R/'optimization_runs.csv') if t['recipe']==win['recipe'] and t['policy']==win['policy']]
    a.extend(base)
    table(R/'screen_runs.csv',a)
    summary=summarize(a,['model'])
    table(R/'architecture_comparison.csv',summary)
    u=next(t for t in summary if t['model']=='unet')
    winner,ok=choose([t for t in summary if t['model'] in ('pe','pe_plain','ems')],u)
    _,y=split('train');x,_=split('train')
    ids=read(RESULT/'deduplication_manifest.json')['partitions']['dev']
    vx,vy=x[ids],y[ids]
    from scipy.ndimage import maximum_filter,minimum_filter
    fire=vx[:,11]==1
    edge=maximum_filter(fire,(1,3,3))&~minimum_filter(fire,(1,3,3))
    fronts={}
    for model in [winner['model'],'unet']:
        results=[]
        for row in a:
            if row['model']==model:
                filename=win['policy'] if model=='unet' else 'best'
                p=np.load(RUN/row['id']/(filename+'.npy'),mmap_mode='r')
                results.append(rank(p,vy,edge&(vx[:,11]==0))['ap'])
        fronts[model]=np.mean(results)
    selection=dict(leader=winner['model'],margins=ok,front=fronts,consider_aux=bool(winner['new_ap']<=u['new_ap']-.005 and fronts[winner['model']]<fronts['unet']))
    save(R/'selection.json',selection)
    print(selection)
def final():
    win=read(R/'recipe.json')
    choice=read(R/'selection.json');model=choice['leader']
    if choice['consider_aux'] and not (D/'auxiliary_decision.md').exists():
        raise RuntimeError('Evaluate conditional auxiliary decision before refits.')
    other={'pe':'strata','pe_plain':'capacity','ems':'mixed'}[model]
    tasks=[specification('paired',m,pr,s,win['recipe'],win['policy']) for pr in ('P1','P2') for m in ('unet',model) for s in (42,43,44)]
    if (win['recipe'],win['policy'])!=('standard','raw'):
        tasks.extend(specification('reference','unet','P1',s,'standard','raw') for s in (42,43,44))
    tasks.extend(specification('ablate',other,'P1',s,win['recipe'],win['policy']) for s in (42,43,44))
    register(R/'final_registry.json',tasks)
    a=execute(tasks)
    table(R/'refits.csv',a)
    table(R/'multiseed_summary.csv',summarize(a,['stage','model','protocol','recipe','policy']))
if __name__=='__main__':
    {'screen':screen,'final':final}[sys.argv[1]]()

