"""Single-model terminal metrics, conditional uncertainty, and fixed ensembles."""
from .common import *
from .train import summarize
from src.metrics import scores_from_counts
KEYS=['ap','new_ap','f1','recall_0.01','precision_0.01','roc','iou','small','near','far','existing','unknown','front']
def readout(t):
    return np.load(RUN/t['id']/'best.npy',mmap_mode='r')
def stats(p,y,scope):
    return {k:rank(p,y,v[:,None,None] if v.ndim==1 else v)['ap'] for k,v in scope.items()}
def thresh(p,y,threshold):
    a=(p>=threshold)&(y!=-1)
    tp=int(np.sum(a&(y==1)))
    return dict(threshold=threshold,**scores_from_counts(tp,a.sum()-tp,(y==1).sum()-tp))
def boot(p,y,a,w):
    pos=y==1
    def totals(v):return w@v.sum((1,2)).astype('f8')
    truth=totals(pos)
    pred=(p>=.5)&(y!=-1)
    return np.stack([2*totals(pred&pos)/(totals(pred)+truth),totals(a&pos)/truth])
def group(id,items):
    z=dict(group=id,ids=[r['id'] for r in items])
    return z
def groups(a,model):
    def cohort(m,pr):
        return sorted([t for t in a if t['stage']=='paired' and t['model']==m and t['protocol']==pr],key=lambda t:t['seed'])
    result=[group(pr+'_'+m,cohort(m,pr)) for pr in ('P1','P2') for m in ('unet',model)]
    result.extend([group('mixed_42',[cohort(m,'P1')[0] for m in ('unet',model)]),
                   group('mixed_six',cohort('unet','P1')+cohort(model,'P1'))])
    return result
def delta(t,b):
    return {k:float(t[k])-float(b[k]) for k in KEYS if k in t and k in b}
def main():
    model=read(R/'selection.json')['leader']
    a=rows(R/'refits.csv')+rows(R/'followup.csv')
    x,y=split('val')
    scope=masks(x,y)
    scope['new']=x[:,11]==0
    draws=np.random.default_rng(8109).multinomial(len(y),np.ones(len(y))/len(y),size=2000).astype('f8')
    thresholds=[];contrasts=[];overlaps=[];intervals=[];dist={}
    for t in a:
        p=readout(t)
        t.update(stats(p,y,scope))
        assert abs(rank(p,y)['ap']-float(t['ap']))<1e-9
        for v in (.25,.35,.5,.65):
            thresholds.append(dict(id=t['id'],**thresh(p,y,v)))
        dist[t['id']]=boot(p,y,alert(p,y),draws)
    def pick(stage,m,pr,seed):
        return next(t for t in a if t['model']==m and t['stage']==stage and t['protocol']==pr and t['seed']==str(seed))
    ablate=next(t['model'] for t in a if t['stage']=='ablate')
    pairs=[(pr,'leader','paired',model,'paired','unet') for pr in ('P1','P2')]
    pairs.append(('P1','component','paired',model,'ablate',ablate))
    if any(t['stage']=='reference' for t in a):pairs.append(('P1','recipe','paired','unet','reference','unet'))
    pairs.extend([('P1',m,'followup',m,'paired','unet') for m in ('pe_plain','binary','capacity')])
    pairs.append(('P1','specialization','followup','pe_plain','followup','capacity'))
    for pr,k,stage,m,s0,m0 in pairs:
        bs=[]
        for seed in (42,43,44):
            t,b=pick(stage,m,pr,seed),pick(s0,m0,pr,seed)
            if t['updates']==b['updates']:assert t['order_hash']==b['order_hash']
            contrasts.append(dict(contrast=k,protocol=pr,seed=seed,treatment=t['id'],reference=b['id'],**delta(t,b)))
            bs.append(dist[t['id']]-dist[b['id']])
            overlaps.extend(dict(treatment=t['id'],control=b['id'],**z) for z in overlap(alert(readout(t),y),alert(readout(b),y),y,scope))
        ci=np.percentile(np.mean(bs,axis=0),[2.5,97.5],axis=1)
        for j,metric in enumerate(('f1','recall_fixed_alerts')):
            intervals.append(dict(contrast=k,protocol=pr,metric=metric,low=ci[0,j],high=ci[1,j]))
    for m in ('unet',model):
        for seed in (42,43,44):
            t,b=pick('paired',m,'P2',seed),pick('paired',m,'P1',seed)
            contrasts.append(dict(contrast='duplicates',protocol='P2 minus P1',seed=seed,treatment=t['id'],reference=b['id'],**delta(t,b)))
    table(R/'matched_comparisons.csv',contrasts)
    table(R/'conditional_intervals.csv',intervals)
    table(R/'failure_overlap.csv',overlaps)
    table(R/'thresholds.csv',thresholds)
    table(R/'refit_strata.csv',a)
    opt=rows(R/'optimization_runs.csv')
    screen=rows(R/'screen_runs.csv')
    table(R/'per_run.csv',opt+[t for t in screen if t['model']!='unet']+a)
    dev=[]
    for m,b in [('binary','unet'),('strata','unet'),('heads','strata'),('pe','heads'),('pe','capacity'),('pe','pe_plain'),('pe_plain','unet'),('capacity','strata'),('ems','mixed'),('ems','unet')]:
        for seed in ('42','43'):
            t,u=[next(r for r in screen if r['seed']==seed and r['model']==key) for key in (m,b)]
            dev.append(dict(stage='dev',seed=seed,treatment=m,control=b,**delta(t,u)))
    table(R/'ablation_results.csv',dev+[dict(stage='P1',seed=t['seed'],treatment=t['treatment'],control=t['reference'],**{k:t[k] for k in KEYS}) for t in contrasts if t['contrast'] in ('component','specialization','pe_plain','binary','capacity')])
    ensembles=[]
    for e in groups(a,model):
        pred=[readout(dict(id=k)) for k in e['ids']]
        for method in ('prob','logit'):
            p=average(pred,method)
            z=metrics(p,x,y)
            ensembles.append(dict(group=e['group'],method=method,members=len(pred),**z,**stats(p,y,scope)))
            print(e['group'],method,z['ap'],flush=True)
    table(R/'ensemble_results.csv',ensembles)
if __name__=='__main__':main()

