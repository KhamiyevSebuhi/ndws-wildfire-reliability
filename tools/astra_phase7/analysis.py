"""Describe every completed run without filtering seeds."""
from .score import *
import statistics,itertools
keys=['ap','new_ap','f1','recall_0.01','precision_0.01','roc','iou']
def diff(a,b):
    return {k:float(a[k])-float(b[k]) for k in keys}
def aggregate(a):
    out=[]
    for (stage,protocol,model),g in itertools.groupby(sorted(a,key=lambda t:(t['stage'],t['protocol'],t['model'])),key=lambda t:(t['stage'],t['protocol'],t['model'])):
        group=list(g)
        r=dict(stage=stage,protocol=protocol,model=model,n=len(group),seeds=','.join(str(t['seed']) for t in group))
        for k in keys:
            vals=[float(t[k]) for t in group]
            r[k]=statistics.mean(vals)
            r[k+'_sd']=statistics.stdev(vals) if len(group)>1 else ''
            r[k+'_median']=statistics.median(vals)
        out.append(r)
    return out

def bootstrap(p,y):
    a=(p>=.5)&(y!=-1)
    return np.stack([(a&(y==1)).sum((1,2)),a.sum((1,2)),(y==1).sum((1,2))],1)

def main():
    m=read(R/'selection.json')['leader']
    allruns=[read(d) for d in sorted(RUN.glob('*/result.json'))]
    a=[r for r in allruns if r['stage']=='confirm']
    assert len(a)==12
    def find(model,protocol,seed):
        return next(r for r in a if r['model']==model and r['protocol']==protocol and r['seed']==seed)
    x,y=split('val')
    masks=strata(x,y)
    archive=rows(R/'archive_replay.csv')
    original={t['run_id']:t for t in rows(ROOT/'results/phase6a/per_run.csv')}
    replay=[dict(**t,id=t['name'],model=t['configuration'],protocol='P1 historical',stage='archive',wall_seconds=original[t['name']]['wall_seconds'],updates=original[t['name']]['optimizer_updates']) for t in archive]
    reproduced=[]
    for row in read(R/'historical_queue.json'):
        d=RUN/row['id']
        if not (d/'metrics.json').exists():continue
        ref=original[row['control']]
        r=read(d/'metrics.json')
        train=read(d/'timing.json')
        p=np.load(d/'val_pred.npy',mmap_mode='r')
        half=metrics(p,x,y)
        reproduced.append(dict(id=row['id'],stage='fresh',protocol='P1 historical',model=ref['configuration'],seed=42,epochs=len(r['history']),best_epoch=r['best_epoch'],updates=sum(b['optimizer_steps'] for b in r['history']),presentations=sum(b['samples_seen'] for b in r['history']),wall_seconds=train['seconds'],peak_mib=train['peak'],reserved_mib=train['reserved'],ap=r['val']['auc_pr'],f1=r['val']['f1'],iou=r['val']['iou'],half_new_ap=half['new_ap'],half_recall_1pct=half['recall_0.01'],ap_delta=r['val']['auc_pr']-float(ref['overall_ap'])))
    table(R/'per_run.csv',replay+reproduced+allruns)
    table(R/'multiseed_summary.csv',aggregate(replay+a+[r for r in allruns if r['stage']=='schedule']+[r for r in allruns if r['stage']=='ablate']+[r for r in allruns if r['stage']=='screen']))
    paired=[];sensitivity=[];abl=[];fail=[];counts={}
    for r in a:
        p=np.load(RUN/r['id']/'pred.npy',mmap_mode='r')
        counts[r['id']]=bootstrap(p,y)
        fail.append(dict(id=r['id'],model=r['model'],protocol=r['protocol'],seed=r['seed'],**analyze(p,y,masks)))
    for seed in [42,43,44]:
        for protocol in ['P1','P2']:
            u,v=[find(model,protocol,seed) for model in ['unet',m]]
            assert u['order_hash']==v['order_hash']
            paired.append(dict(seed=seed,protocol=protocol,model=m,reference='unet',**diff(v,u)))
        for model in ['unet',m]:
            u,v=[find(model,pr,seed) for pr in ['P1','P2']]
            sensitivity.append(dict(seed=seed,model=model,comparison='P2 minus P1',**diff(v,u)))
    for r in allruns:
        if r['stage']=='native':
            sensitivity.append(dict(seed=42,model=r['model'],comparison='native minus fixed P2',**diff(r,find(r['model'],'P2',42))))
        if r['stage']=='ablate':
            assert r['order_hash']==find(m,'P1',r['seed'])['order_hash']
            abl.append(dict(stage='P1',seed=r['seed'],treatment=m,control=r['model'],**diff(find(m,'P1',r['seed']),r)))
    screen={r['model']:r for r in allruns if r['stage']=='screen'}
    for name,control in [('stride1','resnet'),('nopool','resnet'),('density','unet'),('route','unet'),('propagate','route'),('propagate','density'),('attention','local'),('local','unet')]:
        abl.append(dict(stage='dev',treatment=name,control=control,**diff(screen[name],screen[control])))
    for r in allruns:
        if r['stage']=='recipe':
            abl.append(dict(stage='dev',treatment=r['id'],control=r['model'],**diff(r,screen[r['model']])))
    schedule=[r for r in allruns if r['stage']=='schedule']
    assert len(schedule)==6
    for seed in [42,43,44]:
        u,v=[next(r for r in schedule if r['seed']==seed and r['model']==model) for model in ('unet',m)]
        for r in (u,v):
            base=find(r['model'],'P1',seed)
            assert base['order_hash']==r['order_hash']
            abl.append(dict(stage='P1 schedule',seed=seed,treatment=r['model']+' cosine',control=r['model'],**diff(r,base)))
        paired.append(dict(seed=seed,protocol='P1 exploratory cosine',model=m,reference='unet',**diff(v,u)))
    table(R/'matched_comparisons.csv',paired)
    table(R/'duplicate_sensitivity_results.csv',sensitivity)
    table(R/'ablation_results.csv',abl)
    table(R/'validation_strata.csv',fail)
    rng=np.random.default_rng(7719)
    w=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=2000).astype('f8')
    intervals=[]
    for pr in ['P1','P2']:
        f=[]
        for seed in [42,43,44]:
            draws=[]
            for model in [m,'unet']:
                tp,pred,truth=(w@counts[find(model,pr,seed)['id']]).T
                draws.append(2*tp/(pred+truth))
            f.append(draws[0]-draws[1])
        lo,hi=np.percentile(np.mean(f,0),[2.5,97.5])
        intervals.append(dict(protocol=pr,metric='paired mean F1 at 0.5',low=lo,high=hi))
    table(R/'tile_intervals.csv',intervals)
    print('summarized',len(allruns),'Astra runs',len(reproduced),'fresh',len(replay),'archived')
if __name__=='__main__':main()

