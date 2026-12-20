from .common import *
def main():
    allruns=rows(RESULT/'all_runs.csv')
    ref={t['run_id']:t for t in read(ROOT/'results/phase6a/validation_handoff_manifest.json')['runs']}
    hist=[]
    for t in allruns:
        archive=t['stage']=='archive'
        d=(ROOT/ref[t['id']]['checkpoint']['path']).parent if archive else OLD/t['id']
        if (d/'history.csv').exists():
            config=read(d/'config.json')
            h=rows(d/'history.csv')
            assert len(h)==config['blocks']
            p,l=[np.array([float(r[k]) for r in h]) for k in ['ap','loss']]
        else:
            h=read(d/'metrics.json')['history']
            p=np.array([a['val']['auc_pr'] for a in h])
            l=np.array([a['train_loss'] for a in h])
        hist.append(dict(id=t['id'],model=t['model'],stage=t['stage'],protocol=t['protocol'],seed=t['seed'],loss_first=l[0],loss_last=l[-1],first=p[0],mid=p[len(p)//2],last=p[-1],best=p.max(),peak=p.argmax()+1,blocks=len(p),gap=p.max()-p[-1],late_change=p[-1]-p[-4],late_loss=l[-1]-l[-4]))
    assert len(hist)==69
    table(R/'prior_histories.csv',hist)
    x,y=split('val')
    scope=masks(x,y);scope['new']=x[:,11]==0
    groups={'historical':[OLD/'replay'/f'phase4_unet_focal_fp32_seed{s}.npy' for s in (42,43,44)]}
    for name,stage,proto,model in [('cosine','schedule','P1','unet'),('projection','confirm','P2','density'),('direct','ablate','P1','direct')]:
        groups[name]=[OLD/t['id']/'pred.npy' for t in allruns if (t['stage'],t['protocol'],t['model'])==(stage,proto,model)]
    groups['mixed']=[v[0] for k,v in groups.items() if k!='cosine']
    output=[];scores=[];comparisons=[]
    for name,paths in groups.items():
        assert len(paths)==3
        pred=[np.load(p,mmap_mode='r') for p in paths]
        for kind in ('prob','logit'):
            p=average(pred,kind)
            row=dict(group=name,method=kind,**metrics(p,x,y))
            output.append(row)
            print(name,kind,row['ap'],row['new_ap'],row['recall_0.01'],flush=True)
            if kind=='logit':continue
            a=alert(p,y)
            if name=='historical':baseline=a
            else:comparisons.extend(dict(other=name,**z) for z in overlap(baseline,a,y,scope))
            for k,m in scope.items():
                if m.ndim==1:m=m[:,None,None]
                for t in [0,1]:
                    z=p[(y==t)&m]
                    scores.append(dict(group=name,stratum=k,truth=t,n=len(z),median=np.median(z),p95=np.percentile(z,95)))
    table(R/'prior_ensemble.csv',output)
    table(R/'prior_scores.csv',scores)
    table(R/'prior_overlap.csv',comparisons)
if __name__=='__main__':main()

