"""Independent replay of all frozen endpoints, archive and sample-order checks."""
from tools.phase8_multistream.common import *
from tools.phase8_multistream.train import torch,build,predict,prepare,load_stats,order,lr
from src.metrics import compute_metrics
def run():
    m=read(RESULT/'deduplication_manifest.json')
    x,y=split('train')
    parts=m['partitions']
    valx,valy=split('val')
    assert sorted(i for g in parts.values() for i in g)==list(range(len(x)))
    grids=[{digest(x[i,0].copy()) for i in ids} for ids in parts.values()]
    assert sum(map(len,grids))==len(set.union(*grids))
    assert len(m['representatives'])==14555
    rows8=rows(R/'per_run.csv')
    jobs=read(R/'experiment_registry.json')['initial']+sum([read(R/f'{stage}_registry.json') for stage in ('screen','final','followup')],[])
    assert len(set(c['id'] for c in jobs))==len(jobs)==51
    assert len(rows8)==59 and {c['id'] for c in jobs}=={t['id'] for t in rows8}
    durations={}
    checks=[]; shifts=[]; prevalence=[]
    for name,target in [('fit',y[parts['fit']]),('development',y[parts['dev']]),('validation',valy)]:
        prevalence.append(dict(name=name,n=len(target),empty=int(((target==1).sum((1,2))==0).sum()),valid=int((target!=-1).sum()),positive=int((target==1).sum()),rate=(target==1).sum()/(target!=-1).sum()))
    for fit in [True,False]:
        vx,vy=(x[parts['dev']],y[parts['dev']]) if fit else (valx,valy)
        q=torch.tensor(prepare(vx,load_stats(RESULT/'internal' if fit else DATA)),device='cuda')
        active=(vy==1).any((1,2))
        for c in jobs:
            if fit!=(c['protocol']=='fit'):continue
            k=c['id'];d=RUN/k
            assert c==read(d/'config.json')
            result=read(d/'result.json')
            assert result['seconds']==read(d/'timer.json')['seconds']
            durations[k]=result['seconds']
            n={'fit':12203,'P1':14979,'P2':14555}[c['protocol']]
            assert digest(order(n,c['seed'],c['updates']))==result['order_hash']
            net=build(c['model']).cuda()
            last=torch.load(d/'last.pt',weights_only=True,map_location='cpu')
            net.load_state_dict(last['net'])
            opt=torch.optim.AdamW(net.parameters())
            opt.load_state_dict(last['optimizer'])
            assert all(float(t['step'])==c['updates'] for t in opt.state.values())
            h=last['history']
            assert len(h)==len(rows(d/'history.csv'))==c['blocks']
            assert all(np.isfinite(t['loss']) and t['lr']==lr(c,i) for i,t in enumerate(h))
            inp=q
            if c['model']=='binary':
                inp=q.clone();inp[:,11].clamp_(min=0)
            if not fit and c['policy']=='ema':
                from tools.phase8_multistream.train import refresh
                ids=np.asarray(m['representatives'] if c['protocol']=='P2' else np.arange(n))
                cal=ids[order(n,907,64).ravel()]
                buf=torch.empty((len(cal),12,64,64),device='cuda')
                for i in range(0,len(cal),128):
                    buf[i:i+128].copy_(torch.from_numpy(prepare(x[cal[i:i+128]],load_stats(DATA))))
                if c['model']=='binary':buf[:,11].clamp_(min=0)
                net.load_state_dict(last['shadow'])
                refresh(net,buf,torch.arange(len(buf),device='cuda').reshape(64,32))
                last['shadow']={k:v.cpu() for k,v in net.state_dict().items()}
                del buf
            for score in result['scores']:
                policy=score['policy']
                tag=policy if c['policy']=='both' else 'best'
                state=torch.load(d/(tag+'.pt'),map_location='cpu',weights_only=True)
                if tag=='raw':
                    alias=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
                    assert all(torch.equal(alias[t],v) for t,v in state.items())
                    del alias
                ref=last['net' if policy=='raw' else 'shadow']
                assert all(torch.equal(ref[t],v) for t,v in state.items()),(k,[t for t,v in state.items() if not torch.equal(ref[t],v)][:5])
                net.load_state_dict(state)
                p=predict(net,inp)
                original=np.load(d/(tag+'.npy'),mmap_mode='r')
                err=float(np.max(np.abs(p-original)))
                assert err<1e-5,(k,err)
                z=compute_metrics(original,vy)
                assert abs(z['auc_pr']-score['ap'])<1e-10 and z['tp']==score['tp']
                checks.append(dict(id=k,policy=policy,max_error=err,ap=z['auc_pr'],tp=z['tp'],updates=h[-1]['steps']))
                if c['model'] in ('unet','ems','pe_plain') and c['recipe']=='long' and policy=='ema':
                    shifts.append(dict(id=k,scope='development' if fit else 'validation',model=c['model'],protocol=c['protocol'],ap=z['auc_pr'],active_only=rank(p,vy,active[:,None,None])['ap']))
            del last,ref,state,net,opt
            print(k,err,flush=True)
    table(R/'checkpoint_verification.csv',checks,True)
    table(R/'split_sensitivity.csv',shifts,True)
    table(R/'split_prevalence.csv',prevalence,True)
    b=read(R/'compute_budget.json')
    charged=sum(durations.values())
    assert abs(charged-sum(read(p)['seconds'] for p in RUN.glob('*/timer.json')))<1e-4
    assert charged<b['phase8_guard']<b['remaining_at_start']
    b.update(runs=len(jobs),phase8_seconds=charged,remaining_seconds=b['remaining_at_start']-charged,
        optimizer_seconds=sum(read(RUN/k/'result.json')['train_seconds'] for k in durations),
        presentations=sum(c['presentations'] for c in jobs),durations=durations)
    save(R/'recovered_compute_budget.json',b,True)
    hashes={p.as_posix():sha(p) for k in durations for p in sorted((RUN/k).iterdir())}
    assert sum(k.endswith('.pt') for k in hashes)==118 and sum(k.endswith('.npy') for k in hashes)==59
    save(R/'artifact_hashes.json',hashes,True)
    save(R/'data_hashes.json',{str(p):sha(p) for p in [DATA/f'{s}_{k}.npy' for s in ('train','val') for k in 'xy']+[DATA/'stats.json',RESULT/'internal/stats.json',RESULT/'deduplication_manifest.json']},True)
if __name__=='__main__':run()


