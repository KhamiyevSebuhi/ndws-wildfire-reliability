"""Final post-selection sensitivity, keeping the primary analysis frozen."""
from .common import *
from .direct import Direct,engine
from .analysis import aggregate,diff
from .score import metrics
from src.metrics import compute_metrics
import torch,sys
def main():
    if 'enroll' in sys.argv:
        tasks=[]
        for r in read(R/'same_feature_registry.json'):
            tasks.append(dict(r,id=r['id'].replace('ablate_P1','followup_P2'),stage='followup',protocol='P2',control='P2 unet and projection',hypothesis='Does direct feature benefit persist under P2?',promotion='none, exploratory after P1'))
        save(R/'direct_p2_registry.json',tasks)
        return
    tasks=read(R/'direct_p2_registry.json')
    engine.build=lambda name:Direct() if name=='direct' else None
    pack=engine.data('P2')
    records=[];checks=[];hashes={}
    for c in tasks:
        d=RUN/c['id']
        r=engine.run(c,pack,resume='--resume' in sys.argv and (d/'last.pt').exists())
        model=Direct().cuda()
        model.load_state_dict(torch.load(d/'last.pt',map_location='cpu',weights_only=True)['model'])
        p=engine.predict(model,pack[2])
        assert np.array_equal(p,np.load(d/'pred.npy',mmap_mode='r'))
        assert abs(compute_metrics(p,pack[4])['auc_pr']-r['ap'])<1e-10
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True))
        best=metrics(engine.predict(model,pack[2]),pack[3],pack[4])
        assert abs(best['ap']-r['best_ap'])<1e-10
        checks.append(dict(id=r['id'],**best))
        for f in d.iterdir():
            with f.open('rb') as stream:hashes[f.as_posix()]=hashlib.file_digest(stream,'sha256').hexdigest()
        records.append(r)
        del model
    source=rows(R/'per_run.csv')
    pairs=[]
    for r in records:
        for name in ['unet','density','direct']:
            pr='P1' if name=='direct' else 'P2'
            a=next(t for t in source if t['stage'] in ('confirm','ablate') and t['model']==name and t['protocol']==pr and int(t['seed'])==r['seed'])
            if pr=='P2':assert a['order_hash']==r['order_hash']
            pairs.append(dict(seed=r['seed'],reference=pr+' '+name,**diff(r,a)))
    table(R/'direct_p2.csv',records)
    table(R/'direct_p2_pairs.csv',pairs)
    table(R/'direct_p2_best.csv',checks)
    table(R/'all_runs.csv',source+records)
    table(R/'all_summaries.csv',rows(R/'multiseed_summary.csv')+aggregate(records))
    save(R/'direct_p2_hashes.json',hashes)
    print(aggregate(records))
if __name__=='__main__':main()

