from .score import *
from src.train import build_model
from src.data import normalize,load_stats
import torch,yaml,time
x,y=split('val')
xx=torch.from_numpy(normalize(x,load_stats(DATA)))
m=read(ROOT/'results/phase6a/validation_handoff_manifest.json')
arch={a['run_id']:a for a in rows(ROOT/'results/phase6a/per_run.csv')}
masks=strata(x,y)
folder=RUN/'replay'
folder.mkdir(parents=True,exist_ok=True)
results=[];failure=[]
for r in m['runs']:
 name=r['run_id'];ref=arch[name];run=(ROOT/r['checkpoint']['path']).parent
 if (folder/(name+'.json')).exists():continue
 start=time.time()
 cfg=yaml.safe_load((run/'config.yaml').read_text())
 assert cfg==r['resolved_config']
 model=build_model(cfg,restore=True)
 last=torch.load(run/'last.pt',weights_only=True,map_location='cpu')
 model.load_state_dict(last['model'],strict=True)
 assert last['best_epoch']==r['best_epoch']==1+np.argmax([e['val']['auc_pr'] for e in last['history']])
 del last
 model.load_state_dict(torch.load(run/'best.pt',weights_only=True,map_location='cpu'),strict=True)
 model.cuda().eval()
 with torch.no_grad():p=torch.cat([model(b.cuda()).sigmoid().cpu() for b in xx.split(32)])[:,0].numpy()
 export=np.load(run/'val_pred.npy',mmap_mode='r')
 q=metrics(p,x,y);half=rank(export,y)['ap']
 delta=max(abs(float(ref[b])-q[a]) for a,b in [('ap','overall_ap'),('new_ap','new_fire_ap'),('f1','fixed_f1'),('recall_0.01','budget_0.01_recall'),('tp','fixed_tp'),('fp','fixed_fp'),('fn','fixed_fn')])
 q.update(name=name,configuration=r['configuration'],seed=r['seed'],max_error=delta,export_differences=int((p.astype('f2')!=export).sum()),half_delta=half-q['ap'],commit=r['code_commit'],seconds=time.time()-start)
 print(name,delta,q['export_differences'],flush=True)
 np.save(folder/(name+'.npy'),p)
 fail=analyze(export,y,masks)
 save(folder/(name+'.json'),dict(scores=q,strata=fail))
 del model
for name in arch:
 a=read(folder/(name+'.json'));results.append(a['scores']);failure.append(dict(name=name,**a['strata']))
table(R/'archive_replay.csv',results);table(R/'archive_strata.csv',failure)

