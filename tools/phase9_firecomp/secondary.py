from .training import *
from tools.phase7_feature_ablation.score import metrics
from src.metrics import scores_from_counts
def allocation(p,v,f=.01):
 scores=p[v];mass=f*len(scores);k=len(scores)-int(np.ceil(mass))
 threshold=np.partition(scores,k)[k]
 w=(mass-(scores>threshold).sum())/(scores==threshold).sum()
 return ((p>threshold).astype('f4')+np.float32(w)*(p==threshold))*v
def measure(p,x,y):
 assert p.shape==y.shape and p.dtype==np.float32 and np.isfinite(p).all()
 z=metrics(p,x,y)
 independent=tr.compute_metrics(p,y)
 assert abs(independent['auc_pr']-z['ap'])<1e-10
 z['persistent_ap']=rank(p,y,x[:,11]==1)['ap']
 z['false_per_tile']=z['fp']/len(y)
 for f in [.005,.01,.02]:
  z[f'false_per_tile_{f}']=z[f'alerts_{f}']*(1-z[f'precision_{f}'])/len(y)
 z['brier']=np.mean(((p-y)[y!=-1])**2)
 return z
def export(name,p):
 path=U/(name+'.npy')
 if path.exists():assert np.array_equal(p,np.load(path))
 else:atomic(path,lambda f:np.save(f,p))
def archived(mixed,s):
 d=archive(mixed,s);a=read(d/'metrics.json')
 c=yaml.safe_load((d/'config.yaml').read_text())
 assert c==dict(cfg,seed=s,data_dir=(M if mixed else N).as_posix(),run_dir=d.as_posix() if mixed else d.relative_to(ROOT).as_posix(),improvement_study=cfg['improvement_study'] if s==42 else 'phase5g_segformer_replication')
 hist=a['history'];steps=21090 if mixed else 14040
 assert len(hist)==30 and a['best_epoch']==1+int(np.argmax([r['val']['auc_pr'] for r in hist]))
 assert sum(t['optimizer_steps'] for t in hist)==steps
 if mixed:assert sha(d/'config.yaml')==read(R/'F1.json')['config']
 x,y=get('val');m=model(s);init=init_info(m)
 assert init['state'] in (ROOT/'runs/phase5g/preflight.json').read_text()
 name=('F1' if mixed else 'F0')+'_'+str(s)
 plan=np.concatenate([batches(c,i) for i in range(1,31)])
 assert len(plan)==steps
 info=dict(name=name,**init,order=mat(plan),ndws=int((plan<14979).sum()),firecomp=int((plan>=14979).sum()),data=sha(R/'audit.json') if mixed else read(ROOT/'runs/phase5f/preflight.json')['dataset_fingerprint'],path=d.as_posix(),files={f.name:sha(f) for f in d.iterdir() if f.is_file()})
 out=[]
 for tag in ['best','terminal']:
  state=checkpoint(d/'best.pt') if tag=='best' else checkpoint(d/'last.pt')['model']
  m.load_state_dict(state)
  p,z=tr.validate(m,loaders(c)['val'],y,device,False,tr.masked_focal,check_logits=True)
  target=a['val'] if tag=='best' else hist[-1]['val']
  err=z['auc_pr']-target['auc_pr']
  assert abs(err)<1e-7 and z['tp']==target['tp'],(name,tag,err)
  fp16=None
  if tag=='best':
   v=np.load(d/'val_pred.npy')
   assert v.dtype==np.float16 and np.array_equal(v,p.astype('f2'))
   fp16=rank(v,y)['ap']
  export(name+'_'+tag,p)
  r=dict(name=name,seed=s,policy=tag,steps=steps,samples=steps*32,epoch=a['best_epoch'] if tag=='best' else 30,seconds=read(R/'time_F1.json')['seconds'] if mixed else read(d/'provenance.json')['runtime_seconds'],fp16_ap=fp16,replay_error=err,**measure(p,x,y))
  out.append(r);print(name,tag,r['ap'],r['new_ap'],flush=True)
 return info,out
def primary():
 checks=[];records=[]
 for m,s in [(False,42),(True,42),(False,43),(False,44)]:
  info,out=archived(m,s);checks.append(info);records+=out
 save(R/'archive_replay.json',checks)
 table(R/'primary.csv',records)
def secondary():
 x,y=get('val');records=[];receipt=[]
 for d in sorted(U.iterdir()):
  if not d.is_dir() or not (d/'metrics.json').exists():continue
  if not (d.name.startswith(('Uhidden','Ushort','Uinterleave')) or d.name.endswith(('_101','_202','_303'))):continue
  c=read(d/'config.json');a=read(d/'metrics.json');seed=c['seed']
  net=UNET().cuda() if d.name.startswith('U') else model(seed)
  state=checkpoint(d/'terminal.pt');net.load_state_dict(state)
  last=checkpoint(d/'last.pt')
  assert c==last['config'] and all(torch.equal(last['model'][k],v) for k,v in state.items())
  assert all(int(v['step'])==c['updates'] for v in last['optimizer']['state'].values())
  p,_=val(net)
  assert np.array_equal(p,np.load(d/'val_pred.npy'))
  z=measure(p,x,y);err=z['ap']-a['val']['auc_pr'];assert abs(err)<1e-8
  receipt.append(dict(name=d.name,files={f.name:sha(f) for f in d.iterdir()}))
  records.append(dict(name=d.name,seed=seed,policy='terminal',steps=c['updates'],samples=c['updates']*32,seconds=read(R/f'time_{d.name}.json')['seconds'],replay_error=err,**z))
  print(d.name,z['ap'],z['new_ap'],flush=True)
 table(R/'secondary.csv',records,True)
 save(R/'secondary_replay.json',receipt,True)
if __name__=='__main__':globals()[sys.argv[1]]()
