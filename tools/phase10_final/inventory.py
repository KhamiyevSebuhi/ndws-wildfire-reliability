"""Keep job identity distinct from endpoint, cohort, partition and ensemble."""
from .analysis import *
from tools.phase8_multistream.common import OLD
A8=P('results/phase8_multistream')
A7=P('results/phase7_feature_ablation')
KEYS=['ap','new_ap','recall_0.01','f1']
def fresh():
 x,y=get('val',M);extra=[]
 for r in rows(A7/'all_runs.csv'):
  if r['stage']!='fresh':continue
  d=OLD/r['id'];c=yaml.safe_load((d/'config.yaml').read_text())
  net=tr.build_model(c,restore=True).cuda();net.load_state_dict(checkpoint(d/'best.pt'))
  p,z=tr.validate(net,loaders(c)['val'],y,device,False,tr.masked_focal,check_logits=True)
  assert abs(float(r['ap'])-z['auc_pr'])<1e-7
  assert np.array_equal(p.astype('f2'),np.load(d/'val_pred.npy'))
  extra.append(dict(id=r['id'],**measure(p,x,y)))
 table(R/'fresh_replays.csv',extra)
def inventory():
 out=[]
 def record(phase,key,group,prot,policy,seed,row,dev=False,continuation=False):
  out.append(dict(phase=phase,id=key,group=group,protocol=prot,policy=policy,seed=seed,scope='development' if dev else 'validation',kind='continuation' if continuation else 'fresh start',updates=row.get('steps') or row.get('updates'),**{k:float(row[k]) for k in KEYS}))
 extra={t['id']:t for t in rows(R/'fresh_replays.csv')}
 for t in rows(A7/'all_runs.csv'):
  stage=t['stage'];p=t['protocol'];key=t['id']
  hist=stage in ['archive','fresh']
  record('0-6' if stage=='archive' else '7',key,t['model'] if hist else ' '.join([t['model'],stage,t['loss'],t['scheduler']]),p,'selected' if hist else 'terminal',t['seed'],t|extra.get(key,{}),p=='internal')
 for t in rows(A8/'per_run.csv'):
  record('8',t['id'],t['model']+' '+t['recipe'],t['protocol'],'terminal '+t['policy'],t['seed'],t,t['protocol']=='fit')
 for t in rows(old.R/'all_runs.csv'):
  if t['arm']=='F0':continue
  record('9',t['name'],t['arm'],t['cohort'],'selected' if t['policy']=='best' else 'terminal',t['seed'],t,False,t['arm'] in ['F2','extended'])
 for t in rows(R/'comparison.csv')[-2:]+rows(R/'new_jobs.csv'):
  k=t['name'].split('_')[0]
  record('10',t['name'],k,'expanded '+('extra' if int(t['seed'])>44 else 'primary')+(' '+t['steps'] if k=='fork' else ''),'selected' if t['policy']=='best' else 'terminal',t['seed'],t,False,k=='fork')
 table(R/'per_run.csv',out,True)
 jobs={}
 for t in out:
  k=(t['phase'],t['id'])
  if k not in jobs:jobs[k]={key:t[key] for key in ['phase','id','group','protocol','kind','seed','scope','updates']}|dict(endpoints=0)
  jobs[k]['endpoints']+=1
 totals=Counter(t['phase'] for t in jobs.values())
 assert [totals[k] for k in ['0-6','7','8','9']]==[25,44,51,27]
 table(R/'inventory.csv',list(jobs.values()),True)
 groups={}
 for t in out:
  key=tuple(t[k] for k in ['phase','scope','group','protocol','policy'])
  groups.setdefault(key,[]).append(t)
 stats=[]
 for key,g in groups.items():
  r=dict(zip(['phase','scope','group','protocol','policy'],key))
  r.update(n=len(g),seeds=' '.join(str(t['seed']) for t in g))
  for m in KEYS:
   v=[t[m] for t in g];r[m]=np.mean(v);r[m+'_sd']=np.std(v,ddof=1) if len(g)>1 else None
  stats.append(r)
 table(R/'multiseed.csv',stats,True)
 full=[r for r in stats if r['scope']=='validation' and r['n']>=3]
 single=[t for t in out if t['scope']=='validation']
 ens=[dict(group='P8 '+r['group']+' '+r['method'],**{m:float(r[m]) for m in KEYS}) for r in rows(A8/'ensemble_results.csv')+rows(A8/'prior_ensemble.csv')]
 for p in (old.R/'ensemble.csv',old.R/'u_ensembles.csv',R/'ensembles.csv'):
  ens.extend(dict(group=('P10 ' if p.parent==R else 'P9 ')+r['group'],**{m:float(r[m]) for m in KEYS}) for r in rows(p))
 table(R/'ensemble_inventory.csv',ens,True)
 winners={k:{m:max(g,key=lambda r:r[m]) for m in KEYS} for k,g in [('replicated',full),('single',single),('ensemble',ens)]}
 for k,g in winners.items():print(k,[(m,t.get('id',t['group']),round(t[m],6)) for m,t in g.items()])
 counts=dict(by_phase=dict(totals),jobs=len(jobs),endpoints=len(out),continuations=sum(r['kind']=='continuation' for r in jobs.values()),by_scope=dict(Counter(r['scope'] for r in jobs.values())))
 print(counts)
 save(R/'master.json',dict(inventory=counts,winners=winners,groups=stats,ensembles=ens,ledger=read(R/'ledger.json'),effects=rows(R/'effects.csv'),handoff=read(R/'handoff.json')),True)
if __name__=='__main__':
 if not (R/'fresh_replays.csv').exists():fresh()
 inventory()
