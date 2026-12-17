"""Separate retrospective checkpoint looks from the original protocol inventory."""
from .inventory import *
def aggregate(records,keys):
 groups={}
 for t in records:groups.setdefault(tuple(t[k] for k in keys),[]).append(t)
 out=[]
 for tags,g in groups.items():
  r=dict(zip(keys,tags),n=len(g),seeds=' '.join(str(t['seed']) for t in g))
  assert len(set(t['seed'] for t in g))==len(g)
  for k in KEYS:
   v=[float(t[k]) for t in g]
   r[k]=np.mean(v);r[k+'_sd']=np.std(v,ddof=1) if len(v)>1 else None
  out.append(r)
 return out
def consolidate():
 master=read(R/'master.json')
 records=rows(R/'per_run.csv')
 lookup={t['id']:t for t in records if t['phase']=='7' and t['scope']=='validation' and not t['id'].startswith('fresh')}
 post=[]
 for fn in ('best_checkpoint_diagnostics.csv','direct_p2_best.csv'):
  for t in rows(A7/fn):
   if t['id'] not in lookup:continue
   post.append(lookup[t['id']]|dict(policy='retrospective AP selection')|{k:float(t[k]) for k in KEYS})
 assert len(post)==len(lookup)==26
 for t in rows(old.R/'primary.csv'):
  if t['name'].startswith('F0') and t['policy']=='terminal':
   seed=t['seed']
   base=next(r for r in records if r['phase']=='0-6' and r['seed']==seed and r['group']=='SegFormer-B0 ImageNet shared LR')
   post.append(base|dict(policy='Phase 9 terminal replay')|{k:float(t[k]) for k in KEYS})
 assert len(post)==29
 table(R/'secondary_endpoints.csv',post,True)
 secondary=aggregate(post,['phase','group','protocol','policy'])
 table(R/'secondary_summary.csv',secondary,True)
 master.update(secondary=secondary,secondary_single={k:max(post,key=lambda t:t[k]) for k in KEYS})
 for f,keys in [('transfer',['arm','cohort']),('paired',['treatment','reference','cohort'])]:
  data=rows(R/(f+'.csv'))
  data.extend(dict(t,cohort='pooled descriptive') for t in list(data) if t[keys[0]] in ('T0','T1','T2') and t.get('reference')!='T3')
  g=aggregate(data,keys)
  table(R/(f+'_summary.csv'),g,True);master[f+'_summary']=g
 m=[]
 for src,labels in [(old.R/'all_runs.csv',['F0_42','F1_42','F2_42','extended_42','F3_42']),(R/'new_jobs.csv',['fork_14040','fork_21090','Atransfer_42']),(R/'comparison.csv',['expanded_42'])]:
  for t in rows(src):
   if t['policy']=='terminal' and t['name'] in labels:
    m.append({k:t[k] for k in ['name','steps','samples','policy',*KEYS]})
 assert len(m)==9
 table(R/'matched_steps.csv',sorted(m,key=lambda t:int(t['steps'])),True)
 master.update(matched_steps=m,secondary_endpoints=len(post),ensembles_by_phase_including_repeat_evaluations=len(master['ensembles']))
 save(R/'master.json',master,True)
 print(master['inventory'],len(post))
if __name__=='__main__':consolidate()
