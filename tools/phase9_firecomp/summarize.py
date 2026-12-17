"""Descriptive summaries. No fitted thresholds, no checkpoint or model selection."""
from .diagnostics import *
metrics8=['ap','new_ap','f1','recall_0.01','precision_0.01','brier','persistent_ap','new_recall_0.01']
def summary():
 a=rows(R/'per_run.csv')+rows(R/'secondary.csv')
 for r in a:
  r['arm']=r['name'].rsplit('_',1)[0];r['cohort']='extra' if int(r['seed'])>44 else 'primary'
 table(R/'all_runs.csv',a,True)
 out=[]
 def summarize(g,**kwargs):
  summary=dict(**kwargs,n=len(g))
  for k in metrics8:
   v=[float(r[k]) for r in g]
   summary[k]=np.mean(v);summary[k+'_sd']=np.std(v,ddof=1) if len(g)>1 else ''
  return summary
 for arm,cohort,policy in sorted(set((r['arm'],r['cohort'],r['policy']) for r in a)):
  g=[r for r in a if (r['arm'],r['cohort'],r['policy'])==(arm,cohort,policy)]
  out.append(summarize(g,arm=arm,cohort=cohort,policy=policy))
 table(R/'multiseed_summary.csv',out,True)
 contrasts=[];means=[]
 for k,b,policy in [('F1','F0','best'),('F2','F0','terminal'),('F1','extended','terminal'),('F3','F0','terminal'),('Utransfer','Ubase','terminal'),('Utransfer','Uinterleave','terminal'),('Utransfer','Uhidden','terminal'),('Utransfer','Ushort','terminal')]:
  for cohort in ['primary','extra']:
   g=[]
   for t in a:
    if (t['arm'],t['cohort'],t['policy'])!=(k,cohort,policy):continue
    ref=[u for u in a if u['arm']==b and u['policy']==policy and u['seed']==t['seed']]
    if not ref:continue
    row=dict(treatment=k,reference=b,policy=policy,cohort=cohort,seed=t['seed'],**{m:float(t[m])-float(ref[0][m]) for m in metrics8})
    g.append(row);contrasts.append(row)
   if g:
    u=summarize(g,treatment=k,reference=b,cohort=cohort,policy=policy)
    u['positive_pairs']=sum(t['ap']>0 for t in g)
    u['passes_numeric_rule']=len(g)==3 and u['positive_pairs']>=2 and u['ap']>=.01 and u['new_ap']>=-.005 and u['recall_0.01']>0
    means.append(u)
 table(R/'paired.csv',contrasts,True);table(R/'effects.csv',means,True)
def extra():
 x,y=get('val');out=[];sl=[];pair=[]
 rng=np.random.default_rng(812)
 w=rng.multinomial(len(y),np.ones(len(y))/len(y),size=2000).astype('f8')
 def boot(p):
  a=allocation(p,y!=-1)
  hits=w@(a*(y==1)).sum((1,2),dtype='f8')
  return hits/(w@(y==1).sum((1,2)))
 for seeds in [[42,43,44],[101,202,303]]:
  v=[boot(getp('Utransfer_'+str(s)))-boot(getp('Ubase_'+str(s))) for s in seeds]
  pair.append(dict(first_seed=seeds[0],**dict(zip(['lo','hi'],np.percentile(np.mean(v,0),[2.5,97.5])))))
 table(R/'conditional_recall.csv',pair,True)
 ix=np.sort(np.random.default_rng(2026).permutation(len(y))[:len(y)//3]);vy=y[ix];scope=regions(x[ix],vy)
 for model_name in ['Ubase','Utransfer']:
  names=[f'{model_name}_{s}' for s in (42,43,44)]
  a=[getp(n) for n in names]
  out.append(dict(group=model_name,passes=3,**measure(np.mean(a,0),x,y)))
  for name,p in zip(names,a):
   q=p[ix];alloc=allocation(q,vy!=-1)
   for label,mask in scope.items():
    pos=mask&(vy==1)
    if pos.any():sl.append(dict(name=name,region=label,ap=rank(q,vy,mask)['ap'],recall=float(alloc[pos].mean())))
 table(R/'u_ensembles.csv',out,True);table(R/'u_spatial.csv',sl,True)
def ledger():
 m=read(R/'pre_recovery.json')
 timers={p.stem[5:]:read(p)['seconds'] for p in R.glob('time_*.json')}
 total=m['phase7']+m['phase8']+sum(timers.values())
 b=dict(seconds=43200,phase7=m['phase7'],phase8=m['phase8'],phase9=sum(timers.values()),total=total,reserve=120,remaining=43200-total-120,timers=timers)
 assert b['remaining']>0
 save(R/'ledger.json',b,True)
if __name__=='__main__':summary();extra();ledger()
