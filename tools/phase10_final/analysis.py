"""Frozen populations and ensembles. All scores computed on validation."""
from .experiments import *
from tools.phase9_firecomp import diagnostics as prior_diag
from tools.phase8_multistream.common import alert
from tools.phase9_firecomp.score import allocation
from tools.phase9_firecomp.diagnostics import regions
from src.metrics import scores_from_counts
H=['hist42','hist43','hist44'];trio=['hist42','density','direct'];T=['T2_42','T2_43','T2_44']
def pred(name):
 if name.startswith(('expanded','T2_','Atransfer')):return np.load(U/(name+'.npy'),mmap_mode='r')
 return prior_diag.getp(name)
def network(name):
 if name.startswith('T2_'):net=UNET().cuda();path=U/name/'terminal.pt'
 elif name=='expanded_best':net=model();path=source()/'best.pt'
 else:return prior_diag.network(name)
 net.load_state_dict(checkpoint(path));return net.eval(),path
def ensemble():
 x,y=get('val',M);v=y!=-1;pos=y==1
 sets=dict(historical=H,trio=trio,expanded_transfer=T,historical_T2=['hist42',T[0]],density_T2=['density',T[0]],trio_T2=trio+[T[0]])
 pairs={}
 def compare(i,j,p,q):
  l,r=alert(p,y),alert(q,y)
  z=dict(left=i,right=j,correlation=np.corrcoef(p[v],q[v])[0,1],disagree=int((l!=r).sum()),left_only=int((pos&l&~r).sum()),right_only=int((pos&r&~l).sum()),both=int((pos&l&r).sum()))
  pairs[i,j]=z;return z
 probe=compare('trio','expanded_best',np.mean([pred(n) for n in trio],0),pred('expanded_best'))
 if probe['correlation']<.9 and probe['right_only']>=5000:sets['trio_A1']=trio+['expanded_best']
 out=[]
 for name,ns in sets.items():
  for i,j in itertools.combinations(ns,2):
   if (i,j) not in pairs:compare(i,j,pred(i),pred(j))
  p=np.mean([pred(n) for n in ns],0);z=measure(p,x,y)
  if name=='trio':assert abs(z['ap']-.3293420969616597)<1e-8
  if name=='historical':assert abs(z['ap']-.3238398297719494)<1e-8
  out.append(dict(group=name,members=' '.join(ns),**z))
 save(R/'ensemble_members.json',sets)
 table(R/'ensembles.csv',out);table(R/'complementarity.csv',list(pairs.values()))
def diagnostics():
 x,y=get('val',M);inp=torch.tensor(data.normalize(x,data.load_stats(M)),device=device)
 ix=np.sort(np.random.default_rng(2026).permutation(len(y))[:len(y)//3]);vy=y[ix];scope=regions(x[ix],vy)
 env=[];slices=[]
 for name in ['F0_42_best','F1_42_best','expanded_best','Utransfer_42','Utransfer_43','Utransfer_44',*T]:
  net,_=network(name);ref=pred(name)
  for group,idx in dict(intact=[],weather=list(range(1,7)),terrain=[0,9],vegetation_drought=[7,8,10],environment=list(range(11)),previous=[11]).items():
   q=inp.clone();q[:,idx]=0
   p=predict(net,q)
   if not idx:assert np.array_equal(p,ref)
   env.append(dict(name=name,intervention=group,ap=rank(p,y)['ap'],new_ap=rank(p,y,x[:,11]==0)['ap'],mean_absolute_change=float(np.abs(ref-p)[y!=-1].mean())))
  p=ref[ix];alloc=allocation(p,vy!=-1,.01)
  for label,mask in scope.items():
   valid=mask&(vy!=-1);pos=valid&(vy==1);fire=p>=.5
   slices.append(dict(name=name,region=label,valid=int(valid.sum()),positives=int(pos.sum()),ap=rank(p,vy,mask)['ap'],fp=int((valid&fire&~pos).sum()),fn=int((pos&~fire).sum()),alerts=alloc[valid].sum(dtype='f8'),recall=alloc[pos].mean() if pos.any() else None))
  print(name,flush=True)
 table(R/'environment.csv',env);table(R/'spatial.csv',slices)
def comparisons():
 jobs=rows(R/'new_jobs.csv');a=rows(R/'comparison.csv')
 labels=['ap','new_ap','recall_0.01','f1','precision','recall','iou','tp','fp','fn','false_per_tile','precision_0.005','recall_0.005','f1_0.005','precision_0.01','f1_0.01','precision_0.02','recall_0.02','f1_0.02','seconds','examples_per_second']
 deltas=[]
 for t in a[-2:]:
  for r in a[:-2]:
   if t['policy']!=r['policy']:continue
   for k in labels:
    u,b=float(t[k]),float(r[k]);deltas.append(dict(reference=r['name'],policy=r['policy'],metric=k,baseline=b,expanded=u,difference=u-b,percent=100*(u-b)/b if b else None))
 table(R/'relative_changes.csv',deltas,True)
 allrows=[];pairs=[];effects=[]
 keys=['ap','new_ap','recall_0.01','f1']
 for group,base in [('T2',{'T0':'Ubase','T1':'Utransfer','T3':'Ushort'}),('Atransfer',{'F0':'F0','F3':'F3'})]:
  for cohort,seeds in [('primary',[42,43,44]),('additional',[101,202,303])]:
   chosen=[t for t in jobs if t['name'].startswith(group+'_') and int(t['seed']) in seeds]
   if not chosen:continue
   allrows.extend([dict(arm=group,cohort=cohort,**t) for t in chosen])
   for b,k in base.items():
    if b=='T3' and cohort!='primary':continue
    control=[priorrow(k,int(t['seed'])) for t in chosen]
    allrows.extend([dict(t,arm=b,cohort=cohort) for t in control])
    results=effect(chosen,control)
    effects.append(dict(treatment=group,reference=b,cohort=cohort,n=len(chosen),**results))
    for t,r in zip(chosen,control):
     pairs.append(dict(treatment=group,reference=b,cohort=cohort,seed=t['seed'],**{m:float(t[m])-float(r[m]) for m in keys}))
 table(R/'transfer.csv',allrows);table(R/'paired.csv',pairs);table(R/'effects.csv',effects)
if __name__=='__main__':
 for fun in (comparisons,ensemble,diagnostics):fun();print(fun.__name__,flush=True)
