from .common import *
from src.data import normalize,load_stats
from collections import defaultdict,Counter
from itertools import combinations
x,y=split('train')
stats=load_stats(DATA)
groups=defaultdict(list); raw=defaultdict(set); norm=defaultdict(set); labels=Counter(); geo=defaultdict(list)
for start in range(0,len(x),128):
 for i,v in enumerate(normalize(x[start:start+128],stats),start):
  a,b=digest(x[i]),digest(y[i])
  groups[a,b].append(i);raw[a].add(b);labels[b]+=1;norm[digest(v)].add(a)
  geo[digest(x[i,0])].append(i)
reps=[g[0] for g in groups.values()]
dup=[g for g in groups.values() if len(g)>1]
assert dup==read(R/'duplicate_groups.json') and len(reps)==14555
# Conservative near-match screen conditional on identical terrain and previous fire
near=[];set_reps=set(reps)
for g in geo.values():
 for i,j in combinations(g,2):
  if i not in set_reps or j not in set_reps:continue
  if np.array_equal(x[i,11],x[j,11]):
   rms=np.sqrt(np.mean((normalize(x[i],stats)-normalize(x[j],stats))**2))
   if rms<.1:near.append(dict(i=i,j=j,rms=rms))
part={k:[] for k in ['fit','dev','assessment']}
for h,g in geo.items():
 u=int(h[:8],16)/2**32
 part['fit' if u<.8 else 'dev' if u<.9 else 'assessment'].extend(g)
part={k:sorted(v) for k,v in part.items()}
def fingerprint(ids):return digest(np.array(ids,dtype='<i8'))
manifest=dict(policy='minimum source index by joint SHA256 of raw float32 input and int8 label, separate digests',representatives=reps,partitions=part,hashes={k:fingerprint(v) for k,v in dict(P2=reps,**part).items()},raw_unique=len(raw),conflicts=sum(len(v)>1 for v in raw.values()),unique_labels=len(labels),repeated_target_groups=sum(n>1 for n in labels.values()),normalized_collisions=sum(len(v)>1 for v in norm.values()),near=near)
print({k:v if k!='near' else len(v) for k,v in list(manifest.items())[4:]})
save(R/'deduplication_manifest.json',manifest)
pos=(y==1).sum((1,2));valid=(y!=-1).sum((1,2))
new=((x[:,11]==0)&(y==1)).sum((1,2));eligible=((x[:,11]==0)&(y!=-1)).sum((1,2))
def desc(k,ids):
 p=pos[ids];v=valid[ids].sum();s=p.sum()
 return dict(protocol=k,n=len(ids),positive=s,negative=v-s,valid=v,unknown=len(ids)*4096-v,ratio=(v-s)/s,prevalence=s/v,new_fire=new[ids].sum(),eligible=eligible[ids].sum(),new_rate=new[ids].sum()/eligible[ids].sum(),empty=(p==0).mean(),p25=np.percentile(p,25),median=np.median(p),p95=np.percentile(p,95),maximum=p.max())
summary=[desc(k,v) for k,v in dict(P1=list(range(len(y))),P2=reps,repeated=[i for g in dup for i in g],extra=[i for g in dup for i in g[1:]],**part).items()]
table(R/'protocol_comparison.csv',summary)
d=[dict(index=g[0],multiplicity=len(g),positive=pos[g[0]],weighted_positive=pos[g[0]]*len(g),excess_positive=pos[g[0]]*(len(g)-1),valid=valid[g[0]],new_fire=new[g[0]],positive_share=pos[g[0]]*len(g)/pos.sum()) for g in dup]
table(R/'duplicate_group_statistics.csv',sorted(d,key=lambda r:-r['weighted_positive']))
vx,vy=split('val')
shared=[i for i,a in enumerate(vx) if digest(a[0]) in geo]
save(R/'shared.json',shared)
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,2,figsize=(8,6),layout='constrained')
m=Counter(map(len,dup))
axs[0,0].bar(m.keys(),m.values());axs[0,0].set(xlabel='Copies per repeated group',ylabel='Groups',yscale='log')
axs[0,1].plot(np.cumsum(sorted([r['positive_share'] for r in d],reverse=True))*100)
axs[0,1].set(xlabel='Repeated groups in descending order',ylabel='Cumulative % of P1 positives')
axs[1,0].bar(['P1','P2'],[100*r['prevalence'] for r in summary[:2]],color=['#266785','#aa4623'])
axs[1,0].set(ylabel='Positive % of valid pixels')
for a,k in [(pos,'P1'),(pos[reps],'P2'),(pos[[i for g in dup for i in g]],'Repeated')]:
 axs[1,1].plot(np.sort(a),np.arange(1,len(a)+1)/len(a),label=k)
axs[1,1].set(xscale='symlog',xlabel='Fire pixels per tile',ylabel='Cumulative fraction')
axs[1,1].legend()
fig.savefig(F/'duplication.pdf')

