from .common import *
from scipy.ndimage import distance_transform_edt,label,maximum_filter,minimum_filter
from src.metrics import scores_from_counts,compute_metrics
def rank(p,y,mask=None,full=False):
 v=y!=-1
 if mask is not None:v &= mask
 s=p[v].astype('f4');t=y[v]==1
 if not t.any():return dict(ap=None)
 order=np.argsort(-s,kind='stable')
 z=s[order];idx=np.r_[np.flatnonzero(z[1:]!=z[:-1]),len(z)-1]
 tp=np.cumsum(t[order],dtype=np.int32)[idx]
 fp=idx+1-tp
 rec=tp/tp[-1];prec=tp/(idx+1)
 r=dict(ap=float(np.diff(np.r_[0.,rec])@prec))
 if not full:return r
 k=int(np.count_nonzero(s>=.5));a=int(np.count_nonzero(t&(s>=.5)))
 r.update(scores_from_counts(a,k-a,int(tp[-1])-a),tp=a,fp=k-a,fn=int(tp[-1])-a,tn=int(fp[-1])-k+a,roc=float(np.trapezoid(np.r_[0.,rec],np.r_[0.,fp/fp[-1]])),fpr=(k-a)/fp[-1],fnr=1-a/tp[-1])
 r['dice']=r['f1']
 for f in [.001,.005,.01,.02,.05]:
  n=int(f*len(s));j=np.searchsorted(idx+1,n)
  b=idx[j-1]+1 if j else 0;c=tp[j-1] if j else 0
  hits=c+(tp[j]-c)*float(n-b)/(idx[j]+1-b)
  r.update({f'{key}_{f}':val for key,val in dict(scores_from_counts(hits,n-hits,tp[-1]-hits),alerts=n).items()})
 return r
def metrics(p,x,y):
 return {**rank(p,y,full=True),**{'new_'+k:v for k,v in rank(p,y,x[:,11]==0,True).items()}}
def strata(x,y):
 prev=x[:,11];new=prev==0
 dist=np.stack([distance_transform_edt(a!=1) if (a==1).any() else np.full_like(a,np.inf) for a in prev])
 area=(y==1).sum((1,2));frag=np.array([label(a==1,np.ones((3,3)))[1] for a in y])
 shared=np.isin(np.arange(len(y)),read(R/'shared.json'))
 wet=x[:,4]>=200
 wind=np.median(x[:,2][wet]);veg=np.median(x[:,8])
 fire=prev==1
 return dict(existing=fire,unknown=prev<0,near=new&(dist<=2),mid=new&(dist>2)&(dist<=5),far=new&(dist>5)&np.isfinite(dist),no_source=np.isinf(dist),front=maximum_filter(fire,(1,3,3))&~minimum_filter(fire,(1,3,3)),small=area<=19,large=area>19,fragmented=frag>2,connected=frag==1,windy=wet&(x[:,2]>wind),calm=wet&(x[:,2]<=wind),missing=~wet,green=x[:,8]>veg,sparse=x[:,8]<=veg,shared=shared,other=~shared)
def analyze(p,y,masks):
 out={}
 for k,v in masks.items():
  if v.ndim==1:v=v[:,None,None]
  out[k]=rank(p,y,v)['ap']
 return out

