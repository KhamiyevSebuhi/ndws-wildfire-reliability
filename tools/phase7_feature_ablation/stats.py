from .common import *
from src.constants import INPUT_CHANNELS,WEATHER_IDX
from src.data import load_stats,normalize
x,y=split('train');m=read(R/'deduplication_manifest.json')
def fit(ids):
 ids=np.asarray(ids)
 sample=x[np.sort(np.random.default_rng(0).choice(ids,2000,replace=False))]
 out={}
 for c,k in enumerate(INPUT_CHANNELS):
  if c==11:out[k]=dict(lo=0.,hi=1.,mean=0.,std=1.,normalize=False);continue
  z=sample[:,c]
  if c in WEATHER_IDX:z=z[sample[:,4]>=200]
  lo,hi=np.nanpercentile(z,[.1,99.9])
  s=ss=n=0
  for start in range(0,len(ids),512):
   ix=ids[start:start+512];a=np.clip(x[ix,c].astype('f8'),lo,hi)
   if c in WEATHER_IDX:a=a[x[ix,4]>=200]
   a=a[np.isfinite(a)]
   s+=a.sum();ss+=(a*a).sum();n+=len(a)
  out[k]=dict(lo=lo,hi=hi,mean=s/n,std=np.sqrt(ss/n-(s/n)**2),normalize=True)
 return dict(channels=INPUT_CHANNELS,stats=out)
for k,ids in [('internal',m['partitions']['fit']),('native',m['representatives'])]:
 d=R/k;d.mkdir(exist_ok=True)
 if not (d/'stats.json').exists():save(d/'stats.json',fit(ids))
a=normalize(x[::10],load_stats(DATA))
means=a.mean((2,3));area=(y[::10]==1).mean((1,2))
table(R/'feature_diagnostics.csv',[dict(feature=k,normalized_min=a[:,c].min(),normalized_max=a[:,c].max(),raw_min=np.nanmin(x[::10,c]),raw_max=np.nanmax(x[::10,c]),tile_corr=np.corrcoef(means[:,c],area)[0,1],nonfinite=int((~np.isfinite(x[:,c])).sum())) for c,k in enumerate(INPUT_CHANNELS)])

