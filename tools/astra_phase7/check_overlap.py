from src.tfrecord_io import iter_examples
from src.constants import INPUT_CHANNELS,TARGET
from src.data import load_split
from pathlib import Path
import os
source=Path(os.environ['ASTRA_SOURCE'])
import hashlib,numpy as np,collections
x,y=load_split('train',source/'data/processed')
n=0
groups=collections.defaultdict(list)
terrain=collections.defaultdict(list)
for f in sorted((source/'data/raw').glob('next_day_wildfire_spread_train_*.tfrecord')):
 for ex in iter_examples(f):
  a=np.stack([ex[k].reshape(64,64) for k in INPUT_CHANNELS+[TARGET]]).astype('f4')
  assert np.array_equal(a[:-1],x[n],equal_nan=True) and np.array_equal(a[-1],y[n])
  groups[hashlib.sha256(a).digest()].append(n)
  terrain[a[0].tobytes()].append(n)
  n+=1
assert n==len(x)
g=[v for v in groups.values() if len(v)>1]
print('raw matches',n,'groups',collections.Counter(map(len,g)), 'max group',max(g,key=len))
ix=[j for v in g for j in v[1:]]
print('extra positives',int((y[ix]==1).sum()),'share',float((y[ix]==1).sum()/(y==1).sum()),'unique prevalence',float(((y==1).sum()-(y[ix]==1).sum())/((y!=-1).sum()-(y[ix]!=-1).sum())))
vx,vy=load_split('val',source/'data/processed')
overlap=[];links=[]
for j,a in enumerate(vx):
 ids=terrain.get(a[0].tobytes(),[])
 if ids:overlap.append(j)
 for i in ids:
  if (vy[j]==1).any() and np.array_equal(vy[j],x[i,11]):links.append((i,j,'val_to_train'))
  if (y[i]==1).any() and np.array_equal(y[i],a[11]):links.append((i,j,'train_to_val'))
print('val terrain matches',len(overlap),'nonempty fire links',len(links),links[:5])

import csv,json
out=Path(os.environ['ASTRA_OUTPUT'])
out.mkdir(exist_ok=False)
with (out/'cross_split_links.csv').open('x',newline='') as f:
 w=csv.writer(f)
 w.writerow(['train_index','val_index','direction','fire_pixels','population_equal','unique_train_row'])
 first={v[0] for v in groups.values()}
 for i,j,d in links:
  w.writerow([i,j,d,int(((vy[j] if d=='val_to_train' else y[i])==1).sum()),np.array_equal(vx[j,9],x[i,9]),i in first])
with (out/'duplicate_groups.json').open('x') as f:json.dump(g,f)

