import numpy as np, hashlib,json
from pathlib import Path
from src.data import load_split,weather_missing
from src.constants import INPUT_CHANNELS
from scipy.ndimage import label,distance_transform_edt
h=hashlib.sha256()
seen=set()
for split in ['train','val']:
 x,y=load_split(split)
 print(split,x.shape,y.shape,np.unique(y,return_counts=True),flush=True)
 h.update(split.encode())
 hashes=set()
 for a,b in zip(x,y):
  h.update(hashlib.blake2b(np.concatenate([a,b[None]]).tobytes(),digest_size=16).digest())
  hashes.add(hashlib.sha256(a.tobytes()).digest())
 print('duplicate inputs',len(x)-len(hashes),'cross',len(hashes&seen))
 seen.update(hashes)
 print('weather missing',weather_missing(x).mean(),'prev',np.unique(x[:,11],return_counts=True))
 print('area',np.percentile((y==1).sum((1,2)),[0,25,50,75,95,100]),'components',np.percentile([label(t==1,np.ones((3,3)))[1] for t in y],[0,50,95,100]))
 print('empty',np.sum(~(y==1).any((1,2))))
stats=json.loads(Path('data/processed/stats.json').read_text())
h.update(json.dumps(stats,sort_keys=True).encode())
print(h.hexdigest(),flush=True)
import torch,platform
print(platform.platform(),torch.__version__,torch.cuda.is_available(),torch.version.cuda)

