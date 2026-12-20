from pathlib import Path
import os, json, csv, hashlib, numpy as np
ROOT=Path(os.environ['ASTRA_SOURCE']).resolve()
DATA=ROOT/'data/processed'
R=Path('results/phase7_feature_ablation')
D=Path('docs/phase7_feature_ablation')
F=Path('report/figures/phase7_feature_ablation')
RUN=Path('runs/phase7_feature_ablation')
F.mkdir(parents=True,exist_ok=True)
def read(p):
 return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,obj):
 with p.open('x') as f: json.dump(obj,f,indent=1,default=lambda v:v.item())
def rows(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(p,a):
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for row in a for k in row)))
  w.writeheader();w.writerows(a)
def digest(a):return hashlib.sha256(a).hexdigest()
def split(s):
 if s not in ('train','val'):raise ValueError(s)
 return tuple(np.load(DATA/f'{s}_{k}.npy',mmap_mode='r',allow_pickle=False) for k in 'xy')

