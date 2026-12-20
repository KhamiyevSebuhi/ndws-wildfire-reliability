from pathlib import Path as P
import hashlib,json,sys,time,os,subprocess,shutil,csv,zipfile
import numpy as np,torch,yaml
from src import train as tr,data
from tools.phase4.preflight import digest
from tools.phase8_multistream.common import sha,save,read,table,rows,ROOT,atomic
R=P('results/phase9_firecomp');U=P('runs/phase9_firecomp');M=P('data/ndws_firecomp_mixed');N=P('data/processed')
cfg=yaml.safe_load(P('configs/phase5f/a1.yaml').read_text())
device=torch.device('cuda')
def loaders(c,e=1):return tr.make_loaders(c,list(range(12)),device,e)
def get(s,root=M):
 assert s in ('train','val')
 return data.load_split(s,root)
def model(seed=42):
 torch.manual_seed(seed);np.random.seed(seed)
 return tr.build_model(cfg).cuda()
def checkpoint(p):return torch.load(p,map_location='cpu',weights_only=True)
def live(name,elapsed):
 old=read(R/'pre_recovery.json')
 used=old['phase7']+old['phase8']+120
 for p in R.glob('time_*.json'):
  if p.stem!='time_'+name:used+=read(p)['seconds']
 remaining=43200-used-elapsed
 save(R/f'time_{name}.json',dict(seconds=elapsed,remaining=remaining),True)
 assert remaining>150 and time.strftime('%Y%m%d%H%M')<'202612172340'
def init_info(net):
 def cpu(module):return digest({k:v.cpu() for k,v in module.state_dict().items()})
 return dict(state=cpu(net),decoder=cpu(net.model.decode_head))

