from tools.phase9_firecomp.training import *
from tools.phase9_firecomp.score import measure
from collections import Counter
from tools.phase9_firecomp import base as old
R=P('results/phase10_final');U=P('runs/phase10_final');M=P('data/ndws_firecomp_32952')
C=P('configs/phase10_final')
def guard():
 assert torch.cuda.is_available() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5060 Laptop GPU'
 assert not P('docs/phase10_final/TRAINING_COMPLETE.md').exists()
 assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='feat/ferid-firecomp-advanced-research'
def charge(name,sec,estimate=0):
 guard()
 base=read(old.R/'ledger.json')
 timers={p.stem[5:]:read(p)['seconds'] for p in R.glob('time_*.json')}
 timers[name]=sec
 left=base['remaining']-sum(timers.values())
 assert left>estimate+90 and time.strftime('%Y%m%d%H%M')<'202612172350'
 save(R/f'time_{name}.json',dict(seconds=sec),True)
 save(R/'ledger.json',dict(phase7=base['phase7'],phase8=base['phase8'],phase9=base['phase9'],previous=base['total'],reserve=120,timers=timers,phase10=sum(timers.values()),total=base['total']+sum(timers.values()),remaining=left),True)
def source():return P(read(R/'launch.json')['path'])
def loadcfg():return dict(cfg,data_dir=M.as_posix())
def storepred(name,p):atomic(U/(name+'.npy'),lambda f:np.save(f,p))
def summary(plan):
 ids=plan[plan>=14979];cnt=Counter(ids.tolist())
 return dict(order=mat(plan),updates=len(plan),ndws=int((plan<14979).sum()),supplemental=len(ids),unique=len(cnt),exposures=dict(Counter(cnt.values())))

