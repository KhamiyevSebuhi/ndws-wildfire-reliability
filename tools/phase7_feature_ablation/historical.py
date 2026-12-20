from .common import *
from src.train import train
import torch,time,sys,datetime
from src.models import segformer
from src.models.segformer import MIT_B0_CACHE,MIT_B0_SHA256
from src.models.resnet_unet import ResNet18_Weights
segformer.MIT_B0_CACHE=ROOT/MIT_B0_CACHE
def enroll():
 source=read(ROOT/'results/phase6a/validation_handoff_manifest.json')['runs']
 ids=['phase4_'+k+'_focal_fp32_seed42' for k in ['unet','resnet18_unet_scratch','resnet18_unet_pretrained','segformer']]+['phase5f_a1_shared_lr_seed42']
 queue=[]
 for r in sorted(source,key=lambda x:ids.index(x['run_id']) if x['run_id'] in ids else 99):
  queue.append(dict(id='fresh_'+r['run_id'],control=r['run_id'],config=r['resolved_config'],hypothesis='Historical training replay',inputs='original 12',initialization=r['configuration'],change='local paths and code revision',protocol='P1 historical',optimizer='AdamW',scheduler=None,selection='first max validation AP',secondary=['new AP','recall@1%','F1'],memory_limit_mib=6000,promotion='record all',rejection='integrity failure',priority=r['run_id'] in ids))
 save(R/'historical_queue.json',queue)
if __name__=='__main__':
 if sys.argv[1]=='enroll':enroll();sys.exit()
 queue=read(R/'historical_queue.json')
 assert len(rows(R/'archive_replay.csv'))==25
 assert digest((ROOT/'.torch-cache/hub/checkpoints/resnet18-f37072fd.pth').read_bytes())==read(ROOT/'results/phase4_seed42_initialization.json')['pretrained_sha256']
 assert digest(segformer.MIT_B0_CACHE.read_bytes())==MIT_B0_SHA256
 assert Path(torch.hub.get_dir()).resolve()==(ROOT/'.torch-cache/hub').resolve()
 for i in map(int,sys.argv[1:]):
  row=queue[i];d=RUN/row['id'];cfg=dict(row['config'],data_dir=str(DATA),run_dir=str(d))
  assert not d.exists() and row['priority']
  t=time.monotonic()
  import src.train as tr
  original=tr.train_epoch
  def bounded(*args,**kwargs):
   if time.monotonic()-t>2400 or datetime.date.today()>=datetime.date(2026,12,18):raise RuntimeError('Time guard')
   return original(*args,**kwargs)
  tr.train_epoch=bounded
  torch.cuda.reset_peak_memory_stats()
  train(cfg)
  tr.train_epoch=original
  elapsed=time.monotonic()-t
  save(d/'timing.json',dict(seconds=elapsed,peak=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()/2**20))
  print(row['id'],elapsed,flush=True)

