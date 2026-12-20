"""Frozen terminal comparisons. Cache normalized training tiles only, single GPU."""
from .base import *
from tools.phase8_multistream.train import predict,lr
from tools.phase7_feature_ablation.engine import order
from tools.phase7_feature_ablation.score import rank
from src.models.unet import UNET
import itertools,math
def original(seed):
 phase='phase5f' if seed==42 else 'phase5g'
 return ROOT/'runs'/phase/f'{phase}_a1_shared_lr_seed{seed}'
def archive(mixed,seed=42):
 return P(read(R/'F1.json')['path']) if mixed else original(seed)
def restore(net,opt,h):
 net.load_state_dict(h['model']);opt.load_state_dict(h['optimizer'])
 torch.set_rng_state(h['torch_rng']);torch.cuda.set_rng_state(h['cuda_rng'])
def save_state(d,net,opt,history,c):
 atomic(d/'last.pt',lambda f:torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,config=c,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),f),True)
def batches(c,epoch):
 loader=loaders(c,epoch)['train']
 return np.asarray(list(iter(loader)._sampler_iter),dtype='<i8')
def fire(seed,n):
 return np.concatenate([np.random.default_rng(np.random.SeedSequence([9003,seed,i])).permutation(7532)[:7520].reshape(-1,32)+14979 for i in range(n//235+1)])[:n]
def mat(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8')).hexdigest()
def val(net):
 x,y=get('val');q=torch.tensor(data.normalize(x,data.load_stats(N)),device=device)
 return predict(net,q),y
def finish(d,net,opt,h,c,start):
 save_state(d,net,opt,h,c)
 p,y=val(net)
 z=tr.compute_metrics(p,y)
 assert sum(r['steps'] for r in h)+c['prior']==c['updates']
 assert all(int(s['step'])==c['updates'] for s in opt.state.values())
 atomic(d/'terminal.pt',lambda f:torch.save(net.state_dict(),f))
 atomic(d/'val_pred.npy',lambda f:np.save(f,p))
 save(d/'metrics.json',dict(val=z,history=h,allocated=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()/2**20))
 live(d.name,time.monotonic()-start)
 print(d.name,z['auc_pr'],flush=True)
def fork():
 d=U/'F2_42'
 if (d/'metrics.json').exists():return
 d.mkdir();start=time.monotonic();live(d.name,0)
 src=checkpoint(U/'e19.pt');c=src['config'];assert len(src['history'])==19
 net=model();opt=tr.build_optimizer(net,c)
 plan=batches(c,20)[:683]
 config=dict(**c,prior=19*703,updates=14040,sampler=mat(plan),source=sha(U/'e19.pt'))
 save(d/'config.json',config);restore(net,opt,src)
 it=iter(loaders(c,20)['train'])
 counts=dict(optimizer_steps=0,samples_seen=0)
 def advance(seq):return tr.train_epoch(net,seq,opt,device,False,tr.masked_focal,counts=counts)
 loss=advance(itertools.islice(it,683));assert counts['optimizer_steps']==683
 rng=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
 finish(d,net,opt,[dict(steps=683,loss=loss)],config,start)
 torch.set_rng_state(rng);torch.cuda.set_rng_state(gpu)
 advance(it);assert counts['optimizer_steps']==703
 p,y=val(net)
 check=tr.compute_metrics(p,y)['auc_pr'];expected=read(archive(True)/'metrics.json')['history'][19]['val']['auc_pr']
 save(R/'replay20.json',dict(ap=check,expected=expected,difference=check-expected))
 live(d.name,time.monotonic()-start)
 print('Epoch 20 difference',check-expected,flush=True)
def inputs():
 x,y=get('train');a=torch.empty(x.shape,device=device)
 for i in range(0,len(x),96):a[i:i+96].copy_(torch.from_numpy(data.normalize(x[i:i+96],data.load_stats(N))))
 return a,torch.tensor(y[:,None],device=device)
def make_plan(k,s):
 c=dict(cfg,seed=s)
 if k=='extended':return np.concatenate([batches(c,i) for i in range(31,47)])[:7050]
 if k=='F3':return np.concatenate([fire(s,4680)]+[batches(c,i) for i in range(11,31)])
 if k=='F2':return np.concatenate([batches(dict(c,data_dir=str(M)),i) for i in range(1,21)])[:14040]
 u=order(14979,s,6552)
 if k=='Ushort':return u[2184:]
 if k in ('Utransfer','Uinterleave'):u[:2184]=fire(s,2184)
 if k=='Uinterleave':u=np.stack([u[:2184],u[2184::2],u[2185::2]],axis=1).reshape(-1,32)
 return u
def train(k,s,pack):
 d=U/f'{k}_{s}'
 if (d/'metrics.json').exists():return
 d.mkdir();start=time.monotonic();live(d.name,0)
 torch.cuda.reset_peak_memory_stats()
 unet=k.startswith('U')
 plan=make_plan(k,s)
 torch.manual_seed(s);np.random.seed(s)
 net=UNET().cuda() if unet else model(s)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001) if unet else tr.build_optimizer(net,cfg)
 initial=digest({k:v.cpu() for k,v in net.state_dict().items()})
 if not unet:assert initial in (ROOT/'runs/phase5g/preflight.json').read_text()
 prior=0
 if k=='extended':
  prior=14040;restore(net,opt,checkpoint(original(s)/'last.pt'))
 c=dict(arm=k,seed=s,initial=initial,prior=prior,updates=len(plan)+prior,firecomp=int((plan>=14979).sum()),ndws=int((plan<14979).sum()),sampler=mat(plan),loss='bce3' if unet else 'focal',lr=.001,optimizer='AdamW',decay=.0001,schedule='cosine' if unet else 'fixed',data=sha(R/'audit.json'),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=bool(subprocess.check_output(['git','status','--porcelain'])))
 save(d/'config.json',c)
 a,b=pack
 h=[];w=torch.tensor(3.,device=device)
 idx=torch.tensor(plan,device=device)
 assert (b!=-1).flatten(1).any(1)[idx].any(1).all()
 offset=2184 if k=='Ushort' else 0
 for j in range(offset//468,math.ceil((offset+len(idx))/468)):
  left=max(j*468-offset,0)
  block=idx[left:(j+1)*468-offset]
  rate=lr(dict(lr=.001,blocks=14),j) if unet else .001
  for g in opt.param_groups:g['lr']=rate
  total=torch.zeros((),device=device);net.train()
  for step,ix in enumerate(block.unbind(),left):
   x=a.index_select(0,ix);y=b.index_select(0,ix);v=y!=-1;t=(y==1).float()
   if k=="Uhidden" and step<2184:x[:,:11]=0
   opt.zero_grad(set_to_none=True)
   z=net(x)
   loss=(tr.masked_bce(z,t,v,w) if unet else tr.masked_focal(z,t,v))/v.sum()
   loss.backward();opt.step();total+=loss.detach()
  assert torch.isfinite(total)
  row=dict(block=j+1,steps=len(block),loss=float(total)/len(block),lr=rate,fire=int((block>=14979).sum()))
  h.append(row)
  save_state(d,net,opt,h,c)
  if j==9 and k=='F3':shutil.copyfile(d/'last.pt',d/'transfer.pt')
  live(d.name,time.monotonic()-start)
  if j%5==4:print(d.name,j+1,round(time.monotonic()-start),flush=True)
 finish(d,net,opt,h,c,start)
if __name__=='__main__':
 if 'fork' in sys.argv:fork()
 else:
  pack=inputs()
  for k in sys.argv[1:]:
   for s in ([101,202,303] if k in ('Ubase','Utransfer') else [42,43,44]):train(k,s,pack)

