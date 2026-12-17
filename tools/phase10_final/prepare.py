from .base import *
from tools.phase9_firecomp.prepare import domain
from src.models.segformer import MIT_B0_CACHE,MIT_B0_SHA256
def setup():
 guard()
 z=ROOT.parent/'Downloads/ndws_firecomp_team_32952.zip'
 assert sha(z)=='b1ab8d5705ff69fd4230fbbde84996fb2da4dceef1d94c5f52015c75be266199'
 files={}
 with zipfile.ZipFile(z) as a:
  assert sorted(a.namelist())==sorted(['mixed_ndws_32952.py','firecomp_ndws_masks_32952.npz','run_32952.ps1','NDWS_FIRECOMP_32952.md'])
  for k in a.namelist():
   b=a.read(k);files[k]=hashlib.sha256(b).hexdigest()
   if not P(k).exists():atomic(P(k),lambda f:f.write(b))
   assert sha(P(k))==files[k]
 def arrays(tag):
  with np.load('firecomp_ndws_masks'+tag+'.npz',allow_pickle=False) as h:return [h[k] for k in ('current','target','fire_id','date')]
 def keys(a,b,i,d):
  for u,v,f,t in zip(a,b,i,d):yield (hashlib.sha256(u.tobytes()+v.tobytes()).hexdigest(),int(f),str(t))
 a,b,i,d=arrays('_32952')
 assert a.shape==b.shape==(17973,64,64) and a.dtype==b.dtype=='i1' and np.isin(a,[-1,0,1]).all() and np.isin(b,[-1,0,1]).all()
 obs=list(keys(a,b,i,d));before=list(keys(*arrays('')))
 assert len(before)==7532 and not (Counter(before)-Counter(obs))
 pairs=Counter(v[0] for v in obs);dup=[k for k,v in pairs.items() if v>1]
 assert (len(set(i)),len(set(d)),min(d),max(d),len(set(zip(i,d))))==(10560,661,'2021-01-06','2023-03-11',17597)
 assert (len(pairs),len(dup),max(pairs.values()))==(17931,13,14)
 info=domain(a,b)
 assert tuple(info[k] for k in ('current','positive','negative','unknown','invalid'))==(986206,953502,65880946,6782960,0)
 duplicates=[]
 for k in dup:
  rows_d=[j for j,w in enumerate(obs) if w[0]==k];t=rows_d[0]
  duplicates.append(dict(hash=k,n=len(rows_d),current=int((a[t]==1).sum()),target=int((b[t]==1).sum()),ids=len(set(i[rows_d])),dates=len(set(d[rows_d]))))
 info.update(small=int(((b==1).sum((1,2))<=19).sum()),large_over100=int(((b==1).sum((1,2))>100).sum()),repeated_ids=sum(v>1 for v in Counter(i).values()),max_id_count=max(Counter(i).values()),exact_previous_prefix=obs[:7532]==before,unique_pairs=len(pairs),unique_ids=len(set(i)),unique_dates=len(set(d)),unique_keys=len(set(zip(i,d))),range=[str(min(d)),str(max(d))])
 print(info,duplicates,flush=True)
 if not M.exists():subprocess.run([sys.executable,'-B','mixed_ndws_32952.py','--ndws',N.as_posix(),'--firecomp','firecomp_ndws_masks_32952.npz','--expected-firecomp','17973','--output',M.as_posix()],check=True)
 x,y=get('train',M);n,t=get('train',N);m=read(M/'meta.json')
 assert m['splits']=={'train':{'n':32952,'ndws':14979,'firecomp':17973},'val':{'n':1877}}
 assert m['train_order']==['NDWS','FireComp'] and m['channels']==data.INPUT_CHANNELS and m['firecomp_archive_sha256']==files['firecomp_ndws_masks_32952.npz']
 assert x.shape==(32952,12,64,64) and y.shape==(32952,64,64) and x.dtype=='f4' and y.dtype=='i1'
 for k in ('stats.json','val_x.npy','val_y.npy'):assert sha(M/k)==sha(N/k)==sha(ROOT/N/k)
 for k in ('train_x.npy','train_y.npy'):assert sha(N/k)==sha(ROOT/N/k)
 for j in range(0,len(n),64):
  sl=slice(j,min(j+64,len(n)))
  assert np.array_equal(n[sl],x[sl],equal_nan=True) and np.array_equal(y[sl],t[sl])
 assert np.array_equal(a,x[14979:,11]) and np.array_equal(b,y[14979:])
 stats=data.load_stats(M)
 for j in range(14979,len(x),64):
  r=x[j:j+64];v=data.normalize(r,stats)
  assert (r[:,4]==0).all() and np.isfinite(v).all() and not v[:,:11].any() and np.array_equal(v[:,11],r[:,11]==1)
 assert sha(MIT_B0_CACHE)==MIT_B0_SHA256
 c=loadcfg();l=loaders(c)
 assert len(l['train'])==1029 and list(l['val'].sampler)==list(range(1877))
 net=model();h=init_info(net)
 ref=read(old.R/'smoke.json');assert all(h[k]==ref[k] for k in h)
 opt=tr.build_optimizer(net,c)
 assert set(net.parameters())=={p for g in opt.param_groups for p in g['params']}
 losses=[]
 for j in (0,14979,32920):
  v,t,w=torch.utils.data.default_collate([l['train'].dataset[k] for k in range(j,j+32)])
  if j:assert not v[:,:11].any() and np.array_equal(v[:,11],x[j:j+32,11]==1)
  opt.zero_grad();p=net(v.cuda());loss=tr.masked_focal(p,t.cuda(),w.cuda())/w.sum();loss.backward()
  assert torch.isfinite(p).all() and torch.isfinite(loss) and all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())
  opt.step();losses.append(float(loss.detach()))
 assert init_info(net)!=h
 table(R/'duplicates.csv',duplicates)
 save(R/'audit.json',dict(package=sha(z),members=files,domain=info,arrays={p.name:sha(p) for p in M.iterdir()},smoke=losses,initial=h,device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda))
if __name__=='__main__':setup()
