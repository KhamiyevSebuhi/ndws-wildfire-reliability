from .base import *
from src.models.segformer import MIT_B0_CACHE,MIT_B0_SHA256
from scipy.ndimage import distance_transform_edt
zipfile_path=ROOT.parent/'Downloads/ndws_firecomp_team_final.zip'
members=dict(zip(['run.ps1','mixed_ndws.py','MIXED_NDWS.md','firecomp_ndws_masks.npz'],['91e9b7e90c7a41e58143133ec41c10614e142be73f710a4c89ad2df02d3bd44a','bbbc96a2bb5cafc2e848a5adf06dcaddf0747ca8aca86c78e0541dadbac38cb3','0db4a900541b6b81796cdbe15255775525b02ae88fe3a0eab87f0a8aec963784','cd4145b7daceef74e61e36e1f1c54ebde8acc2d6c4ca6c8190659fad57385eea']))
def stage():
 assert sha(zipfile_path)=='64906f7def8655f132559f027d0ae0b5f922e0b34f88b0edc0d671117d8a47a3'
 with zipfile.ZipFile(zipfile_path) as z:
  assert sorted(z.namelist())==sorted(members)
  for k,h in members.items():
   b=z.read(k);assert hashlib.sha256(b).hexdigest()==h
   if not P(k).exists():
    with P(k).open('xb') as f:f.write(b)
   assert sha(P(k))==h
 for p in [N/k for k in ['train_x.npy','train_y.npy','val_x.npy','val_y.npy','stats.json']]+[MIT_B0_CACHE]:
  src=ROOT/p;p.parent.mkdir(exist_ok=True,parents=True)
  if not p.exists():
   with p.open('xb') as f,src.open('rb') as s:shutil.copyfileobj(s,f)
  assert sha(p)==sha(src)
 assert sha(MIT_B0_CACHE)==MIT_B0_SHA256
 if not M.exists():
  from mixed_ndws import build
  build(N,P('firecomp_ndws_masks.npz'),M)
def domain(a,b):
 counts=np.bincount(((a.astype('i1')+1)*3+b+1).ravel(),minlength=9).reshape(3,3)
 area=(b==1).sum((1,2));cur=(a==1).sum((1,2))
 ds=[];no=0
 for i,j in zip(a,b):
  ix=(i==0)&(j==1)
  if (i==1).any():ds.extend(distance_transform_edt(i!=1)[ix])
  else:no+=int(ix.sum())
 return dict(transitions=counts.tolist(),current=int(cur.sum()),positive=int(area.sum()),negative=int((b==0).sum()),unknown=int((b<0).sum()),invalid=int((b==-1).all((1,2)).sum()),empty=int((area==0).sum()),empty_current=int((cur==0).sum()),size=np.percentile(area,[0,25,50,75,90,99,100]).tolist(),top_decile_share=np.sort(area)[-int(len(area)*.1):].sum()/area.sum(),new_distance=np.percentile(ds,[25,50,75,95]).tolist(),no_source=no)
def audit():
 x,y=get('train');a,b=get('train',N)
 assert x.shape==(22511,12,64,64) and y.shape==(22511,64,64) and x.dtype=='f4' and y.dtype=='i1'
 assert sorted(p.name for p in M.iterdir())==sorted(['meta.json','stats.json','train_x.npy','train_y.npy','val_x.npy','val_y.npy'])
 meta=read(M/'meta.json')
 assert meta['train_order']==['NDWS','FireComp'] and meta['firecomp_archive_sha256']==members['firecomp_ndws_masks.npz']
 for k in ('val_x.npy','val_y.npy','stats.json'):assert sha(N/k)==sha(M/k)
 assert get('val')[0].shape==(1877,12,64,64)
 for i in range(0,len(a),64):
  sl=slice(i,min(i+64,len(a)));assert np.array_equal(x[sl],a[sl],equal_nan=True) and np.array_equal(y[sl],b[sl])
 with np.load('firecomp_ndws_masks.npz',allow_pickle=False) as f:
  c,t,ids,dt=[f[k] for k in ('current','target','fire_id','date')]
 assert c.shape==t.shape==(7532,64,64) and c.dtype==t.dtype=='i1'
 assert np.isin([c,t],[-1,0,1]).all() and np.array_equal(c,x[len(a):,11]) and np.array_equal(t,y[len(a):])
 identity=(len(set(ids)),len(set(dt)),min(dt),max(dt),len(set(zip(ids,dt))),len({hashlib.sha256(u.tobytes()+v.tobytes()).digest() for u,v in zip(c,t)}))
 print(identity,flush=True)
 assert identity==(4842,357,'2021-11-13','2023-03-11',7483,7532)
 stat=data.load_stats(M)
 for i in range(len(a),len(x),64):
  raw=x[i:i+64];z=data.normalize(raw,stat)
  assert (raw[:,4]==0).all() and np.isfinite(z).all() and not z[:,:11].any() and (z[:,11]==(raw[:,11]==1)).all()
 d=domain(c,t);o=domain(a[:,11],b)
 assert d['transitions']==[[1587251,0,13308],[1454684,27042118,330835],[27183,329708,65985]]
 assert (d['empty_current'],d['empty'],d['invalid'])==(34,48,0)
 assert ((y==1).sum(),(y==0).sum())==(1068398,86626629)
 print(d,o,flush=True)
 save(R/'audit.json',dict(ndws=o,firecomp=d,identity=identity,package=sha(zipfile_path),members=members,files={p.name:sha(p) for p in M.iterdir()}))
def smoke():
 c=dict(cfg,data_dir=str(M));m=model()
 h=init_info(m)
 assert h==dict(state='65cdc47a813b0d99455e999bee5112ea357cbf0995593cfdfc29ed4e316cb0a2',decoder='74ec55c99821d2c607a855aa22a752e5c046e32f1cfc43003b612a6d80cce41d')
 l=loaders(c)
 assert len(l['train'])==703 and len(loaders(cfg)['train'])==468 and list(l['val'].sampler)==list(range(1877))
 opt=tr.build_optimizer(m,c)
 assert set(m.parameters())=={p for g in opt.param_groups for p in g['params']}
 g=[]
 for start in [0,14979]:
  x,t,v=torch.utils.data.default_collate([l['train'].dataset[i] for i in range(start,start+32)])
  opt.zero_grad();p=m(x.cuda());loss=tr.masked_focal(p,t.cuda(),v.cuda())/v.sum()
  assert torch.isfinite(p).all() and torch.isfinite(loss)
  loss.backward()
  assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters())
  g.append([float(loss.detach()),*[float(torch.nn.utils.clip_grad_norm_(mod.parameters(),float('inf'))) for mod in (m.model.segformer,m.model.decode_head)]])
  opt.step()
 assert init_info(m)['state']!=h['state']
 import io
 buf=io.BytesIO();torch.save(m.state_dict(),buf);buf.seek(0)
 n=tr.build_model(cfg,restore=True).cuda();n.load_state_dict(checkpoint(buf))
 with torch.no_grad():assert torch.equal(m.eval()(x.cuda()),n.eval()(x.cuda()))
 print(h,g,torch.__version__,torch.cuda.get_device_name(),flush=True)
 save(R/'smoke.json',dict(**h,steps=g,peak=torch.cuda.max_memory_allocated(),torch=str(torch.__version__)))
if __name__=='__main__':stage();audit();smoke()
