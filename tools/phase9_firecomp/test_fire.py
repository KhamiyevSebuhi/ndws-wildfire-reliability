from .score import *
import pytest
def test_source_order():
 x,y=get('train')
 raw=np.load('firecomp_ndws_masks.npz',allow_pickle=False)
 a,b=get('train',N)
 for i in [0,14978,14979,22510]:
  if i<14979:
   assert np.array_equal(a[i],x[i]) and np.array_equal(b[i],y[i])
  else:
   j=i-14979
   assert np.array_equal(raw['current'][j],x[i,11]) and np.array_equal(raw['target'][j],y[i])
   assert data.TMMX_IDX==4 and not x[i,4].any() and data.weather_missing(x[i]).all()
   z=data.normalize(x[i],data.load_stats(M))
   assert not z[:11].any() and np.array_equal(z[11],x[i,11]==1)
 assert data.PREV_FIRE_IDX==11
def test_order_and_validation():
 for k in ['val_x.npy','val_y.npy','stats.json']:assert sha(M/k)==sha(N/k)
 with pytest.raises(AssertionError):get('forbidden')
 loader=loaders(dict(cfg,data_dir=str(M)))['val']
 assert list(loader.sampler)==list(range(1877))
 x,t,v=loader.dataset[0];a,b=get('val')
 assert np.array_equal(data.normalize(a[0],data.load_stats(M)),x)
 assert np.array_equal(b[0]!=-1,v[0])
def test_sampler():
 assert mat(fire(42,4680))==mat(fire(42,4680))!=mat(fire(43,4680))
 assert np.min(fire(44,4680))==14979 and np.max(fire(44,4680))==22510
 assert np.array_equal(make_plan('Ubase',42)[2184:],make_plan('Utransfer',42)[2184:])
 assert len(batches(cfg,1))==468
 assert mat(batches(cfg,1))==read(ROOT/'runs/phase5f/preflight.json')['expected_train_order'][0]
def test_masks_and_ties():
 p=np.full((2,10,10),.4,dtype='f4');y=np.zeros_like(p,dtype='i1')
 y[0,1,2]=1;y[1,2,3]=-1
 a=allocation(p,y!=-1)
 assert abs(a.sum()-1.99)<1e-5 and a[1,2,3]==0
 assert abs(rank(p,y)['ap']-1/199)<1e-8
 z=torch.zeros(3,requires_grad=True);t=torch.ones_like(z);v=torch.tensor([True,False,True])
 tr.masked_focal(z,t,v).backward();assert z.grad[1]==0
 assert tr.masked_focal(z,t,v&False)==0
def test_smoke_evidence():
 h=read(R/'smoke.json')
 assert all(min(g)>0 and np.isfinite(g).all() for g in h['steps'])
 assert h['state'] in (ROOT/'runs/phase5f/preflight.json').read_text()
