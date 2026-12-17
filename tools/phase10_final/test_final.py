from .analysis import *
import pytest
def test_counts():
 c=loadcfg()
 assert len(loaders(c)['train'])==1029
 assert list(loaders(c)['val'].sampler)==list(range(1877))
 assert [divmod(n,1029) for n in (14040,21090)]==[(13,663),(20,510)]
 for k in ('stats.json','val_x.npy','val_y.npy'):assert sha(M/k)==sha(N/k)
 with pytest.raises(AssertionError):get('forbidden',M)
def test_data():
 x,y=get('train',M);l=loaders(loadcfg())['train'].dataset
 assert len(l)==32952
 with np.load('firecomp_ndws_masks_32952.npz',allow_pickle=False) as z:
  assert len(np.unique(z['date'].astype('datetime64[D]')))==661
  for j in [0,7531,7532,17972]:
   i=14979+j;a,t,v=l[i]
   assert not a[:11].any() and data.weather_missing(x[i]).all()
   assert np.array_equal(a[11],z['current'][j]==1)
   assert np.array_equal(y[i],z['target'][j]) and np.array_equal(v[0],y[i]!=-1)
@pytest.mark.parametrize('s',[42,43,44,101,202,303])
def test_suffix(s):
 a=sequence('T2',s)
 assert len(a)==6552 and mat(a)==read(U/f'T2_{s}/config.json')['order']
 assert np.array_equal(a[2184:],prior.make_plan('Ubase',s)[2184:])
 assert len(np.unique(a[:2184]))==17973
 assert a[:2184].min()==14979 and a[:2184].max()==32951
def test_budget_ties():
 y=np.zeros((1,10,10),dtype='i1');y[0,1,2]=1
 p=np.full(y.shape,.3,dtype='f4')
 assert abs(rank(p,y,full=True)['recall_0.01']-.01)<1e-7
 assert np.isclose(allocation(p,y!=-1,.01).sum(),1)
def test_handoff():
 with zipfile.ZipFile('handoff/ferid_segformer_firecomp_32952_results.zip') as z:
  assert z.testzip() is None and len(z.namelist())==6
  for k in z.namelist():assert z.read(k)==(P('handoff/phase10_sebuhi')/k).read_bytes()
  assert z.read('metrics.json')==(source()/'metrics.json').read_bytes()
def test_ledger():
 b=read(R/'ledger.json')
 assert abs(b['phase10']-sum(b['timers'].values()))<1e-6 and b['remaining']>0
 assert abs(b['total']+b['remaining']+b['reserve']-43200)<1e-6
