from .models import *
from .score import rank
from .common import split,read,R
from src.train import masked_focal,build_optimizer
from src.metrics import compute_metrics
import pytest,numpy as np,io

@pytest.mark.parametrize('name',CONTROLS)
def test_model(name):
    torch.manual_seed(42)
    net=build(name)
    x=torch.randn(2,12,64,64)
    x[:,11]=(x[:,11]>1).float()
    y=torch.rand(2,1,64,64).round()
    v=torch.rand_like(y)>.2
    p=net(x)
    assert p.shape==y.shape
    loss=masked_focal(p,y,v)
    assert loss==masked_focal(p,y.masked_fill(~v,999),v)
    assert not masked_focal(p,y,torch.zeros_like(v))
    loss.div(v.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters() if t.requires_grad)
    opt=build_optimizer(net,dict(learning_rate=.001,weight_decay=.0001))
    assert len(opt.param_groups)==1
    opt.step()
    b=io.BytesIO()
    torch.save(net.state_dict(),b)
    b.seek(0)
    restored=build(name)
    restored.load_state_dict(torch.load(b,weights_only=True))
    with torch.no_grad():
        assert torch.equal(net.eval()(x),restored.eval()(x))
        assert torch.allclose(restored(x.flip(0)),restored(x).flip(0),atol=1e-5)

def test_metrics_and_guard():
    with pytest.raises(ValueError):split('forbidden')
    p=np.array([.3,.1,.5,.5,.9]);y=np.array([1,0,0,1,-1])
    assert abs(rank(p,y)['ap']-compute_metrics(p,y)['auc_pr'])<1e-12
    m=read(R/'deduplication_manifest.json')
    ids=m['partitions']
    assert sorted(sum(ids.values(),[]))==list(range(14979))
    reps=set(m['representatives'])
    for g in read(R/'duplicate_groups.json'):
        assert set(g)&reps=={min(g)}
        assert sum(set(g).issubset(a) for a in ids.values())==1

def test_updates():
    from .engine import order
    a=order(14979,42,936)
    assert a.shape==(936,32)
    assert np.array_equal(a,order(14979,42,936))
    assert not np.array_equal(a[468:],order(14979,43,468))
    assert len(np.unique(a[:468]))==14976

def test_skip_invalid():
    from src.train import train_epoch
    net=nn.Conv2d(12,1,1)
    x=torch.randn(2,12,8,8)
    y=torch.zeros(2,1,8,8)
    opt=torch.optim.AdamW(net.parameters())
    batch=[(x,y,y.bool()),(x,y,~y.bool())]
    train_epoch(net,batch,opt,torch.device('cpu'),False,masked_focal)
    assert opt.state[net.weight]['step']==1

