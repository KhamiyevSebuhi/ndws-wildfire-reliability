import io
import torch
import pytest
from .train import objective,lr,update,predict,refresh,build,order,prepare,split,ARMS
from .models import route
from .common import DATA
from src.data import load_stats
import numpy as np

@pytest.mark.parametrize('name',ARMS)
def test_architecture(name):
    torch.manual_seed(11)
    model=build(name)
    x=torch.randn(2,12,64,64)
    x[:,11]=torch.randint(-1,2,(2,64,64))
    pred=model(x)
    assert pred.shape==(2,1,64,64) and torch.isfinite(pred).all()
    y=torch.randint(-1,2,pred.shape)
    loss=objective(pred,y,x[:,11:12],'bce3',True)
    loss.backward()
    for n,t in model.named_parameters():
        assert t.grad is not None and torch.isfinite(t.grad).all(),n
        if n.startswith(('persist.','unknown.','final_conv.','persist_decoder.')):assert t.grad.abs().sum()>0,n
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    assert len(opt.param_groups)==1
    opt.step()
    opt.zero_grad()
    model(x).square().mean().backward()
    for n,t in model.named_parameters():
        if n.startswith(('env.','film.','fire.','mixer.')):assert t.grad.abs().sum()>0,n
    b=io.BytesIO()
    torch.save(model.state_dict(),b);b.seek(0)
    copy=build(name)
    copy.load_state_dict(torch.load(b,weights_only=True))
    expected=predict(model,x)
    np.testing.assert_array_equal(expected,predict(copy,x))
    np.testing.assert_allclose(expected[::-1],predict(copy,x.flip(0)),atol=1e-5)

def test_unknown_and_alignment():
    x=np.zeros((1,12,64,64),np.float32)
    x[0,11,0,:3]=[-1,0,1]
    assert prepare(x,load_stats(DATA))[0,11,0,:3].tolist()==[-1,0,1]
    a=torch.tensor([-1.,0.,1.])
    assert route(a,a+1,a+2,a+4).tolist()==[3.,2.,2.]
    with pytest.raises(ValueError):split('forbidden')
    assert np.array_equal(order(14979,43,100),order(14979,43,100))

@pytest.mark.parametrize('kind',['bce3','focal'])
def test_strata(kind):
    z=torch.zeros(5,requires_grad=True)
    y=torch.tensor([1,1,1,-1,0])
    prev=torch.tensor([-1,0,1,0,1])
    objective(z,y,prev,kind,True).backward()
    g=z.grad
    assert g[0]==g[2] and g[3]==0 and g[4]>0
    torch.testing.assert_close(g[1],g[0]*1.5)
    assert objective(z,y*0-1,prev,kind,True)==0
    assert torch.isfinite(objective(z,y,prev*0,kind,True))

def test_policy():
    c=dict(lr=.001,blocks=14)
    assert lr(c,0)==.001 and lr(c,13)==.0001
    net=build('unet');shadow=build('unet').requires_grad_(False)
    update(shadow,net,4)
    torch.testing.assert_close(next(shadow.parameters()),next(net.parameters()))
    refresh(shadow,torch.randn(4,12,64,64),torch.arange(4).reshape(2,2))
    assert not shadow.training and shadow.downs[0].conv[1].num_batches_tracked==2

