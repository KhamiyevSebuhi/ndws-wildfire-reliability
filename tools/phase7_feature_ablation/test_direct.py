from .direct import Direct
from .models import torch,UNET
from src.train import masked_bce
def test_direct():
    torch.manual_seed(42)
    model=Direct()
    torch.manual_seed(42)
    base=UNET()
    x=torch.randn(2,12,64,64)
    x[:,11]=(x[:,11]>1).float()
    z=model.eval()(x)
    torch.testing.assert_close(z,base.eval()(x),atol=1e-5,rtol=1e-5)
    assert z.shape==(2,1,64,64)
    y=torch.zeros_like(z)
    v=torch.rand_like(y)>.1
    w=torch.tensor(3.)
    assert masked_bce(z,y,v,w)==masked_bce(z,y.masked_fill(~v,1),v,w)
    assert not masked_bce(z,y,v&False,w)
    masked_bce(z,y,v,w).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    other=Direct()
    other.load_state_dict(model.state_dict())
    assert torch.equal(z,other.eval()(x))

