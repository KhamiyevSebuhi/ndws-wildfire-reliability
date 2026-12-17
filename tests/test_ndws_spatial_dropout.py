import torch
import pytest
from src.models.unet import UNET

@pytest.mark.parametrize('dual',[True,False])
def test_dropout_preserves_eval_and_count(dual):
    kw=dict(in_channels=13,features=(4,8,16,32),auxiliary_count=True,
            weather_indices=tuple(range(11)) if dual else None,fusion_attention=dual)
    old=UNET(**kw).eval()
    new=UNET(**kw,spatial_dropout=.15).eval()
    new.load_state_dict(old.state_dict())
    x=torch.randn(3,13,64,64)
    with torch.no_grad():
        torch.testing.assert_close(old(x,return_count=True),new(x,return_count=True),atol=0,rtol=0)
    new.train()
    a,c=new(x,return_count=True)
    assert not torch.equal(a,new(x))
    (a.square().mean()+c.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in new.parameters())

def test_invalid_dropout():
    with pytest.raises(ValueError):
        UNET(spatial_dropout=1)
