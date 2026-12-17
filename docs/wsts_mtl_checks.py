"""Check that the repeat objective is isolated and reaches the shared encoder."""
import torch
from .wsts_mtl_repeat import Dual, BlurGraph, RankLoss, F

def check():
    torch.set_num_threads(2)
    torch.manual_seed(48)
    parent=BlurGraph().eval()
    torch.manual_seed(48)
    dual=Dual().eval()
    x=torch.zeros(2,10,128,128)
    x[:,0,60:64,60:64]=1
    x[:,1]=x[:,0]
    y=torch.zeros_like(x[:,0])
    y[x[:,0]>0]=-1
    y[:,40,44]=1
    scores=parent(x)[:,0]
    s=dual(x)[:,0]
    torch.testing.assert_close(scores,s)
    torch.testing.assert_close(s,dual.repeat_logits)
    def main(z):
        return RankLoss("hybrid",48)(z,y,x,torch.tensor(20.))
    main(scores).backward()
    main(s).backward(retain_graph=True)
    params=dict(dual.named_parameters())
    for k,p in parent.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(p.grad,params[k].grad)
    assert dual.repeat_head.weight.grad is None
    dual.zero_grad(set_to_none=True)
    active=y==-1
    F.binary_cross_entropy_with_logits(dual.repeat_logits[active],torch.ones_like(y[active])).backward()
    assert dual.final_conv.weight.grad is None
    assert dual.repeat_head.weight.grad.abs().sum()>0
    assert dual.downs[0].conv[0].weight.grad.abs().sum()>0
    print("Main logits and gradients match. Auxiliary gradients reach encoder and repeat head only among heads.")
if __name__=="__main__":
    check()
