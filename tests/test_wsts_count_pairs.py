import math
import numpy as np
import torch
from src.models.v1_ablation import count_loss
from docs.wsts_v1_count_pairs_eval import count_stats


def test_only_unseen_far_valid_pixels_contribute():
    x = torch.zeros(1,10,1,5)
    x[0,1,0,1] = 1/6
    x[0,2,0,2] = 1
    x[0,5,0,3] = 1
    y = torch.tensor([[[1,1,1,1,-1]]])
    logits = torch.zeros_like(y,dtype=torch.float,requires_grad=True)
    loss = count_loss(logits,y,x)
    loss.backward()
    assert logits.grad[0,0,0]<0
    assert not logits.grad[0,0,1:].any()


def test_corrected_counts_and_zero_fire():
    x = torch.zeros(1,10,1,2)
    y = torch.tensor([[[0,1]]])
    logits = torch.full((1,1,2),math.log(20))
    assert count_loss(logits,y,x).item()<1e-10
    assert count_loss(logits,y*0,x).item()>0
    x[:,1] = 1
    assert count_loss(logits,y,x).item()==0


def test_count_errors_are_per_window():
    y = np.array([[[1,0]],[[1,1]]])
    metrics = count_stats(np.array([0.,2.]),y,np.array([[[True,True]],[[True,False]]]))
    assert metrics["mae"]==1 and metrics["bias"]==0 and metrics["positives"]==2


def test_light_loss_scales_value_and_gradient():
    from docs.wsts_band_count_light import light_count
    x = torch.zeros(2,10,1,2)
    y = torch.tensor([[[0,1]],[[0,-1]]])
    logits = torch.zeros_like(y,dtype=torch.float,requires_grad=True)
    strong = count_loss(logits,y,x)
    weak = light_count(logits,y,x)
    assert strong.item()>0
    torch.testing.assert_close(weak,strong/10)
    a, = torch.autograd.grad(strong,logits)
    b, = torch.autograd.grad(weak,logits)
    torch.testing.assert_close(b,a/10)
