import pytest
import torch

from src.models.v1_ablation import count_loss, spaced_ranks, V1Ablation


def test_rank_selection():
    valid = torch.arange(8)[None,None] < torch.arange(9)[:,None,None]
    ranks = spaced_ranks(valid)
    assert ranks[-1,0].tolist() == [0,1,3,7]
    assert ranks[5,0].tolist() == [0,1,3,4]
    assert ranks[4,0].tolist() == [0,1,2,3]
    assert valid.gather(2,ranks).sum(2).flatten().tolist()==[0,1,2,3,4,4,4,4,4]


def test_count_mask():
    logits = torch.zeros(1,1,4,requires_grad=True)
    y = torch.tensor([[[1,1,1,-1]]])
    x = torch.zeros(1,10,1,4)
    x[0,1,0,1] = 1/6
    x[0,3,0,2] = 1
    count_loss(logits,y,x).backward()
    assert logits.grad[0,0,0]<0
    assert logits.grad[0,0,1:].count_nonzero()==0


@pytest.mark.parametrize("mode",["adaptive","multiscale"])
def test_graph_gradient_and_empty_inputs(mode):
    net = V1Ablation(mode)
    f = torch.randn(2,16,4,4)
    x = torch.zeros(2,10,32,32)
    x[1,0,::8,::8] = 1
    messages = net.messages(f,x)
    assert messages[0].count_nonzero()==0
    messages.square().mean().backward()
    assert net.mix[0].weight.grad.abs().sum()>0
    if mode=="adaptive":
        assert net.router.weight.grad.abs().sum()>0
