import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from docs.wsts_h5 import LateMean, refresh


def test_mean_only_uses_last_quarter_and_excludes_buffers():
    m = nn.BatchNorm2d(1)
    avg = LateMean(6)
    with torch.no_grad():
        for step in range(1,9):
            m.weight.fill_(step)
            m.bias.fill_(-step)
            avg(m,step)
        m.weight.zero_()
    assert avg.n==2 and set(avg.mean)=={"weight","bias"}
    assert avg.mean["weight"].item()==7.5 and avg.mean["bias"].item()==-7.5


def test_refresh_disables_dropout_and_weights_last_batch():
    x = torch.arange(5.).view(5,1,1,1).expand(5,1,2,2)
    m = nn.Sequential(nn.Dropout2d(1.),nn.BatchNorm2d(1))
    m[1].running_mean.fill_(99)
    refresh(m,DataLoader(TensorDataset(x,x),batch_size=2),"cpu")
    assert m[1].num_batches_tracked.item()==3
    torch.testing.assert_close(m[1].running_mean,x.mean().view(1))
    assert m[1].momentum==.1 and not any(layer.training for layer in m.modules())
