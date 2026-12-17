import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from docs import wsts_v1_regularization as study


def test_selection_requires_loss_band_and_breaks_ties_early():
    rows = [dict(step=i,val=dict(loss=loss,ap=ap)) for i,(loss,ap) in enumerate(
        [(1.15,.99),(1.04,.4),(1.,.3),(1.02,.4)])]
    assert study.choose(rows,.05)["step"] == 1
    assert study.choose(rows,0.)["step"] == 2


def test_stopping_and_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(study,"DEVICE",torch.device("cpu"))
    monkeypatch.setattr(study.torch.cuda,"is_bf16_supported",lambda: False)
    model = nn.Sequential(nn.Conv2d(1,1,1))
    model.bottleneck = nn.Identity()
    inputs = torch.ones(8,1,2,2)
    dataset = TensorDataset(inputs,torch.ones(8,2,2))
    train = (DataLoader(dataset),)
    val = (DataLoader(dataset),)
    losses = iter([.5,.6,.7])
    def measure(model,data,weight,amp):
        loss = next(losses) if data is val else .4
        return dict(loss=loss,ap=.2,all_new=.3),np.zeros((8,2,2))
    monkeypatch.setattr(study,"measure",measure)
    result = study.fit(train,val,42,study.Recipe(cosine=True,dropout=.15,steps=5,interval=1),
                       tmp_path,factory=lambda:model)
    assert result["stopped"]==3 and result["selected"]==1
    assert result["curve"][0]["lr"] > result["curve"][-1]["lr"]
    assert (tmp_path/"best.pt").read_bytes()==(tmp_path/"step_1.pt").read_bytes()
    assert not (tmp_path/"step_4.pt").exists()
