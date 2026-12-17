"""Controlled deletion of observed detections on fixed WSTS input crops."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset
import torch

MODES = ("random","block","temporal")


def censor(x,mode,rng):
    """Transform one [10,H,W] input, never the target or original scoring mask."""
    out = x.copy()
    if mode=="temporal":
        out[rng.integers(2,6)] = 0
        return out
    pts = np.argwhere(x[0]>0)
    if mode=="random":
        drop = pts[rng.random(len(pts))<.25]
        out[0,drop[:,0],drop[:,1]] = 0
    elif mode=="block":
        if len(pts):
            size = min(32,*x.shape[-2:])
            r,c = np.clip(pts[rng.integers(len(pts))]-size//2,0,np.array(x.shape[-2:])-size)
            out[0,r:r+size,c:c+size] = 0
    else:
        raise ValueError(mode)
    active = out[0]>0
    out[9,~active] = 0
    out[1] = 1/(1+distance_transform_edt(~active)) if active.any() else 0.
    return out


class MaskedWindows(Dataset):
    def __init__(self,dataset,mode,seed):
        self.dataset = dataset
        self.mode = mode
        self.coin = np.random.default_rng(seed+7000)
        self.rng = np.random.default_rng(seed+8000)
        self.draws = self.attempts = self.changed = self.empty = 0

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        x,y = self.dataset[index]
        self.draws += 1
        if self.coin.random() >= .25:
            return x,y
        self.attempts += 1
        a = x.numpy()
        b = censor(a,self.mode,self.rng)
        self.changed += int(not np.array_equal(a[[0,2,3,4,5]],b[[0,2,3,4,5]]))
        self.empty += int(not b[0].any())
        return torch.from_numpy(b),y


class BlockRankingWindows(MaskedWindows):
    """Keep the loss geometry fixed when current detections are hidden."""
    def __init__(self, dataset, seed):
        super().__init__(dataset, "block", seed)

    def __getitem__(self, index):
        masked, y = super().__getitem__(index)
        return masked, y, self.dataset.tensors[0][index]
