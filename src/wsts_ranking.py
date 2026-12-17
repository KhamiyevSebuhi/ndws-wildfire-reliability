"""Minibatch ranking losses for distant WSTS pixels with no recent detection."""
import torch
from torch.nn import functional as F

MODES = ("pair","hybrid","smooth_ap")


def eligible(x,y):
    return (y != -1) & (x[:,1] < 1/6) & ~(x[:,2:6] > 0).any(dim=1)


def soft_ap(pos,neg,negative_weight=1.,temperature=.5):
    """Mean soft precision at each positive. Include the query once in its rank."""
    pp = ((pos[None,:]-pos[:,None])/temperature).sigmoid().sum(1) + .5
    np = ((neg[None,:]-pos[:,None])/temperature).sigmoid().sum(1)
    return (pp/(pp+negative_weight*np)).mean()


class RankLoss:
    def __init__(self,mode,seed,rank_weight=.25):
        if mode not in MODES:
            raise ValueError(mode)
        if not 0 <= rank_weight < float("inf"):
            raise ValueError(rank_weight)
        self.rank_weight = rank_weight
        self.mode = mode
        self.rng = torch.Generator().manual_seed(seed+10000)
        self.empty = 0

    def sample(self,s,limit):
        if s.numel()<=limit:
            return s
        idx = torch.randperm(s.numel(),generator=self.rng)[:limit].to(s.device)
        return s[idx]

    def __call__(self,logits,y,x,weight):
        z = logits.float()
        mask = eligible(x,y)
        p,n = z[mask & (y==1)],z[mask & (y==0)]
        if not p.numel() or not n.numel():
            self.empty += 1
            rank = z.sum()*0.
        else:
            pos,neg = self.sample(p,128),self.sample(n,4096)
            if self.mode=="smooth_ap":
                ratio = (n.numel()/neg.numel())*(pos.numel()/p.numel())
                return -soft_ap(pos,neg,ratio).clamp_min(1e-12).log()
            rank = F.softplus(neg[None,:]-pos[:,None]).mean()
        if self.mode=="hybrid":
            valid = y!=-1
            bce = F.binary_cross_entropy_with_logits(z[valid],(y[valid]==1).float(),pos_weight=weight)
            return bce + self.rank_weight*rank
        return rank


class DistanceRankLoss(RankLoss):
    """Average pairwise losses over populated distance bands in each batch."""

    def __init__(self, seed, rank_weight=.25):
        super().__init__("hybrid", seed, rank_weight=rank_weight)
        self.counts = {"neither": 0, "near": 0, "far": 0, "both": 0}

    def __call__(self, logits, y, x, weight):
        z = logits.float()
        valid = y != -1
        bce = F.binary_cross_entropy_with_logits(
            z[valid], (y[valid] == 1).float(), pos_weight=weight
        )
        mask = eligible(x, y)
        far = x[:, 1] < 1/16
        pairs = {}
        for name, region in (("near", mask & ~far), ("far", mask & far)):
            p, n = z[region & (y == 1)], z[region & (y == 0)]
            if p.numel() and n.numel():
                pairs[name] = (p, n)
        if not pairs:
            self.counts["neither"] += 1
            self.empty += 1
            return bce
        size = len(pairs)
        self.counts["both" if size == 2 else next(iter(pairs))] += 1
        losses = []
        for p, n in pairs.values():
            pos = self.sample(p, 128 // size)
            neg = self.sample(n, 4096 // size)
            losses.append(F.softplus(neg[None, :] - pos[:, None]).mean())
        return bce + self.rank_weight * torch.stack(losses).mean()


class CombinedRankLoss(DistanceRankLoss):
    """Split a fixed coefficient equally between global and within-band ranking."""

    def __init__(self, seed):
        super().__init__(seed, rank_weight=.125)
        self.global_rank = RankLoss("pair", seed)

    def __call__(self, logits, y, x, weight):
        local = super().__call__(logits, y, x, weight)
        return local + .125 * self.global_rank(logits, y, x, weight)
