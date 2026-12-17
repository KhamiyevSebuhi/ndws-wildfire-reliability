"""Age-aware shared messages for historical patches with a paired date control."""
from itertools import permutations
import torch
from torch import nn
from torch.nn import functional as F
from .historical_graph import HistoricalGraph


class AgeGraph(HistoricalGraph):
    def __init__(self, shuffle=False):
        super().__init__()
        self.shuffle = shuffle
        self.age_logits = nn.Parameter(torch.zeros(4))
        # A consistent pseudo-random nonidentity day order for a given source mask.
        orders = list(permutations(range(4)))[1:]
        self.register_buffer("orders",torch.tensor(orders),persistent=False)

    def age_weights(self):
        # Lag 1 through 4. Mean one fixes the global gain at H2 scale.
        return 4*self.age_logits.softmax(0)

    def day_masks(self, inputs):
        days = inputs[:,2:6].flip(1)>0
        if self.shuffle:
            union = days.any(1).flatten(1)
            pos = torch.arange(1,union.size(1)+1,device=inputs.device)
            code = (union*((pos*48271+13).square()%1000003)).sum(1)
            order = self.orders[code%len(self.orders)]
            days = days.gather(1,order[:,:,None,None].expand_as(days))
        return days

    def patch_weights(self, inputs, active):
        lag = self.day_masks(inputs).long().argmax(1)
        weights = self.age_weights()[lag].unsqueeze(1)
        mass = F.avg_pool2d(active.float(),8)
        return (F.avg_pool2d(weights*active,8)/mass.clamp_min(1/64)).flatten(1)

    def weight_messages(self, msg, inputs, active, idx):
        weights = self.patch_weights(inputs,active)
        batch = torch.arange(len(inputs),device=inputs.device)[:,None,None]
        return msg*weights[batch,idx].unsqueeze(-1).to(msg.dtype)
