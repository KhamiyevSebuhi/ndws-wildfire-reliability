"""H7: a learned backward sampling field alongside the direct segmentation logit."""
import torch
from torch import nn
from torch.nn import functional as F

from .unet import UNET


def transport(fields, offsets):
    """Sample source at destination + (dx, dy) in pixels, with zero outside the tile."""
    h, w = fields.shape[-2:]
    with torch.autocast(device_type=fields.device.type, enabled=False):
        y, x = torch.meshgrid(torch.arange(h, device=fields.device, dtype=torch.float32),
                              torch.arange(w, device=fields.device, dtype=torch.float32), indexing="ij")
        gx = (x + .5 + offsets[:, 0].float()) * (2/w) - 1
        gy = (y + .5 + offsets[:, 1].float()) * (2/h) - 1
        return F.grid_sample(fields.float(), torch.stack((gx, gy), -1),
                             mode="bilinear", padding_mode="zeros", align_corners=False)


class MotionUNet(UNET):
    def __init__(self, mode="motion"):
        super().__init__(in_channels=10, features=(16, 32, 64))
        if mode not in ("motion", "static"):
            raise ValueError(mode)
        self.mode = mode
        self.direct = self.final_conv
        self.final_conv = nn.Identity()
        self.offset = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 2, 1))
        self.fusion = nn.Sequential(nn.Conv2d(21, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x, *, disable_warp=False):
        features = super().forward(x)
        direct = self.direct(features)
        shift = self.offset(features).float().tanh()
        # Smooth context gives gradients even when the exact source mask is sparse.
        fields = torch.cat((x[:, :2], F.avg_pool2d(x[:, :1], 5, 1, 2)), 1)
        if self.mode == "motion" and not disable_warp:
            fields = transport(fields, 12 * shift)
        # The static control retains both learned channels and all parameters.
        extra = self.fusion(torch.cat((features, shift, fields), 1))
        return direct + extra
