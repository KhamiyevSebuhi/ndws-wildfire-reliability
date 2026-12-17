import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class BottleneckAttention(nn.Module):
    """Mix spatial context across the bottleneck grid with residual self-attention."""

    def __init__(self, channels, attention_channels=128, num_heads=4):
        super().__init__()
        self.project_in = nn.Conv2d(channels, attention_channels, kernel_size=1)
        self.spatial_context = nn.Conv2d(
            attention_channels, attention_channels, kernel_size=3,
            padding=1, groups=attention_channels,
        )
        self.norm = nn.LayerNorm(attention_channels)
        self.attention = nn.MultiheadAttention(attention_channels, num_heads, batch_first=True)
        self.project_out = nn.Conv2d(attention_channels, channels, kernel_size=1)

    def forward(self, x):
        features = self.project_in(x)
        features = features + self.spatial_context(features)
        tokens = self.norm(features.flatten(2).transpose(1, 2))
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        attended = attended.transpose(1, 2).reshape_as(features)
        return x + self.project_out(attended)


class MultiscaleContext(nn.Module):
    """Mix local and wider context without reducing the encoder resolution."""

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=dilation,
                dilation=dilation, groups=channels, bias=False,
            )
            for dilation in (1, 2, 3)
        )
        self.fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels * len(self.branches), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return x + self.fuse(context)


class FusionAttention(nn.Module):
    """Learn complementary spatial weights for the two encoder streams."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 1, kernel_size=1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, fire, weather):
        weight = self.gate(torch.cat((fire, weather), dim=1)).sigmoid()
        # At initialization both stream weights equal one, matching plain concatenation.
        return torch.cat((2 * weight * fire, 2 * (1 - weight) * weather), dim=1)


class UNET(nn.Module):
    """U-Net for NDWS that returns one raw logit per pixel by default."""

    def __init__(self, in_channels=12, out_channels=1, features=(32, 64, 128, 256),
                 *, bottleneck_attention=False, multiscale_context=False,
                 weather_indices=None, fusion_attention=False, auxiliary_count=False,
                 spatial_dropout=0.0):
        super(UNET, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.first_pool = None

        self.weather_indices = weather_indices
        if weather_indices is None:
            for feature in features:
                self.downs.append(DoubleConv(in_channels, feature))
                in_channels = feature
        else:
            self.fire_indices = tuple(i for i in range(in_channels) if i not in weather_indices)
            if not self.fire_indices or not weather_indices:
                raise ValueError("Both encoder streams must have at least one channel.")
            if any(width < 2 or width % 2 for width in features):
                raise ValueError("Dual-stream features must be positive even widths.")
            self.weather_downs = nn.ModuleList()
            fire_channels, weather_channels = len(self.fire_indices), len(weather_indices)
            for width in features:
                self.downs.append(DoubleConv(fire_channels, width // 2))
                self.weather_downs.append(DoubleConv(weather_channels, width // 2))
                fire_channels = weather_channels = width // 2

        # Bottleneck
        bottleneck_channels = features[-1] * 2
        self.bottleneck = DoubleConv(features[-1], bottleneck_channels)

        # Up part of UNET
        decoder_channels = bottleneck_channels
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(decoder_channels, feature, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feature * 2, feature))
            decoder_channels = feature

        # Final output layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        # Initialize optional blocks last so shared layers keep the baseline seed.
        self.bottleneck_attention = (
            BottleneckAttention(bottleneck_channels) if bottleneck_attention else nn.Identity()
        )
        self.context_level = max(len(features) - 2, 0) if multiscale_context else None
        self.encoder_context = (
            MultiscaleContext(features[self.context_level]) if multiscale_context else nn.Identity()
        )
        self.fusion_gates = (
            nn.ModuleList(FusionAttention(width) for width in features) if fusion_attention else None
        )
        self.count_head = nn.Linear(bottleneck_channels, 1) if auxiliary_count else None
        self.decoder_refinement = nn.Identity()
        self.high_resolution_skip_gate = None
        self.band_context = None
        if not 0 <= spatial_dropout < 1:
            raise ValueError("spatial_dropout must be in [0, 1)")
        self.spatial_dropout = nn.Dropout2d(spatial_dropout) if spatial_dropout else nn.Identity()

    def forward(self, x, *, return_count=False):
        skip_connections = []
        inputs = x

        if self.weather_indices is None:
            for level, down in enumerate(self.downs):
                x = down(x)
                if level == 3 and self.band_context is not None:
                    x = self.band_context(x, inputs)
                if level == self.context_level:
                    x = self.encoder_context(x)
                skip_connections.append(x)
                pool = self.first_pool if level == 0 and self.first_pool is not None else self.pool
                x = pool(x)
        else:
            fire, weather = x[:, self.fire_indices], x[:, self.weather_indices]
            for level, (fire_down, weather_down) in enumerate(zip(self.downs, self.weather_downs)):
                fire, weather = fire_down(fire), weather_down(weather)
                if self.fusion_gates is None:
                    fused = torch.cat((fire, weather), dim=1)
                else:
                    fused = self.fusion_gates[level](fire, weather)
                skip_connections.append(fused)
                fire, weather = self.pool(fire), self.pool(weather)
            x = self.pool(skip_connections[-1])

        # Regularize only deep features, preserving high-resolution local fire cues.
        skip_connections[-1] = self.spatial_dropout(skip_connections[-1])
        x = self.spatial_dropout(self.bottleneck_attention(self.bottleneck(x)))
        if return_count:
            if self.count_head is None:
                raise ValueError("return_count requires an auxiliary count head.")
            log_count = self.count_head(x.mean(dim=(-2, -1))).squeeze(-1)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            # Odd input sizes can lose a pixel during pooling.
            skip_size = skip_connection.shape[-2:]
            if x.shape[-2:] != skip_size:
                x = F.interpolate(
                    x,
                    size=skip_size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )

            if self.high_resolution_skip_gate is not None and idx == len(self.ups) - 2:
                skip_connection = self.high_resolution_skip_gate(skip_connection, x)
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        logits = self.final_conv(self.decoder_refinement(x))
        return (logits, log_count) if return_count else logits
