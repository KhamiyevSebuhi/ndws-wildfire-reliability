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


class UNET(nn.Module):
    """U-Net for NDWS that returns one raw logit per pixel by default."""

    def __init__(self, in_channels=12, out_channels=1, features=(32, 64, 128, 256),
                 *, bottleneck_attention=False):
        super(UNET, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Down part of UNET
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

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
        # Initialize the optional block last so shared layers keep the baseline seed.
        self.bottleneck_attention = (
            BottleneckAttention(bottleneck_channels) if bottleneck_attention else nn.Identity()
        )

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck_attention(self.bottleneck(x))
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

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)
