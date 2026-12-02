"""CARSBench baseline: compact multi-scale 1D encoder-decoder with skip connections.

This is a CARSBench U-Net-like implementation, NOT a reproduction of
published VECTOR weights or a claim to replicate VECTOR architecture.
Input and output shape: [N, 1, 1024] in established normalized units.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.layers(x)


class CARSBenchUNet1D(nn.Module):
    def __init__(self, base_channels=8):
        super().__init__()
        c = base_channels
        assert c > 0 and c % 4 == 0
        self.enc1 = ConvBlock1D(1, c)
        self.down1 = nn.Conv1d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock1D(c * 2, c * 2)
        self.down2 = nn.Conv1d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)
        self.bottleneck = ConvBlock1D(c * 4, c * 4)
        self.dec2 = ConvBlock1D(c * 4 + c * 2, c * 2)
        self.dec1 = ConvBlock1D(c * 2 + c, c)
        self.project = nn.Conv1d(c, 1, kernel_size=1)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != 1024:
            raise ValueError("Expected input shape (batch, 1, 1024)")
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        up2 = F.interpolate(b, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, e2], dim=1))
        up1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([up1, e1], dim=1))
        return self.project(d1)
