"""Inference modules for the two fixed vision checkpoints."""
from collections import OrderedDict
import torch
from torch import nn


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(width, 4 * width)), ("act", nn.GELU()),
            ("fc2", nn.Linear(4 * width, width))]))
        self.gamma = nn.Parameter(torch.ones(width))

    def forward(self, x):
        features = self.conv_dw(x).permute(0, 2, 3, 1)
        features = self.mlp(self.norm(features)).permute(0, 3, 1, 2)
        return features * self.gamma.reshape(1, -1, 1, 1) + x


class ConvNeXtTiny(nn.Module):
    channels = (96, 192, 384, 768)

    def __init__(self):
        super().__init__()
        self.stem_0 = nn.Conv2d(3, 96, 4, stride=4)
        self.stem_1 = ChannelNorm(96, eps=1e-6)
        for i, (width, depth) in enumerate(zip(self.channels, (3, 3, 9, 3))):
            down = nn.Identity() if i == 0 else nn.Sequential(
                ChannelNorm(width // 2, eps=1e-6), nn.Conv2d(width // 2, width, 2, stride=2))
            blocks = nn.Sequential(*(ConvNeXtBlock(width) for _ in range(depth)))
            self.add_module(f"stages_{i}", nn.Sequential(OrderedDict([("downsample", down), ("blocks", blocks)])))

    def forward(self, x):
        x = self.stem_1(self.stem_0(x))
        features = []
        for i in range(4):
            x = getattr(self, f"stages_{i}")(x)
            features.append(x)
        return features


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                        nn.BatchNorm2d(cout)) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + self.downsample(x))
