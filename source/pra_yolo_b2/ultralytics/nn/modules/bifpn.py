"""Three-level PyTorch adaptation of EfficientDet BiFPN.

Topology and fast normalized fusion reference:
https://github.com/google/automl/blob/master/efficientdet/efficientdet_arch.py
https://github.com/google/automl/blob/master/efficientdet/tf2/fpn_configs.py
Google source is Apache-2.0; this independently written integration is used
with the AGPL-3.0 YOLOv12 repository. See BiFPN实现说明.md for differences.
"""
import torch
from torch import nn
from torch.nn import functional as F


class BiFPNFusion(nn.Module):
    def __init__(self, inputs, weighted=True, eps=1e-4):
        super().__init__()
        self.inputs, self.eps = inputs, eps
        self.weight = nn.Parameter(torch.ones(inputs)) if weighted else None

    def forward(self, xs):
        if len(xs) != self.inputs:
            raise ValueError('Unexpected BiFPN edge count')
        if self.weight is None:
            return sum(xs)
        # Normalize in float32, including under AMP, then cast to feature dtype.
        w = F.relu(self.weight.float())
        w = (w / (w.sum() + self.eps)).to(xs[0].dtype)
        return sum(x * w[i] for i, x in enumerate(xs))


class BiFPNSeparable(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # EfficientDet's activation -> separable conv -> BN ordering.
        self.act = nn.SiLU()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1,
                                   groups=channels, bias=False)
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=True)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(self.pointwise(self.depthwise(self.act(x))))
