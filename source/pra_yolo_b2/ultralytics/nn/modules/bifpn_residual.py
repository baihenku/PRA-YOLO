"""One residual P3-P5 BiFPN cell; keeps the pretrained YOLO neck intact.

Fast normalized fusion/topology follows Google EfficientDet (Apache-2.0
reference); independent PyTorch adaptation within AGPL-3.0 YOLOv12.
The identity residual gates are our integration choice, not EfficientDet code.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.bifpn import BiFPNFusion, BiFPNSeparable


class ResidualBiFPN(nn.Module):
    def __init__(self, channels, hidden=128):
        super().__init__()
        if len(channels) != 3:
            raise ValueError('Expected P3/P4/P5')
        self.projections = nn.ModuleList(Conv(c, hidden, 1, act=False) for c in channels)
        self.fusions = nn.ModuleList(BiFPNFusion(n) for n in [2, 2, 3, 2])
        self.refine = nn.ModuleList(BiFPNSeparable(hidden) for _ in range(4))
        self.outputs = nn.ModuleList(Conv(hidden, c, 1, act=False) for c in channels)
        self.gates = nn.Parameter(torch.zeros(3))

    def forward(self, xs):
        p3, p4, p5 = [m(x) for m,x in zip(self.projections, xs)]
        up = lambda x,y: F.interpolate(x, size=y.shape[-2:], mode='nearest')
        down = lambda x: F.max_pool2d(x, 3, 2, 1)
        t4 = self.refine[0](self.fusions[0]([p4, up(p5, p4)]))
        o3 = self.refine[1](self.fusions[1]([p3, up(t4, p3)]))
        o4 = self.refine[2](self.fusions[2]([p4, t4, down(o3)]))
        o5 = self.refine[3](self.fusions[3]([p5, down(o4)]))
        # No bypass/early return: gates receive gradients even at exact identity.
        return [x + self.gates[i].to(x.dtype) * m(y)
                for i,(x,m,y) in enumerate(zip(xs, self.outputs, [o3,o4,o5]))]
