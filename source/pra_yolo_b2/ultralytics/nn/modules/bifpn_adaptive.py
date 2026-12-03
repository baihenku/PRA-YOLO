"""Staged input-conditioned BiFPN fusion, independently implemented.

References: EfficientDet fast normalized fusion; Dynamic Convolution (CVPR
2020) input-conditioned attention; CBAM pooled descriptors (ECCV 2018).
This is a candidate integration, not a novelty claim or a reproduced paper.
"""
import torch
from torch import nn
from torch.nn import functional as F


class InputAdaptiveFusion(nn.Module):
    """One scalar per incoming edge AND per image, with a learned static prior.

    w(b,i) = ReLU(prior_i) * exp(tanh(MLP(descriptor_b)_i))
             / (sum_j ReLU(prior_j)*exp(tanh(logit_bj)) + eps)

    The zero-initialized output layer makes the initial fusion exactly the
    existing static fast-normalized fusion. A switch supports future matched
    ablations; nothing in this module schedules or starts training.
    """
    def __init__(self, inputs, channels, bottleneck=16, eps=1e-4):
        super().__init__()
        if inputs < 2 or channels < 1 or bottleneck < 1:
            raise ValueError('Invalid fusion dimensions')
        self.inputs, self.channels, self.eps = inputs, channels, eps
        self.weight = nn.Parameter(torch.ones(inputs))
        self.fc1 = nn.Linear(2 * inputs * channels, bottleneck)
        self.fc2 = nn.Linear(bottleneck, inputs)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.adaptive_enabled = True

    def compute_weights(self, xs):
        if len(xs) != self.inputs:
            raise ValueError('Unexpected number of feature edges')
        shape = xs[0].shape
        if len(shape) != 4 or shape[1] != self.channels or any(x.shape != shape for x in xs):
            raise ValueError('Edges must have equal BCHW shapes and configured channels')
        prior = F.relu(self.weight.float()).unsqueeze(0).expand(shape[0], -1)
        if self.adaptive_enabled:
            # Pool in FP32 so large/sparse activations do not overflow FP16 sums.
            descriptors = []
            for x in xs:
                xf = x.float()
                descriptors.extend([xf.mean(dim=(-2, -1)), xf.amax(dim=(-2, -1))])
            descriptor = torch.cat(descriptors, dim=1)
            descriptor = F.layer_norm(descriptor, (descriptor.shape[-1],))
            # Respect model.half()/AMP while keeping normalization below FP32.
            hidden = F.silu(self.fc1(descriptor.to(self.fc1.weight.dtype)))
            logits = self.fc2(hidden).float()
            prior = prior * torch.exp(torch.tanh(logits))
        return prior / (prior.sum(dim=1, keepdim=True) + self.eps)

    def forward(self, xs):
        weights = self.compute_weights(xs).to(xs[0].dtype)
        return sum(x * weights[:, i, None, None, None] for i, x in enumerate(xs))
