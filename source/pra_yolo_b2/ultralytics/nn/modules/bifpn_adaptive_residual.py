"""R3 candidate: R2 structure with ONLY fusion edge weight generation changed."""
from torch import nn
from ultralytics.nn.modules.bifpn_residual import ResidualBiFPN
from ultralytics.nn.modules.bifpn_adaptive import InputAdaptiveFusion


class AdaptiveResidualBiFPN(ResidualBiFPN):
    def __init__(self, channels, hidden=128, bottleneck=16):
        super().__init__(channels, hidden)
        self.fusions = nn.ModuleList(InputAdaptiveFusion(n, hidden, bottleneck)
                                     for n in [2, 2, 3, 2])

    def set_adaptive_enabled(self, enabled):
        for fusion in self.fusions:
            fusion.adaptive_enabled = bool(enabled)
