"""Cross-layer query-guided identity enhancement."""

import torch
from torch import nn
from torch.nn import functional as F


class CrossLayerQueryEnhancement(nn.Module):
    """A task-private, spatially global attention route built from layer-2 queries.

    Cross-attention accesses P4 at bounded 10x10 resolution; no sigmoid gate,
    no full alternative OBB decoder, no new matching or task-local labels.
    """

    def __init__(self, dim=256, heads=4, spatial=10):
        super().__init__()
        self.spatial = int(spatial)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim,
                                          heads,
                                          dropout=0.0,
                                          batch_first=True)
        self.to_residual = nn.Linear(dim, dim)
        nn.init.zeros_(self.to_residual.weight)
        nn.init.zeros_(self.to_residual.bias)

    def forward(self, qfinal, qprev, p4):
        if qfinal.shape != qprev.shape or qfinal.ndim != 3 or p4.ndim != 4:
            raise RuntimeError(
                'CQIE expected aligned normal queries and BCHW P4')
        if p4.size(1) != qfinal.size(2):
            raise RuntimeError(
                'CQIE P4 channels must match decoder embed dimension')
        kv = F.adaptive_avg_pool2d(
            p4, (self.spatial, self.spatial)).flatten(2).transpose(1, 2)
        delta = self.attn(self.q_norm(qprev),
                          self.kv_norm(kv),
                          self.kv_norm(kv),
                          need_weights=False)[0]
        return qfinal + self.to_residual(delta)
