"""Prototype-assisted identity learning."""

import torch
from torch import nn
from torch.nn import functional as F


def batch_hard_cosine_triplet(embeddings: torch.Tensor,
                              identities: torch.Tensor,
                              margin: float = 0.2):
    """Normalized cosine distance; hardest within-batch positive and negative.

    Excludes self-pairs, and ignores anchors without at least one positive AND
    one negative. Returns a connected zero for a background/mixed-only batch.
    """
    if embeddings.ndim != 2 or identities.ndim != 1 or embeddings.size(
            0) != identities.numel():
        raise RuntimeError('Triplet expects embeddings=[N,D], identities=[N]')
    if margin < 0:
        raise ValueError('triplet margin must be nonnegative')
    n = int(identities.numel())
    if n == 0:
        return embeddings.sum() * 0.0, 0, 0
    if not bool(torch.isfinite(embeddings).all().item()):
        raise RuntimeError('Nonfinite ReID embeddings')
    if not bool((identities >= 0).all().item()):
        raise RuntimeError('Negative identity label in matched cow query')
    embedding_norm = F.normalize(embeddings, p=2, dim=-1, eps=1e-12)
    dists = 1.0 - embedding_norm @ embedding_norm.T
    same = identities.view(-1, 1).eq(identities.view(1, -1))
    diagonal = torch.eye(n, dtype=torch.bool, device=identities.device)
    pos_mask = same & ~diagonal
    neg_mask = ~same
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    valid_n = int(valid.sum().item())
    pos_pairs = int(pos_mask.sum().item() // 2)
    if valid_n == 0:
        return embeddings.sum() * 0.0, 0, pos_pairs
    hardest_pos = dists.masked_fill(~pos_mask,
                                    float('-inf')).max(1).values[valid]
    hardest_neg = dists.masked_fill(~neg_mask,
                                    float('inf')).min(1).values[valid]
    per_anchor = F.relu(hardest_pos - hardest_neg + margin)
    loss = per_anchor.mean()
    if not bool(torch.isfinite(loss).all().item()):
        raise RuntimeError('ReID Triplet loss became nonfinite')
    return loss, valid_n, pos_pairs


class TrainOnlyIdentityPrototypes(nn.Module):
    """Detached, Train-only class prototypes. One single-GPU process per arm."""

    def __init__(self,
                 classes: int = 5399,
                 dim: int = 128,
                 temperature: float = 0.07,
                 momentum: float = 0.9):
        super().__init__()
        if classes < 2 or dim < 2 or not (0 < temperature <=
                                          1) or not (0 <= momentum < 1):
            raise ValueError('Invalid train-only prototype settings')
        self.classes = int(classes)
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.momentum = float(momentum)
        self.register_buffer('prototypes',
                             torch.zeros(classes, dim, dtype=torch.float32))
        self.register_buffer('valid', torch.zeros(classes, dtype=torch.bool))
        self.register_buffer('visits', torch.zeros(classes, dtype=torch.long))

    def forward(self,
                embeddings: torch.Tensor,
                labels: torch.Tensor,
                *,
                pk_batch: bool = True) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[
                -1] != self.dim or labels.ndim != 1 or labels.numel() != len(
                    embeddings):
            raise ValueError('Embedding/Train ID shape mismatch')
        if not pk_batch or len(labels) == 0:
            return embeddings.sum() * 0.0
        if labels.dtype != torch.long:
            raise TypeError('Train identity labels must be torch.long')
        if not bool(((labels >= 0) & (labels < self.classes)).all().item()):
            raise RuntimeError(
                'Prototype label is not a valid Train-only identity')
        if not bool(torch.isfinite(embeddings).all().item()):
            raise RuntimeError('Nonfinite ReID embedding')
        feats = F.normalize(embeddings.float(), dim=-1, eps=1e-12)
        # Bootstrap unseen identities with the current PK identity mean.
        # This is recorded as ONLINE_BOOTSTRAP rather than hidden offline prefill.
        # The updates are state transitions, never gradient-optimized parameters.
        unique = torch.unique(labels, sorted=True)
        detached_means = []
        with torch.no_grad():
            for uid in unique:
                val = F.normalize(feats.detach()[labels == uid].mean(0),
                                  dim=0,
                                  eps=1e-12)
                detached_means.append(val)
                if not bool(self.valid[uid].item()):
                    self.prototypes[uid] = val
                    self.valid[uid] = True
            active = torch.nonzero(self.valid, as_tuple=False).flatten()
            if active.numel() < 2:
                return embeddings.sum() * 0.0
            # Snapshots avoid autograd in-place version errors when memory updates
            # after logits are formed. Prototypes remain gradient-free.
            centers = F.normalize(self.prototypes[active].clone(),
                                  dim=-1,
                                  eps=1e-12)
        mapped = torch.searchsorted(active, labels)
        if not bool((active[mapped] == labels).all().item()):
            raise RuntimeError('Prototype mapping mismatch')
        logits = (feats @ centers.T) / self.temperature
        loss = F.cross_entropy(logits, mapped)
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError('Nonfinite PCL loss')
        with torch.no_grad():
            for uid, mean in zip(unique, detached_means):
                # Momentum for a single class update per PK batch; repeated
                # near-duplicate frames do not receive repeated EMA updates.
                new = self.momentum * self.prototypes[uid] + (
                    1 - self.momentum) * mean
                self.prototypes[uid] = F.normalize(new, dim=0, eps=1e-12)
                self.visits[uid] += 1
        return loss
