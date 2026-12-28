"""Exclude zero-weight rows before the upstream Gaussian KLD is evaluated."""

from contextlib import contextmanager

import torch


def check(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def install_kld_valid_mask():
    """Same positive-row KLD filter as verified Detection/BCS trainer.

    No nan_to_num, no positive-row loss changes; uses the original forward for
    all selected rows and identical avg_factor/reduction.
    """
    import torch
    from ai4rs.models.losses import GDLoss
    original = GDLoss.forward
    calls = dict(calls=0, dropped=0, positive_rows=0)

    def patched(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        loss_fn = getattr(self, 'loss', None)
        if getattr(loss_fn, '__name__', '') != 'kld_loss' or weight is None:
            return original(self,
                            pred,
                            target,
                            weight=weight,
                            avg_factor=avg_factor,
                            reduction_override=reduction_override,
                            **kwargs)
        check(
            torch.is_tensor(pred) and torch.is_tensor(target)
            and torch.is_tensor(weight), 'Invalid Gaussian KLD input')
        check(
            pred.ndim == 2 and pred.shape[-1] == 5
            and target.shape == pred.shape
            and weight.shape in (pred.shape, pred.shape[:1]),
            'Unexpected KLD tensor shapes')
        row_weight = weight.mean(-1) if weight.ndim == 2 else weight
        check(bool(torch.isfinite(row_weight).all().item()),
              'Nonfinite KLD row weights')
        check(bool((row_weight >= 0).all().item()), 'Negative KLD row weights')
        keep = row_weight > 0
        calls['calls'] += 1
        calls['dropped'] += int((~keep).sum().item())
        calls['positive_rows'] += int(keep.sum().item())
        if not bool(keep.any().item()):
            check(bool(torch.isfinite(pred).all().item()),
                  'All-zero-weight nonfinite KLD preds')
            return (
                pred *
                (weight.unsqueeze(-1) if weight.ndim == 1 else weight)).sum()
        out = original(self,
                       pred[keep],
                       target[keep],
                       weight=weight[keep],
                       avg_factor=avg_factor,
                       reduction_override=reduction_override,
                       **kwargs)
        check(bool(torch.isfinite(out).all().item()),
              'Nonfinite positive-weight Gaussian KLD')
        return out

    GDLoss.forward = patched
    print(
        '[KLD] installed; positive-weight rows unchanged, zero-weight rows excluded',
        flush=True)
    try:
        yield calls
    finally:
        GDLoss.forward = original
        print('[KLD] restored original; statistics=', calls, flush=True)
