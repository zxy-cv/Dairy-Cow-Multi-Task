"""EMA that copies training-bank buffers without averaging them."""

import torch
from mmengine.registry import MODELS
from mmdet.models.layers.ema import ExpMomentumEMA


@MODELS.register_module()
class BankSyncedEMA(ExpMomentumEMA):
    """Use the original G8 EMA update, then copy the 3 PCL Bank buffers exactly."""

    BANK_BUFFERS = ('prototypes', 'valid', 'visits')

    @torch.no_grad()
    def update_parameters(self, model):
        if not self.update_buffers:
            raise RuntimeError('G8 update_buffers=True must remain enabled')
        src_bank = getattr(model, 'pcl_bank', None)
        dst_bank = getattr(self.module, 'pcl_bank', None)
        if src_bank is None or dst_bank is None:
            raise RuntimeError('raw/EMA pcl_bank missing')
        for name in self.BANK_BUFFERS:
            s, d = getattr(src_bank, name, None), getattr(dst_bank, name, None)
            if not isinstance(s, torch.Tensor) or not isinstance(
                    d, torch.Tensor):
                raise RuntimeError('pcl_bank.' + name + ' is missing')
            if s.shape != d.shape or s.dtype != d.dtype or s.device != d.device:
                raise RuntimeError('pcl_bank.' + name +
                                   ' buffer contract mismatch')
        # Do not alter original EMA dynamics for backbone/decoder/heads/BN.
        super().update_parameters(model)
        for name in self.BANK_BUFFERS:
            getattr(dst_bank, name).copy_(getattr(src_bank, name))

    @torch.no_grad()
    def assert_bank_synced(self, model):
        for name in self.BANK_BUFFERS:
            s = getattr(model.pcl_bank, name)
            d = getattr(self.module.pcl_bank, name)
            if not torch.equal(s, d):
                raise RuntimeError('EMA PCL Bank out of sync at ' + name)
        return True
