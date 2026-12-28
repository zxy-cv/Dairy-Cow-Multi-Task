"""Main Val BCS: strict end-to-end, top-1 OBB IoU >= threshold.

Missed detections count as incorrect in Acc/Macro-F1/±0.25/±0.50.
MAE is explicitly conditional on successful matching; coverage is reported.
"""
from __future__ import annotations
from collections.abc import Mapping
import torch
from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS


@METRICS.register_module()
class CowBCSMetric(BaseMetric):
    default_prefix = 'bcs'

    def __init__(self,
                 score_threshold=0.5,
                 iou_threshold=0.5,
                 collect_device='cpu',
                 prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)

    @staticmethod
    def _field(container, name):
        """Evaluator.process() converts DetDataSample/InstanceData to dict."""
        if isinstance(container, Mapping):
            return container[name]
        return getattr(container, name)

    @classmethod
    def _tensor(cls, boxes):
        # Normally MMEngine preserves tensor or BaseBoxes; tolerate a
        # serialized {'tensor': Tensor} representation as well.
        if isinstance(boxes, Mapping):
            boxes = boxes['tensor']
        elif hasattr(boxes, 'tensor'):
            boxes = boxes.tensor
        if not isinstance(boxes, torch.Tensor):
            raise TypeError(
                f'Expected Tensor/RotatedBoxes, got {type(boxes)!r}')
        return boxes

    @classmethod
    def _scale_xy(cls, sample):
        # BaseDataElement.to_dict() flattens metainfo into top-level keys.
        if isinstance(sample, Mapping):
            scale = sample.get('scale_factor')
            if scale is None and isinstance(sample.get('metainfo'), Mapping):
                scale = sample['metainfo'].get('scale_factor')
        else:
            scale = sample.metainfo.get('scale_factor')
        if scale is None:
            raise KeyError(
                'scale_factor missing from validation sample metainfo')
        if isinstance(scale, torch.Tensor):
            scale = scale.detach().cpu().tolist()
        if len(scale) not in (2, 4):
            raise ValueError(f'Unsupported scale_factor length: {scale!r}')
        sx, sy = float(scale[0]), float(scale[1])
        if not (0 < sx < float('inf') and 0 < sy < float('inf')):
            raise ValueError(f'Invalid scale_factor: {scale!r}')
        return sx, sy

    def process(self, data_batch, data_samples):
        """Supports both DetDataSample objects and MMEngine-converted dicts.

        Important: MMEngine Evaluator.process may call sample.to_dict() prior
        to BaseMetric.process. The nested gt/pred instances then become dicts,
        while scale_factor moves to the outer sample mapping.
        """
        from mmcv.ops import box_iou_rotated
        for sample in data_samples:
            gt = self._field(sample, 'gt_instances')
            pred = self._field(sample, 'pred_instances')
            gt_labels = self._field(gt, 'labels')
            try:
                gt_bcs = self._field(gt, 'bcs_labels')
            except (AttributeError, KeyError) as exc:
                raise RuntimeError(
                    'Validation gt_instances.bcs_labels missing') from exc
            pred_scores = self._field(pred, 'scores')
            if len(gt_labels) == 0:
                # Background false positive diagnostic; no BCS label.
                if len(gt_bcs) != 0:
                    raise RuntimeError('Background has nonempty BCS GT labels')
                fp = bool(pred_scores.numel()
                          and pred_scores.max() >= self.score_threshold)
                self.results.append(dict(background=True, bg_fp=fp))
                continue
            if len(gt_labels) != 1 or len(gt_bcs) != 1:
                raise RuntimeError(
                    'V1 Main Val protocol requires one cow GT per positive image'
                )
            target = int(gt_bcs.item())
            if target < 0 or target > 5:
                raise ValueError(f'Invalid GT BCS class: {target}')
            record = dict(background=False,
                          true=target,
                          pred=-1,
                          hit=False,
                          iou=0.0,
                          score=0.0)
            if pred_scores.numel() > 0:
                idx = int(pred_scores.argmax().item())
                confidence = float(pred_scores[idx].item())
                record['score'] = confidence
                if confidence >= self.score_threshold:
                    pb = self._tensor(self._field(
                        pred, 'bboxes'))[idx:idx + 1].clone().float()
                    gb = self._tensor(self._field(gt,
                                                  'bboxes')).clone().float()
                    if pb.ndim != 2 or gb.ndim != 2 or pb.shape[
                            -1] != 5 or gb.shape[-1] != 5:
                        raise RuntimeError(
                            'Invalid rotated box shape for IoU validation')
                    if not (torch.isfinite(pb).all()
                            and torch.isfinite(gb).all()):
                        raise RuntimeError(
                            'Nonfinite rotated box in validation')
                    # VALIDATION GEOMETRY CONTRACT (Smoke V1):
                    # Resize -> LoadAnnotations -> ConvertBoxType -> Pad -> Pack.
                    # Hence GT is loaded AFTER Resize and retains ORIGINAL pixels.
                    # bbox_head.predict(rescale=True) also emits ORIGINAL pixels.
                    # Do not multiply pb by scale_factor a second time.
                    gb = gb.to(pb.device)
                    iou = float(
                        box_iou_rotated(pb, gb, aligned=False).max().item())
                    record['iou'] = iou
                    if iou >= self.iou_threshold:
                        record['hit'] = True
                        pred_bcs = self._field(pred, 'bcs_labels')
                        record['pred'] = int(pred_bcs[idx].item())
                        if not 0 <= record['pred'] <= 5:
                            raise ValueError(
                                f'Predicted BCS class out of range: {record["pred"]}'
                            )
            self.results.append(record)

    def compute_metrics(self, results):
        cows = [r for r in results if not r['background']]
        bg = [r for r in results if r['background']]
        n = len(cows)
        if n == 0:
            return dict(Acc=0.0,
                        MacroF1=0.0,
                        MAE=float('nan'),
                        Acc_pm025=0.0,
                        Acc_pm050=0.0,
                        Coverage=0.0)
        hit = [r for r in cows if r['hit']]
        conf = [[0] * 7 for _ in range(6)]  # columns 0..5 + index6=miss
        for r in cows:
            conf[r['true']][r['pred'] if r['pred'] >= 0 else 6] += 1
        tp = sum(conf[k][k] for k in range(6))
        fs = []
        for k in range(6):
            tpk = conf[k][k]
            fn = sum(conf[k]) - tpk
            fp = sum(conf[j][k] for j in range(6) if j != k)
            fs.append(2 * tpk / max(2 * tpk + fn + fp, 1))
        accurate025 = sum(r['hit'] and abs(r['pred'] - r['true']) <= 1
                          for r in cows)
        accurate050 = sum(r['hit'] and abs(r['pred'] - r['true']) <= 2
                          for r in cows)
        correct_hit = sum(r['true'] == r['pred'] for r in hit)
        mae_hit = sum(abs(r['pred'] - r['true']) * .25
                      for r in hit) / len(hit) if hit else float('nan')
        ans = dict(Acc=tp / n,
                   MacroF1=sum(fs) / 6,
                   MAE=mae_hit,
                   Acc_pm025=accurate025 / n,
                   Acc_pm050=accurate050 / n,
                   Coverage=len(hit) / n,
                   MatchedCount=float(len(hit)),
                   GTCount=float(n),
                   ConditionalAcc=correct_hit / len(hit) if hit else 0.0,
                   BackgroundFP=float(sum(r['bg_fp'] for r in bg)),
                   BackgroundCount=float(len(bg)))
        for k in range(6):
            ans[f'F1_class_{2.75 + .25*k:.2f}'] = fs[k]
        # Persist confusion matrix in logs, not in scalar metric dict.
        print(
            '[BCS CONFUSION] rows=GT(2.75..4.00), cols=pred(2.75..4.00, MISS)')
        for i, row in enumerate(conf):
            print(f'[BCS CONFUSION] {2.75 + .25*i:.2f}: {row}')
        return ans
