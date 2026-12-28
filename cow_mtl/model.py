"""Final detector integration. Checkpoint parameter names follow the paper model."""

from contextlib import contextmanager

import torch
from mmengine.structures import InstanceData
from mmdet.registry import MODELS
from projects.rotated_rtdetr.rotated_rtdetr import RotatedRTDETR

from .heads import QueryTasks


@MODELS.register_module()
class DairyCowMultiTask(QueryTasks, RotatedRTDETR):

    def __init__(self,
                 *args,
                 bcs_loss_weight=1.0,
                 reid_loss_weight=4.0,
                 reid_embed_dims=128,
                 reid_triplet_margin=0.3,
                 pcl_classes=5399,
                 pcl_temperature=0.07,
                 pcl_momentum=0.9,
                 pcl_mix_ratio=0.5,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.configure_tasks(
            self.embed_dims,
            reid_embed_dims,
            pcl_classes,
            pcl_temperature,
            pcl_momentum,
            pcl_mix_ratio,
            reid_triplet_margin,
            bcs_loss_weight,
            reid_loss_weight,
        )

    @contextmanager
    def _final_query_capture(self):
        captured = []

        def save(_module, _inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(out, torch.Tensor) or out.ndim != 3:
                raise RuntimeError('Unexpected final decoder layer output')
            captured.append(out)

        handle = self.decoder.layers[-1].register_forward_hook(save)
        try:
            yield captured
        finally:
            handle.remove()

    @contextmanager
    def _capture_head_outputs(self):
        # Capture the EXACT prediction tensors used by the official detection
        # loss/predict routine, avoiding assumptions about how DINO.forward_decoder
        # stores intermediate states in this custom O²-RT-DETR fork.
        outputs = []

        def save(_module, _inputs, output):
            if not isinstance(output, (tuple, list)) or len(output) != 2:
                raise RuntimeError('Unexpected bbox_head.forward return type')
            outputs.append(output)

        handle = self.bbox_head.register_forward_hook(save)
        try:
            yield outputs
        finally:
            handle.remove()

    def _matching_tensors(self, head_inputs, decoder_features, head_outputs):
        if len(decoder_features) != 1:
            raise RuntimeError(
                f'Expected one final decoder activation, got {len(decoder_features)}'
            )
        if len(head_outputs) != 1:
            raise RuntimeError(
                f'Expected one head.forward call, got {len(head_outputs)}')
        dn_meta = head_inputs.get('dn_meta')
        dn = int(
            dn_meta['num_denoising_queries']) if dn_meta is not None else 0
        raw = decoder_features[0]
        if raw.size(1) != dn + self.num_queries:
            raise RuntimeError(
                f'DN/matching feature length invalid: {tuple(raw.shape)} dn={dn}'
            )
        features = raw[:, dn:, :]  # excludes ALL denoising tokens
        cls_by_layer, bbox_by_layer = head_outputs[0]
        cls = cls_by_layer[-1][:, dn:, :]
        box = bbox_by_layer[-1][:, dn:, :]
        if cls.shape != (*features.shape[:2],
                         1) or box.shape != (*features.shape[:2], 5):
            raise RuntimeError(
                f'Mismatch: feat={tuple(features.shape)} cls={tuple(cls.shape)} '
                f'box={tuple(box.shape)}')
        if not (torch.isfinite(features).all() and torch.isfinite(cls).all()
                and torch.isfinite(box).all()):
            raise RuntimeError('Nonfinite feature or prediction for BCS')
        return features, cls, box

    @contextmanager
    def _r8_capture_previous(self):
        previous = []

        def capture(_mod, _in, out):
            q = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(q, torch.Tensor) or q.ndim != 3:
                raise RuntimeError(
                    'CQIE expected [B,Dn+Q,D] from previous decoder')
            previous.append(q)

        h = self.decoder.layers[-2].register_forward_hook(capture)
        try:
            yield previous
        finally:
            h.remove()

    def _r8_prev_normal(self, previous, final):
        if len(previous) != 1:
            raise RuntimeError(
                'CQIE expected exactly one penultimate decoder hook call')
        p = previous[0]
        if p.ndim != 3 or p.shape[0] != final.shape[0] or p.shape[
                2] != final.shape[2]:
            raise RuntimeError('CQIE previous/final query shape mismatch')
        dn = p.shape[1] - self.num_queries
        if dn < 0 or dn + self.num_queries != p.shape[1]:
            raise RuntimeError('CQIE invalid previous query dimensions')
        normal = p[:, dn:, :]
        if normal.shape != final.shape:
            raise RuntimeError(
                'CQIE normal queries fail layer alignment check')
        return normal

    def _match_cows(self, cls, box, samples):
        selected = []
        head = self.bbox_head
        for sample, scores, boxes in zip(samples, cls, box):
            gt = sample.gt_instances
            if not len(gt.labels):
                selected.append(
                    (scores.new_empty(0, dtype=torch.long), gt.labels))
                continue
            height, width = sample.metainfo['img_shape'][:2]
            scale = boxes.new_tensor(
                [width, height, width, height, head.angle_factor])
            with torch.no_grad():
                gt.bboxes.regularize_boxes(**head.angle_cfg)
                assignment = head.assigner.assign(
                    pred_instances=InstanceData(scores=scores.detach(),
                                                bboxes=boxes.detach() * scale),
                    gt_instances=gt,
                    img_meta=sample.metainfo,
                )
            query = torch.nonzero(assignment.gt_inds > 0,
                                  as_tuple=False).flatten()
            if query.numel() != len(gt.labels):
                raise RuntimeError(
                    'Cow assignment count differs from ground truth')
            selected.append((query, (assignment.gt_inds[query] - 1).long()))
        return selected

    def loss(self, batch_inputs, batch_data_samples):
        pyramid = self.extract_feat(batch_inputs)
        with self._r8_capture_previous(
        ) as previous, self._final_query_capture() as final:
            inputs = self.forward_transformer(pyramid, batch_data_samples)
        with self._capture_head_outputs() as outputs:
            losses = self.bbox_head.loss(**inputs,
                                         batch_data_samples=batch_data_samples)
        query, cls, box = self._matching_tensors(inputs, final, outputs)
        bcs, reid = self.query_predictions(
            query, self._r8_prev_normal(previous, query), pyramid[1])
        bcs_nodes, reid_nodes, bcs_targets, reid_targets = [], [], [], []
        for index, (chosen, targets) in enumerate(
                self._match_cows(cls, box, batch_data_samples)):
            gt = batch_data_samples[index].gt_instances
            bcs_nodes.append(bcs[index, chosen])
            reid_nodes.append(reid[index, chosen])
            bcs_targets.append(gt.bcs_labels[targets].to(device=bcs.device,
                                                         dtype=torch.long))
            reid_targets.append(gt.reid_ids[targets].to(device=reid.device,
                                                        dtype=torch.long))
        losses.update(
            self.matched_losses(
                torch.cat(bcs_nodes),
                torch.cat(reid_nodes),
                torch.cat(bcs_targets),
                torch.cat(reid_targets),
            ))
        return losses

    def predict(self, batch_inputs, batch_data_samples, rescale=True):
        pyramid = self.extract_feat(batch_inputs)
        with self._r8_capture_previous(
        ) as previous, self._final_query_capture() as final:
            inputs = self.forward_transformer(pyramid, batch_data_samples)
        with self._capture_head_outputs() as outputs:
            predictions = self.bbox_head.predict(
                **inputs,
                batch_data_samples=batch_data_samples,
                rescale=rescale,
            )
        query, cls, _ = self._matching_tensors(inputs, final, outputs)
        bcs, reid = self.query_predictions(
            query, self._r8_prev_normal(previous, query), pyramid[1])
        for i, detections in enumerate(predictions):
            scores, indices = cls[i].sigmoid().flatten().topk(
                len(detections.scores))
            if not torch.allclose(
                    scores, detections.scores, atol=1e-5, rtol=1e-5):
                raise RuntimeError(
                    'Final query order differs from detection order')
            detections.query_indices = indices
            detections.bcs_logits = bcs[i, indices]
            detections.bcs_labels = detections.bcs_logits.argmax(dim=-1)
            detections.bcs_values = detections.bcs_labels.float() * 0.25 + 2.75
            detections.reid_embeddings = reid[i, indices]
        return self.add_pred_to_datasample(batch_data_samples, predictions)
