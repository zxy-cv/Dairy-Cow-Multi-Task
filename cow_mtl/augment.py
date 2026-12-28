"""Paper photometric and box-safe geometric augmentation."""

import cv2
import numpy as np
import torch
from mmcv.transforms import BaseTransform


class Photometric(BaseTransform):

    def transform(self, results):
        if np.random.random() < 0.5:
            brightness = np.random.uniform(0.9, 1.1)
            contrast = np.random.uniform(0.95, 1.05)
            results['img'] = adjust_uint8(results['img'], brightness, contrast)
        return results


def adjust_uint8(img, brightness, contrast):
    if not isinstance(
            img, np.ndarray
    ) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('Expected HWC BGR uint8 image (no padded tensor)')
    if not (0.90 <= brightness <= 1.10 and 0.95 <= contrast <= 1.05):
        raise ValueError('Photometric strength out of approved range')
    # Same affine transfer to all three BGR channels; preserve spatial geometry.
    x = img.astype(np.float32)
    return np.clip(((x - 127.5) * contrast + 127.5) * brightness, 0,
                   255).astype(np.uint8)


def box_quad(rbox):
    """Create four corners from (cx, cy, w, h, theta radians)."""
    x, y, w, h, a = map(float, rbox)
    u = np.asarray([np.cos(a), np.sin(a)], dtype=np.float64) * (w / 2)
    v = np.asarray([-np.sin(a), np.cos(a)], dtype=np.float64) * (h / 2)
    c = np.asarray([x, y], dtype=np.float64)
    return np.stack([c - u - v, c + u - v, c + u + v, c - u + v])


def transformed_rboxes(old, mat):
    """Affine uniform-scale+rotation update of all RBoxes, no anisotropic distortion."""
    b = np.asarray(old, dtype=np.float64)
    if b.size == 0:
        return b.copy().reshape(0, 5)
    out = b.copy()
    centers = b[:, :2] @ mat[:, :2].T + mat[:, 2]
    out[:, :2] = centers
    scale = float(np.linalg.norm(mat[:, 0]))
    out[:, 2:4] *= scale
    directions = np.stack((np.cos(b[:, 4]), np.sin(b[:, 4])), axis=1)
    direction_new = directions @ mat[:, :2].T
    out[:, 4] = np.arctan2(direction_new[:, 1], direction_new[:, 0])
    return out


class CowR517SafeGeometryV1(BaseTransform):
    """Mild, bbox-safe random rotation and/or isotropic scale.

    Rejection leaves the image unchanged if a chosen transform would crop GT.
    For tail-conditional arms probabilities are derived from the frozen TRAIN
    manifest, never Val/Test labels; P4K4 sampling itself is unchanged.
    """

    def __init__(self,
                 rotate_deg=10.0,
                 scale_min=0.95,
                 scale_max=1.05,
                 prob=0.5,
                 tail_conditional=False,
                 p_tail=0.70,
                 p_middle=0.35,
                 bcs_by_path=None,
                 max_attempts=8,
                 margin_px=2):
        self.rotate_deg = float(rotate_deg)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.prob = float(prob)
        self.tail_conditional = bool(tail_conditional)
        self.p_tail = float(p_tail)
        self.p_middle = float(p_middle)
        self.max_attempts = int(max_attempts)
        self.margin_px = float(margin_px)
        if not (0 <= self.rotate_deg <= 30
                and 0.8 <= self.scale_min <= self.scale_max <= 1.2
                and 0 <= self.prob <= 1 and 0 <= self.p_tail <= 1
                and 0 <= self.p_middle <= 1 and self.max_attempts > 0):
            raise ValueError(
                'Geometry transform exceeds audited safe configuration bounds')
        self.by_stem = bcs_by_path
        self.audit_counts = {}
        if self.tail_conditional and self.by_stem is None:
            raise ValueError(
                "Tail-conditional geometry requires training BCS labels")

    def transform(self, results):
        img = results.get('img')
        boxes = results.get('gt_bboxes')
        if img is None or boxes is None or not hasattr(boxes, 'tensor'):
            raise RuntimeError(
                'Geometry MUST follow LoadAnnotations/ConvertBoxType/Resize')
        if img.ndim != 3 or img.shape[
                2] != 3 or boxes.tensor.ndim != 2 or boxes.tensor.shape[1] != 5:
            raise RuntimeError('Unexpected image or OBB shape')
        bcs = None
        if self.tail_conditional:
            stem = results['img_path']
            if stem not in self.by_stem:
                raise RuntimeError(
                    f'Missing TRAIN Cow-ID BCS association: {stem}')
            bcs = self.by_stem[stem]
            # Neutral handling for backgrounds; only genuine cow classes use tail probability.
            probability = self.p_tail if bcs in (2.75, 3.75,
                                                 4.00) else self.p_middle
        else:
            probability = self.prob
        category = str(bcs) if bcs is not None else (
            'background' if self.tail_conditional else 'all')
        stats = self.audit_counts.setdefault(category, {
            'seen': 0,
            'attempted': 0,
            'accepted': 0,
            'rejected_no_fit': 0
        })
        stats['seen'] += 1
        if float(np.random.random()) >= probability:
            return results
        stats['attempted'] += 1
        h, w = img.shape[:2]
        old = boxes.tensor.detach().cpu().numpy()
        if not np.isfinite(old).all() or np.any(old[:, 2:4] <= 0):
            raise RuntimeError('Invalid original OBB; refusing augmentation')
        chosen = None
        for _ in range(self.max_attempts):
            deg = float(np.random.uniform(
                -self.rotate_deg, self.rotate_deg)) if self.rotate_deg else 0.
            scale = float(
                np.random.uniform(self.scale_min, self.scale_max)
            ) if self.scale_min != self.scale_max else self.scale_min
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), deg,
                                          scale).astype(np.float64)
            new = transformed_rboxes(old, mat)
            if len(new):
                pts = np.concatenate([box_quad(row) for row in new], axis=0)
                if (pts[:, 0].min() < self.margin_px
                        or pts[:, 1].min() < self.margin_px
                        or pts[:, 0].max() >= w - self.margin_px
                        or pts[:, 1].max() >= h - self.margin_px):
                    continue
            chosen = (mat, new)
            break
        if chosen is None:
            # Strict shape protection takes priority over augmentation coverage.
            stats['rejected_no_fit'] += 1
            return results
        stats['accepted'] += 1
        mat, new = chosen
        warped = cv2.warpAffine(img,
                                mat, (w, h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(114, 114, 114))
        if warped.shape != img.shape:
            raise RuntimeError(
                'Geometry unexpectedly changed image canvas dimensions')
        boxes.tensor[:] = torch.as_tensor(new,
                                          dtype=boxes.tensor.dtype,
                                          device=boxes.tensor.device)
        # Preserve angle standardization used by the trained O2-RT-DETR rbox head.
        if len(new) and hasattr(boxes, 'regularize_boxes'):
            boxes.regularize_boxes(start_angle=0, width_longer=True)
        results['img'] = warped
        results['img_shape'] = warped.shape[:2]
        return results

    def __repr__(self):
        return (
            f'{self.__class__.__name__}(rotate_deg={self.rotate_deg}, '
            f'scale=({self.scale_min},{self.scale_max}), prob={self.prob}, '
            f'tail_conditional={self.tail_conditional})')
