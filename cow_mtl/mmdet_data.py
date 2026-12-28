"""MMDetection input pipelines for the portable dataset."""

import torch
from mmengine.dataset import Compose

from .augment import CowR517SafeGeometryV1, Photometric
from .data import instances
from .heads import BCS_VALUES


def pipeline(size=640, *, labeled=False, training=False, rows=()):
    resize = dict(type='mmdet.Resize', scale=(size, size), keep_ratio=True)
    labels = [
        dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
        dict(type='ai4rs.ConvertBoxType',
             box_type_mapping=dict(gt_bboxes='rbox')),
    ]
    transforms = [dict(type='mmdet.LoadImageFromFile')]
    if training:
        bcs_by_path = {
            str(row.image):
            BCS_VALUES[row.bcs] if row.bcs is not None else None
            for row in rows
        }
        transforms += [
            *labels,
            resize,
            Photometric(),
            CowR517SafeGeometryV1(tail_conditional=True,
                                  p_tail=0.75,
                                  p_middle=0.25,
                                  bcs_by_path=bcs_by_path),
        ]
    else:
        transforms += [resize]
        if labeled:
            # Evaluation annotations stay in original image coordinates.
            transforms += labels
    transforms += [
        dict(type='mmdet.Pad',
             size=(size, size),
             pad_val=dict(img=(114, 114, 114))),
        dict(type='mmdet.PackDetInputs'),
    ]
    return Compose(transforms)


class CowDataset:
    metainfo = dict(classes=('cow', ), palette=[(0, 255, 0)])

    def __init__(self, rows, *, training=False, size=640):
        self.rows = rows
        ids = sorted({row.cow_id for row in rows if row.cow_id})
        self.identity_map = {cow: i for i, cow in enumerate(ids)}
        self.pipeline = pipeline(size,
                                 labeled=True,
                                 training=training,
                                 rows=rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        result = self.pipeline(
            dict(img_id=row.key,
                 img_path=str(row.image),
                 instances=instances(row)))
        sample = result['data_samples']
        gt = sample.gt_instances
        gt.bcs_labels = torch.tensor([] if row.bcs is None else [row.bcs],
                                     dtype=torch.long)
        gt.reid_ids = torch.tensor(
            [self.identity_map[row.cow_id]] if row.cow_id else [],
            dtype=torch.long,
        )
        sample.set_metainfo(
            dict(sample_type='cow' if row.cow_id else 'background'))
        return result
