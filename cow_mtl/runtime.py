"""Train, predict, and score the final O²-RT-DETR model."""

import copy
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .data import IdentityBatchSampler, load_split
from .evaluation import Prediction, evaluate
from .heads import BCS_VALUES


def register(upstream):
    root = Path(upstream).resolve()
    if not (root / 'projects/rotated_rtdetr/rotated_rtdetr').is_dir():
        raise ValueError('Point --upstream to the pinned O²-RT-DETR checkout')
    sys.path.insert(0, str(root))
    from ai4rs.utils import register_all_modules as register_ai4rs
    from mmdet.utils import register_all_modules as register_mmdet

    register_mmdet(init_default_scope=False)
    register_ai4rs(init_default_scope=True)
    from . import ema, model  # noqa: F401  registers classes in MMEngine


def state_dict(checkpoint, kind):
    key = 'ema_state_dict' if kind == 'ema' else 'state_dict'
    if key not in checkpoint:
        raise ValueError(f'Checkpoint is missing {key}')
    metadata = {'steps', 'n_averaged', 'num_updates', 'module.steps'
                } if kind == 'ema' else set()
    return {
        name.removeprefix('module.'): value
        for name, value in checkpoint[key].items() if name not in metadata
    }


def load_model(config, checkpoint, weights, device):
    from mmdet.registry import MODELS

    state = state_dict(
        torch.load(checkpoint, map_location='cpu', weights_only=False),
        weights)
    model_config = copy.deepcopy(config['model'])
    if 'pcl_bank.prototypes' in state:
        model_config['pcl_classes'] = len(state['pcl_bank.prototypes'])
    model = MODELS.build(model_config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class LimitedBatchSampler:
    """Shorten a synthetic run without changing the selected batches."""

    def __init__(self, batches, limit):
        self.batches, self.limit = batches, limit

    def __len__(self):
        return min(self.limit, len(self.batches))

    def __iter__(self):
        return islice(iter(self.batches), self.limit)

    def set_epoch(self, epoch):
        self.batches.set_epoch(epoch)


def train(args, config):
    from mmengine.dataset import pseudo_collate
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    from torch.utils.data import DataLoader

    from .kld import install_kld_valid_mask
    from .mmdet_data import CowDataset

    if any(Path(args.out).glob('*.pth')):
        raise ValueError(
            'Use a fresh output directory to preserve existing checkpoints')
    dataset = CowDataset(load_split(args.data, 'train'),
                         training=True,
                         size=args.size)
    batch_sampler = IdentityBatchSampler(dataset.rows,
                                         seed=config['randomness']['seed'])
    if args.max_batches:
        batch_sampler = LimitedBatchSampler(batch_sampler, args.max_batches)
    train_loader = DataLoader(dataset,
                              batch_sampler=batch_sampler,
                              collate_fn=pseudo_collate,
                              num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    config['model']['pcl_classes'] = len(dataset.identity_map)

    class SetEpoch(Hook):

        def before_train_epoch(self, runner):
            batch_sampler.set_epoch(runner.epoch)

    class PortableRunner(Runner):

        def _log_env(self, env_cfg):
            try:
                super()._log_env(env_cfg)
            except UnicodeDecodeError as error:
                # Some Windows compiler banners use a different encoding than the console.
                if sys.platform != 'win32':
                    raise
                self.logger.warning(
                    'MMEngine could not decode the environment report: %s',
                    error)

    validation = {}
    if (Path(args.data) / 'splits' / 'val.csv').is_file():
        from . import validation as validation_metric  # noqa: F401  registers the BCS evaluator

        val_dataset = CowDataset(load_split(args.data, 'val'), size=args.size)
        validation.update(
            val_dataloader=DataLoader(val_dataset,
                                      batch_size=8,
                                      collate_fn=pseudo_collate,
                                      num_workers=args.workers),
            val_cfg=dict(type='ValLoop'),
            val_evaluator=[
                dict(type='ai4rs.DOTAMetric', metric='mAP'),
                dict(type='mmdet.CowBCSMetric',
                     score_threshold=0.5,
                     iou_threshold=0.5)
            ],
        )
    if args.epochs != 24:
        config['param_scheduler'][1].update(T_max=args.epochs, end=args.epochs)
    iterations = len(train_loader) * args.epochs
    if args.max_batches or args.epochs != 24:
        if iterations <= 1:
            config['param_scheduler'] = config['param_scheduler'][1:]
        else:
            config['param_scheduler'][0]['end'] = min(100, iterations)
    config['default_hooks'].pop('visualization', None)
    config['default_hooks']['sampler_seed'] = None
    runner = PortableRunner(
        model=config['model'],
        work_dir=args.out,
        train_dataloader=train_loader,
        train_cfg=dict(type='EpochBasedTrainLoop',
                       max_epochs=args.epochs,
                       val_interval=1),
        optim_wrapper=config['optim_wrapper'],
        param_scheduler=config['param_scheduler'],
        default_scope='ai4rs',
        randomness=config['randomness'],
        default_hooks=config['default_hooks'],
        log_processor=config['log_processor'],
        load_from=args.init,
        custom_hooks=[
            SetEpoch(),
            dict(type='EMAHook',
                 ema_type='BankSyncedEMA',
                 momentum=0.0001,
                 priority=49,
                 update_buffers=True)
        ],
        **validation,
    )
    if args.init:
        initial = state_dict(
            torch.load(args.init, map_location='cpu', weights_only=False),
            'raw')
        model_state = runner.model.state_dict()
        missing = set(model_state) - set(initial)
        extra = set(initial) - set(model_state)
        if extra or any(not k.startswith(('r8_module.', 'pcl_bank.'))
                        for k in missing):
            raise ValueError(
                f'Unexpected initialization keys: missing={sorted(missing)}, extra={sorted(extra)}'
            )
    with install_kld_valid_mask() as events:
        runner.train()
    if events['calls'] == 0:
        raise RuntimeError(
            'The Gaussian KLD zero-weight guard was never exercised')


def make_predictor(model, size):
    from mmengine.dataset import pseudo_collate

    from .mmdet_data import pipeline

    prepare = pipeline(size)

    @torch.inference_mode()
    def predict(image):
        image = Path(image).resolve()
        sample = prepare(dict(img_id=image.stem, img_path=str(image)))
        pred = model.test_step(pseudo_collate([sample]))[0].pred_instances
        boxes = pred.bboxes.tensor if hasattr(pred.bboxes,
                                              'tensor') else pred.bboxes
        return Prediction(boxes.cpu().numpy(),
                          pred.scores.cpu().numpy(),
                          pred.bcs_labels.cpu().numpy(),
                          pred.reid_embeddings.cpu().numpy())

    return predict


def infer(args, predict):
    pred = predict(args.image)
    rows = [
        dict(obb=box.tolist(),
             score=float(score),
             bcs=BCS_VALUES[int(label)],
             embedding=feat.tolist()) for box, score, label, feat in zip(
                 pred.boxes, pred.scores, pred.bcs_labels, pred.embeddings)
        if score >= args.score
    ]
    if args.gallery_data:
        gallery = sorted(load_split(args.gallery_data, 'reid_gallery'),
                         key=lambda row: row.cow_id)
        if len({row.cow_id
                for row in gallery}) != len(gallery) or any(
                    not row.cow_id for row in gallery):
            raise ValueError(
                'The inference gallery needs one labeled cow image per identity'
            )
        gt, ious = gold_geometry(gallery, args.size)
        ids, vectors = [], []
        for item in gallery:
            sample = predict(item.image)
            index = sample.top()
            if index is not None and sample.scores[index] >= 0.5 and ious(
                    sample.boxes[index:index + 1], gt(item))[0] >= 0.5:
                ids.append(item.cow_id)
                vectors.append(sample.embeddings[index])
        if ids:
            vectors = np.asarray(vectors, dtype=np.float64)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        for row in rows:
            embedding = np.asarray(row['embedding'], dtype=np.float64)
            if ids and np.linalg.norm(embedding) > 0:
                similarities = vectors @ (embedding /
                                          np.linalg.norm(embedding))
                index = int(np.argmax(similarities))
                row.update(cow_id=ids[index],
                           similarity=float(similarities[index]))
            else:
                row.update(cow_id=None, similarity=None)
    write_json(args.out, dict(predictions=rows))


def gold_geometry(gold, size):
    from mmcv.ops import box_iou_rotated

    from .mmdet_data import CowDataset

    dataset = CowDataset(gold, size=size)
    indexes = {row.key: i for i, row in enumerate(gold)}

    def gt(row):
        boxes = dataset[indexes[
            row.key]]['data_samples'].gt_instances.bboxes.tensor
        return boxes.float().contiguous()

    def ious(boxes, target):
        if not len(boxes):
            return np.empty(0, dtype=np.float32)
        return box_iou_rotated(torch.tensor(boxes, dtype=torch.float32),
                               target).amax(dim=1).numpy()

    return gt, ious


def test_model(args, predict):
    gold = load_split(args.data, 'test_gold')
    gallery = load_split(args.data, 'reid_gallery')
    queries = load_split(args.data, 'reid_query')
    gt, ious = gold_geometry(gold, args.size)
    report = evaluate(gold, gallery, queries, lambda row: predict(row.image),
                      gt, ious)
    report.update(weights=args.weights, checkpoint=Path(args.checkpoint).name)
    write_json(args.out, report)


def write_json(path, report):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')
    print(dest)


def run(args):
    register(args.upstream)
    from mmengine.config import Config

    config = Config.fromfile(args.config)
    if args.command == 'train':
        train(args, config)
    else:
        model = load_model(config, args.checkpoint, args.weights, args.device)
        predict = make_predictor(model, args.size)
        if args.command == 'infer':
            infer(args, predict)
        else:
            test_model(args, predict)
