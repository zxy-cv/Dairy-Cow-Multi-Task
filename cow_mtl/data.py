"""Portable manifests and the temporal P4K4 sampler."""

import csv
import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .heads import BCS_VALUES


@dataclass(frozen=True)
class Record:
    key: str
    image: Path
    label: Path | None
    cow_id: str
    bcs: int | None
    sequence: str
    frame: int | None
    query_number: int | None = None
    frame_name: str = ''


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def data_file(root, value):
    path = (root / value).resolve()
    if not value or Path(value).is_absolute(
    ) or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(
            f'Expected an existing relative dataset file: {value}')
    return path


def load_split(data_dir, split):
    root = Path(data_dir).resolve()
    manifest = read_csv(root / 'annotations' / 'manifest.csv')
    by_key = {row['sample_key']: row for row in manifest}
    if len(by_key) != len(manifest) or '' in by_key:
        raise ValueError('Manifest sample keys must be unique and nonempty')
    result = []
    split_path = root / 'splits' / f'{split}.csv'
    if split == 'test_gold' and not split_path.exists():
        legacy_path = split_path.with_name('eval_gold.csv')
        if legacy_path.is_file():
            split_path = legacy_path
    for item in read_csv(split_path):
        key = item['sample_key']
        row = by_key[key]
        cow, score = row['cow_id'], row['bcs_score']
        if row['label_path'] and bool(cow) != bool(score):
            raise ValueError(
                f'{key}: labeled cows require an ID and a BCS score')
        if split == 'reid_query' and (not cow or not item.get('query_number')):
            raise ValueError(
                f'{key}: ReID queries need a cow ID and query number')
        result.append(
            Record(
                key,
                data_file(root, row['image_path']),
                data_file(root, row['label_path'])
                if row['label_path'] else None,
                cow,
                BCS_VALUES.index(float(score)) if score else None,
                row['sequence_id'],
                int(row['frame_index']) if row['frame_index'] else None,
                int(item['query_number'])
                if item.get('query_number') else None,
                row.get('source_frame_name', ''),
            ))
    if not result or len({row.key for row in result}) != len(result):
        raise ValueError(
            f'{split} must have unique samples and cannot be empty')
    if split != 'reid_query' and any(row.label is None for row in result):
        raise ValueError(
            f'{split} needs a label file for each image, including empty background files'
        )
    return result


def instances(row):
    if row.label is None:
        return []
    lines = [
        line.split()
        for line in row.label.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(lines) != int(bool(row.cow_id)):
        raise ValueError(
            f'{row.key}: expected one cow box or an empty background label')
    if not lines:
        return []
    tokens = lines[0]
    if len(tokens) != 10 or tokens[8] != 'cow' or not 0 <= int(
            tokens[9]) <= 100:
        raise ValueError(f'{row.key}: expected a valid DOTA cow annotation')
    coords = [float(value) for value in tokens[:8]]
    if not all(math.isfinite(value) for value in coords):
        raise ValueError(f'{row.key}: nonfinite box')
    return [dict(bbox=coords, bbox_label=0, ignore_flag=0)]


class IdentityBatchSampler:
    """Four temporal quartiles per cow, four shuffled rounds per epoch."""

    def __init__(self, records, seed=2026):
        self.records = records
        self.cows = defaultdict(list)
        self.background = []
        for i, row in enumerate(records):
            if row.cow_id:
                self.cows[row.cow_id].append(i)
            else:
                self.background.append(i)
        if len(self.cows) < 4 or self.background and len(
                self.cows) < 16 - (len(self.background) % 4 or 4):
            raise ValueError(
                'Need four cows for PK and one distinct cow per mixed-batch cow slot'
            )
        for indices in self.cows.values():
            if len(indices) < 4:
                raise ValueError(
                    'Each training cow needs at least four images')
            indices.sort(key=self.frame_key)
        self.seed = seed
        self.epoch = 0

    def frame_key(self, i):
        row = self.records[i]
        return row.sequence, row.frame is None, row.frame or 0, row.frame_name or row.image.name, row.image.name

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return 4 * math.ceil(len(self.cows) / 4) + math.ceil(
            len(self.background) / 4)

    def sample_four(self, cow, turn):
        indices = self.cows[cow]
        digest = hashlib.sha256(
            f'{self.seed}:{self.epoch}:{cow}'.encode()).hexdigest()
        offset = int(digest[:12], 16)
        bins = [
            indices[len(indices) * q // 4:len(indices) * (q + 1) // 4]
            for q in range(4)
        ]
        return [group[(turn + offset) % len(group)] for group in bins]

    def __iter__(self):
        rng = random.Random(self.seed + 100003 * self.epoch)
        ids = sorted(self.cows)
        pk = []
        for turn in range(4):
            shuffled = ids.copy()
            rng.shuffle(shuffled)
            for start in range(0, len(shuffled), 4):
                chosen = shuffled[start:start + 4]
                if len(chosen) < 4:
                    chosen += rng.sample(
                        [cow for cow in shuffled if cow not in chosen],
                        4 - len(chosen))
                groups = [self.sample_four(cow, turn) for cow in chosen]
                pk.append([group[i] for i in range(4) for group in groups])
        background = self.background.copy()
        rng.shuffle(background)
        mixed = []
        for start in range(0, len(background), 4):
            negative = background[start:start + 4]
            cow_ids = rng.sample(ids, 16 - len(negative))
            batch = [rng.choice(self.cows[cow]) for cow in cow_ids] + negative
            rng.shuffle(batch)
            mixed.append(batch)
        previous = 0
        for i, batch in enumerate(pk, 1):
            yield batch
            end = i * len(mixed) // len(pk)
            yield from mixed[previous:end]
            previous = end
