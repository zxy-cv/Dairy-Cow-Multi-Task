"""Generate small RGB scenes and label files without using any research data."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('annotations', 'splits', 'images/train', 'images/val',
                   'images/test_gold', 'images/reid_query', 'labels/train',
                   'labels/val', 'labels/test_gold'):
        (root / folder).mkdir(parents=True)
    manifest = []
    splits = {
        key: []
        for key in ('train', 'val', 'test_gold', 'reid_gallery', 'reid_query')
    }

    def add(split, cow, frame, bcs='', query=''):
        key = f'{split}_{cow or "bg"}_{frame:02d}'
        image_path = f'images/{split}/{key}.png'
        label_path = f'labels/{split}/{key}.txt' if split != 'reid_query' else ''
        image = Image.new('RGB', (100, 88), (35, 57, 65))
        draw = ImageDraw.Draw(image)
        x, y = 18 + frame % 5, 20 + frame % 3
        width, height = 57, 41
        if cow:
            color_seed = int(cow[-2:])
            color = (60 + 31 * color_seed % 180, 55 + 59 * color_seed % 172,
                     100 + 47 * color_seed % 130)
            draw.rectangle((x, y, x + width, y + height), fill=color)
            draw.ellipse((x + 4, y + 6, x + 24, y + 30), fill=(245, 237, 206))
        image.save(root / image_path)
        if label_path:
            polygon = f'{x} {y} {x+width} {y} {x+width} {y+height} {x} {y+height} cow 0\n'
            (root / label_path).write_text(polygon if cow else '',
                                           encoding='utf-8')
        manifest.append(
            dict(sample_key=key,
                 image_path=image_path,
                 label_path=label_path,
                 cow_id=cow,
                 bcs_score=bcs,
                 sequence_id=cow,
                 frame_index=frame))
        splits[split].append(
            dict(sample_key=key, **({
                'query_number': query
            } if query else {})))
        return key

    for index in range(1, 13):
        for frame in range(4):
            add('train', f'toy_train_{index:02d}', frame,
                f'{2.75 + 0.25 * (index % 6):.2f}')
    for frame in range(4):
        add('train', '', frame)
    add('val', 'toy_val_16', 0, '3.25')
    add('val', '', 0)
    for index in range(1, 4):
        cow = f'toy_test_{index + 12:02d}'
        gold_key = add('test_gold', cow, 0, f'{3 + 0.25 * (index - 1):.2f}')
        splits['reid_gallery'].append(dict(sample_key=gold_key))
        for query in range(1, 4):
            add('reid_query', cow, query, query=query)
    add('test_gold', '', 0)

    write_csv(root / 'annotations/manifest.csv', list(manifest[0]), manifest)
    for split, rows in splits.items():
        fields = ('sample_key', 'query_number') if split == 'reid_query' else (
            'sample_key', )
        write_csv(root / 'splits' / f'{split}.csv', fields, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    generate(parser.parse_args().out)
