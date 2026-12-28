"""Paper metrics for one-class OBB, BCS, and one-gallery ReID."""

from collections import Counter

import numpy as np

IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * k, 2) for k in range(10))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rotated_ap(detections, n_gt, *, iou_thresholds=IOU_THRESHOLDS):
    """detections: (image_index, det_index, score, gt_iou, has_gt).
    All detections are limited to per-image maxDets<=100 by caller. One class/GT.
    """
    require(n_gt > 0, 'No GT')
    import numpy as np
    values = sorted(detections, key=lambda d: (-d[2], d[0], d[1]))
    output = {}
    for threshold in iou_thresholds:
        hit = set()
        tps = []
        fps = []
        for img, j, score, iou, has_gt in values:
            if has_gt and iou >= threshold and img not in hit:
                tps.append(1)
                fps.append(0)
                hit.add(img)
            else:
                tps.append(0)
                fps.append(1)
        if not tps:
            output[threshold] = 0.0
            continue
        tp = np.cumsum(np.asarray(tps, dtype=np.float64))
        fp = np.cumsum(np.asarray(fps, dtype=np.float64))
        recall = tp / n_gt
        precision = tp / np.maximum(tp + fp, 1)
        # COCO interpolation; score ties ordered by unique image_index/det_index.
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        positions = np.searchsorted(recall,
                                    np.linspace(0, 1, 101),
                                    side='left')
        output[threshold] = float(
            sum(precision[p] if p < len(precision) else 0.
                for p in positions) / 101.)
    return dict(
        ap50=output[0.5],
        ap75=output[0.75],
        map50_95=sum(output.values()) / len(output),
        ap_per_iou={
            f'{k:.2f}': v
            for k, v in output.items()
        },
        gt_instances=n_gt,
        predictions=len(values),
        metric_definition=
        'one-class COCO-style AP101, rotated IoU, maxDets=100, IoU=0.50:0.95')


def retrieval_scores(query_records, gallery_records, *, expected_dim=128):
    """Returns conservative 1-positive/gallery metrics; missing Query/Gallery -> wrong.

    Records: {cow_id, embedding=[float...]} or embedding=None for failed extraction.
    'mAP' is mean reciprocal rank because there is only one relevant Gallery per ID.
    """
    import math
    import numpy as np
    gidx = {g['cow_id']: i for i, g in enumerate(gallery_records)}
    require(len(gidx) == len(gallery_records), 'Repeated gallery cow_id')
    g_valid, g_id = [], []
    for g in gallery_records:
        arr = g.get('embedding')
        if arr is None:
            continue
        x = np.asarray(arr, dtype=np.float64)
        require(x.shape == (expected_dim, ) and np.isfinite(x).all(),
                'Invalid gallery embedding')
        norm = np.linalg.norm(x)
        require(norm > 0.0, 'Zero gallery embedding')
        g_valid.append(x / norm)
        g_id.append(g['cow_id'])
    require(bool(g_valid), 'No detected gallery records')
    mat = np.stack(g_valid)
    totals = Counter()
    rows = []
    for q in query_records:
        cid = q['cow_id']
        require(cid in gidx, 'Query cow ID missing from gallery protocol')
        rank = None
        if q.get('embedding') is not None and cid in g_id:
            emb = np.asarray(q['embedding'], dtype=np.float64)
            require(emb.shape == (expected_dim, ) and np.isfinite(emb).all(),
                    'Invalid query embedding')
            norm = np.linalg.norm(emb)
            require(norm > 0, 'Zero query embedding')
            sims = mat @ (emb / norm)
            # tie-safe deterministic gallery sort, stable by cow_id
            order = sorted(range(len(g_id)), key=lambda i: (-sims[i], g_id[i]))
            rank = next((i + 1 for i, j in enumerate(order) if g_id[j] == cid),
                        None)
        elif q.get('embedding') is None:
            totals['failed_query'] += 1
        else:
            totals['failed_gallery_for_query'] += 1
        rows.append({
            'cow_id':
            cid,
            'query_source_path':
            q.get('source_path', ''),
            'retrieval_rank':
            rank or '',
            'hit1':
            int(rank == 1),
            'hit5':
            int(rank is not None and rank <= 5),
            'single_gallery_AP':
            1 / rank if rank is not None else 0.0,
            'query_score':
            q.get('top1_score', ''),
            'gallery_score':
            gallery_records[gidx[cid]].get('top1_score', '')
        })
    n = len(rows)
    require(n > 0, 'No queries for retrieval')
    return rows, dict(
        query_count=n,
        gallery_id_count=len(gallery_records),
        gallery_detected_count=len(g_id),
        query_failed_count=totals['failed_query'],
        gallery_failed_for_query_count=totals['failed_gallery_for_query'],
        rank1=sum(r['hit1'] for r in rows) / n,
        rank5=sum(r['hit5'] for r in rows) / n,
        single_positive_mAP=sum(r['single_gallery_AP'] for r in rows) / n)
