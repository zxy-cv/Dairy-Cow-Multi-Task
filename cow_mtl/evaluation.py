"""Apply the paper evaluation protocol to model predictions."""

from dataclasses import dataclass

import numpy as np

from .metrics import retrieval_scores, rotated_ap


@dataclass
class Prediction:
    boxes: np.ndarray
    scores: np.ndarray
    bcs_labels: np.ndarray
    embeddings: np.ndarray

    def top(self):
        return int(np.argmax(self.scores)) if len(self.scores) else None


def bcs_metrics(records):
    """A failed detection contributes a false negative and is excluded from MAE."""
    counts = np.zeros((6, 7), dtype=int)
    for true, predicted in records:
        counts[true, predicted if predicted is not None else 6] += 1
    predicted = counts[:, :6]
    tp = np.diag(predicted)
    errors = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :])
    return dict(
        Acc=float(tp.sum() / len(records)),
        MacroF1=float(
            np.mean(2 * tp / np.maximum(counts.sum(1) + predicted.sum(0), 1))),
        MAE=float(np.sum(errors * predicted) * 0.25 /
                  predicted.sum()) if predicted.sum() else None,
        Acc_pm025=float(predicted[errors <= 1].sum() / len(records)),
        Acc_pm050=float(predicted[errors <= 2].sum() / len(records)),
        matched=int(predicted.sum()),
        total=len(records),
        confusion=counts.tolist(),
    )


def evaluate(gold_rows, gallery_rows, query_rows, predict, ground_truth, ious):
    """Run inference once per image and retain failed retrievals in the denominator."""
    cows = {row.key: row for row in gold_rows if row.cow_id}
    known_ids = {row.cow_id for row in cows.values()}
    if len(known_ids) != len(cows) or not known_ids:
        raise ValueError('Expected one Gold cow image per identity')
    if {row.key for row in gallery_rows} != set(cows):
        raise ValueError('The ReID gallery must reuse the Gold cow images')
    slots = {(row.cow_id, row.query_number) for row in query_rows}
    if len(slots) != len(query_rows) or slots != {(cow, n)
                                                  for cow in known_ids
                                                  for n in (1, 2, 3)}:
        raise ValueError('Expected exactly Q1, Q2, and Q3 per Gold cow')

    detections, scored_bcs, gallery, queries = [], [], [], []
    for i, row in enumerate(gold_rows):
        pred = predict(row)
        overlaps = ious(pred.boxes,
                        ground_truth(row)) if row.cow_id else np.zeros(
                            len(pred.scores))
        detections.extend(
            (i, j, float(score), float(overlaps[j]), bool(row.cow_id))
            for j, score in enumerate(pred.scores[:100]))
        if not row.cow_id:
            continue
        j = pred.top()
        hit = j is not None and pred.scores[j] >= 0.5 and overlaps[j] >= 0.5
        bcs = int(pred.bcs_labels[j]) if hit else None
        scored_bcs.append((row.bcs, bcs))
        gallery.append(
            dict(cow_id=row.cow_id,
                 embedding=pred.embeddings[j] if hit else None))
    for row in query_rows:
        pred = predict(row)
        j = pred.top()
        hit = j is not None and pred.scores[j] >= 0.5
        queries.append(
            dict(cow_id=row.cow_id,
                 embedding=pred.embeddings[j] if hit else None))
    if any(row['embedding'] is not None for row in gallery):
        _, reid = retrieval_scores(queries, gallery)
    else:
        reid = dict(rank1=0.0,
                    rank5=0.0,
                    single_positive_mAP=0.0,
                    query_count=len(queries),
                    gallery_id_count=len(gallery),
                    gallery_detected_count=0)
    return dict(obb=rotated_ap(detections, len(cows)),
                bcs=bcs_metrics(scored_bcs),
                reid=reid)
