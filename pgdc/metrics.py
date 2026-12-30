"""Single-category FSCD-147 box AP with 1100 detections per image."""
import numpy as np
from pycocotools.mask import iou

THRESHOLDS = np.linspace(.50, .95, 10)


def match(boxes, targets):
    """Greedy one-to-one matching in descending score order, at all ten IoUs."""
    hits = np.zeros((len(boxes), len(THRESHOLDS)), dtype=bool)
    if not len(boxes) or not targets:
        return hits
    overlaps = iou(boxes.tolist(), targets, [0] * len(targets))
    used = np.zeros((len(targets), len(THRESHOLDS)), dtype=bool)
    # COCO breaks equal-IoU ties in favor of the later annotation.
    i, j = np.nonzero(overlaps >= .5)
    for k in np.lexsort((-j, -overlaps[i, j], i)):
        d, t = i[k], j[k]
        take = (overlaps[d, t] >= THRESHOLDS) & ~hits[d] & ~used[t]
        hits[d] |= take
        used[t] |= take
    return hits


def average_precision(samples, total):
    """Mean interpolated precision at the 101 COCO recall points."""
    scores, hits = zip(*samples)
    order = np.argsort(-np.concatenate(scores), kind="stable")
    ranked = np.concatenate(hits)[order]
    precision = []
    ranks = np.arange(1, len(ranked) + 1) + np.spacing(1)
    for column in ranked.T:
        tp = column.cumsum()
        envelope = np.maximum.accumulate((tp / ranks)[::-1])[::-1]
        indices = np.searchsorted(tp / total, np.linspace(0., 1., 101))
        precision.append(np.append(envelope, 0.)[indices])
    return float(np.mean(precision) * 100), float(np.mean(precision[0]) * 100)


def metrics(predictions, targets, conf):
    errors, samples = [], []
    for image_id in sorted(predictions):
        det = predictions[image_id]
        gt = targets[image_id]
        errors.append(len(det) - len(gt))
        boxes = det[det[:, 4] > np.float32(conf)].copy()
        boxes[:, 2:4] -= boxes[:, :2]
        boxes = boxes[(boxes[:, 2:4] > 0).all(1)][:1100]
        samples.append((boxes[:, 4], match(boxes[:, :4], gt)))
    ap, ap50 = average_precision(samples, sum(map(len, targets.values())))
    e = np.asarray(errors, dtype=np.float64)
    return dict(images=len(e), MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e**2)), ME=e.mean(), AP=ap, AP50=ap50)
