"""Panoptic quality (PQ) of a mask model at the app's operating point, averaged over 2021 colonies.

Ultralytics ranks epochs by box plus mask mAP50-95. Its average precision credits a model for objects it never
finds (it appends a recall-1, precision-0 point to every curve), and it scores masks on the prototype grid, a
quarter of the network input across. PQ instead scores what Run on Current Frame keeps:

- predictions at confidence APP_CONFIDENCE or higher after NMS at APP_NMS_IOU, the app's settings;
- each prediction's mask drawn at the frame's own size (training/full_resolution_masks.py);
- predictions matched one-to-one to annotated objects of the same class at mask IoU above MATCH_IOU. Predicted
  masks can overlap (and so can annotated ones), so one object could clear the threshold with two predictions;
  the assignment is chosen explicitly: as many pairs as possible, then the highest total IoU among those.

Matched pairs are true positives (TP, objects found), unmatched predictions false positives (FP, false objects)
and unmatched annotated objects false negatives (FN, missed). Then

    SQ = mean IoU of the TP pairs        (segmentation quality: how well found objects are outlined)
    RQ = TP / (TP + FP/2 + FN/2)         (recognition quality: an F1 score of finding objects)
    PQ = SQ x RQ

With several classes, each class with any TP, FP or FN gets its own SQ, RQ and PQ and the group's values are the
means over those classes. Groups are 2021 colonies (video names col_N-... or EVAL_...__..._col_N-...); a frame
from a video with no colony in its name forms a group of its video, and a frame whose video is unknown counts
towards one group of all such frames. The reported PQ, SQ and RQ are each the mean over groups, so frames of a
colony with many validation frames do not outweigh a colony with few. As with COCO's panoptic PQ, the means are
taken separately, so the mean PQ need not equal mean SQ x mean RQ.
"""

import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from training.epoch_metrics import FALSE_KEY, FOUND_KEY, MISSED_KEY, PQ_KEY, RQ_KEY, SQ_KEY

# Run on Current Frame's NMS IoU (gui/main_window.py, predict(conf=0.5, iou=0.5)).
APP_NMS_IOU = 0.5
# A prediction and an annotated object match when their mask IoU is above this (strictly).
MATCH_IOU = 0.5

COLONY_PATTERN = re.compile(r'(?:^|_)col_(\d+)-')
ALL_FRAMES = 'all frames'


def colony_of(name):
    """The 2021 colony number in a video (or frame file) name, or None.

    'col_15-2021-06-13_22-46-01' -> 15; 'EVAL_VAL__12_CTL_cooling_10C__col_12-2021-06-12_15-32-02' -> 12.
    """
    found = COLONY_PATTERN.search(name or '')
    return int(found.group(1)) if found else None


def group_of(video=None, image_file=None):
    """Which group a validation frame counts towards: 'colony N', else 'video <name>', else ALL_FRAMES.

    video: the frame's video name, when the label file records it; image_file: the exported frame, whose name
    starts with its video's, so a colony can still be read from frames exported before videos were recorded.
    """
    for name in (video, Path(image_file).stem if image_file else None):
        colony = colony_of(name)
        if colony is not None:
            return f'colony {colony}'
    return f'video {video}' if video else ALL_FRAMES


def match_one_to_one(iou, true_classes, pred_classes, threshold=MATCH_IOU):
    """Pairs of (annotated object, prediction, IoU), each object and each prediction used at most once.

    iou: (objects, predictions) mask IoU. Only pairs of the same class with IoU above `threshold` can match.
    Among the possible assignments, the one with the most pairs; among those, the highest total IoU.
    """
    true_classes = np.asarray(true_classes).reshape(-1)
    pred_classes = np.asarray(pred_classes).reshape(-1)
    iou = np.asarray(iou, dtype=np.float64).reshape(len(true_classes), len(pred_classes))
    eligible = (iou > threshold) & (true_classes[:, None] == pred_classes[None, :])
    if not eligible.any():
        return []
    rows, cols = np.flatnonzero(eligible.any(axis=1)), np.flatnonzero(eligible.any(axis=0))
    sub_iou, sub_eligible = iou[np.ix_(rows, cols)], eligible[np.ix_(rows, cols)]
    # Each pair is worth more than the IoU any assignment with one pair fewer can gain, so the most pairs win.
    weight = np.where(sub_eligible, sub_iou + min(sub_iou.shape) + 1, 0.0)
    chosen_rows, chosen_cols = linear_sum_assignment(weight, maximize=True)
    return [(int(rows[r]), int(cols[c]), float(sub_iou[r, c]))
            for r, c in zip(chosen_rows, chosen_cols) if sub_eligible[r, c]]


def quality(tp, fp, fn, iou_sum):
    """(PQ, SQ, RQ) from counts and the summed IoU of the TP pairs. SQ is 0 when nothing matched."""
    sq = iou_sum / tp if tp else 0.0
    rq = tp / (tp + 0.5 * fp + 0.5 * fn) if tp + fp + fn else 0.0
    return sq * rq, sq, rq


class PanopticTally:
    """Counts per group and class over a validation pass; `results()` turns them into PQ, SQ and RQ."""

    def __init__(self):
        self.counts = {}  # group -> class -> [tp, fp, fn, iou_sum]
        self.frames = {}  # group -> frames scored

    def add_frame(self, group, iou, true_classes, pred_classes):
        """One frame: IoU (objects, predictions) at the app's operating point, and each side's classes."""
        true_classes = np.asarray(true_classes, dtype=np.int64).reshape(-1)
        pred_classes = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
        self.frames[group] = self.frames.get(group, 0) + 1
        classes = self.counts.setdefault(group, {})
        matches = match_one_to_one(iou, true_classes, pred_classes)
        matched_true = {target for target, _, _ in matches}
        matched_pred = {prediction for _, prediction, _ in matches}
        for target, _, value in matches:
            tally = classes.setdefault(int(true_classes[target]), [0, 0, 0, 0.0])
            tally[0] += 1
            tally[3] += value
        for prediction, class_id in enumerate(pred_classes):
            if prediction not in matched_pred:
                classes.setdefault(int(class_id), [0, 0, 0, 0.0])[1] += 1
        for target, class_id in enumerate(true_classes):
            if target not in matched_true:
                classes.setdefault(int(class_id), [0, 0, 0, 0.0])[2] += 1

    def results(self):
        """PanopticResults: the means over groups, the totals, and each group's own values."""
        groups = {}
        for group in sorted(self.counts, key=_group_order):
            per_class = [quality(*tally) for tally in self.counts[group].values() if sum(tally[:3])]
            if not per_class:
                continue  # no objects and no predictions at the app's settings
            pq, sq, rq = (float(np.mean(values)) for values in zip(*per_class))
            tp, fp, fn = (sum(tally[i] for tally in self.counts[group].values()) for i in range(3))
            groups[group] = {'PQ': pq, 'SQ': sq, 'RQ': rq, 'found': tp, 'false': fp, 'missed': fn,
                             'frames': self.frames.get(group, 0)}
        return PanopticResults(groups)


class PanopticResults:
    def __init__(self, groups):
        self.groups = groups  # group -> {'PQ', 'SQ', 'RQ', 'found', 'false', 'missed', 'frames'}

    def mean(self, name):
        return float(np.mean([values[name] for values in self.groups.values()])) if self.groups else 0.0

    def total(self, name):
        return int(sum(values[name] for values in self.groups.values()))

    def metrics(self):
        """Values under their results.csv names; 0 when the validation frames had nothing to score."""
        return {PQ_KEY: self.mean('PQ'), SQ_KEY: self.mean('SQ'), RQ_KEY: self.mean('RQ'),
                FOUND_KEY: float(self.total('found')), FALSE_KEY: float(self.total('false')),
                MISSED_KEY: float(self.total('missed'))}


def _group_order(group):
    """Colonies by number, then videos by name, then the frames of unknown videos."""
    kind, _, name = group.partition(' ')
    if kind == 'colony':
        return (0, int(name), '')
    return (1, 0, name) if kind == 'video' else (2, 0, group)

