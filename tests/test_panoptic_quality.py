"""Panoptic quality at the app's settings (training/panoptic_quality.py) and its place in validation."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from training.epoch_metrics import FALSE_KEY, FOUND_KEY, MISSED_KEY, PQ_KEY, RQ_KEY, SQ_KEY
from training.panoptic_quality import (
    ALL_FRAMES, PanopticTally, colony_of, group_of, match_one_to_one, quality,
)


def rectangle(shape, top, left, bottom, right):
    mask = np.zeros(shape, np.uint8)
    mask[top:bottom, left:right] = 1
    return mask


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum() / (a | b).sum()


def iou_matrix(annotated, predicted):
    return np.array([[iou(a, p) for p in predicted] for a in annotated]).reshape(len(annotated), len(predicted))


# A worked example on a 64 x 64 frame. Annotated: A and B (20 x 20 squares), C (10 x 20, never found).
SHAPE = (64, 64)
A, B, C = (0, 0, 20, 20), (30, 30, 50, 50), (0, 40, 10, 60)
EXACT_A = A                    # IoU 1 with A
SHIFTED_B = (30, 34, 50, 54)   # 20 x 16 overlap with B: IoU 320 / 480 = 2/3
EMPTY = (54, 2, 62, 12)        # overlaps nothing: a false object


def test_colonies_are_read_from_2021_video_names():
    assert colony_of('col_15-2021-06-13_22-46-01') == 15
    assert colony_of('EVAL_VAL__12_CTL_cooling_10C__col_12-2021-06-12_15-32-02') == 12
    assert colony_of('EVAL_VAL__36_IM_recovery_10C__col_36-2021-06-26_17-30-01_frame_000120') == 36
    for other in ('02-Aug-2019_041548_colPos1_NC', 'bumblebox-07_2026-02-20_03_50_03', 'worker17-2022-08-19',
                  'protocol_12-x', '', None):
        assert colony_of(other) is None
    assert group_of('col_44-2021-07-20_08-54-01') == 'colony 44'
    assert group_of('worker20-2022-08-19_05-39-01') == 'video worker20-2022-08-19_05-39-01'
    # Frames exported before label files named their video: the colony from the frame's name, else all frames
    assert group_of(None, '/x/images/val/col_40-2021-06-25_05-04-01_frame_000003.jpg') == 'colony 40'
    assert group_of(None, '/x/images/val/bumblebox-07_2026_frame_000003.jpg') == ALL_FRAMES


def test_worked_example():
    annotated = [rectangle(SHAPE, *box) for box in (A, B, C)]
    predicted = [rectangle(SHAPE, *box) for box in (EXACT_A, SHIFTED_B, EMPTY)]
    tally = PanopticTally()
    tally.add_frame('colony 12', iou_matrix(annotated, predicted), [0, 0, 0], [0, 0, 0])
    values = tally.results().metrics()
    # TP = 2 (IoU 1 and 2/3), FP = 1, FN = 1
    assert values[FOUND_KEY] == 2 and values[FALSE_KEY] == 1 and values[MISSED_KEY] == 1
    assert values[SQ_KEY] == pytest.approx((1 + 2 / 3) / 2)                 # 0.8333
    assert values[RQ_KEY] == pytest.approx(2 / (2 + 0.5 * 1 + 0.5 * 1))     # 0.6667
    assert values[PQ_KEY] == pytest.approx(5 / 6 * 2 / 3)                   # 0.5556


def test_a_pair_needs_iou_above_one_half_and_the_same_class():
    assert match_one_to_one([[0.5]], [0], [0]) == []  # exactly 0.5 is not above it
    assert match_one_to_one([[0.51]], [0], [0]) == [(0, 0, 0.51)]
    assert match_one_to_one([[0.9]], [0], [1]) == []
    assert quality(0, 0, 0, 0.0) == (0.0, 0.0, 0.0)
    assert quality(0, 3, 2, 0.0) == (0.0, 0.0, 0.0)


def test_overlapping_predictions_match_one_object_once():
    # Two predicted masks over the same bee: only one can be it, the other is a false object.
    annotated = [rectangle(SHAPE, 10, 10, 30, 30)]
    predicted = [rectangle(SHAPE, 10, 10, 30, 30), rectangle(SHAPE, 10, 12, 30, 32)]
    tally = PanopticTally()
    tally.add_frame('colony 15', iou_matrix(annotated, predicted), [0], [0, 0])
    values = tally.results().metrics()
    assert (values[FOUND_KEY], values[FALSE_KEY], values[MISSED_KEY]) == (1, 1, 0)
    assert values[SQ_KEY] == 1.0  # the better of the two is the match


def test_the_assignment_finds_the_most_pairs_where_taking_the_best_pair_first_would_not():
    # Annotated masks may overlap too. Prediction 0 overlaps both objects; prediction 1 only object 0.
    # Taking the highest IoU first (object 0 with prediction 0) leaves object 1 unmatched: 1 pair.
    annotated = [rectangle(SHAPE, 0, 0, 20, 24), rectangle(SHAPE, 0, 4, 20, 26)]
    predicted = [rectangle(SHAPE, 0, 2, 20, 25), rectangle(SHAPE, 0, 0, 20, 14)]
    overlaps = iou_matrix(annotated, predicted)
    assert overlaps[0, 0] > overlaps[1, 0] > 0.5 and overlaps[0, 1] > 0.5 and overlaps[1, 1] <= 0.5
    pairs = match_one_to_one(overlaps, [0, 0], [0, 0])
    assert sorted((target, prediction) for target, prediction, _ in pairs) == [(0, 1), (1, 0)]
    # Among assignments with as many pairs, the one with the highest total IoU
    pairs = match_one_to_one([[0.9, 0.8], [0.8, 0.6]], [0, 0], [0, 0])  # 0.8 + 0.8 beats 0.9 + 0.6
    assert sorted((t, p) for t, p, _ in pairs) == [(0, 1), (1, 0)]


def test_each_class_is_scored_alone_then_averaged():
    tally = PanopticTally()
    # Class 0: one object found at IoU 0.8. Class 1: one object missed, one false prediction.
    tally.add_frame('colony 12', [[0.8, 0.0], [0.0, 0.0]], [0, 1], [0, 1])
    values = tally.results().metrics()
    assert values[PQ_KEY] == pytest.approx((0.8 * 1 + 0.0) / 2)
    assert values[SQ_KEY] == pytest.approx(0.4) and values[RQ_KEY] == pytest.approx(0.5)


def test_scores_are_averaged_over_colonies_not_pooled_over_frames():
    tally = PanopticTally()
    # Colony 12: three frames, each with one bee found at IoU 1: PQ 1.
    for _ in range(3):
        tally.add_frame('colony 12', [[1.0]], [0], [0])
    # Colony 36: one frame, its bee missed and a false bee: PQ 0.
    tally.add_frame('colony 36', [[0.0]], [0], [0])
    # A video with no colony in its name is its own group: one bee found at IoU 0.6 of two (RQ 2/3).
    tally.add_frame('video worker20', [[0.6], [0.0]], [0, 0], [0])
    results = tally.results()
    assert list(results.groups) == ['colony 12', 'colony 36', 'video worker20']
    assert results.groups['colony 12']['frames'] == 3
    assert [results.groups[group]['PQ'] for group in results.groups] == pytest.approx([1.0, 0.0, 0.6 * 2 / 3])
    values = results.metrics()
    assert values[PQ_KEY] == pytest.approx((1.0 + 0.0 + 0.4) / 3)  # pooled frames would give 4 of 6 found
    assert values[FOUND_KEY] == 4 and values[FALSE_KEY] == 1 and values[MISSED_KEY] == 2


def test_nothing_to_score_gives_zero():
    tally = PanopticTally()
    tally.add_frame('colony 12', np.zeros((0, 0)), [], [])
    assert tally.results().groups == {}
    assert tally.results().metrics() == {PQ_KEY: 0.0, SQ_KEY: 0.0, RQ_KEY: 0.0,
                                         FOUND_KEY: 0.0, FALSE_KEY: 0.0, MISSED_KEY: 0.0}


def test_the_validator_scores_what_run_on_current_frame_keeps_at_full_size():
    """The worked example through RasterSegmentationValidator: raw predictions whose masks are their boxes.

    Kept: confidence 0.9 (exactly A), 0.8 (B shifted) and 0.7 (on nothing). Dropped: 0.3 (below confidence 0.5)
    and 0.6, a copy of A shifted 5 pixels: box IoU 0.6 with the 0.9 one, kept by validation's NMS at 0.7 but
    removed by the app's at 0.5. Without those rules it would add false objects.
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset

    from training.raster_masks import MASK_FORMAT, RasterSegmentationValidator, build_raster_dataset, \
        mask_record, write_mask_labels

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for split in ('images/val', 'labels/val'):
            (root / split).mkdir(parents=True)
        video = 'EVAL_VAL__12_CTL_cooling_10C__col_12-2021-06-12_15-32-02'
        cv2.imwrite(str(root / 'images/val' / f'{video}_frame_000000.png'), np.full((*SHAPE, 3), 90, np.uint8))
        write_mask_labels(root / 'labels/val' / f'{video}_frame_000000.json', SHAPE,
                          [mask_record(rectangle(SHAPE, *box)) for box in (A, B, C)], video=video)
        args = get_cfg(overrides={'task': 'segment', 'imgsz': 64, 'overlap_mask': False, 'mask_ratio': 4,
                                  'plots': False, 'save_json': False, 'conf': 0.001, 'iou': 0.7})
        dataset = build_raster_dataset(args, str(root / 'images/val'), 1, {'mask_format': MASK_FORMAT}, 'val')
        batch = YOLODataset.collate_fn([dataset[0]])

        validator = RasterSegmentationValidator(save_dir=root / 'validation', args=args)
        validator.data = {'val': str(root / 'images/val'), 'names': {0: 'bee'}}
        validator.device = torch.device('cpu')
        validator.init_metrics(SimpleNamespace(names={0: 'bee'}, end2end=False))
        batch = validator.preprocess(batch)

        (gain, _), (left, top) = batch['ratio_pad'][0]
        input_h, input_w = batch['img'].shape[2:]

        def detection(box, confidence):  # frame (top, left, bottom, right) -> input-pixel xywh, score, mask code
            y1, x1, y2, x2 = box
            x1, x2 = x1 * gain + left, x2 * gain + left
            y1, y2 = y1 * gain + top, y2 * gain + top
            return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, confidence, 1.0] + [0.0] * 31

        detections = [detection(EXACT_A, 0.9), detection(SHIFTED_B, 0.8), detection(EMPTY, 0.7),
                      detection((40, 0, 60, 20), 0.3), detection((0, 5, 20, 25), 0.6)]
        raw = torch.tensor(detections, dtype=torch.float32).T[None]  # (1, 4 + 1 class + 32, detections)
        proto = torch.zeros((1, 32, input_h // 4, input_w // 4))
        proto[:, 0] = 1.0  # every mask fills its box exactly
        preds = validator.postprocess((raw, proto))
        assert len(preds[0]['cls']) == 5  # validation's own NMS keeps all five
        assert len(validator.app_predictions[0]['cls']) == 3
        validator.update_metrics(preds, batch)
        stats = validator.get_stats()

    assert (stats[FOUND_KEY], stats[FALSE_KEY], stats[MISSED_KEY]) == (2, 1, 1)
    assert stats[SQ_KEY] == pytest.approx((1 + 2 / 3) / 2, abs=1e-6)
    assert stats[RQ_KEY] == pytest.approx(2 / 3, abs=1e-6)
    assert stats[PQ_KEY] == pytest.approx(5 / 9, abs=1e-6)
    assert list(validator.panoptic.groups) == ['colony 12']
