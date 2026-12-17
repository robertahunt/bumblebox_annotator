#!/usr/bin/env python3
"""Cut-out masks give the numbers full-frame masks give; no model or GPU required.

Each test builds masks both ways and compares what the tracker writes from them: the mask
itself, pixel count and centroid, contact counts, outline text, tag matching, pollen overlap,
hive distances and hive instance order. The "before" side is the earlier code, kept here as
plain functions.
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from scipy.spatial import cKDTree

from core.batch_video_processor import BatchVideoProcessor, mask_pixels_and_centroid
from core.box_mask import (
    BoxMask, BoxMaskDetection, add_mask_to_counts, box_contact_stats, box_mask_from_model,
    contact_region, has_mask, mask_of, may_touch, nearest_maps, nearest_pixel_tree,
)
from core.instance_tracker import Detection
from core.marker_detector import MarkerDetector
from utils.validation_metrics import mask_to_polygons_string


def blobs(rng, shape, count, size):
    """A uint8 0/1 image with `count` filled shapes of about `size` pixels across, some with holes."""
    image = np.zeros(shape, dtype=np.uint8)
    rows, cols = shape
    for _ in range(count):
        centre = (int(rng.integers(-size // 2, cols + size // 2)), int(rng.integers(-size // 2, rows + size // 2)))
        axes = (int(rng.integers(2, size)), int(rng.integers(2, size)))
        cv2.ellipse(image, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        if rng.random() < 0.3:
            cv2.circle(image, centre, max(1, min(axes) // 3), 0, -1)
    if rng.random() < 0.5:  # ragged edges and specks, as model masks have
        image ^= (rng.random(shape) < 0.002).astype(np.uint8)
    return image


def full_from_model(model_mask, frame_shape):
    """The earlier conversion of one model mask to a frame-size 0/255 array."""
    mask = model_mask
    if mask.shape[:2] != frame_shape:
        mask = cv2.resize(mask, (frame_shape[1], frame_shape[0]), interpolation=cv2.INTER_NEAREST)
    return ((mask > 0.5).astype(np.uint8)) * 255


def contact_stats_before(mask_a, mask_b, bbox_a, bbox_b):
    """The earlier _mask_contact_stats, on full-frame masks."""
    frame_h, frame_w = mask_a.shape[:2]
    ax1, ay1, ax2, ay2 = [float(v) for v in bbox_a]
    bx1, by1, bx2, by2 = [float(v) for v in bbox_b]
    x1 = max(0, int(np.floor(min(ax1, bx1))) - 1)
    y1 = max(0, int(np.floor(min(ay1, by1))) - 1)
    x2 = min(frame_w, int(np.ceil(max(ax2, bx2))) + 1)
    y2 = min(frame_h, int(np.ceil(max(ay2, by2))) + 1)
    if x2 <= x1 or y2 <= y1:
        return False, 0, 0
    crop_a = mask_a[y1:y2, x1:x2] > 0
    crop_b = mask_b[y1:y2, x1:x2] > 0
    if not np.any(crop_a) or not np.any(crop_b):
        return False, 0, 0
    overlap_pixels = int(np.logical_and(crop_a, crop_b).sum())
    dilated_a = cv2.dilate(crop_a.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    contact_pixels = int(np.logical_and(dilated_a, crop_b).sum())
    return contact_pixels > 0, overlap_pixels, contact_pixels


def make_processor(**options):
    return BatchVideoProcessor(Path('video.mp4'), 'video', None, None, None, None, 0.5, 0.45,
                               enable_aruco=False, bee_model_type='segmentation', **options)


class ModelMaskTests(unittest.TestCase):
    SHAPES = [((1440, 1920), (3040, 4056)), ((96, 128), (300, 401)), ((120, 90), (120, 90)),
              ((64, 64), (33, 47)), ((37, 53), (512, 640))]

    def test_cut_out_is_the_resized_mask(self):
        rng = np.random.default_rng(1)
        for model_shape, frame_shape in self.SHAPES:
            for dtype in (np.uint8, np.float32):
                maps = nearest_maps(model_shape, frame_shape, np.dtype(dtype).name)
                self.assertIsNotNone(maps, (model_shape, frame_shape, dtype))
                for trial in range(6):
                    small = blobs(rng, model_shape, int(rng.integers(0, 4)), max(4, model_shape[0] // 6))
                    if trial == 0:
                        small[:] = 0
                    if trial == 1:
                        small[:] = 1
                    before = full_from_model(small.astype(dtype), frame_shape)
                    binary = np.ascontiguousarray(small.astype(dtype) > 0.5).view(np.uint8)
                    box = box_mask_from_model(binary, frame_shape, maps)
                    self.assertEqual(box.shape, frame_shape)
                    self.assertTrue(np.array_equal(box.full(), before), (model_shape, frame_shape, dtype, trial))
                    x, y, w, h = cv2.boundingRect(before)
                    self.assertEqual((box.x, box.y, box.width, box.height) if w else (0, 0, 0, 0),
                                     (x, y, w, h) if w else (0, 0, 0, 0))

    def test_unsupported_mask_types_fall_back(self):
        self.assertIsNone(nearest_maps((10, 10), (20, 20), 'float16'))
        self.assertIsNone(nearest_maps((10, 10), (20, 20), 'bool'))

    def test_processor_detections_match_full_frame_masks(self):
        import torch
        rng = np.random.default_rng(2)
        model_shape, frame_shape = (96, 128), (300, 401)
        masks = np.stack([blobs(rng, model_shape, 1, 20) for _ in range(5)] + [np.zeros(model_shape, np.uint8)])
        boxes = np.array([[10.5, 20.25, 80.0, 90.5]] * len(masks), dtype=np.float32)
        result = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=torch.from_numpy(boxes), conf=torch.full((len(masks),), 0.9)),
            masks=SimpleNamespace(data=torch.from_numpy(masks)),
            orig_shape=frame_shape,
        )
        result.boxes.__len__ = None
        boxes_type = type('Boxes', (), {'__len__': lambda self: len(boxes)})
        masks_type = type('Masks', (), {'__len__': lambda self: len(masks)})
        result.boxes = boxes_type()
        result.boxes.xyxy, result.boxes.conf = torch.from_numpy(boxes), torch.full((len(masks),), 0.9)
        result.masks = masks_type()
        result.masks.data = torch.from_numpy(masks)

        new = make_processor()._yolo_to_detections(result)
        old = make_processor(box_masks=False)._yolo_to_detections(result)
        self.assertEqual(len(new), len(old))
        before_builds = BoxMask.full_builds
        for a, b in zip(new, old):
            self.assertIsInstance(a, BoxMaskDetection)
            self.assertIsInstance(mask_of(a), BoxMask)
            self.assertTrue(has_mask(a))
            self.assertIsInstance(b.mask, np.ndarray)
            self.assertEqual(mask_pixels_and_centroid(mask_of(a)), mask_pixels_and_centroid(b.mask))
        self.assertEqual(BoxMask.full_builds, before_builds)  # nothing above needed a full frame
        for a, b in zip(new, old):
            self.assertTrue(np.array_equal(a.mask, b.mask))
            self.assertEqual(a.mask.dtype, b.mask.dtype)
        replacement = np.zeros(frame_shape, dtype=np.uint8)
        new[0].mask = replacement
        self.assertIs(new[0].mask, replacement)
        self.assertIs(mask_of(new[0]), replacement)


class BoxMaskMeasureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.shape = (240, 320)
        self.processor = make_processor(polygon_epsilon=0.01)

    def random_mask(self, count=None, size=40):
        count = int(self.rng.integers(1, 4)) if count is None else count
        return blobs(self.rng, self.shape, count, size) * 255

    def test_stats_hits_and_outline(self):
        for trial in range(150):
            full = self.random_mask()
            if trial == 0:
                full[:] = 0
            if trial == 1:
                full[:] = 255
            if trial == 2:
                full[:] = 0
                full[0, :] = full[:, 0] = full[-1, :] = full[:, -1] = 255  # only the frame's edge
            box = BoxMask.from_full(full)
            self.assertTrue(np.array_equal(box.full(), full))
            stats = mask_pixels_and_centroid(full)
            self.assertEqual(box.stats(), stats)
            self.assertEqual(self.processor._mask_stats(box), stats)
            if stats[0]:
                coords = np.argwhere(full > 0)
                self.assertEqual(stats[1], (float(np.mean(coords[:, 1])), float(np.mean(coords[:, 0]))))
            self.assertEqual(box.value_range(), (int(full.min()), int(full.max())))
            for _ in range(40):
                row, col = int(self.rng.integers(-5, self.shape[0] + 5)), int(self.rng.integers(-5, self.shape[1] + 5))
                inside = 0 <= row < self.shape[0] and 0 <= col < self.shape[1] and full[row, col] > 0
                self.assertEqual(box.hit(row, col), bool(inside))
                self.assertEqual(MarkerDetector._mask_has(box, row, col), bool(inside))
                self.assertEqual(MarkerDetector._mask_has(full, row, col), bool(inside))
            for epsilon in (0.01, 2.0):
                self.processor.polygon_epsilon = epsilon
                before = mask_to_polygons_string((full > 0).astype(np.uint8), epsilon_percent=epsilon)
                self.assertEqual(self.processor._mask_to_polygon_string(box), before, (trial, epsilon))
                self.assertEqual(self.processor._mask_to_polygon_string(full), before)

    def test_contacts(self):
        touching = 0
        for trial in range(400):
            size = int(self.rng.integers(8, 60))
            full_a, full_b = self.random_mask(1, size), self.random_mask(1, size)
            if trial % 4 == 0:  # make them neighbours: b is a shifted by a few pixels
                shift = np.float32([[1, 0, self.rng.integers(-6, 7)], [0, 1, self.rng.integers(-6, 7)]])
                full_b = cv2.warpAffine(full_a, shift, (self.shape[1], self.shape[0]), flags=cv2.INTER_NEAREST)
            boxes = []
            for full in (full_a, full_b):
                x, y, w, h = cv2.boundingRect(full)
                # model boxes are not exactly the masks' rectangles: sometimes smaller, sometimes larger
                jitter = self.rng.uniform(-4, 4, size=4)
                boxes.append(np.array([x + jitter[0], y + jitter[1], x + w + jitter[2], y + h + jitter[3]], np.float32))
            before = contact_stats_before(full_a, full_b, boxes[0], boxes[1])
            box_a, box_b = BoxMask.from_full(full_a), BoxMask.from_full(full_b)
            self.assertEqual(self.processor._mask_contact_stats(box_a, box_b, boxes[0], boxes[1]), before, trial)
            self.assertEqual(self.processor._mask_contact_stats(full_a, full_b, boxes[0], boxes[1]), before)
            self.assertEqual(self.processor._mask_contact_stats(box_a, full_b, boxes[0], boxes[1]), before)
            region = contact_region(boxes[0], boxes[1], self.shape)
            overlap, contact = box_contact_stats(box_a, box_b, region)
            if overlap or contact:
                touching += 1
                self.assertTrue(may_touch([box_a, box_b])[0, 1], trial)
        self.assertGreater(touching, 50)

    def test_recorded_contacts_are_the_same_pairs(self):
        for trial in range(20):
            fulls = [self.random_mask(1, 45) for _ in range(12)] + [np.zeros(self.shape, np.uint8)]
            records = []
            for box_masks in (True, False):
                processor = make_processor(box_masks=box_masks)
                bees = []
                for index, full in enumerate(fulls):
                    x, y, w, h = cv2.boundingRect(full)
                    bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
                    if box_masks:
                        bee = BoxMaskDetection(bbox=bbox, box_mask=BoxMask.from_full(full), instance_id=index + 1)
                    else:
                        bee = Detection(bbox=bbox, mask=full, instance_id=index + 1)
                    bees.append(bee)
                centroids = [processor._get_centroid(bee.bbox, mask_of(bee)) for bee in bees]
                processor._record_bee_mask_contacts(0, 1, bees, centroids)
                records.append([(r.bee_id_1, r.bee_id_2, r.mask_overlap_pixels, r.mask_contact_pixels,
                                 r.centroid_distance_pixels) for r in processor.bee_interactions])
            self.assertEqual(records[0], records[1], trial)

    def test_pollen_overlap(self):
        for trial in range(60):
            full = self.random_mask(1, 50)
            pollen = None if trial % 7 == 0 else blobs(self.rng, self.shape, 2, 50)
            if trial % 11 == 0:
                full[:] = 0
            before = self.processor._pollen_overlap_metrics(Detection(bbox=np.zeros(4), mask=full), pollen, True)
            after = self.processor._pollen_overlap_metrics(
                BoxMaskDetection(bbox=np.zeros(4), box_mask=BoxMask.from_full(full)), pollen, True)
            self.assertEqual(after, before, trial)


class HiveTests(unittest.TestCase):
    def test_nearest_pixel_tree_distances(self):
        rng = np.random.default_rng(4)
        shape = (180, 260)
        for trial in range(40):
            mask = blobs(rng, shape, int(rng.integers(1, 5)), 70)
            if trial == 0:
                mask[:] = 1
            if not mask.any():
                self.assertIsNone(nearest_pixel_tree(mask, [(1.0, 1.0)]))
                continue
            points = [(float(rng.uniform(-20, shape[1] + 20)), float(rng.uniform(-20, shape[0] + 20)))
                      for _ in range(60)]
            ys, xs = np.nonzero(mask)
            for pick in rng.integers(0, len(xs), size=30):  # on and just off mask pixels
                points.append((float(xs[pick]), float(ys[pick])))
                points.append((float(xs[pick] + rng.uniform(-1.5, 1.5)), float(ys[pick] + rng.uniform(-1.5, 1.5))))
                points.append((float(xs[pick]) + 0.5, float(ys[pick]) + 0.5))
            everything = cKDTree(np.argwhere(mask > 0)[:, [1, 0]])
            tree = nearest_pixel_tree(mask, points)
            for point in points:
                self.assertEqual(tree.query(point)[0], everything.query(point)[0], (trial, point))

    def test_counts_added_inside_the_rectangle(self):
        rng = np.random.default_rng(5)
        shape = (120, 160)
        before = np.zeros(shape, dtype=np.uint32)
        after = np.zeros(shape, dtype=np.uint32)
        for trial in range(30):
            mask = blobs(rng, shape, int(rng.integers(0, 3)), 40)
            if trial % 3 == 0:
                mask = mask * 255
            if trial % 5 == 0:
                mask = mask.astype(bool)
            before += mask > 0
            add_mask_to_counts(after, mask)
        self.assertTrue(np.array_equal(before, after))

    def test_hive_masks_and_instance_order(self):
        import torch
        rng = np.random.default_rng(6)
        model_shape, frame_shape = (96, 128), (300, 401)
        for trial in range(12):
            count = int(rng.integers(0, 5))
            masks = [blobs(rng, model_shape, 1, 30) for _ in range(count)]
            if count and trial % 4 == 0:
                masks[0][:] = 0  # an empty instance is dropped
            masks_type = type('Masks', (), {'__len__': lambda self: count})
            result = SimpleNamespace(masks=masks_type(), orig_shape=frame_shape)
            result.masks.data = torch.from_numpy(np.stack(masks)) if count else torch.zeros((0,) + model_shape)

            fulls = []
            for mask in masks:
                full = cv2.resize(mask, (frame_shape[1], frame_shape[0]), interpolation=cv2.INTER_NEAREST)
                fulls.append((full > 0.5).astype(np.uint8))
            combined = None
            for full in fulls:
                combined = full if combined is None else np.maximum(combined, full)
            kept = [full for full in fulls if np.any(full > 0)]

            def key(full):
                coords = np.argwhere(full > 0)
                return (float(np.mean(coords[:, 1])), float(np.mean(coords[:, 0])))
            kept.sort(key=key)

            processor = make_processor()
            hive = processor._extract_hive_masks(result if count else None, {})
            instances = processor._extract_hive_instance_masks(result if count else None, {})
            if count:
                self.assertTrue(np.array_equal(hive[0], combined))
                self.assertEqual(hive[0].dtype, np.uint8)
            else:
                self.assertIsNone(hive[0])
            self.assertEqual(len(instances[0]), len(kept))
            for after, before in zip(instances[0], kept):
                self.assertTrue(np.array_equal(after, before))
            for after in instances[0]:
                self.assertIsNot(after, hive[0])  # the combined mask is its own array


if __name__ == '__main__':
    unittest.main()
