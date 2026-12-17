#!/usr/bin/env python3
"""Tag search around bee boxes finds what a full-frame search finds; exact, cached mask statistics."""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core.marker_detector import MarkerDetector
from core.batch_video_processor import BatchVideoProcessor, mask_pixels_and_centroid
from core.instance_tracker import Detection
from gui.batch_video_inference_worker import BatchVideoInferenceWorker
import batch_video_inference_cli as cli

# A capped bank like the "daily" profile's, scaled to a 2000 px frame: one set with wide
# threshold windows (the ones that make crop edges matter) and one with narrow windows.
BANK = [
    {'minMarkerPerimeterRate': 0.06, 'maxMarkerPerimeterRate': 0.1, 'adaptiveThreshWinSizeMin': 3,
     'adaptiveThreshWinSizeMax': 45, 'adaptiveThreshWinSizeStep': 3, 'adaptiveThreshConstant': 5},
    {'minMarkerPerimeterRate': 0.06, 'maxMarkerPerimeterRate': 0.1, 'adaptiveThreshWinSizeMin': 3,
     'adaptiveThreshWinSizeMax': 23, 'adaptiveThreshWinSizeStep': 4, 'adaptiveThreshConstant': 7},
]


def synthetic_frame():
    """Low-contrast tags on dark 'bees' over a noisy 2000x1500 background.

    Returns the gray frame, bee boxes [x, y, w, h] and the tags' (id, centre)."""
    rng = np.random.default_rng(3)
    frame = rng.normal(95, 12, (1500, 2000)).clip(0, 255).astype(np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # (tag id, centre x, centre y, side px, rotation degrees, bee box or None)
    tags = [
        (1, 300, 300, 40, 0, (240, 230, 130, 140)),
        (2, 640, 320, 44, 20, (570, 250, 140, 130)),
        (3, 720, 400, 38, 45, (660, 330, 120, 130)),     # box overlaps tag 2's bee
        (4, 1200, 700, 46, -15, (1130, 630, 140, 150)),
        (5, 1290, 700, 40, 30, (1240, 640, 110, 120)),   # centred in both its box and tag 4's
        (6, 40, 1450, 40, 10, (0, 1390, 100, 110)),      # bee clipped by the frame corner
        (7, 1700, 300, 42, 0, None),                      # tag on no detected bee
        (8, 1600, 1100, 36, 60, (1540, 1040, 120, 120)),
    ]
    boxes = []
    for tag_id, cx, cy, side, angle, box in tags:  # bodies first, so no body covers a tag
        if box is not None:
            cv2.ellipse(frame, (cx, cy), (70, 50), angle, 0, 360, 45, -1)
            boxes.append(list(box))
    for tag_id, cx, cy, side, angle, box in tags:
        margin = side // 4
        patch_size = 2 * (side + margin)  # room for the quiet zone at any rotation
        tile = np.full((patch_size, patch_size), 45, np.uint8)
        quiet = side + 2 * margin
        q0 = (patch_size - quiet) // 2
        tile[q0:q0 + quiet, q0:q0 + quiet] = 160
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, side)
        tile[q0 + margin:q0 + margin + side, q0 + margin:q0 + margin + side] = np.where(marker > 0, 160, 35)
        rotation = cv2.getRotationMatrix2D((patch_size / 2, patch_size / 2), angle, 1.0)
        tile = cv2.warpAffine(tile, rotation, (patch_size, patch_size), flags=cv2.INTER_LINEAR, borderValue=45)
        x0, y0 = cx - patch_size // 2, cy - patch_size // 2
        fx0, fy0 = max(0, x0), max(0, y0)
        fx1, fy1 = min(frame.shape[1], x0 + patch_size), min(frame.shape[0], y0 + patch_size)
        frame[fy0:fy1, fx0:fx1] = tile[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame, boxes, [(t[0], (t[1], t[2])) for t in tags]


def in_box_markers(bank_results, boxes):
    found = []
    for set_index, (_, _, corners, ids) in enumerate(bank_results):
        if ids is None:
            continue
        for marker_corners, marker_id in zip(corners, ids.ravel()):
            cx, cy = marker_corners[0].mean(axis=0)
            if any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in boxes):
                found.append((set_index, int(marker_id), marker_corners[0]))
    return sorted(found, key=lambda m: (m[0], m[1], float(m[2][0, 0])))


class BeeCropSearchTests(unittest.TestCase):
    def tearDown(self):
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith('aruco-crop')])

    def detectors(self, **kwargs):
        kwargs = {'aruco_dicts': ['4x4_50'], 'aruco_params': BANK, 'enable_qr': False,
                  'detection_workers': 4, **kwargs}
        # The exact margin: these tests check that crops read what the whole frame reads.
        return MarkerDetector(**kwargs), MarkerDetector(search_bee_crops=True, bee_crop_margin='exact', **kwargs)

    def test_crops_find_the_same_markers_as_the_full_frame(self):
        frame, boxes, tags = synthetic_frame()
        full, crops = self.detectors()
        full_raw = in_box_markers(full._detect_aruco_bank(frame), boxes)
        crop_results = crops._detect_aruco_bank_in_boxes(frame, boxes)
        crop_raw = in_box_markers(crop_results, boxes)
        # Not vacuous: both parameter sets read most of the tags on bees.
        self.assertGreaterEqual(len({m[1] for m in full_raw}), 6)
        self.assertEqual({m[0] for m in full_raw}, {0, 1})
        # Same markers per parameter set. A marker centred in two boxes is reported by both crops
        # (the matcher merges same-ID detections within 5 px), so compare distinct ones.
        distinct = []
        for marker in crop_raw:
            if not any(m[0] == marker[0] and m[1] == marker[1] and np.array_equal(m[2], marker[2])
                       for m in distinct):
                distinct.append(marker)
        self.assertEqual([(s, i) for s, i, _ in full_raw], [(s, i) for s, i, _ in distinct])
        for (_, _, a), (_, _, b) in zip(full_raw, distinct):
            np.testing.assert_array_equal(a, b)  # refined corners too, not just close
        # Nothing outside a bee box comes back: tag 7 is on no bee.
        crop_ids = {int(i) for _, _, _, ids in crop_results if ids is not None for i in ids.ravel()}
        self.assertNotIn(7, crop_ids)
        self.assertIn(7, {int(i) for _, _, _, ids in full._detect_aruco_bank(frame) if ids is not None
                          for i in ids.ravel()})

        annotations = [{'mask_id': index + 1, 'category': 'bee', 'bbox': box} for index, box in enumerate(boxes)]
        for reject_multiple in (True, False):
            a = full.detect_aruco_in_bee_instances(frame, annotations, reject_multiple=reject_multiple)
            b = crops.detect_aruco_in_bee_instances(frame, annotations, reject_multiple=reject_multiple)
            self.assertEqual(sorted(a), sorted(b))
            for instance_id in a:
                self.assertEqual(a[instance_id].marker_id, b[instance_id].marker_id)
                np.testing.assert_array_equal(a[instance_id].corners, b[instance_id].corners)
                self.assertEqual(a[instance_id].confidence, b[instance_id].confidence)

    def test_subpixel_refinement_matches_opencv(self):
        frame, _, _ = synthetic_frame()
        for params in BANK:
            refined = MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=[params], enable_qr=False)
            plain = MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=[{**params, 'cornerRefinementMethod': 0}],
                                   enable_qr=False)
            _, _, expected, expected_ids = refined._detect_aruco_bank(frame)[0]
            _, _, corners, ids = plain._detect_aruco_bank(frame)[0]
            self.assertEqual(ids.ravel().tolist(), expected_ids.ravel().tolist())
            detector_params = refined._create_detector_params(params)
            for unrefined, target in zip(corners, expected):
                self.assertFalse(np.array_equal(unrefined, target))
                np.testing.assert_array_equal(
                    MarkerDetector._refine_corners_subpix(frame, unrefined, detector_params, 4), target)

    def test_padding_covers_tag_neighbours_and_threshold_window(self):
        params = MarkerDetector()._create_detector_params({
            'maxMarkerPerimeterRate': 0.052808, 'adaptiveThreshWinSizeMin': 3,
            'adaptiveThreshWinSizeMax': 150, 'adaptiveThreshWinSizeStep': 3})
        # 209 px contour: 52.25 px reach + 26.1 nearby + 75 (151 px window) + 3 border + 2.
        self.assertEqual(MarkerDetector._bee_crop_padding(params, 3968, 'exact'), 159)
        params.adaptiveThreshWinSizeMax = 30  # windows 3..30 -> largest 31
        self.assertEqual(MarkerDetector._bee_crop_padding(params, 3968, 'exact'), 99)

    def test_tag_margin_leaves_room_for_the_largest_tag_only(self):
        params = MarkerDetector()._create_detector_params({
            'maxMarkerPerimeterRate': 0.052808, 'adaptiveThreshWinSizeMin': 3,
            'adaptiveThreshWinSizeMax': 150, 'adaptiveThreshWinSizeStep': 3})
        # 209 px contour: 52.25 px reach + 3 border + 2, whatever the window or neighbour distance.
        self.assertEqual(MarkerDetector._bee_crop_padding(params, 3968, 'tag'), 58)
        params.adaptiveThreshWinSizeMax = 30
        params.minMarkerDistanceRate = 0.5
        self.assertEqual(MarkerDetector._bee_crop_padding(params, 3968, 'tag'), 58)
        params.minMarkerDistanceRate = 0.125
        self.assertEqual(MarkerDetector._bee_crop_padding(params, 3968, 'exact'), 99)
        self.assertEqual(MarkerDetector(search_bee_crops=True).bee_crop_margin, 'tag')  # the default
        with self.assertRaises(ValueError):
            MarkerDetector(bee_crop_margin='small')

    def test_tag_margin_reads_the_same_tags_in_smaller_crops(self):
        frame, boxes, _ = synthetic_frame()
        full, exact = self.detectors()
        tag = MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=BANK, enable_qr=False, detection_workers=4,
                             search_bee_crops=True, bee_crop_margin='tag')
        sizes = {}
        for name, detector in (('exact', exact), ('tag', tag)):
            shapes = []
            real = cv2.aruco.ArucoDetector

            def recording(dictionary, params, shapes=shapes, real=real):
                made = real(dictionary, params)
                return Mock(detectMarkers=lambda region: (shapes.append(region.shape), made.detectMarkers(region))[1])

            with patch('core.marker_detector.cv2.aruco.ArucoDetector', side_effect=recording):
                detector._detect_aruco_bank_in_boxes(frame, boxes)
            sizes[name] = sum(h * w for h, w in shapes)
        # This bank's windows are narrow (45 and 23 px), so the saving is modest here.
        self.assertLess(sizes['tag'], 0.9 * sizes['exact'])

        annotations = [{'mask_id': index + 1, 'category': 'bee', 'bbox': box} for index, box in enumerate(boxes)]
        expected = full.detect_aruco_in_bee_instances(frame, annotations)
        got = tag.detect_aruco_in_bee_instances(frame, annotations)
        self.assertGreaterEqual(len(expected), 4)
        self.assertEqual({k: v.marker_id for k, v in got.items()}, {k: v.marker_id for k, v in expected.items()})
        for instance_id in expected:  # clean synthetic tags: corners match too
            np.testing.assert_allclose(got[instance_id].corners, expected[instance_id].corners, atol=0.01)

    def test_crops_keep_the_full_frame_pixel_limits_on_tag_size(self):
        _, crops = self.detectors()
        made = []

        class Recorder:
            def __init__(self, dictionary, params):
                self.params = params
                made.append(self)

            def detectMarkers(self, region):
                self.shape = region.shape
                return (), None, ()

        image = np.zeros((1501, 2003), np.uint8)
        boxes = [[10.4, 20.7, 97.3, 131.9], [900, 700, 211, 87], [1900, 1400, 103, 101]]
        with patch('core.marker_detector.cv2.aruco.ArucoDetector', Recorder):
            crops._detect_aruco_bank_in_boxes(image, boxes)
        self.assertEqual(len(made), len(BANK) * len(boxes))
        for recorder in made:
            crop_max = max(recorder.shape)
            self.assertEqual(int(recorder.params.minMarkerPerimeterRate * crop_max), int(0.06 * 2003))
            self.assertEqual(int(recorder.params.maxMarkerPerimeterRate * crop_max), int(0.1 * 2003))

    def test_uncapped_tag_size_searches_the_full_frame(self):
        full, crops = MarkerDetector(aruco_dicts=['4x4_50'], enable_qr=False), \
            MarkerDetector(aruco_dicts=['4x4_50'], enable_qr=False, search_bee_crops=True)
        frame, boxes, _ = synthetic_frame()
        seen = []
        entry = crops._aruco_jobs()[0][1]
        original = entry['detector']
        entry['detector'] = Mock(detectMarkers=lambda image: (seen.append(image.shape), original.detectMarkers(image))[1])
        with patch('core.marker_detector.cv2.aruco.ArucoDetector', side_effect=AssertionError('made a crop')):
            results = crops._detect_aruco_bank_in_boxes(frame, boxes)
        self.assertEqual(seen, [frame.shape])
        expected = full._detect_aruco_bank(frame)
        self.assertEqual([None if r[3] is None else r[3].ravel().tolist() for r in results],
                         [None if r[3] is None else r[3].ravel().tolist() for r in expected])


class MaskStatisticsTests(unittest.TestCase):
    def reference(self, mask):
        coords = np.argwhere(mask > 0)
        if len(coords) == 0:
            return 0, None
        y, x = coords.mean(axis=0)
        return len(coords), (float(x), float(y))

    def test_matches_numpy_exactly(self):
        rng = np.random.default_rng(7)
        masks = [np.zeros((40, 50), np.uint8), np.zeros((40, 50), bool)]
        single = np.zeros((40, 50), np.uint8)
        single[0, 0] = 255
        corner = np.zeros((40, 50), np.uint8)
        corner[39, 49] = 1
        masks += [single, corner]
        for _ in range(20):
            mask = np.zeros((300, 400), np.uint8)
            cv2.ellipse(mask, (int(rng.integers(0, 400)), int(rng.integers(0, 300))),
                        (int(rng.integers(1, 120)), int(rng.integers(1, 90))), float(rng.uniform(0, 180)),
                        0, 360, 255, -1)
            masks += [mask, mask > 0]
        signed = rng.normal(0, 1, (60, 70)).astype(np.float32)  # negatives must not count
        masks.append(signed)
        big = np.zeros((3040, 3968), np.uint8)
        big[5:3000, 20:3960] = 255
        cv2.circle(big, (1500, 1500), 400, 0, -1)
        masks.append(big)
        for mask in masks:
            self.assertEqual(mask_pixels_and_centroid(mask), self.reference(mask))

    def test_processor_measures_each_mask_once_per_frame(self):
        processor = BatchVideoProcessor(
            Path('synthetic.mp4'), 'synthetic', None, None, None, None, 0.5, 0.5,
            enable_aruco=False, bee_model_type='segmentation',
            compute_spatial_metrics=False, log_callback=lambda message: None)
        mask = np.zeros((100, 120), np.uint8)
        mask[10:20, 30:50] = 255
        bee = Detection(bbox=np.array([0, 0, 120, 100]), mask=mask)
        with patch('core.batch_video_processor.mask_pixels_and_centroid',
                   wraps=mask_pixels_and_centroid) as measure:
            self.assertEqual(processor._get_centroid(bee.bbox, bee.mask), (39.5, 14.5))
            self.assertEqual(processor._bee_mask_pixels(bee), 200)
            self.assertEqual(measure.call_count, 1)
            self.assertEqual(processor._get_centroid(bee.bbox, mask.copy()), (39.5, 14.5))
            self.assertEqual(measure.call_count, 2)  # another array is measured on its own
        empty = Detection(bbox=np.array([10, 20, 30, 60]), mask=np.zeros((100, 120), np.uint8))
        self.assertEqual(processor._get_centroid(empty.bbox, empty.mask), (20.0, 40.0))
        self.assertEqual(processor._bee_mask_pixels(empty), 0)
        self.assertEqual(processor._mask_centroid(None, [0, 0, 4, 6]), (2.0, 3.0))
        processor._mask_stats_cache.clear()
        self.assertEqual(processor._mask_stats_cache, {})

    def test_tag_matcher_gets_the_mask_unconverted(self):
        processor = BatchVideoProcessor(
            Path('synthetic.mp4'), 'synthetic', None, None, None, None, 0.5, 0.5,
            aruco_dicts=['4x4_50'], compute_spatial_metrics=False, log_callback=lambda message: None)
        self.assertTrue(processor.marker_detector.search_bee_crops)
        mask = np.zeros((50, 60), np.uint8)
        mask[5:10, 5:10] = 255
        bee = Detection(bbox=np.array([0, 0, 20, 20]), mask=mask, instance_id=3)
        processor.marker_detector = Mock(detect_aruco_in_bee_instances=Mock(return_value={}))
        processor._detect_bee_aruco_codes(np.zeros((50, 60, 3), np.uint8), [bee])
        annotations = processor.marker_detector.detect_aruco_in_bee_instances.call_args.kwargs['annotations']
        self.assertIs(annotations[0]['mask'], mask)
        self.assertEqual(annotations[0]['bbox'], [0, 0, 20, 20])

    def test_tag_reads_follow_bee_order_not_search_order(self):
        processor = BatchVideoProcessor(
            Path('synthetic.mp4'), 'synthetic', None, None, None, None, 0.5, 0.5,
            aruco_dicts=['4x4_50'], compute_spatial_metrics=False, log_callback=lambda message: None)
        bees = [Detection(bbox=np.array([10 * i, 0, 10 * i + 8, 8]), mask=np.ones((20, 60), np.uint8),
                          instance_id=instance_id) for i, instance_id in enumerate((7, 3, 5))]
        found = {instance_id: Mock(marker_type='aruco', marker_id=40 + instance_id, confidence=0.9,
                                   corners=np.zeros((4, 2), np.float32), dict_type='4x4_50', center=(1.0, 1.0))
                 for instance_id in (5, 3, 7)}  # tags found in some other order
        processor.marker_detector = Mock(detect_aruco_in_bee_instances=Mock(return_value=found))
        processor.frame_count = 1
        processor._detect_bee_aruco_codes(np.zeros((20, 60, 3), np.uint8), bees)
        self.assertEqual([o.bee_id for o in processor.aruco_observations], [7, 3, 5])


class FullFrameOptionTests(unittest.TestCase):
    def test_cli_flag_and_resume_signature(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, model = root / 'sample.mp4', root / 'bee.pt'
            video.touch()
            model.touch()
            defaults = cli.load_saved_defaults()
            defaults.update({key: None for key in (
                'bee_model', 'hive_model', 'pollen_model', 'chamber_model', 'tag_map', 'exclude_tags')})
            base = ['cli', '--video', str(video), '--bee-model', str(model), '--output-folder', str(root / 'out')]
            for extra, expected in (([], False), (['--aruco-full-frame'], True)):
                with patch.object(cli, 'load_saved_defaults', return_value=defaults), \
                        patch.object(sys, 'argv', base + extra):
                    self.assertEqual(cli.build_config(cli.parse_args())['aruco_full_frame'], expected)
        # Runs started with exact-margin crops or the whole frame (or before either option
        # existed) can resume each other.
        baseline = BatchVideoInferenceWorker({'aruco_crop_margin': 'exact'})
        for config in ({'aruco_crop_margin': 'exact', 'aruco_full_frame': False},
                       {'aruco_crop_margin': 'exact', 'aruco_full_frame': True}, {'aruco_full_frame': True}):
            other = BatchVideoInferenceWorker(config)
            self.assertEqual(baseline.config_signature, other.config_signature)
            self.assertEqual(baseline.analysis_config_signature, other.analysis_config_signature)

    def test_crop_margin_cli_flag_and_resume_signature(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, model = root / 'sample.mp4', root / 'bee.pt'
            video.touch()
            model.touch()
            defaults = cli.load_saved_defaults()
            defaults.update({key: None for key in (
                'bee_model', 'hive_model', 'pollen_model', 'chamber_model', 'tag_map', 'exclude_tags')})
            defaults['aruco_crop_margin'] = 'tag'
            base = ['cli', '--video', str(video), '--bee-model', str(model), '--output-folder', str(root / 'out')]
            for extra, expected in (([], 'tag'), (['--aruco-crop-margin', 'exact'], 'exact')):
                with patch.object(cli, 'load_saved_defaults', return_value=defaults), \
                        patch.object(sys, 'argv', base + extra):
                    self.assertEqual(cli.build_config(cli.parse_args())['aruco_crop_margin'], expected)
        # Every search before the option existed read what the whole frame reads, so only the
        # exact margin (or the whole frame) resumes those runs. The tag margin, now the default,
        # can change reads, so it is in the signature even when the config does not name it.
        def signature(config):
            return BatchVideoInferenceWorker(config).analysis_config_signature

        default = signature({})
        self.assertEqual(default, signature({'aruco_crop_margin': 'tag'}))
        self.assertNotEqual(default, signature({'aruco_crop_margin': 'exact'}))
        self.assertEqual(signature({'aruco_crop_margin': 'exact'}), signature({'aruco_full_frame': True}))
        self.assertEqual(signature({'aruco_full_frame': True}),
                         signature({'aruco_full_frame': True, 'aruco_crop_margin': 'tag'}))
        self.assertEqual(signature({'enable_aruco': False}),
                         signature({'enable_aruco': False, 'aruco_crop_margin': 'exact'}))

    def test_processor_option(self):
        processor = BatchVideoProcessor(
            Path('synthetic.mp4'), 'synthetic', None, None, None, None, 0.5, 0.5,
            aruco_dicts=['4x4_50'], aruco_search_bee_crops=False,
            compute_spatial_metrics=False, log_callback=lambda message: None)
        self.assertFalse(processor.marker_detector.search_bee_crops)
        self.assertEqual(processor.marker_detector.bee_crop_margin, 'tag')
        processor = BatchVideoProcessor(
            Path('synthetic.mp4'), 'synthetic', None, None, None, None, 0.5, 0.5,
            aruco_dicts=['4x4_50'], aruco_bee_crop_margin='exact',
            compute_spatial_metrics=False, log_callback=lambda message: None)
        self.assertEqual(processor.marker_detector.bee_crop_margin, 'exact')


if __name__ == '__main__':
    unittest.main()
