#!/usr/bin/env python3
"""The shared bee-crop tag search finds exactly what OpenCV's ArUco detector finds.

Each compiled part is compared with the OpenCV call it stands in for, and the whole search with
cv2.aruco.ArucoDetector.detectMarkers: same markers, same corners, same rejected candidates, in
the same order. The tests are skipped when the compiled module is not built
(native/build_aruco_candidates.sh).
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core import aruco_fast
from core.marker_detector import MarkerDetector

engine = aruco_fast._engine
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Like the "daily" profile's banks: the sets differ in threshold constant and largest window.
BANK = [
    {'minMarkerPerimeterRate': 0.2, 'maxMarkerPerimeterRate': 0.62, 'adaptiveThreshWinSizeMin': 3,
     'adaptiveThreshWinSizeMax': window_max, 'adaptiveThreshWinSizeStep': 3,
     'polygonalApproxAccuracyRate': 0.08, 'adaptiveThreshConstant': constant}
    for window_max, constant in ((60, 3), (60, 7), (90, 5), (90, 9), (45, 7), (45, 11))
]
# Sets that share nothing with each other, and unusual values.
ODD_BANK = [
    {'adaptiveThreshWinSizeMin': 4, 'adaptiveThreshWinSizeMax': 31, 'adaptiveThreshWinSizeStep': 5,
     'adaptiveThreshConstant': 6.5, 'minMarkerPerimeterRate': 0.1, 'maxMarkerPerimeterRate': 1.5,
     'polygonalApproxAccuracyRate': 0.05, 'minDistanceToBorder': 1, 'minMarkerDistanceRate': 0.05},
    {'adaptiveThreshWinSizeMin': 3, 'adaptiveThreshWinSizeMax': 23, 'adaptiveThreshWinSizeStep': 10,
     'adaptiveThreshConstant': -2.5, 'minMarkerPerimeterRate': 0.03, 'maxMarkerPerimeterRate': 4.0,
     'polygonalApproxAccuracyRate': 0.03, 'errorCorrectionRate': 0.0, 'minCornerDistanceRate': 0.1},
    {'adaptiveThreshWinSizeMin': 7, 'adaptiveThreshWinSizeMax': 7, 'adaptiveThreshWinSizeStep': 1,
     'adaptiveThreshConstant': 0, 'minMarkerPerimeterRate': 0.15, 'maxMarkerPerimeterRate': 0.9,
     'minOtsuStdDev': 12.0, 'perspectiveRemovePixelPerCell': 6, 'perspectiveRemoveIgnoredMarginPerCell': 0.2,
     'maxErroneousBitsInBorderRate': 0.1, 'minGroupDistance': 0.5},
]


def scene(seed, height=300, width=340, tags=3):
    """A noisy, blotchy grey image with a few low-contrast tags at odd angles: many borders,
    several square-ish candidates, some tags that read and some that do not."""
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.normal(105, 30, (height, width)).astype(np.float32), (0, 0), 1.6)
    for _ in range(14):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(6, 50)), int(rng.integers(6, 50)))
        cv2.ellipse(image, centre, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(30, 180)), -1)
    for _ in range(tags):
        side = int(rng.integers(30, 58))
        marker = cv2.aruco.generateImageMarker(DICTIONARY, int(rng.integers(0, 50)), side)
        quiet = side // 4
        marker = cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
        low, high = float(rng.uniform(20, 70)), float(rng.uniform(110, 230))
        marker = low + marker.astype(np.float32) / 255.0 * (high - low)
        cx, cy = float(rng.uniform(40, width - 40)), float(rng.uniform(40, height - 40))
        turn = cv2.getRotationMatrix2D((marker.shape[1] / 2, marker.shape[0] / 2), float(rng.uniform(0, 360)), 1.0)
        turn[:, 2] += (cx - marker.shape[1] / 2, cy - marker.shape[0] / 2)
        shape = (width, height)
        placed = cv2.warpAffine(marker, turn, shape, flags=cv2.INTER_LINEAR, borderValue=-1)
        inside = placed >= 0
        image[inside] = placed[inside]
    image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.5, 1.4)))
    image += rng.normal(0, 4, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def window_mean(image, window):
    return cv2.boxFilter(image, cv2.CV_8U, (window, window), anchor=(-1, -1), normalize=True,
                         borderType=cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED)


def cv_borders(binary):
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [contour.reshape(-1, 2) for contour in contours]


def our_borders(binary, low=0, high=1 << 30):
    height, width = binary.shape
    return [np.frombuffer(border, np.int32).reshape(-1, 2)
            for border in engine.borders(np.ascontiguousarray(binary), width, height, low, high)]


def detector_params(values):
    params = cv2.aruco.DetectorParameters()
    for key, value in values.items():
        setattr(params, key, value)
    return params


@unittest.skipUnless(aruco_fast.available(), 'compiled ArUco candidate search not built')
class PartsMatchOpenCV(unittest.TestCase):
    def test_threshold_is_adaptive_threshold(self):
        checked = 0
        for seed in range(3):
            image = scene(seed)
            height, width = image.shape
            for window in (3, 7, 21, 45, 91, 151):
                mean = window_mean(image, window)
                for constant in (7, 3, 0, -4, 6.5, -2.5, 0.99, -0.01, 255, 256, -255, -256, 300, -300):
                    expected = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                     cv2.THRESH_BINARY_INV, window, constant)
                    ours = np.frombuffer(engine.threshold(image, mean, width, height, int(np.floor(constant))),
                                         np.uint8).reshape(height, width)
                    self.assertTrue(np.array_equal(ours * 255, expected), (seed, window, constant))
                    checked += 1
        self.assertEqual(checked, 3 * 6 * 14)

    def assert_same_borders(self, binary, label):
        expected, ours = cv_borders(binary), our_borders(binary)
        self.assertEqual(len(ours), len(expected), label)
        for index, (a, b) in enumerate(zip(ours, expected)):
            self.assertTrue(np.array_equal(a, b), (label, index))
        return len(expected)

    def test_borders_are_find_contours_borders(self):
        total = 0
        for seed in range(4):
            image = scene(seed)
            for window, constant in ((5, 7), (23, 3), (61, 5), (121, 9)):
                binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                               window, constant)
                total += self.assert_same_borders(binary, (seed, window, constant))
        self.assertGreater(total, 5000)

    def test_borders_of_awkward_images(self):
        rng = np.random.default_rng(11)
        images = {
            'empty': np.zeros((9, 13), np.uint8),
            'full': np.full((9, 13), 255, np.uint8),
            'one pixel': np.pad(np.full((1, 1), 255, np.uint8), 4),
            'one pixel image': np.full((1, 1), 255, np.uint8),
            'one row': (rng.random((1, 70)) < 0.5).astype(np.uint8) * 255,
            'one column': (rng.random((70, 1)) < 0.5).astype(np.uint8) * 255,
            'checkerboard': (np.indices((31, 37)).sum(axis=0) % 2).astype(np.uint8) * 255,
            'ring': cv2.circle(np.zeros((60, 60), np.uint8), (30, 30), 20, 255, 3),
            'nested': cv2.rectangle(cv2.rectangle(cv2.rectangle(np.zeros((70, 90), np.uint8), (5, 5), (84, 64), 255, -1),
                                                  (15, 15), (74, 54), 0, -1), (25, 25), (64, 44), 255, -1),
            'wide': (rng.random((40, 200)) < 0.5).astype(np.uint8) * 255,  # more than one 64-pixel word per row
            'exactly 62 wide': (rng.random((30, 62)) < 0.6).astype(np.uint8) * 255,
            'exactly 63 wide': (rng.random((30, 63)) < 0.6).astype(np.uint8) * 255,
            'exactly 64 wide': (rng.random((30, 64)) < 0.6).astype(np.uint8) * 255,
        }
        for density in (0.05, 0.3, 0.5, 0.7, 0.95):
            for trial in range(6):
                shape = (int(rng.integers(2, 90)), int(rng.integers(2, 150)))
                images[f'noise {density} {trial}'] = (rng.random(shape) < density).astype(np.uint8) * 255
        for label, binary in images.items():
            self.assert_same_borders(binary, label)

    def test_only_borders_of_the_wanted_length_are_returned(self):
        binary = cv2.adaptiveThreshold(scene(5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 23, 5)
        expected = [border for border in cv_borders(binary) if 40 <= len(border) <= 200]
        ours = our_borders(binary, 40, 200)
        self.assertGreater(len(expected), 3)
        self.assertEqual(len(ours), len(expected))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(ours, expected)))

    def test_polygon_and_convexity_match(self):
        polygons = 0
        for seed in range(3):
            binary = cv2.adaptiveThreshold(scene(seed), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 5)
            for border in cv_borders(binary):
                if len(border) < 12:
                    continue
                points = np.ascontiguousarray(border, dtype=np.int32)
                for rate in (0.01, 0.03, 0.05, 0.08, 0.2):
                    epsilon = len(border) * rate
                    expected = cv2.approxPolyDP(points.reshape(-1, 1, 2), epsilon, True).reshape(-1, 2)
                    ours = np.frombuffer(engine.approx_closed(points, epsilon), np.int32).reshape(-1, 2)
                    self.assertTrue(np.array_equal(ours, expected), (seed, len(border), rate))
                    if len(expected) >= 3:
                        self.assertEqual(engine.is_convex(np.ascontiguousarray(expected, dtype=np.int32)),
                                         bool(cv2.isContourConvex(expected.reshape(-1, 1, 2))))
                    polygons += 1
        self.assertGreater(polygons, 1000)

    def test_inside_test_matches(self):
        rng = np.random.default_rng(4)
        for trial in range(20000):
            span = 10 if trial % 2 else 300  # small spans put many points on edges and corners
            quad = rng.integers(0, span, size=8).astype(np.float32)
            x, y = (float(value) for value in rng.integers(0, span, size=2))
            expected = cv2.pointPolygonTest(quad.reshape(4, 1, 2), (x, y), False)
            self.assertEqual(engine.point_in_quad([float(value) for value in quad], x, y), int(expected))


@unittest.skipUnless(aruco_fast.available(), 'compiled ArUco candidate search not built')
class SearchMatchesDetector(unittest.TestCase):
    def compare(self, image, bank):
        entries, references = [], []
        for values in bank:
            params = detector_params(values)
            plan = aruco_fast.ParamsPlan(DICTIONARY, params)
            self.assertTrue(plan.ok)
            entries.append((plan, params.minMarkerPerimeterRate, params.maxMarkerPerimeterRate))
            references.append(cv2.aruco.ArucoDetector(DICTIONARY, params).detectMarkers(image))
        results = aruco_fast.detect_bank(image, entries)
        for index, (reference, result) in enumerate(zip(references, results)):
            self.assertTrue(aruco_fast.same_markers(reference, result), index)
        return sum(len(reference[0]) for reference in references), sum(len(reference[2]) for reference in references)

    def test_bank_with_shared_passes(self):
        markers = rejected = 0
        for seed in range(12):
            found, turned_down = self.compare(scene(seed), BANK)
            markers += found
            rejected += turned_down
        self.assertGreater(markers, 40)
        self.assertGreater(rejected, 100)

    def test_bank_of_unrelated_sets(self):
        markers = 0
        for seed in range(12, 20):
            markers += self.compare(scene(seed), ODD_BANK)[0]
        self.assertGreater(markers, 5)

    def test_a_view_into_a_larger_image(self):
        # as bee crops are: a window of the frame, not a copy
        frame = scene(30, 700, 900, tags=10)
        self.assertGreater(self.compare(frame[150:520, 200:610], BANK)[0], 0)

    def test_tiny_and_flat_images(self):
        self.compare(np.zeros((1, 1), np.uint8), BANK)
        self.compare(np.full((40, 3), 200, np.uint8), BANK)
        self.compare(scene(3, 31, 29, tags=0), BANK)

    def test_modes_it_does_not_cover_are_refused(self):
        self.assertTrue(aruco_fast.ParamsPlan(DICTIONARY, cv2.aruco.DetectorParameters()).ok)
        for key, value in (('useAruco3Detection', True), ('detectInvertedMarker', True),
                           ('cornerRefinementMethod', cv2.aruco.CORNER_REFINE_SUBPIX),
                           ('cornerRefinementMethod', cv2.aruco.CORNER_REFINE_CONTOUR),
                           ('cornerRefinementMethod', cv2.aruco.CORNER_REFINE_APRILTAG),
                           ('adaptiveThreshWinSizeMin', 2), ('adaptiveThreshWinSizeStep', 0)):
            self.assertFalse(aruco_fast.ParamsPlan(DICTIONARY, detector_params({key: value})).ok, key)


def frame_with_bees(seed=40):
    """A larger scene and a box around each of several places in it."""
    frame = scene(seed, 900, 1200, tags=14)
    rng = np.random.default_rng(seed)
    boxes = [[float(rng.uniform(0, 1050)), float(rng.uniform(0, 760)), float(rng.uniform(70, 150)),
              float(rng.uniform(70, 140))] for _ in range(16)]
    return frame, boxes + [[-5.0, -8.0, 90.0, 80.0], [1150.0, 850.0, 80.0, 70.0]]  # two clipped by the frame


FRAME_BANK = [dict(values, minMarkerPerimeterRate=0.08, maxMarkerPerimeterRate=0.2) for values in BANK]


def same_bank_results(a, b):
    if len(a) != len(b):
        return False
    for (name_a, _, corners_a, ids_a), (name_b, _, corners_b, ids_b) in zip(a, b):
        if name_a != name_b or (ids_a is None) != (ids_b is None) or len(corners_a) != len(corners_b):
            return False
        if ids_a is not None and not np.array_equal(ids_a, ids_b):
            return False
        if not all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(corners_a, corners_b)):
            return False
    return True


@unittest.skipUnless(aruco_fast.available(), 'compiled ArUco candidate search not built')
class DetectorUsesIt(unittest.TestCase):
    def detector(self, shared, **more):
        return MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=FRAME_BANK, enable_qr=False, detection_workers=4,
                              search_bee_crops=True, shared_crop_search=shared, **more)

    def test_same_markers_with_and_without(self):
        frame, all_boxes = frame_with_bees()
        # With the 'exact' margin each set has its own, larger crop: a few boxes, so that the
        # crops stay smaller than the frame and are searched as crops.
        for margin, boxes in (('tag', all_boxes), ('exact', all_boxes[:3])):
            expected = self.detector(False, bee_crop_margin=margin)._detect_aruco_bank_in_boxes(frame, boxes)
            if margin == 'tag':
                self.assertGreater(sum(len(corners) for _, _, corners, _ in expected), 10)
            for first, every in ((0, 10 ** 9), (3, 4), (10 ** 9, 1)):  # never, sometimes, always compared
                shared = self.detector(True, bee_crop_margin=margin)
                shared.SHARED_CHECK_FIRST, shared.SHARED_CHECK_EVERY = first, every
                if first == 0:
                    shared.shared_crop_search_stats['crops'] = 1  # crop number 0 is always compared
                self.assertTrue(same_bank_results(shared._detect_aruco_bank_in_boxes(frame, boxes), expected))
                self.assertTrue(shared.shared_crop_search)
                stats = shared.shared_crop_search_stats
                self.assertEqual(stats['differed'], 0)
                self.assertGreater(stats['crops'], 1)
                if first == 0:
                    self.assertEqual(stats['checked'], 0)
                else:
                    self.assertGreater(stats['checked'], 0)

    def test_subpixel_refinement_still_runs_on_the_frame(self):
        frame, boxes = frame_with_bees(41)
        bank = [dict(values, cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX) for values in FRAME_BANK[:3]]
        make = lambda shared: MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=bank, enable_qr=False,
                                             search_bee_crops=True, shared_crop_search=shared)
        shared = make(True)
        self.assertTrue(same_bank_results(shared._detect_aruco_bank_in_boxes(frame, boxes),
                                          make(False)._detect_aruco_bank_in_boxes(frame, boxes)))
        self.assertGreater(shared.shared_crop_search_stats['crops'], 0)

    def test_a_difference_sends_the_search_back_to_opencv(self):
        frame, boxes = frame_with_bees()
        expected = self.detector(False)._detect_aruco_bank_in_boxes(frame, boxes)
        shared = self.detector(True)
        nothing = lambda image, entries: [([], [], []) for _ in entries]
        with patch('core.marker_detector.aruco_fast.detect_bank', side_effect=nothing):
            got = shared._detect_aruco_bank_in_boxes(frame, boxes)
        self.assertTrue(same_bank_results(got, expected))
        self.assertFalse(shared.shared_crop_search)
        self.assertGreater(shared.shared_crop_search_stats['differed'], 0)
        # and it stays with OpenCV
        with patch('core.marker_detector.aruco_fast.detect_bank', side_effect=AssertionError('used again')):
            self.assertTrue(same_bank_results(shared._detect_aruco_bank_in_boxes(frame, boxes), expected))

    def test_an_error_sends_the_search_back_to_opencv(self):
        frame, boxes = frame_with_bees()
        expected = self.detector(False)._detect_aruco_bank_in_boxes(frame, boxes)
        shared = self.detector(True)
        with patch('core.marker_detector.aruco_fast.detect_bank', side_effect=RuntimeError('broken')):
            got = shared._detect_aruco_bank_in_boxes(frame, boxes)
        self.assertTrue(same_bank_results(got, expected))
        self.assertFalse(shared.shared_crop_search)

    def test_off_unless_asked_for_and_built(self):
        self.assertFalse(MarkerDetector(aruco_dicts=['4x4_50'], enable_qr=False).shared_crop_search)
        with patch('core.marker_detector.aruco_fast.available', return_value=False):
            self.assertFalse(self.detector(True).shared_crop_search)
        with patch.dict(os.environ, {'BUMBLEBOX_ARUCO_SHARED_SEARCH': '0'}):
            self.assertFalse(self.detector(True).shared_crop_search)
        self.assertTrue(self.detector(True).shared_crop_search)

    def test_modes_it_does_not_cover_use_opencv(self):
        frame, boxes = frame_with_bees()
        bank = [dict(values, detectInvertedMarker=True) for values in FRAME_BANK[:2]]
        make = lambda shared: MarkerDetector(aruco_dicts=['4x4_50'], aruco_params=bank, enable_qr=False,
                                             search_bee_crops=True, shared_crop_search=shared)
        shared = make(True)
        self.assertTrue(same_bank_results(shared._detect_aruco_bank_in_boxes(frame, boxes),
                                          make(False)._detect_aruco_bank_in_boxes(frame, boxes)))
        self.assertEqual(shared.shared_crop_search_stats['crops'], 0)


if __name__ == '__main__':
    unittest.main()
