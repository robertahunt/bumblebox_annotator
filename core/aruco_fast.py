"""ArUco search of one small grey image with a whole bank of detector parameter sets at once.

cv2.aruco.ArucoDetector.detectMarkers, called once per parameter set, repeats most of its work
across a bank: each set thresholds the image at every window size and follows every border in
every thresholded image, and sets that differ only in threshold constant or largest window share
their window means and often whole passes. ``detect_bank`` returns what those separate calls
return (the same corners, ids and rejected candidates, in the same order), doing each distinct
piece of work once:

  * each window's mean comes from one cv2.boxFilter call, the call cv2.adaptiveThreshold makes;
  * each distinct (window, constant) pass is thresholded and searched for squares once, in the
    compiled module ``core/aruco_candidates`` (source in native/aruco_candidates), which follows
    borders as cv2.findContours does but only stores the few that are the right length;
  * each distinct square's bits are read once, here, with the OpenCV calls the detector uses.

The steps follow OpenCV 4.13.0's detector (modules/objdetect/src/aruco/aruco_detector.cpp,
Apache 2 licence) statement by statement. scripts/test_aruco_fast.py compares the results with
ArucoDetector on real images, and MarkerDetector compares them again on the first bees of every
run and goes back to ArucoDetector if anything differs.

Only the detector's plain mode is covered: no ArUco3, no inverted markers, no corner refinement
(MarkerDetector refines bee-crop corners itself, on the full frame). ``ParamsPlan.ok`` is False
for anything else, and the caller then uses ArucoDetector.
"""

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from core import aruco_candidates as _engine
except ImportError:  # not built for this Python: see native/build_aruco_candidates.sh
    _engine = None
if _engine is not None and getattr(_engine, 'VERSION', None) != 1:
    _engine = None

# Above this image side, sums of squared corner distances no longer fit a float32 exactly, and
# their last digit can depend on how OpenCV was compiled. Bee crops are a few hundred pixels.
MAX_SIDE = 2048

_INT = struct.Struct('<i')
_HEAD = struct.Struct('<iii')
_BOX_BORDER = cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED


def available() -> bool:
    """True when the compiled candidate search can be used."""
    return _engine is not None


class ParamsPlan:
    """One dictionary and one cv2.aruco.DetectorParameters, read once into plain numbers."""

    def __init__(self, dictionary, params):
        p = params
        self.dictionary = dictionary
        self.marker_size = int(dictionary.markerSize)
        self.border_bits = int(p.markerBorderBits)
        win_min, win_max, win_step = (int(p.adaptiveThreshWinSizeMin), int(p.adaptiveThreshWinSizeMax),
                                      int(p.adaptiveThreshWinSizeStep))
        constant = float(p.adaptiveThreshConstant)
        self.accuracy_rate = float(p.polygonalApproxAccuracyRate)
        self.min_corner_distance_rate = float(p.minCornerDistanceRate)
        self.min_marker_distance_rate = float(p.minMarkerDistanceRate)
        self.min_distance_to_border = int(p.minDistanceToBorder)
        self.min_group_distance = float(p.minGroupDistance)
        self.cell = int(p.perspectiveRemovePixelPerCell)
        cell_margin_rate = float(p.perspectiveRemoveIgnoredMarginPerCell)
        self.min_otsu_std = float(p.minOtsuStdDev)
        self.error_correction_rate = float(p.errorCorrectionRate)
        border_rate = float(p.maxErroneousBitsInBorderRate)
        numbers = (constant, self.accuracy_rate, self.min_corner_distance_rate, self.min_marker_distance_rate,
                   self.min_group_distance, cell_margin_rate, self.min_otsu_std, self.error_correction_rate,
                   border_rate)
        # Everything else either is a mode this module does not cover or makes OpenCV raise.
        self.ok = bool(
            not p.useAruco3Detection
            and not p.detectInvertedMarker
            and int(p.cornerRefinementMethod) == cv2.aruco.CORNER_REFINE_NONE
            and all(math.isfinite(value) for value in numbers)
            and abs(constant) < 1e6
            and self.border_bits > 0 and self.marker_size > 0
            and win_min >= 3 and win_max >= win_min and 0 < win_step
            and win_max < 100000
            and self.accuracy_rate > 0 and self.min_corner_distance_rate >= 0
            and self.min_marker_distance_rate >= 0 and self.min_distance_to_border >= 0
            and 0 < self.cell <= 64 and 0 <= cell_margin_rate <= 0.5 and self.min_otsu_std >= 0
        )
        if not self.ok:
            return
        scales = (win_max - win_min) // win_step + 1
        # the detector makes even windows odd
        self.windows = tuple(size + 1 - size % 2 for size in (win_min + i * win_step for i in range(scales)))
        self.idelta = math.floor(constant)
        self.cell_margin = int(cell_margin_rate * self.cell)
        self.cells = self.marker_size + 2 * self.border_bits
        self.side = self.cells * self.cell
        self.max_border_errors = int(self.marker_size * self.marker_size * border_rate)
        last = np.float32(self.side) - np.float32(1)
        self.target = np.array([[0, 0], [last, 0], [last, last], [0, last]], dtype=np.float32)
        # Squares read the same way give the same answer whichever parameter set found them.
        self.read_key = (id(dictionary), self.marker_size, self.border_bits, self.cell, self.cell_margin,
                         self.min_otsu_std, self.max_border_errors, self.error_correction_rate)

    def read(self, image, quad) -> Tuple[bool, int, int]:
        """(identified, id, rotation) of the square with corners ``quad`` (4x2 float32): the
        detector's _identifyOneCandidate."""
        transform = cv2.getPerspectiveTransform(quad, self.target)
        flat = cv2.warpPerspective(image, transform, (self.side, self.side), flags=cv2.INTER_NEAREST)
        cells, cell, half = self.cells, self.cell, self.cell // 2
        mean, deviation = cv2.meanStdDev(flat[half:self.side - half, half:self.side - half])
        if deviation[0, 0] < self.min_otsu_std:
            # one flat colour
            bits = np.full((cells, cells), 1 if mean[0, 0] > 127 else 0, dtype=np.uint8)
        else:
            _, flat = cv2.threshold(flat, 125, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            margin = self.cell_margin
            inner = flat.reshape(cells, cell, cells, cell)[:, margin:cell - margin, :, margin:cell - margin]
            white = np.count_nonzero(inner, axis=(1, 3))
            bits = (white > ((cell - 2 * margin) ** 2) // 2).astype(np.uint8)
        border = self.border_bits
        code = bits[border:cells - border, border:cells - border]
        if int(bits.sum()) - int(code.sum()) > self.max_border_errors:
            return False, -1, 0
        found, marker_id, rotation = self.dictionary.identify(np.ascontiguousarray(code), self.error_correction_rate)
        return bool(found), int(marker_id), int(rotation)


def perimeter_pixels(rate: float, longest_side: int) -> int:
    """The detector's pixel limit for a perimeter rate: (unsigned int)(rate * longest side)."""
    return int(rate * longest_side)


def detect_bank(image, entries: Sequence[Tuple[ParamsPlan, float, float]]):
    """Search ``image`` (2-D uint8) with every entry: (plan, minMarkerPerimeterRate,
    maxMarkerPerimeterRate). Every plan must be ``ok``.

    Returns one (corners, ids, rejected) per entry, holding what
    cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(image) returns as lists:
    corners and rejected are lists of (1, 4, 2) float32 arrays and ids a list of ints.
    """
    if _engine is None:
        raise RuntimeError('the compiled ArUco candidate search is not built')
    height, width = image.shape
    if max(height, width) > MAX_SIDE:
        raise ValueError('image too large for the shared ArUco search')
    image = np.ascontiguousarray(image)
    longest = max(width, height)

    window_index: Dict[int, int] = {}
    pass_index: Dict[tuple, int] = {}
    passes: List[tuple] = []
    sets = []
    for plan, min_rate, max_rate in entries:
        if not (min_rate > 0 and max_rate > 0):
            raise ValueError('perimeter rates must be positive')
        low, high = perimeter_pixels(min_rate, longest), perimeter_pixels(max_rate, longest)
        ids = []
        for window in plan.windows:
            key = (window, plan.idelta, low, high, plan.accuracy_rate, plan.min_corner_distance_rate)
            index = pass_index.get(key)
            if index is None:
                index = pass_index[key] = len(passes)
                passes.append((window_index.setdefault(window, len(window_index)),) + key[1:])
            ids.append(index)
        sets.append((ids, plan.min_marker_distance_rate, plan.min_distance_to_border, plan.min_group_distance,
                     plan.marker_size, plan.border_bits))
    means = [
        cv2.boxFilter(image, cv2.CV_8U, (window, window), anchor=(-1, -1), normalize=True, borderType=_BOX_BORDER)
        for window in window_index
    ]
    blobs = _engine.search(image, width, height, means, passes, sets)

    read_cache: Dict[tuple, Tuple[bool, int, int]] = {}
    return [_identify(image, plan, blob, read_cache) for (plan, _, _), blob in zip(entries, blobs)]


def _identify(image, plan: ParamsPlan, blob: bytes, read_cache: Dict[tuple, Tuple[bool, int, int]]):
    """The detector's identifyCandidates for one parameter set's selected candidates."""
    count = _INT.unpack_from(blob, 0)[0]
    if count == 0:
        return [], [], []
    offset = 4
    parents, depths, squares = [], [], []
    for _ in range(count):
        parent, depth, close = _HEAD.unpack_from(blob, offset)
        offset += 12
        squares.append(np.frombuffer(blob, dtype='<f4', count=8 * (close + 1), offset=offset).reshape(close + 1, 4, 2))
        offset += 32 * (close + 1)
        parents.append(parent)
        depths.append(depth)

    def read(quad):
        key = (plan.read_key, quad.tobytes())
        result = read_cache.get(key)
        if result is None:
            result = read_cache[key] = plan.read(image, quad)
        return result

    by_depth: List[List[int]] = [[] for _ in range(max(depths) + 1)]
    for index, depth in enumerate(depths):
        by_depth[depth].append(index)
    corners = [group[0] for group in squares]
    valid, marker_ids, rotations, visited = [False] * count, [-1] * count, [0] * count, [False] * count
    depth = 0
    counter = 0
    # Innermost squares first. Once a marker is read, the squares around it are counted as done,
    # which ends the loop early exactly as the detector's own count does.
    while counter < count:
        for index in by_depth[depth]:
            visited[index] = True
            found, marker_id, rotation = read(corners[index])
            if not found:
                for quad in squares[index][1:]:
                    found, marker_id, rotation = read(quad)
                    if found:
                        corners[index] = quad
                        break
            valid[index], marker_ids[index], rotations[index] = found, marker_id, rotation
        for index in by_depth[depth]:
            if valid[index]:
                parent = parents[index]
                while parent != -1:
                    if not visited[parent]:
                        visited[parent] = True
                        counter += 1
                    parent = parents[parent]
            counter += 1
        depth += 1

    accepted, ids, rejected = [], [], []
    for index in range(count):
        if valid[index]:
            accepted.append(np.roll(corners[index], rotations[index], axis=0).reshape(1, 4, 2))
            ids.append(marker_ids[index])
        else:
            rejected.append(corners[index].reshape(1, 4, 2).copy())
    return accepted, ids, rejected


def same_as_opencv(image, dictionary, params, result) -> bool:
    """True when ``result`` (one entry of detect_bank's return) is what ArucoDetector returns for
    ``image`` with these parameters: same markers, corners and rejected candidates, same order."""
    corners, ids, rejected = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(image)
    return same_markers((corners, ids, rejected), result)


def same_markers(reference, result) -> bool:
    """Compare a detectMarkers return value with one entry of detect_bank's return."""
    corners, ids, rejected = reference
    ours_corners, ours_ids, ours_rejected = result
    reference_ids = [] if ids is None else [int(value) for value in np.asarray(ids).reshape(-1)]
    if reference_ids != list(ours_ids) or len(corners) != len(ours_corners) or len(rejected) != len(ours_rejected):
        return False
    return (all(np.array_equal(a, b) for a, b in zip(corners, ours_corners))
            and all(np.array_equal(a, b) for a, b in zip(rejected, ours_rejected)))
