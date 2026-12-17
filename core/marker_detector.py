"""
ArUco marker and QR code detection within segmentation masks.

This module provides functionality to detect and decode visual markers (ArUco/QR)
within bee segmentation masks for robust tracking and identification.
"""

import cv2
import numpy as np
import os
import threading
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, Any, List, Tuple, Union
from dataclasses import dataclass

from core import aruco_fast


@dataclass
class MarkerDetection:
    """Result of marker detection"""
    marker_type: str  # 'aruco' | 'qr'
    marker_id: Union[int, str]  # int for ArUco, str for QR
    confidence: float  # Detection confidence (0-1)
    corners: np.ndarray  # Corner coordinates (4, 2) for ArUco, variable for QR
    dict_type: Optional[str] = None  # ArUco dictionary type (e.g., '4x4_50')
    center: Optional[Tuple[float, float]] = None  # Marker center (x, y)


# One parameter set's search of one bee crop: which bank job and which of its boxes, the crop
# rectangle (x0, y0, x1, y1), the bee's own box, the parameters to refine corners with on the full
# frame (or None), the dictionary's marker size, the crop's perimeter rates, and the job's plan
# for the shared search (or None when it has to be OpenCV's).
_CropJob = namedtuple('_CropJob', 'job_index position dict_name entry rect own_box refine marker_size '
                                  'min_rate max_rate plan')


class MarkerDetector:
    """Detect and decode ArUco markers and QR codes within segmentation masks"""
    
    # ArUco dictionaries to try (in order of preference)
    ARUCO_DICTS = {
        '4x4_50': cv2.aruco.DICT_4X4_50,
        '4x4_100': cv2.aruco.DICT_4X4_100,
        '4x4_250': cv2.aruco.DICT_4X4_250,
        '4x4_1000': cv2.aruco.DICT_4X4_1000,
        '5x5_50': cv2.aruco.DICT_5X5_50,
        '5x5_100': cv2.aruco.DICT_5X5_100,
        '5x5_250': cv2.aruco.DICT_5X5_250,
        '5x5_1000': cv2.aruco.DICT_5X5_1000,
        '6x6_50': cv2.aruco.DICT_6X6_50,
        '6x6_100': cv2.aruco.DICT_6X6_100,
        '6x6_250': cv2.aruco.DICT_6X6_250,
        '6x6_1000': cv2.aruco.DICT_6X6_1000,
        '7x7_50': cv2.aruco.DICT_7X7_50,
        '7x7_100': cv2.aruco.DICT_7X7_100,
        '7x7_250': cv2.aruco.DICT_7X7_250,
        '7x7_1000': cv2.aruco.DICT_7X7_1000,
    }

    DEFAULT_ARUCO_PARAMS = {
        'adaptiveThreshWinSizeMin': 5,
        'adaptiveThreshWinSizeStep': 4,
        'adaptiveThreshWinSizeMax': 23,
        'adaptiveThreshConstant': 7,
        'minMarkerPerimeterRate': 0.03,
        'maxMarkerPerimeterRate': 4.0,
        'polygonalApproxAccuracyRate': 0.06,
        'minCornerDistanceRate': 0.05,
        'minDistanceToBorder': 3,
        'cornerRefinementMethod': 1,  # 0=none, 1=subpix, 2=contour
    }

    BEE_CROP_MARGINS = ('exact', 'tag')
    # Shared bee-crop search: how many crops are compared with OpenCV at the start, and how
    # often after that.
    SHARED_CHECK_FIRST = 12
    SHARED_CHECK_EVERY = 500
    
    def __init__(
        self,
        aruco_dicts: Optional[List[str]] = None,
        aruco_params: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        allowed_tag_ids: Optional[Union[List[int], set]] = None,
        excluded_tag_ids: Optional[Union[List[int], set]] = None,
        min_confidence: float = 0.2,
        enable_aruco: bool = True,
        enable_qr: bool = True,
        debug: bool = False,
        debug_folder: Optional[str] = None,
        detection_workers: int = 1,
        search_bee_crops: bool = False,
        bee_crop_margin: str = 'tag',
        shared_crop_search: bool = False,
    ):
        """
        Initialize marker detector.
        
        Args:
            aruco_dicts: List of ArUco dictionary names to try (None = try common ones)
            aruco_params: One params dict or a bank of params dicts for cv2.aruco.DetectorParameters
            allowed_tag_ids: Optional allowlist of marker IDs to accept
            excluded_tag_ids: Optional blocklist of marker IDs to reject
            min_confidence: Minimum detection confidence threshold (0-1, default 0.2 for small markers)
            enable_aruco: Enable ArUco marker detection
            enable_qr: Enable QR code detection
            detection_workers: Maximum concurrent full-frame ArUco detector calls.
            search_bee_crops: In detect_aruco_in_bee_instances, search only around each bee's
                box instead of the whole frame; falls back to the full frame when crops would
                not be smaller.
            bee_crop_margin: How far bee crops extend past the box (see _bee_crop_padding).
                'tag' (default) only leaves room for the largest allowed tag, so crops are small
                and fast, but a borderline read near a crop's edge can be lost or land slightly
                differently. 'exact' finds the same markers as a full-frame search.
            shared_crop_search: Search each bee crop with the whole parameter bank at once
                (core/aruco_fast.py) instead of one OpenCV detector call per parameter set. The
                markers are the same; work the sets have in common is done once. Needs the
                compiled module (native/build_aruco_candidates.sh); without it, or for detector
                modes it does not cover, the search is OpenCV's as before. The first
                SHARED_CHECK_FIRST crops and every SHARED_CHECK_EVERY-th after are searched both
                ways and compared; any difference switches this detector back to OpenCV for
                good. Setting BUMBLEBOX_ARUCO_SHARED_SEARCH=0 in the environment turns it off.
        """
        if bee_crop_margin not in self.BEE_CROP_MARGINS:
            raise ValueError(f'bee_crop_margin must be one of {self.BEE_CROP_MARGINS}')
        self.bee_crop_margin = bee_crop_margin
        self.search_bee_crops = bool(search_bee_crops)
        self.shared_crop_search = (bool(shared_crop_search) and aruco_fast.available()
                                   and os.environ.get('BUMBLEBOX_ARUCO_SHARED_SEARCH', '1') != '0')
        self.shared_crop_search_requested = bool(shared_crop_search)
        # crops searched the shared way, how many of those were also searched by OpenCV, and
        # how many of the compared ones differed
        self.shared_crop_search_stats = {'crops': 0, 'checked': 0, 'differed': 0}
        self._crop_plans = {}
        self._crop_dictionaries = {}
        self.min_confidence = min_confidence
        self.enable_aruco = enable_aruco
        self.enable_qr = enable_qr
        if isinstance(detection_workers, bool) or int(detection_workers) != detection_workers or detection_workers < 1:
            raise ValueError('ArUco detection workers must be a positive integer')
        self.detection_workers = int(detection_workers)
        self._aruco_lock = threading.Lock()
        self.allowed_tag_ids = {int(tag_id) for tag_id in allowed_tag_ids} if allowed_tag_ids else None
        self.excluded_tag_ids = {int(tag_id) for tag_id in excluded_tag_ids} if excluded_tag_ids else set()
        self.aruco_param_bank = self._normalize_aruco_param_bank(aruco_params)
        self.debug = debug
        self.debug_folder = debug_folder
        self.debug_counter = 0  # Counter for unique debug filenames
        
        # Create debug folder if debug is enabled
        if self.debug:
            print(f"[MarkerDetector] Debug mode enabled")
            if self.debug_folder:
                from pathlib import Path
                Path(self.debug_folder).mkdir(parents=True, exist_ok=True)
                print(f"[MarkerDetector] Debug images will be saved to: {self.debug_folder}")
            else:
                print(f"[MarkerDetector] WARNING: debug_folder not set yet, images won't be saved until set_debug_folder() is called")
        
        # Set up ArUco dictionaries to try
        if aruco_dicts is None:
            # Default: try common small dictionaries first
            self.aruco_dicts_to_try = [
                '4x4_50', '4x4_100', '4x4_250', '4x4_1000',
                '5x5_50', '5x5_100', '5x5_250',
                '6x6_50', '6x6_100'
            ]
        else:
            self.aruco_dicts_to_try = aruco_dicts
        
        # Initialize ArUco detectors for each dictionary and parameter set
        self.aruco_detectors = {}
        if self.enable_aruco:
            for dict_name in self.aruco_dicts_to_try:
                if dict_name in self.ARUCO_DICTS:
                    aruco_dict = cv2.aruco.getPredefinedDictionary(
                        self.ARUCO_DICTS[dict_name]
                    )
                    self.aruco_detectors[dict_name] = []
                    for param_index, params in enumerate(self.aruco_param_bank):
                        detector_params = self._create_detector_params(params)
                        self.aruco_detectors[dict_name].append({
                            'label': f'params_{param_index + 1}',
                            'params': params,
                            'detector': cv2.aruco.ArucoDetector(
                                aruco_dict, detector_params
                            )
                        })
        
        # Initialize QR code detector
        self.qr_detector = None
        if self.enable_qr:
            self.qr_detector = cv2.QRCodeDetector()

    def _normalize_aruco_param_bank(
        self,
        aruco_params: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]
    ) -> List[Dict[str, Any]]:
        if aruco_params is None:
            return [{}]
        if isinstance(aruco_params, dict):
            return [dict(aruco_params)]
        normalized = []
        for params in aruco_params:
            if isinstance(params, dict):
                normalized.append(dict(params))
        return normalized or [{}]

    def _create_detector_params(self, params: Dict[str, Any]):
        detector_params = cv2.aruco.DetectorParameters()
        for key, value in {**self.DEFAULT_ARUCO_PARAMS, **params}.items():
            if hasattr(detector_params, key):
                setattr(detector_params, key, value)
        return detector_params

    def _marker_id_allowed(self, marker_id: Union[int, np.integer]) -> bool:
        if int(marker_id) in self.excluded_tag_ids:
            return False
        if self.allowed_tag_ids is None:
            return True
        return int(marker_id) in self.allowed_tag_ids

    def _aruco_jobs(self):
        return [
            (dict_name, entry)
            for dict_name in self.aruco_dicts_to_try
            for entry in self.aruco_detectors.get(dict_name, [])
        ]

    @property
    def effective_detection_workers(self) -> int:
        return self._worker_count(len(self._aruco_jobs()))

    def _worker_count(self, job_count: int) -> int:
        jobs = self._aruco_jobs()
        # Repeated dictionary names can refer to the same native detector.
        if len({id(entry['detector']) for _, entry in jobs}) != len(jobs):
            return 1
        try:
            cpu_count = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpu_count = os.cpu_count() or 1
        native_threads = max(1, cv2.getNumThreads())
        return max(1, min(self.detection_workers, job_count, cpu_count // native_threads))

    @staticmethod
    def _detect_aruco_job(job, image):
        dict_name, entry = job
        corners, ids, _ = entry['detector'].detectMarkers(image)
        # Rejected contours are unused here and can be large on full-size frames.
        return dict_name, entry, corners, ids

    def _detect_aruco_bank(self, image):
        """Run the complete bank, returning results in dictionary/parameter order."""
        # Prevent concurrent frames or ROI calls from sharing native detector state.
        with self._aruco_lock:
            jobs = self._aruco_jobs()
            workers = self.effective_detection_workers
            if workers == 1:
                return [self._detect_aruco_job(job, image) for job in jobs]
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='aruco-detect')
            try:
                futures = [executor.submit(self._detect_aruco_job, job, image) for job in jobs]
                # Completion order must not change confidence ties or duplicate merging.
                return [future.result() for future in futures]
            finally:
                # Native calls cannot be interrupted. Finish them before returning or
                # raising, and never leave workers alive for a subsequent training run.
                executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _mask_has(mask, row: int, col: int) -> bool:
        """Whether frame pixel (row, col) is inside the frame and set in mask.

        mask is a full-frame array, or a cut-out with a hit(row, col) method
        (core.box_mask.BoxMask), which answers without a full-frame array.
        """
        hit = getattr(mask, 'hit', None)
        if hit is not None:
            return hit(row, col)
        return bool(0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col] > 0)

    @staticmethod
    def _bee_crop_padding(detector_params, frame_max: int, margin: str) -> int:
        """Pixels a bee crop extends past the bee's box.

        'exact': every pixel that detecting a marker centred in the box can depend on.
        ArUco detection is local, so a crop finds the same markers as the full frame as long
        as every pixel the detection reads is far enough from the crop's edge to be
        thresholded the same way. From a marker's centre, that reach is the sum of:
          - the marker's extent: a contour of P pixels, the most the perimeter cap allows,
            reaches at most P/4 from its centre at any rotation;
          - nearby candidates that can be grouped with it (minMarkerDistanceRate * P);
          - half the largest adaptive-threshold window, which sets each pixel's threshold;
          - the border margin and two pixels of rounding.
        OpenCV's decoding of a borderline candidate can still depend on where the crop starts
        (float rounding at different coordinates), so a rare faint tag or false marker can
        differ from the full frame even so.

        'tag': only the marker's extent, the border margin and the rounding, so the largest
        allowed tag centred anywhere in the box still fits in the crop. Pixels near the crop's
        edge are then thresholded with part of their window outside the crop (OpenCV repeats
        the edge pixels there), and candidates just outside the crop are not seen, so a
        borderline read can be lost, a corner can land slightly differently, or a false
        marker can appear. The threshold window is the largest part of the exact margin
        (75 px for a 151 px window), so these crops are much smaller.

        With an uncapped perimeter (the default rate of 4.0) either is larger than the frame.
        """
        p = detector_params
        max_perimeter = int(p.maxMarkerPerimeterRate * frame_max)
        reach = max_perimeter / 4.0 + int(p.minDistanceToBorder) + 2
        if margin != 'tag':
            reach += max(float(p.minMarkerDistanceRate) * max_perimeter, float(p.cornerRefinementWinSize))
            step = max(1, int(p.adaptiveThreshWinSizeStep))
            win_min = int(p.adaptiveThreshWinSizeMin)
            largest_window = win_min + max(0, (int(p.adaptiveThreshWinSizeMax) - win_min) // step) * step
            largest_window += 1 - largest_window % 2  # OpenCV rounds even windows up
            reach += largest_window // 2
        return int(np.ceil(reach))

    @staticmethod
    def _refine_corners_subpix(grey, corners, params, marker_size: int):
        """OpenCV's CORNER_REFINE_SUBPIX step for one marker (ArucoDetector without Aruco3).

        The window is relativeCornerRefinmentWinSize times the average module size, capped at
        cornerRefinementWinSize, computed in float32 as OpenCV does.
        """
        quad = corners.reshape(4, 2).astype(np.float32)
        perimeter = np.float32(0.0)
        for index in range(4):
            dx, dy = quad[index] - quad[(index + 1) % 4]
            perimeter = np.float32(perimeter + np.sqrt(np.float32(dx * dx + dy * dy)))
        module_size = perimeter / np.float32(4 * (marker_size + 2 * int(params.markerBorderBits)))
        window = int(round(float(np.float32(params.relativeCornerRefinmentWinSize) * module_size)))
        window = min(max(1, window), int(params.cornerRefinementWinSize))
        criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS,
                    int(params.cornerRefinementMaxIterations), float(params.cornerRefinementMinAccuracy))
        refined = cv2.cornerSubPix(grey, quad.reshape(4, 1, 2).copy(), (window, window), (-1, -1), criteria)
        return refined.reshape(1, 4, 2)

    def _crop_dictionary(self, dict_name: str):
        dictionary = self._crop_dictionaries.get(dict_name)
        if dictionary is None:
            dictionary = self._crop_dictionaries[dict_name] = cv2.aruco.getPredefinedDictionary(
                self.ARUCO_DICTS[dict_name])
        return dictionary

    def _crop_params(self, entry, refined_on_frame: bool):
        """A bank entry's parameters as used on a bee crop (before the perimeter rates)."""
        params = self._create_detector_params(entry['params'])
        if refined_on_frame:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        return params

    def _crop_plan(self, job_index: int, dict_name: str, entry, refined_on_frame: bool):
        """The bank job's plan for the shared search, or None if it needs OpenCV's detector."""
        if job_index not in self._crop_plans:
            plan = aruco_fast.ParamsPlan(self._crop_dictionary(dict_name), self._crop_params(entry, refined_on_frame))
            self._crop_plans[job_index] = plan if plan.ok else None
        return self._crop_plans[job_index]

    def _crop_detector(self, job: _CropJob):
        """OpenCV's detector for one crop job."""
        params = self._crop_params(job.entry, job.refine is not None)
        params.minMarkerPerimeterRate = job.min_rate
        params.maxMarkerPerimeterRate = job.max_rate
        return cv2.aruco.ArucoDetector(self._crop_dictionary(job.dict_name), params)

    def _markers_in_frame(self, grey, corners, ids, x_offset, y_offset, own_box, refine, marker_size):
        """Markers found in a crop (or the frame) as [(corners in frame coordinates, id)], keeping
        only those centred in the bee's own box when there is one."""
        found = []
        offset = np.array([x_offset, y_offset], dtype=np.float32)
        for marker_corners, marker_id in zip(corners, ids):
            shifted = (marker_corners + offset).astype(np.float32)
            if refine is not None:
                shifted = self._refine_corners_subpix(grey, shifted, refine, marker_size)
            if own_box is not None:
                cx, cy = shifted[0].mean(axis=0)  # as the bee matcher computes it
                x, y, w, h = own_box
                if not (x <= cx <= x + w and y <= cy <= y + h):
                    continue
            found.append((shifted, int(marker_id)))
        return found

    def _detect_aruco_bank_in_boxes(self, image, boxes):
        """Run the bank only around bee boxes ([x, y, w, h]); same return shape as _detect_aruco_bank.

        Each crop keeps only markers centred inside its own box: with the 'exact' margin those
        are found exactly as in the full frame (see _bee_crop_padding), and they are the only
        ones the bee matcher can use. Markers near a crop's edge belong to a neighbour and may
        be thresholded differently there, so they are left to that neighbour's crop. A
        parameter set whose crops would add up to at least the whole frame runs on the full
        frame instead.

        Subpixel corner refinement runs on the full frame, not in the crop: on blurry tags,
        where it lands depends on the size of the corner's coordinates (float32 rounding over
        its iterations), so refining at crop coordinates can end up to ~2 px from the
        full-frame result. Other refinement methods still run in the crop.

        With shared_crop_search, parameter sets that give a bee the same crop are searched
        together (core/aruco_fast.py), which finds the markers OpenCV's detector finds for each
        set while doing the sets' common work once.
        """
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        height, width = grey.shape[:2]
        frame_max = max(height, width)
        bank_jobs = self._aruco_jobs()
        frame_jobs = []   # (bank job index, detector): the whole frame, by OpenCV
        crop_jobs = []    # _CropJob: one crop, one parameter set, by OpenCV
        shared = {}       # crop rectangle -> [_CropJob]: one crop, all its parameter sets together
        found = []        # per bank job, the markers of each of its crops (or of the frame)
        for job_index, (dict_name, entry) in enumerate(bank_jobs):
            full_params = self._create_detector_params(entry['params'])
            pad = self._bee_crop_padding(full_params, frame_max, self.bee_crop_margin)
            crops = []
            for box in boxes:
                x, y, w, h = (float(v) for v in box)
                x0, y0 = max(0, int(np.floor(x - pad))), max(0, int(np.floor(y - pad)))
                x1, y1 = min(width, int(np.ceil(x + w + pad))), min(height, int(np.ceil(y + h + pad)))
                if x1 > x0 and y1 > y0:
                    crops.append((x0, y0, x1, y1, (x, y, w, h)))
            if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in crops) >= width * height:
                frame_jobs.append((job_index, entry['detector']))
                found.append([[]])
                continue
            # Perimeter limits are rates of the image's longest side: carry the full frame's
            # integer pixel limits over to each crop exactly.
            min_pixels = int(full_params.minMarkerPerimeterRate * frame_max)
            max_pixels = int(full_params.maxMarkerPerimeterRate * frame_max)
            refine = None
            if full_params.cornerRefinementMethod == cv2.aruco.CORNER_REFINE_SUBPIX:
                refine = full_params
            marker_size = self._crop_dictionary(dict_name).markerSize
            plan = self._crop_plan(job_index, dict_name, entry, refine is not None) if self.shared_crop_search else None
            found.append([[] for _ in crops])
            for position, (x0, y0, x1, y1, own_box) in enumerate(crops):
                crop_max = max(x1 - x0, y1 - y0)
                job = _CropJob(job_index, position, dict_name, entry, (x0, y0, x1, y1), own_box, refine, marker_size,
                               (min_pixels + 0.5) / crop_max, (max_pixels + 0.5) / crop_max, plan)
                if plan is not None and crop_max <= aruco_fast.MAX_SIDE:
                    shared.setdefault(job.rect, []).append(job)
                else:
                    crop_jobs.append(job)

        def run_frame(task):
            job_index, detector = task
            corners, ids, _ = detector.detectMarkers(grey)
            if ids is not None and len(ids):
                found[job_index][0] = self._markers_in_frame(grey, corners, ids.reshape(-1), 0, 0, None, None, None)

        def run_crop(job):
            x0, y0, x1, y1 = job.rect
            corners, ids, _ = self._crop_detector(job).detectMarkers(grey[y0:y1, x0:x1])
            if ids is not None and len(ids):
                found[job.job_index][job.position] = self._markers_in_frame(
                    grey, corners, ids.reshape(-1), x0, y0, job.own_box, job.refine, job.marker_size)

        def run_shared(jobs, check):
            """All of one crop's parameter sets together. With ``check``, OpenCV's detector runs
            too, its markers are the ones used, and the return value says whether the shared
            search found the same."""
            x0, y0, x1, y1 = jobs[0].rect
            region = grey[y0:y1, x0:x1]
            try:
                results = aruco_fast.detect_bank(region, [(job.plan, job.min_rate, job.max_rate) for job in jobs])
            except Exception as error:  # the search is then OpenCV's, for this crop and from now on
                print(f"[MarkerDetector] Shared bee-crop tag search failed ({error!r})")
                for job in jobs:
                    run_crop(job)
                return False
            same = True
            for job, (corners, ids, rejected) in zip(jobs, results):
                if check:
                    reference = self._crop_detector(job).detectMarkers(region)
                    same = aruco_fast.same_markers(reference, (corners, ids, rejected)) and same
                    corners = reference[0]
                    ids = [] if reference[1] is None else reference[1].reshape(-1)
                if len(ids):
                    found[job.job_index][job.position] = self._markers_in_frame(
                        grey, corners, ids, x0, y0, job.own_box, job.refine, job.marker_size)
            return same

        def run_all(calls):
            workers = self._worker_count(len(calls))
            if workers == 1:
                return [call(*args) for call, *args in calls]
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='aruco-crop')
            try:
                futures = [executor.submit(call, *args) for call, *args in calls]
                # Results are stored by bank job and box, so completion order does not matter.
                return [future.result() for future in futures]
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

        with self._aruco_lock:
            groups = list(shared.values())
            stats = self.shared_crop_search_stats
            # Crops to search both ways. They go first, so that a difference sends every other
            # crop of this frame to OpenCV as well.
            checked = [index for index in range(len(groups))
                       if stats['crops'] + index < self.SHARED_CHECK_FIRST
                       or (stats['crops'] + index) % self.SHARED_CHECK_EVERY == 0]
            if checked:
                outcomes = run_all([(run_shared, groups[index], True) for index in checked])
                stats['checked'] += len(checked)
                differed = outcomes.count(False)
                if differed:
                    stats['differed'] += differed
                    self.shared_crop_search = False
                    print(f"[MarkerDetector] WARNING: the shared bee-crop tag search differed from OpenCV's "
                          f"detector on {differed} of {len(checked)} crops compared in this frame, after "
                          f"{stats['crops']} crops searched and {stats['checked'] - len(checked)} compared without "
                          f"a difference. Using OpenCV's detector from here on.")
            compared = set(checked)
            rest = [group for index, group in enumerate(groups) if index not in compared]
            calls = [(run_frame, task) for task in frame_jobs] + [(run_crop, job) for job in crop_jobs]
            if self.shared_crop_search:
                calls += [(run_shared, group, False) for group in rest]
                stats['crops'] += len(groups)
            else:
                calls += [(run_crop, job) for group in rest for job in group]
                stats['crops'] += len(checked)
            failed = run_all(calls).count(False)
            if failed:
                self.shared_crop_search = False

        output = []
        for (dict_name, entry), per_crop in zip(bank_jobs, found):
            markers = [marker for crop_markers in per_crop for marker in crop_markers]
            if markers:
                corners = tuple(marker_corners for marker_corners, _ in markers)
                ids = np.array([[marker_id] for _, marker_id in markers], dtype=np.int32)
            else:
                corners, ids = (), None
            output.append((dict_name, entry, corners, ids))
        return output

    def set_debug_folder(self, folder_path: str):
        """Set or update the debug folder path
        
        Args:
            folder_path: Path to folder where debug images will be saved
        """
        from pathlib import Path
        self.debug_folder = folder_path
        if self.debug and folder_path:
            Path(folder_path).mkdir(parents=True, exist_ok=True)
            print(f"[MarkerDetector] Debug folder updated: {folder_path}")
    
    def detect_in_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        prefer_aruco: bool = True,
        instance_id: Optional[int] = None
    ) -> Optional[MarkerDetection]:
        """
        Detect markers within a segmentation mask region.
        
        Args:
            image: Full RGB/BGR image (H, W, 3)
            mask: Binary segmentation mask (H, W) with 255 for instance region
            prefer_aruco: Try ArUco first before QR (faster detection)
            
        Returns:
            MarkerDetection object if marker found, None otherwise
        """
        if image is None or mask is None:
            return None
        
        # Ensure image is BGR for OpenCV
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        
        # Ensure mask is binary
        mask_binary = (mask > 0).astype(np.uint8) * 255
        
        # Extract ROI using bounding box for efficiency
        y_indices, x_indices = np.where(mask_binary > 0)
        if len(y_indices) == 0 or len(x_indices) == 0:
            if self.debug:
                print(f"  [Instance {instance_id}] Empty mask, skipping")
            return None
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Add small padding
        pad = 5
        y_min = max(0, y_min - pad)
        y_max = min(image.shape[0], y_max + pad)
        x_min = max(0, x_min - pad)
        x_max = min(image.shape[1], x_max + pad)
        
        if self.debug:
            print(f"  [Instance {instance_id}] ROI: ({x_min}, {y_min}) to ({x_max}, {y_max}), size: {x_max-x_min}x{y_max-y_min}")
            if self.debug_folder:
                print(f"  [Instance {instance_id}] Debug folder: {self.debug_folder}")
            else:
                print(f"  [Instance {instance_id}] WARNING: debug_folder is not set, images will not be saved")
        
        # Extract ROI
        roi_image = image[y_min:y_max, x_min:x_max].copy()
        roi_mask = mask_binary[y_min:y_max, x_min:x_max]
        
        # IMPORTANT: Don't mask the image for ArUco detection!
        # ArUco's adaptive thresholding works better on the original image.
        # We use the mask only to verify the marker center is within the region.
        detection_image = roi_image.copy()
        
        # Save debug images if enabled
        if self.debug and self.debug_folder:
            print(f"  [Instance {instance_id}] Saving debug images...")
            # For debug, create a masked version to visualize what region we're checking
            masked_roi = roi_image.copy()
            masked_roi[roi_mask == 0] = 255
            self._save_debug_images(roi_image, roi_mask, masked_roi, instance_id)
        
        # Try detection in order of preference
        detections = []
        
        if prefer_aruco:
            if self.enable_aruco:
                aruco_result = self._detect_aruco(detection_image, roi_mask, x_min, y_min, instance_id)
                if aruco_result:
                    detections.append(aruco_result)
                    if self.debug:
                        print(f"  [Instance {instance_id}] ArUco detected: ID={aruco_result.marker_id}, conf={aruco_result.confidence:.2f}")
            if self.enable_qr:
                qr_result = self._detect_qr(detection_image, roi_mask, x_min, y_min, instance_id)
                if qr_result:
                    detections.append(qr_result)
                    if self.debug:
                        print(f"  [Instance {instance_id}] QR detected: ID={qr_result.marker_id}, conf={qr_result.confidence:.2f}")
        else:
            if self.enable_qr:
                qr_result = self._detect_qr(detection_image, roi_mask, x_min, y_min, instance_id)
                if qr_result:
                    detections.append(qr_result)
                    if self.debug:
                        print(f"  [Instance {instance_id}] QR detected: ID={qr_result.marker_id}, conf={qr_result.confidence:.2f}")
            if self.enable_aruco:
                aruco_result = self._detect_aruco(detection_image, roi_mask, x_min, y_min, instance_id)
                if aruco_result:
                    detections.append(aruco_result)
                    if self.debug:
                        print(f"  [Instance {instance_id}] ArUco detected: ID={aruco_result.marker_id}, conf={aruco_result.confidence:.2f}")
        
        # Return best detection (highest confidence)
        if detections:
            best_detection = max(detections, key=lambda d: d.confidence)
            if best_detection.confidence >= self.min_confidence:
                if self.debug:
                    print(f"  [Instance {instance_id}] ✓ Best detection: {best_detection.marker_type} ID={best_detection.marker_id}")
                return best_detection
            elif self.debug:
                print(f"  [Instance {instance_id}] ✗ Detection below confidence threshold: {best_detection.confidence:.2f} < {self.min_confidence}")
        elif self.debug:
            print(f"  [Instance {instance_id}] ✗ No markers detected")
        
        return None
    
    def _save_debug_images(self, roi_image, roi_mask, masked_roi, instance_id):
        """Save debug images for troubleshooting"""
        try:
            from pathlib import Path
            debug_path = Path(self.debug_folder)
            
            # Ensure debug folder exists
            debug_path.mkdir(parents=True, exist_ok=True)
            
            # Save original ROI
            roi_file = debug_path / f"instance_{instance_id}_{self.debug_counter:03d}_roi.jpg"
            success1 = cv2.imwrite(str(roi_file), roi_image)
            
            # Save mask
            mask_file = debug_path / f"instance_{instance_id}_{self.debug_counter:03d}_mask.jpg"
            success2 = cv2.imwrite(str(mask_file), roi_mask)
            
            # Save masked ROI (what we search for markers in)
            masked_file = debug_path / f"instance_{instance_id}_{self.debug_counter:03d}_masked.jpg"
            success3 = cv2.imwrite(str(masked_file), masked_roi)
            
            if success1 and success2 and success3:
                print(f"  [Debug] Saved debug images to {debug_path}")
            else:
                print(f"  [Debug] WARNING: Failed to save some images (roi:{success1}, mask:{success2}, masked:{success3})")
            
            self.debug_counter += 1
        except Exception as e:
            print(f"  [Debug] ERROR saving debug images: {e}")
            import traceback
            traceback.print_exc()
    
    def _detect_aruco(
        self,
        roi_image: np.ndarray,
        roi_mask: np.ndarray,
        offset_x: int,
        offset_y: int,
        instance_id: Optional[int] = None,
        reject_multiple: bool = False
    ) -> Optional[MarkerDetection]:
        """
        Detect ArUco markers in ROI.
        
        Args:
            roi_image: ROI image (BGR)
            roi_mask: Binary mask for ROI
            offset_x: X offset to convert ROI coords to full image coords
            offset_y: Y offset to convert ROI coords to full image coords
            reject_multiple: If True, return None if multiple markers detected
            
        Returns:
            MarkerDetection if found, None otherwise
        """
        best_detection = None
        best_confidence = 0.0
        seen_markers = {}  # ID -> unique centers across dictionaries/parameter sets
        valid_markers_count = 0
        
        # Try each ArUco dictionary and parameter-bank detector.
        for dict_name, detector_entries in self.aruco_detectors.items():
            for detector_entry in detector_entries:
                detector = detector_entry['detector']
                try:
                    with self._aruco_lock:
                        corners, ids, rejected = detector.detectMarkers(roi_image)
                    
                    if ids is not None and len(ids) > 0:
                        # Check each detected marker
                        for i, marker_id in enumerate(ids):
                            marker_id_int = int(marker_id[0])
                            if not self._marker_id_allowed(marker_id_int):
                                continue

                            marker_corners = corners[i][0]  # Shape: (4, 2)
                            
                            # Check if marker is within the mask region
                            center_x = int(np.mean(marker_corners[:, 0]))
                            center_y = int(np.mean(marker_corners[:, 1]))
                            
                            if (0 <= center_y < roi_mask.shape[0] and 
                                0 <= center_x < roi_mask.shape[1] and
                                roi_mask[center_y, center_x] > 0):
                                
                                center = np.mean(marker_corners, axis=0)
                                previous_centers = seen_markers.setdefault(marker_id_int, [])
                                # Match the full-frame detector's duplicate rule.
                                if not any(np.linalg.norm(center - previous) < 5.0
                                           for previous in previous_centers):
                                    previous_centers.append(center)
                                    valid_markers_count += 1
                                
                                # If rejecting multiple and we found more than one, return None
                                if reject_multiple and valid_markers_count > 1:
                                    if self.debug and instance_id is not None:
                                        print(f"  [Instance {instance_id}] ✗ Multiple ArUco codes detected, rejecting")
                                    return None
                                
                                # Normalize confidence (0-1)
                                # Scale confidence so that even small markers (30x30) get reasonable scores
                                # A 30x30 marker (area ~900) should get ~0.4 confidence
                                # A 50x50 marker (area ~2500) should get ~0.7 confidence
                                area = cv2.contourArea(marker_corners)
                                confidence = min(1.0, np.sqrt(area) / 70.0)
                                
                                if confidence > best_confidence:
                                    # Adjust corners to full image coordinates
                                    full_corners = marker_corners.copy()
                                    full_corners[:, 0] += offset_x
                                    full_corners[:, 1] += offset_y
                                    
                                    center = (
                                        float(center_x + offset_x),
                                        float(center_y + offset_y)
                                    )
                                    
                                    best_detection = MarkerDetection(
                                        marker_type='aruco',
                                        marker_id=marker_id_int,
                                        confidence=confidence,
                                        corners=full_corners,
                                        dict_type=dict_name,
                                        center=center
                                    )
                                    best_confidence = confidence
                                    
                                    # Early exit if we found a high-confidence marker (but only if not rejecting multiple)
                                    if not reject_multiple and confidence > 0.9:
                                        return best_detection
                
                except Exception:
                    # Skip this detector if detection fails
                    continue
        
        return best_detection
    
    def _detect_qr(
        self,
        roi_image: np.ndarray,
        roi_mask: np.ndarray,
        offset_x: int,
        offset_y: int,
        instance_id: Optional[int] = None
    ) -> Optional[MarkerDetection]:
        """
        Detect QR codes in ROI.
        
        Args:
            roi_image: ROI image (BGR)
            roi_mask: Binary mask for ROI
            offset_x: X offset to convert ROI coords to full image coords
            offset_y: Y offset to convert ROI coords to full image coords
            
        Returns:
            MarkerDetection if found, None otherwise
        """
        if self.qr_detector is None:
            return None
        
        try:
            # Detect and decode QR code
            data, points, straight_qrcode = self.qr_detector.detectAndDecode(roi_image)
            
            if data and points is not None and len(points) > 0:
                # QR code found
                points = points[0]  # Shape: (4, 2)
                
                # Check if QR code center is within mask
                center_x = int(np.mean(points[:, 0]))
                center_y = int(np.mean(points[:, 1]))
                
                if (0 <= center_y < roi_mask.shape[0] and 
                    0 <= center_x < roi_mask.shape[1] and
                    roi_mask[center_y, center_x] > 0):
                    
                    # Calculate confidence based on QR code quality
                    # Successful decode = high confidence
                    confidence = 0.95  # QR codes either work or don't
                    
                    # Adjust corners to full image coordinates
                    full_corners = points.copy()
                    full_corners[:, 0] += offset_x
                    full_corners[:, 1] += offset_y
                    
                    center = (
                        float(center_x + offset_x),
                        float(center_y + offset_y)
                    )
                    
                    return MarkerDetection(
                        marker_type='qr',
                        marker_id=data,  # QR data as string
                        confidence=confidence,
                        corners=full_corners,
                        dict_type=None,
                        center=center
                    )
        
        except Exception as e:
            # QR detection failed
            pass
        
        return None
    
    def detect_in_annotations(
        self,
        image: np.ndarray,
        annotations: List[Dict[str, Any]]
    ) -> Dict[int, MarkerDetection]:
        """
        Detect markers in all annotations.
        
        Args:
            image: Full image (H, W, 3)
            annotations: List of annotation dicts with 'mask' field
            
        Returns:
            Dict mapping instance_id to MarkerDetection object
        """
        detections = {}
        
        for ann in annotations:
            if 'mask' not in ann:
                continue
            
            # Get instance ID
            instance_id = ann.get('mask_id', ann.get('instance_id', 0))
            if instance_id <= 0:
                continue
            
            # Try to detect marker in this mask
            detection = self.detect_in_mask(image, ann['mask'])
            
            if detection:
                detections[instance_id] = detection
                print(f"  Found {detection.marker_type} marker "
                      f"ID={detection.marker_id} "
                      f"(confidence={detection.confidence:.2f}) "
                      f"in instance {instance_id}")
        
        return detections
    
    def detect_aruco_in_bee_instances(
        self,
        image: np.ndarray,
        annotations: List[Dict[str, Any]],
        reject_multiple: bool = True
    ) -> Dict[int, MarkerDetection]:
        """
        Detect ArUco markers on the full image (or only around each bee's box when
        search_bee_crops is set), then match them to bee instances by box.
        Rejects instances with multiple ArUco codes detected.
        
        Args:
            image: Full image (H, W, 3)
            annotations: List of annotation dicts
            reject_multiple: Reject instances with multiple ArUco codes (default: True)
            
        Returns:
            Dict mapping instance_id to MarkerDetection object
        """
        detections = {}
        stats = {
            'total_bees': 0,
            'total_markers': 0,
            'detected': 0,
            'rejected_multiple': 0,
            'rejected_none': 0
        }
        
        if self.debug:
            print("[MarkerDetector] Starting ArUco detection on full image...")
            print(f"[MarkerDetector] Input: {len(annotations)} total annotation(s)")
        
        if self.debug:
            print(f"[ArUco Detection] Image shape: {image.shape if image is not None else 'None'}")
            print(f"[ArUco Detection] Total annotations: {len(annotations)}")
        
        # Filter bee annotations and build lookup structures
        bee_annotations = []
        for ann in annotations:
            if ann.get('category', 'bee') != 'bee':
                if self.debug:
                    print(f"  Skipping non-bee annotation: category={ann.get('category', 'bee')}")
                continue
            
            instance_id = ann.get('mask_id', ann.get('instance_id', 0))
            if instance_id <= 0:
                continue
            
            bbox = ann.get('bbox', None)
            if bbox is None or len(bbox) != 4:
                continue
            
            bee_annotations.append({
                'instance_id': instance_id,
                'bbox': bbox,
                'mask': ann.get('mask', None),
                'has_mask': 'mask' in ann and ann['mask'] is not None
            })
        
        stats['total_bees'] = len(bee_annotations)
        
        if self.debug:
            print(f"[ArUco Detection] Found {stats['total_bees']} bee annotation(s) to process")
        
        if stats['total_bees'] == 0:
            if self.debug:
                print("[MarkerDetector] No valid bee annotations found")
            return detections
        
        if self.debug:
            print(f"[MarkerDetector] Processing {stats['total_bees']} bee annotation(s)")
        
        # Step 1: Run ArUco detection on the full image once per configured detector.
        all_markers = []  # List of (marker_id, center, corners, dict_name)
        dicts_to_try = self.aruco_dicts_to_try
        
        if self.debug:
            print(f"[MarkerDetector] Available detectors: {list(self.aruco_detectors.keys())}")
            print(f"[MarkerDetector] Will try: {dicts_to_try}")

        aruco_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if self.search_bee_crops:
            # Only markers centred in a bee box can be matched below, so search only there.
            bank_results = self._detect_aruco_bank_in_boxes(
                aruco_image, [bee_ann['bbox'] for bee_ann in bee_annotations]
            )
        else:
            bank_results = self._detect_aruco_bank(aruco_image)

        for dict_name, detector_entry, corners, ids in bank_results:
            if ids is not None and len(ids) > 0:
                if self.debug:
                    label = detector_entry.get('label', '')
                    print(f"  {dict_name}/{label}: Found {len(ids)} marker(s) - IDs: {ids.flatten().tolist()}")

                for i, marker_id in enumerate(ids):
                    marker_id_int = int(marker_id[0])
                    if not self._marker_id_allowed(marker_id_int):
                        continue

                    marker_corners = corners[i][0]  # Shape: (4, 2)
                    center = marker_corners.mean(axis=0)

                    # Calculate confidence
                    area = cv2.contourArea(marker_corners)
                    confidence = min(1.0, np.sqrt(area) / 70.0)

                    all_markers.append({
                        'marker_id': marker_id_int,
                        'center': center,
                        'corners': marker_corners,
                        'dict_name': dict_name,
                        'param_label': detector_entry.get('label', ''),
                        'confidence': confidence
                    })
        
        stats['total_markers'] = len(all_markers)
        
        # Deduplicate markers (same marker detected by multiple dictionaries)
        # Group by marker_id and keep only unique positions
        unique_markers = []
        seen_markers = {}  # marker_id -> list of (center, marker_dict)
        
        for marker in all_markers:
            marker_id = marker['marker_id']
            center = marker['center']
            
            if marker_id not in seen_markers:
                seen_markers[marker_id] = []
            
            # Check if we've seen this marker at this position before
            is_duplicate = False
            for idx, (existing_center, existing_marker) in enumerate(seen_markers[marker_id]):
                # If centers are within 5 pixels, it's the same marker
                dist = np.linalg.norm(center - existing_center)
                if dist < 5.0:
                    # It's a duplicate - keep the one with higher confidence
                    if marker['confidence'] > existing_marker['confidence']:
                        # Replace with higher confidence version
                        for unique_idx, unique_marker in enumerate(unique_markers):
                            if unique_marker is existing_marker:
                                unique_markers[unique_idx] = marker
                                break
                        seen_markers[marker_id][idx] = (center, marker)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_markers.append(marker)
                seen_markers[marker_id].append((center, marker))
        
        if self.debug:
            print(f"\n[MarkerDetector] Detected {len(all_markers)} marker(s) total in full image")
            print(f"[MarkerDetector] After deduplication: {len(unique_markers)} unique marker(s)")
            unique_ids = sorted(set(m['marker_id'] for m in unique_markers))
            print(f"[MarkerDetector] Unique marker IDs: {unique_ids}")
            print(f"[MarkerDetector] Matching markers to {len(bee_annotations)} bee instance(s)...")
        
        # Use deduplicated markers from here on
        all_markers = unique_markers
        stats['total_markers'] = len(all_markers)
        
        # Step 2: Match each marker to bee instances
        # Group markers by bee instance
        bee_markers = {}  # instance_id -> list of markers
        
        for marker in all_markers:
            cx, cy = marker['center']
            
            # Check which bee(s) this marker falls within
            for bee_ann in bee_annotations:
                instance_id = bee_ann['instance_id']
                bbox = bee_ann['bbox']
                x, y, w, h = bbox
                
                # Check if marker center is in bbox (with small tolerance for edge cases)
                if x <= cx <= (x + w) and y <= cy <= (y + h):
                    # Prefer segmentation evidence when available, but allow bbox fallback.
                    # Tight bee masks can exclude the tag even when the marker belongs to
                    # the bee, so the whole marker does not need to be inside the mask.
                    if bee_ann['has_mask']:
                        mask = bee_ann['mask']
                        cy_int, cx_int = int(cy), int(cx)
                        
                        # Check if center is in mask
                        center_in_mask = self._mask_has(mask, cy_int, cx_int)
                        
                        # If center is not in mask, check if any corner is
                        # This handles edge cases where marker is at boundary
                        marker_in_instance = center_in_mask
                        if not center_in_mask:
                            corners = marker['corners']
                            for corner in corners:
                                corner_x, corner_y = int(corner[0]), int(corner[1])
                                if self._mask_has(mask, corner_y, corner_x):
                                    marker_in_instance = True
                                    break
                        
                        if instance_id not in bee_markers:
                            bee_markers[instance_id] = []
                        bee_markers[instance_id].append(marker)

                        if self.debug:
                            if center_in_mask:
                                match_type = "segmentation center"
                            elif marker_in_instance:
                                match_type = "segmentation corner"
                            else:
                                match_type = "bbox fallback"
                            print(f"  ✓ Marker {marker['marker_id']} matched to Instance {instance_id} (via {match_type})")
                    else:
                        # No mask, just use bbox
                        if instance_id not in bee_markers:
                            bee_markers[instance_id] = []
                        bee_markers[instance_id].append(marker)
                        
                        if self.debug:
                            print(f"  ✓ Marker {marker['marker_id']} matched to Instance {instance_id} (in bbox)")
        
        # Step 3: Process matches and apply reject_multiple rule
        for instance_id, markers in bee_markers.items():
            if len(markers) == 0:
                continue
            elif len(markers) == 1:
                # Single marker - create MarkerDetection
                marker = markers[0]
                detections[instance_id] = MarkerDetection(
                    marker_type='aruco',
                    marker_id=marker['marker_id'],
                    confidence=marker['confidence'],
                    corners=marker['corners'],
                    dict_type=marker['dict_name'],
                    center=tuple(marker['center'])
                )
                stats['detected'] += 1
                
                if self.debug:
                    print(f"  [Instance {instance_id}] ✓ ArUco ID={marker['marker_id']} assigned (conf={marker['confidence']:.2f})")
            else:
                # Multiple markers in same bee
                if reject_multiple:
                    stats['rejected_multiple'] += 1
                    marker_ids = [m['marker_id'] for m in markers]
                    if self.debug:
                        print(f"  [Instance {instance_id}] ✗ REJECTED: {len(markers)} markers detected (IDs: {marker_ids})")
                        for m in markers:
                            print(f"    - ArUco {m['marker_id']} at ({m['center'][0]:.1f}, {m['center'][1]:.1f}), conf={m['confidence']:.2f}")
                else:
                    # Take the best (highest confidence)
                    best_marker = max(markers, key=lambda m: m['confidence'])
                    detections[instance_id] = MarkerDetection(
                        marker_type='aruco',
                        marker_id=best_marker['marker_id'],
                        confidence=best_marker['confidence'],
                        corners=best_marker['corners'],
                        dict_type=best_marker['dict_name'],
                        center=tuple(best_marker['center'])
                    )
                    stats['detected'] += 1
                    
                    if self.debug:
                        print(f"  [Instance {instance_id}] ✓ Best marker {best_marker['marker_id']} selected from {len(markers)} (conf={best_marker['confidence']:.2f})")
        
        # Count bees with no markers
        stats['rejected_none'] = stats['total_bees'] - stats['detected'] - stats['rejected_multiple']
        
        # Print summary
        if self.debug:
            print(f"\n[MarkerDetector] Detection complete:")
            print(f"  Total markers in image: {stats['total_markers']}")
            print(f"  Total bees: {stats['total_bees']}")
            print(f"  ArUco codes matched: {stats['detected']}")
            print(f"  Rejected (multiple codes): {stats['rejected_multiple']}")
            print(f"  Bees with no markers: {stats['rejected_none']}")
        
        return detections
