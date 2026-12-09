"""
Video-specific ArUco parameter bank optimization.

The optimizer samples frames from one video, evaluates a grid of OpenCV ArUco
DetectorParameters, then keeps a compact bank of whole parameter sets that
cover different sampled-frame conditions.
"""

from __future__ import annotations

import csv
import concurrent.futures
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np


ARUCO_DICTIONARIES = {
    "4x4_50": cv2.aruco.DICT_4X4_50,
    "4x4_100": cv2.aruco.DICT_4X4_100,
    "4x4_250": cv2.aruco.DICT_4X4_250,
    "4x4_1000": cv2.aruco.DICT_4X4_1000,
    "5x5_50": cv2.aruco.DICT_5X5_50,
    "5x5_100": cv2.aruco.DICT_5X5_100,
    "5x5_250": cv2.aruco.DICT_5X5_250,
    "5x5_1000": cv2.aruco.DICT_5X5_1000,
    "6x6_50": cv2.aruco.DICT_6X6_50,
    "6x6_100": cv2.aruco.DICT_6X6_100,
    "6x6_250": cv2.aruco.DICT_6X6_250,
    "6x6_1000": cv2.aruco.DICT_6X6_1000,
    "7x7_50": cv2.aruco.DICT_7X7_50,
    "7x7_100": cv2.aruco.DICT_7X7_100,
    "7x7_250": cv2.aruco.DICT_7X7_250,
    "7x7_1000": cv2.aruco.DICT_7X7_1000,
}

OPTIMIZED_ARUCO_PARAM_KEYS = (
    "minMarkerPerimeterRate",
    "maxMarkerPerimeterRate",
    "adaptiveThreshWinSizeMin",
    "adaptiveThreshWinSizeMax",
    "adaptiveThreshWinSizeStep",
    "polygonalApproxAccuracyRate",
    "adaptiveThreshConstant",
)

PROFILE_PARAMETER_SPACE = {
    "quick": {
        "minMarkerPerimeterRate": [0.015, 0.02, 0.03],
        "maxMarkerPerimeterRate": [4.0],
        "adaptiveThreshWinSizeMin": [3, 5],
        "adaptiveThreshWinSizeMax": [23, 31],
        "adaptiveThreshWinSizeStep": [2, 4],
        "polygonalApproxAccuracyRate": [0.05, 0.08],
        "adaptiveThreshConstant": [7],
    },
    "balanced": {
        "minMarkerPerimeterRate": [0.01, 0.015, 0.02, 0.03],
        "maxMarkerPerimeterRate": [4.0],
        "adaptiveThreshWinSizeMin": [3, 5, 7],
        "adaptiveThreshWinSizeMax": [21, 31, 41],
        "adaptiveThreshWinSizeStep": [2, 4],
        "polygonalApproxAccuracyRate": [0.04, 0.06, 0.08],
        "adaptiveThreshConstant": [7],
    },
    "deep": {
        "minMarkerPerimeterRate": [0.008, 0.012, 0.016, 0.02, 0.03],
        "maxMarkerPerimeterRate": [4.0],
        "adaptiveThreshWinSizeMin": [3, 5, 7],
        "adaptiveThreshWinSizeMax": [21, 31, 41],
        "adaptiveThreshWinSizeStep": [2, 4],
        "polygonalApproxAccuracyRate": [0.04, 0.05, 0.06, 0.08],
        "adaptiveThreshConstant": [5, 7],
    },
    "daily": {
        "minMarkerPerimeterRate": [0.019153],
        "maxMarkerPerimeterRate": [0.052808],
        "adaptiveThreshWinSizeMin": [3, 5],
        "adaptiveThreshWinSizeMax": [29, 36, 41, 57, 73, 81, 105, 127, 151],
        "adaptiveThreshWinSizeStep": [2, 3],
        "polygonalApproxAccuracyRate": [0.06, 0.08],
        "adaptiveThreshConstant": [1, 3, 5, 7, 9, 11],
    },
}

ProgressCallback = Callable[[int, int, Dict], None]
StopCallback = Callable[[], bool]


@dataclass
class ArucoCandidate:
    rank: int
    score: float
    params: Dict[str, float | int]
    mean_detected: float
    mean_decoded: float
    mean_filtered: float
    mean_rejected: float
    std_detected: float
    stability: float
    unique_ids: int
    coverage_frames: int
    eval_fps: float
    runtime_seconds: float
    frame_detected_counts: List[int]


@dataclass
class ArucoOptimizationResult:
    created_at: str
    video_path: str
    dictionary: str
    profile: str
    sampled_frame_indices: List[int]
    parameter_combinations_total: int
    combinations_evaluated: int
    workers: int
    output_dir: str
    summary_json_path: str
    candidates_csv_path: str
    parameter_bank: List[Dict[str, float | int]]
    selected_candidates: List[ArucoCandidate]
    top_candidates: List[ArucoCandidate]
    sampled_frames: List[str] = field(default_factory=list)  # "video name#frame index"
    tuning_videos: List[str] = field(default_factory=list)
    tag_size: Optional[Dict] = None  # automatic tag-size measurement, when used
    frames_left_out_for_brightness: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict:
        payload = asdict(self)
        payload["selected_candidates"] = [asdict(item) for item in self.selected_candidates]
        payload["top_candidates"] = [asdict(item) for item in self.top_candidates]
        return payload


def normalize_dictionary_name(dictionary_name: str) -> str:
    raw = str(dictionary_name or "").strip()
    if raw.startswith("DICT_"):
        raw = raw[5:]
    key = raw.lower()
    if key not in ARUCO_DICTIONARIES:
        raise ValueError(f"Unsupported ArUco dictionary: {dictionary_name}")
    return key


def load_tag_ids(path: str | Path) -> Set[int]:
    tag_path = Path(path).expanduser()
    if not tag_path.exists():
        raise FileNotFoundError(f"Tag list does not exist: {tag_path}")

    text = tag_path.read_text().strip()
    if not text:
        return set()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, list):
        return {int(item) for item in payload}
    if isinstance(payload, dict):
        for key in (
            "tag_ids",
            "allowed_tag_ids",
            "excluded_tag_ids",
            "exclude_tag_ids",
            "blocked_tag_ids",
            "ids",
            "tags",
        ):
            value = payload.get(key)
            if isinstance(value, list):
                return {int(item) for item in value}

    out = set()
    for token in text.replace(",", "\n").replace("\t", "\n").splitlines():
        token = token.strip()
        if not token:
            continue
        try:
            out.add(int(token))
        except ValueError:
            continue
    return out


# Tuning frames whose mean brightness is further than this from the video's typical frame are
# left out, e.g. while a camera's exposure settles at the start of a recording (2021 MJPEGs take
# up to ~23 frames and start 5-15% off).
STEADY_BRIGHTNESS_TOLERANCE = 0.03

# Automatic tag-size cap: the largest tag seen, ignoring sizes beyond 1.5x the median (likely
# misreads), plus the same 10% margin as the manual tag measurement. Needs this many tags.
AUTO_TAG_SIZE_MARGIN = 1.10
AUTO_TAG_SIZE_OUTLIER_FACTOR = 1.5
AUTO_TAG_SIZE_MIN_TAGS = 10


def _gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _video_frame_count(video_path: Path) -> Tuple[int, bool]:
    """Frame count, and whether the container reported it (so frames can be reached by seeking).

    Raw MJPEG files report nonsense (a huge negative count); those are counted by reading."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for ArUco optimization: {video_path}")
    try:
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if reported > 0:
            return reported, True
        count = 0
        while cap.grab():
            count += 1
        return count, False
    finally:
        cap.release()


def _read_frames(video_path: Path, indices: Sequence[int], seekable: bool) -> Dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = {}
    try:
        if seekable:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames[int(index)] = _gray(frame)
        else:
            wanted = set(int(index) for index in indices)
            index = 0
            while wanted and cap.grab():
                if index in wanted:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        frames[index] = _gray(frame)
                    wanted.discard(index)
                index += 1
    finally:
        cap.release()
    return frames


def _choose_steady_frames(frames: Dict[int, np.ndarray], count: int) -> Tuple[List[int], List[int]]:
    """Pick `count` frames spread through the candidates, skipping frames whose brightness is off
    the typical (median) level. Returns (chosen, left out for brightness)."""
    indices = sorted(frames)
    level = {index: float(frames[index][::8, ::8].mean()) for index in indices}
    typical = float(np.median(list(level.values())))
    tolerance = STEADY_BRIGHTNESS_TOLERANCE * max(typical, 1.0)
    steady = [index for index in indices if abs(level[index] - typical) <= tolerance]
    wanted = min(count, len(indices))
    if len(steady) < wanted:
        steady = sorted(sorted(indices, key=lambda index: abs(level[index] - typical))[:wanted])
    if len(steady) > wanted:
        # The middle of each of `wanted` equal stretches of the steady frames.
        steady = [steady[int((part + 0.5) * len(steady) / wanted)] for part in range(wanted)]
    skipped = [index for index in indices if abs(level[index] - typical) > tolerance]
    return steady, skipped


def sample_video_frames(
    video_path: Path,
    sample_count: int,
    details: Optional[Dict] = None,
) -> Tuple[List[np.ndarray], List[int], int]:
    """Gray frames spread evenly through the video, avoiding frames of unusual brightness.

    Twice as many candidates as needed are read; frames more than 3% off the typical
    brightness are left out, and the rest are thinned evenly. `details`, if given, receives
    the frame count and the frames left out."""
    total_frames, seekable = _video_frame_count(Path(video_path))
    if total_frames <= 0:
        raise RuntimeError(f"No readable frames sampled from: {video_path}")
    sample_count = max(1, int(sample_count))
    candidate_count = min(total_frames, max(2 * sample_count, 6))
    candidates = sorted(set(int(round(value)) for value in np.linspace(0, total_frames - 1, candidate_count)))
    frames = _read_frames(Path(video_path), candidates, seekable)
    if not frames:
        raise RuntimeError(f"No readable frames sampled from: {video_path}")
    chosen, skipped = _choose_steady_frames(frames, sample_count)
    if details is not None:
        details.update({'frame_count': total_frames, 'frame_count_reported': seekable,
                        'skipped_for_brightness': skipped})
    return [frames[index] for index in chosen], chosen, total_frames


def sample_frames_across_videos(
    video_paths: Sequence[Path],
    sample_count: int,
) -> Tuple[List[np.ndarray], List[Tuple[str, int]]]:
    """`sample_count` frames from videos spread evenly through the list (sorted by name, which
    is recording order for time-stamped names), chosen within each video as in
    sample_video_frames. A video that can't be read is replaced by the next unused one."""
    videos = sorted((Path(path) for path in video_paths), key=lambda path: path.name)
    if not videos:
        raise RuntimeError("No videos to sample ArUco tuning frames from.")
    sample_count = max(1, int(sample_count))
    picks = min(len(videos), sample_count)
    order = [videos[i] for i in sorted(set(int(round(v)) for v in np.linspace(0, len(videos) - 1, picks)))]
    order += [video for video in videos if video not in order]
    per_video = int(np.ceil(sample_count / picks))
    frames, sources = [], []
    for video in order:
        remaining = sample_count - len(frames)
        if remaining <= 0:
            break
        try:
            video_frames, indices, _ = sample_video_frames(video, min(per_video, remaining))
        except RuntimeError:
            continue
        frames += video_frames
        sources += [(video.name, index) for index in indices]
    if not frames:
        raise RuntimeError("No readable frames in any of the videos to tune ArUco on.")
    return frames, sources


def measure_tag_perimeter_rates(
    frames: Sequence[np.ndarray],
    dictionary_key: str,
    parameter_space: Dict[str, Sequence[float | int]],
    allowed_tag_ids: Optional[Set[int]] = None,
    excluded_tag_ids: Optional[Set[int]] = None,
    workers: int = 1,
) -> List[float]:
    """Perimeter rates (corner perimeter / longest frame side) of tags decoded with no upper size
    limit, once per tag per frame. Uses the sweep's smallest, middle and largest threshold window
    with its middle threshold constant."""
    base = {key: values[0] for key, values in parameter_space.items() if values}
    windows = sorted(set(parameter_space.get("adaptiveThreshWinSizeMax", [23])))
    constants = sorted(parameter_space.get("adaptiveThreshConstant", [7]))
    base["adaptiveThreshConstant"] = constants[len(constants) // 2]
    base["maxMarkerPerimeterRate"] = 4.0
    win_min = int(base.get("adaptiveThreshWinSizeMin", 3))
    settings = [
        {**base, "adaptiveThreshWinSizeMax": window}
        for window in sorted({windows[0], windows[len(windows) // 2], windows[-1]})
        if window > win_min
    ] or [{**base, "adaptiveThreshWinSizeMax": win_min + 2}]
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[dictionary_key])

    def detect(job):
        frame_index, params = job
        detector = cv2.aruco.ArucoDetector(dictionary, _detector_params_from_dict(params))
        frame = frames[frame_index]
        corners, ids, _ = detector.detectMarkers(frame)
        found = []
        if ids is not None:
            for corner, marker_id in zip(corners, ids.ravel().tolist()):
                marker_id = int(marker_id)
                if excluded_tag_ids and marker_id in excluded_tag_ids:
                    continue
                if allowed_tag_ids is not None and marker_id not in allowed_tag_ids:
                    continue
                points = np.asarray(corner, dtype=np.float32).reshape(-1, 2)
                found.append((frame_index, marker_id, points.mean(axis=0),
                              _corner_perimeter_rate(points, frame.shape[1], frame.shape[0])))
        return found

    jobs = [(frame_index, params) for frame_index in range(len(frames)) for params in settings]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(jobs)))) as executor:
        results = list(executor.map(detect, jobs))
    tags = []  # (frame, id, centre, rate): the same tag seen by several settings counts once
    for found in results:
        for frame_index, marker_id, centre, rate in found:
            if not any(f == frame_index and i == marker_id and np.hypot(*(c - centre)) < 5 for f, i, c, _ in tags):
                tags.append((frame_index, marker_id, centre, rate))
    return [rate for *_, rate in tags]


def automatic_max_perimeter_rate(rates: Sequence[float]) -> Optional[float]:
    """Largest plausible tag perimeter rate plus a 10% margin, or None with too few tags."""
    if len(rates) < AUTO_TAG_SIZE_MIN_TAGS:
        return None
    typical = float(np.median(rates))
    plausible = [rate for rate in rates if rate <= AUTO_TAG_SIZE_OUTLIER_FACTOR * typical]
    return round(max(plausible) * AUTO_TAG_SIZE_MARGIN, 6)


def parameter_space(
    profile: str,
    sweep_overrides: Optional[Dict[str, Sequence[float | int]]] = None,
) -> Dict[str, List[float | int]]:
    """The profile's values for each swept parameter, with any overrides applied."""
    profile_key = str(profile or "daily").strip().lower()
    if profile_key not in PROFILE_PARAMETER_SPACE:
        raise ValueError(f"profile must be one of {sorted(PROFILE_PARAMETER_SPACE)}")

    space = {key: list(values) for key, values in PROFILE_PARAMETER_SPACE[profile_key].items()}
    for key, values in (sweep_overrides or {}).items():
        if key not in OPTIMIZED_ARUCO_PARAM_KEYS:
            raise ValueError(f"Unsupported ArUco sweep key: {key}")
        parsed = []
        for value in values:
            if key in {"minMarkerPerimeterRate", "maxMarkerPerimeterRate", "polygonalApproxAccuracyRate"}:
                parsed.append(round(float(value), 6))
            else:
                parsed.append(int(value))
        if parsed:
            space[key] = sorted(set(parsed))
    return space


def build_parameter_grid(
    profile: str,
    sweep_overrides: Optional[Dict[str, Sequence[float | int]]] = None,
    max_combinations: Optional[int] = None,
) -> List[Dict[str, float | int]]:
    space = parameter_space(profile, sweep_overrides)
    keys = list(space.keys())
    grid = []

    def walk(index: int, current: Dict[str, float | int]) -> None:
        if index >= len(keys):
            params = dict(current)
            if float(params["maxMarkerPerimeterRate"]) <= float(params["minMarkerPerimeterRate"]):
                return
            if int(params["adaptiveThreshWinSizeMin"]) >= int(params["adaptiveThreshWinSizeMax"]):
                return
            if int(params["adaptiveThreshWinSizeStep"]) <= 0:
                return
            grid.append(params)
            return
        key = keys[index]
        for value in space[key]:
            current[key] = value
            walk(index + 1, current)

    walk(0, {})

    if not grid:
        raise RuntimeError("ArUco parameter grid is empty after validation.")

    grid = _limit_parameter_grid(grid, max_combinations)
    return grid


def _limit_parameter_grid(
    param_grid: Sequence[Dict[str, float | int]],
    max_combinations: Optional[int],
) -> List[Dict[str, float | int]]:
    """Evenly thin the deterministic grid so capped sweeps keep broad coverage."""
    grid = list(param_grid)
    if max_combinations is None or int(max_combinations) <= 0:
        return grid

    max_count = int(max_combinations)
    if len(grid) <= max_count:
        return grid
    if max_count == 1:
        return [grid[0]]

    selected_indices = []
    used = set()
    span = len(grid) - 1
    for idx in range(max_count):
        selected = int(round((idx * span) / float(max_count - 1)))
        while selected in used and selected < len(grid) - 1:
            selected += 1
        while selected in used and selected > 0:
            selected -= 1
        if selected in used:
            continue
        used.add(selected)
        selected_indices.append(selected)

    cursor = 0
    while len(selected_indices) < max_count and cursor < len(grid):
        if cursor not in used:
            selected_indices.append(cursor)
            used.add(cursor)
        cursor += 1

    return [grid[index] for index in sorted(selected_indices[:max_count])]


def _resolve_worker_count(requested_workers: Optional[int], total_candidates: int) -> int:
    """Resolve requested optimizer worker count to a bounded positive integer."""
    if total_candidates <= 0:
        return 1

    if requested_workers is not None:
        workers = int(requested_workers)
        if workers <= 0:
            raise ValueError("workers must be >= 1")
    else:
        cpu_count = os.cpu_count() or 1
        workers = cpu_count if cpu_count <= 2 else min(12, cpu_count - 1)

    return max(1, min(workers, total_candidates))


def _detector_params_from_dict(params: Dict[str, float | int]) -> cv2.aruco.DetectorParameters:
    detector_params = cv2.aruco.DetectorParameters()
    for key, value in params.items():
        if hasattr(detector_params, key):
            setattr(detector_params, key, value)
    return detector_params


def _corner_perimeter_rate(corner: np.ndarray, frame_width: int, frame_height: int) -> float:
    points = np.asarray(corner, dtype=np.float32).reshape(-1, 2)
    if len(points) < 4:
        return 0.0
    perimeter = float(cv2.arcLength(points, True))
    # Match OpenCV's candidate-size thresholds and manual corner measurements.
    return perimeter / float(max(1, frame_width, frame_height))


def _evaluate_candidate(
    params: Dict[str, float | int],
    frames: Sequence[np.ndarray],
    dictionary_key: str,
    allowed_tag_ids: Optional[Set[int]],
    excluded_tag_ids: Optional[Set[int]],
    expected_tags: Optional[float],
) -> ArucoCandidate:
    detector_params = _detector_params_from_dict(params)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[dictionary_key])
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)

    detected_counts = []
    decoded_counts = []
    filtered_counts = []
    rejected_counts = []
    stability_scores = []
    unique_ids = set()
    previous_ids = set()
    start = time.perf_counter()

    for frame in frames:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_height, frame_width = gray.shape[:2]
        corners, ids, rejected = detector.detectMarkers(gray)

        decoded = 0
        filtered = 0
        valid_ids = set()
        if ids is not None and len(ids) > 0:
            for corner, raw_marker_id in zip(corners, ids.flatten().tolist()):
                marker_id = int(raw_marker_id)
                decoded += 1
                if excluded_tag_ids is not None and marker_id in excluded_tag_ids:
                    filtered += 1
                    continue
                if allowed_tag_ids is not None and marker_id not in allowed_tag_ids:
                    filtered += 1
                    continue

                min_rate = float(params.get("minMarkerPerimeterRate", 0.0) or 0.0)
                max_rate = float(params.get("maxMarkerPerimeterRate", 4.0) or 4.0)
                perimeter_rate = _corner_perimeter_rate(corner, frame_width, frame_height)
                if perimeter_rate < min_rate or perimeter_rate > max_rate:
                    filtered += 1
                    continue
                valid_ids.add(marker_id)

        detected_counts.append(len(valid_ids))
        decoded_counts.append(decoded)
        filtered_counts.append(filtered)
        rejected_counts.append(len(rejected) if rejected is not None else 0)
        unique_ids.update(valid_ids)

        union = previous_ids | valid_ids
        stability_scores.append(len(previous_ids & valid_ids) / len(union) if union else 1.0)
        previous_ids = valid_ids

    runtime = max(1e-9, time.perf_counter() - start)
    mean_detected = float(np.mean(detected_counts)) if detected_counts else 0.0
    mean_decoded = float(np.mean(decoded_counts)) if decoded_counts else 0.0
    mean_filtered = float(np.mean(filtered_counts)) if filtered_counts else 0.0
    mean_rejected = float(np.mean(rejected_counts)) if rejected_counts else 0.0
    std_detected = float(np.std(detected_counts)) if detected_counts else 0.0
    stability = float(np.mean(stability_scores)) if stability_scores else 0.0
    coverage_target = 1.0 if not expected_tags else max(1.0, min(float(expected_tags), mean_detected or float(expected_tags)))
    coverage_frames = sum(1 for count in detected_counts if count >= coverage_target)
    eval_fps = len(frames) / runtime

    score = mean_detected
    score += 0.15 * coverage_frames
    score += 0.10 * stability
    score += 0.05 * min(eval_fps, 90.0) / 90.0
    score -= 0.01 * std_detected
    score -= 0.005 * mean_rejected
    score -= 0.10 * mean_filtered
    if expected_tags:
        score -= 0.10 * abs(mean_detected - float(expected_tags)) / float(expected_tags)

    return ArucoCandidate(
        rank=0,
        score=float(score),
        params=dict(params),
        mean_detected=mean_detected,
        mean_decoded=mean_decoded,
        mean_filtered=mean_filtered,
        mean_rejected=mean_rejected,
        std_detected=std_detected,
        stability=stability,
        unique_ids=len(unique_ids),
        coverage_frames=int(coverage_frames),
        eval_fps=float(eval_fps),
        runtime_seconds=float(runtime),
        frame_detected_counts=[int(count) for count in detected_counts],
    )


def _params_key(params: Dict[str, float | int]) -> Tuple[Tuple[str, float | int], ...]:
    return tuple(sorted(params.items()))


def _select_parameter_bank(candidates: List[ArucoCandidate], bank_size: int) -> List[ArucoCandidate]:
    if not candidates:
        return []

    target_counts = [
        max(candidate.frame_detected_counts[index] for candidate in candidates)
        for index in range(len(candidates[0].frame_detected_counts))
    ]
    selected = []
    selected_keys = set()
    current_counts = [0 for _ in target_counts]

    ranked = sorted(
        candidates,
        key=lambda item: (item.score, item.mean_detected, item.stability, item.coverage_frames, -item.mean_rejected, item.eval_fps),
        reverse=True,
    )

    while len(selected) < max(1, bank_size):
        best_candidate = None
        best_gain = float("-inf")
        for candidate in ranked:
            key = _params_key(candidate.params)
            if key in selected_keys:
                continue
            gain = 0.0
            for index, count in enumerate(candidate.frame_detected_counts):
                target = target_counts[index]
                if target <= 0:
                    target = max(count, 1)
                gain += max(0, min(count, target) - min(current_counts[index], target))
            gain += 0.01 * candidate.score
            if gain > best_gain:
                best_gain = gain
                best_candidate = candidate

        if best_candidate is None:
            break
        selected.append(best_candidate)
        selected_keys.add(_params_key(best_candidate.params))
        current_counts = [
            max(current_counts[index], count)
            for index, count in enumerate(best_candidate.frame_detected_counts)
        ]

        if best_gain <= 0 and len(selected) >= 1:
            break

    return selected


def optimize_aruco_parameter_bank(
    video_path: str | Path,
    output_dir: str | Path,
    dictionary_name: str = "4x4_100",
    profile: str = "daily",
    sample_frames: int = 12,
    max_combinations: int = 750,
    bank_size: int = 5,
    expected_tags: Optional[float] = None,
    allowed_tag_ids: Optional[Iterable[int]] = None,
    excluded_tag_ids: Optional[Iterable[int]] = None,
    sweep_overrides: Optional[Dict[str, Sequence[float | int]]] = None,
    workers: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
    stop_requested: Optional[StopCallback] = None,
    tuning_videos: Optional[Sequence[str | Path]] = None,
    run_name: Optional[str] = None,
    auto_tag_size: bool = False,
    log_callback: Optional[Callable[[str], None]] = None,
) -> ArucoOptimizationResult:
    """Tune a parameter bank on frames from `video_path`, or from `tuning_videos` when given
    (one bank for several videos, e.g. a colony-day folder). With `auto_tag_size`, the largest
    tag size allowed (maxMarkerPerimeterRate) is measured from the sampled frames first."""
    resolved_video = Path(video_path).expanduser().resolve()
    dictionary_key = normalize_dictionary_name(dictionary_name)
    log = log_callback or (lambda message: None)
    sample_details: Dict = {}
    if tuning_videos and len(tuning_videos) > 1:
        frames, sources = sample_frames_across_videos(
            [Path(path).expanduser().resolve() for path in tuning_videos], max(1, int(sample_frames)))
        frame_indices = [index for _, index in sources]
        log(f"    Tuning on {len(frames)} frames from {len({name for name, _ in sources})} "
            f"of {len(tuning_videos)} videos")
    else:
        frames, frame_indices, _total_frames = sample_video_frames(
            resolved_video, max(1, int(sample_frames)), details=sample_details)
        sources = [(resolved_video.name, index) for index in frame_indices]
        skipped = sample_details.get('skipped_for_brightness') or []
        log(f"    Tuning on frames {frame_indices} of {sample_details.get('frame_count')}"
            + (f"; left out {len(skipped)} of different brightness ({skipped})" if skipped else ""))
    allowed_ids = {int(item) for item in allowed_tag_ids} if allowed_tag_ids else None
    excluded_ids = {int(item) for item in excluded_tag_ids} if excluded_tag_ids else None

    tag_size = None
    if auto_tag_size:
        space = parameter_space(profile, sweep_overrides)
        rates = measure_tag_perimeter_rates(frames, dictionary_key, space, allowed_ids, excluded_ids,
                                            workers=_resolve_worker_count(workers, 3 * len(frames)))
        cap = automatic_max_perimeter_rate(rates)
        frame_max = max(frames[0].shape[:2])
        configured = max(float(value) for value in space["maxMarkerPerimeterRate"])
        typical = float(np.median(rates)) if rates else 0.0
        plausible = [rate for rate in rates if rate <= AUTO_TAG_SIZE_OUTLIER_FACTOR * typical]
        tag_size = {
            'tags_measured': len(rates),
            'median_side_px': round(typical * frame_max / 4, 1) if rates else None,
            'largest_side_px': round(max(plausible) * frame_max / 4, 1) if plausible else None,
            'ignored_as_too_large': len(rates) - len(plausible),
            'configured_max_perimeter_rate': configured,
            'max_perimeter_rate': cap,
        }
        if cap is None:
            log(f"    Tag size: only {len(rates)} tags found (need {AUTO_TAG_SIZE_MIN_TAGS}); "
                f"keeping the configured max perimeter {configured}")
        elif cap <= min(float(value) for value in space["minMarkerPerimeterRate"]):
            tag_size['max_perimeter_rate'] = None
            log(f"    Tag size: measured max perimeter {cap} is not above the minimum; keeping {configured}")
        else:
            sweep_overrides = {**(sweep_overrides or {}), "maxMarkerPerimeterRate": [cap]}
            ignored = tag_size['ignored_as_too_large']
            log(f"    Tag size: {len(rates)} tags, median side {tag_size['median_side_px']} px, largest "
                f"{tag_size['largest_side_px']} px"
                + (f" (ignored {ignored} over 1.5x the median)" if ignored else "")
                + f"; max perimeter {cap} (configured {configured})")
    grid = build_parameter_grid(profile, sweep_overrides=sweep_overrides, max_combinations=max_combinations)

    evaluated = []
    total = len(grid)
    resolved_workers = _resolve_worker_count(workers, total)
    completed = 0

    def should_stop() -> bool:
        return bool(stop_requested and stop_requested())

    def register_candidate(candidate: ArucoCandidate):
        nonlocal completed
        evaluated.append(candidate)
        completed += 1
        if progress_callback:
            progress_callback(completed, total, asdict(candidate))

    if resolved_workers == 1:
        for params in grid:
            if should_stop():
                break
            candidate = _evaluate_candidate(
                params=params,
                frames=frames,
                dictionary_key=dictionary_key,
                allowed_tag_ids=allowed_ids,
                excluded_tag_ids=excluded_ids,
                expected_tags=expected_tags,
            )
            register_candidate(candidate)
    else:
        cursor = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=resolved_workers) as executor:
            while cursor < total:
                if should_stop():
                    break

                batch = grid[cursor : cursor + resolved_workers]
                cursor += len(batch)
                futures = [
                    executor.submit(
                        _evaluate_candidate,
                        params=params,
                        frames=frames,
                        dictionary_key=dictionary_key,
                        allowed_tag_ids=allowed_ids,
                        excluded_tag_ids=excluded_ids,
                        expected_tags=expected_tags,
                    )
                    for params in batch
                ]

                for future in concurrent.futures.as_completed(futures):
                    candidate = future.result()
                    register_candidate(candidate)

                if should_stop():
                    break

    if not evaluated:
        raise RuntimeError("ArUco optimization stopped before any candidates completed.")

    evaluated.sort(
        key=lambda item: (item.score, item.mean_detected, item.stability, item.coverage_frames, -item.mean_rejected, item.eval_fps),
        reverse=True,
    )
    for rank, candidate in enumerate(evaluated, start=1):
        candidate.rank = rank

    selected_candidates = _select_parameter_bank(evaluated, bank_size=bank_size)
    run_dir = Path(output_dir).expanduser().resolve() / (run_name or resolved_video.stem) / "aruco_parameter_bank"
    run_dir.mkdir(parents=True, exist_ok=True)

    candidates_csv = run_dir / "candidate_scores.csv"
    with candidates_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "score",
                "mean_detected",
                "mean_decoded",
                "mean_filtered",
                "mean_rejected",
                "std_detected",
                "stability",
                "unique_ids",
                "coverage_frames",
                "eval_fps",
                "runtime_seconds",
                "frame_detected_counts",
                "params_json",
            ],
        )
        writer.writeheader()
        for candidate in evaluated:
            writer.writerow(
                {
                    "rank": candidate.rank,
                    "score": f"{candidate.score:.6f}",
                    "mean_detected": f"{candidate.mean_detected:.6f}",
                    "mean_decoded": f"{candidate.mean_decoded:.6f}",
                    "mean_filtered": f"{candidate.mean_filtered:.6f}",
                    "mean_rejected": f"{candidate.mean_rejected:.6f}",
                    "std_detected": f"{candidate.std_detected:.6f}",
                    "stability": f"{candidate.stability:.6f}",
                    "unique_ids": candidate.unique_ids,
                    "coverage_frames": candidate.coverage_frames,
                    "eval_fps": f"{candidate.eval_fps:.6f}",
                    "runtime_seconds": f"{candidate.runtime_seconds:.6f}",
                    "frame_detected_counts": json.dumps(candidate.frame_detected_counts),
                    "params_json": json.dumps(candidate.params, sort_keys=True),
                }
            )

    result = ArucoOptimizationResult(
        created_at=datetime.now().isoformat(timespec="seconds"),
        video_path=str(resolved_video),
        dictionary=dictionary_key,
        profile=str(profile).lower(),
        sampled_frame_indices=frame_indices,
        parameter_combinations_total=total,
        combinations_evaluated=len(evaluated),
        workers=resolved_workers,
        output_dir=str(run_dir),
        summary_json_path=str(run_dir / "optimization_summary.json"),
        candidates_csv_path=str(candidates_csv),
        parameter_bank=[dict(candidate.params) for candidate in selected_candidates],
        selected_candidates=selected_candidates,
        top_candidates=evaluated[: min(20, len(evaluated))],
        sampled_frames=[f"{name}#{index}" for name, index in sources],
        tuning_videos=[str(Path(path)) for path in (tuning_videos or [resolved_video])],
        tag_size=tag_size,
        frames_left_out_for_brightness=list(sample_details.get('skipped_for_brightness') or []),
    )

    with Path(result.summary_json_path).open("w") as f:
        json.dump(result.to_dict(), f, indent=2)

    return result
