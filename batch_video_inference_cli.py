#!/usr/bin/env python3
"""Command-line batch video inference runner."""

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

# An Apple GPU lacks a few operations; let those run on the CPU instead of failing.
# This must be in place before PyTorch is imported.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from PyQt6.QtCore import QCoreApplication, QSettings

from gui.batch_video_inference_worker import BatchVideoInferenceWorker
from core.categories import BROOD_CATEGORIES


DEFAULT_SWEEP_OVERRIDES = {
    "minMarkerPerimeterRate": [0.019153],
    "maxMarkerPerimeterRate": [0.052808],
    "adaptiveThreshWinSizeMin": [3],
    "adaptiveThreshWinSizeMax": [30, 50, 70, 90, 110, 130, 150],
    "adaptiveThreshWinSizeStep": [3],
    "polygonalApproxAccuracyRate": [0.08],
    "adaptiveThreshConstant": list(range(3, 20)),
}


def load_saved_defaults():
    """Load the last GUI batch-inference settings as CLI defaults."""
    settings = QSettings("BumbleBoxAnnotator", "BatchVideoInference")

    def path_value(key):
        value = settings.value(key, "", type=str)
        value = str(value).strip() if value is not None else ""
        return Path(value) if value else None

    def text_value(key, default):
        value = settings.value(key, default, type=str)
        value = str(value).strip() if value is not None else ""
        return value or default

    def int_value(key, default):
        try:
            return int(float(settings.value(key, default)))
        except (TypeError, ValueError):
            return default

    def float_value(key, default):
        try:
            return float(settings.value(key, default))
        except (TypeError, ValueError):
            return default

    def bool_value(key, default):
        value = settings.value(key, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes"}
        return bool(value)

    def list_value(key, default, cast):
        raw = settings.value(key, "", type=str)
        raw = str(raw).strip().strip('"') if raw is not None else ""
        if not raw:
            return list(default)

        values = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                if cast is int:
                    value = float(token)
                    if not value.is_integer():
                        raise ValueError
                    values.append(int(value))
                else:
                    values.append(float(token))
            except ValueError:
                return list(default)
        return values or list(default)

    aruco_sweep_overrides = {
        "minMarkerPerimeterRate": [float_value(
            "aruco/sweep_min_perimeter",
            DEFAULT_SWEEP_OVERRIDES["minMarkerPerimeterRate"][0],
        )],
        "maxMarkerPerimeterRate": [float_value(
            "aruco/sweep_max_perimeter",
            DEFAULT_SWEEP_OVERRIDES["maxMarkerPerimeterRate"][0],
        )],
        "adaptiveThreshWinSizeMin": [int_value(
            "aruco/sweep_win_min",
            DEFAULT_SWEEP_OVERRIDES["adaptiveThreshWinSizeMin"][0],
        )],
        "adaptiveThreshWinSizeMax": list_value(
            "aruco/sweep_win_max",
            DEFAULT_SWEEP_OVERRIDES["adaptiveThreshWinSizeMax"],
            int,
        ),
        "adaptiveThreshWinSizeStep": [int_value(
            "aruco/sweep_win_step",
            DEFAULT_SWEEP_OVERRIDES["adaptiveThreshWinSizeStep"][0],
        )],
        "polygonalApproxAccuracyRate": [float_value(
            "aruco/sweep_polygon",
            DEFAULT_SWEEP_OVERRIDES["polygonalApproxAccuracyRate"][0],
        )],
        "adaptiveThreshConstant": list_value(
            "aruco/sweep_constant",
            DEFAULT_SWEEP_OVERRIDES["adaptiveThreshConstant"],
            int,
        ),
    }

    return {
        "bee_model": path_value("models/bee_model_path"),
        "hive_model": path_value("models/hive_model_path"),
        "pollen_model": path_value("models/pollen_model_path"),
        "chamber_model": path_value("models/chamber_model_path"),
        "tag_map": path_value("aruco/tag_list_path"),
        "exclude_tags": path_value("aruco/exclude_tag_list_path"),
        "aruco_dictionary": text_value("aruco/dictionary", "4x4_100"),
        "aruco_profile": text_value("aruco/profile", "daily"),
        "aruco_sample_frames": int_value("aruco/sample_frames", 12),
        "aruco_max_combinations": int_value("aruco/max_combinations", 45),
        "aruco_bank_size": int_value("aruco/bank_size", 6),
        "aruco_workers": int_value("aruco/workers", max(1, min(15, (os.cpu_count() or 2) - 1))),
        "aruco_detection_workers": max(1, int_value("aruco/detection_workers", 8)),
        "aruco_crop_margin": "exact" if text_value("aruco/crop_margin", "tag") == "exact" else "tag",
        "aruco_expected_tags": float_value("aruco/expected_tags", 0.0),
        "aruco_tuning_scope": "folder" if text_value("aruco/tuning_scope", "video") == "folder" else "video",
        "aruco_auto_tag_size": bool_value("aruco/auto_tag_size", False),
        "aruco_sweep_overrides": aruco_sweep_overrides,
    }


def positive_worker_count(value):
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError('Worker count must be a positive integer') from exc
    if count < 1:
        raise argparse.ArgumentTypeError('Worker count must be a positive integer')
    return count


def positive_fps(value):
    """Reject unusable acquisition rates before starting inference."""
    try:
        fps = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError('FPS must be a finite positive number') from exc
    if not math.isfinite(fps) or fps <= 0:
        raise argparse.ArgumentTypeError('FPS must be a finite positive number')
    return fps


def parse_args():
    saved = load_saved_defaults()
    saved_sweep = saved["aruco_sweep_overrides"]
    parser = argparse.ArgumentParser(
        description="Run BumbleBox batch video inference without opening the GUI."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Single video to process")
    source.add_argument("--file-list", type=Path, help="Text file containing ordered video paths")

    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--bee-model", type=Path, default=saved["bee_model"] or Path("best.pt"))
    parser.add_argument("--hive-model", type=Path, default=saved["hive_model"])
    parser.add_argument("--pollen-model", type=Path, default=saved["pollen_model"])
    parser.add_argument("--brood-model", type=Path, help=f"Experimental {len(BROOD_CATEGORIES)}-class brood model including queen brood (legacy eight- and five-class models supported); requires a fresh output folder (no resume)")
    parser.add_argument("--chamber-model", type=Path, default=saved["chamber_model"])
    parser.add_argument("--tag-map", type=Path, default=saved["tag_map"], help="Simple allowlist or per-MC-pair CSV")
    parser.add_argument("--exclude-tags", type=Path, default=saved["exclude_tags"])

    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--distance-method", default="centroid")
    parser.add_argument("--pixel-size-mm", type=float, default=0.0666)
    parser.add_argument('--fps-override', type=positive_fps, default=None,
                        help='Measured source FPS for timing and annotated playback; does not resample frames.')
    parser.add_argument("--temporal-window-hours", type=float, default=8.0)
    parser.add_argument('--stabilize-temporal-hive', action='store_true',
                        help='Smooth chamber placement for temporal hive evidence, scores and overlays.')
    parser.add_argument('--temporal-hive-scoring', choices=['updated', 'prior'], default='updated',
                        help='Score bee contact after current evidence is added (default), or against the past-only map.')
    parser.add_argument(
        "--temporal-resolution",
        default="256x256",
        help="Temporal hive prior resolution as WIDTHxHEIGHT, e.g. 800x1500",
    )
    parser.add_argument(
        "--temporal-prior-checkpointing",
        action="store_true",
        help="Save/load exact temporal hive prior checkpoints after each video for faster resume.",
    )

    parser.add_argument("--tracking", choices=["centroid", "simple_iou", "bytetrack"], default="centroid")
    parser.add_argument("--centroid-max-distance", type=int, default=200)
    parser.add_argument("--centroid-max-missing", type=int, default=1)

    parser.add_argument("--aruco-dictionary", default=saved["aruco_dictionary"])
    parser.add_argument("--no-aruco", action="store_true")
    parser.add_argument("--no-optimize-aruco", action="store_true")
    parser.add_argument("--aruco-profile", default=saved["aruco_profile"])
    parser.add_argument("--aruco-sample-frames", type=int, default=saved["aruco_sample_frames"])
    parser.add_argument("--aruco-max-combinations", type=int, default=saved["aruco_max_combinations"])
    parser.add_argument("--aruco-bank-size", type=int, default=saved["aruco_bank_size"])
    parser.add_argument("--aruco-workers", type=int, default=saved["aruco_workers"])
    parser.add_argument('--aruco-detection-workers', type=positive_worker_count,
                        default=saved['aruco_detection_workers'],
                        help='Concurrent ArUco detector calls per frame (default: saved setting or 8; 1 = serial). '
                             'Separate from --aruco-workers, which controls parameter optimization.')
    parser.add_argument('--aruco-full-frame', action='store_true',
                        help='Search the whole frame for tags instead of only around each bee. Slower; reads '
                             'what --aruco-crop-margin exact reads.')
    parser.add_argument('--aruco-crop-margin', choices=['exact', 'tag'], default=saved['aruco_crop_margin'],
                        help="How far the tag search around each bee extends past its box (default: saved "
                             "setting or tag). 'exact' reads what a whole-frame search reads; 'tag' only "
                             "leaves room for the largest allowed tag: much smaller crops and faster, but a "
                             "rare borderline read can be lost or its corners move.")
    parser.add_argument("--expected-tags", type=float, default=saved["aruco_expected_tags"])
    parser.add_argument("--aruco-tune-per", choices=["video", "folder"], default=saved["aruco_tuning_scope"],
                        help="Tune the ArUco parameter bank for each video, or once for each folder of videos "
                             "(e.g. one colony-day) on frames spread across that folder's videos in the batch.")
    parser.add_argument("--aruco-auto-tag-size", action=argparse.BooleanOptionalAction,
                        default=saved["aruco_auto_tag_size"],
                        help="Measure tag sizes on the tuning frames and set the sweep's max perimeter from the "
                             "largest tag (+10%%), instead of --aruco-sweep-max-perimeter.")
    parser.add_argument(
        "--aruco-sweep-min-perimeter",
        type=float,
        default=saved_sweep["minMarkerPerimeterRate"][0],
    )
    parser.add_argument(
        "--aruco-sweep-max-perimeter",
        type=float,
        default=saved_sweep["maxMarkerPerimeterRate"][0],
    )
    parser.add_argument(
        "--aruco-sweep-win-min",
        type=int,
        default=saved_sweep["adaptiveThreshWinSizeMin"][0],
    )
    parser.add_argument(
        "--aruco-sweep-win-max",
        default=",".join(str(value) for value in saved_sweep["adaptiveThreshWinSizeMax"]),
        help="Comma-separated adaptiveThreshWinSizeMax values",
    )
    parser.add_argument(
        "--aruco-sweep-win-step",
        type=int,
        default=saved_sweep["adaptiveThreshWinSizeStep"][0],
    )
    parser.add_argument(
        "--aruco-sweep-polygon",
        type=float,
        default=saved_sweep["polygonalApproxAccuracyRate"][0],
    )
    parser.add_argument(
        "--aruco-sweep-constants",
        default=",".join(str(value) for value in saved_sweep["adaptiveThreshConstant"]),
        help="Comma-separated adaptiveThreshConstant values",
    )

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ignore-config-mismatch", action="store_true")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--visualization-format", choices=["video", "frames"], default="video")
    parser.add_argument("--hive-overlay", choices=['scored', 'current', 'temporal', 'compare', 'updated'], default='scored',
                        help="Default follows contact scoring; explicit history modes require a hive model.")
    parser.add_argument("--visualize-every", type=int, default=1)
    parser.add_argument(
        "--visualize-indices",
        default="",
        help="Comma-separated 1-based video positions to visualize instead of --visualize-every",
    )
    parser.add_argument(
        "--visualization-max-frames",
        type=int,
        default=0,
        help="0 means all frames. Streaming MP4 output can safely use all frames.",
    )
    parser.add_argument(
        "--keep-pollen-in-hive",
        action="store_true",
        help="Do not subtract pollen segmentation masks from hive masks.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional first N videos from the selected source")
    parser.add_argument("--analysis-max-frames", type=int, default=None, help="Optional first N frames per video for quick CLI previews")
    return parser.parse_args()


def read_video_list(path: Path):
    videos = []
    for line in path.expanduser().read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        videos.append(str(Path(line).expanduser()))
    return videos


def parse_int_list(raw: str):
    if not raw:
        return []

    values = []
    for token in str(raw).replace(";", ",").split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return values


def parse_resolution(raw: str):
    text = str(raw or "").strip().lower().replace(" ", "")
    if not text:
        return [256, 256]
    for separator in ("x", ",", ":"):
        if separator in text:
            parts = [part for part in text.split(separator) if part]
            if len(parts) != 2:
                break
            width, height = (int(float(parts[0])), int(float(parts[1])))
            if width <= 0 or height <= 0:
                raise ValueError
            return [width, height]
    value = int(float(text))
    if value <= 0:
        raise ValueError
    return [value, value]


def build_aruco_sweep_overrides(args):
    return {
        "minMarkerPerimeterRate": [float(args.aruco_sweep_min_perimeter)],
        "maxMarkerPerimeterRate": [float(args.aruco_sweep_max_perimeter)],
        "adaptiveThreshWinSizeMin": [int(args.aruco_sweep_win_min)],
        "adaptiveThreshWinSizeMax": parse_int_list(args.aruco_sweep_win_max),
        "adaptiveThreshWinSizeStep": [int(args.aruco_sweep_win_step)],
        "polygonalApproxAccuracyRate": [float(args.aruco_sweep_polygon)],
        "adaptiveThreshConstant": parse_int_list(args.aruco_sweep_constants),
    }


def build_tracking_config(args):
    if args.tracking == "centroid":
        return {
            "algorithm": "centroid",
            "max_distance": args.centroid_max_distance,
            "max_frames_missing": args.centroid_max_missing,
        }
    if args.tracking == "simple_iou":
        return {
            "algorithm": "simple_iou",
            "iou_threshold": 0.5,
            "use_mask_iou": True,
        }
    return {
        "algorithm": "bytetrack",
        "high_conf_threshold": 0.5,
        "high_iou_threshold": 0.6,
        "low_iou_threshold": 0.3,
        "max_frames_lost": 10,
        "use_mask_iou": True,
    }


def validate_path(path: Path, label: str, required: bool = True):
    if path is None:
        return None
    resolved = path.expanduser()
    if required and not resolved.exists():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def build_config(args):
    temporal_resolution = parse_resolution(args.temporal_resolution)
    if args.hive_overlay not in ('current', 'scored') and not args.hive_model:
        raise ValueError('--hive-overlay temporal/compare/updated requires --hive-model')

    if args.video:
        video_source = [str(validate_path(args.video, "Video"))]
    else:
        video_source = read_video_list(validate_path(args.file_list, "File list"))

    if args.limit:
        video_source = video_source[: max(0, args.limit)]

    if not video_source:
        raise ValueError("No videos selected")

    order_payload = "\n".join(video_source)
    output_folder = args.output_folder.expanduser()

    return {
        "video_source": video_source,
        "folder_mode": False,
        "preserve_file_order": True,
        "selected_file_order_signature": hashlib.sha256(order_payload.encode("utf-8")).hexdigest()[:16],
        "brood_model_path": str(validate_path(args.brood_model, "Brood model", required=False)) if args.brood_model else None,
        "bee_model_path": str(validate_path(args.bee_model, "Bee model")),
        "bee_model_type": "segmentation",
        "distance_method": args.distance_method,
        "hive_model_path": str(validate_path(args.hive_model, "Hive model", required=False)) if args.hive_model else None,
        "pollen_model_path": str(validate_path(args.pollen_model, "Pollen model", required=False)) if args.pollen_model else None,
        "chamber_model_path": str(validate_path(args.chamber_model, "Chamber model", required=False)) if args.chamber_model else None,
        "use_temporal_hive_prior": bool(args.hive_model),
        "temporal_hive_window_hours": args.temporal_window_hours,
        "temporal_hive_resolution": temporal_resolution,
        "stabilize_temporal_hive": args.stabilize_temporal_hive,
        "temporal_hive_scoring": args.temporal_hive_scoring,
        "temporal_hive_checkpointing": args.temporal_prior_checkpointing,
        "temporal_context_include_date": True,
        "exclude_pollen_from_hive": not args.keep_pollen_in_hive,
        "tracking_config": build_tracking_config(args),
        "confidence_threshold": args.confidence,
        "nms_iou_threshold": args.nms_iou,
        "max_frames": args.analysis_max_frames if args.analysis_max_frames and args.analysis_max_frames > 0 else None,
        "compute_spatial_metrics": True,
        "pixel_size_mm": args.pixel_size_mm if args.pixel_size_mm > 0 else None,
        "fps_override": getattr(args, 'fps_override', None),
        "enable_aruco": not args.no_aruco,
        "aruco_detection_workers": args.aruco_detection_workers,
        "aruco_full_frame": bool(getattr(args, 'aruco_full_frame', False)),
        "aruco_crop_margin": getattr(args, 'aruco_crop_margin', 'tag'),
        "aruco_dictionary": args.aruco_dictionary,
        "aruco_dictionary_mode": "single",
        "tag_list_path": str(args.tag_map.expanduser()) if args.tag_map else None,
        "exclude_tag_list_path": str(args.exclude_tags.expanduser()) if args.exclude_tags else None,
        "allowed_tag_ids": [],
        "excluded_tag_ids": [],
        "aruco_optimization": {
            "enabled": (not args.no_aruco) and (not args.no_optimize_aruco),
            "dictionary": args.aruco_dictionary,
            "profile": args.aruco_profile,
            "sample_frames": args.aruco_sample_frames,
            "max_combinations": args.aruco_max_combinations,
            "workers": args.aruco_workers,
            "bank_size": args.aruco_bank_size,
            "expected_tags": args.expected_tags if args.expected_tags > 0 else None,
            "sweep_overrides": build_aruco_sweep_overrides(args),
            "tuning_scope": getattr(args, "aruco_tune_per", "video"),
            "auto_tag_size": bool(getattr(args, "aruco_auto_tag_size", False)),
        },
        "output_folder": str(output_folder),
        "resume_completed_videos": args.resume,
        "resume_ignore_config_mismatch": args.ignore_config_mismatch,
        "save_visualizations": args.save_visualizations,
        "visualization_format": args.visualization_format,
        "hive_overlay_mode": args.hive_overlay,
        "visualization_interval": max(1, args.visualize_every),
        "visualization_video_indices": parse_int_list(args.visualize_indices),
        "visualization_max_frames": max(0, args.visualization_max_frames),
        "skip_completed_visualizations": True,
        "verbose_output": args.verbose,
    }


def main():
    args = parse_args()
    app = QCoreApplication(sys.argv)
    _ = app

    config = build_config(args)
    worker = BatchVideoInferenceWorker(config)

    worker.log_message.connect(print)
    worker.status_updated.connect(lambda message: print(f"[status] {message}"))
    worker.progress_updated.connect(lambda current, total: print(f"[progress] {current}/{total}"))

    failed = {"message": None}
    worker.inference_failed.connect(lambda message: failed.__setitem__("message", message))

    worker.run()
    if failed["message"]:
        print(f"ERROR: {failed['message']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
