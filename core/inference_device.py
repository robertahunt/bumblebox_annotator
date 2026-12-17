"""Choose the device that YOLO models run on during batch inference.

Ultralytics uses a CUDA GPU when one is present and otherwise the CPU. It does not
use Apple's GPU (MPS) unless asked to. This module asks for MPS on a Mac and changes
nothing on a CUDA or CPU-only computer.

To override the choice, set BUMBLEBOX_INFERENCE_DEVICE before starting, for example
to "cpu" on a Mac to compare its CPU results with its MPS results. The override is
meant for Macs: on a CUDA computer the code elsewhere still turns on half precision
whenever CUDA is present.
"""

import os

ENV_VAR = "BUMBLEBOX_INFERENCE_DEVICE"


def preferred_inference_device():
    """Return "mps" on a Mac with no CUDA, the override if set, or None for the default.

    BUMBLEBOX_FORCE_CPU (core/gpu.py), which keeps every model in the app on the CPU, gives
    "cpu" here too unless this module's own override names a device.
    """
    forced = os.environ.get(ENV_VAR, "").strip()
    if forced:
        return forced
    from core.gpu import cpu_forced
    if cpu_forced():
        return "cpu"
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return None
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return None


def apply_inference_device(models, device=None):
    """Set the device on each loaded Ultralytics model and return a description of it."""
    device = preferred_inference_device() if device is None else device
    if device:
        for model in models:
            if model is not None:
                model.overrides["device"] = device
        return device
    return "Ultralytics default (CUDA if present, otherwise CPU)"
