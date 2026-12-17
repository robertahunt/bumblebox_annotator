"""A depth map as a fourth input channel for whole-frame segmentation models.

Depth comes from a folder made outside the project by Depth Anything 3 (docs/depth_channel.md):
<depth folder>/<video>/frame_NNNNNN.png, 16-bit, larger = farther, at the depth model's own size (about
1008 px on the long side), with run_info.json at the top. Each frame's depth is relative, so it is scaled per
frame: its 1st to 99th percentile is stretched to 0-255 with near = 255, and it is resized to the image it goes
with. A frame without usable depth (no file, or its video listed in unusable_videos.txt) gets a flat channel of
FLAT_DEPTH, the grey Ultralytics pads images with, as padding and affine borders do.

The model sees channels in the order R, G, B, depth. No Qt here: training and the app both use this module.
"""

from pathlib import Path

import cv2
import numpy as np

DEPTH_FORMAT = 'bumblebox-depth-png16-v1'
FLAT_DEPTH = 114
RUN_INFO = 'run_info.json'
UNUSABLE_VIDEOS = 'unusable_videos.txt'
CHANNEL_ORDER = ('R', 'G', 'B', 'depth')
SCALING = 'per frame: 1st-99th percentile to 0-255, near = 255; flat 114 when missing'
# How the depth input of a model widened from a colour-only model starts (start_new_inputs).
DEPTH_START_ZERO, DEPTH_START_COLOUR_MEAN = 'zero', 'colour_mean'
DEPTH_STARTS = (DEPTH_START_ZERO, DEPTH_START_COLOUR_MEAN)


def check_depth_folder(root):
    """Return the depth folder as a Path, or raise if it is not one made for this (no run_info.json)."""
    if not root:
        raise ValueError('No depth folder chosen.')
    folder = Path(root)
    if not (folder / RUN_INFO).is_file():
        raise FileNotFoundError(
            f'{folder} is not a depth folder: it has no {RUN_INFO}. Choose the folder the depth run wrote '
            '(it holds one subfolder per video). Is its drive connected?')
    return folder


def depth_file(root, video, frame):
    """The depth PNG of one frame: frame is the frame file's name without extension, e.g. frame_000040."""
    return Path(root) / str(video) / f'{frame}.png'


def unusable_videos(root):
    """Videos whose depth is known to be useless (one name per line in unusable_videos.txt; # starts a note)."""
    path = Path(root) / UNUSABLE_VIDEOS
    if not path.is_file():
        return frozenset()
    names = (line.split('#', 1)[0].strip() for line in path.read_text().splitlines())
    return frozenset(name for name in names if name)


def scale_depth(depth):
    """16-bit depth (larger = farther) to uint8 with near = 255, stretching the 1st-99th percentile."""
    values = depth.astype(np.float32)
    low, high = np.percentile(values, (1, 99))
    if not high > low:
        return np.full(depth.shape, FLAT_DEPTH, np.uint8)
    near = (high - values) / (high - low)
    return np.round(np.clip(near, 0.0, 1.0) * 255).astype(np.uint8)


def load_depth8(root, video, frame, size, unusable=None):
    """One frame's scaled depth at size (width, height) as uint8, or None when it has no usable depth.

    unusable: the set from unusable_videos(root), passed in by callers that load many frames.
    """
    if unusable is None:
        unusable = unusable_videos(root)
    if str(video) in unusable:
        return None
    path = depth_file(root, video, frame)
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if depth is None or depth.ndim != 2:
        return None
    width, height = size
    return cv2.resize(scale_depth(depth), (int(width), int(height)), interpolation=cv2.INTER_LINEAR)


def with_depth(image, depth8):
    """Append depth to an H x W x 3 image as a fourth channel; a flat channel when depth8 is None."""
    if depth8 is None:
        depth8 = np.full(image.shape[:2], FLAT_DEPTH, np.uint8)
    if depth8.shape != image.shape[:2]:
        raise ValueError(f'Depth {depth8.shape} and image {image.shape[:2]} differ in size')
    return np.concatenate([image, depth8[..., None].astype(image.dtype)], axis=2)


def rgbd(bgr, depth8):
    """The model input for prediction: an H x W x 4 uint8 array in the order R, G, B, depth.

    Ultralytics flips only 3-channel arrays from BGR to RGB; a 4-channel array goes to the model as it is.
    """
    return np.ascontiguousarray(with_depth(bgr[..., ::-1], depth8))


def input_channels(model):
    """How many input channels a YOLO model (or its torch model) expects; 3 for anything without a record."""
    for candidate in (model, getattr(model, 'model', None)):
        yaml = getattr(candidate, 'yaml', None)
        if isinstance(yaml, dict):
            return int(yaml.get('channels', 3))
    return 3


def first_conv(model):
    """The first convolution's weight of an Ultralytics detection or segmentation model."""
    layers = getattr(model, 'model', None)
    try:
        return layers[0].conv.weight
    except (TypeError, IndexError, AttributeError):
        raise ValueError('Not an Ultralytics model with a first convolution (model.0.conv)') from None


def start_new_inputs(model, start_channels, how=DEPTH_START_ZERO):
    """Set the first convolution's weights for the input channels a widened model added (start_channels on).

    Ultralytics copies a 3-channel model's first convolution into the first three input channels of a wider
    model and leaves the rest random. `how` (one of DEPTH_STARTS) says what the added inputs start as:
    - 'zero': the depth input changes nothing at first, so a model started from a trained RGB model gives that
      model's results until training teaches it what depth is worth. In the first 2026_CV4E test (2026-12-07)
      the depth weights stayed small and blanking depth hardly changed the predictions.
    - 'colour_mean': each added input gets the mean of the colour inputs' filters, as if it were a grey image.
      The model responds to depth from the first step, and training decides how much of that to keep.
    Returns how many input channels were set.
    """
    import torch
    if how not in DEPTH_STARTS:
        raise ValueError(f'Unknown depth start {how!r}; expected one of {", ".join(DEPTH_STARTS)}')
    weight = first_conv(model)
    start = int(start_channels)
    extra = weight.shape[1] - start
    if extra > 0:
        with torch.no_grad():
            if how == DEPTH_START_ZERO:
                weight[:, start:].zero_()
            else:
                weight[:, start:] = weight[:, :start].mean(dim=1, keepdim=True)
    return max(extra, 0)


def depth_record(root):
    """What a checkpoint keeps about its depth input, so the model can be fed the same way later."""
    return {
        'format': DEPTH_FORMAT,
        'channel_order': list(CHANNEL_ORDER),
        'scaling': SCALING,
        'flat_value': FLAT_DEPTH,
        'folder': str(root) if root else None,
    }
