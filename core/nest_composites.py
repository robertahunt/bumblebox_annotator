"""Median composites of a day's frames, made the way the 2021 composite nest images were.

generate_nest_images_lite_2021_dataset.py read each halfway frame with cv2.imread, converted it with
cv2.COLOR_RGB2GRAY (on OpenCV's BGR data, as written), took the per-pixel median with dask and saved the
float result with cv2.imwrite, which rounds to the nearest integer (ties to even). This repeats that for
any set of frames, such as only those recorded during cooling and recovery, so a composite of part of a
day can be compared with the whole-day one.

A composite of part of a day is named for its day and part: col_12-2021-06-12-cooling_recovery-nest_image.png
beside col_12-2021-06-12-nest_image.png.
"""

from __future__ import annotations

import csv
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from core.nest_maps import COMPOSITE_PARTS

# Parts of a day a composite can be made of: name -> the analysis ramp phases of its frames.
PARTS = {
    'cooling_recovery': ('cooling', 'return_to_baseline'),
}
PART_LABELS = {'cooling_recovery': 'Cooling and recovery'}
assert set(PARTS) == set(COMPOSITE_PARTS)
DERIVED_LOG = 'derived_composites.csv'
DERIVED_COLUMNS = ('composite', 'colony', 'day', 'part', 'frames', 'first_frame', 'last_frame', 'frames_folder',
                   'method', 'made')
METHOD = ('per-pixel median of cv2.COLOR_RGB2GRAY frames, rounded half to even '
          '(as generate_nest_images_lite_2021_dataset.py)')


def composite_name(day, part=None):
    """col_12-2021-06-12-nest_image.png, or col_12-2021-06-12-cooling_recovery-nest_image.png for a part."""
    return f'{day}-{part}-nest_image.png' if part else f'{day}-nest_image.png'


def gray_frame(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read {Path(path).name}')
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  # the 2021 script's conversion, channel order included


def median_composite(paths, workers=6, band=96, scratch=None, progress=None):
    """The per-pixel median of grey frames, rounded as cv2.imwrite rounded the 2021 composites.

    Frames are decoded once into a temporary file and the median is taken a band of rows at a time, so
    a whole day (about 720 frames of 4056 x 3040, 8.8 GB) needs little memory. `progress(step, steps)`
    is called as frames are read and bands are done.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError('No frames to make a composite of')
    first = gray_frame(paths[0])
    height, width = first.shape
    steps = len(paths) + (height + band - 1) // band
    with tempfile.TemporaryDirectory(dir=scratch, prefix='composite-') as folder:
        frames = np.lib.format.open_memmap(os.path.join(folder, 'frames.npy'), mode='w+', dtype=np.uint8,
                                           shape=(len(paths), height, width))
        frames[0] = first
        done = [1]

        def read(index):
            frame = gray_frame(paths[index])
            if frame.shape != (height, width):
                frame = cv2.resize(frame, (width, height))  # as the 2021 script did for odd-sized frames
            frames[index] = frame

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(read, range(1, len(paths))):
                done[0] += 1
                if progress is not None:
                    progress(done[0], steps)
        result = np.empty((height, width), np.uint8)
        for row in range(0, height, band):
            middle = np.median(frames[:, row:row + band, :], axis=0)
            result[row:row + band] = np.clip(np.rint(middle), 0, 255).astype(np.uint8)
            done[0] += 1
            if progress is not None:
                progress(done[0], steps)
        del frames
    return result


def part_frames(frames, phases, part):
    """The frames of a day that belong to a part, by the ramp phase of each (from RampData.phase_of)."""
    wanted = PARTS[part]
    return [frame for frame in frames if phases.get(frame) is not None and phases[frame].analysis_phase in wanted]


def make_part_composite(image, frames_folder, ramp, part, scratch=None, progress=None):
    """Make the composite of part of an image's day beside it; log it in the project. Returns its path.

    `image` is the whole-day composite (col_12-2021-06-12-nest_image.png); `frames_folder` holds that
    day's halfway frames; `ramp` is a RampData.
    """
    from core.nest_videos import day_frames, day_name
    image = Path(image)
    day = day_name(image)
    frames = day_frames(frames_folder)
    chosen = part_frames(frames, {frame: ramp.phase_of(frame) for frame in frames}, part)
    if not chosen:
        raise ValueError(f'No {PART_LABELS[part].lower()} frames for {day}')
    composite = median_composite(chosen, scratch=scratch, progress=progress)
    target = image.with_name(composite_name(day, part))
    temporary = target.with_name(f'.{target.name}.tmp.png')
    if not cv2.imwrite(str(temporary), composite):
        raise OSError(f'Cannot write {target}')
    os.replace(temporary, target)
    from core.nest_videos import recording_time
    row = {'composite': target.name, 'colony': day.split('-')[0].split('_')[-1], 'day': day[-10:], 'part': part,
           'frames': len(chosen), 'first_frame': recording_time(chosen[0]), 'last_frame': recording_time(chosen[-1]),
           'frames_folder': str(frames_folder), 'method': METHOD,
           'made': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
    return target, row


def log_derived(project_root, rows):
    """Append made composites to the project's derived_composites.csv."""
    path = Path(project_root) / DERIVED_LOG
    new = not path.exists()
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=DERIVED_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerows(rows)
