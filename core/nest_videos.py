"""The recordings of a composite nest image's day, to compare the composite with what the nest looked like.

The 2021 composites (``col_1-2021-06-08-nest_image.png``) are the per-pixel median of one frame from each
video recorded that day: the halfway frame of every ``.mjpeg`` in a folder named for the day, such as
``Spring_2021_low_elevation/Colony_1 (tagged 06-07-21)/spring_2021_video/col_1-2021-06-08/``. Those
halfway frames were also saved as PNGs in a folder of the same name. Either folder works here; videos
are preferred because they can be played.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import cv2
import numpy as np

from core.nest_maps import COMPOSITE_PARTS

VIDEO_EXTENSIONS = ('.mjpeg', '.mjpg', '.avi', '.mp4', '.mkv', '.mov')
STILL_EXTENSIONS = ('.png', '.jpg', '.jpeg')
MJPEG_EXTENSIONS = ('.mjpeg', '.mjpg')
# The 2021 recordings: 75 frames each, about 4.3 frames per second (the rate the 2021 analysis uses).
RECORDING_FPS = 4.3
MAX_SEARCH_DEPTH = 5
_DAY = re.compile(r'^(.+?)(?:[-_](?:' + '|'.join(COMPOSITE_PARTS) + r'))?[-_]nest_image$', re.IGNORECASE)
_DATED = re.compile(r'\d{4}[-_]\d{2}[-_]\d{2}')
_TIME = re.compile(r'_(\d{2})-(\d{2})-(\d{2})$')


# Folders on a connected drive that hold the 2021 recordings: the videos, then the halfway frames.
RECORDINGS_FOLDERS = ('Spring_2021_low_elevation', '2021 Data Nest Images')


def drive_folders():
    """Where connected drives appear: /media/<user> and /run/media/<user> on Linux, /Volumes on a Mac."""
    import getpass
    user = getpass.getuser()
    return [Path('/media') / user, Path('/run/media') / user, Path('/Volumes')]


def find_recordings_folder(roots=None, names=RECORDINGS_FOLDERS):
    """The 2021 recordings on a connected drive (videos first, else the halfway frames), or None."""
    roots = drive_folders() if roots is None else [Path(root) for root in roots]
    for name in names:
        for root in roots:
            try:
                drives = sorted(p for p in root.iterdir() if p.is_dir())
            except OSError:
                continue
            for drive in drives:
                candidate = drive / name
                try:
                    if candidate.is_dir():
                        return candidate
                except OSError:
                    continue
    return None


def find_frames_folder(roots=None):
    """The halfway frames each 2021 composite was made from, on a connected drive, or None."""
    return find_recordings_folder(roots, names=RECORDINGS_FOLDERS[1:])


def day_name(image):
    """The day folder name of a composite: col_1-2021-06-08 for col_1-2021-06-08-nest_image.png (and for
    col_1-2021-06-08-cooling_recovery-nest_image.png, made of part of that day)."""
    match = _DAY.match(Path(image).stem)
    return match.group(1) if match else None


def recording_time(path):
    """HH:MM:SS from a recording named like col_1-2021-06-08_14-00-02, else its name."""
    match = _TIME.search(Path(path).stem)
    return ':'.join(match.groups()) if match else Path(path).stem


def composite_frame(count):
    """The frame the composite took from a video: its halfway frame, as generate_pngs_from_mjpegs.py chose it."""
    return max(int(count / 2) - 1, 0)


def spread(count, wanted):
    """`wanted` indices spread evenly through `count` items (fewer when there are fewer items)."""
    wanted = min(wanted, count)
    return [int((k + 0.5) * count / wanted) for k in range(wanted)] if wanted else []


def day_frames(folder):
    """The still frames in a day folder, in time order (never the composite itself)."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith('.')
                  and p.suffix.lower() in STILL_EXTENSIONS and 'nest_image' not in p.stem)


def day_recordings(folder):
    """The videos in a day folder, or, when it has none, its still frames (never a composite)."""
    files = [p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith('.')]
    videos = sorted(p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS)
    return videos if videos else day_frames(folder)


class DayFolders:
    """Finds the folder of a day's recordings under a chosen folder, up to five folders down.

    The folders are indexed once. Dated folders (a day, or one recording) are never entered, so the
    thousands of recordings of each day are not listed.
    """

    def __init__(self, root):
        self.root = Path(root)
        self._index = None
        self._chosen = {}

    def _build(self):
        index = {}
        if _DATED.search(self.root.name):
            index.setdefault(self.root.name, []).append(self.root)
        level = [self.root]
        for _ in range(MAX_SEARCH_DEPTH):
            below = []
            for folder in level:
                try:
                    entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
                except OSError:
                    continue
                for entry in entries:
                    if entry.name.startswith(('.', '$')) or entry.name == 'System Volume Information':
                        continue
                    try:
                        if not entry.is_dir():
                            continue
                    except OSError:
                        continue
                    if _DATED.search(entry.name):
                        index.setdefault(entry.name, []).append(Path(entry.path))
                    else:
                        below.append(Path(entry.path))
            level = below
        self._index = index

    def find(self, day, frames=False):
        """The day folder holding videos, else the one holding still frames, else None.

        With `frames`, only a folder of still frames (the composite's own frames) counts.
        """
        if self._index is None:
            self._build()
        key = (day, frames)
        if key not in self._chosen:
            stills = None
            for folder in self._index.get(day, []):
                try:
                    recordings = day_recordings(folder)
                    has_frames = bool(day_frames(folder)) if frames else bool(recordings)
                except OSError:
                    continue
                if not frames and recordings and recordings[0].suffix.lower() in VIDEO_EXTENSIONS:
                    self._chosen[key] = folder
                    break
                if has_frames and stills is None:
                    stills = folder
            else:
                self._chosen[key] = stills
        return self._chosen[key]


def _mjpeg_offsets(path):
    """Where each JPEG of a raw MJPEG stream starts and ends (a frame ends FFD9, the next starts FFD8)."""
    data = Path(path).read_bytes()
    if not data.startswith(b'\xff\xd8'):
        raise ValueError(f'{Path(path).name} is not an MJPEG stream')
    starts = [0]
    position = data.find(b'\xff\xd9\xff\xd8')
    while position != -1:
        starts.append(position + 2)
        position = data.find(b'\xff\xd9\xff\xd8', position + 2)
    return list(zip(starts, starts[1:] + [len(data)]))


class Recording:
    """Random access to the frames of one recording (an MJPEG, another video, or a still frame)."""

    def __init__(self, path):
        self.path = Path(path)
        suffix = self.path.suffix.lower()
        self._lock = threading.Lock()
        self._capture = None
        self._offsets = None
        if suffix in MJPEG_EXTENSIONS:
            self.kind = 'mjpeg'
            self._offsets = _mjpeg_offsets(self.path)
            self.count = len(self._offsets)
        elif suffix in VIDEO_EXTENSIONS:
            self.kind = 'video'
            self._capture = cv2.VideoCapture(str(self.path))
            if not self._capture.isOpened():
                raise ValueError(f'Cannot open {self.path.name}')
            self.count = max(int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        else:
            self.kind = 'still'
            self.count = 1

    @property
    def time(self):
        return recording_time(self.path)

    def frame(self, index, reduced=False):
        """(BGR frame, scale to full size). Reduced frames are decoded at half size, for playing."""
        index = min(max(int(index), 0), self.count - 1)
        if self.kind == 'mjpeg':
            start, end = self._offsets[index]
            with open(self.path, 'rb') as handle:
                handle.seek(start)
                buffer = np.frombuffer(handle.read(end - start), np.uint8)
            image = cv2.imdecode(buffer, cv2.IMREAD_REDUCED_COLOR_2 if reduced else cv2.IMREAD_COLOR)
            scale = 2.0 if reduced else 1.0
        elif self.kind == 'video':
            with self._lock:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = self._capture.read()
            image = image if ok else None
            scale = 1.0
        else:
            image, scale = cv2.imread(str(self.path), cv2.IMREAD_COLOR), 1.0
        if image is None:
            raise ValueError(f'Cannot read frame {index + 1} of {self.path.name}')
        return image, scale

    def close(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
