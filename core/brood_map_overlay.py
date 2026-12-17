"""Brood maps found for the recordings of the main annotator, to be drawn over their frames (owner's request,
2026-12-08).

A nest map project holds one brood map per colony-day: LabelMe circles, polygons and points drawn on the day's
median composite (col_17-2021-06-19-nest_image.json), on the same 4056 x 3040 pixel grid as the recordings. Any
recording of that colony-day (col_17-2021-06-19_14-00-01) can therefore show the map over its frames, so a hive
mask can be drawn or checked against the brood and nest components it should cover.

Shown: the brood and nest components, and pollen balls and the nectar source. Those two are not nest (the owner,
2026-12-08), so a hive mask should not cover them, but they stay as useful visual information. The nest and arena
outlines are left out because the hive mask is the nest outline (the owner: the hive mask is the more accurate
one); probes, the calibration line and ejected larvae are not nest. Read only: maps are edited in the Nest Map
Labeler.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from core.nest_maps import HISTORY_DIR, composite_part, labels_for
from core.nest_videos import day_name

SHOWN_LABELS = (
    'Eggs perimeter (polygons)',
    'Eggs (points)',
    'Larvae (circles)',
    'Pupae (circles)',
    'Queen larva (circles)',
    'Queen pupae (circles)',
    'Wax pots (circles)',
    'full nectar pot (circles)',
    'empty wax pots (circles)',
    'pollen balls (circles)',  # not nest, but shown as visual information
    'nectar source (circle)',  # not nest, but shown as visual information
)
# A recording is named after its day folder and start time: col_17-2021-06-19_14-00-01.
_RECORDING = re.compile(r'^(.+?)_(\d{2})-(\d{2})-(\d{2})$')


def recording_day(video_id):
    """The colony-day of a recording, as its day folder and composite are named (col_17-2021-06-19), or None."""
    match = _RECORDING.match(str(video_id or ''))
    return match.group(1) if match else None


@dataclass(frozen=True)
class OverlayShape:
    label: str
    kind: str  # 'circle', 'polygon' or 'point'
    points: tuple  # circle: ((cx, cy), radius); polygon: ((x, y), ...); point: ((x, y),)
    label_index: int  # the label's place in the project's labelmerc (the labeler's colour order), or -1


def overlay_shapes(data, labels=()):
    """The brood and nest components of LabelMe data, as OverlayShapes; other labels and broken shapes left out."""
    out = []
    for shape in data.get('shapes') or ():
        label, kind = shape.get('label'), shape.get('shape_type')
        points = [tuple(map(float, p)) for p in shape.get('points') or ()]
        if label not in SHOWN_LABELS:
            continue
        index = labels.index(label) if label in labels else -1
        if kind == 'circle' and len(points) >= 2:
            (cx, cy), (ex, ey) = points[0], points[1]
            out.append(OverlayShape(label, kind, ((cx, cy), math.hypot(ex - cx, ey - cy)), index))
        elif kind == 'polygon' and len(points) >= 3:
            out.append(OverlayShape(label, kind, tuple(points), index))
        elif kind == 'point' and points:
            out.append(OverlayShape(label, kind, (points[0],), index))
    return tuple(out)


class BroodMaps:
    """The whole-day brood maps of one nest map project, found by colony-day."""

    def __init__(self, root):
        from core.nest_map_project import NestMapProject
        self.root = Path(root)
        self.images_folder = NestMapProject(self.root).images_folder
        self._index = None
        self._read = {}  # path -> ((mtime_ns, size), shapes)

    def _build_index(self):
        days = {}
        for path in sorted(self.images_folder.rglob('*nest_image.json')):
            if HISTORY_DIR in path.relative_to(self.images_folder).parts or composite_part(path) is not None:
                continue
            day = day_name(path)
            if day:
                days.setdefault(day, []).append(path)
        self._index = days

    def maps_for_day(self, day):
        """Every whole-day brood map of a colony-day (more than one means the project is ambiguous)."""
        if day is None:
            return []
        if self._index is None or day not in self._index:
            self._build_index()  # a map made since the last look
        return list(self._index.get(day, []))

    def map_for(self, video_id):
        """The brood map of a recording's colony-day, or None when there is none or more than one."""
        found = self.maps_for_day(recording_day(video_id))
        return found[0] if len(found) == 1 else None

    def shapes(self, path):
        """The brood and nest components of a map, read again only when the file has changed."""
        path = Path(path)
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self._read.get(path)
        if cached and cached[0] == key:
            return cached[1]
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        shapes = overlay_shapes(data, labels_for(path.parent).labels)
        self._read[path] = (key, shapes)
        return shapes
