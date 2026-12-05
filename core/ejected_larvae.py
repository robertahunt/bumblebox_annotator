"""The table of ejected larvae: every ejected-larvae point of the nest maps, one row each, for analysis.

Ejected larvae are marked as points on the recordings of a colony's ramp day (docs/nest_maps.md). They are
saved in the colony-day's LabelMe JSON with the other shapes, but they are not brood, so the brood CSV leaves
them out. They are listed in ``ejected_larvae.csv`` instead, in the folder of colony folders (such as
``Composite Nest Images``), or beside the images when their folder is not named after a colony.

A point placed on a recording keeps where it was seen twice: as a sentence in its description, which LabelMe
shows, and as fields under the shape's ``seen`` key, which LabelMe keeps when it saves (it writes back shape
keys it does not know)::

    "seen": {"view": "recording", "time": "14:00:01", "frame": 1, "frames": 75,
             "phase": "upper_cooling", "analysis_phase": "cooling", "ambient_c": 27.7}

Points placed before the fields were added (2026-12-05) have only the sentence, which is read back here; its
temperature is rounded to 0.1 °C. The table is brought up to date when a map is saved or its labels are
removed, and rebuilt from every map by Write CSVs for Every Labelled Image.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from core.nest_maps import colony_of, is_ejected_larvae_label, json_path
from core.ramp_phases import PHASES, PHASES_BY_KEY

TABLE_NAME = 'ejected_larvae.csv'
SEEN_KEY = 'seen'  # the shape key holding where a point was seen
COLUMNS = ('colony', 'day', 'time_point', 'label', 'x', 'y', 'seen_in', 'recording_time', 'frame', 'phase',
           'analysis_phase', 'ambient_c', 'description', 'map', 'object_index')
_DAY = re.compile(r'\d{4}-\d{2}-\d{2}')
_TIME_POINT = re.compile(r'ejected\s+larvae?\s+(\d+)', re.IGNORECASE)
_SEEN = re.compile(r'seen in (timelapse|recording) (\d{2}:\d{2}:\d{2})(?: frame (\d+)/(\d+))?(?: \(([^)]*)\))?')
_NUMBER = re.compile(r'-?\d+(?:\.\d+)?')


# ---------------------------------------------------------------------------------------- where a point was seen

def seen_details(view, time, analysis_phase=None, phase=None, ambient_c=None, frame=None, frames=None):
    """Where a point was seen, as saved under the shape's ``seen`` key.

    `view` is 'timelapse' or 'recording', `time` the recording's 'HH:MM:SS', `frame` (from 1) and `frames`
    the frame of a recording. On the ramp day, `analysis_phase` is the analysis's ramp_phase (such as
    'cooling'), `phase` the labeler's phase within it (such as 'upper_cooling', or None outside its bands)
    and `ambient_c` the ambient temperature.
    """
    seen = {'view': view, 'time': time}
    if frame is not None:
        seen['frame'], seen['frames'] = int(frame), int(frames)
    if analysis_phase is not None:
        seen['phase'], seen['analysis_phase'] = phase, analysis_phase
        if ambient_c is not None:
            seen['ambient_c'] = float(ambient_c)
    return seen


def seen_text(seen):
    """The description of a point seen there, such as 'seen in timelapse 13:00:01 (upper cooling, 25.0 °C)'."""
    where = f'{seen["view"]} {seen["time"]}'
    if seen.get('frame') is not None:
        where += f' frame {seen["frame"]}/{seen["frames"]}'
    details = []
    if seen.get('analysis_phase'):
        phase = PHASES_BY_KEY.get(seen.get('phase'))
        details.append(phase.label.lower() if phase else seen['analysis_phase'].replace('_', ' '))
        if seen.get('ambient_c') is not None:
            details.append(f'{seen["ambient_c"]:.1f} \N{DEGREE SIGN}C')
    return f'seen in {where}' + (f' ({", ".join(details)})' if details else '')


def parse_seen(description):
    """Where a point was seen, read back from its description (for points saved without ``seen``), or None."""
    match = _SEEN.search(description or '')
    if match is None:
        return None
    view, time, frame, frames, details = match.groups()
    seen = {'view': view, 'time': time}
    if frame:
        seen['frame'], seen['frames'] = int(frame), int(frames)
    if details:
        words, *rest = [part.strip() for part in details.split(',')]
        phase = next((p for p in PHASES if p.label.lower() == words.lower()), None)
        seen['phase'] = phase.key if phase else None
        seen['analysis_phase'] = phase.analysis_phase if phase else words.lower().replace(' ', '_')
        number = _NUMBER.match(rest[0]) if rest else None
        if number:
            seen['ambient_c'] = float(number.group(0))
    return seen


def seen_of(shape):
    seen = shape.get(SEEN_KEY)
    return seen if isinstance(seen, dict) else parse_seen(shape.get('description')) or {}


# ---------------------------------------------------------------------------------------- the table

def table_path(image):
    """The table listing an image's ejected larvae: in the folder of colony folders when the image is in a
    colony's folder (Composite Nest Images/Colony_12/...), otherwise beside the image."""
    folder = Path(image).parent
    return (folder.parent if colony_of(folder) is not None else folder) / TABLE_NAME


def map_key(labels_file, table):
    """How the table names a map: its JSON's path from the table's folder."""
    return Path(labels_file).relative_to(Path(table).parent).as_posix()


def map_rows(labels_file, data, table):
    """The table rows of one map's ejected-larvae points, in the order they were drawn."""
    labels_file = Path(labels_file)
    colony, day = colony_of(labels_file), _DAY.search(labels_file.name)
    rows = []
    for index, shape in enumerate(data.get('shapes', [])):
        label = shape.get('label')
        if shape.get('shape_type') != 'point' or not is_ejected_larvae_label(label) or not shape.get('points'):
            continue
        (x, y), seen = shape['points'][0], seen_of(shape)
        time_point = _TIME_POINT.match(str(label).strip())
        rows.append({
            'colony': colony, 'day': day.group(0) if day else None,
            'time_point': int(time_point.group(1)) if time_point else None, 'label': label, 'x': x, 'y': y,
            'seen_in': seen.get('view'), 'recording_time': seen.get('time'), 'frame': seen.get('frame'),
            'phase': seen.get('phase'), 'analysis_phase': seen.get('analysis_phase'),
            'ambient_c': seen.get('ambient_c'), 'description': shape.get('description'),
            'map': map_key(labels_file, table), 'object_index': index,
        })
    return rows


def _cell(value):
    return '' if value is None else str(value)


def _order(row):
    time_point, index = _cell(row.get('time_point')), _cell(row.get('object_index'))
    return row['map'], int(time_point) if time_point.isdigit() else 1 << 30, int(index) if index.isdigit() else 0


def table_text(rows):
    """The table: one row per point, by map, time point and drawing order."""
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(COLUMNS)
    writer.writerows([_cell(row.get(column)) for column in COLUMNS] for row in sorted(rows, key=_order))
    return buffer.getvalue()


def read_table(table):
    """(text, rows) of a table, or None when it is missing or is not one of these tables."""
    try:
        with open(table, encoding='utf-8', newline='') as handle:  # keep csv's \r\n, to compare with table_text
            text = handle.read()
    except FileNotFoundError:
        return None
    reader = csv.DictReader(io.StringIO(text, newline=''))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        return None
    return text, list(reader)


def scan_rows(table):
    """The rows of every map the table lists: the label files in its folder and in the colony folders in it."""
    table = Path(table)
    folder = table.parent
    candidates = list(folder.glob('*.json')) + [
        path for sub in sorted(folder.iterdir()) if sub.is_dir() and not sub.name.startswith('.')
        for path in sub.glob('*.json')]
    rows = []
    for path in sorted(candidates):
        if path.name.startswith('.') or table_path(path) != table:
            continue
        try:
            raw = path.read_bytes()
            if b'jected' not in raw:  # skip parsing the many maps (with their images embedded) that have none
                continue
            data = json.loads(raw)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get('shapes'), list):
            rows += map_rows(path, data, table)
    return rows


def updated_table(image, data):
    """(path, text) of the table with an image's rows replaced by those of `data`, or None when it would not
    change. A missing table is started from every map in its folder, but only once there is a point to list."""
    table = table_path(image)
    key = map_key(json_path(image), table)
    rows = map_rows(json_path(image), data, table)
    existing = read_table(table)
    if existing is None:
        if not rows:
            return None
        others = [row for row in scan_rows(table) if row['map'] != key]
    else:
        others = [row for row in existing[1] if row['map'] != key]
        if not rows and len(others) == len(existing[1]):
            return None
    text = table_text(others + rows)
    return None if existing is not None and text == existing[0] else (table, text)


def rebuilt_table(table):
    """(text, row count) of a table made afresh from every map in its folder."""
    rows = scan_rows(table)
    return table_text(rows), len(rows)
