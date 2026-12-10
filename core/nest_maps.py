"""Nest maps: the circle, polygon and point labels drawn on BumbleBox composite nest images.

The files stay in LabelMe's format so LabelMe, the legacy BumbleBox LabelNests tool and the 2021
analysis (BuzzAnalysis/nest_labeling.py) keep reading them. Beside each image ``<name>.png``:

- ``<name>.json``: LabelMe shapes, saved with ``json.dumps(data, indent=2)`` as LabelMe does, so an
  unchanged file is rewritten byte for byte and other keys (version, flags, imageData) are kept;
- ``<name>.csv``: one row per circle or point and one per polygon vertex, in the brood-map columns;
  ejected-larvae points are left out, since they are not brood in the nest (``EJECTED_LARVAE_LABELS``);
- ``<name>_annotated.png``: the image with every shape drawn and a legend.

The ejected-larvae points of every map are listed in one ``ejected_larvae.csv`` (core/ejected_larvae.py).

Before a file is first overwritten in a labeling session, its previous version is copied into
``.nest_map_history/`` in the same folder, named so no ``*.json``/``*.csv``/image search matches it.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# The labels of the BumbleBox labelmerc, in its order.
NEST_LABELS = (
    'Arena perimeter (polygon)',
    'Nest perimeter (polygon)',
    'Eggs perimeter (polygons)',
    'Eggs (points)',
    'Larvae (circles)',
    'Pupae (circles)',
    'Queen larva (circles)',
    'Queen pupae (circles)',
    'Wax pots (circles)',
    'full nectar pot (circles)',
    'empty wax pots (circles)',
    'pollen balls (circles)',
    'nectar source (circle)',
    'left temp probe (rectangle)',
    'right temp probe (rectangle)',
)

# Colours of the annotated image (OpenCV BGR), as in BuzzAnalysis/nest_labeling.py.
ANNOTATED_COLORS_BGR = {
    'Arena perimeter (polygon)': (0, 0, 128),
    'Nest perimeter (polygon)': (0, 128, 0),
    'Eggs perimeter (polygons)': (0, 128, 128),
    'Eggs (points)': (128, 0, 0),
    'Larvae (circles)': (128, 0, 128),
    'Pupae (circles)': (128, 128, 0),
    'Queen larva (circles)': (128, 128, 128),
    'Queen pupae (circles)': (0, 0, 64),
    'Wax pots (circles)': (0, 0, 192),
    'full nectar pot (circles)': (0, 128, 64),
    'empty wax pots (circles)': (0, 128, 192),
    'pollen balls (circles)': (128, 0, 64),
    'nectar source (circle)': (128, 0, 192),
    'left temp probe (rectangle)': (0, 0, 255),
    'right temp probe (rectangle)': (0, 165, 255),
    'Calibration A->B (line)': (0, 255, 0),
}
UNKNOWN_LABEL_BGR = (255, 0, 255)

# Ejected larvae seen at three times of the cold ramp, marked as points (owner's request, 2026-12-05).
# The second time is the coldest: the end of cooling and the start of recovery.
EJECTED_LARVAE_LABELS = (
    'Ejected larvae 1, start of cooling (points)',
    'Ejected larvae 2, end of cooling / start of recovery (points)',
    'Ejected larvae 3, end of recovery (points)',
)
# Their colours, on screen and in the annotated image (OpenCV BGR): cyan, yellow, deep pink. Bright, so the dots
# show on pale wax and dark brood alike, and unlike the green egg dots.
EJECTED_LARVAE_BGR = dict(zip(EJECTED_LARVAE_LABELS, ((255, 255, 0), (0, 230, 255), (128, 0, 255))))
ANNOTATED_COLORS_BGR.update(EJECTED_LARVAE_BGR)

# The most likely position of each temperature probe's tip, one point per probe (owner's request, 2026-12-10): a single
# point to measure distances from, where the rectangle gives only the probe's outline. Named without "temp probe", the
# phrase the 2021 analysis scripts use to find the probe rectangles, so a tip is never taken for a third probe.
PROBE_TIP_RECTANGLE = {
    'left probe tip (point)': 'left temp probe (rectangle)',
    'right probe tip (point)': 'right temp probe (rectangle)',
}
PROBE_TIP_LABELS = tuple(PROBE_TIP_RECTANGLE)
# Each tip is drawn in its rectangle's colour, on screen and in the annotated image.
PROBE_TIP_BGR = {tip: ANNOTATED_COLORS_BGR[rectangle] for tip, rectangle in PROBE_TIP_RECTANGLE.items()}
ANNOTATED_COLORS_BGR.update(PROBE_TIP_BGR)

# Shape types LabelMe can draw, in its menu order.
SHAPE_TYPES = ('polygon', 'rectangle', 'circle', 'line', 'point', 'linestrip')
# The fewest points each shape needs.
MIN_POINTS = {'polygon': 3, 'rectangle': 2, 'circle': 2, 'line': 2, 'point': 1, 'linestrip': 2}
# Shapes the brood-map CSV has rows for (as the 2021 analysis converter).
CSV_SHAPES = ('circle', 'point', 'polygon', 'line', 'rectangle')
CSV_COLUMNS = ('object index', 'label', 'label ID', 'vertex ID', 'shape', 'x', 'y', 'radius')

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
# Composites of part of a day sit beside the whole-day one: col_12-2021-06-12-cooling_recovery-nest_image.png
COMPOSITE_PARTS = ('cooling_recovery',)
_PART = re.compile(r'[-_](' + '|'.join(COMPOSITE_PARTS) + r')[-_]nest_image$', re.IGNORECASE)
ANNOTATED_SUFFIX = '_annotated'
HISTORY_DIR = '.nest_map_history'
LABELME_VERSION = '5.8.1'  # what the 2021 files were last saved with
LABELS_FILE = 'labelmerc'


# ---------------------------------------------------------------------------------------- files

def is_nest_image(path):
    """An image to label. Composites of part of a day are not: they are backgrounds for their day's labels."""
    path = Path(path)
    return (path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith('.')
            and not path.stem.endswith(ANNOTATED_SUFFIX) and composite_part(path) is None and path.is_file())


NEST_IMAGES_FOLDER = 'Composite Nest Images'  # the 2021 composites, one folder per colony


def find_nest_images_folder(home=None):
    """A "Composite Nest Images" folder on the Desktop, in Dropbox or in the home folder, or None.

    Used when no folder has been opened yet, such as "~/Desktop/2021 Data Analysis/Composite Nest Images".
    """
    import glob
    home = Path(home) if home is not None else Path.home()
    escaped = glob.escape(str(home))
    for pattern in (('Desktop', NEST_IMAGES_FOLDER), ('Desktop', '*', NEST_IMAGES_FOLDER),
                    ('Dropbox', '*', NEST_IMAGES_FOLDER), ('*', NEST_IMAGES_FOLDER)):
        matches = sorted(Path(p) for p in glob.glob(os.path.join(escaped, *pattern)) if Path(p).is_dir())
        if matches:
            return matches[0]
    return None


def list_nest_images(folder):
    """The nest images of a folder, or, when it has none, of its immediate subfolders.

    Opening "Composite Nest Images" therefore lists every colony, one folder after another.
    """
    folder = Path(folder)
    images = sorted(p for p in folder.iterdir() if is_nest_image(p))
    if images:
        return images
    return [image for sub in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.'))
            for image in sorted(p for p in sub.iterdir() if is_nest_image(p))]


def json_path(image):
    return Path(image).with_suffix('.json')


def csv_path(image):
    return Path(image).with_suffix('.csv')


def annotated_path(image):
    image = Path(image)
    return image.with_name(image.stem + ANNOTATED_SUFFIX + '.png')


_COLONY = re.compile(r'(?:^|[^a-z])(?:col|colony|bumblebox)[-_\s]*0*(\d+)', re.IGNORECASE)


def colony_of(image):
    """The colony number in a file name such as col_12-2021-06-12-nest_image.png, or None."""
    match = _COLONY.search(Path(image).name)
    return int(match.group(1)) if match else None


def same_colony(a, b):
    """Whether two images can be days of one colony: same folder, and same colony number if named."""
    a, b = Path(a), Path(b)
    return a.parent == b.parent and (colony_of(a) is None or colony_of(b) is None or colony_of(a) == colony_of(b))


def composite_part(image):
    """The part of the day a composite was made of ('cooling_recovery'), or None for a whole day."""
    match = _PART.search(Path(image).stem)
    return match.group(1).lower() if match else None


def part_composite(image, part):
    """The composite of part of an image's day made beside it (col_12-2021-06-12-cooling_recovery-nest_image.png
    for col_12-2021-06-12-nest_image.png), or None if it has not been made."""
    image = Path(image)
    match = re.match(r'^(.+?)([-_])nest_image$', image.stem, re.IGNORECASE)
    if match is None or composite_part(image) is not None:
        return None
    path = image.with_name(f'{match.group(1)}{match.group(2)}{part}{match.group(2)}nest_image{image.suffix}')
    return path if path.is_file() else None


def neighbours(images, image):
    """The previous and next day of the same colony and kind of composite, or None.

    A folder holding one image per colony (such as start_of_ramp_images) has no neighbouring days, and a
    composite of part of a day is not the day before or after the whole-day one.
    """
    image = Path(image)
    part = composite_part(image)
    same_folder = [p for p in images if p.parent == image.parent and composite_part(p) == part]
    index = same_folder.index(image)
    previous = same_folder[index - 1] if index > 0 else None
    following = same_folder[index + 1] if index + 1 < len(same_folder) else None
    return (previous if previous is not None and same_colony(previous, image) else None,
            following if following is not None and same_colony(following, image) else None)


def _mtime(path):
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


@dataclass
class FileStatus:
    labels: float | None  # modification times, None when the file is missing
    csv: float | None
    annotated: float | None

    @property
    def labelled(self):
        return self.labels is not None

    @property
    def csv_stale(self):
        return self.labelled and (self.csv is None or self.csv < self.labels)

    @property
    def annotated_stale(self):
        return self.labelled and (self.annotated is None or self.annotated < self.labels)


def file_status(image):
    return FileStatus(_mtime(json_path(image)), _mtime(csv_path(image)), _mtime(annotated_path(image)))


# ---------------------------------------------------------------------------------------- labels

@dataclass
class LabelSet:
    labels: list = field(default_factory=lambda: list(NEST_LABELS))
    source: Path | None = None  # the labelmerc they came from


def find_labels_file(folder):
    """The labelmerc beside the images or one folder up, as LabelNests looks for it."""
    folder = Path(folder)
    for candidate in (folder / LABELS_FILE, folder.parent / LABELS_FILE):
        if candidate.is_file():
            return candidate
    return None


def read_labels_file(path):
    import yaml
    with open(path, encoding='utf-8') as handle:
        config = yaml.safe_load(handle) or {}
    labels = config.get('labels') or []
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError(f'{path} has no list of labels')
    return LabelSet(list(labels), Path(path))


def labels_for(folder):
    path = find_labels_file(folder)
    return read_labels_file(path) if path else LabelSet()


def is_ejected_larvae_label(label):
    """True for a label of ejected larvae, such as "Ejected larvae 1, start of cooling (points)"."""
    return str(label).strip().lower().startswith('ejected')


def is_probe_tip_label(label):
    """True for the point marking a temperature probe's tip, such as "left probe tip (point)"."""
    return str(label).strip() in PROBE_TIP_RECTANGLE


def shape_type_for_label(label):
    """The shape a label's name asks for, such as circle for "Larvae (circles)", or None."""
    text = label.lower()
    for word, shape_type in (('(circle', 'circle'), ('(polygon', 'polygon'), ('(point', 'point'),
                             ('(rectangle', 'rectangle'), ('(line)', 'line'), ('(linestrip', 'linestrip')):
        if word in text:
            return shape_type
    return None


# ---------------------------------------------------------------------------------------- shapes

def new_shape(label, shape_type, points, group_id=None, description=''):
    """A shape with LabelMe 5's keys, in its order."""
    if shape_type not in SHAPE_TYPES:
        raise ValueError(f'Unknown shape type {shape_type!r}')
    return {'label': label, 'points': [[float(x), float(y)] for x, y in points], 'group_id': group_id,
            'description': description, 'shape_type': shape_type, 'flags': {}, 'mask': None}


def circle_radius(points):
    (cx, cy), (ex, ey) = points[0], points[1]
    return math.hypot(ex - cx, ey - cy)


def shapes_signature(shapes):
    return json.dumps(shapes, sort_keys=True, separators=(',', ':'))


def read_nest_map(image):
    """The saved LabelMe data of an image, or None when it has no labels yet."""
    path = json_path(image)
    if not path.is_file():
        return None
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data.get('shapes'), list):
        raise ValueError(f'{path.name} has no LabelMe shapes')
    return data


def image_data(image):
    with open(image, 'rb') as handle:
        return base64.b64encode(handle.read()).decode('utf-8')


def new_map_data(image, size, shapes=()):
    """LabelMe data for an image without labels, with the image embedded as LabelMe stores it."""
    width, height = size
    return {'version': LABELME_VERSION, 'flags': {}, 'shapes': deepcopy(list(shapes)),
            'imagePath': Path(image).name, 'imageData': image_data(image),
            'imageHeight': int(height), 'imageWidth': int(width)}


def seeded_map_data(previous, image, size):
    """The previous day's labels carried onto an image, as LabelNests seeds an unlabelled day.

    Ejected larvae are not carried: they were seen in the previous day's recordings, not in this day's.
    """
    data = deepcopy(previous)
    data['shapes'] = [shape for shape in data.get('shapes', []) if not is_ejected_larvae_label(shape.get('label'))]
    width, height = size
    data['imagePath'] = Path(image).name
    data['imageData'] = image_data(image)
    data['imageHeight'] = int(height)
    data['imageWidth'] = int(width)
    return data


# ---------------------------------------------------------------------------------------- outputs

def csv_rows(data):
    """Brood-map rows, exactly as the 2021 analysis converter writes them.

    Ejected larvae are left out: they are not brood in the nest, and the analysis reads every label with
    "larva" in it as larvae. Object indices still count every shape, as in the JSON.
    """
    rows = []
    for object_index, shape in enumerate(data.get('shapes', [])):
        label, shape_type = shape.get('label'), shape.get('shape_type')
        label_id, points = shape.get('group_id'), shape.get('points', [])
        if shape_type not in CSV_SHAPES or is_ejected_larvae_label(label):
            continue
        if shape_type == 'circle':
            if len(points) < 2:
                continue
            (x, y), (edge_x, edge_y) = points[0], points[1]
            # The legacy formula, not math.hypot: it differs in the last digits and the CSVs are compared.
            radius = ((x - edge_x) ** 2 + (y - edge_y) ** 2) ** 0.5
            rows.append([object_index, label, label_id, 1, shape_type, x, y, radius])
        elif shape_type == 'point':
            if points:
                rows.append([object_index, label, label_id, 1, shape_type, points[0][0], points[0][1], math.nan])
        else:
            rows.extend([object_index, label, label_id, vertex, shape_type, x, y, math.nan]
                        for vertex, (x, y) in enumerate(points, start=1))
    return rows


def csv_text(data):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    writer.writerows(csv_rows(data))
    return buffer.getvalue()


def render_annotated(image_bgr, shapes):
    """The image with every shape and a legend drawn on, as LabelNests made <name>_annotated.png."""
    import cv2
    image = image_bgr.copy()
    used = set()
    thickness = 10
    for shape in shapes:
        label, points = shape.get('label'), shape.get('points', [])
        shape_type = shape.get('shape_type', 'polygon')
        bgr = ANNOTATED_COLORS_BGR.get(label, UNKNOWN_LABEL_BGR)
        used.add((str(label), str(shape_type), bgr))
        ints = [(int(x), int(y)) for x, y in points]
        if shape_type == 'point' and ints:
            cv2.circle(image, ints[0], 10, bgr, thickness=-1)
        elif shape_type == 'circle' and len(ints) >= 2:
            cv2.circle(image, ints[0], int(np.hypot(ints[1][0] - ints[0][0], ints[1][1] - ints[0][1])),
                       bgr, thickness=thickness)
        elif shape_type == 'line' and len(ints) >= 2:
            cv2.line(image, ints[0], ints[1], bgr, thickness=thickness)
        elif shape_type == 'linestrip' and len(ints) >= 2:
            cv2.polylines(image, [np.array(ints, np.int32)], isClosed=False, color=bgr, thickness=thickness)
        elif shape_type == 'polygon' and len(ints) >= 3:
            cv2.polylines(image, [np.array(ints, np.int32)], isClosed=True, color=bgr, thickness=thickness)
        elif shape_type == 'rectangle' and len(ints) >= 2:
            cv2.rectangle(image, ints[0], ints[1], bgr, thickness=thickness)

    height = image.shape[0]
    legend_x, legend_y = 10, height - 60
    rect_w, rect_h, spacing, column_width = 60, 50, 10, 430
    for label, _, bgr in sorted(used):
        if legend_y < 10:
            legend_x += column_width
            legend_y = height - 60
        cv2.rectangle(image, (legend_x, legend_y), (legend_x + rect_w, legend_y + rect_h), bgr, thickness=-1)
        cv2.putText(image, label, (legend_x + rect_w + 20, legend_y + rect_h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        legend_y -= rect_h + spacing
    return image


def history_name(path, stamp):
    return f'{Path(path).name}.{stamp}.bak'


def keep_history(path, stamp):
    """Copy a file into the folder's .nest_map_history/ before it is overwritten. Returns the copy."""
    path = Path(path)
    if not path.is_file():
        return None
    history = path.parent / HISTORY_DIR
    history.mkdir(exist_ok=True)
    copy = history / history_name(path, stamp)
    shutil.copy2(path, copy)
    return copy


def history_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def _write_atomically(path, write):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.tmp')
    try:
        write(temporary)
        if path.exists():
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_text(path, text):
    def write(temporary):
        with open(temporary, 'w', encoding='utf-8', newline='') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    _write_atomically(path, write)


@dataclass
class Saver:
    """Writes nest maps, keeping each file's version from before this session once.

    One Saver lives as long as a labeling window, so the history holds the files as they were
    when labeling began, not one copy per save.
    """
    write_csv: bool = True
    write_annotated: bool = True
    stamp: str = field(default_factory=history_stamp)
    kept: set = field(default_factory=set)

    def _keep(self, path):
        path = Path(path)
        if path not in self.kept:
            keep_history(path, self.stamp)
            self.kept.add(path)

    def save(self, image, data, image_bgr=None):
        """Write the JSON, the ejected-larvae table if it changes, then the CSV and annotated image when they
        are on. Returns the paths written."""
        image = Path(image)
        written = []
        target = json_path(image)
        self._keep(target)
        _write_text(target, json.dumps(data, indent=2))
        written.append(target)
        table = self.save_ejected_larvae(image, data)
        if table is not None:
            written.append(table)
        if self.write_csv:
            written.append(self.save_csv(image, data))
        if self.write_annotated:
            written.append(self.save_annotated(image, data, image_bgr))
        return written

    def save_csv(self, image, data):
        target = csv_path(image)
        self._keep(target)
        _write_text(target, csv_text(data))
        return target

    def save_ejected_larvae(self, image, data):
        """Bring an image's rows of the ejected-larvae table (core/ejected_larvae.py) up to date with `data`.
        Returns the table's path, or None when it did not change."""
        from core.ejected_larvae import updated_table
        update = updated_table(image, data)
        if update is None:
            return None
        table, text = update
        self._keep(table)
        _write_text(table, text)
        return table

    def rebuild_ejected_larvae(self, images):
        """Rewrite the ejected-larvae tables of these images from every map in their folders.
        Returns [(table, rows)], leaving out tables that would be empty and are not there yet."""
        from core.ejected_larvae import rebuilt_table, table_path
        written = []
        for table in sorted({table_path(image) for image in images}):
            text, count = rebuilt_table(table)
            if count or table.is_file():
                self._keep(table)
                _write_text(table, text)
                written.append((table, count))
        return written

    def save_annotated(self, image, data, image_bgr=None):
        import cv2
        if image_bgr is None:
            image_bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError(f'Cannot read {Path(image).name}')
        target = annotated_path(image)
        rendered = render_annotated(image_bgr, data.get('shapes', []))

        def write(temporary):
            ok, encoded = cv2.imencode('.png', rendered)
            if not ok:
                raise ValueError(f'Cannot write {target.name}')
            temporary.write_bytes(encoded.tobytes())
        _write_atomically(target, write)
        return target

    def remove_labels(self, image):
        """Move an image's JSON into the history (LabelMe's Delete File, but recoverable), and take its
        ejected larvae out of the table."""
        target = json_path(image)
        if target.is_file():
            history = target.parent / HISTORY_DIR
            history.mkdir(exist_ok=True)
            destination = history / history_name(target, history_stamp() + '-removed')
            shutil.move(str(target), destination)
            self.save_ejected_larvae(image, {'shapes': []})
            return destination
        return None


def write_folder_csvs(images, saver):
    """Write the CSV of every labelled image. Returns how many were written."""
    count = 0
    for image in images:
        data = read_nest_map(image)
        if data is not None:
            saver.save_csv(image, data)
            count += 1
    return count
