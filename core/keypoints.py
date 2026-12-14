"""Optional per-instance keypoints (pose landmarks such as head, thorax, abdomen tip).

Keypoints are off unless a project turns them on (see ``KeypointConfig`` and
``project.json`` key ``"keypoints"``). When used, each annotated instance may carry

    ann["keypoints"] = {"head": [x, y, 2], "thorax": [x, y, 1], ...}

``x, y`` are full-resolution image pixels (floats). The third value follows the COCO
convention: 2 = visible, 1 = labelled but not visible (occluded), 0 = not labelled.
Unlabelled points are normally omitted. Names not in the current configuration are
kept unchanged, so frames survive a later change of keypoint list.

This module has no Qt dependency; the canvas layer and exporters build on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

VISIBLE = 2
OCCLUDED = 1
UNLABELLED = 0

PROJECT_KEY = 'keypoints'
INSTANCE_KEY = 'keypoints'
# Body axis first (the thorax usually comes from the ArUco tag; the thorax-abdomen joint is the
# petiole, where the body bends), then once around the bee: left antenna, left legs front to
# back, right legs back to front, right antenna. Each leg goes from the body outwards: the
# femur-tibia joint, the tibia-tarsus joint, then the tip of the tarsus. Points that aren't
# visible are skipped. Left and right are the bee's own left and right.
BODY_AXIS = ('head', 'thorax', 'thorax_abdomen_joint', 'abdomen_tip')
ANTENNA_TIPS = ('left_antenna_tip', 'right_antenna_tip')
LEG_POINTS = ('femur_tibia_joint', 'tibia_tarsus_joint', 'tarsus_tip')
LEG_CHAINS = tuple(tuple(f'{side}_{leg}_{point}' for point in LEG_POINTS)
                   for side, legs in (('left', ('front', 'mid', 'hind')),
                                      ('right', ('hind', 'mid', 'front')))
                   for leg in legs)
DEFAULT_KEYPOINT_NAMES = (*BODY_AXIS, ANTENNA_TIPS[0],
                          *(name for chain in LEG_CHAINS for name in chain), ANTENNA_TIPS[1])
# Earlier name of a default keypoint -> its current name. A project keeps the names it was
# saved with. Once its list uses the current name, points saved under the earlier name are
# read as that keypoint (``with_current_names``), so labelled points survive the rename.
EARLIER_NAMES = {chain[-1].replace('_tarsus_tip', '_leg_tip'): chain[-1] for chain in LEG_CHAINS}
CONFIG_VERSION = 1


def default_edges(names):
    """Default lines between the keypoints in ``names``.

    The body axis and each leg are joined through whichever of their points are defined, a
    leg starting from the thorax. So a list without the thorax-abdomen joint joins the thorax
    to the abdomen tip, and one with leg tips but no leg joints joins the thorax to each tip.
    """
    earlier = {current: old for old, current in EARLIER_NAMES.items()}
    axis = [name for name in BODY_AXIS if name in names]
    edges = list(zip(axis, axis[1:]))
    edges.extend(('head', tip) for tip in ANTENNA_TIPS if 'head' in names and tip in names)
    for chain in LEG_CHAINS:
        points = [name if name in names else earlier.get(name) for name in chain]
        points = [name for name in points if name in names]
        if 'thorax' in names:
            points.insert(0, 'thorax')
        edges.extend(zip(points, points[1:]))
    return tuple(edges)


def with_current_names(points, names):
    """``points`` (name -> point) with earlier keypoint names read as the current ones.

    Only where the list ``names`` has the current name and not the earlier one, and the
    current name has no point of its own. Everything else is returned unchanged.
    """
    renamed = {old: current for old, current in EARLIER_NAMES.items()
               if old in points and current in names and old not in names and current not in points}
    if not renamed:
        return points
    return {renamed.get(name, name): point for name, point in points.items()}


def symmetric_pairs(names):
    """``(left_x, right_x)`` pairs present in ``names``; pose tools swap these on mirroring."""
    pairs = []
    for name in names:
        if name.startswith('left_') and 'right_' + name[len('left_'):] in names:
            pairs.append((name, 'right_' + name[len('left_'):]))
    return tuple(pairs)


def _clean_name(name):
    text = str(name).strip().lower().replace(' ', '_').replace('-', '_')
    if not text or not all(ch.isalnum() or ch == '_' for ch in text):
        raise ValueError(f'Keypoint names may use letters, digits and underscores only: {name!r}')
    return text


@dataclass(frozen=True)
class KeypointConfig:
    """Project-level keypoint definition."""

    names: tuple = DEFAULT_KEYPOINT_NAMES
    edges: tuple | None = None  # None: the default lines between keypoints that exist
    category: str = 'bee'
    enabled: bool = True
    # Keypoint filled from an instance's ArUco marker centre on request (or None).
    marker_keypoint: str | None = 'thorax'
    extra: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        names = tuple(_clean_name(n) for n in self.names)
        if not names:
            raise ValueError('A keypoint configuration needs at least one keypoint.')
        if len(set(names)) != len(names):
            raise ValueError('Keypoint names must be unique.')
        source = self.edges if self.edges is not None else default_edges(names)
        edges = []
        for edge in source:
            a, b = (_clean_name(n) for n in edge)
            if a not in names or b not in names:
                raise ValueError(f'Skeleton edge {a}-{b} uses a keypoint that is not defined.')
            if a == b:
                raise ValueError(f'Skeleton edge {a}-{b} connects a keypoint to itself.')
            if (a, b) not in edges and (b, a) not in edges:
                edges.append((a, b))
        marker = self.marker_keypoint
        if marker is not None:
            marker = _clean_name(marker)
            if marker not in names:
                marker = None
        object.__setattr__(self, 'names', names)
        object.__setattr__(self, 'edges', tuple(edges))
        object.__setattr__(self, 'marker_keypoint', marker)

    @property
    def symmetries(self):
        return symmetric_pairs(self.names)

    def to_dict(self):
        data = dict(self.extra)
        data.update(
            version=CONFIG_VERSION,
            enabled=bool(self.enabled),
            category=self.category,
            names=list(self.names),
            edges=[list(e) for e in self.edges],
            symmetries=[list(p) for p in self.symmetries],  # derived from left_/right_ names
            marker_keypoint=self.marker_keypoint,
        )
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('Keypoint settings must be a JSON object.')
        known = {'version', 'enabled', 'category', 'names', 'edges', 'marker_keypoint', 'symmetries'}
        return cls(
            names=tuple(data.get('names') or DEFAULT_KEYPOINT_NAMES),
            edges=(tuple(tuple(e) for e in data['edges'])
                   if data.get('edges') is not None else None),
            category=str(data.get('category') or 'bee'),
            enabled=bool(data.get('enabled', True)),
            marker_keypoint=data.get('marker_keypoint', 'thorax'),
            extra={k: v for k, v in data.items() if k not in known},
        )

    def coco_category_fields(self):
        """COCO ``keypoints`` and 1-based ``skeleton`` for a category entry."""
        index = {name: i + 1 for i, name in enumerate(self.names)}
        return {
            'keypoints': list(self.names),
            'skeleton': [[index[a], index[b]] for a, b in self.edges],
        }


def default_config():
    return KeypointConfig()


def config_from_project_info(project_info):
    """Return the enabled ``KeypointConfig`` stored in project info, else None.

    Malformed settings are treated as "off" rather than raising, so a bad edit
    can never stop a project from opening.
    """
    if not isinstance(project_info, dict):
        return None
    data = project_info.get(PROJECT_KEY)
    if not data:
        return None
    try:
        config = KeypointConfig.from_dict(data)
    except (TypeError, ValueError):
        return None
    return config if config.enabled else None


def stored_project_config(project_info):
    """The stored configuration even when turned off (for the settings dialog), or None."""
    if not isinstance(project_info, dict):
        return None
    data = project_info.get('project_info', project_info).get(PROJECT_KEY)
    if not data:
        return None
    try:
        return KeypointConfig.from_dict(data)
    except (TypeError, ValueError):
        return None


def read_project_config(project_path):
    """Enabled keypoint configuration of the project at ``project_path``, else None."""
    from core.annotation_scope import read_project_info
    info = read_project_info(project_path)
    return config_from_project_info(info.get('project_info', info))


def save_project_config(project_path, config, enabled=True):
    """Write the project's keypoint settings to ``annotations/project.json``.

    Like the annotation policy, this is a project-setup change: refused in published
    backups/sync folders and in contributors' assigned workspaces. Turning keypoints
    off keeps the stored names and leaves keypoints already saved in frames untouched.
    """
    from copy import deepcopy
    from pathlib import Path

    from core.annotation_scope import read_project_info
    from core.assigned_work import require_full_project
    from core.project_sync import _write_json, require_working_project

    require_working_project(project_path)
    require_full_project(project_path)
    info = read_project_info(project_path)
    updated = deepcopy(info)
    body = updated.get('project_info', updated)
    data = config.to_dict()
    data['enabled'] = bool(enabled)
    body[PROJECT_KEY] = data
    _write_json(Path(project_path) / 'annotations/project.json', updated)
    return updated


def parse_names(text):
    """Keypoint names from text: one per line or comma-separated, in order."""
    parts = [p for chunk in str(text).replace(',', '\n').splitlines() for p in [chunk.strip()] if p]
    return tuple(_clean_name(p) for p in parts)


def parse_edges(text):
    """Skeleton edges from text like ``head-thorax, thorax-abdomen_tip``."""
    edges = []
    for chunk in str(text).replace(';', ',').replace('\n', ',').split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        for sep in ('->', '--', '-', ':'):
            if sep in chunk:
                a, b = chunk.split(sep, 1)
                edges.append((_clean_name(a), _clean_name(b)))
                break
        else:
            raise ValueError(f'Write each edge as name-name: {chunk!r}')
    return tuple(edges)


def format_edges(edges):
    return ', '.join(f'{a}-{b}' for a, b in edges)


def normalize_point(value):
    """``[x, y, v]`` with float x, y and int v in {1, 2}; None if missing/invalid/unlabelled."""
    if value is None:
        return None
    try:
        if isinstance(value, dict):
            x, y = value['x'], value['y']
            v = value.get('v', value.get('visibility', VISIBLE))
        else:
            x, y = value[0], value[1]
            v = value[2] if len(value) > 2 else VISIBLE
        x, y, v = float(x), float(y), int(v)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or v not in (OCCLUDED, VISIBLE):
        return None
    return [x, y, v]


def get_keypoints(metadata, names=None):
    """Clean copy of an instance's labelled keypoints (``{}`` when none).

    With the project's keypoint ``names``, points saved under an earlier name of a keypoint
    in that list are returned under its current name (see ``with_current_names``).
    """
    raw = (metadata or {}).get(INSTANCE_KEY)
    if not isinstance(raw, dict):
        return {}
    out = {}
    for name, value in raw.items():
        point = normalize_point(value)
        if point is not None:
            out[str(name)] = point
    return with_current_names(out, names) if names else out


def set_keypoints(metadata, keypoints):
    """Store keypoints on instance metadata; removes the key when empty."""
    clean = {name: normalize_point(p) for name, p in (keypoints or {}).items()}
    clean = {name: p for name, p in clean.items() if p is not None}
    if clean:
        metadata[INSTANCE_KEY] = clean
    else:
        metadata.pop(INSTANCE_KEY, None)
    return clean


def with_point(keypoints, name, x, y, visibility=VISIBLE):
    out = dict(keypoints or {})
    out[name] = [float(x), float(y), int(visibility)]
    return out


def without_point(keypoints, name):
    out = dict(keypoints or {})
    out.pop(name, None)
    return out


def with_toggled_visibility(keypoints, name):
    out = dict(keypoints or {})
    if name in out:
        x, y, v = out[name]
        out[name] = [x, y, OCCLUDED if v == VISIBLE else VISIBLE]
    return out


def next_unlabelled(keypoints, names, after=None, skip=()):
    """First name in ``names`` without a point and not in ``skip``, searching after
    ``after`` and wrapping."""
    names = list(names)
    if not names:
        return None
    start = names.index(after) + 1 if after in names else 0
    for offset in range(len(names)):
        name = names[(start + offset) % len(names)]
        if name not in (keypoints or {}) and name not in skip:
            return name
    return None


def nearest_keypoint(instances, x, y, max_distance):
    """Closest labelled point to (x, y) within ``max_distance`` image pixels.

    ``instances`` maps instance id -> keypoints dict. Returns
    ``(instance_id, name, distance)`` or None.
    """
    best = None
    for instance_id, keypoints in instances.items():
        for name, point in (keypoints or {}).items():
            d = math.hypot(point[0] - x, point[1] - y)
            if d <= max_distance and (best is None or d < best[2]):
                best = (instance_id, name, d)
    return best


def merge_keypoints(target, source):
    """Keypoints for an instance merged into another: target's points win."""
    out = dict(source or {})
    out.update(target or {})
    return out


def marker_center(metadata):
    """(x, y) of an instance's ArUco marker centre, or None."""
    marker = (metadata or {}).get('marker')
    if not isinstance(marker, dict):
        return None
    center = marker.get('center')
    try:
        x, y = float(center[0]), float(center[1])
    except (TypeError, IndexError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def coco_keypoints(keypoints, names):
    """COCO ``keypoints`` flat list and ``num_keypoints`` for one instance."""
    flat, count = [], 0
    for name in names:
        point = normalize_point((keypoints or {}).get(name))
        if point is None:
            flat.extend([0, 0, UNLABELLED])
        else:
            flat.extend([round(point[0], 2), round(point[1], 2), point[2]])
            count += 1
    return flat, count


def coco_add_category_fields(categories, config):
    """Add ``keypoints``/``skeleton`` to the configured category entry (in place)."""
    if config is None:
        return categories
    for category in categories:
        if category.get('name') == config.category:
            category.update(config.coco_category_fields())
    return categories


def coco_add_instance_keypoints(coco_ann, ann, config):
    """Add COCO ``keypoints``/``num_keypoints`` for instances of the configured category.

    Every such instance gets the fields (``num_keypoints`` 0 when unlabelled), following
    COCO; other categories and projects without keypoints are left unchanged.
    """
    if config is None or ann.get('category', 'bee') != config.category:
        return coco_ann
    flat, count = coco_keypoints(get_keypoints(ann, config.names), config.names)
    coco_ann['keypoints'] = flat
    coco_ann['num_keypoints'] = count
    return coco_ann


def summary_text(keypoints, names, skipped=()):
    """Short status like ``head ✓  thorax (hidden)  abdomen tip –  left antenna tip skipped``."""
    parts = []
    for name in names:
        point = (keypoints or {}).get(name)
        label = name.replace('_', ' ')
        if point is None:
            parts.append(f'{label} skipped' if name in skipped else f'{label} –')
        elif point[2] == OCCLUDED:
            parts.append(f'{label} (hidden)')
        else:
            parts.append(f'{label} ✓')
    return '  '.join(parts)
