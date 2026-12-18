"""Compact, pixel-exact display measurements for instance-ID masks."""

from dataclasses import dataclass
import weakref

import cv2
import numpy as np
from scipy import ndimage

# Locating every instance in one pass keeps a table with an entry per ID up to
# the largest one, so arrays with very large IDs are measured one at a time.
MAX_LOCATED_ID = 100_000


@dataclass(frozen=True)
class MaskGeometry:
    area: int = 0
    bbox: tuple | None = None
    centroid: tuple | None = None


def measure_mask(mask, bbox=None):
    """Area, bounding box and centroid of a mask's nonzero pixels.

    bbox is the (x, y, width, height) around them when the caller already has it, which saves
    reading the whole array to find it.
    """
    if mask is None:
        return MaskGeometry()
    binary = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(binary) if bbox is None else bbox
    if not width or not height:
        return MaskGeometry()
    moments = cv2.moments(binary[y:y + height, x:x + width], binaryImage=True)
    area = int(moments['m00'])
    return MaskGeometry(area, (x, y, width, height),
                        (x + moments['m10'] / area, y + moments['m01'] / area))


# id(array) -> (weak reference to it, its box), for arrays whose pixels cannot change (see
# remember_mask_box). A save asks for the box of each mask several times over: to tell whether the
# mask changed, to put it in the frame's ID image, to encode it and to record what was saved.
_KNOWN_BOXES = {}


def _unchangeable(mask):
    return isinstance(mask, np.ndarray) and not mask.flags.writeable and mask.base is None


def remember_mask_box(mask, box):
    """Note the box around a mask so that mask_box need not read the whole array to find it.

    Only for an array that owns its pixels and is marked read-only, and only for as long as it
    lives; for any other array this does nothing and mask_box scans as usual.
    """
    if _unchangeable(mask):
        key = id(mask)
        _KNOWN_BOXES[key] = (weakref.ref(mask, lambda _reference, key=key: _KNOWN_BOXES.pop(key, None)),
                             None if box is None else tuple(int(value) for value in box))


def mask_box(mask):
    """(x, y, width, height) around a 2-D mask's pixels above zero, or None if it has none.

    The box of an array that cannot change is found once and remembered while the array lives.
    """
    original = mask
    known = _KNOWN_BOXES.get(id(mask))
    if known is not None and known[0]() is mask and _unchangeable(mask):
        return known[1]
    mask = np.asarray(mask)
    transposed = False
    if mask.dtype == np.bool_:
        mask = mask.view(np.uint8) if mask.flags.c_contiguous else mask.astype(np.uint8)
    elif mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8)  # as everywhere a mask is read: a pixel counts if above zero
    elif not mask.flags.c_contiguous:
        if mask.flags.f_contiguous:
            # Masks decoded by pycocotools are stored column by column. Their transpose is an
            # ordinary row-by-row array, which OpenCV reads in place; the mask it would first copy.
            mask, transposed = mask.T, True
        else:
            mask = np.ascontiguousarray(mask)
    x, y, width, height = cv2.boundingRect(mask)
    if transposed:
        x, y, width, height = y, x, height, width
    box = (x, y, width, height) if width and height else None
    remember_mask_box(original, box)
    return box


WHOLE_ARRAY = 'whole array'  # write_mask_into could not say where it wrote


def write_mask_into(labels, mask, instance_id, box=None):
    """labels[mask > 0] = instance_id, touching only the mask's bounding box.

    A frame's annotations arrive as one full-frame mask per instance. Writing each into the ID array
    the plain way reads and writes the whole frame per instance (about 12 ms each on a 4056 x 3040
    frame, 0.4 s for 32 instances); finding the box first takes under 1 ms and the rest is the size
    of the instance. box is the (x, y, width, height) around the mask's pixels when the caller has
    it already, which saves that too.

    Returns the box written inside, None if the mask is empty, or WHOLE_ARRAY for a mask this
    cannot take a box of.
    """
    if mask.ndim != 2:
        labels[mask > 0] = instance_id
        return WHOLE_ARRAY
    if box is None:
        box = mask_box(mask)
    if box is None:
        return None
    x, y, width, height = box
    region = (slice(y, y + height), slice(x, x + width))
    labels[region][mask[region] > 0] = instance_id
    return (x, y, width, height)


def locate_instances(mask):
    """{instance ID: (row slice, column slice)} for every instance, from one pass.

    Measuring instances one at a time scans the whole array once per instance,
    which takes about a second on a frame with a hundred bees. Returns None when
    the array can't be handled this way, so the caller measures the old way.
    """
    if mask.ndim != 2 or not mask.size or not np.issubdtype(mask.dtype, np.integer):
        return None
    largest = int(mask.max())
    if largest > MAX_LOCATED_ID:
        return None
    if largest <= 0:
        return {}
    return {instance_id: box
            for instance_id, box in enumerate(ndimage.find_objects(mask, max_label=largest), 1)
            if box is not None}


def measure_located(mask, instance_id, box):
    """measure_mask(mask == instance_id), reading only the instance's bounding box."""
    y, x = box[0].start, box[1].start
    moments = cv2.moments((mask[box] == instance_id).astype(np.uint8), binaryImage=True)
    area = int(moments['m00'])
    return MaskGeometry(area, (x, y, box[1].stop - x, box[0].stop - y),
                        (x + moments['m10'] / area, y + moments['m01'] / area))


def locate_instance(mask, instance_id, area=None):
    """(row slice, column slice) tightly around one instance, or None if it has no pixels.

    area limits the search to a (row slice, column slice) the instance is known to lie in; without
    it the whole array is read.
    """
    if area is None:
        area = (slice(0, mask.shape[0]), slice(0, mask.shape[1]))
    x, y, width, height = cv2.boundingRect((mask[area] == instance_id).view(np.uint8))
    if not width or not height:
        return None
    top, left = area[0].start + y, area[1].start + x
    return (slice(top, top + height), slice(left, left + width))


def _union(first, second):
    return (slice(min(first[0].start, second[0].start), max(first[0].stop, second[0].stop)),
            slice(min(first[1].start, second[1].start), max(first[1].stop, second[1].stop)))


class MaskGeometryCache:
    """Cache scalars, not pixel copies; callers invalidate after in-place writes.

    A newly seen array is scanned once to find where every instance is. After an in-place edit only
    the edited instances are looked for again, each inside the rectangle it could be in when the
    caller says where the edit was.
    """

    def __init__(self):
        self._categories = {}

    def invalidate(self, category=None):
        if category is None:
            self._categories.clear()
        else:
            self._categories.pop(category, None)

    def invalidate_instances(self, category, instance_ids, region=None):
        """Discard measurements only for instances affected by an in-place edit.

        The affected instances are looked for again on the next use, since an edit may add an
        instance or erase the last pixel of an overlapped neighbour. Other measurements stay.
        region is the (x, y, width, height) rectangle outside which no pixel changed, when the
        caller knows it: each instance is then searched for in that rectangle and where it was
        before, instead of in the whole array (about 10 ms each on a 4056 x 3040 frame).
        Whole-array replacements still use invalidate(category).
        """
        entry = self._categories.get(category)
        if entry is None:
            return
        instance_ids = [int(instance_id) for instance_id in instance_ids if int(instance_id) > 0]
        for instance_id in instance_ids:
            entry['geometry'].pop(instance_id, None)
        if not entry['complete']:
            # Where the instances are is not known (never scanned, or IDs too large for one pass):
            # the next use scans the whole array.
            if entry['boxes'] is not None:
                for instance_id in instance_ids:
                    entry['boxes'].pop(instance_id, None)
            entry['ids'] = None
            return
        area = None
        if region is not None:
            x, y, width, height = (int(value) for value in region)
            area = (slice(y, y + height), slice(x, x + width))
        stale = entry['stale']
        for instance_id in instance_ids:
            before = entry['boxes'].pop(instance_id, None)
            if instance_id in stale:
                # Already waiting to be found: where it was before the earlier edit is in there.
                before = stale[instance_id]
                if before is None:
                    continue  # the whole array will be read anyway
            if area is None:
                stale[instance_id] = None
            else:
                stale[instance_id] = area if before is None else _union(before, area)

    def start_from(self, category, mask, written):
        """Take a newly filled array's instances from where they were written, without scanning it.

        written is {instance ID: the (x, y, width, height) rectangle its pixels were written in, or
        None if that is not known}, and must name every instance in the array. Each is looked for
        inside its rectangle on first use, so one painted over by a later one still gets its true
        extent, or is found to be gone. Scanning a 4056 x 3040 array for its instances takes 15 ms.
        """
        stale = {}
        for instance_id, box in written.items():
            if int(instance_id) > 0:
                stale[int(instance_id)] = None if box is None else (
                    slice(int(box[1]), int(box[1] + box[3])), slice(int(box[0]), int(box[0] + box[2])))
        self._categories[category] = {'source': weakref.ref(mask), 'ids': None, 'geometry': {},
                                      'boxes': {}, 'complete': True, 'stale': stale}

    def _entry(self, category, mask):
        entry = self._categories.get(category)
        if entry is None or entry['source']() is not mask:
            entry = {'source': weakref.ref(mask), 'ids': None, 'geometry': {}, 'boxes': None,
                     'complete': False, 'stale': {}}
            self._categories[category] = entry
        return entry

    def _boxes(self, entry, mask):
        """Bounding slices of every instance ({} if the array can't be scanned in one pass)."""
        if entry['boxes'] is None:
            located = locate_instances(mask)
            entry['boxes'] = located or {}
            # complete: every instance in the array has a box here, so one without is not there.
            entry['complete'] = located is not None
            entry['stale'] = {}
            if located is not None and entry['ids'] is None:
                entry['ids'] = tuple(located)  # ascending, as np.unique gives them
        elif entry['stale'] or (entry['complete'] and entry['ids'] is None):
            for instance_id, area in entry['stale'].items():
                box = locate_instance(mask, instance_id, area)
                if box is not None:
                    entry['boxes'][instance_id] = box
            entry['stale'] = {}
            entry['ids'] = tuple(sorted(entry['boxes']))
        return entry['boxes']

    def located(self, category, mask):
        """{instance ID: (row slice, column slice)} for every instance in the array, or None if the
        array is one whose instances cannot all be placed (see locate_instances). Do not change it."""
        if mask is None:
            return None
        entry = self._entry(category, mask)
        boxes = self._boxes(entry, mask)
        return boxes if entry['complete'] else None

    def instance_ids(self, category, mask):
        if mask is None:
            self.invalidate(category)
            return ()
        entry = self._entry(category, mask)
        self._boxes(entry, mask)
        if entry['ids'] is None:
            entry['ids'] = tuple(int(value) for value in np.unique(mask) if value > 0)
        return entry['ids']

    def geometry(self, category, mask, instance_id):
        if mask is None:
            self.invalidate(category)
            return MaskGeometry()
        entry = self._entry(category, mask)
        if instance_id not in entry['geometry']:
            box = self._boxes(entry, mask).get(instance_id)
            if box is not None:
                measured = measure_located(mask, instance_id, box)
            elif entry['complete']:
                measured = MaskGeometry()  # not in the array: no need to read it to find that out
            else:
                measured = measure_mask(mask == instance_id)
            entry['geometry'][instance_id] = measured
        return entry['geometry'][instance_id]
