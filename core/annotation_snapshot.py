"""Independent canvas snapshots for background annotation preparation.

Only category ID rasters and the active edit buffer are copied on the UI thread.
Expanding one full-image binary mask per instance happens in the save worker.
No Qt objects or writable canvas buffers cross the thread boundary.
"""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from core.coco_masks import mask_box, remember_mask_box


@dataclass(frozen=True)
class AnnotationSnapshot:
    sources: tuple
    metadata: dict
    editing_id: int
    editing_mask: object
    # {(category, instance ID): (x, y, width, height) or None}: where each instance is, as the
    # canvas knew it when the snapshot was taken. With it each mask is built by reading only its
    # box of the copied ID array instead of the whole frame.
    boxes: dict = field(default_factory=dict)

    @classmethod
    def capture(cls, canvas):
        metadata = deepcopy(canvas.annotation_metadata)
        editing_id = canvas.editing_instance_id
        editing_mask = canvas.editing_mask
        editing_category = metadata.get(editing_id, {}).get('category', 'bee')
        sources, boxes = [], {}
        for category, raster in canvas._mask_sources():
            if raster is None:
                continue
            ids = list(canvas._stored_instance_ids(category, raster))
            for instance_id in ids:
                boxes[(category, instance_id)] = canvas._geometry_cache.geometry(category, raster, instance_id).bbox
            if editing_id > 0 and editing_mask is not None and editing_category == category:
                if editing_id not in ids:
                    ids.append(editing_id)
            if ids:
                # Everything outside the instances' boxes is background, so only the boxes are
                # copied into a blank array: 5 ms for a frame of bees with a hive, where copying
                # three whole 49 MB arrays held the window for 15 ms at every autosave.
                located = canvas._geometry_cache.located(category, raster)
                if located is None:
                    copied = raster.copy()
                else:
                    copied = np.zeros(raster.shape, dtype=raster.dtype)
                    for region in located.values():
                        copied[region] = raster[region]
                copied.flags.writeable = False
                sources.append((category, copied, tuple(ids)))
        if editing_mask is not None:
            editing_mask = editing_mask.copy()
            editing_mask.flags.writeable = False
        return cls(tuple(sources), metadata, editing_id, editing_mask, boxes)

    def annotations(self):
        """Reproduce get_annotations, including empty edits and bbox-only labels.

        The masks are whole-frame arrays, as everywhere, but each is filled in only inside the
        instance's box, and is marked read-only with that box noted (core.coco_masks), so that
        saving it need not read the whole frame again either.
        """
        annotations = []
        for category, raster, ids in self.sources:
            for instance_id in ids:
                if instance_id == self.editing_id and self.editing_mask is not None:
                    binary = self.editing_mask.copy()
                    box = mask_box(binary)
                else:
                    known = (category, instance_id) in self.boxes
                    box = self.boxes[(category, instance_id)] if known else mask_box(raster == instance_id)
                    binary = np.zeros(raster.shape, dtype=np.uint8)
                    if box is not None:
                        x, y, width, height = box
                        region = np.s_[y:y + height, x:x + width]
                        binary[region][raster[region] == instance_id] = 255
                binary.flags.writeable = False
                remember_mask_box(binary, box)
                ann = deepcopy(self.metadata.get(instance_id, {}))
                if box is None:
                    area = 0
                else:
                    x, y, width, height = box
                    area = int(np.count_nonzero(binary[y:y + height, x:x + width]))
                ann.update(mask=binary, label=ann.get('label', f'instance_{instance_id}'),
                           area=area, mask_id=int(instance_id), category=category)
                if box is not None:
                    ann['bbox'] = [int(value) for value in box]
                annotations.append(ann)
        added = {ann['mask_id'] for ann in annotations}
        for instance_id, metadata in self.metadata.items():
            if (metadata.get('bbox_only', False) and instance_id not in added
                    and metadata.get('bbox') is not None and metadata['bbox'] != [0, 0, 0, 0]):
                ann = deepcopy(metadata)
                ann.update(mask_id=int(instance_id), bbox_only=True)
                annotations.append(ann)
        return annotations


@dataclass(frozen=True)
class SnapshotSave:
    snapshot: AnnotationSnapshot
    frame_categories: frozenset
    save_frame: bool
    save_video: bool
    revision: int
