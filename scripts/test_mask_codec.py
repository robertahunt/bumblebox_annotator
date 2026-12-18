"""Masks are read, written and compared inside the box around their pixels, with the same results.

Saving a frame built, encoded and fingerprinted one whole-frame mask per instance (0.8 s of work in
the save thread for 32 instances on a 4056 x 3040 frame) and reading one decoded each from the whole
frame (0.23 s). These tests pin the replacements to what the whole-frame code gave.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from PyQt6.QtWidgets import QApplication

from core import coco_masks, mask_geometry
from core.annotation import AnnotationManager, _png_size
from core.annotation_snapshot import AnnotationSnapshot
from core.coco_masks import decode_segmentation_255, encode_mask, rle_counts
from core.contributors import annotation_digest, new_session
from core.mask_geometry import (WHOLE_ARRAY, MaskGeometryCache, mask_box, remember_mask_box,
                                write_mask_into)
from gui.canvas import ImageCanvas


def whole_frame_encode(mask):
    rle = mask_utils.encode(np.asfortranarray(np.asarray(mask) > 0, dtype=np.uint8))
    return {'size': list(rle['size']), 'counts': rle['counts'].decode('ascii')}


def whole_frame_decode(segmentation):
    rle = dict(segmentation, counts=segmentation['counts'].encode('ascii'))
    return np.multiply(mask_utils.decode(rle), 255)


def reference_box(mask):
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def sample_masks():
    rng = np.random.default_rng(11)
    masks = []
    for height, width in ((1, 1), (1, 9), (9, 1), (6, 7), (40, 57), (120, 160)):
        masks += [np.zeros((height, width), np.uint8), np.full((height, width), 255, np.uint8)]
        masks += [(rng.random((height, width)) < density).astype(np.uint8) * 255 for density in (0.03, 0.4, 0.97)]
        for corner in ((0, 0), (-1, -1), (0, -1), (-1, 0)):
            mask = np.zeros((height, width), np.uint8)
            mask[corner] = 1
            masks.append(mask)
        mask = np.zeros((height, width), np.uint8)
        mask[:, width // 2:] = 255  # whole columns: one run goes on from column to column
        masks.append(mask)
        mask = np.zeros((height, width), np.uint8)
        mask[height // 2:, :] = 255  # every column ends in the mask
        masks.append(mask)
        if width > 3:
            mask = np.zeros((height, width), np.uint8)
            mask[:, 1:3] = 255
            mask[0, 2] = 0  # a run reaching the bottom of one column and one starting below the top of the next
            masks.append(mask)
        masks.append(np.asfortranarray((rng.random((height, width)) < 0.5).astype(np.uint8)))
        masks.append(rng.random((height, width)) < 0.5)                       # bool
        masks.append((rng.random((height, width)) < 0.5).astype(np.int32) * 7)  # another type
        masks.append(rng.integers(-3, 3, (height, width), dtype=np.int16))     # negatives are not mask
        for _ in range(5):
            mask = np.zeros((height, width), np.uint8)
            top, left = int(rng.integers(0, height)), int(rng.integers(0, width))
            bottom, right = int(rng.integers(top, height)) + 1, int(rng.integers(left, width)) + 1
            mask[top:bottom, left:right] = (rng.random((bottom - top, right - left)) < 0.6) * 255
            masks.append(mask)
    return masks


class CodecTests(unittest.TestCase):
    def test_encoding_and_decoding_equal_pycocotools_on_the_whole_frame(self):
        masks = sample_masks()
        for limit in (10 ** 6, 0, 30):  # NumPy on the box, pycocotools on the columns, and a mix
            with patch.object(coco_masks, 'BOX_PIXELS_FOR_NUMPY', limit):
                for index, mask in enumerate(masks):
                    expected = whole_frame_encode(mask)
                    self.assertEqual(encode_mask(mask), expected, (limit, index))
                    self.assertEqual(encode_mask(mask, box=reference_box(mask)), expected, (limit, index))
                    decoded = decode_segmentation_255(expected, *mask.shape)
                    np.testing.assert_array_equal(decoded, whole_frame_decode(expected))
                    self.assertEqual(decoded.dtype, np.uint8)
                    self.assertTrue(decoded.flags.writeable)  # callers edit loaded masks in place

    def test_the_box_of_a_mask(self):
        for mask in sample_masks():
            self.assertEqual(mask_box(mask), reference_box(mask))

    def test_run_lengths_read_from_the_compressed_text(self):
        for counts in ([12], [0, 12], [5, 3, 4], [0, 1, 0, 1, 10], [3, 2, 0, 4, 3], [1000, 20000, 31, 33000, 1],
                       [7, 1, 7, 1, 7, 1, 7, 1, 6, 2, 5, 3, 100000, 40, 2]):
            height = sum(counts)
            text = mask_utils.frPyObjects({'size': [height, 1], 'counts': counts}, height, 1)['counts'].decode()
            self.assertEqual(rle_counts(text).tolist(), counts)
        self.assertEqual(rle_counts('').tolist(), [])
        with self.assertRaises(ValueError):
            rle_counts('P')  # says another character follows, and none does

    def test_text_that_is_not_a_mask_of_this_size_is_refused(self):
        good = whole_frame_encode(np.eye(6, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            decode_segmentation_255(good, 6, 7)
        short = mask_utils.frPyObjects({'size': [6, 5], 'counts': [3, 2, 25]}, 6, 5)['counts'].decode()
        with self.assertRaisesRegex(ValueError, 'add up'):
            decode_segmentation_255({'size': [6, 6], 'counts': short}, 6, 6)
        # Runs of no length in the middle, which pycocotools accepts, still decode the same.
        odd = {'size': [4, 5], 'counts': mask_utils.frPyObjects({'size': [4, 5], 'counts': [3, 2, 0, 4, 11]}, 4, 5)['counts'].decode()}
        np.testing.assert_array_equal(decode_segmentation_255(odd, 4, 5), whole_frame_decode(odd))
        # Polygons and uncompressed counts go the old way.
        polygon = [[1.0, 1.0, 9.0, 1.0, 9.0, 9.0, 1.0, 9.0]]
        np.testing.assert_array_equal(decode_segmentation_255(polygon, 12, 12) > 0,
                                      coco_masks.decode_segmentation(polygon, 12, 12) > 0)
        self.assertFalse(decode_segmentation_255([], 12, 12).any())

    def test_decoding_says_where_the_mask_is_when_it_built_it_from_its_box(self):
        mask = np.zeros((50, 70), np.uint8)
        mask[10:20, 30:45] = 255
        mask[12, 33] = 0
        boxes = {}
        decoded = decode_segmentation_255(whole_frame_encode(mask), 50, 70, box_of=boxes)
        self.assertEqual(boxes, {id(decoded): (30, 10, 15, 10)})
        with patch.object(coco_masks, 'BOX_PIXELS_FOR_NUMPY', 0):  # decoded whole: nothing is claimed
            boxes = {}
            decode_segmentation_255(whole_frame_encode(mask), 50, 70, box_of=boxes)
            self.assertEqual(boxes, {})

    def test_a_remembered_box_is_used_only_for_an_array_that_cannot_change(self):
        mask = np.zeros((30, 40), np.uint8)
        mask[5:9, 6:10] = 255
        remember_mask_box(mask, (0, 0, 1, 1))          # writable: not kept
        self.assertEqual(mask_box(mask), (6, 5, 4, 4))
        mask[20, 30] = 255
        self.assertEqual(mask_box(mask), (6, 5, 25, 16))  # an edit in place is seen
        frozen = mask.copy()
        frozen.flags.writeable = False
        with patch.object(cv2, 'boundingRect', wraps=cv2.boundingRect) as scans:
            self.assertEqual(mask_box(frozen), (6, 5, 25, 16))
            self.assertEqual(mask_box(frozen), (6, 5, 25, 16))
            self.assertEqual(scans.call_count, 1)  # found once, then remembered
        view = mask[:]
        view.flags.writeable = False  # read-only, but the array behind it is not
        mask[0, 0] = 255
        self.assertEqual(mask_box(view), (0, 0, 31, 21))
        short_lived = mask.copy()
        short_lived.flags.writeable = False
        mask_box(short_lived)
        key = id(short_lived)
        self.assertIn(key, mask_geometry._KNOWN_BOXES)
        del short_lived
        self.assertNotIn(key, mask_geometry._KNOWN_BOXES)  # forgotten with the array

    def test_a_mask_is_told_apart_by_where_it_is_as_well_as_its_shape(self):
        def bee(mask, **extra):
            return dict(mask_id=1, category='bee', mask=mask, **extra)

        base = np.zeros((40, 60), np.uint8)
        base[10:20, 10:30] = 255
        same = base.copy()
        self.assertEqual(annotation_digest(bee(base)), annotation_digest(bee(same)))
        self.assertEqual(annotation_digest(bee(base)), annotation_digest(bee(base > 0)))
        self.assertEqual(annotation_digest(bee(base)), annotation_digest(bee(np.asfortranarray(base))))
        moved = np.roll(base, 1, axis=1)  # the same pixels one column over
        one_more = base.copy()
        one_more[10, 30] = 255
        hole = base.copy()
        hole[15, 15] = 0
        larger = np.zeros((40, 61), np.uint8)
        larger[10:20, 10:30] = 255
        for other in (moved, one_more, hole, larger, np.zeros((40, 60), np.uint8)):
            self.assertNotEqual(annotation_digest(bee(base)), annotation_digest(bee(other)))
        self.assertNotEqual(annotation_digest(bee(base)), annotation_digest(bee(base, source='model')))
        self.assertEqual(annotation_digest(bee(base, area=5, bbox=[0, 0, 1, 1])), annotation_digest(bee(base)))
        empty = np.zeros((40, 60), np.uint8)
        self.assertEqual(annotation_digest(bee(empty)), annotation_digest(bee(empty.copy())))

    def test_writing_a_mask_into_an_id_array_reports_where(self):
        labels = np.zeros((30, 40), np.int32)
        mask = np.zeros((30, 40), np.uint8)
        mask[4:9, 10:14] = 255
        self.assertEqual(write_mask_into(labels, mask, 3), (10, 4, 4, 5))
        self.assertEqual(write_mask_into(labels, np.zeros((30, 40), np.uint8), 4), None)
        self.assertEqual(write_mask_into(labels, (mask > 0).astype(np.int64), 5, box=(10, 4, 4, 5)), (10, 4, 4, 5))
        np.testing.assert_array_equal(labels == 5, mask > 0)
        self.assertEqual(write_mask_into(labels, np.asfortranarray(np.roll(mask, 3, axis=0)), 6), (10, 7, 4, 5))
        stacked = np.zeros((30, 40, 1), np.uint8)
        self.assertEqual(write_mask_into(np.zeros((30, 40, 1), np.int32), stacked, 7), WHOLE_ARRAY)


class StartFromTests(unittest.TestCase):
    """The geometry cache told where a new array's instances were written."""

    def test_instances_are_found_where_they_were_written_without_a_scan(self):
        labels = np.zeros((60, 80), np.int32)
        labels[5:15, 5:20] = 1
        labels[10:30, 15:40] = 2   # written after 1 and over its corner
        labels[40:50, 60:70] = 3
        labels[40:50, 60:70] = 4   # written over all of 3
        written = {1: (5, 5, 15, 10), 2: (15, 10, 25, 20), 3: (60, 40, 10, 10), 4: (60, 40, 10, 10), 0: (0, 0, 1, 1)}
        cache = MaskGeometryCache()
        cache.start_from('bee', labels, written)
        scan = MaskGeometryCache()
        with patch.object(mask_geometry, 'locate_instances', side_effect=AssertionError('scanned the array')), \
                patch.object(np, 'unique', side_effect=AssertionError('sorted the array')):
            self.assertEqual(cache.instance_ids('bee', labels), (1, 2, 4))
            found = {i: cache.geometry('bee', labels, i) for i in (1, 2, 3, 4, 9)}
        for instance_id, geometry in found.items():
            expected = scan.geometry('bee', labels, instance_id)
            self.assertEqual((geometry.area, geometry.bbox), (expected.area, expected.bbox))
        self.assertEqual(found[1].bbox, (5, 5, 15, 10))  # its true extent, though part is covered
        self.assertEqual(found[1].area, 150 - 25)
        self.assertEqual(set(cache.located('bee', labels)), {1, 2, 4})

    def test_an_instance_written_somewhere_unknown_is_looked_for_everywhere(self):
        labels = np.zeros((20, 30), np.int32)
        labels[2:5, 3:9] = 8
        cache = MaskGeometryCache()
        cache.start_from('hive', labels, {8: None})
        self.assertEqual(cache.geometry('hive', labels, 8).bbox, (3, 2, 6, 3))
        empty = MaskGeometryCache()
        empty.start_from('hive', labels * 0, {})
        with patch.object(np, 'unique', side_effect=AssertionError('sorted the array')):
            self.assertEqual(empty.instance_ids('hive', labels * 0), ())


class CanvasAndSaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def block(self, top, bottom, left, right):
        mask = np.zeros((90, 120), np.uint8)
        mask[top:bottom, left:right] = 255
        return mask

    def annotations(self):
        return [
            dict(mask_id=1, category='bee', mask=self.block(10, 30, 10, 40), source='manual'),
            dict(mask_id=2, category='bee', mask=self.block(20, 50, 30, 70)),          # over part of 1
            dict(mask_id=3, category='bee', mask=self.block(60, 80, 90, 110)),
            dict(mask_id=4, category='bee', mask=self.block(60, 80, 90, 110)),          # over all of 3
            dict(mask_id=5, category='hive', mask=self.block(5, 85, 5, 100), label='nest'),
            dict(mask_id=6, category='pollen', mask=self.block(0, 0, 0, 0)),             # no pixels
            dict(mask_id=7, category='bee', bbox_only=True, bbox=[1, 2, 3, 4]),
        ]

    def canvas(self, mask_boxes=None, annotations=None):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((90, 120, 3), np.uint8))
        canvas.set_annotations(annotations or self.annotations(), mask_boxes=mask_boxes)
        return canvas

    def test_the_canvas_takes_masks_the_same_with_or_without_being_told_their_boxes(self):
        annotations = self.annotations()
        boxes = {id(a['mask']): reference_box(a['mask']) for a in annotations
                 if 'mask' in a and reference_box(a['mask'])}
        plain = self.canvas()
        scanned = []
        real_box = mask_geometry.mask_box
        with patch.object(mask_geometry, 'locate_instances', side_effect=AssertionError('scanned an ID array')), \
                patch.object(mask_geometry, 'mask_box', lambda mask: scanned.append(id(mask)) or real_box(mask)):
            told = self.canvas(mask_boxes=boxes, annotations=annotations)
            entries = told.get_instance_entries()
        self.assertFalse(set(scanned) & set(boxes))  # only the blank mask, which came without a box
        self.assertEqual(entries, plain.get_instance_entries())
        self.assertEqual(told._stored_instance_ids('bee', told.bee_mask), (1, 2, 4))  # 3 lies wholly under 4
        self.assertEqual(plain._stored_instance_ids('bee', plain.bee_mask), (1, 2, 4))
        for category in ('bee', 'hive', 'pollen'):
            np.testing.assert_array_equal(told._get_mask_array_by_category(category),
                                          plain._get_mask_array_by_category(category))
        for entry in entries:
            self.assertEqual(told.get_instance_geometry(entry['id'], entry['category']),
                             plain.get_instance_geometry(entry['id'], entry['category']))
        np.testing.assert_array_equal(told.overlay_pixels(), plain.overlay_pixels())

    def test_a_snapshot_copies_only_where_instances_are_and_gives_the_same_annotations(self):
        canvas = self.canvas()
        canvas.start_editing_instance(2, category='bee')
        canvas.editing_mask[40:60, 60:80] = 255  # an edit in progress goes into the save too
        with patch.object(mask_geometry, 'locate_instances', side_effect=AssertionError('scanned an ID array')):
            snapshot = AnnotationSnapshot.capture(canvas)
        for category, copied, ids in snapshot.sources:
            np.testing.assert_array_equal(copied, canvas._get_mask_array_by_category(category))
            self.assertFalse(copied.flags.writeable)
        expected = {(a['mask_id'], a['category']): a for a in canvas.get_annotations()}
        built = {(a['mask_id'], a['category']): a for a in snapshot.annotations()}
        self.assertEqual(set(built), set(expected))
        for key, annotation in built.items():
            theirs = expected[key]
            self.assertEqual({k: v for k, v in annotation.items() if k != 'mask'},
                             {k: v for k, v in theirs.items() if k != 'mask'}, key)
            if 'mask' in theirs:
                np.testing.assert_array_equal(annotation['mask'], theirs['mask'])
                self.assertEqual(mask_box(annotation['mask']), reference_box(theirs['mask']))
        # A snapshot made without boxes (an older caller) still builds the same masks.
        bare = AnnotationSnapshot(snapshot.sources, snapshot.metadata, snapshot.editing_id, snapshot.editing_mask)
        for mine, theirs in zip(bare.annotations(), snapshot.annotations()):
            self.assertEqual({k: v for k, v in mine.items() if k != 'mask'}, {k: v for k, v in theirs.items() if k != 'mask'})
            if 'mask' in mine:
                np.testing.assert_array_equal(mine['mask'], theirs['mask'])

    def test_files_written_from_a_snapshot_are_the_files_the_whole_frame_code_wrote(self):
        canvas = self.canvas()
        with tempfile.TemporaryDirectory() as folder:
            new, old = Path(folder) / 'new', Path(folder) / 'old'
            session = new_session('Annotator')
            for project, annotations in ((new, AnnotationSnapshot.capture(canvas).annotations()),
                                         (old, canvas.get_annotations())):
                manager = AnnotationManager()
                manager.contributor_session = session
                own = [a for a in annotations if a.get('category', 'bee') == 'bee']
                shared = [a for a in annotations if a.get('category', 'bee') != 'bee']
                if project is old:  # as the code before this change did: whole-frame encoding and ID image
                    with patch('core.annotation.encode_mask', lambda mask, box=None: whole_frame_encode(mask)):
                        manager.save_frame_annotations(project, 'v', 0, own)
                else:
                    manager.save_frame_annotations(project, 'v', 0, own)
                manager.save_video_annotations(project, 'v', shared)
            names = sorted(path.relative_to(new).as_posix() for path in new.rglob('*') if path.is_file())
            self.assertEqual(names, sorted(path.relative_to(old).as_posix() for path in old.rglob('*') if path.is_file()))
            self.assertIn('annotations/json/v/frame_000000.json', names)
            for name in names:
                if name.endswith('.png'):
                    np.testing.assert_array_equal(cv2.imread(str(new / name), cv2.IMREAD_UNCHANGED),
                                                  cv2.imread(str(old / name), cv2.IMREAD_UNCHANGED), name)
                else:
                    def content(path):
                        rows = json.loads(path.read_text())
                        for row in rows if isinstance(rows, list) else rows.get('annotations', []):
                            for stamp in ('created_at', 'last_modified_at'):
                                (row.get('provenance') or {}).pop(stamp, None)
                        return rows
                    self.assertEqual(content(new / name), content(old / name), name)
            # And read back, with the boxes the reader reports, they are the masks that were saved.
            boxes = {}
            loaded = AnnotationManager().load_frame_annotations(new, 'v', 0, mask_boxes=boxes)
            saved = {a['mask_id']: a for a in canvas.get_annotations()}
            self.assertEqual(sorted(a['mask_id'] for a in loaded), [1, 2, 4, 7])
            for annotation in loaded:
                if 'mask' in annotation:
                    np.testing.assert_array_equal(annotation['mask'], saved[annotation['mask_id']]['mask'])
                    self.assertEqual(boxes[id(annotation['mask'])], reference_box(annotation['mask']))
                    annotation['mask'][0, 0] = 255  # still an ordinary array a caller may change

    def test_the_id_image_is_opened_only_for_rows_saved_without_their_own_mask(self):
        canvas = self.canvas()
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            manager = AnnotationManager()
            manager.save_frame_annotations(project, 'v', 0, [a for a in canvas.get_annotations()
                                                               if a.get('category', 'bee') == 'bee'])
            image = project / 'annotations/png/v/frame_000000.png'
            self.assertEqual(_png_size(image), (90, 120))
            with patch.object(cv2, 'imread', side_effect=AssertionError('decoded the ID image')):
                current = manager.load_frame_annotations(project, 'v', 0)
            # An older file: rows without mask_coco_rle take their pixels from the ID image.
            record = project / 'annotations/json/v/frame_000000.json'
            rows = json.loads(record.read_text())
            for row in rows:
                row.pop('mask_coco_rle')
            record.write_text(json.dumps(rows))
            older = manager.load_frame_annotations(project, 'v', 0)
            ids = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
            for annotation in older:
                if 'mask' in annotation:
                    np.testing.assert_array_equal(annotation['mask'] > 0, ids == annotation['mask_id'])
            self.assertEqual(len(older), len(current))
            # Not a PNG at all: as before, the frame has no readable annotations.
            image.write_bytes(b'not an image')
            self.assertIsNone(_png_size(image))
            self.assertEqual(manager.load_frame_annotations(project, 'v', 0),
                             [a for a in current if a.get('bbox_only')])


if __name__ == '__main__':
    unittest.main()
