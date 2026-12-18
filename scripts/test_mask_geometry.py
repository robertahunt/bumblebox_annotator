"""Geometry caching must preserve pixels, visibility, and every mutation path."""

import gc
import os
import unittest
import weakref
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication, QGraphicsPathItem, QMessageBox

from core.categories import BROOD_CATEGORIES
from core import mask_geometry
from core.mask_geometry import (MAX_LOCATED_ID, MaskGeometry, MaskGeometryCache, locate_instances,
                                measure_mask, write_mask_into)
from gui.canvas import ImageCanvas
from gui.main_window import MainWindow
from gui.mask_overlay import premultiplied_argb


def sample_mask():
    mask = np.zeros((64, 64), np.uint8)
    mask[7:32, 9:40] = 255
    mask[12:20, 14:25] = 0
    mask[45:55, 48:60] = 255
    return mask


def reference_geometry(mask):
    y, x = np.nonzero(mask > 0)
    if not len(x):
        return MaskGeometry()
    return MaskGeometry(len(x), (int(x.min()), int(y.min()), int(x.max() - x.min() + 1),
                                int(y.max() - y.min() + 1)), (float(x.mean()), float(y.mean())))


class MaskGeometryTests(unittest.TestCase):
    def test_measurements_match_full_pixel_calculation(self):
        rng = np.random.default_rng(42)
        for mask in (sample_mask(), sample_mask() > 0, sample_mask()[::2, ::2],
                     np.zeros((10, 20), np.uint8), np.ones((10, 20), np.uint8),
                     np.eye(30, dtype=np.uint8), np.ones((1, 1), np.uint8),
                     rng.integers(-2, 3, (50, 60), dtype=np.int32)):
            with self.subTest(shape=mask.shape, dtype=mask.dtype):
                self.assertEqual(measure_mask(mask), reference_geometry(mask))

    def test_cache_is_small_and_does_not_retain_source_arrays(self):
        cache = MaskGeometryCache()
        source = np.zeros((64, 64), np.int32)
        source[sample_mask() > 0] = 1_000_000_001
        ref = weakref.ref(source)
        self.assertEqual(cache.instance_ids('bee', source), (1_000_000_001,))
        geometry = cache.geometry('bee', source, 1_000_000_001)
        self.assertEqual(geometry, reference_geometry(sample_mask()))
        with patch('core.mask_geometry.measure_mask', side_effect=AssertionError('Cache miss')):
            self.assertIs(cache.geometry('bee', source, 1_000_000_001), geometry)
        self.assertTrue(all(not isinstance(value, np.ndarray) for value in vars(geometry).values()))
        del source
        gc.collect()
        self.assertIsNone(ref())

    def test_category_invalidation_and_array_replacement(self):
        cache = MaskGeometryCache()
        source = (sample_mask() > 0).astype(np.int32)
        saved = cache.geometry('hive', source, 1)
        cache.geometry('nectar', source, 1)
        cache.invalidate('nectar')
        self.assertIs(cache.geometry('hive', source, 1), saved)
        empty = np.zeros_like(source)
        self.assertEqual(cache.geometry('hive', empty, 1), MaskGeometry())
        self.assertEqual(cache.instance_ids('hive', empty), ())
        empty[0, 0] = 2
        cache.invalidate('hive')
        self.assertEqual(cache.instance_ids('hive', empty), (2,))
        self.assertEqual(cache.geometry('hive', empty, 2).bbox, (0, 0, 1, 1))

    def assert_matches_pixels(self, geometry, mask):
        """Against an independent calculation; its centre can differ in the last decimal place."""
        expected = reference_geometry(mask)
        self.assertEqual((geometry.area, geometry.bbox), (expected.area, expected.bbox))
        if expected.centroid is None:
            self.assertIsNone(geometry.centroid)
        else:
            np.testing.assert_allclose(geometry.centroid, expected.centroid, rtol=0, atol=1e-10)

    def awkward_arrays(self):
        def blank(dtype=np.int32):
            return np.zeros((60, 80), dtype)
        cases = {}
        m = blank(); m[10:30, 10:20] = 1; m[10:30, 24:40] = 1
        cases['one mask in two pieces'] = m
        m = blank(); m[5:9, 5:9] = 2; m[40:44, 60:70] = 2; m[20:22, 30:31] = 2
        cases['three pieces far apart'] = m
        m = blank(); m[0:5, 0:7] = 1; m[55:60, 70:80] = 2; m[0:3, 70:80] = 3; m[57:60, 0:4] = 4
        cases['touching every corner'] = m
        m = blank(); m[:, 0] = 1; m[0, 5:20] = 2; m[:, 79] = 3; m[59, 5:20] = 4
        cases['thin lines on each edge'] = m
        m = blank(); m[:] = 7
        cases['one mask filling the image'] = m
        m = blank(); m[30, 40] = 5
        cases['single pixel'] = m
        m = blank(); m[0, 0] = 1; m[59, 79] = 1
        cases['two pixels in opposite corners'] = m
        m = blank(); m[10:50, 10:70] = 1; m[20:40, 20:60] = 2; m[28:32, 35:45] = 3
        cases['nested masks'] = m
        m = blank(); m[::2, ::2] = 1; m[1::2, 1::2] = 2
        cases['checkerboard of two masks'] = m
        m = blank(); m[5:10, 5:10] = 250; m[20:25, 20:25] = 3; m[40:45, 40:45] = 1000
        cases['ids with gaps'] = m
        m = blank(); m[5:10, 5:10] = 3; m[20:25, 20:25] = -4
        cases['a negative value'] = m
        cases['empty'] = blank()
        for dtype in (np.uint8, np.uint16, np.int64):
            m = blank(dtype); m[3:20, 3:9] = 4; m[30:50, 60:80] = 9; m[3:20, 12:15] = 4
            cases[np.dtype(dtype).name] = m
        rng = np.random.default_rng(7)
        for n in range(40):
            h, w = int(rng.integers(1, 90)), int(rng.integers(1, 90))
            m = np.zeros((h, w), np.int32)
            for label in rng.permutation(np.arange(1, int(rng.integers(1, 12)) + 1)):
                for _ in range(int(rng.integers(1, 4))):
                    y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
                    m[y:y + int(rng.integers(1, 25)), x:x + int(rng.integers(1, 25))] = label
            cases[f'random {n}'] = m
        return cases

    def test_writing_a_mask_within_its_bounding_box_changes_exactly_the_same_pixels(self):
        """write_mask_into(labels, mask, id) must equal labels[mask > 0] = id for every kind of mask."""
        rng = np.random.default_rng(3)
        shape = (90, 130)

        def blob():
            mask = np.zeros(shape, np.uint8)
            y, x = rng.integers(0, 60), rng.integers(0, 90)
            mask[y:y + rng.integers(1, 30), x:x + rng.integers(1, 40)] = 255
            return mask

        stray = blob()
        stray[0, 0] = stray[-1, -1] = 1  # far corners: the box is the whole frame
        column_major = np.asfortranarray(blob())  # as pycocotools decodes a COCO RLE
        self.assertFalse(column_major.flags.c_contiguous)
        strided = np.repeat(blob(), 2, axis=1)[:, ::2]
        self.assertFalse(strided.flags.c_contiguous or strided.flags.f_contiguous)
        cases = {
            'uint8 rows': blob(), 'uint8 columns': column_major, 'bool rows': blob() > 0,
            'bool columns': np.asfortranarray(blob() > 0), 'strided': strided,
            'int32': blob().astype(np.int32), 'uint16': blob().astype(np.uint16),
            'empty': np.zeros(shape, np.uint8), 'full': np.ones(shape, np.uint8), 'stray pixels': stray,
            'one pixel': (np.arange(shape[0] * shape[1]).reshape(shape) == 4321).astype(np.uint8),
            'last row and column': np.pad(np.ones((1, 1), np.uint8), ((shape[0] - 1, 0), (shape[1] - 1, 0))),
            'three channels': np.repeat(blob()[:, :, None], 3, axis=2),
        }
        for name, mask in cases.items():
            with self.subTest(name):
                expected = rng.integers(0, 6, shape if mask.ndim == 2 else mask.shape).astype(np.int32)
                labels = expected.copy()
                expected[mask > 0] = 7
                write_mask_into(labels, mask, 7)
                np.testing.assert_array_equal(labels, expected)
        read_only = blob()
        read_only.flags.writeable = False
        labels = np.zeros(shape, np.int32)
        write_mask_into(labels, read_only, 3)
        self.assertEqual(int((labels == 3).sum()), int((read_only > 0).sum()))

    def test_one_pass_gives_the_same_ids_and_measurements_as_one_at_a_time(self):
        for name, source in self.awkward_arrays().items():
            with self.subTest(name):
                ids = tuple(int(value) for value in np.unique(source) if value > 0)
                expected = {instance_id: measure_mask(source == instance_id) for instance_id in ids}
                self.assertEqual(set(locate_instances(source)), set(ids))
                cache = MaskGeometryCache()
                self.assertEqual(cache.instance_ids('bee', source), ids)
                # A newly seen array is measured without scanning it once per instance.
                with patch('core.mask_geometry.measure_mask', side_effect=AssertionError('Full scan')):
                    measured = {instance_id: cache.geometry('bee', source, instance_id) for instance_id in ids}
                self.assertEqual(measured, expected)  # exactly, to the last decimal place
                for instance_id in ids:
                    self.assert_matches_pixels(measured[instance_id], source == instance_id)
                # Asking for measurements before the IDs gives the same answers.
                other = MaskGeometryCache()
                self.assertEqual({i: other.geometry('bee', source, i) for i in ids}, expected)
                self.assertEqual(other.instance_ids('bee', source), ids)

    def test_arrays_the_one_pass_cannot_use_are_measured_one_at_a_time(self):
        shape = sample_mask() > 0
        large = np.zeros((64, 64), np.int64)
        large[shape] = MAX_LOCATED_ID + 1
        for source, instance_id in ((large, MAX_LOCATED_ID + 1), (shape, 1), (shape.astype(np.float32), 1)):
            with self.subTest(dtype=source.dtype):
                self.assertIsNone(locate_instances(source))
                cache = MaskGeometryCache()
                self.assertEqual(cache.instance_ids('bee', source), (instance_id,))
                self.assert_matches_pixels(cache.geometry('bee', source, instance_id), shape)
        at_limit = np.zeros((64, 64), np.int32)
        at_limit[shape] = MAX_LOCATED_ID
        self.assertEqual(list(locate_instances(at_limit)), [MAX_LOCATED_ID])
        self.assert_matches_pixels(MaskGeometryCache().geometry('bee', at_limit, MAX_LOCATED_ID), shape)

    def test_in_place_edits_are_measured_from_live_pixels(self):
        cache = MaskGeometryCache()
        source = np.zeros((60, 80), np.int32)
        source[10:20, 10:20] = 1
        source[30:40, 30:40] = 2
        source[50:55, 60:70] = 3
        untouched = cache.geometry('bee', source, 3)
        self.assertEqual(cache.geometry('bee', source, 1).bbox, (10, 10, 10, 10))
        source[5:25, 5:45] = 1        # 1 grows past its old box and over part of 2
        source[30:40, 30:40][source[30:40, 30:40] == 2] = 0   # the rest of 2 is erased
        source[0:3, 70:80] = 9        # and a new instance appears
        cache.invalidate_instances('bee', (1, 2, 9))
        self.assertEqual(cache.instance_ids('bee', source), (1, 3, 9))
        for instance_id in (1, 2, 9):
            self.assert_matches_pixels(cache.geometry('bee', source, instance_id), source == instance_id)
        self.assertIs(cache.geometry('bee', source, 3), untouched)


REGION_SHAPE = (120, 160)


class RegionSearchTests(unittest.TestCase):
    """The geometry cache after an edit that says where it was."""

    def labels(self):
        labels = np.zeros(REGION_SHAPE, np.int32)
        labels[10:30, 10:40] = 1
        labels[50:90, 60:100] = 2
        labels[100:110, 5:25] = 7
        return labels

    def assert_cache_matches(self, cache, labels):
        self.assertEqual(cache.instance_ids('bee', labels),
                         tuple(int(v) for v in np.unique(labels) if v > 0))
        for instance_id in (1, 2, 3, 7, 9):
            actual, expected = cache.geometry('bee', labels, instance_id), reference_geometry(labels == instance_id)
            self.assertEqual((actual.area, actual.bbox), (expected.area, expected.bbox), instance_id)
            if expected.centroid is not None:
                np.testing.assert_allclose(actual.centroid, expected.centroid, atol=1e-9)

    def no_whole_array_work(self):
        """Nothing may look for instances in the whole array again."""
        return (patch.object(mask_geometry, 'locate_instances', side_effect=AssertionError('scanned the whole array')),
                patch.object(mask_geometry, 'measure_mask', side_effect=AssertionError('measured a whole array')),
                patch.object(np, 'unique', side_effect=AssertionError('sorted the whole array')))

    def test_instances_are_found_again_inside_the_edited_rectangle_only(self):
        labels, cache = self.labels(), MaskGeometryCache()
        self.assert_cache_matches(cache, labels)
        edits = [
            # (rows, columns, value written, instances it touches)
            ((slice(20, 60), slice(30, 70)), 3, (1, 2, 3)),    # a new instance over parts of two others
            ((slice(10, 30), slice(10, 40)), 0, (1, 3)),       # erases all that was left of 1
            ((slice(100, 110), slice(5, 25)), 9, (7, 9)),      # replaces 7 entirely by a new 9
            ((slice(0, 120), slice(0, 160)), 0, (2, 3, 9)),    # everything goes
            ((slice(5, 8), slice(150, 160)), 2, (2,)),         # an instance that had vanished returns
        ]
        for (rows, columns), value, touched in edits:
            with self.subTest(value=value, rows=rows):
                labels[rows, columns] = value
                region = (columns.start, rows.start, columns.stop - columns.start, rows.stop - rows.start)
                cache.invalidate_instances('bee', touched, region=region)
                scans = self.no_whole_array_work()
                with scans[0], scans[1]:
                    ids = cache.instance_ids('bee', labels)
                    geometries = {i: cache.geometry('bee', labels, i) for i in (1, 2, 3, 7, 9)}
                self.assertEqual(ids, tuple(int(v) for v in np.unique(labels) if v > 0))
                for instance_id, actual in geometries.items():
                    expected = reference_geometry(labels == instance_id)
                    self.assertEqual((actual.area, actual.bbox), (expected.area, expected.bbox))

    def test_two_edits_before_the_next_look_search_both_places(self):
        labels, cache = self.labels(), MaskGeometryCache()
        cache.instance_ids('bee', labels)
        labels[0:5, 0:5] = 2
        cache.invalidate_instances('bee', (2,), region=(0, 0, 5, 5))
        labels[115:120, 150:160] = 2
        cache.invalidate_instances('bee', (2,), region=(150, 115, 10, 5))
        self.assert_cache_matches(cache, labels)
        self.assertEqual(cache.geometry('bee', labels, 2).bbox, (0, 0, 160, 120))

    def test_an_edit_that_does_not_say_where_still_gets_the_right_answer(self):
        labels, cache = self.labels(), MaskGeometryCache()
        cache.instance_ids('bee', labels)
        labels[0:3, 0:3] = 1  # far from where instance 1 was
        labels[50:90, 60:100] = 0
        cache.invalidate_instances('bee', (1, 2))
        self.assert_cache_matches(cache, labels)
        # A known place after an unknown one must not narrow the search again.
        labels[117:120, 157:160] = 1
        cache.invalidate_instances('bee', (1,))
        cache.invalidate_instances('bee', (1,), region=(0, 0, 3, 3))
        self.assert_cache_matches(cache, labels)

    def test_an_instance_that_is_not_there_is_not_looked_for(self):
        labels, cache = self.labels(), MaskGeometryCache()
        cache.instance_ids('bee', labels)
        scans = self.no_whole_array_work()
        with scans[0], scans[1], scans[2]:
            self.assertEqual(cache.geometry('bee', labels, 55), MaskGeometry())
            self.assertEqual(cache.geometry('bee', labels, 1).area, 600)

    def test_untouched_measurements_are_the_same_objects_afterwards(self):
        labels, cache = self.labels(), MaskGeometryCache()
        kept = cache.geometry('bee', labels, 7)
        labels[10:30, 10:40] = 0
        cache.invalidate_instances('bee', (1, 0, -4), region=(10, 10, 30, 20))  # 0 and below are not instances
        self.assertIs(cache.geometry('bee', labels, 7), kept)
        self.assertEqual(cache.instance_ids('bee', labels), (2, 7))

    def test_ids_too_large_for_one_pass_fall_back_to_whole_array_work(self):
        labels, cache = self.labels(), MaskGeometryCache()
        labels[100:110, 5:25] = MAX_LOCATED_ID + 5
        self.assertEqual(cache.instance_ids('bee', labels), (1, 2, MAX_LOCATED_ID + 5))
        labels[10:30, 10:40] = 0
        labels[0:4, 100:104] = 3
        cache.invalidate_instances('bee', (1, 3), region=(0, 0, 160, 30))
        self.assertEqual(cache.instance_ids('bee', labels), (2, 3, MAX_LOCATED_ID + 5))
        for instance_id in (1, 2, 3, MAX_LOCATED_ID + 5):
            self.assertEqual(cache.geometry('bee', labels, instance_id).bbox,
                             reference_geometry(labels == instance_id).bbox)

    def test_measure_mask_with_a_known_box_equals_measuring_from_nothing(self):
        mask = np.zeros(REGION_SHAPE, np.uint8)
        mask[20:50, 30:90] = 255
        mask[25:30, 40:60] = 0
        whole = measure_mask(mask)
        self.assertEqual(measure_mask(mask, bbox=whole.bbox), whole)
        self.assertEqual(measure_mask(np.zeros(REGION_SHAPE, np.uint8), bbox=(0, 0, 0, 0)), MaskGeometry())


class CanvasGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def canvas(self):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        self.addCleanup(canvas._viz_update_timer.stop)
        canvas.load_image(np.zeros((64, 64, 3), np.uint8))
        canvas.set_annotations([
            dict(mask_id=1, category='nectar', mask=sample_mask()),
            dict(mask_id=2, category='hive', mask=np.full((64, 64), 255, np.uint8)),
        ])
        canvas.set_annotation_type_visibility('nectar', True)
        canvas.set_annotation_type_visibility('hive', True)
        canvas.set_show_bboxes(True)
        return canvas

    def assert_geometry(self, canvas, instance_id, category, mask):
        actual = canvas.get_instance_geometry(instance_id, category)
        expected = reference_geometry(mask)
        self.assertEqual(actual.area, expected.area)
        self.assertEqual(actual.bbox, expected.bbox)
        if expected.centroid is None:
            self.assertIsNone(actual.centroid)
        else:
            np.testing.assert_allclose(actual.centroid, expected.centroid, rtol=0, atol=1e-10)
        if np.any(mask):
            self.assertEqual(canvas.get_instance_bbox_cached(instance_id, category), reference_geometry(mask).bbox)

    def test_repeated_visibility_and_sidebar_queries_reuse_geometry(self):
        canvas = self.canvas()
        # Warm all stored masks. Changing visibility must not change their geometry.
        for entry in canvas.get_instance_entries():
            canvas.get_instance_geometry(entry['id'], entry['category'])
        with patch('core.mask_geometry.measure_mask', side_effect=AssertionError('Unexpected scan')):
            for _ in range(2):
                canvas.set_annotation_type_visibility('nectar', False)
                canvas.set_annotation_type_visibility('nectar', True)
                canvas.set_instance_visible(1, 'nectar', False)
                canvas.set_instance_visible(1, 'nectar', True)
                canvas.toggle_annotation_overlays()
                canvas.toggle_annotation_overlays()
                canvas.get_instance_entries()

    def test_brush_erase_undo_redo_and_commit_measure_live_pixels(self):
        canvas = self.canvas()
        hive_geometry = canvas.get_instance_geometry(2, 'hive')
        canvas.start_editing_instance(1, category='nectar')
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        for tool, start, end in [('brush', (20, 28), (52, 35)), ('eraser', (20, 25), (35, 25))]:
            canvas.set_tool(tool)
            canvas.brush_size = 7
            before = canvas.editing_mask.copy()
            self.assertTrue(canvas._start_brush_stroke_at(QPointF(*start)))
            canvas.draw_on_mask(QPointF(*start), QPointF(*end))
            canvas._finish_brush_history_step()
            canvas.is_drawing = False
            after = canvas.editing_mask.copy()
            self.assert_geometry(canvas, 1, 'nectar', after)
            canvas.undo()
            np.testing.assert_array_equal(canvas.editing_mask, before)
            self.assert_geometry(canvas, 1, 'nectar', before)
            canvas.redo()
            np.testing.assert_array_equal(canvas.editing_mask, after)
            self.assert_geometry(canvas, 1, 'nectar', after)
        canvas.commit_editing()
        self.assert_geometry(canvas, 1, 'nectar', after)
        self.assertIs(canvas.get_instance_geometry(2, 'hive'), hive_geometry)

    def test_fill_subtract_and_external_edit_buffer_replacement(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='nectar')
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(16, 16)))
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        self.assertTrue(canvas.subtract_enclosed_region_at(QPointF(16, 16)))
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        # SAM2/refinement can replace the buffer without calling a cache API.
        canvas.editing_mask = np.eye(64, dtype=np.uint8) * 255
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        canvas.editing_mask[:20] = 0
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        final = canvas.editing_mask.copy()
        canvas.commit_editing()
        self.assert_geometry(canvas, 1, 'nectar', final)

    def test_reclassification_invalidates_source_and_overwritten_target(self):
        canvas = self.canvas()
        canvas.change_instance_category(1, 'hive', old_category='nectar')
        self.assert_geometry(canvas, 1, 'hive', sample_mask())
        self.assert_geometry(canvas, 2, 'hive', (sample_mask() == 0).astype(np.uint8))
        self.assertEqual(canvas.get_instance_geometry(1, 'nectar'), MaskGeometry())
        canvas.start_editing_instance(1, category='hive')
        canvas.change_instance_category(1, 'brood_middle', old_category='hive')
        self.assert_geometry(canvas, 1, 'brood_middle', sample_mask())
        canvas.commit_editing()
        self.assert_geometry(canvas, 1, 'brood_middle', sample_mask())

    def test_add_delete_reassign_and_merge_invalidate_geometry_and_ids(self):
        canvas = self.canvas()
        extra = np.zeros((64, 64), np.uint8)
        extra[2:6, 3:9] = 255
        canvas.add_mask(extra, mask_id=3, category='nectar')
        self.assert_geometry(canvas, 3, 'nectar', extra)
        self.assertTrue(canvas.reassign_instance_id(3, 1))
        self.assert_geometry(canvas, 1, 'nectar', np.maximum(sample_mask(), extra))
        self.assertTrue(canvas.reassign_instance_id(1, 7))
        self.assert_geometry(canvas, 7, 'nectar', np.maximum(sample_mask(), extra))
        canvas.add_mask(extra, mask_id=8, category='nectar')
        self.assert_geometry(canvas, 7, 'nectar', sample_mask())
        self.assert_geometry(canvas, 8, 'nectar', extra)
        canvas.delete_instance(7, category='nectar')
        self.assertEqual(canvas.get_instance_geometry(7, 'nectar'), MaskGeometry())
        self.assertEqual({entry['id'] for entry in canvas.get_instance_entries()}, {2, 8})

    def test_split_updates_both_pieces_and_cached_instance_ids(self):
        canvas = self.canvas()
        self.assertTrue(canvas.split_hovered_segment_at(QPointF(50, 50)))
        new_id = canvas.next_mask_id - 1
        split = np.zeros((64, 64), np.uint8)
        split[45:55, 48:60] = 255
        remaining = sample_mask()
        remaining[split > 0] = 0
        self.assert_geometry(canvas, 1, 'nectar', remaining)
        self.assert_geometry(canvas, new_id, 'nectar', split)
        self.assertEqual({entry['id'] for entry in canvas.get_instance_entries()}, {1, 2, new_id})

    def test_frame_replacement_bbox_metadata_and_zero_mask(self):
        canvas = self.canvas()
        canvas.load_image(np.zeros((32, 48, 3), np.uint8))
        canvas.set_annotations([dict(mask_id=1, category='nectar', bbox=[5, 6, 7, 8], bbox_only=True)])
        self.assertEqual(canvas.get_instance_geometry(1, 'nectar'), MaskGeometry())
        self.assertEqual(canvas.get_instance_bbox_cached(1, 'nectar'), (5, 6, 7, 8))
        canvas.annotation_metadata[1]['bbox'] = [7, 9, 10, 11]
        self.assertEqual(canvas.get_instance_bbox_cached(1, 'nectar'), (7, 9, 10, 11))
        canvas.start_editing_instance(1, category='nectar')
        canvas.editing_mask[12:18, 20:30] = 255
        self.assert_geometry(canvas, 1, 'nectar', canvas.editing_mask)
        canvas.commit_editing()
        canvas.start_editing_instance(1, category='nectar')
        canvas.editing_mask[:] = 0
        canvas.commit_editing()
        self.assertEqual(canvas.get_instance_geometry(1, 'nectar'), MaskGeometry())
        self.assertEqual(canvas.get_instance_entries(), [])
        canvas.clear_image()
        self.assertFalse(canvas._geometry_cache._categories)

    def test_roi_composite_and_contours_match_full_frame_rendering(self):
        canvas = self.canvas()
        order = ('chamber', 'hive', 'pollen', 'nectar') + BROOD_CATEGORIES + ('bee',)
        for hidden in (False, True):
            canvas.set_instance_visible(1, 'nectar', not hidden)
            expected = np.zeros((64, 64), np.uint32)
            for category in order:
                mask = canvas._get_mask_array_by_category(category)
                if mask is None or not canvas.annotation_type_visibility[category]:
                    continue
                for instance_id in np.unique(mask):
                    if instance_id > 0 and canvas.is_instance_enabled(int(instance_id), category):
                        expected[mask == instance_id] = premultiplied_argb(
                            canvas.display_color_for_instance(int(instance_id), category), canvas.mask_opacity)
            np.testing.assert_array_equal(canvas.overlay_pixels(), expected)
        canvas.set_annotation_type_visibility('hive', False)
        canvas.set_instance_visible(1, 'nectar', True)
        path_items = [item for item in canvas.mask_items if isinstance(item, QGraphicsPathItem)]
        self.assertEqual(len(path_items), 1)
        path = path_items[0].path()
        actual = {(path.elementAt(i).x, path.elementAt(i).y) for i in range(path.elementCount())}
        contours, _ = cv2.findContours(sample_mask(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        expected = {tuple(point[0]) for contour in contours if len(contour) >= 3 for point in contour}
        self.assertEqual(actual, expected)


class RefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        with patch.object(MainWindow, 'load_settings'):
            window = MainWindow()

        def close():
            with patch('gui.main_window.QSettings'), patch.object(
                    QMessageBox, 'question', return_value=QMessageBox.StandardButton.Discard):
                window.close()
            self.app.processEvents()

        self.addCleanup(close)
        window.canvas.load_image(np.zeros((64, 64, 3), np.uint8))
        window.canvas.set_annotations([
            dict(mask_id=1, category='nectar', mask=sample_mask()),
            dict(mask_id=2, category='hive', mask=sample_mask()),
            dict(mask_id=3, category='brood_early', mask=sample_mask()),
        ])
        window.toolbar.show_nectar_checkbox.setChecked(True)
        window.toolbar.show_hives_checkbox.setChecked(True)
        window.toolbar.brood_visibility_actions['brood_early'].setChecked(True)
        window.update_instance_list_from_canvas()
        return window

    def test_visibility_and_reclassification_refresh_labels_once(self):
        window = self.window()
        canvas = window.canvas
        with patch.object(canvas, 'update_instance_labels', wraps=canvas.update_instance_labels) as labels:
            window.toolbar.brood_visibility_checkbox.click()
            labels.assert_called_once()
        canvas.start_editing_instance(3, category='brood_early')
        with patch.object(canvas, 'update_instance_labels', wraps=canvas.update_instance_labels) as labels, \
                patch.object(window, 'update_instance_list_from_canvas',
                             wraps=window.update_instance_list_from_canvas) as sidebar:
            canvas.change_instance_category(3, 'queen_brood_middle', old_category='brood_early')
            labels.assert_called_once()
            sidebar.assert_called_once()
        self.assertFalse(window._instance_list_update_timer.isActive())

    def test_sidebar_refresh_cancels_queued_duplicate_without_redrawing_labels(self):
        window = self.window()
        window._schedule_instance_list_update()
        with patch.object(window.canvas, 'update_instance_labels') as labels:
            window.update_instance_list_from_canvas()
            labels.assert_not_called()
        self.assertFalse(window._instance_list_update_timer.isActive())

    def test_sidebar_mask_switch_rebuilds_once_and_preserves_pixel_edits(self):
        window = self.window()
        canvas = window.canvas
        canvas.set_tool('brush')
        canvas.start_editing_instance(1, category='nectar')
        canvas.editing_mask[2:5, 2:5] = 255
        edited = canvas.editing_mask.copy()
        index = next(i for i in range(window.instance_list.count())
                     if window.instance_list.item(i).data(Qt.ItemDataRole.UserRole)['id'] == 2)
        window.instance_list.clearSelection()
        with patch.object(canvas, '_redraw', wraps=canvas._redraw) as redraw, \
                patch.object(canvas, 'update_instance_labels', wraps=canvas.update_instance_labels) as labels:
            window.instance_list.setCurrentRow(index)
            window.on_instance_clicked(window.instance_list.item(index))
            redraw.assert_called_once_with(everything=False)  # and only where the two masks are
            labels.assert_called_once()
        self.assertEqual(canvas.editing_instance_id, 2)
        np.testing.assert_array_equal(canvas.nectar_mask == 1, edited > 0)
        self.assertEqual(canvas.get_instance_geometry(1, 'nectar'), reference_geometry(edited))


if __name__ == '__main__':
    unittest.main()
