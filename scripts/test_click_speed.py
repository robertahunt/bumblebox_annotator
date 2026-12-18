"""Selecting, starting, finishing and deleting an edit must redraw only what changed, and show the same.

A click used to rebuild the whole colour overlay and rescan whole frames (150-250 ms on a
4056 x 3040 frame). These tests pin the replacement: the overlays are arrays changed in place, an
edit works inside the rectangle around its mask, and whatever is skipped is drawn exactly as a
full redraw would draw it.
"""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsPathItem

from core import mask_geometry
from core.mask_geometry import MaskGeometry, measure_mask
from gui.canvas import ImageCanvas
from gui.mask_overlay import MAX_TRACKED_RECTANGLES, MaskOverlayItem, premultiplied_argb

SHAPE = (120, 160)

def reference_geometry(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return MaskGeometry()
    return MaskGeometry(len(x), (int(x.min()), int(y.min()), int(x.max() - x.min() + 1),
                                int(y.max() - y.min() + 1)), (float(x.mean()), float(y.mean())))


def block(top, bottom, left, right, shape=SHAPE):
    mask = np.zeros(shape, np.uint8)
    mask[top:bottom, left:right] = 255
    return mask


class OverlayPixelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stored_pixels_are_the_ones_qt_made_from_plain_colours(self):
        rng = np.random.default_rng(7)
        colours = rng.integers(0, 256, (400, 4), dtype=np.uint8)
        colours[:8, 3] = (0, 1, 2, 64, 127, 128, 254, 255)
        plain = np.ascontiguousarray(colours.reshape(20, 20, 4))
        image = QImage(plain.data, 20, 20, 80, QImage.Format.Format_RGBA8888).convertToFormat(
            QImage.Format.Format_ARGB32_Premultiplied)
        bits = image.constBits()
        bits.setsize(1600)
        expected = np.frombuffer(bits, np.uint32)
        actual = [premultiplied_argb(colour[:3], colour[3]) for colour in colours]
        np.testing.assert_array_equal(np.array(actual, np.uint32), expected)

    def test_clear_wipes_what_was_painted_however_many_rectangles_there_were(self):
        item = MaskOverlayItem(60, 80)
        for count in (3, MAX_TRACKED_RECTANGLES + 40):
            for index in range(count):
                x, y = index % 70, (index * 7) % 50
                item.paint_where(x, y, x + 10, y + 10, np.ones((10, 10), bool), 0xff00ff00)
            self.assertTrue(item.pixels.any())
            self.assertLessEqual(len(item._painted), MAX_TRACKED_RECTANGLES)
            item.clear()
            self.assertFalse(item.pixels.any())

    def test_set_rectangle_colours_and_clears_in_one_go(self):
        item = MaskOverlayItem(10, 10)
        item.pixels[:] = 5
        where = np.zeros((4, 6), bool)
        where[1:3, 2:5] = True
        item.set_rectangle(2, 3, 8, 7, where, 0x40112233)
        expected = np.full((10, 10), 5, np.uint32)
        expected[3:7, 2:8] = np.where(where, 0x40112233, 0)
        np.testing.assert_array_equal(item.pixels, expected)

    def test_qt_reads_the_array_without_a_copy(self):
        item = MaskOverlayItem(4, 4)
        item.pixels[2, 3] = premultiplied_argb((255, 0, 0), 255)
        self.assertEqual(item._image.pixelColor(3, 2).getRgb(), (255, 0, 0, 255))
        item.pixels[2, 3] = 0
        self.assertEqual(item._image.pixelColor(3, 2).alpha(), 0)


class CanvasRedrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def canvas(self, shape=SHAPE):
        canvas = ImageCanvas()
        canvas.resize(500, 400)
        self.addCleanup(canvas.close)
        self.addCleanup(canvas._viz_update_timer.stop)
        canvas.load_image(np.zeros((*shape, 3), np.uint8))
        hive = block(5, 115, 5, 150, shape)
        hive[40:60, 60:90] = 0  # a hole, so its outline has an inner contour
        canvas.set_annotations([
            dict(mask_id=1, category='bee', mask=block(10, 40, 10, 50, shape)),
            dict(mask_id=2, category='bee', mask=block(30, 70, 40, 90, shape)),  # overlaps 1's corner
            dict(mask_id=3, category='bee', mask=block(80, 110, 100, 150, shape)),
            dict(mask_id=4, category='pollen', mask=block(85, 100, 20, 45, shape)),
            dict(mask_id=5, category='hive', mask=hive),
            dict(mask_id=6, category='bee', bbox_only=True, bbox=[120, 10, 20, 20]),
        ])
        for category in ('hive', 'pollen'):
            canvas.set_annotation_type_visibility(category, True)
        canvas.resetTransform()
        canvas.centerOn(shape[1] / 2, shape[0] / 2)
        self.app.processEvents()
        return canvas

    def expected_overlay(self, canvas):
        """The overlay as painting every shown instance from nothing gives it."""
        order = ('chamber', 'hive', 'pollen', 'nectar', 'bee')
        expected = np.zeros(canvas.current_image.shape[:2], np.uint32)
        for category in order:
            labels = canvas._get_mask_array_by_category(category)
            if labels is None or not canvas.annotation_type_visibility.get(category, True):
                continue
            for instance_id in np.unique(labels):
                if instance_id > 0 and canvas.is_instance_enabled(int(instance_id), category):
                    expected[labels == instance_id] = premultiplied_argb(
                        canvas.display_color_for_instance(int(instance_id), category), canvas.mask_opacity)
        return expected

    def assert_display_matches(self, canvas):
        expected, shown = self.expected_overlay(canvas), canvas.overlay_pixels()
        if shown is None:
            self.assertFalse(expected.any())  # no finished mask to show
        else:
            np.testing.assert_array_equal(shown, expected)
        if canvas.editing_instance_id > 0 and canvas.editing_mask is not None:
            expected = np.where(canvas.editing_mask > 0, premultiplied_argb(
                canvas.display_color_for_instance(canvas.editing_instance_id, canvas.editing_instance_category),
                canvas.mask_opacity), 0).astype(np.uint32)
            np.testing.assert_array_equal(canvas.edit_overlay_pixels(), expected)
            self.assertTrue(canvas.editing_mask_item.isVisible())
        else:
            self.assertIsNone(canvas.editing_mask_item)
            self.assertIsNone(canvas.edit_overlay_pixels())

    def stroke(self, canvas, start, end, tool='brush', size=7):
        canvas.set_tool(tool)
        canvas.brush_size = size
        canvas.brush_bbox_guard_max_padding = 10 ** 6
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(*start)))
        canvas.draw_on_mask(QPointF(*start), QPointF(*end))
        canvas._viz_update_timer.stop()
        canvas._flush_pending_viz_update()
        canvas._finish_brush_history_step()
        canvas.is_drawing = False

    def no_whole_frame_redraw(self, canvas):
        """The finished masks may not be wiped and painted again from nothing."""
        return patch.object(canvas.mask_overlay, 'clear',
                            side_effect=AssertionError('painted the masks again from nothing'))

    def test_every_kind_of_edit_leaves_what_a_full_redraw_would_draw(self):
        canvas = self.canvas()
        self.assert_display_matches(canvas)
        base = canvas.mask_overlay
        steps = [
            lambda: canvas.start_editing_instance(1, category='bee'),
            lambda: self.stroke(canvas, (30, 25), (70, 55)),                  # out over bee 2
            lambda: canvas.start_editing_instance(2, category='bee'),         # commits 1 over part of 2
            lambda: self.stroke(canvas, (40, 50), (90, 50), tool='eraser'),   # cuts 2 in two
            canvas.commit_editing,
            lambda: canvas.start_editing_instance(5, category='hive'),
            lambda: self.stroke(canvas, (20, 20), (140, 100), tool='eraser', size=9),
            lambda: self.stroke(canvas, (10, 10), (1, 1), size=5),            # grows past its old box
            lambda: canvas.start_editing_instance(3, category='bee'),         # commits the hive
            lambda: canvas.delete_instance(3, category='bee'),                # deletes the one being edited
            lambda: canvas.delete_instance(4, category='pollen'),
            lambda: canvas.start_editing_instance(6, category='bee'),         # box only: nothing to move
            lambda: self.stroke(canvas, (125, 15), (135, 25)),
            canvas.commit_editing,
        ]
        for index, step in enumerate(steps):
            with self.subTest(step=index):
                with self.no_whole_frame_redraw(canvas):
                    step()
                self.assert_display_matches(canvas)
                self.assertIs(canvas.mask_overlay, base)
        self.assertEqual(sorted(entry['id'] for entry in canvas.get_instance_entries()), [1, 2, 5, 6])

    def test_what_is_saved_after_region_edits_equals_the_pixels(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='bee')
        self.stroke(canvas, (30, 25), (70, 55))
        painted = canvas.editing_mask.copy()
        canvas.start_editing_instance(2, category='bee')
        two = canvas.editing_mask.copy()
        canvas.commit_editing()
        annotations = {annotation['mask_id']: annotation for annotation in canvas.get_annotations()}
        np.testing.assert_array_equal(annotations[1]['mask'] > 0, (painted > 0) & ~(two > 0))
        np.testing.assert_array_equal(annotations[2]['mask'] > 0, two > 0)  # committed last, so it is on top
        for instance_id, annotation in annotations.items():
            if 'mask' in annotation:
                expected = reference_geometry(annotation['mask'])
                self.assertEqual((annotation['area'], tuple(annotation['bbox'])), (expected.area, expected.bbox))
                actual = canvas.get_instance_geometry(instance_id, annotation['category'])
                self.assertEqual((actual.area, actual.bbox), (expected.area, expected.bbox))

    def test_starting_and_finishing_scan_no_whole_frame(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='bee')  # the edit layer now exists
        self.stroke(canvas, (30, 25), (70, 55))
        with patch.object(mask_geometry, 'locate_instances', side_effect=AssertionError('scanned a whole array')), \
                patch.object(mask_geometry, 'measure_mask', wraps=measure_mask) as measured, \
                patch.object(np, 'unique', wraps=np.unique) as sorted_values, \
                patch.object(canvas, 'get_mask_bbox', wraps=canvas.get_mask_bbox) as edit_scans, \
                self.no_whole_frame_redraw(canvas):
            canvas.start_editing_instance(2, category='bee')  # finishes 1, starts 2
            canvas.commit_editing()
            canvas.delete_instance(3, category='bee')
        for call in sorted_values.call_args_list:
            self.assertLess(call.args[0].size, SHAPE[0] * SHAPE[1])  # the overwritten pixels only
        # The edit buffer is read once per change to it: finishing 1, then holding 2.
        self.assertLessEqual(edit_scans.call_count, 2)
        for call in measured.call_args_list:
            self.assertIn('bbox', call.kwargs)  # the edit buffer, with the box already known
        self.assert_display_matches(canvas)

    def test_the_overlay_array_is_kept_for_the_next_frame_and_holds_only_that_frame(self):
        canvas = self.canvas()
        overlay, pixels = canvas.mask_overlay, canvas.mask_overlay.pixels
        canvas.start_editing_instance(1, category='bee')
        edit_layer = canvas.edit_overlay
        canvas.load_image(np.zeros((*SHAPE, 3), np.uint8))
        self.assertIsNone(canvas.overlay_pixels())
        self.assertIsNone(canvas.editing_mask_item)
        canvas.set_annotations([dict(mask_id=9, category='bee', mask=block(60, 90, 60, 100))])
        self.assertIs(canvas.mask_overlay, overlay)
        self.assertIs(canvas.overlay_pixels(), pixels)
        self.assertIs(overlay.scene(), canvas.scene)
        self.assert_display_matches(canvas)  # nothing of the six instances of the frame before
        canvas.start_editing_instance(9, category='bee')
        self.assertIs(canvas.edit_overlay, edit_layer)
        self.assert_display_matches(canvas)
        # A frame of another size gets new arrays.
        canvas.commit_editing()  # as a frame change does before it leaves a frame
        canvas.load_image(np.zeros((50, 70, 3), np.uint8))
        canvas.set_annotations([dict(mask_id=1, category='bee', mask=block(5, 20, 5, 30, (50, 70)))])
        self.assertEqual(canvas.overlay_pixels().shape, (50, 70))
        self.assert_display_matches(canvas)
        canvas.set_annotations([])
        self.assertIsNone(canvas.overlay_pixels())
        canvas.clear_image()
        self.assertIsNone(canvas.mask_overlay)
        self.assertIsNone(canvas.edit_overlay)

    def test_switching_the_mask_layer_off_and_on_repaints_nothing_but_shows_edits_made_meanwhile(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='bee')
        self.stroke(canvas, (30, 25), (70, 55))
        with self.no_whole_frame_redraw(canvas):
            canvas.toggle_annotation_overlays()  # Space: the bare frame
            self.assertIsNone(canvas.overlay_pixels())
            self.assertFalse(canvas.mask_overlay.isVisible())
            self.assertFalse(canvas.editing_mask_item.isVisible())
            canvas.commit_editing()                        # finished while nothing is shown
            canvas.delete_instance(4, category='pollen')
            canvas.toggle_annotation_overlays()
        self.assertTrue(canvas.mask_overlay.isVisible())
        self.assert_display_matches(canvas)
        # A switch that changes which masks are coloured does repaint, also while they are hidden.
        canvas.toggle_annotation_overlays()
        canvas.set_annotation_type_visibility('hive', False)
        canvas.set_instance_visible(2, 'bee', False)
        canvas.toggle_annotation_overlays()
        self.assert_display_matches(canvas)
        self.assertFalse((canvas.overlay_pixels()[canvas.hive_mask == 5] != 0).all())

    def test_a_switch_changed_without_a_redraw_is_caught_by_the_next_edit(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='bee')
        for change in (lambda: canvas.set_annotation_type_visibility('hive', False, rebuild=False),
                       lambda: canvas.set_instance_visible(3, 'bee', False, rebuild=False),
                       lambda: setattr(canvas, 'mask_opacity', 200),
                       lambda: canvas.set_instance_visible(3, 'bee', True, rebuild=False)):
            change()
            canvas.start_editing_instance(2, category='bee')
            self.assert_display_matches(canvas)
            canvas.start_editing_instance(1, category='bee')
            self.assert_display_matches(canvas)
        # With nothing switched, the next edit paints its own rectangles only.
        with self.no_whole_frame_redraw(canvas):
            canvas.start_editing_instance(2, category='bee')
        self.assert_display_matches(canvas)

    def test_clicks_reach_the_instances_under_the_overlay(self):
        canvas = self.canvas()
        canvas.show()
        self.app.processEvents()
        canvas.set_tool('select')
        selected = []
        canvas.instance_selected.connect(lambda instance_id, category: selected.append((instance_id, category)))
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=canvas.mapFromScene(QPointF(120, 95)))
        self.assertEqual(selected, [(3, 'bee')])
        self.assertIn(canvas.mask_overlay, canvas.scene.items(QPointF(120, 95)))  # Qt can hit-test it
        self.assertEqual(canvas.mask_overlay.acceptedMouseButtons(), Qt.MouseButton.NoButton)

    def test_number_labels_of_other_instances_are_left_alone(self):
        canvas = self.canvas()
        before = dict(canvas._labels)
        self.assertEqual(set(before), {(1, 'bee'), (2, 'bee'), (3, 'bee'), (4, 'pollen'), (5, 'hive')})
        canvas.start_editing_instance(3, category='bee')
        self.stroke(canvas, (120, 95), (120, 70))
        canvas.commit_editing()
        after = canvas._labels
        for key in ((1, 'bee'), (2, 'bee'), (4, 'pollen'), (5, 'hive')):
            self.assertIs(after[key][1], before[key][1])
            self.assertIs(after[key][1].scene(), canvas.scene)
        moved = after[(3, 'bee')]
        self.assertIs(moved[1], before[(3, 'bee')][1])  # same label, new place
        centroid = canvas.get_instance_geometry(3, 'bee').centroid
        self.assertEqual(moved[0][:2], tuple(float(v) for v in centroid))
        self.assertAlmostEqual(moved[1].pos().x(), centroid[0] + 8.0)
        canvas.delete_instance(3, category='bee')
        self.assertNotIn((3, 'bee'), canvas._labels)
        self.assertIsNone(before[(3, 'bee')][1].scene())
        self.assertEqual(len(canvas.label_items), 4)
        canvas.set_labels_visible(False)
        self.assertEqual((canvas.label_items, canvas._labels), ([], {}))
        canvas.set_labels_visible(True)
        self.assertEqual(len(canvas.label_items), 4)

    def test_an_outline_is_traced_again_only_when_its_mask_changed(self):
        canvas = self.canvas()

        def outlines():
            return [item for item in canvas.mask_items if isinstance(item, QGraphicsPathItem)]

        def points(path):
            return {(path.elementAt(i).x, path.elementAt(i).y) for i in range(path.elementCount())}

        def contour_points(mask):
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            return {tuple(float(v) for v in point[0]) for contour in contours if len(contour) >= 3 for point in contour}

        self.assertEqual(len(outlines()), 2)  # hive and pollen; bees have none
        hive_path = canvas._outline_paths[('hive', 5)][1]
        self.assertEqual(points(hive_path), contour_points(canvas.hive_mask == 5))
        with patch.object(ImageCanvas, '_trace_outline', side_effect=AssertionError('traced an unchanged mask')):
            canvas.start_editing_instance(1, category='bee')
            self.stroke(canvas, (30, 25), (70, 55))
            canvas.commit_editing()
            canvas.toggle_annotation_overlays()
            canvas.toggle_annotation_overlays()
            canvas.rebuild_visualizations()
        self.assertEqual(len(outlines()), 2)
        canvas.start_editing_instance(5, category='hive')
        self.assertEqual(set(canvas._outline_paths), {('pollen', 4)})  # the hive is in the edit buffer
        self.stroke(canvas, (20, 20), (140, 100), tool='eraser', size=9)
        canvas.commit_editing()
        traced = canvas._outline_paths[('hive', 5)][1]
        self.assertEqual(points(traced), contour_points(canvas.hive_mask == 5))
        self.assertNotEqual(points(traced), points(hive_path))
        # A mask changed by a neighbour painted over it, while it stays on show the whole time.
        pollen_path = canvas._outline_paths[('pollen', 4)][1]
        canvas.add_mask(block(85, 95, 30, 60), mask_id=8, category='pollen')
        self.assertEqual(points(canvas._outline_paths[('pollen', 4)][1]), contour_points(canvas.pollen_mask == 4))
        self.assertNotEqual(points(canvas._outline_paths[('pollen', 4)][1]), points(pollen_path))
        self.assertEqual(len(outlines()), 3)
        self.assert_display_matches(canvas)

    def test_undo_snapshots_hold_the_mask_box_only_and_restore_exactly(self):
        canvas = self.canvas((600, 800))
        canvas.start_editing_instance(1, category='bee')
        original = canvas.editing_mask.copy()
        self.stroke(canvas, (30, 25), (300, 400), size=11)
        painted = canvas.editing_mask.copy()
        snapshot = canvas.brush_undo_stack[-1]
        self.assertEqual(snapshot['bbox'], (10, 10, 40, 30))
        self.assertEqual(snapshot['data'].size, 40 * 30 // 8)  # not the 60,000 bytes of the frame
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, original)
        canvas.redo()
        np.testing.assert_array_equal(canvas.editing_mask, painted)
        # An emptied mask and back.
        self.stroke(canvas, (0, 0), (799, 599), tool='eraser', size=2000)
        self.assertFalse(canvas.editing_mask.any())
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, painted)
        canvas.redo()
        self.assertFalse(canvas.editing_mask.any())
        canvas.undo()
        self.assert_display_matches(canvas)

    def test_the_edit_buffer_is_measured_again_after_any_change_to_it(self):
        canvas = self.canvas()
        canvas.start_editing_instance(1, category='bee')

        def measured():
            geometry = canvas.get_instance_geometry(1, 'bee')
            return geometry.area, geometry.bbox

        def actual():
            expected = reference_geometry(canvas._editing_mask)
            return expected.area, expected.bbox

        self.assertEqual(measured(), actual())
        with patch.object(canvas, 'get_mask_bbox', side_effect=AssertionError('read the buffer again')):
            for _ in range(3):  # unchanged: answered from what was measured
                canvas.get_instance_geometry(1, 'bee')
                canvas._get_editing_bbox()
        canvas.editing_mask[100:110, 100:140] = 255  # written from outside, in place
        self.assertEqual(measured(), actual())
        canvas.editing_mask = block(0, 5, 0, 5)  # replaced, as SAM2 does
        self.assertEqual(measured(), (25, (0, 0, 5, 5)))
        self.stroke(canvas, (2, 2), (60, 60))
        self.assertEqual(measured(), actual())
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(100, 100)) or True)
        self.assertEqual(measured(), actual())
        canvas.undo()
        self.assertEqual(measured(), actual())
        canvas.editing_mask = None
        self.assertIsNone(canvas._edit_bbox())


if __name__ == '__main__':
    unittest.main()
