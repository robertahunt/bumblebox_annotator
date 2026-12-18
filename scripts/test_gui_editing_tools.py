#!/usr/bin/env python3
"""Focused regression tests for canvas editing, stroke guards, and protected zones."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRectF
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from core.categories import BROOD_CATEGORIES, CATEGORIES
from gui.canvas import ImageCanvas
from gui.toolbar import AnnotationToolbar


class EditingToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_bbox_corner_shrinks_inward_without_flipping(self):
        original = QRectF(10, 20, 100, 80)
        resized = ImageCanvas._resize_bbox_rect(
            original, "br", QPointF(70, 60), minimum_size=3
        )
        self.assertEqual((resized.x(), resized.y()), (10.0, 20.0))
        self.assertEqual((resized.width(), resized.height()), (60.0, 40.0))

        crossed = ImageCanvas._resize_bbox_rect(
            original, "br", QPointF(0, 0), minimum_size=3
        )
        self.assertEqual((crossed.x(), crossed.y()), (10.0, 20.0))
        self.assertEqual((crossed.width(), crossed.height()), (3.0, 3.0))

    def test_bbox_edge_handle_changes_only_one_dimension(self):
        original = QRectF(10, 20, 100, 80)
        resized = ImageCanvas._resize_bbox_rect(
            original, "ml", QPointF(40, 999), minimum_size=3
        )
        self.assertEqual((resized.x(), resized.y()), (40.0, 20.0))
        self.assertEqual((resized.width(), resized.height()), (70.0, 80.0))

    def test_measurement_line_reports_pixels_and_centimeters(self):
        canvas = ImageCanvas()
        canvas.load_image(np.zeros((100, 100), dtype=np.uint8))
        canvas.set_pixels_per_cm(5.0)
        canvas._update_measurement_line(QPointF(10, 10), QPointF(13, 14))

        self.assertAlmostEqual(canvas.get_measurement_pixel_length(), 5.0)
        label = canvas.measurement_label_item.toPlainText()
        self.assertIn("5.0 px", label)
        self.assertIn("1.000 cm", label)

        canvas.clear_measurement_line()
        self.assertIsNone(canvas.measurement_line_item)
        self.assertIsNone(canvas.measurement_label_item)

    def test_bbox_dimension_label_reports_x_and_y_distances(self):
        canvas = ImageCanvas()
        canvas.load_image(np.zeros((100, 100), dtype=np.uint8))
        canvas.set_pixels_per_cm(10.0)
        canvas._update_bbox_dimension_label(QRectF(5, 10, 30, 20))

        label = canvas.bbox_dimension_label_item.toPlainText()
        self.assertIn("Width (x): 30.0 px | 3.000 cm", label)
        self.assertIn("Height (y): 20.0 px | 2.000 cm", label)

    def test_polygon_preview_reports_active_segment_length(self):
        canvas = ImageCanvas()
        canvas.load_image(np.zeros((100, 100), dtype=np.uint8))
        canvas.set_pixels_per_cm(5.0)
        canvas._add_no_draw_polygon_point(QPointF(10, 10))
        canvas._update_polygon_dimension_label(QPointF(13, 14))

        label = canvas.polygon_dimension_label_item.toPlainText()
        self.assertIn("Segment: 5.0 px | 1.000 cm", label)

    def test_toolbar_selects_named_imaging_setup(self):
        toolbar = AnnotationToolbar()
        toolbar.set_imaging_setups(
            ["Setup B", "Setup A"], current_setup="Setup B"
        )

        self.assertEqual(toolbar.imaging_setup_combo.currentData(), "Setup B")
        self.assertEqual(
            [
                toolbar.imaging_setup_combo.itemData(index)
                for index in range(toolbar.imaging_setup_combo.count())
            ],
            ["", "Setup A", "Setup B"],
        )

        toolbar.set_measurement_scale(25.0, setup_name="Setup B")
        self.assertIn("Shared setup: 25.000 px/cm", toolbar.measurement_scale_label.text())

    def test_toolbar_can_reapply_displayed_setup_to_batch_selection(self):
        toolbar = AnnotationToolbar()
        toolbar.set_imaging_setups(["Setup A"], current_setup="Setup A")
        emitted_setups = []
        toolbar.apply_imaging_setup_requested.connect(emitted_setups.append)

        toolbar.apply_imaging_setup_btn.click()

        self.assertEqual(emitted_setups, ["Setup A"])

    def make_canvas(self, initial_value=0):
        canvas = ImageCanvas()
        canvas.current_image = np.zeros((100, 100), dtype=np.uint8)
        canvas.bee_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.selected_mask_idx = 1
        canvas.selected_instance_category = "bee"
        canvas.editing_instance_id = 1
        canvas.editing_instance_category = "bee"
        canvas.editing_mask = np.full((100, 100), initial_value, dtype=np.uint8)
        canvas.annotation_metadata[1] = {"mask_id": 1, "category": "bee"}
        canvas.brush_size = 9
        return canvas

    def add_square_zone(self, canvas):
        for x, y in ((40, 40), (60, 40), (60, 60), (40, 60)):
            canvas._add_no_draw_polygon_point(QPointF(x, y))
        self.assertTrue(canvas._finish_no_draw_polygon())
        self.assertEqual(canvas.no_draw_zone_mask[50, 50], 255)

    def test_no_draw_zone_blocks_brush(self):
        canvas = self.make_canvas(initial_value=0)
        self.add_square_zone(canvas)
        canvas.current_tool = "brush"
        canvas.draw_on_mask(QPointF(10, 50), QPointF(90, 50))
        self.assertEqual(canvas.editing_mask[50, 25], 255)
        self.assertEqual(canvas.editing_mask[50, 50], 0)

    def test_no_draw_zone_blocks_eraser(self):
        canvas = self.make_canvas(initial_value=255)
        self.add_square_zone(canvas)
        canvas.current_tool = "eraser"
        canvas.draw_on_mask(QPointF(10, 50), QPointF(90, 50))
        self.assertEqual(canvas.editing_mask[50, 25], 0)
        self.assertEqual(canvas.editing_mask[50, 50], 255)

    def test_batched_stroke_bounds_match_full_overlay_with_protection(self):
        for tool, initial in (('brush', 0), ('eraser', 255)):
            for size in (1, 9, 25):
                with self.subTest(tool=tool, size=size):
                    canvas = self.make_canvas(initial)
                    self.add_square_zone(canvas)
                    canvas.current_tool = tool
                    canvas.brush_size = size
                    canvas._update_editing_visualization()
                    for start, end in (((-3, 50), (70, 50)), ((50, 20), (50, 95))):
                        canvas.draw_on_mask(QPointF(*start), QPointF(*end))
                    self.assertIsInstance(canvas._dirty_region, tuple)
                    self.assertEqual(len(canvas._dirty_region), 4)
                    canvas._viz_update_timer.stop()
                    canvas._flush_pending_viz_update()
                    self.assertIsNone(canvas._dirty_region)
                    # What the strokes left, piece by piece, is what painting the whole mask gives.
                    actual = canvas.edit_overlay_pixels().copy()
                    canvas._update_editing_visualization()
                    np.testing.assert_array_equal(actual, canvas.edit_overlay_pixels())
                    np.testing.assert_array_equal(actual != 0, canvas.editing_mask > 0)
                    self.assertEqual(canvas.editing_mask[50, 50], initial)
                    canvas.close()

    def test_tiny_stroke_keeps_only_small_dirty_rectangle_and_undo_clears_it(self):
        canvas = self.make_canvas()
        canvas.current_tool = 'brush'
        canvas.brush_size = 1
        canvas._begin_brush_history_step()
        canvas.draw_on_mask(QPointF(10, 10), QPointF(11, 11))
        left, top, right, bottom = canvas._dirty_region
        self.assertLess((right - left) * (bottom - top), 30)
        canvas._finish_brush_history_step()
        canvas.undo()
        self.assertIsNone(canvas._dirty_region)
        self.assertFalse(canvas.editing_mask.any())
        canvas.redo()
        self.assertEqual(canvas.editing_mask[10, 10], 255)
        canvas.close()

    def test_fill_respects_protection_and_supports_undo_redo(self):
        canvas = self.make_canvas()
        canvas.editing_mask[20:80, 20:80] = 255
        canvas.editing_mask[30:70, 30:70] = 0
        self.add_square_zone(canvas)
        original = canvas.editing_mask.copy()
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35)))
        self.assertEqual(canvas.editing_mask[35, 35], 255)
        self.assertEqual(canvas.editing_mask[50, 50], 0)
        filled = canvas.editing_mask.copy()
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, original)
        canvas.redo()
        np.testing.assert_array_equal(canvas.editing_mask, filled)

    def test_subtract_preserves_protected_pixels_and_other_components(self):
        canvas = self.make_canvas()
        canvas.editing_mask[20:80, 20:80] = 255
        canvas.editing_mask[5:10, 5:10] = 255
        self.add_square_zone(canvas)
        original = canvas.editing_mask.copy()
        self.assertTrue(canvas.subtract_enclosed_region_at(QPointF(25, 25)))
        self.assertEqual(canvas.editing_mask[25, 25], 0)
        self.assertEqual(canvas.editing_mask[50, 50], 255)
        self.assertEqual(canvas.editing_mask[7, 7], 255)
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, original)

    def make_neighbor_fill_canvas(self, category='bee'):
        canvas = self.make_canvas()
        self.addCleanup(canvas.close)
        self.addCleanup(canvas._viz_update_timer.stop)
        canvas.current_tool = 'brush'
        canvas.editing_instance_category = category
        canvas.selected_instance_category = category
        canvas.annotation_metadata[1]['category'] = category
        canvas.editing_mask[20, 20:60] = 255
        canvas.editing_mask[79, 20:60] = 255
        canvas.editing_mask[20:80, 20] = 255
        neighbors = np.zeros((100, 100), dtype=np.int32)
        neighbors[20:80, 60:80] = 2
        neighbors[40:50, 50:70] = 2
        canvas._set_mask_array_by_category(category, neighbors)
        canvas.annotation_metadata[2] = {'mask_id': 2, 'category': category}
        return canvas

    def test_neighbor_fill_preserves_other_masks_and_supports_undo_redo_and_commit(self):
        canvas = self.make_neighbor_fill_canvas()
        self.add_square_zone(canvas)
        original = canvas.editing_mask.copy()
        neighbors = canvas.bee_mask.copy()
        changes = []
        canvas.annotation_changed.connect(lambda: changes.append(True))
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35)))
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        expected = original.copy()
        expected[21:79, 21:60] = 255
        expected[neighbors > 0] = 0
        expected[canvas.no_draw_zone_mask > 0] = original[canvas.no_draw_zone_mask > 0]
        np.testing.assert_array_equal(canvas.editing_mask, expected)
        np.testing.assert_array_equal(canvas.bee_mask, neighbors)
        self.assertEqual(changes, [True])
        self.assertEqual(len(canvas.brush_undo_stack), 1)
        self.assertEqual(canvas.editing_instance_id, 1)
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, original)
        canvas.redo()
        np.testing.assert_array_equal(canvas.editing_mask, expected)
        canvas.commit_editing()
        np.testing.assert_array_equal(canvas.bee_mask == 2, neighbors == 2)
        annotations = {ann['mask_id']: ann for ann in canvas.get_annotations()}
        np.testing.assert_array_equal(annotations[1]['mask'], expected)
        np.testing.assert_array_equal(annotations[2]['mask'] > 0, neighbors == 2)

    def test_neighbor_fill_uses_active_category_and_hidden_masks(self):
        for category in CATEGORIES:
            with self.subTest(category=category):
                canvas = self.make_neighbor_fill_canvas(category)
                canvas.set_instance_visible(2, category, False)
                canvas.set_annotation_type_visibility(category, False)
                canvas.set_annotation_overlay_visibility(False, False)
                self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
                self.assertEqual(canvas.editing_mask[35, 59], 255)
                self.assertEqual(canvas.editing_mask[45, 50], 0)
                self.assertFalse(canvas.is_annotation_instance_visible(2, category))

    def test_neighbor_fill_does_not_use_other_categories_or_bounding_boxes(self):
        canvas = self.make_neighbor_fill_canvas()
        canvas.hive_mask = canvas.bee_mask.copy()
        canvas.bee_mask.fill(0)
        canvas.annotation_metadata[2] = {'mask_id': 2, 'category': 'hive'}
        canvas.annotation_metadata[3] = {'mask_id': 3, 'category': 'bee',
                                         'bbox_only': True, 'bbox': [60, 20, 20, 60]}
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertFalse(canvas.brush_undo_stack)
        canvas.editing_mask[20:80, 60] = 255
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertEqual(canvas.editing_mask[45, 55], 255)

    def test_brood_neighbor_fill_uses_every_brood_stage_including_queen_brood(self):
        for active in BROOD_CATEGORIES:
            for other in BROOD_CATEGORIES:
                with self.subTest(active=active, other=other):
                    canvas = self.make_neighbor_fill_canvas(active)
                    neighbors = canvas._get_mask_array_by_category(active).copy()
                    canvas._set_mask_array_by_category(active, np.zeros_like(neighbors))
                    canvas._set_mask_array_by_category(other, neighbors)
                    canvas.annotation_metadata[2]['category'] = other
                    canvas.set_instance_visible(2, other, False)
                    self.assertTrue(canvas.fill_enclosed_region_at(
                        QPointF(35, 35), use_neighbor_masks=True))
                    self.assertEqual(canvas.editing_mask[35, 59], 255)
                    self.assertEqual(canvas.editing_mask[45, 50], 0)
                    np.testing.assert_array_equal(
                        canvas._get_mask_array_by_category(other), neighbors)

    def test_brood_neighbor_fill_combines_stages_but_ignores_other_categories(self):
        canvas = self.make_neighbor_fill_canvas('brood_early')
        canvas.brood_early_mask.fill(0)
        # The right edge is split across two brood stages, with a bee covering a gap.
        canvas.brood_late_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.brood_late_mask[20:50, 60:80] = 2
        canvas.queen_brood_middle_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.queen_brood_middle_mask[52:80, 60:80] = 3
        canvas.annotation_metadata[2]['category'] = 'brood_late'
        canvas.annotation_metadata[3] = {'mask_id': 3, 'category': 'queen_brood_middle'}
        canvas.bee_mask[50:52, 55:80] = 4
        canvas.hive_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.hive_mask[50:52, 55:80] = 5
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertFalse(canvas.brush_undo_stack)
        canvas.queen_brood_late_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.queen_brood_late_mask[50:52, 60:80] = 6
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertEqual(canvas.editing_mask[35, 59], 255)
        self.assertEqual(canvas.editing_mask[65, 59], 255)
        self.assertEqual(canvas.editing_mask[50, 59], 255)  # Under the bee, beside brood.
        self.assertEqual(canvas.editing_mask[50, 60], 0)

    def test_non_brood_neighbor_fill_does_not_use_brood_masks(self):
        canvas = self.make_neighbor_fill_canvas()
        canvas.brood_middle_mask = canvas.bee_mask.copy()
        canvas.bee_mask.fill(0)
        canvas.annotation_metadata[2]['category'] = 'brood_middle'
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))

    def test_neighbor_fill_tooltip_names_brood_stages_only_for_brood(self):
        for category, phrase in (('bee', 'same category'), ('brood_middle', 'every stage')):
            with self.subTest(category=category):
                canvas = self.make_neighbor_fill_canvas(category)
                canvas.current_tool = 'brush'

                class Event:
                    def pos(self):
                        return QPoint(35, 35)

                with patch('gui.canvas.QMenu.exec'), \
                        patch.object(canvas, 'mapToScene', return_value=QPointF(35, 35)), \
                        patch.object(canvas, '_event_global_pos', return_value=QPoint(35, 35)):
                    canvas._show_brush_context_menu(Event())
                menu = [m for m in canvas.findChildren(QMenu)
                        if any(a.text() == 'Fill to Neighboring Masks' for a in m.actions())][-1]
                action = next(a for a in menu.actions() if a.text() == 'Fill to Neighboring Masks')
                self.assertIn(phrase, action.toolTip())

    def test_neighbor_fill_rejects_bad_seed_or_gap_without_history_or_signal(self):
        canvas = self.make_neighbor_fill_canvas()
        changes = []
        canvas.annotation_changed.connect(lambda: changes.append(True))
        for point in (QPointF(65, 35), QPointF(20, 20), QPointF(0, 0), QPointF(-1, -1)):
            self.assertFalse(canvas.fill_enclosed_region_at(point, use_neighbor_masks=True))
        canvas.editing_mask[20, 35] = 0
        original = canvas.editing_mask.copy()
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        np.testing.assert_array_equal(canvas.editing_mask, original)
        self.assertFalse(canvas.brush_undo_stack)
        self.assertEqual(changes, [])

    def test_neighbor_fill_leaves_previous_strokes_and_disconnected_components_alone(self):
        canvas = self.make_neighbor_fill_canvas()
        canvas.editing_mask[85:90, 85:90] = 255
        canvas.editing_mask[45, 65] = 255  # A pre-existing brush overlap, not a fill pixel.
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertTrue(np.all(canvas.editing_mask[85:90, 85:90] == 255))
        self.assertEqual(canvas.editing_mask[45, 65], 255)
        self.assertEqual(canvas.bee_mask[45, 65], 2)

    def test_original_fill_still_uses_only_selected_outline(self):
        canvas = self.make_neighbor_fill_canvas()
        canvas.editing_mask[20:80, 59] = 255
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35)))
        self.assertEqual(canvas.editing_mask[45, 55], 255)
        self.assertEqual(canvas.bee_mask[45, 55], 2)

    def test_neighbor_fill_menu_routes_to_active_mask_in_brush_and_eraser(self):
        canvas = self.make_neighbor_fill_canvas()

        class Event:
            def pos(self):
                return QPoint(35, 35)

        for tool in ('brush', 'eraser'):
            canvas.current_tool = tool
            with patch('gui.canvas.QMenu.exec') as show_menu, \
                    patch.object(canvas, 'mapToScene', return_value=QPointF(35, 35)), \
                    patch.object(canvas, '_event_global_pos', return_value=QPoint(35, 35)), \
                    patch.object(canvas, 'fill_enclosed_region_at') as fill:
                canvas._show_brush_context_menu(Event())
                # Menus are parented to the canvas, following the existing pattern.
                menu = [m for m in canvas.findChildren(QMenu)
                        if any(a.text() == 'Fill to Neighboring Masks' for a in m.actions())][-1]
                action = next(a for a in menu.actions() if a.text() == 'Fill to Neighboring Masks')
                self.assertTrue(action.isEnabled())
                action.trigger()
                fill.assert_called_once_with(QPointF(35, 35), use_neighbor_masks=True)
                show_menu.assert_called_once()

        canvas.editing_instance_id = -1
        canvas.editing_mask = None
        with patch('gui.canvas.QMenu.exec'), \
                patch.object(canvas, '_event_global_pos', return_value=QPoint(35, 35)):
            canvas._show_brush_context_menu(Event())
            menu = [m for m in canvas.findChildren(QMenu)
                    if any(a.text() == 'Fill to Neighboring Masks' for a in m.actions())][-1]
            action = next(a for a in menu.actions() if a.text() == 'Fill to Neighboring Masks')
            self.assertFalse(action.isEnabled())

    def make_hive_bee_fill_canvas(self):
        canvas = self.make_neighbor_fill_canvas('hive')
        canvas.bee_mask = canvas.hive_mask.copy()
        canvas.hive_mask.fill(0)
        canvas.annotation_metadata[2]['category'] = 'bee'
        return canvas

    def test_hive_fill_to_bees_preserves_bees_and_supports_undo_redo_and_commit(self):
        canvas = self.make_hive_bee_fill_canvas()
        self.add_square_zone(canvas)
        canvas.editing_mask[45, 65] = 255  # Keep any existing hive behind a bee.
        canvas.editing_mask[85:90, 85:90] = 255
        original = canvas.editing_mask.copy()
        bees = canvas.bee_mask.copy()
        changes = []
        canvas.annotation_changed.connect(lambda: changes.append(True))
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35)))
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_neighbor_masks=True))
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_bee_masks=True))
        expected = original.copy()
        expected[21:79, 21:60] = 255
        excluded = (bees > 0) | (canvas.no_draw_zone_mask > 0)
        expected[excluded] = original[excluded]
        np.testing.assert_array_equal(canvas.editing_mask, expected)
        np.testing.assert_array_equal(canvas.bee_mask, bees)
        self.assertEqual(changes, [True])
        self.assertEqual(len(canvas.brush_undo_stack), 1)
        self.assertEqual(canvas.editing_instance_category, 'hive')
        canvas.undo()
        np.testing.assert_array_equal(canvas.editing_mask, original)
        np.testing.assert_array_equal(canvas.bee_mask, bees)
        canvas.redo()
        np.testing.assert_array_equal(canvas.editing_mask, expected)
        canvas.commit_editing()
        np.testing.assert_array_equal(canvas.bee_mask, bees)
        np.testing.assert_array_equal(canvas.hive_mask > 0, expected > 0)
        annotations = {ann['mask_id']: ann for ann in canvas.get_annotations()}
        self.assertEqual(annotations[1]['category'], 'hive')
        self.assertEqual(annotations[2]['category'], 'bee')
        np.testing.assert_array_equal(annotations[1]['mask'], expected)
        np.testing.assert_array_equal(annotations[2]['mask'] > 0, bees > 0)

    def test_hive_fill_uses_hidden_bees_regardless_of_current_creation_category(self):
        canvas = self.make_hive_bee_fill_canvas()
        canvas.current_annotation_type = 'pollen'
        canvas.set_instance_visible(2, 'bee', False)
        canvas.set_annotation_type_visibility('bee', False)
        canvas.set_annotation_overlay_visibility(False, False)
        self.assertTrue(canvas.fill_enclosed_region_at(QPointF(35, 35), use_bee_masks=True))
        self.assertEqual(canvas.editing_mask[35, 59], 255)
        self.assertEqual(canvas.editing_mask[45, 50], 0)
        self.assertFalse(canvas.is_annotation_instance_visible(2, 'bee'))

    def test_hive_fill_rejects_gap_bad_seed_and_other_category(self):
        canvas = self.make_hive_bee_fill_canvas()
        changes = []
        canvas.annotation_changed.connect(lambda: changes.append(True))
        for point in (QPointF(65, 35), QPointF(20, 20), QPointF(0, 0), QPointF(-1, -1)):
            self.assertFalse(canvas.fill_enclosed_region_at(point, use_bee_masks=True))
        canvas.editing_instance_category = 'pollen'
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_bee_masks=True))
        canvas.editing_instance_category = 'hive'
        canvas.editing_mask[20, 35] = 0
        original = canvas.editing_mask.copy()
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_bee_masks=True))
        np.testing.assert_array_equal(canvas.editing_mask, original)
        self.assertFalse(canvas.brush_undo_stack)
        self.assertEqual(changes, [])

    def test_hive_fill_does_not_use_bee_boxes_or_unrelated_mask_categories(self):
        canvas = self.make_hive_bee_fill_canvas()
        canvas.pollen_mask = canvas.bee_mask.copy()
        canvas.bee_mask.fill(0)
        canvas.annotation_metadata[2] = {'mask_id': 2, 'category': 'bee',
                                         'bbox_only': True, 'bbox': [60, 20, 20, 60]}
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(35, 35), use_bee_masks=True))
        self.assertFalse(canvas.brush_undo_stack)

    def test_hive_fill_cannot_fill_hole_enclosed_only_by_bees(self):
        canvas = self.make_hive_bee_fill_canvas()
        canvas.bee_mask[5:15, 5:15] = 2
        canvas.bee_mask[6:14, 6:14] = 0
        self.assertFalse(canvas.fill_enclosed_region_at(QPointF(10, 10), use_bee_masks=True))
        self.assertFalse(canvas.brush_undo_stack)

    def test_hive_bee_fill_menu_only_offered_for_active_hive_in_brush_and_eraser(self):
        canvas = self.make_hive_bee_fill_canvas()

        class Event:
            def pos(self):
                return QPoint(35, 35)

        for category in CATEGORIES:
            for tool in ('brush', 'eraser'):
                with self.subTest(category=category, tool=tool):
                    canvas.editing_instance_category = category
                    canvas.current_tool = tool
                    with patch('gui.canvas.QMenu.exec'), \
                            patch.object(canvas, 'mapToScene', return_value=QPointF(35, 35)), \
                            patch.object(canvas, '_event_global_pos', return_value=QPoint(35, 35)), \
                            patch.object(canvas, 'fill_enclosed_region_at') as fill:
                        previous = set(canvas.findChildren(QMenu))
                        canvas._show_brush_context_menu(Event())
                        menu = next(m for m in canvas.findChildren(QMenu) if m not in previous
                                    and any(a.text() == 'Fill Enclosed Area' for a in m.actions()))
                        actions = [a for a in menu.actions() if a.text() == 'Fill to Bee Masks']
                        self.assertEqual(len(actions), 1 if category == 'hive' else 0)
                        if actions:
                            self.assertTrue(actions[0].isEnabled())
                            self.assertIn('does not reconstruct', actions[0].toolTip())
                            actions[0].trigger()
                            fill.assert_called_once_with(QPointF(35, 35), use_bee_masks=True)
                        else:
                            fill.assert_not_called()

    def test_one_pixel_diagonal_fill_and_subtract_support_undo_redo(self):
        for subtract in (False, True):
            with self.subTest(subtract=subtract):
                canvas = self.make_canvas(initial_value=255 if subtract else 0)
                self.addCleanup(canvas.close)
                self.addCleanup(canvas._viz_update_timer.stop)
                canvas.current_tool = "eraser" if subtract else "brush"
                canvas.brush_size = 1
                points = [QPointF(x, y) for x, y in ((50, 20), (80, 50), (50, 80), (20, 50))]
                for start, end in zip(points, points[1:] + points[:1]):
                    canvas.draw_on_mask(start, end)
                canvas._flush_pending_viz_update()
                original = canvas.editing_mask.copy()
                expected = original.copy()
                y, x = np.indices(expected.shape)
                expected[np.abs(x - 50) + np.abs(y - 50) < 30] = 0 if subtract else 255

                action = canvas.subtract_enclosed_region_at if subtract else canvas.fill_enclosed_region_at
                self.assertTrue(action(QPointF(50, 50)))
                np.testing.assert_array_equal(canvas.editing_mask, expected)
                canvas.undo()
                np.testing.assert_array_equal(canvas.editing_mask, original)
                canvas.redo()
                np.testing.assert_array_equal(canvas.editing_mask, expected)

    def test_space_toggle_preserves_class_instance_and_bbox_switches(self):
        canvas = self.make_canvas(initial_value=255)
        canvas.set_annotation_type_visibility('bee', False)
        canvas.set_instance_visible(2, 'pollen', False)
        canvas.set_annotation_overlay_visibility(True, False)
        hidden = canvas.hidden_instance_keys.copy()
        canvas.toggle_annotation_overlays()
        self.assertFalse(canvas.show_segmentations)
        self.assertFalse(canvas.show_bboxes)
        canvas.toggle_annotation_overlays()
        self.assertTrue(canvas.show_segmentations)
        self.assertFalse(canvas.show_bboxes)
        self.assertFalse(canvas.annotation_type_visibility['bee'])
        self.assertEqual(canvas.hidden_instance_keys, hidden)

    def test_individual_switch_cannot_override_hidden_class(self):
        canvas = self.make_canvas()
        canvas.set_annotation_type_visibility('bee', False)
        canvas.set_instance_visible(1, 'bee', True)
        self.assertFalse(canvas.is_annotation_instance_visible(1, 'bee'))
        canvas.set_annotation_type_visibility('bee', True)
        self.assertTrue(canvas.is_annotation_instance_visible(1, 'bee'))

    def test_loading_next_image_preserves_zoom_and_position(self):
        canvas = ImageCanvas()
        canvas.resize(500, 500)
        canvas.load_image(np.zeros((1000, 1000), dtype=np.uint8))
        canvas.show()
        self.app.processEvents()
        canvas.scale(3, 3)
        canvas.centerOn(QPointF(700, 650))
        before = canvas.get_view_state()
        canvas.load_image(np.ones((1000, 1000), dtype=np.uint8), preserve_view=True)
        after = canvas.get_view_state()
        self.assertEqual(before, after)

    def make_stroke_guard_canvas(self, category="bee"):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        self.addCleanup(canvas._viz_update_timer.stop)
        canvas.load_image(np.zeros((400, 800), dtype=np.uint8))
        mask = np.zeros((400, 800), dtype=np.uint8)
        mask[100:120, 100:120] = 255
        canvas.set_annotations([
            {"mask_id": 1, "category": category, "mask": mask,
             "bbox": [100, 100, 20, 20]}
        ])
        canvas.set_annotation_type_visibility(category, True)
        canvas.set_tool("brush")
        canvas.start_editing_instance(1, category=category)
        canvas.brush_size = 7
        return canvas

    def test_stroke_guard_follows_live_mask_with_boxes_hidden_for_all_categories(self):
        for category in CATEGORIES:
            for tool in ("brush", "eraser"):
                with self.subTest(category=category, tool=tool):
                    canvas = self.make_stroke_guard_canvas(category)
                    canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
                    canvas._flush_pending_viz_update()
                    canvas.set_annotation_overlay_visibility(True, False)
                    canvas.set_tool(tool)

                    self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
                    self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(450, 110)))
                    self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(700, 110)))
                    self.assertTrue(canvas._start_brush_stroke_at(QPointF(390, 110)))
                    self.assertEqual(canvas.annotation_metadata[1]["bbox"], [100, 100, 20, 20])

    def test_stroke_guard_does_not_wait_for_bbox_redraw(self):
        canvas = self.make_stroke_guard_canvas()
        canvas.set_annotation_overlay_visibility(True, True)
        canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
        self.assertLess(canvas.bbox_items_map[1].rect().right(), 200)
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(390, 110)))

    def test_stroke_guard_uses_selected_category_mask_before_editing(self):
        canvas = self.make_stroke_guard_canvas("pollen")
        canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
        canvas.commit_editing()
        canvas.set_annotation_overlay_visibility(True, False)
        self.assertEqual(canvas.editing_instance_id, -1)
        # Another category must not enlarge the active instance's boundary.
        canvas.bee_mask = np.zeros((400, 800), dtype=np.int32)
        canvas.bee_mask[100:120, 650:750] = 2
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
        self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(700, 110)))
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(390, 110)))
        self.assertEqual(canvas.editing_instance_category, "pollen")

    def test_stroke_guard_follows_undo_redo_and_erasing(self):
        canvas = self.make_stroke_guard_canvas()
        canvas.set_annotation_overlay_visibility(True, False)
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(110, 110)))
        canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
        canvas._finish_brush_history_step()
        canvas.is_drawing = False
        canvas._flush_pending_viz_update()
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
        canvas.undo()
        self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
        canvas.redo()
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
        canvas.set_tool("eraser")
        canvas.brush_size = 15
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(400, 110)))
        canvas.draw_on_mask(QPointF(400, 110), QPointF(180, 110))
        self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(390, 110)))
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(190, 110)))

    def test_stroke_guard_preserves_bbox_only_and_explicit_new_instance_behavior(self):
        canvas = self.make_stroke_guard_canvas()
        canvas.editing_mask[:] = 0
        canvas.annotation_metadata[1]["bbox_only"] = True
        canvas.set_annotation_overlay_visibility(True, False)
        self.assertTrue(canvas._can_start_brush_stroke_at(QPointF(110, 110)))
        self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(390, 110)))

        # A deliberately created blank instance still allows its first stroke anywhere.
        canvas.annotation_metadata[1]["bbox"] = [0, 0, 0, 0]
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(700, 110)))
        canvas.draw_on_mask(QPointF(700, 110), QPointF(710, 110))
        self.assertFalse(canvas._can_start_brush_stroke_at(QPointF(110, 110)))

    def test_stroke_guard_never_creates_an_instance_without_selection(self):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((400, 800), dtype=np.uint8))
        canvas.set_tool("brush")
        self.assertFalse(canvas._start_brush_stroke_at(QPointF(300, 110)))
        self.assertEqual(canvas.get_instance_entries(), [])

    def test_brush_and_eraser_mouse_strokes_restart_in_extended_mask(self):
        for tool in ("brush", "eraser"):
            with self.subTest(tool=tool):
                canvas = self.make_stroke_guard_canvas()
                canvas.resize(900, 500)
                canvas.show()
                self.app.processEvents()
                canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
                canvas._flush_pending_viz_update()
                canvas.set_annotation_overlay_visibility(True, False)
                canvas.set_tool(tool)
                start = canvas.mapFromScene(QPointF(390, 110))
                end = canvas.mapFromScene(QPointF(390, 140))
                QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
                self.assertTrue(canvas.is_drawing)
                QTest.mouseMove(canvas.viewport(), end)
                QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
                self.assertFalse(canvas.is_drawing)
                self.assertEqual(canvas.editing_mask[110, 390], 255 if tool == "brush" else 0)
                self.assertEqual(canvas.editing_mask[130, 390], 255 if tool == "brush" else 0)
                self.assertEqual(canvas.editing_instance_id, 1)
                self.assertEqual(len(canvas.get_instance_entries()), 1)

    def test_nearby_instance_still_needs_three_taps_without_painting_or_erasing(self):
        for tool in ("brush", "eraser"):
            with self.subTest(tool=tool):
                canvas = self.make_stroke_guard_canvas()
                canvas.draw_on_mask(QPointF(110, 110), QPointF(400, 110))
                canvas._flush_pending_viz_update()
                original_active = canvas.editing_mask.copy()
                canvas.pollen_mask = np.zeros((400, 800), dtype=np.int32)
                canvas.pollen_mask[100:120, 440:460] = 2
                original_target = (canvas.pollen_mask == 2).astype(np.uint8) * 255
                canvas.annotation_metadata[2] = {"mask_id": 2, "category": "pollen"}
                canvas.set_annotation_type_visibility("pollen", True)
                canvas.set_annotation_overlay_visibility(True, False)
                canvas.set_tool(tool)
                canvas.resize(900, 500)
                canvas.show()
                self.app.processEvents()
                scene_pos = QPointF(450, 110)
                self.assertTrue(canvas._can_start_brush_stroke_at(scene_pos))
                target = canvas.mapFromScene(scene_pos)

                QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=target)
                QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=target)
                self.assertEqual(canvas.editing_instance_id, 1)
                np.testing.assert_array_equal(canvas.editing_mask, original_active)
                QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=target)

                self.assertEqual(canvas.editing_instance_id, 2)
                self.assertEqual(canvas.editing_instance_category, "pollen")
                np.testing.assert_array_equal(canvas.editing_mask, original_target)
                np.testing.assert_array_equal(canvas.bee_mask == 1, original_active > 0)

    def test_can_switch_instances_after_erasing_active_mask_entirely(self):
        canvas = ImageCanvas()
        canvas.resize(500, 500)
        canvas.load_image(np.zeros((100, 100), dtype=np.uint8))
        canvas.bee_mask = np.zeros((100, 100), dtype=np.int32)
        canvas.bee_mask[10:30, 10:30] = 1
        canvas.bee_mask[60:80, 60:80] = 2
        canvas.annotation_metadata = {
            1: {"mask_id": 1, "category": "bee"},
            2: {"mask_id": 2, "category": "bee"},
        }
        canvas.set_tool("eraser")
        canvas.start_editing_instance(1, category="bee")
        canvas.show()
        self.app.processEvents()

        # Reproduce the end of an eraser stroke that removes every pixel.
        canvas.editing_mask[:] = 0
        canvas._editing_started_with_pixels = True
        canvas.is_drawing = True
        erased_pos = canvas.mapFromScene(QPointF(20, 20))
        QTest.mouseRelease(
            canvas.viewport(), Qt.MouseButton.LeftButton, pos=erased_pos
        )
        self.app.processEvents()
        self.assertEqual(canvas.editing_instance_id, -1)
        self.assertNotIn(1, canvas.annotation_metadata)

        # Match the click + double-click event stream produced by a real
        # triple-click. The double-click event may not be followed by a release
        # on every platform, so it must count its tap immediately.
        target_pos = canvas.mapFromScene(QPointF(70, 70))
        QTest.mouseClick(
            canvas.viewport(), Qt.MouseButton.LeftButton, pos=target_pos, delay=30
        )
        QTest.mouseDClick(
            canvas.viewport(), Qt.MouseButton.LeftButton, pos=target_pos, delay=30
        )
        QTest.mouseClick(
            canvas.viewport(), Qt.MouseButton.LeftButton, pos=target_pos, delay=30
        )
        self.app.processEvents()

        self.assertEqual(canvas.editing_instance_id, 2)
        self.assertEqual(canvas.selected_mask_idx, 2)
        self.assertEqual(canvas.editing_instance_category, "bee")


if __name__ == "__main__":
    unittest.main()
