#!/usr/bin/env python3
"""Tests for optional per-instance keypoints: data model, canvas layer, round trips."""

import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from core import keypoints as kp

BODY = kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip'),
                         edges=(('head', 'thorax'), ('thorax', 'abdomen_tip')))


class KeypointModelTests(unittest.TestCase):
    LEGS = ('left_front', 'left_mid', 'left_hind', 'right_hind', 'right_mid', 'right_front')
    ANTENNAE = (('head', 'left_antenna_tip'), ('head', 'right_antenna_tip'))

    @staticmethod
    def leg_lines(legs):
        return tuple(edge for upper, lower, tip in legs
                     for edge in (('thorax', upper), (upper, lower), (lower, tip)))

    def test_default_config_round_trips_through_project_info(self):
        config = kp.default_config()
        info = {'name': 'p', kp.PROJECT_KEY: config.to_dict()}
        loaded = kp.config_from_project_info(info)
        # Each leg from the body outwards: femur-tibia joint, tibia-tarsus joint, tarsus tip.
        legs = [tuple(f'{leg}_{point}' for point in ('femur_tibia_joint', 'tibia_tarsus_joint', 'tarsus_tip'))
                for leg in self.LEGS]
        self.assertEqual(loaded.names, ('head', 'thorax', 'thorax_abdomen_joint', 'abdomen_tip', 'left_antenna_tip',
                                        *(name for leg in legs for name in leg), 'right_antenna_tip'))
        self.assertEqual(len(loaded.names), 24)
        self.assertEqual(loaded.names[5:8], ('left_front_femur_tibia_joint', 'left_front_tibia_tarsus_joint',
                                             'left_front_tarsus_tip'))
        self.assertEqual(loaded.edges, (('head', 'thorax'), ('thorax', 'thorax_abdomen_joint'),
                                        ('thorax_abdomen_joint', 'abdomen_tip'), *self.ANTENNAE,
                                        *self.leg_lines(legs)))
        self.assertEqual(loaded.marker_keypoint, 'thorax')
        self.assertEqual(loaded.coco_category_fields()['skeleton'],
                         [[1, 2], [2, 3], [3, 4], [1, 5], [1, 24],
                          [2, 6], [6, 7], [7, 8], [2, 9], [9, 10], [10, 11], [2, 12], [12, 13], [13, 14],
                          [2, 15], [15, 16], [16, 17], [2, 18], [18, 19], [19, 20], [2, 21], [21, 22], [22, 23]])
        pairs = (('left_antenna_tip', 'right_antenna_tip'),
                 *((f'left_{leg}_{point}', f'right_{leg}_{point}') for leg in ('front', 'mid', 'hind')
                   for point in ('femur_tibia_joint', 'tibia_tarsus_joint', 'tarsus_tip')))
        self.assertEqual(loaded.symmetries, pairs)
        self.assertEqual(config.to_dict()['symmetries'], [list(p) for p in pairs])

    def test_projects_saved_with_an_earlier_default_keep_their_list_and_lines(self):
        body = ('head', 'thorax', 'abdomen_tip', 'left_antenna_tip')
        lines = (('head', 'thorax'), ('thorax', 'abdomen_tip'), *self.ANTENNAE)
        tips = [f'{leg}_leg_tip' for leg in self.LEGS]
        legs = [(f'{leg}_femur_tibia_joint', f'{leg}_tibia_tarsus_joint', f'{leg}_leg_tip') for leg in self.LEGS]
        five = kp.KeypointConfig(names=(*body, 'right_antenna_tip'))  # no legs
        eleven = kp.KeypointConfig(names=(*body, *tips, 'right_antenna_tip'))  # leg tips only
        twenty_three = kp.KeypointConfig(  # leg joints, tips still called leg_tip
            names=(*body, *(name for leg in legs for name in leg), 'right_antenna_tip'))
        for config in (five, eleven, twenty_three):
            self.assertEqual(kp.config_from_project_info({kp.PROJECT_KEY: config.to_dict()}).names, config.names)
        self.assertEqual(five.edges, lines)
        self.assertEqual(eleven.edges, (*lines, *(('thorax', tip) for tip in tips)))
        self.assertEqual(twenty_three.edges, (*lines, *self.leg_lines(legs)))

    def test_unspecified_lines_use_defaults_between_defined_keypoints_only(self):
        self.assertEqual(kp.KeypointConfig(names=('head', 'thorax', 'sting')).edges, (('head', 'thorax'),))
        self.assertEqual(kp.KeypointConfig(names=('head', 'thorax'), edges=()).edges, ())
        loaded = kp.KeypointConfig.from_dict({'names': ['head', 'left_antenna_tip']})
        self.assertEqual(loaded.edges, (('head', 'left_antenna_tip'),))
        # The body axis and each leg are joined through whichever of their points exist.
        self.assertEqual(kp.KeypointConfig(names=('abdomen_tip', 'thorax_abdomen_joint', 'head')).edges,
                         (('head', 'thorax_abdomen_joint'), ('thorax_abdomen_joint', 'abdomen_tip')))
        self.assertEqual(kp.KeypointConfig(names=('thorax', 'left_mid_tibia_tarsus_joint', 'left_mid_tarsus_tip')).edges,
                         (('thorax', 'left_mid_tibia_tarsus_joint'),
                          ('left_mid_tibia_tarsus_joint', 'left_mid_tarsus_tip')))
        self.assertEqual(kp.KeypointConfig(names=('head', 'left_mid_femur_tibia_joint', 'left_mid_tarsus_tip')).edges,
                         (('left_mid_femur_tibia_joint', 'left_mid_tarsus_tip'),))

    def test_points_saved_under_an_earlier_name_are_read_under_the_current_one(self):
        current = kp.DEFAULT_KEYPOINT_NAMES
        meta = {'category': 'bee', 'keypoints': {'head': [1, 2, 2], 'left_front_leg_tip': [3, 4, 2],
                                                 'right_mid_leg_tip': [5, 6, 1]}}
        self.assertEqual(kp.get_keypoints(meta, current),
                         {'head': [1.0, 2.0, 2], 'left_front_tarsus_tip': [3.0, 4.0, 2],
                          'right_mid_tarsus_tip': [5.0, 6.0, 1]})
        # Nothing is renamed without the project's list, or in a project that still uses the earlier name.
        earlier = ('head', 'left_front_leg_tip', 'right_mid_leg_tip')
        for names in (None, earlier, (*earlier, 'left_front_tarsus_tip')):
            self.assertEqual(sorted(kp.get_keypoints(meta, names)), ['head', 'left_front_leg_tip', 'right_mid_leg_tip'])
        # A point already placed under the current name wins; the earlier one stays as it is.
        both = {'keypoints': {'left_front_leg_tip': [3, 4, 2], 'left_front_tarsus_tip': [7, 8, 2]}}
        self.assertEqual(kp.get_keypoints(both, current),
                         {'left_front_leg_tip': [3.0, 4.0, 2], 'left_front_tarsus_tip': [7.0, 8.0, 2]})
        # COCO export fills the current name's slot.
        coco = kp.coco_add_instance_keypoints({}, meta, kp.default_config())
        slot = current.index('left_front_tarsus_tip') * 3
        self.assertEqual(coco['keypoints'][slot:slot + 3], [3.0, 4.0, 2])
        self.assertEqual(coco['num_keypoints'], 3)

    def test_finished_keypoint_evidence_is_the_same_under_either_name(self):
        from core.annotation_work import _keypoint_evidence

        class Source:
            def __init__(self, points):
                self.rows = [{'mask_id': 1, 'keypoints': points}]

            def json(self, name, default):
                return self.rows

        policy = {'category': 'bee', 'names': list(kp.DEFAULT_KEYPOINT_NAMES)}
        saved_earlier = _keypoint_evidence(Source({'left_front_leg_tip': [3, 4, 2]}), 'frame.json', policy)
        rewritten = _keypoint_evidence(Source({'left_front_tarsus_tip': [3, 4, 2]}), 'frame.json', policy)
        self.assertEqual(saved_earlier, rewritten)  # rewriting a frame with the new name changes nothing
        self.assertEqual(saved_earlier[1], 1)

    def test_symmetric_pairs_need_both_sides(self):
        self.assertEqual(kp.symmetric_pairs(('head', 'left_antenna_tip')), ())
        self.assertEqual(kp.symmetric_pairs(('left_eye', 'right_eye', 'left_antenna_tip')),
                         (('left_eye', 'right_eye'),))
        self.assertEqual(BODY.symmetries, ())

    def test_missing_disabled_or_malformed_settings_mean_off(self):
        self.assertIsNone(kp.config_from_project_info({}))
        self.assertIsNone(kp.config_from_project_info(None))
        disabled = kp.default_config().to_dict()
        disabled['enabled'] = False
        self.assertIsNone(kp.config_from_project_info({kp.PROJECT_KEY: disabled}))
        self.assertIsNone(kp.config_from_project_info({kp.PROJECT_KEY: {'names': ['a', 'a']}}))
        self.assertIsNone(kp.config_from_project_info({kp.PROJECT_KEY: 'yes'}))

    def test_config_validation_and_unknown_fields_kept(self):
        with self.assertRaises(ValueError):
            kp.KeypointConfig(names=('head', 'thorax'), edges=(('head', 'wing'),))
        with self.assertRaises(ValueError):
            kp.KeypointConfig(names=('head', 'bad name!'))
        config = kp.KeypointConfig.from_dict({'names': ['Head', 'Left Antenna'], 'future': 1,
                                              'edges': [['head', 'left_antenna']]})
        self.assertEqual(config.names, ('head', 'left_antenna'))
        self.assertIsNone(config.marker_keypoint)  # no thorax defined
        self.assertEqual(config.to_dict()['future'], 1)

    def test_parse_names_and_edges(self):
        self.assertEqual(kp.parse_names('head, thorax\nabdomen tip'), ('head', 'thorax', 'abdomen_tip'))
        self.assertEqual(kp.parse_edges('head-thorax; thorax->abdomen_tip'),
                         (('head', 'thorax'), ('thorax', 'abdomen_tip')))
        self.assertEqual(kp.format_edges((('a', 'b'),)), 'a-b')
        with self.assertRaises(ValueError):
            kp.parse_edges('head thorax')

    def test_points_are_normalized_and_invalid_ones_dropped(self):
        meta = {'keypoints': {'head': [1, 2, 2], 'thorax': {'x': 3, 'y': 4, 'v': 1},
                              'abdomen_tip': [5, 6, 0], 'junk': 'x', 'nan': [float('nan'), 1, 2]}}
        self.assertEqual(kp.get_keypoints(meta), {'head': [1.0, 2.0, 2], 'thorax': [3.0, 4.0, 1]})
        kp.set_keypoints(meta, {})
        self.assertNotIn('keypoints', meta)

    def test_next_unlabelled_wraps_and_merge_prefers_target(self):
        names = ('head', 'thorax', 'abdomen_tip')
        self.assertEqual(kp.next_unlabelled({}, names), 'head')
        self.assertEqual(kp.next_unlabelled({'head': [0, 0, 2]}, names, after='head'), 'thorax')
        self.assertEqual(kp.next_unlabelled({'thorax': [0, 0, 2]}, names, after='abdomen_tip'), 'head')
        self.assertIsNone(kp.next_unlabelled({n: [0, 0, 2] for n in names}, names))
        self.assertEqual(kp.next_unlabelled({'head': [0, 0, 2]}, names, after='head', skip={'thorax'}),
                         'abdomen_tip')
        self.assertIsNone(kp.next_unlabelled({'head': [0, 0, 2]}, names, skip={'thorax', 'abdomen_tip'}))
        merged = kp.merge_keypoints({'head': [1, 1, 2]}, {'head': [9, 9, 2], 'thorax': [2, 2, 1]})
        self.assertEqual(merged, {'head': [1, 1, 2], 'thorax': [2, 2, 1]})

    def test_point_colours_mark_sides_and_avoid_grey(self):
        import colorsys
        from gui.keypoint_layer import keypoint_color
        names = ('head', 'thorax', 'left_antenna_tip', 'right_antenna_tip', 'left_front_leg_tip',
                 'right_front_leg_tip', 'left_forewing_tip', 'right_forewing_tip', 'sting', 'mandible')
        colors = {n: keypoint_color(n, i) for i, n in enumerate(names)}
        self.assertEqual({colors[n] for n in names if n.startswith('left_')}, {colors['left_antenna_tip']})
        self.assertEqual({colors[n] for n in names if n.startswith('right_')}, {colors['right_antenna_tip']})
        self.assertNotEqual(colors['left_front_leg_tip'], colors['right_front_leg_tip'])
        for c in colors.values():
            self.assertGreaterEqual(colorsys.rgb_to_hsv(*(v / 255 for v in c))[1], 0.45, c)

    def test_coco_keypoints_and_marker_center(self):
        flat, n = kp.coco_keypoints({'head': [1.234, 2, 2], 'abdomen_tip': [5, 6, 1]},
                                    ('head', 'thorax', 'abdomen_tip'))
        self.assertEqual(flat, [1.23, 2.0, 2, 0, 0, 0, 5.0, 6.0, 1])
        self.assertEqual(n, 2)
        self.assertEqual(kp.marker_center({'marker': {'center': (10, 20.5)}}), (10.0, 20.5))
        self.assertIsNone(kp.marker_center({'marker': {'center': None}}))
        self.assertIsNone(kp.marker_center({}))

    def test_nearest_keypoint(self):
        found = kp.nearest_keypoint({1: {'head': [10, 10, 2]}, 2: {'head': [13, 10, 2]}}, 12.6, 10, 5)
        self.assertEqual(found[:2], (2, 'head'))
        self.assertIsNone(kp.nearest_keypoint({1: {'head': [10, 10, 2]}}, 30, 30, 5))


class KeypointCanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_canvas(self):
        from gui.canvas import ImageCanvas
        canvas = ImageCanvas()
        canvas.resize(400, 300)
        canvas.load_image(np.zeros((200, 300, 3), dtype=np.uint8))
        bee1 = np.zeros((200, 300), dtype=np.uint8)
        bee1[20:80, 20:120] = 1
        bee2 = np.zeros((200, 300), dtype=np.uint8)
        bee2[120:180, 150:280] = 1
        canvas.set_annotations([
            {'mask': bee1, 'mask_id': 1, 'category': 'bee',
             'marker': {'type': 'aruco', 'id': 7, 'center': (60.0, 50.0)}},
            {'mask': bee2, 'mask_id': 2, 'category': 'bee',
             'keypoints': {'head': [160, 130, 2]}},
        ])
        canvas.resetTransform()  # 1 scene px = 1 view px, so clicks map exactly
        canvas.centerOn(150, 100)
        self.app.processEvents()
        return canvas

    def click(self, canvas, x, y, button=Qt.MouseButton.LeftButton):
        pos = canvas.mapFromScene(QPointF(x, y))
        QTest.mouseClick(canvas.viewport(), button, pos=pos, delay=5)
        self.app.processEvents()

    def test_layer_is_inert_without_config(self):
        canvas = self.make_canvas()
        canvas.set_tool('keypoint')
        self.assertFalse(canvas.keypoint_layer.enabled)
        self.assertEqual(canvas.keypoint_layer.items, [])
        self.click(canvas, 50, 50)
        self.assertNotIn('keypoints', canvas.annotation_metadata[1])
        # Existing keypoints still pass through get_annotations unchanged.
        anns = {a['mask_id']: a for a in canvas.get_annotations()}
        self.assertEqual(anns[2]['keypoints'], {'head': [160, 130, 2]})

    def test_click_sequence_places_points_in_order_and_undo(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(BODY)
        canvas.set_tool('keypoint')
        changes = []
        canvas.annotation_changed.connect(lambda: changes.append(1))

        self.click(canvas, 30, 40)    # on bee 1: starts it and places head
        self.assertEqual(layer.target_id, 1)
        self.click(canvas, 150, 150)  # target incomplete: thorax for bee 1 even over bee 2
        self.click(canvas, 110, 60)
        points = layer.keypoints_for(1)
        self.assertEqual(sorted(points), ['abdomen_tip', 'head', 'thorax'])
        self.assertAlmostEqual(points['head'][0], 30, delta=1)
        self.assertAlmostEqual(points['thorax'][1], 150, delta=1)
        self.assertIsNone(layer.active_name)
        self.assertEqual(len(changes), 3)

        self.click(canvas, 200, 150)  # bee 1 complete: a click on bee 2 starts bee 2
        self.assertEqual(layer.target_id, 2)
        self.assertEqual(sorted(layer.keypoints_for(2)), ['head', 'thorax'])  # head kept, thorax placed

        self.assertTrue(layer.undo())
        self.assertEqual(sorted(layer.keypoints_for(2)), ['head'])
        self.assertTrue(layer.redo())
        self.assertEqual(sorted(layer.keypoints_for(2)), ['head', 'thorax'])

        saved = {a['mask_id']: a for a in canvas.get_annotations()}
        self.assertEqual(sorted(saved[1]['keypoints']), ['abdomen_tip', 'head', 'thorax'])
        self.assertGreater(len(layer.items), 0)

    def test_shift_click_places_hidden_and_toggles_existing_points(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(BODY)
        canvas.set_tool('keypoint')
        shift = Qt.KeyboardModifier.ShiftModifier
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, shift,
                         canvas.mapFromScene(QPointF(30, 40)), 5)
        self.app.processEvents()
        self.assertEqual(layer.keypoints_for(1)['head'][2], kp.OCCLUDED)
        self.assertFalse(layer.place_occluded)  # no lasting mode
        self.click(canvas, 60, 50)
        self.assertEqual(layer.keypoints_for(1)['thorax'][2], kp.VISIBLE)
        # Shift+click on an existing point switches it, without moving it.
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, shift,
                         canvas.mapFromScene(QPointF(60, 50)), 5)
        self.app.processEvents()
        thorax = layer.keypoints_for(1)['thorax']
        self.assertEqual(thorax[2], kp.OCCLUDED)
        self.assertAlmostEqual(thorax[0], 60, delta=1)
        self.assertNotIn('abdomen_tip', layer.keypoints_for(1))

    def right_click(self, canvas, x, y, choose=None, modifier=Qt.KeyboardModifier.NoModifier):
        """Right-click at (x, y); returns each opened menu as (entry texts, entry under the cursor).

        ``choose`` picks the entry whose text starts with it, as a click on it would.
        """
        from unittest.mock import patch
        menus = []
        def opened(menu, pos, at=None):
            entries = [a for a in menu.actions() if a.text()]
            menus.append(([a.text() for a in entries], at.text() if at else None))
            if choose is not None:
                next(a for a in entries if a.text().startswith(choose)).trigger()
        with patch('gui.keypoint_layer.QMenu.exec', opened):
            QTest.mouseClick(canvas.viewport(), Qt.MouseButton.RightButton, modifier,
                             canvas.mapFromScene(QPointF(x, y)), 5)
            self.app.processEvents()
        return menus

    def test_right_click_lists_keypoints_to_place_next(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip', 'left_antenna_tip', 'right_antenna_tip')))
        canvas.set_tool('keypoint')
        self.assertEqual(self.right_click(canvas, 250, 20),  # no bee here, none chosen yet
                         [(['Click a bee to start its keypoints'], None)])
        (entries, under_cursor), = self.right_click(canvas, 30, 40)  # on bee 1: starts it
        self.assertEqual(layer.target_id, 1)
        self.assertEqual(under_cursor, 'Skip head')  # skipping is right-click, click, no travel
        self.assertEqual(entries, ['Bee 1: place next', 'Skip head', 'head', 'thorax', 'abdomen tip',
                                   'left antenna tip', 'right antenna tip', 'Finish Bee 1',
                                   'Clear All Keypoints of Bee 1'])
        self.assertEqual(layer.active_name, 'head')  # closing the list changes nothing
        self.assertEqual(layer.skipped, set())

        self.right_click(canvas, 250, 20, choose='left antenna tip')  # anywhere: still bee 1's list
        self.assertEqual(layer.active_name, 'left_antenna_tip')
        self.assertEqual(layer.skipped, set())  # choosing a later point skips nothing
        self.click(canvas, 40, 30)
        self.assertEqual(layer.active_name, 'right_antenna_tip')  # carries on from there
        (entries, _), = self.right_click(canvas, 200, 150, choose='thorax')  # over bee 2: offers it too
        self.assertIn('left antenna tip  \u2713', entries)
        self.assertEqual(entries[-2:], ['Label Bee 2', 'Clear All Keypoints of Bee 2'])
        self.click(canvas, 60, 50)
        self.assertEqual(sorted(layer.keypoints_for(1)), ['left_antenna_tip', 'thorax'])
        self.assertEqual(sorted(layer.keypoints_for(2)), ['head'])  # bee 2 only has the head it started with

        # A placed point can be chosen again; the next click moves it.
        self.right_click(canvas, 250, 20, choose='thorax')
        self.click(canvas, 80, 56)  # away from the old spot (a click on a point drags it instead)
        self.assertAlmostEqual(layer.keypoints_for(1)['thorax'][0], 80, delta=1)
        self.right_click(canvas, 250, 20, choose='Finish Bee 1')
        self.assertEqual(layer.target_id, 0)

    def test_skip_from_the_list_finishes_the_bee_and_skipped_points_can_be_chosen(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip', 'left_antenna_tip', 'right_antenna_tip')))
        canvas.set_tool('keypoint')
        self.right_click(canvas, 30, 40, choose='Skip')  # starts bee 1, skips its head
        self.assertEqual((layer.target_id, layer.active_name), (1, 'thorax'))
        self.click(canvas, 60, 50)
        self.right_click(canvas, 250, 20, choose='Skip')  # off any bee: still bee 1's
        self.assertEqual(layer.active_name, 'left_antenna_tip')
        self.click(canvas, 40, 30)
        (entries, _), = self.right_click(canvas, 200, 150, choose='Skip')  # over bee 2: still bee 1's
        self.assertIn('abdomen tip  (skipped)', entries)
        # Skipped points don't come back round, so the bee is done without Esc.
        self.assertIsNone(layer.active_name)
        self.assertEqual(layer.target_id, 1)
        self.assertEqual(sorted(layer.keypoints_for(1)), ['left_antenna_tip', 'thorax'])
        self.assertEqual(layer.skipped, {'head', 'abdomen_tip', 'right_antenna_tip'})
        (entries, under_cursor), = self.right_click(canvas, 250, 20, choose='abdomen tip')
        self.assertIsNone(under_cursor)  # nothing left to skip
        self.assertNotIn('Skip', ' '.join(entries))
        self.assertEqual(layer.active_name, 'abdomen_tip')  # a skipped point, picked after all
        self.assertEqual(layer.skipped, {'head', 'right_antenna_tip'})
        self.click(canvas, 110, 60)
        self.assertIsNone(layer.active_name)
        self.click(canvas, 200, 150)  # so the next click starts bee 2 (head already placed)
        self.assertEqual(layer.target_id, 2)
        self.assertEqual(sorted(layer.keypoints_for(2)), ['head', 'thorax'])
        self.assertEqual(layer.skipped, set())
        # Coming back to bee 1 offers its skipped points again.
        layer.set_target(1)
        self.assertEqual(layer.active_name, 'head')

    def test_point_menu_and_keys_skip_and_undo_a_skip(self):
        from gui.keypoint_toolbar import KeypointToolbar
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(BODY)
        toolbar = KeypointToolbar(layer)
        canvas.set_tool('keypoint')
        self.click(canvas, 30, 40)
        (entries, under_cursor), = self.right_click(canvas, 30, 40)  # on the head point: its own menu
        self.assertIsNone(under_cursor)
        self.assertTrue(any(t.startswith('Delete head') for t in entries))
        self.assertFalse(any(t.startswith('Skip') for t in entries))
        self.assertEqual(layer.active_name, 'thorax')

        self.right_click(canvas, 60, 50, choose='Skip thorax')
        self.assertEqual(layer.active_name, 'abdomen_tip')
        self.assertIn('thorax skipped', toolbar.status_label.text())
        backspace = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
        canvas.keyPressEvent(backspace)  # undoes the skip, keeps the head
        self.assertEqual(layer.active_name, 'thorax')
        self.assertEqual(sorted(layer.keypoints_for(1)), ['head'])
        self.assertNotIn('skipped', toolbar.status_label.text())

        n_key = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_N, Qt.KeyboardModifier.NoModifier)
        canvas.keyPressEvent(n_key)  # N skips without the list
        self.assertEqual(layer.active_name, 'abdomen_tip')
        self.click(canvas, 110, 60)
        self.assertIsNone(layer.active_name)
        self.assertIn('bee done', toolbar.status_label.text())
        canvas.keyPressEvent(backspace)  # after a placement, Backspace removes that point
        self.assertEqual(sorted(layer.keypoints_for(1)), ['head'])

    def test_keypoints_show_and_hide_independently_of_masks(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(BODY)
        canvas.set_tool('keypoint')
        self.click(canvas, 30, 40)
        shown = lambda: bool(layer.items) and layer.hit(QPointF(30, 40)) == (1, 'head')
        self.assertTrue(shown())

        canvas.set_annotation_overlay_visibility(False, False)  # masks and boxes off
        self.assertTrue(shown())                                 # keypoints stay
        self.click(canvas, 60, 50)                               # and bees can still be labelled
        self.assertEqual(sorted(layer.keypoints_for(1)), ['head', 'thorax'])
        canvas.set_annotation_overlay_visibility(True, False)
        seen = []
        layer.visibility_changed.connect(seen.append)
        layer.set_visible(False)                                 # keypoints off, masks stay
        self.assertEqual((shown(), canvas.show_segmentations, seen), (False, True, [False]))
        self.click(canvas, 110, 60)                              # placing a point shows them again
        self.assertEqual((shown(), seen), (True, [False, True]))

        # Space shows the bare frame and puts back exactly what was showing.
        canvas.toggle_annotation_overlays()
        self.assertEqual((shown(), canvas.show_segmentations, layer.visible), (False, False, True))
        canvas.toggle_annotation_overlays()
        self.assertEqual((shown(), canvas.show_segmentations), (True, True))
        canvas.set_annotation_overlay_visibility(False, False)   # keypoints only, e.g. to see the legs
        canvas.toggle_annotation_overlays()
        self.assertFalse(shown())
        canvas.toggle_annotation_overlays()
        self.assertEqual((shown(), canvas.show_segmentations, canvas.show_bboxes), (True, False, False))
        canvas.toggle_annotation_overlays()
        canvas.set_show_segmentations(True)                      # turning masks on ends the peek
        self.assertTrue(shown())

    def test_drag_moves_point_and_is_one_undo_step(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.default_config())
        canvas.set_tool('keypoint')
        start = canvas.mapFromScene(QPointF(160, 130))
        end = canvas.mapFromScene(QPointF(170, 140))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(canvas.viewport(), QPoint((start.x() + end.x()) // 2, (start.y() + end.y()) // 2))
        QTest.mouseMove(canvas.viewport(), end)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
        self.app.processEvents()
        head = layer.keypoints_for(2)['head']
        self.assertAlmostEqual(head[0], 170, delta=1)
        self.assertAlmostEqual(head[1], 140, delta=1)
        self.assertEqual(len(layer.undo_stack), 1)
        layer.undo()
        self.assertEqual(layer.keypoints_for(2)['head'][:2], [160.0, 130.0])

    def test_marker_fill_keys_visibility_and_hidden_mode(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.default_config())
        self.assertEqual(layer.count_marker_candidates(), 1)
        self.assertEqual(layer.fill_from_markers(), 1)
        self.assertEqual(layer.keypoints_for(1)['thorax'], [60.0, 50.0, 2])
        self.assertEqual(layer.fill_from_markers(), 0)  # only missing points

        canvas.set_tool('keypoint')
        layer.set_target(1)
        self.assertEqual(layer.active_name, 'head')
        layer.set_place_occluded(True)
        self.click(canvas, 25, 30)
        self.assertEqual(layer.keypoints_for(1)['head'][2], kp.OCCLUDED)
        layer.toggle_visibility(1, 'head')
        self.assertEqual(layer.keypoints_for(1)['head'][2], kp.VISIBLE)

        backspace = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
        canvas.keyPressEvent(backspace)  # removes the last placed point (head)
        self.assertNotIn('head', layer.keypoints_for(1))
        escape = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        canvas.keyPressEvent(escape)
        self.assertEqual(layer.target_id, 0)

    def test_hidden_bee_and_space_toggle_hide_keypoints(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.default_config())
        self.assertEqual(len(layer.items), 1)  # bee 2's head
        canvas.set_instance_visible(2, 'bee', False)
        self.assertEqual(len(layer.items), 0)
        canvas.set_instance_visible(2, 'bee', True)
        self.assertEqual(len(layer.items), 1)
        canvas.toggle_annotation_overlays()
        self.assertEqual(len(layer.items), 0)
        canvas.toggle_annotation_overlays()
        self.assertEqual(len(layer.items), 1)
        layer.set_visible(False)
        self.assertEqual(len(layer.items), 0)

    def test_id_merge_keeps_target_points_and_fills_missing(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.default_config())
        layer.place(1, 'head', 30, 30)
        layer.place(1, 'thorax', 60, 50)
        self.assertTrue(canvas.reassign_instance_id(1, 2))
        merged = layer.keypoints_for(2)
        self.assertEqual(merged['head'], [160.0, 130.0, 2])  # bee 2 kept its own head
        self.assertEqual(merged['thorax'], [60.0, 50.0, 2])  # filled from bee 1

    def test_split_does_not_copy_keypoints_to_new_instance(self):
        canvas = self.make_canvas()
        meta = canvas._metadata_for_split_instance(2, 9, 'bee', np.ones((200, 300), bool))
        self.assertNotIn('keypoints', meta)

    def test_frame_change_resets_target_and_history(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        layer.set_config(kp.default_config())
        layer.set_target(1)
        layer.place(1, 'head', 30, 30)
        canvas.set_annotations([])
        self.assertEqual(layer.target_id, 0)
        self.assertEqual(layer.undo_stack, [])
        self.assertEqual(layer.items, [])


    def test_earlier_point_names_show_and_save_under_the_current_name(self):
        canvas = self.make_canvas()
        layer = canvas.keypoint_layer
        canvas.annotation_metadata[1]['keypoints'] = {'left_front_leg_tip': [30.0, 40.0, 2]}
        layer.set_config(kp.default_config())
        self.assertEqual(layer.keypoints_for(1), {'left_front_tarsus_tip': [30.0, 40.0, 2]})
        self.assertEqual(layer.labelled_instance_count(), 2)  # this bee, and bee 2 with its head
        layer._store({1: kp.with_point(layer.keypoints_for(1), 'head', 32, 38)})  # any edit of the bee
        self.assertEqual(sorted(canvas.annotation_metadata[1]['keypoints']), ['head', 'left_front_tarsus_tip'])


def keypoint_block(top, bottom, left, right, shape=(120, 160)):
    mask = np.zeros(shape, np.uint8)
    mask[top:bottom, left:right] = 255
    return mask


class KeypointRedrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def canvas(self):
        from gui.canvas import ImageCanvas
        canvas = ImageCanvas()
        canvas.resize(400, 300)
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((120, 160, 3), np.uint8))
        canvas.set_annotations([
            dict(mask_id=1, category='bee', mask=keypoint_block(10, 40, 10, 50),
                 keypoints={'head': [15, 15, 2], 'thorax': [25, 25, 2], 'abdomen_tip': [40, 35, 1]}),
            dict(mask_id=2, category='bee', mask=keypoint_block(60, 100, 60, 120),
                 keypoints={'head': [70, 70, 2], 'thorax': [90, 80, 2]}),
            dict(mask_id=3, category='bee', mask=keypoint_block(100, 115, 5, 30)),
        ])
        canvas.keypoint_layer.set_config(BODY)
        return canvas

    def items(self, layer, instance_id):
        return list(layer._drawn[instance_id][1])

    def test_only_the_instance_whose_keypoints_changed_gets_new_items(self):
        canvas = self.canvas()
        layer = canvas.keypoint_layer
        # A bee's lines are one item; each of its points is another.
        self.assertEqual({i: len(self.items(layer, i)) for i in layer._drawn}, {1: 4, 2: 3})
        self.assertEqual(len(layer.items), 7)
        one, two = self.items(layer, 1), self.items(layer, 2)
        layer.redraw()
        canvas.rebuild_visualizations()
        self.assertEqual((self.items(layer, 1), self.items(layer, 2)), (one, two))
        layer.place(2, 'abdomen_tip', 110, 95)
        self.assertEqual(self.items(layer, 1), one)
        self.assertEqual(len(self.items(layer, 2)), 4)
        self.assertTrue(all(item.scene() is None for item in two))  # the old ones left the scene
        self.assertEqual(len(layer.items), 8)
        # Becoming the current bee changes how a bee is drawn; the other stays.
        two = self.items(layer, 2)
        layer.set_target(1, select=False)
        self.assertNotEqual(self.items(layer, 1), one)
        self.assertEqual(self.items(layer, 2), two)

    def test_dragging_a_keypoint_reads_and_redraws_only_that_bee(self):
        canvas = self.canvas()
        canvas.show()
        self.app.processEvents()  # the first fit-to-window happens here
        canvas.resetTransform()   # 1 scene px = 1 view px, so positions map exactly
        canvas.centerOn(80, 60)
        self.app.processEvents()
        layer = canvas.keypoint_layer
        canvas.set_tool('keypoint')
        one = self.items(layer, 1)
        start, end = canvas.mapFromScene(QPointF(70, 70)), canvas.mapFromScene(QPointF(84, 76))
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
        with patch.object(layer, '_visible_instances', side_effect=AssertionError('read every bee')):
            for step in range(1, 8):
                at = QPoint(start.x() + 2 * step, start.y() + step)
                QTest.mouseMove(canvas.viewport(), at)
                self.assertEqual(self.items(layer, 1), one)
                self.assertEqual(self.items(layer, 2)[1].pos(), canvas.mapToScene(at))  # head's marker
            QTest.mouseMove(canvas.viewport(), end)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
        moved = canvas.mapToScene(end)
        self.assertEqual(layer.keypoints_for(2)['head'][:2], [moved.x(), moved.y()])
        self.assertNotEqual(layer.keypoints_for(2)['head'][:2], [70.0, 70.0])
        self.assertEqual(self.items(layer, 1), one)
        self.assertEqual(len(layer.items), 7)
        self.assertEqual(len(layer.undo_stack), 1)

    def test_editing_a_mask_leaves_every_keypoint_item_alone(self):
        canvas = self.canvas()
        layer = canvas.keypoint_layer
        before = list(layer.items)
        canvas.start_editing_instance(3, category='bee')
        canvas.commit_editing()
        canvas.start_editing_instance(1, category='bee')
        canvas.editing_mask[10:40, 50:60] = 255
        canvas.commit_editing()
        self.assertEqual(layer.items, before)
        canvas.delete_instance(2, category='bee')
        self.assertEqual(set(layer._drawn), {1})
        self.assertEqual(len(layer.items), 4)

    def test_hidden_keypoints_keep_their_items_and_come_back_as_they_were(self):
        canvas = self.canvas()
        layer = canvas.keypoint_layer
        before = list(layer.items)
        canvas.toggle_annotation_overlays()  # Space
        self.assertEqual(layer.items, [])
        self.assertTrue(all(item.scene() is canvas.scene and not item.isVisible() for item in before))
        canvas.annotation_metadata[2]['keypoints']['head'] = [72, 71, 2]  # changed while hidden
        canvas.toggle_annotation_overlays()
        self.assertEqual(self.items(layer, 1), before[:4])
        self.assertTrue(all(item.isVisible() for item in layer.items))
        self.assertNotEqual(self.items(layer, 2), before[4:])
        self.assertEqual(self.items(layer, 2)[1].pos(), QPointF(72, 71))
        layer.set_visible(False)
        self.assertEqual(layer.items, [])
        layer.set_visible(True)
        self.assertEqual(len(layer.items), 7)
        layer.set_config(None)
        self.assertEqual((layer.items, layer._drawn), ([], {}))
        self.assertTrue(all(item.scene() is None for item in before[:4]))

    def test_a_new_frame_makes_the_items_again(self):
        canvas = self.canvas()
        layer = canvas.keypoint_layer
        annotations = canvas.get_annotations()
        canvas.load_image(np.zeros((120, 160, 3), np.uint8))  # clears the scene, deleting the items
        canvas.set_annotations(annotations)
        self.assertEqual(len(layer.items), 7)
        self.assertTrue(all(item.scene() is canvas.scene for item in layer.items))


class KeypointToolbarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_toolbar_follows_layer_state(self):
        from gui.canvas import ImageCanvas
        from gui.keypoint_toolbar import KeypointToolbar
        canvas = ImageCanvas()
        toolbar = KeypointToolbar(canvas.keypoint_layer)
        self.assertFalse(toolbar.place_btn.isEnabled())
        self.assertIn('off', toolbar.status_label.text())
        canvas.keypoint_layer.set_config(kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip', 'sting')))
        self.assertTrue(toolbar.place_btn.isEnabled())
        self.assertEqual(toolbar.next_combo.count(), 4)
        emitted = []
        toolbar.tool_changed.connect(emitted.append)
        toolbar.place_btn.click()
        self.assertEqual(emitted, ['keypoint'])


class KeypointSettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_defaults_restore_and_layout_does_not_overlap(self):
        from PyQt6.QtGui import QFont
        from PyQt6.QtWidgets import QLabel
        from gui.keypoint_settings_dialog import KeypointSettingsDialog
        original = self.app.font()
        self.addCleanup(self.app.setFont, original)
        for size in (9, 14):
            self.app.setFont(QFont(original.family(), size))
            dialog = KeypointSettingsDialog(BODY, enabled=True)
            self.addCleanup(dialog.close)
            dialog.show()
            self.app.processEvents()
            # Word-wrapped labels make Qt size the window too short; keep text on explicit lines.
            self.assertFalse(any(label.wordWrap() for label in dialog.findChildren(QLabel)))
            names = dialog.names_edit.geometry()
            below = [w for w in dialog.findChildren(QLabel) if w.text().startswith('One per line')][0]
            self.assertLessEqual(names.bottom(), below.geometry().top())
            self.assertGreaterEqual(names.height(), dialog.names_edit.minimumHeight())
        dialog.restore_defaults()
        dialog._accept()
        config, enabled = dialog.result_config()
        self.assertEqual(config.names, kp.DEFAULT_KEYPOINT_NAMES)
        self.assertEqual(config.marker_keypoint, 'thorax')
        self.assertTrue(enabled)


class KeypointProjectTests(unittest.TestCase):
    """Settings in project.json, edit tracking, and COCO export on disposable projects."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        import tempfile
        import cv2
        from core.annotation import AnnotationManager
        from core.contributors import new_session
        from core.project_manager import ProjectManager
        from core.project_sync import _write_json
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'project'
        ProjectManager().create_project(self.project, 'Keypoints', hive_annotation_scope='frame')
        frames = self.project / 'frames/video'
        frames.mkdir(parents=True, exist_ok=True)
        for index in (2, 5):
            cv2.imwrite(str(frames / f'frame_{index:06d}.jpg'), np.full((64, 96, 3), index, np.uint8))
        _write_json(frames / 'video_metadata.json', {'selected_frames': [2, 5], 'split': 'train',
                                                    'total_frames': 10})
        # The frame list reads a video's split from its input file location.
        (self.project / 'input_data/train').mkdir(parents=True, exist_ok=True)
        (self.project / 'input_data/train/video.mp4').touch()
        self.manager = AnnotationManager()
        self.actor = new_session('Annotator')

    def bee(self, keypoints=None):
        from scripts.test_project_import import mask_annotation
        ann = mask_annotation(8, 'bee')
        if keypoints is not None:
            ann['keypoints'] = keypoints
        return ann

    def test_settings_round_trip_off_keeps_names_and_policy_save_keeps_settings(self):
        from core.annotation_policy import category_policies, save_policy
        from core.annotation_scope import read_project_info
        self.assertIsNone(kp.read_project_config(self.project))
        config = kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip', 'sting'),
                                   edges=(('head', 'thorax'), ('thorax', 'abdomen_tip')))
        kp.save_project_config(self.project, config, enabled=True)
        self.assertEqual(kp.read_project_config(self.project).names[-1], 'sting')
        # The annotation policy editor rewrites project.json; keypoint settings must survive.
        info = read_project_info(self.project)
        save_policy(self.project, category_policies(info))
        self.assertEqual(kp.read_project_config(self.project), config)
        kp.save_project_config(self.project, config, enabled=False)
        self.assertIsNone(kp.read_project_config(self.project))
        self.assertEqual(kp.stored_project_config(read_project_info(self.project)).names, config.names)

    def test_keypoints_survive_save_and_load(self):
        points = {'head': [20.5, 12.0, 2], 'abdomen_tip': [30.0, 40.0, 1]}
        self.manager.save_frame_annotations(self.project, 'video', 2, [self.bee(points)], contributor=None)
        loaded = self.manager.load_frame_annotations(self.project, 'video', 2)
        bee = next(a for a in loaded if a.get('category', 'bee') == 'bee')
        self.assertEqual(kp.get_keypoints(bee), points)

    def test_keypoints_and_masks_are_finished_separately(self):
        from core.annotation_work import local_index, mark_finished, summarize, task_label
        def state(task):
            entry = local_index(self.project, task=task)['videos']['video']
            return summarize(entry, task, [2])['state']
        save = lambda *bees: self.manager.save_frame_annotations(self.project, 'video', 2, list(bees), contributor=None)
        save(self.bee())
        with self.assertRaisesRegex(ValueError, 'Turn on keypoints'):  # off for this project so far
            mark_finished(self.project, 'video', 2, 'keypoints', self.actor)
        self.assertEqual(state('keypoints'), 'not_scanned')
        kp.save_project_config(self.project, BODY)
        mark_finished(self.project, 'video', 2, 'bee', self.actor)
        self.assertEqual((state('bee'), state('keypoints'), state('bee_keypoints')),
                         ('finished', 'not_started', 'not_checked'))  # together: masks done, keypoints not

        save(self.bee({'head': [20, 12, 2]}))  # keypoint work does not disturb the finished mask
        self.assertEqual((state('bee'), state('keypoints')), ('finished', 'not_checked'))
        mark_finished(self.project, 'video', 2, 'keypoints', self.actor)
        self.assertEqual((state('bee'), state('keypoints'), state('bee_keypoints')),
                         ('finished', 'finished', 'finished'))
        save(self.bee({'head': [21, 12, 2]}))  # moving a point reopens keypoints only
        self.assertEqual((state('bee'), state('keypoints'), state('bee_keypoints')),
                         ('finished', 'changed', 'changed'))
        mark_finished(self.project, 'video', 2, 'bee_keypoints', self.actor)  # one mark for both kinds
        self.assertEqual((state('bee'), state('keypoints')), ('finished', 'finished'))

        other = self.bee()
        other['mask_id'] = other['instance_id'] = 9
        other['mask'] = np.roll(other['mask'], 20, axis=1)
        save(self.bee({'head': [21, 12, 2]}), other)  # a new bee has no keypoints yet
        self.assertEqual((state('bee'), state('keypoints')), ('changed', 'changed'))

        # "No keypoints visible on any bee" can be recorded, and stays recorded.
        mark_finished(self.project, 'video', 2, 'keypoints', self.actor, complete=False)
        save(self.bee(), other)
        self.assertEqual(state('keypoints'), 'not_started')
        mark_finished(self.project, 'video', 2, 'keypoints', self.actor)
        self.assertEqual(state('keypoints'), 'finished')
        # Changing the keypoint list means finished keypoint work needs another look.
        kp.save_project_config(self.project, kp.default_config())
        self.assertEqual(state('keypoints'), 'changed')
        self.assertEqual(task_label('bee_hive_keypoints'), 'Bees + Hive (nest) + keypoints')

    def test_mask_marks_made_before_keypoints_had_their_own_stay_finished(self):
        from core.annotation_policy import category_policies
        from core.annotation_scope import read_project_info
        from core.annotation_work import _hash, _mask_evidence, Sources, local_index, mark_finished, summarize
        from core.project_sync import _read_json, _write_json
        self.manager.save_frame_annotations(self.project, 'video', 2, [self.bee({'head': [20, 12, 2]})],
                                            contributor=None)
        mark_finished(self.project, 'video', 2, 'bee', self.actor)
        # Rewrite the mark the way earlier versions made it: keypoints folded into the mask signature.
        name = 'annotations/json/video/frame_000002.json'
        files = {n: None for n in (name, 'annotations/png/video/frame_000002.png')}
        geometry, earlier = _mask_evidence(Sources(files, lambda n: self.project / n), name, 'bee')
        self.assertIsNotNone(earlier)
        record = self.project / 'annotations/work/video/frame_000002.json'
        data = _read_json(record)
        policy = category_policies(read_project_info(self.project))['bee']
        self.assertEqual(data['categories']['bee']['signature'], _hash([policy, geometry]))
        data['categories']['bee']['signature'] = _hash([policy, earlier])
        _write_json(record, data)
        state = lambda: summarize(local_index(self.project)['videos']['video'], 'bee', [2])['state']
        self.assertEqual(state(), 'finished')
        self.manager.save_frame_annotations(self.project, 'video', 2, [self.bee({'head': [25, 12, 2]})],
                                            contributor=None)
        self.assertEqual(state(), 'changed')  # as it would have before; re-marking makes it independent

    def test_provenance_digest_sees_keypoint_edits(self):
        from core.contributors import annotation_digest
        plain = annotation_digest(self.bee())
        self.assertEqual(plain, annotation_digest(self.bee()))
        with_head = annotation_digest(self.bee({'head': [1, 2, 2]}))
        self.assertNotEqual(plain, with_head)
        self.assertNotEqual(with_head, annotation_digest(self.bee({'head': [1, 3, 2]})))

    def test_coco_exports_add_keypoints_only_when_enabled(self):
        from core.project_sync import _read_json
        from training.coco_video_export import export_coco_per_video, export_coco_with_tracking
        points = {'head': [20.5, 12.0, 2], 'abdomen_tip': [30.0, 40.0, 1]}
        for index in (2, 5):
            self.manager.save_frame_annotations(self.project, 'video', index, [self.bee(points)],
                                                contributor=None)
        plain = _read_json(export_coco_per_video(self.project, ['video'], 'train')[0])
        self.assertNotIn('keypoints', plain['info'])
        self.assertTrue(all('keypoints' not in a for a in plain['annotations']))
        self.assertTrue(all('skeleton' not in c for c in plain['categories']))

        kp.save_project_config(self.project, kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip', 'left_antenna_tip', 'right_antenna_tip')), enabled=True)
        for data in (_read_json(export_coco_per_video(self.project, ['video'], 'train')[0]),
                     _read_json(export_coco_with_tracking(self.project, ['video'], 'train'))):
            bee_cat = next(c for c in data['categories'] if c['name'] == 'bee')
            names = ['head', 'thorax', 'abdomen_tip', 'left_antenna_tip', 'right_antenna_tip']
            self.assertEqual(bee_cat['keypoints'], names)
            self.assertEqual(bee_cat['skeleton'], [[1, 2], [2, 3], [1, 4], [1, 5]])
            self.assertEqual(data['info']['keypoints']['names'], names)
            self.assertEqual(data['info']['keypoints']['symmetries'],
                             [['left_antenna_tip', 'right_antenna_tip']])
            bees = [a for a in data['annotations'] if a['category_id'] == bee_cat['id']]
            self.assertEqual(len(bees), 2)
            for ann in bees:
                self.assertEqual(ann['keypoints'],
                                 [20.5, 12.0, 2, 0, 0, 0, 30.0, 40.0, 1, 0, 0, 0, 0, 0, 0])
                self.assertEqual(ann['num_keypoints'], 2)

    def test_main_window_turns_keypoints_on_and_off_per_project(self):
        from unittest.mock import patch
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import QMessageBox
        from gui.main_window import MainWindow
        settings = QSettings(str(self.root / 'settings.ini'), QSettings.Format.IniFormat)
        mock = patch('gui.main_window.QSettings', lambda: settings)
        mock.start()
        self.addCleanup(mock.stop)
        with patch.object(MainWindow, 'load_settings'):
            window = MainWindow()

        def close():
            with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Discard):
                window.close()
            self.app.processEvents()
        self.addCleanup(close)
        window.set_contributor(self.actor)

        def load():
            with patch.object(QMessageBox, 'critical') as errors, \
                    patch.object(window, 'show_annotation_policy'):
                window.load_project(self.project)
                errors.assert_not_called()

        keypoint_button = window.toolbar.keypoint_btn
        load()
        self.assertFalse(window.canvas.keypoint_layer.enabled)
        self.assertFalse(keypoint_button.isVisibleTo(window))
        self.assertFalse(window.keypoint_toolbar.isVisibleTo(window))

        kp.save_project_config(self.project, kp.default_config(), enabled=True)
        load()
        self.assertTrue(window.canvas.keypoint_layer.enabled)
        self.assertTrue(keypoint_button.isVisibleTo(window))
        # The keypoint options appear only while the Keypoints tool is active.
        self.assertFalse(window.keypoint_toolbar.isVisibleTo(window))
        self.assertFalse(window.keypoint_toolbar.place_btn.isVisibleTo(window))

        keypoint_button.click()
        self.assertEqual(window.canvas.current_tool, 'keypoint')
        self.assertTrue(keypoint_button.isChecked())
        self.assertTrue(window.keypoint_toolbar.isVisibleTo(window))
        window.toolbar.pan_btn.click()
        self.assertEqual(window.canvas.current_tool, 'pan')
        self.assertFalse(keypoint_button.isChecked())
        self.assertFalse(window.keypoint_toolbar.isVisibleTo(window))

        # Turning keypoints off while the tool is active returns to Pan.
        keypoint_button.click()
        kp.save_project_config(self.project, kp.default_config(), enabled=False)
        load()
        self.assertFalse(window.canvas.keypoint_layer.enabled)
        self.assertEqual(window.canvas.current_tool, 'pan')
        self.assertFalse(keypoint_button.isVisibleTo(window))
        self.assertFalse(window.keypoint_toolbar.isVisibleTo(window))


if __name__ == "__main__":
    unittest.main()
