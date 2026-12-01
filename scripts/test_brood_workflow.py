"""Synthetic coverage for visible brood labels, training and experimental history."""

import csv
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
import torch
import yaml
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication, QMenu
from ultralytics import YOLO
from ultralytics.engine.results import Results

from core.annotation import AnnotationManager
from core.annotation_scope import split_annotations
from core.brood_inference import BroodVideoWriter, brood_evidence, brood_model_classes, paint_brood_overlay
from core.categories import (BROOD_CATEGORIES, STANDARD_BROOD_CATEGORIES, QUEEN_BROOD_CATEGORIES,
                             CATEGORIES, CATEGORY_COLORS, BROOD_MODEL_LABEL, BROOD_MAP_LABELS,
                             BROOD_UNRESOLVED_LABEL, LEGACY_BROOD_MODEL_CATEGORIES, training_categories,
                             BROOD_ANNOTATION_CATEGORIES, UNCLEAR_BROOD, category_label)
from core.coco_masks import decode_segmentation
from core.instance_tracker import Detection
from core.project_manager import ProjectManager
from core.temporal_brood import TemporalBroodMap
from gui.canvas import ImageCanvas
from gui.toolbar import AnnotationToolbar
from gui.training_dialog import TrainingConfigDialog
from training.coco_video_export import export_coco_per_video
from training.raster_masks import RasterSegmentationTrainer, raster_training_options
from training.yolo_trainer import YOLOTrainingWorker


def stage_masks():
    masks = []
    for i in range(len(BROOD_CATEGORIES)):
        mask = np.zeros((64, 64), np.uint8)
        mask[8:56, 2 + 6 * i:6 + 6 * i] = 1
        mask[22:26, 3 + 6 * i:5 + 6 * i] = 0
        masks.append(mask)
    return masks


def unclear_mask():
    mask = np.zeros((64, 64), np.uint8)
    mask[58:62, 2:12] = 1
    return mask


class BroodAnnotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def annotations(self):
        return [dict(mask_id=i + 2, category=category, mask=mask * 255)
                for i, (category, mask) in enumerate(zip(BROOD_CATEGORIES, stage_masks()))]

    def test_category_ids_and_frame_scope(self):
        self.assertEqual(CATEGORIES[:4], ('bee', 'hive', 'chamber', 'pollen'))
        self.assertEqual(CATEGORIES[4:9], STANDARD_BROOD_CATEGORIES)
        # Queen brood stages keep the IDs they had; eggs and eggs-to-larvae come after nectar.
        self.assertEqual(CATEGORIES[9:], ('queen_brood_middle', 'queen_brood_middle_late', 'queen_brood_late',
                                          'nectar', 'queen_brood_early', 'queen_brood_early_middle',
                                          'brood_unclear'))
        self.assertEqual(QUEEN_BROOD_CATEGORIES, ('queen_brood_early', 'queen_brood_early_middle',
                                                  'queen_brood_middle', 'queen_brood_middle_late',
                                                  'queen_brood_late'))
        self.assertEqual(BROOD_CATEGORIES, CATEGORIES[4:12] + CATEGORIES[13:15])
        self.assertEqual(training_categories('brood'), BROOD_CATEGORIES)
        # Brood follows hive: per frame here, shared across the video where hive is.
        frame, shared = split_annotations(self.annotations(), {'hive_annotation_scope': 'frame'})
        self.assertEqual((len(frame), shared), (10, []))
        frame, shared = split_annotations(self.annotations(), {'hive_annotation_scope': 'video'})
        self.assertEqual((frame, len(shared)), ([], 10))

    def test_canvas_overlap_color_visibility_and_roundtrip(self):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((64, 64, 3), np.uint8))
        hive = dict(mask_id=1, category='hive', mask=np.ones((64, 64), np.uint8) * 255)
        canvas.set_annotations([hive] + self.annotations())
        for i, category in enumerate(BROOD_CATEGORIES, 2):
            canvas.set_annotation_type_visibility(category, True)
            self.assertTrue(canvas.is_annotation_instance_visible(i, category))
            self.assertEqual(canvas.color_for_category(category, i), CATEGORY_COLORS[category])
            canvas.start_editing_instance(i, category=category)
            canvas.set_instance_visible(i, category, False)
            self.assertFalse(canvas._is_editing_mask_visible())
            canvas.set_instance_visible(i, category, True)
            self.assertTrue(canvas._is_editing_mask_visible())
            canvas.commit_editing()
        reloaded = {a['category']: a for a in canvas.get_annotations()}
        for category, mask in zip(BROOD_CATEGORIES, stage_masks()):
            np.testing.assert_array_equal(reloaded[category]['mask'] > 0, mask > 0)
        self.assertEqual(int((reloaded['hive']['mask'] > 0).sum()), 4096)
        canvas.change_instance_category(2, 'brood_late', old_category='brood_early')
        self.assertFalse(np.any(canvas.brood_early_mask == 2))
        self.assertTrue(np.any(canvas.brood_late_mask == 2))
        canvas.delete_instance(2, category='brood_late')
        self.assertFalse(np.any(canvas.brood_late_mask == 2))
        self.assertTrue(np.all(canvas.hive_mask == 1))

    def test_legacy_project_appends_queen_classes_without_renumbering(self):
        ProjectManager().create_project(self.root, 'legacy brood')
        path = self.root / 'annotations/project.json'
        info = json.loads(path.read_text())
        old_classes = list(CATEGORIES[:9]) + ['custom_category']
        info['classes'] = old_classes
        path.write_text(json.dumps(info))
        manager = AnnotationManager()
        manager.load_project(self.root)
        self.assertEqual(manager.class_names, old_classes + list(CATEGORIES[9:]))

    def test_project_with_three_queen_stages_appends_queen_eggs_after_nectar(self):
        ProjectManager().create_project(self.root, 'eight brood stages')
        path = self.root / 'annotations/project.json'
        info = json.loads(path.read_text())
        old_classes = list(CATEGORIES[:13])
        self.assertEqual(old_classes[-1], 'nectar')
        info['classes'] = old_classes
        path.write_text(json.dumps(info))
        manager = AnnotationManager()
        manager.load_project(self.root)
        self.assertEqual(manager.class_names, old_classes + ['queen_brood_early', 'queen_brood_early_middle',
                                                             'brood_unclear'])

    def test_canvas_category_menu_reclassifies_brood_as_queen_without_copying(self):
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((64, 64), np.uint8))
        source = stage_masks()[0] * 255
        canvas.set_annotations([dict(mask_id=22, category='brood_middle', mask=source)])
        canvas.set_tool('brush')
        canvas.start_editing_instance(22, category='brood_middle')
        self.assertTrue(canvas._start_brush_stroke_at(QPointF(4, 40)))
        canvas.draw_on_mask(QPointF(4, 40), QPointF(15, 40))
        canvas._finish_brush_history_step()
        canvas.is_drawing = False
        edited = canvas.editing_mask.copy()
        menu = QMenu()
        self.addCleanup(menu.close)
        canvas._add_change_category_menu(menu, 22, 'brood_middle')
        change = menu.actions()[0].menu()
        queen = next(a.menu() for a in change.actions() if a.text() == 'Queen brood')
        self.assertEqual([a.data() for a in queen.actions()], list(QUEEN_BROOD_CATEGORIES))
        next(a for a in queen.actions() if a.data() == 'queen_brood_middle').trigger()
        annotations = canvas.get_annotations()
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0]['mask_id'], 22)
        self.assertEqual(annotations[0]['category'], 'queen_brood_middle')
        np.testing.assert_array_equal(annotations[0]['mask'], edited)
        canvas.undo()
        self.assertEqual(canvas.editing_instance_category, 'queen_brood_middle')
        np.testing.assert_array_equal(canvas.get_annotations()[0]['mask'], source)
        canvas.redo()
        self.assertEqual(canvas.editing_instance_category, 'queen_brood_middle')
        np.testing.assert_array_equal(canvas.get_annotations()[0]['mask'], edited)

    def test_toolbar_and_training_selection(self):
        toolbar = AnnotationToolbar()
        self.addCleanup(toolbar.close)
        self.assertEqual(set(toolbar.brood_visibility_actions), set(BROOD_ANNOTATION_CATEGORIES))
        self.assertEqual([a.data() for a in toolbar.brood_visibility_button.menu().actions()],
                         [*STANDARD_BROOD_CATEGORIES, UNCLEAR_BROOD])
        self.assertEqual([a.data() for a in toolbar.queen_brood_visibility_button.menu().actions()],
                         list(QUEEN_BROOD_CATEGORIES))
        menus = [a.text() for a in toolbar.new_instance_menu.actions() if a.menu()]
        self.assertEqual(menus, ['Brood', 'Queen brood'])
        created = []
        toolbar.new_instance_requested.connect(created.append)
        toolbar.new_instance_actions['queen_brood_late'].trigger()
        self.assertEqual(created, ['queen_brood_late'])
        self.assertTrue(all(not a.isChecked() for a in toolbar.brood_visibility_actions.values()))
        seen = []
        toolbar.annotation_type_visibility_changed.connect(lambda *args: seen.append(args))
        toolbar.brood_visibility_actions['brood_late'].setChecked(True)
        self.assertEqual(seen, [('brood_late', True)])
        dialog = TrainingConfigDialog()
        self.addCleanup(dialog.close)
        dialog.model_type_combo.setCurrentText(BROOD_MODEL_LABEL)
        self.assertEqual(dialog.get_config()['model_type'], 'brood')
        with patch('gui.training_dialog.QMessageBox.warning') as warning:
            dialog.accept()
            warning.assert_called_once()
        dialog.brood_review_check.setChecked(True)
        self.assertTrue(dialog.get_config()['brood_reviewed'])

    def test_new_instance_from_main_window_and_batch_slot(self):
        from gui.main_window import MainWindow
        from gui.batch_video_inference_dialog import BatchVideoInferenceConfigDialog
        from PyQt6.QtWidgets import QMessageBox
        with patch.object(MainWindow, 'load_settings'):
            window = MainWindow()
        try:
            window.canvas.load_image(np.zeros((64, 64, 3), np.uint8))
            for category in BROOD_ANNOTATION_CATEGORIES:
                window.new_instance(category)
                self.assertEqual(window.canvas.current_annotation_type, category)
                self.assertTrue(window.toolbar.brood_visibility_actions[category].isChecked())
                window.canvas.draw_on_mask(QPointF(8, 8), QPointF(12, 12))
                self.assertEqual(window._live_canvas_annotation_counts()[category], 1)
            with patch.object(BatchVideoInferenceConfigDialog, '_restore_last_settings'):
                dialog = BatchVideoInferenceConfigDialog()
            dialog.brood_model_edit.setText('/tmp/test-brood.pt')
            self.assertTrue(dialog.temporal_hive_window_spin.isEnabled())
            dialog.close()
        finally:
            with patch('gui.main_window.QSettings'), \
                    patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                window.close()
            self.app.processEvents()

    def prepare_dataset(self, unclear_frames=()):
        """Two selected frames with every brood stage; unclear_frames also get Not Clear brood."""
        ProjectManager().create_project(self.root, 'brood test')
        manager = AnnotationManager()
        manager.load_project(self.root)
        frames = self.root / 'frames' / 'video'
        frames.mkdir(parents=True)
        (frames / 'video_metadata.json').write_text(json.dumps({'selected_frames': [0, 1]}))
        for index in range(2):
            cv2.imwrite(str(frames / f'frame_{index:06d}.jpg'), np.full((64, 64, 3), 100, np.uint8))
            unclear = ([dict(mask_id=20, category=UNCLEAR_BROOD, mask=unclear_mask() * 255)]
                       if index in unclear_frames else [])
            manager.save_frame_annotations(self.root, 'video', index, self.annotations() + unclear)
        paths = export_coco_per_video(self.root, ['video'], 'train')
        export_coco_per_video(self.root, ['video'], 'val')
        return paths[0]

    def test_source_export_and_multiclass_conversion(self):
        path = self.prepare_dataset()
        data = json.loads(path.read_text())
        self.assertEqual([c['name'] for c in data['categories']], list(CATEGORIES))
        self.assertEqual([c['id'] for c in data['categories'] if c['name'] == 'queen_brood_early_middle'], [15])
        worker = YOLOTrainingWorker(self.root, {'model_type': 'brood', 'brood_reviewed': True})
        _, dataset_path = worker._prepare_yolo_dataset()
        config = yaml.safe_load(dataset_path.read_text())
        self.assertEqual(config['nc'], 10)
        self.assertEqual(config['names'], dict(enumerate(BROOD_CATEGORIES)))
        self.assertEqual(config['names'][8], 'queen_brood_early')
        record = json.loads(next((self.root / 'yolo_format/labels/train').glob('*.json')).read_text())
        self.assertEqual([i['cls'] for i in record['instances']], list(range(10)))
        for item, mask in zip(record['instances'], stage_masks()):
            np.testing.assert_array_equal(decode_segmentation(item['segmentation'], 64, 64), mask)

    def test_conflicting_stages_rejected_but_hive_overlap_allowed(self):
        path = self.prepare_dataset()
        data = json.loads(path.read_text())
        data['annotations'][1]['segmentation'] = data['annotations'][0]['segmentation']
        path.write_text(json.dumps(data))
        worker = YOLOTrainingWorker(self.root, {})
        with self.assertRaisesRegex(ValueError, 'Conflicting brood stages'):
            worker._coco_to_yolo(path, self.root / 'converted', 'train', 'brood')

    def test_queen_and_standard_brood_overlap_is_rejected(self):
        path = self.prepare_dataset()
        data = json.loads(path.read_text())
        data['annotations'][5]['segmentation'] = data['annotations'][2]['segmentation']
        path.write_text(json.dumps(data))
        worker = YOLOTrainingWorker(self.root, {})
        with self.assertRaisesRegex(ValueError, 'Conflicting brood stages'):
            worker._coco_to_yolo(path, self.root / 'converted', 'train', 'brood')

    def test_training_requires_review_before_touching_dataset(self):
        worker = YOLOTrainingWorker(self.root, {'model_type': 'brood'})
        with self.assertRaisesRegex(ValueError, 'all visible brood'):
            worker._prepare_yolo_dataset()
        self.assertFalse((self.root / 'yolo_format').exists())

    def test_ten_class_training_checkpoint(self):
        self.prepare_dataset()
        worker = YOLOTrainingWorker(self.root, {'model_type': 'brood', 'brood_reviewed': True})
        _, path = worker._prepare_yolo_dataset()
        torch.set_num_threads(2)
        model = YOLO('yolov8n-seg.yaml')
        with patch('ultralytics.engine.model.checks.check_pip_update_available', return_value=False), \
                patch('ultralytics.data.utils.check_font'):
            model.train(trainer=RasterSegmentationTrainer, data=str(path), epochs=1, imgsz=64,
                        batch=2, workers=0, device='cpu', amp=False, pretrained=False,
                        plots=False, project=str(self.root / 'runs'), name='brood', **raster_training_options())
        reloaded = YOLO(str(model.trainer.best))
        self.assertEqual(brood_model_classes(reloaded), {i: i + 1 for i in range(10)})

    def test_not_clear_is_a_brood_label_outside_the_model(self):
        from core.annotation_scope import frame_categories
        from core.annotation_work import task_categories
        from gui.category_menu import add_category_menu_actions
        # Appended after every existing category, so no saved or COCO category ID moves.
        self.assertEqual(CATEGORIES[-1], UNCLEAR_BROOD)
        self.assertEqual(CATEGORIES.index(UNCLEAR_BROOD), 15)
        self.assertEqual(category_label(UNCLEAR_BROOD), 'Brood: Not Clear')
        # Never a brood model class, so model class indices and brood map values are unchanged.
        self.assertNotIn(UNCLEAR_BROOD, BROOD_CATEGORIES)
        self.assertEqual(training_categories('brood'), BROOD_CATEGORIES)
        self.assertNotIn(UNCLEAR_BROOD, BROOD_MAP_LABELS)
        self.assertEqual(BROOD_MODEL_LABEL, f'Brood ({len(BROOD_CATEGORIES)} appearance classes)')
        # Stored like every brood stage (per frame here, shared where hive is), and part of the
        # assigned Brood task.
        self.assertIn(UNCLEAR_BROOD, frame_categories({'hive_annotation_scope': 'frame'}))
        self.assertNotIn(UNCLEAR_BROOD, frame_categories({'hive_annotation_scope': 'video'}))
        self.assertIn(UNCLEAR_BROOD, task_categories('brood'))
        self.assertNotIn(UNCLEAR_BROOD, task_categories('queen_brood'))
        # Last in the Brood menu used by New Instance and Change Category.
        menu = QMenu()
        actions = add_category_menu_actions(menu, 'brood_late')
        brood = next(a.menu() for a in menu.actions() if a.text() == 'Brood')
        self.assertIs(brood.actions()[-1], actions[UNCLEAR_BROOD])
        self.assertEqual(actions[UNCLEAR_BROOD].text(), 'Brood: Not Clear')
        self.assertTrue(actions[UNCLEAR_BROOD].isEnabled())
        self.assertIn('Annotation only', actions[UNCLEAR_BROOD].toolTip())
        toolbar = AnnotationToolbar()
        self.addCleanup(toolbar.close)
        created = []
        toolbar.new_instance_requested.connect(created.append)
        toolbar.new_instance_actions[UNCLEAR_BROOD].trigger()
        self.assertEqual(created, [UNCLEAR_BROOD])

    def test_not_clear_saves_reloads_and_changes_category(self):
        ProjectManager().create_project(self.root, 'not clear')
        manager = AnnotationManager()
        manager.load_project(self.root)
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((64, 64, 3), np.uint8))
        unclear = dict(mask_id=20, category=UNCLEAR_BROOD, mask=unclear_mask() * 255)
        canvas.set_annotations(self.annotations() + [unclear])
        canvas.set_annotation_type_visibility(UNCLEAR_BROOD, True)
        self.assertTrue(canvas.is_annotation_instance_visible(20, UNCLEAR_BROOD))
        self.assertEqual(canvas.color_for_category(UNCLEAR_BROOD, 20), CATEGORY_COLORS[UNCLEAR_BROOD])
        manager.save_frame_annotations(self.root, 'video', 0, canvas.get_annotations())
        loaded = manager.load_frame_annotations(self.root, 'video', 0)
        reloaded = [a for a in loaded if a['category'] == UNCLEAR_BROOD]
        self.assertEqual(len(reloaded), 1)
        np.testing.assert_array_equal(reloaded[0]['mask'] > 0, unclear_mask() > 0)
        self.assertEqual(len(loaded), len(BROOD_CATEGORIES) + 1)
        # Reopened on a fresh canvas, it can be reclassified both ways without copying.
        canvas = ImageCanvas()
        self.addCleanup(canvas.close)
        canvas.load_image(np.zeros((64, 64, 3), np.uint8))
        canvas.set_annotations(loaded)
        instance = reloaded[0]['mask_id']
        self.assertTrue(np.any(canvas.brood_unclear_mask == instance))
        canvas.change_instance_category(instance, 'brood_middle', old_category=UNCLEAR_BROOD)
        self.assertFalse(np.any(canvas.brood_unclear_mask == instance))
        self.assertEqual(int((canvas.brood_middle_mask == instance).sum()), int(unclear_mask().sum()))
        canvas.change_instance_category(3, UNCLEAR_BROOD, old_category='brood_early_middle')
        self.assertTrue(np.any(canvas.brood_unclear_mask == 3))
        self.assertFalse(np.any(canvas.brood_early_middle_mask == 3))

    def test_not_clear_is_exported_and_greyed_out_in_brood_training(self):
        from training.yolo_trainer import IGNORE_GREY
        path = self.prepare_dataset(unclear_frames=(1,))
        data = json.loads(path.read_text())
        self.assertEqual([c['id'] for c in data['categories'] if c['name'] == UNCLEAR_BROOD], [16])
        exported = [a for a in data['annotations'] if a['category_id'] == 16]
        self.assertEqual(len(exported), 1)
        np.testing.assert_array_equal(decode_segmentation(exported[0]['segmentation'], 64, 64), unclear_mask())
        worker = YOLOTrainingWorker(self.root, {'model_type': 'brood', 'brood_reviewed': True})
        notes = []
        worker.stage_update.connect(notes.append)
        _, dataset_path = worker._prepare_yolo_dataset()
        config = yaml.safe_load(dataset_path.read_text())
        self.assertEqual(config['names'], dict(enumerate(BROOD_CATEGORIES)))
        unclear = unclear_mask() > 0
        for split in ('train', 'val'):
            labels = sorted(p.name for p in (self.root / 'yolo_format/labels' / split).glob('*.json'))
            self.assertEqual(labels, ['video_frame_000000.json', 'video_frame_000001.json'])
            self.assertEqual(len(worker.unclear_brood_frames[split]), 1)
            for name in labels:
                record = json.loads((self.root / 'yolo_format/labels' / split / name).read_text())
                self.assertEqual([i['cls'] for i in record['instances']], list(range(len(BROOD_CATEGORIES))))
            images = self.root / 'yolo_format/images' / split
            greyed = cv2.imread(str(images / 'video_frame_000001.jpg'))
            untouched = cv2.imread(str(images / 'video_frame_000000.jpg'))
            self.assertLessEqual(abs(float(np.median(greyed[unclear])) - IGNORE_GREY), 2)
            self.assertLessEqual(abs(float(np.median(untouched[unclear])) - 100), 1)
        self.assertTrue(any('Greyed out Brood: Not Clear in 1 training and 1 validation frames' in note
                            for note in notes))

    def test_not_clear_overlapping_a_brood_stage_is_rejected(self):
        path = self.prepare_dataset(unclear_frames=(1,))
        data = json.loads(path.read_text())
        unclear = next(a for a in data['annotations'] if a['category_id'] == 16)
        staged = next(a for a in data['annotations'] if a['image_id'] == unclear['image_id']
                      and a['category_id'] != 16)
        unclear['segmentation'] = staged['segmentation']
        path.write_text(json.dumps(data))
        worker = YOLOTrainingWorker(self.root, {})
        with self.assertRaisesRegex(ValueError, 'Brood: Not Clear overlaps a brood stage'):
            worker._coco_to_yolo(path, self.root / 'converted', 'train', 'brood')


class BroodHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = TemporalBroodMap(resolution=(16, 16), window_seconds=100)
        self.chamber = {'bbox': [0, 0, 16, 16]}
        self.labels = np.zeros((16, 16), np.uint8)
        self.labels[4:12, 4:12] = 1

    def update(self, time, labels=None, bees=(), **kwargs):
        return self.history.update('test', 0, self.chamber, self.labels if labels is None else labels,
                                   bees, (16, 16), time, **kwargs)

    def test_visible_evidence_and_occlusion(self):
        self.assertFalse(self.update(0)['labels'].any())
        snap = self.update(1)
        self.assertTrue(np.all(snap['labels'][4:12, 4:12] == 2))
        bee = Detection(np.array([4, 4, 12, 12]))
        snap = self.update(2, np.zeros_like(self.labels), [bee])
        self.assertTrue(np.all(snap['labels'][4:12, 4:12] == 2))
        overlap = self.history.bee_overlap(snap, bee, self.chamber, (16, 16))
        self.assertEqual(overlap['brood_fraction'], 1)
        self.assertEqual(overlap['brood_early_fraction'], 1)

    def test_unknown_does_not_mean_uncertain_stage(self):
        unknown = np.full_like(self.labels, 255)
        self.update(0, unknown)
        self.assertFalse(self.update(1, unknown)['labels'].any())
        ambiguous = np.full_like(self.labels, 2)
        self.update(2, ambiguous)
        self.assertTrue(np.all(self.update(3, ambiguous)['labels'] == 3))

    def test_recent_stage_replaces_long_history_and_stale_evidence_expires(self):
        for time in range(100):
            self.update(time)
        late = np.where(self.labels == 1, 5, 0).astype(np.uint8)
        for time in range(100, 115):
            snap = self.update(time, late)
        self.assertTrue(np.all(snap['labels'][4:12, 4:12] == 6))
        self.assertLessEqual(float(snap['weight'].max()), 8.001)
        snap = self.history.update('test', 0, self.chamber, None, [], (16, 16), 220)
        self.assertFalse(snap['labels'].any())

    def test_empty_observation_is_evidence_and_missing_is_not(self):
        self.update(0)
        snap = self.update(1)
        before = snap['probability'].copy()
        missing = self.history.update('test', 0, self.chamber, None, [], (16, 16), 2)
        np.testing.assert_allclose(missing['probability'], before, atol=1e-6)
        for time in range(3, 20):
            snap = self.update(time, np.zeros_like(self.labels))
        self.assertTrue(np.all(snap['labels'] == 1))

    def test_backwards_time_and_bad_shapes_rejected(self):
        self.update(10)
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            self.update(9)
        with self.assertRaisesRegex(ValueError, 'full-frame'):
            self.update(11, np.zeros((3, 3), np.uint8))

    def test_contexts_are_independent_and_bbox_alignment(self):
        self.update(0)
        self.update(1)
        shifted = np.zeros((16, 32), np.uint8)
        shifted[:, 16:] = self.labels
        snap = self.history.update('test', 0, {'bbox': [16, 0, 32, 16]}, shifted, [], (16, 32), 2)
        self.assertTrue(np.all(snap['labels'][4:12, 4:12] == 2))
        other = self.history.update('other', 0, self.chamber, np.full_like(self.labels, 255), [], (16, 16), 2)
        self.assertFalse(other['labels'].any())

    def test_model_validation_and_prediction_conflicts(self):
        with self.assertRaisesRegex(ValueError, 'brood segmentation'):
            brood_model_classes(SimpleNamespace(task='segment', names={0: 'bee'}))
        masks = torch.ones((2, 16, 16))
        result = SimpleNamespace(masks=SimpleNamespace(data=masks), boxes=SimpleNamespace(cls=torch.tensor([0, 1])))
        labels = brood_evidence(result, (16, 16), {0: 1, 1: 2})
        self.assertTrue(np.all(labels == 255))

    def test_legacy_models_and_reordered_classes_keep_stable_evidence_values(self):
        legacy = SimpleNamespace(task='segment', names=list(STANDARD_BROOD_CATEGORIES))
        self.assertEqual(brood_model_classes(legacy), {i: i + 1 for i in range(5)})
        eight = SimpleNamespace(task='segment', names=list(LEGACY_BROOD_MODEL_CATEGORIES[0]))
        self.assertEqual(len(eight.names), 8)
        self.assertEqual(brood_model_classes(eight), {i: i + 1 for i in range(8)})
        names = dict(enumerate(reversed(BROOD_CATEGORIES)))
        model = SimpleNamespace(task='segment', names=names)
        self.assertEqual(brood_model_classes(model),
                         {i: BROOD_CATEGORIES.index(name) + 1 for i, name in names.items()})
        for names in (QUEEN_BROOD_CATEGORIES, BROOD_CATEGORIES[:-1], (*BROOD_CATEGORIES[:-1], 'bee'),
                      (*STANDARD_BROOD_CATEGORIES, 'queen_brood_early', 'queen_brood_early_middle')):
            with self.assertRaises(ValueError):
                brood_model_classes(SimpleNamespace(task='segment', names=names))

    def test_queen_prediction_maps_and_overlap_preserve_unresolved_value(self):
        self.assertEqual(BROOD_UNRESOLVED_LABEL, 7)
        self.assertEqual([BROOD_MAP_LABELS[c] for c in BROOD_CATEGORIES], [2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
        for category in QUEEN_BROOD_CATEGORIES:
            with self.subTest(category=category):
                history = TemporalBroodMap(resolution=(16, 16))
                raw_class = BROOD_CATEGORIES.index(category)
                result = SimpleNamespace(masks=SimpleNamespace(data=torch.ones((1, 16, 16))),
                                         boxes=SimpleNamespace(cls=torch.tensor([raw_class])))
                ids = brood_model_classes(SimpleNamespace(task='segment', names=BROOD_CATEGORIES))
                labels = brood_evidence(result, (16, 16), ids)
                self.assertTrue(np.all(labels == raw_class + 1))
                for time in (0, 1):
                    snap = history.update('queen', 0, self.chamber, labels, [], (16, 16), time)
                self.assertEqual(snap['probability'].shape, (11, 16, 16))
                self.assertTrue(np.all(snap['labels'] == BROOD_MAP_LABELS[category]))
                bee = Detection(np.array([4, 4, 12, 12]))
                overlap = history.bee_overlap(snap, bee, self.chamber, (16, 16))
                self.assertEqual(overlap[category + '_fraction'], 1)
                self.assertEqual(overlap['brood_fraction'], 1)
                self.assertEqual(overlap['unresolved_fraction'], 0)
                frame = np.full((16, 16, 3), 80, np.uint8)
                painted = paint_brood_overlay(frame, [snap])
                expected = (frame[0, 0] * .55 + np.array(CATEGORY_COLORS[category][::-1]) * .45).astype(np.uint8)
                np.testing.assert_array_equal(painted[0, 0], expected)

    def test_unresolved_history_is_not_misclassified_as_queen(self):
        self.update(0, np.full_like(self.labels, 3))
        snap = self.update(1, np.full_like(self.labels, 6))
        self.assertTrue(np.all(snap['labels'] == 7))
        bee = Detection(np.array([4, 4, 12, 12]))
        overlap = self.history.bee_overlap(snap, bee, self.chamber, (16, 16))
        self.assertEqual(overlap['unresolved_fraction'], 1)
        self.assertEqual(overlap['queen_brood_middle_fraction'], 0)

    def test_queen_archive_records_observations_channels_and_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            frame = np.full((16, 16, 3), 80, np.uint8)
            labels = np.full_like(self.labels, 8)
            writer = BroodVideoWriter(temp, 'queen', 'test', self.history)
            writer.write(1, frame, labels, {0: self.chamber}, [], 0, 6)
            writer.write(2, frame, labels, {0: self.chamber}, [], 1, 6)
            bee = Detection(np.array([4, 4, 12, 12]), instance_id=1)
            writer.write(3, frame, labels, {0: self.chamber}, [bee], 2, 6)
            writer.close(complete=True)
            with zipfile.ZipFile(Path(temp) / 'queen_brood_maps.zip') as archive:
                metadata = json.loads(archive.read('metadata.json'))
                self.assertEqual(metadata['schema_version'], 3)
                self.assertEqual(metadata['labels']['queen_brood_late'], 10)
                self.assertEqual(metadata['labels']['brood_stage_unresolved'], 7)
                self.assertEqual(metadata['probability_channels'], ['background', *BROOD_CATEGORIES])
                self.assertEqual(metadata['observed_labels']['queen_brood_late'], 8)
                self.assertEqual(metadata['observed_labels']['queen_brood_early'], 9)
                self.assertEqual(metadata['observed_labels']['queen_brood_early_middle'], 10)
                self.assertEqual(metadata['labels']['queen_brood_early'], 11)
                self.assertEqual(metadata['labels']['queen_brood_early_middle'], 12)
                self.assertEqual(metadata['model_classes'], list(BROOD_CATEGORIES))
                with np.load(io.BytesIO(archive.read('frame_000002_chamber_0.npz'))) as snap:
                    self.assertTrue(np.all(snap['observed_labels'] == 8))
                    self.assertTrue(np.all(snap['labels'] == 10))
            with (Path(temp) / 'queen_brood_overlap.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row['queen_brood_late_fraction']), 1)
            self.assertEqual(float(row['unresolved_fraction']), 0)

    def test_archive_preview_and_updated_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            frame = np.full((16, 16, 3), 80, np.uint8)
            writer = BroodVideoWriter(temp, 'video', 'test', self.history, preview=True, preview_limit=2)
            for number in range(1, 3):
                writer.write(number, frame, self.labels, {0: self.chamber}, [], number, 6)
            bee = Detection(np.array([4, 4, 12, 12]), instance_id=1)
            writer.write(3, frame, np.zeros_like(self.labels), {0: self.chamber}, [bee], 3, 6)
            writer.close(complete=True)
            with zipfile.ZipFile(Path(temp) / 'video_brood_maps.zip') as archive:
                metadata = json.loads(archive.read('metadata.json'))
                self.assertTrue(metadata['complete'])
                self.assertEqual(metadata['frame_count'], 3)
                with np.load(io.BytesIO(archive.read('frame_000003_chamber_0.npz')), allow_pickle=False) as data:
                    self.assertTrue(np.all(data['observed_labels'][4:12, 4:12] == 255))
                    self.assertTrue(np.all(data['labels'][4:12, 4:12] == 2))
                    self.assertFalse(np.array_equal(frame, paint_brood_overlay(frame, [dict(data)])))
            self.assertTrue((Path(temp) / 'video_brood_overlap.csv').exists())
            cap = cv2.VideoCapture(str(Path(temp) / 'video_brood_annotated.mp4'))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 2)
            cap.release()

    def test_processor_optional_hook(self):
        from core.batch_video_processor import BatchVideoProcessor
        frame = np.full((16, 16, 3), 80, np.uint8)
        class Model:
            task = 'segment'
            names = dict(enumerate(BROOD_CATEGORIES))
            def __call__(self, image, **kwargs):
                self.kwargs = kwargs
                return [Results(image, 'test', self.names, boxes=torch.tensor([[4, 4, 12, 12, .9, 0]]),
                                masks=torch.tensor((self_outer.labels == 1)[None].astype(np.float32)))]
        self_outer = self
        model = Model()
        with tempfile.TemporaryDirectory() as temp:
            processor = BatchVideoProcessor(Path(temp) / 'video.mp4', 'video', None, None, None,
                                            None, .25, .5, enable_aruco=False, output_folder=Path(temp),
                                            brood_model=model, temporal_brood_map=self.history)
            processor.video_fps = 6
            processor._process_brood_frame(frame, 1, {0: self.chamber}, [])
            processor._process_brood_frame(frame, 2, {0: self.chamber}, [])
            processor._brood_writer.close(complete=True)
            self.assertTrue(model.kwargs['retina_masks'])
            self.assertTrue((Path(temp) / 'brood/video_brood_maps.zip').exists())

    def test_eight_class_model_logs_missing_queen_stages_and_records_its_classes(self):
        from core.batch_video_processor import BatchVideoProcessor
        frame = np.full((16, 16, 3), 80, np.uint8)
        eight = LEGACY_BROOD_MODEL_CATEGORIES[0]
        class Model:
            task = 'segment'
            names = dict(enumerate(eight))
            def __call__(self, image, **kwargs):
                return [Results(image, 'test', self.names, boxes=torch.zeros((0, 6)))]
        with tempfile.TemporaryDirectory() as temp:
            processor = BatchVideoProcessor(Path(temp) / 'video.mp4', 'video', None, None, None,
                                            None, .25, .5, enable_aruco=False, output_folder=Path(temp),
                                            brood_model=Model(), temporal_brood_map=self.history)
            processor.video_fps = 6
            with patch.object(processor, '_log') as log:
                processor._process_brood_frame(frame, 1, {0: self.chamber}, [])
            processor._brood_writer.close(complete=True)
            messages = ' '.join(str(call.args[0]) for call in log.call_args_list)
            self.assertIn('Legacy 8-class brood model', messages)
            self.assertIn('Queen brood: eggs, Queen brood uncertain: eggs to larvae', messages)
            with zipfile.ZipFile(Path(temp) / 'brood/video_brood_maps.zip') as archive:
                metadata = json.loads(archive.read('metadata.json'))
            self.assertEqual(metadata['model_classes'], list(eight))

    def test_batch_refuses_resume_or_existing_data(self):
        from gui.batch_video_inference_worker import BatchVideoInferenceWorker
        with tempfile.TemporaryDirectory() as temp:
            existing = Path(temp) / 'keep.txt'
            existing.write_text('untouched')
            worker = BatchVideoInferenceWorker({'output_folder': temp, 'brood_model_path': 'unused.pt'})
            errors = []
            worker.inference_failed.connect(errors.append)
            worker.run()
            self.assertTrue(any('empty output folder' in e for e in errors))
            self.assertEqual(existing.read_text(), 'untouched')

    def test_full_video_processing_writes_completed_archive(self):
        from core.batch_video_processor import BatchVideoProcessor
        class EmptyModel:
            task = 'segment'
            names = dict(enumerate(BROOD_CATEGORIES))
            def __call__(self, frame, **kwargs):
                return [Results(frame, 'test', self.names, boxes=torch.zeros((0, 6)))]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.avi'
            video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 6, (32, 32))
            for _ in range(3):
                video.write(np.full((32, 32, 3), 80, np.uint8))
            video.release()
            model = EmptyModel()
            processor = BatchVideoProcessor(
                path, 'video', model, None, None, SimpleNamespace(update=lambda detections: detections),
                .25, .5, enable_aruco=False, output_folder=Path(temp), compute_spatial_metrics=False,
                brood_model=model, temporal_brood_map=self.history, brood_preview=True)
            self.assertTrue(processor.process())
            with zipfile.ZipFile(Path(temp) / 'brood/video_brood_maps.zip') as archive:
                metadata = json.loads(archive.read('metadata.json'))
                self.assertTrue(metadata['complete'])
                self.assertEqual(metadata['frame_count'], 3)

    def test_missing_chamber_is_not_a_full_frame_observation(self):
        self.update(0)
        self.update(1)
        snap = self.history.update('test', 0, dict(self.chamber, temporal_unavailable=True),
                                   np.zeros_like(self.labels), [], (16, 16), 2)
        self.assertFalse(snap['labels'].any())
        self.assertTrue(np.all(self.update(3)['labels'][4:12, 4:12] == 2))

    def test_worker_shares_known_context_history_and_disabled_signature_is_unchanged(self):
        from gui.batch_video_inference_worker import BatchVideoInferenceWorker
        class EmptyModel:
            task = 'segment'
            names = dict(enumerate(BROOD_CATEGORIES))
            def __call__(self, frame, **kwargs):
                return [Results(frame, 'test', self.names, boxes=torch.zeros((0, 6)))]
        self.assertEqual(BatchVideoInferenceWorker({}).config_signature,
                         BatchVideoInferenceWorker({'brood_model_path': None}).config_signature)
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for second in (0, 1):
                path = Path(temp) / f'bumblebox-1_2026-10-05_01_00_0{second}.avi'
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 6, (32, 32))
                for _ in range(3):
                    writer.write(np.full((32, 32, 3), 80, np.uint8))
                writer.release()
                paths.append(path)
            output = Path(temp) / 'output'
            config = dict(video_source=list(reversed(paths)), folder_mode=False,
                          bee_model_path='bee.pt', brood_model_path='brood.pt',
                          output_folder=str(output),
                          tracking_config={'algorithm': 'centroid', 'max_distance': 100, 'max_frames_missing': 5},
                          enable_aruco=False, confidence_threshold=.25, nms_iou_threshold=.5,
                          compute_spatial_metrics=False, temporal_hive_resolution=16)
            worker = BatchVideoInferenceWorker(config)
            errors, completed = [], []
            worker.inference_failed.connect(errors.append)
            worker.inference_complete.connect(lambda: completed.append(True))
            with patch('gui.batch_video_inference_worker.YOLO', return_value=EmptyModel()):
                worker.run()
            self.assertFalse(errors, errors)
            self.assertTrue(completed)
            with zipfile.ZipFile(output / 'brood' / f'{paths[1].stem}_brood_maps.zip') as archive:
                self.assertTrue(json.loads(archive.read('metadata.json'))['complete'])
                with np.load(io.BytesIO(archive.read('frame_000001_chamber_0.npz'))) as snap:
                    self.assertTrue(np.all(snap['labels'] == 1))


if __name__ == '__main__':
    unittest.main()
