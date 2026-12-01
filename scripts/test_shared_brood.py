"""Brood follows hive: shared across the video where hive is, per frame in visible-nest projects."""

import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QGroupBox, QLabel

from core.annotation import AnnotationManager
from core.annotation_copy import selected_copy_masks
from core.annotation_policy import category_policies, default_policy
from core.annotation_scope import frame_categories, merge_annotations, split_annotations
from core.annotation_work import local_index, summarize
from core.categories import (BROOD_ANNOTATION_CATEGORIES, BROOD_CATEGORIES, CATEGORIES, SHARED_MASK_CATEGORIES,
                             UNCLEAR_BROOD)
from core.coco_masks import decode_segmentation
from core.intake import SHARED_CATEGORIES, real_changes
from core.project_manager import ProjectManager
from core.project_sync import _write_json
from training.coco_video_export import export_coco_per_video
from training.yolo_trainer import IGNORE_GREY, YOLOTrainingWorker

SIZE = 64


def band(index):
    """A vertical strip per brood label, so labels never overlap."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[8:40, 2 + 5 * index:6 + 5 * index] = 255
    return mask


def brood(start_id=10):
    return [dict(mask_id=start_id + i, category=category, mask=band(i), source='manual')
            for i, category in enumerate(BROOD_ANNOTATION_CATEGORIES)]


def bee(mask_id=1):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[30:50, 0:20] = 255  # walks over the first brood strips
    return dict(mask_id=mask_id, category='bee', mask=mask, source='manual')


class BroodScopeTests(unittest.TestCase):
    def test_brood_and_not_clear_follow_the_hive_scope(self):
        self.assertTrue(set(BROOD_ANNOTATION_CATEGORIES) <= frame_categories({'hive_annotation_scope': 'frame'}))
        for info in ({'hive_annotation_scope': 'video'}, {}):  # a missing scope is a legacy shared hive
            self.assertEqual(frame_categories(info), {'bee', 'nectar'})
        self.assertEqual(SHARED_MASK_CATEGORIES, ('chamber', 'hive', 'pollen') + BROOD_ANNOTATION_CATEGORIES)
        self.assertEqual(SHARED_CATEGORIES, SHARED_MASK_CATEGORIES)
        frame, shared = split_annotations([bee()] + brood(), {'hive_annotation_scope': 'video'})
        self.assertEqual([a['category'] for a in frame], ['bee'])
        self.assertEqual([a['category'] for a in shared], list(BROOD_ANNOTATION_CATEGORIES))

    def test_policy_saved_while_brood_was_per_frame_keeps_its_meaning(self):
        # The 2026_CV4E case: shared hive, brood confirmed as full extent while it was per frame.
        info = {'annotation_policy': default_policy({'hive_annotation_scope': 'frame'})}
        for category in BROOD_ANNOTATION_CATEGORIES:
            info['annotation_policy']['categories'][category] = {'scope': 'frame', 'meaning': 'full_extent'}
        info['annotation_policy']['categories']['hive'] = {'scope': 'video', 'meaning': 'full_extent'}
        policies = category_policies(info)
        for category in BROOD_ANNOTATION_CATEGORIES:
            self.assertEqual(policies[category], {'scope': 'video', 'meaning': 'full_extent'})
        # Other scope mismatches still need project import.
        info['annotation_policy']['categories']['hive'] = {'scope': 'frame', 'meaning': 'visible'}
        with self.assertRaisesRegex(ValueError, 'conflicts with stored annotation scope'):
            category_policies(info)

    def test_new_shared_hive_projects_default_brood_to_full_extent(self):
        policy = default_policy({'hive_annotation_scope': 'video'})['categories']
        for category in BROOD_ANNOTATION_CATEGORIES:
            self.assertEqual(policy[category], {'scope': 'video', 'meaning': 'full_extent'})

    def test_shared_brood_cannot_be_copied_to_single_training_frames(self):
        annotation = brood()[0]
        with self.assertRaisesRegex(ValueError, 'Early brood: eggs labels are shared across the video'):
            selected_copy_masks([annotation], [(annotation['mask_id'], 'brood_early')],
                                {'hive_annotation_scope': 'video'})

    def test_intake_holds_a_changed_shared_brood_mask_by_category(self):
        before = cv2.imencode('.png', band(0))[1].tobytes()
        after = cv2.imencode('.png', band(1))[1].tobytes()
        name = 'annotations/png/video/video_annotations_brood_unclear.png'
        frames, shared = real_changes([name], lambda n: before, lambda n: after)
        self.assertEqual((frames, shared), (set(), {UNCLEAR_BROOD}))


class SharedBroodProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ProjectManager().create_project(self.root, 'shared brood', hive_annotation_scope='video')
        self.manager = AnnotationManager()
        self.manager.load_project(self.root)
        self.info = json.loads((self.root / 'annotations/project.json').read_text())
        frames = self.root / 'frames' / 'video'
        frames.mkdir(parents=True)
        (frames / 'video_metadata.json').write_text(json.dumps({'selected_frames': [0, 1]}))
        for index in range(2):
            cv2.imwrite(str(frames / f'frame_{index:06d}.jpg'), np.full((SIZE, SIZE, 3), 100, np.uint8))

    def test_new_project_policy_moves_brood_with_the_hive_scope(self):
        from gui.annotation_policy_dialog import PolicyTable
        table = PolicyTable({'hive_annotation_scope': 'frame'}, new=True)
        self.addCleanup(table.close)
        self.assertEqual(table.scopes['brood'].currentData(), 'frame')
        for scope, meaning in (('video', 'full_extent'), ('frame', 'visible')):
            table.set_hive_scope(scope)
            self.assertEqual(table.scopes['brood'].currentData(), scope)
            entries = table.entries()
            for category in BROOD_ANNOTATION_CATEGORIES:
                self.assertEqual(entries[category], {'scope': scope, 'meaning': meaning})

    def test_shared_brood_saves_one_mask_per_label_and_reloads(self):
        hive = dict(mask_id=2, category='hive', mask=np.full((SIZE, SIZE), 255, np.uint8), source='manual')
        self.manager.save_video_annotations(self.root, 'video', [hive] + brood())
        png = self.root / 'annotations/png/video'
        for category in BROOD_ANNOTATION_CATEGORIES:
            self.assertTrue((png / f'video_annotations_{category}.png').is_file(), category)
        loaded, _ = self.manager.load_video_annotations(self.root, 'video')
        by_category = {a['category']: a for a in loaded}
        self.assertEqual(set(by_category), {'hive', *BROOD_ANNOTATION_CATEGORIES})
        for i, category in enumerate(BROOD_ANNOTATION_CATEGORIES):
            np.testing.assert_array_equal(by_category[category]['mask'] > 0, band(i) > 0)
        # Hive and brood overlap without either losing pixels.
        self.assertEqual(int((by_category['hive']['mask'] > 0).sum()), SIZE * SIZE)
        # Removing the brood removes its mask files.
        self.manager.save_video_annotations(self.root, 'video', [hive])
        self.assertFalse(any((png / f'video_annotations_{c}.png').exists() for c in BROOD_ANNOTATION_CATEGORIES))

    def test_old_frame_brood_moves_to_the_video_on_its_next_save(self):
        # Saved per frame by an earlier version of the app.
        self.manager.save_frame_annotations(self.root, 'video', 0, [bee()] + brood())
        frame = self.manager.load_frame_annotations(self.root, 'video', 0)
        shared, _ = self.manager.load_video_annotations(self.root, 'video')
        # Still shown on that frame until it is saved again.
        shown = merge_annotations(frame, shared, self.info)
        self.assertEqual({a['category'] for a in shown}, {'bee', *BROOD_ANNOTATION_CATEGORIES})
        # The next save of the frame stores brood once for the video, as the main window does.
        frame_part, video_part = split_annotations(shown, self.info)
        self.manager.save_frame_annotations(self.root, 'video', 0, frame_part)
        self.manager.save_video_annotations(self.root, 'video', video_part)
        self.assertEqual([a['category'] for a in self.manager.load_frame_annotations(self.root, 'video', 0)],
                         ['bee'])
        shared, _ = self.manager.load_video_annotations(self.root, 'video')
        self.assertEqual({a['category'] for a in shared}, set(BROOD_ANNOTATION_CATEGORIES))
        # Every frame of the video now shows it.
        other = merge_annotations([bee(3)], shared, self.info)
        self.assertEqual({a['category'] for a in other}, {'bee', *BROOD_ANNOTATION_CATEGORIES})

    def test_assigned_brood_work_is_counted_once_for_the_video(self):
        self.manager.save_video_annotations(self.root, 'video', brood())
        for index in range(2):
            self.manager.save_frame_annotations(self.root, 'video', index, [bee()])
        entry = local_index(self.root)['videos']['video']
        for category in BROOD_ANNOTATION_CATEGORIES:
            self.assertEqual(entry['categories'][category]['scope'], 'video')
        summary = summarize(entry, 'brood')
        self.assertTrue(summary['shared'])
        self.assertEqual(summary['mask_text'], 'Shared mask')

    def test_export_puts_the_full_shared_brood_on_every_frame_and_training_greys_out_not_clear(self):
        self.manager.save_video_annotations(self.root, 'video', brood())
        for index in range(2):
            self.manager.save_frame_annotations(self.root, 'video', index, [bee()])
        path = export_coco_per_video(self.root, ['video'], 'train')[0]
        export_coco_per_video(self.root, ['video'], 'val')
        data = json.loads(path.read_text())
        names = {c['id']: c['name'] for c in data['categories']}
        self.assertEqual(len(data['images']), 2)
        for image in data['images']:
            rows = {names[a['category_id']]: a for a in data['annotations'] if a['image_id'] == image['id']}
            self.assertEqual(set(rows), {'bee', *BROOD_ANNOTATION_CATEGORIES})
            for i, category in enumerate(BROOD_ANNOTATION_CATEGORIES):
                # Full extent: bee-covered brood pixels stay brood, like a shared hive.
                np.testing.assert_array_equal(decode_segmentation(rows[category]['segmentation'], SIZE, SIZE),
                                              band(i) > 0)
        worker = YOLOTrainingWorker(self.root, {'model_type': 'brood', 'brood_reviewed': True})
        worker._prepare_yolo_dataset()
        unclear = band(BROOD_ANNOTATION_CATEGORIES.index(UNCLEAR_BROOD)) > 0
        for split in ('train', 'val'):
            images = sorted((self.root / 'yolo_format/images' / split).iterdir())
            self.assertEqual(len(images), 2)  # no frame is left out for its Not Clear brood
            self.assertEqual(len(worker.unclear_brood_frames[split]), 2)
            for image_path in images:
                pixels = cv2.imread(str(image_path))
                self.assertLessEqual(abs(float(np.median(pixels[unclear])) - IGNORE_GREY), 2)
                self.assertLessEqual(abs(float(np.median(pixels[50:, 40:])) - 100), 2)
                labels = json.loads((self.root / 'yolo_format/labels' / split /
                                     f'{image_path.stem}.json').read_text())
                self.assertEqual(sorted(i['cls'] for i in labels['instances']), list(range(len(BROOD_CATEGORIES))))
        # The project's own frames are untouched.
        original = cv2.imread(str(self.root / 'frames/video/frame_000000.jpg'))
        self.assertLessEqual(abs(float(np.median(original[unclear])) - 100), 1)

    def test_project_overview_counts_shared_brood_once_per_video(self):
        from gui.project_overview_dialog import ProjectOverviewDialog
        self.manager.save_video_annotations(self.root, 'video', brood())
        self.manager.save_frame_annotations(self.root, 'video', 0, [bee()])
        metadata = self.root / 'frames/video/video_metadata.json'
        # Registered as a frame-only import, since the test project has no video file.
        metadata.write_text(json.dumps({'selected_frames': [0, 1], 'split': 'train', 'project_import': True}))
        dialog = ProjectOverviewDialog(self.root, ProjectManager(self.root))
        self.addCleanup(dialog.close)
        stats = dialog._collect_stats()
        for category in BROOD_ANNOTATION_CATEGORIES:
            self.assertEqual(stats['video_level']['train'][category], {'total': 1, 'masks': 1, 'bbox_only': 0,
                                                                       'videos': 1})
            self.assertNotIn(category, stats['frame_objects']['train'])
        self.assertEqual(stats['video_level']['train']['videos_with_any'], 0)  # chamber, hive or pollen only
        sections = {group.title(): [label.text() for label in group.findChildren(QLabel)]
                    for group in dialog.findChildren(QGroupBox)}
        self.assertIn('Brood: Not Clear:', sections['Training Shared Brood'])
        self.assertIn('1 (1 masks, 0 bbox-only, 1 videos)', sections['Training Shared Brood'])

    def test_category_ids_are_unchanged_by_the_scope(self):
        self.manager.save_video_annotations(self.root, 'video', brood())
        self.manager.save_frame_annotations(self.root, 'video', 0, [bee()])
        path = export_coco_per_video(self.root, ['video'], 'train')[0]
        ids = {c['name']: c['id'] for c in json.loads(path.read_text())['categories']}
        self.assertEqual(ids, {name: index + 1 for index, name in enumerate(CATEGORIES)})


if __name__ == '__main__':
    unittest.main()
