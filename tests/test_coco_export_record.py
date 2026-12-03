"""The record of what the last COCO export read, and what training on it would miss (training/coco_export_record.py)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training import coco_export_record
from training.coco_export_record import (NO_RECORD, RECORD, changes_since_export, export_inputs, forget_export,
                                         record_export)

SPLITS = {'train': ['col_01', 'col_02'], 'val': ['col_03']}
CLASSES = ['bee', 'hive']


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data if isinstance(data, str) else json.dumps(data))


class ExportRecordTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        write(self.project / 'annotations/project.json',
              {'name': 'test', 'modified': '2026-12-01T10:00:00', 'annotation_policy': {'version': 1}})
        for videos in SPLITS.values():
            for video in videos:
                self.add_video(video)

    def add_video(self, video):
        write(self.project / f'annotations/json/{video}/frame_000000.json', [{'mask_id': 1, 'category': 'bee'}])
        write(self.project / f'annotations/png/{video}/frame_000000.png', b'mask image')
        write(self.project / f'annotations/json/{video}/video_annotations.json', {'annotations': []})
        write(self.project / f'frames/{video}/video_metadata.json', {'split': 'train', 'selected_frames': [0]})
        write(self.project / f'frames/{video}/frame_000000.jpg', b'frame image')

    def export(self, splits=SPLITS, classes=CLASSES):
        """What an export does, as far as the record is concerned: read, write COCO files, record."""
        forget_export(self.project)
        inputs = export_inputs(self.project, splits, classes)
        for split, videos in splits.items():
            for video in videos:
                write(self.project / f'annotations/coco/{split}/{video}.json', {'video': video})
        record_export(self.project, inputs)

    def changes(self, splits=SPLITS, classes=CLASSES):
        return changes_since_export(self.project, splits, classes)

    def test_an_export_is_up_to_date_until_something_changes(self):
        self.export()
        self.assertEqual(self.changes(), [])
        self.assertTrue((self.project / RECORD).exists())

    def test_an_annotation_edit_names_its_video(self):
        self.export()
        write(self.project / 'annotations/json/col_02/frame_000000.json', [{'mask_id': 1, 'category': 'hive'}])
        self.assertEqual(self.changes(), ['Annotations changed in 1 video since the export: col_02.'])

    def test_new_annotation_files_and_bounding_boxes_count(self):
        self.export()
        write(self.project / 'annotations/bbox/col_01/frame_000000.json', [{'bbox_only': True}])
        write(self.project / 'annotations/png/col_03/video_annotations_hive.png', b'hive mask')
        self.assertEqual(self.changes(), ['Annotations changed in 2 videos since the export: col_01, col_03.'])

    def test_file_times_hidden_files_and_the_save_time_do_not_count(self):
        """Dropbox and restores change times; Macs add .DS_Store; saves leave .tmp_ files and touch 'modified'."""
        self.export()
        for path in self.project.rglob('*'):
            if path.is_file():
                os.utime(path, (1_000_000_000, 1_000_000_000))
        write(self.project / 'annotations/png/col_01/.DS_Store', b'finder')
        write(self.project / 'annotations/json/col_01/.tmp_frame_000000_abc.json', b'half written')
        settings = json.loads((self.project / 'annotations/project.json').read_text())
        settings['modified'] = '2026-12-03T18:00:00'
        write(self.project / 'annotations/project.json', settings)
        self.assertEqual(self.changes(), [])

    def test_frame_selection_and_frame_images(self):
        self.export()
        write(self.project / 'frames/col_01/video_metadata.json', {'split': 'train', 'selected_frames': [0, 5]})
        self.assertEqual(self.changes(), ['The selected frames changed in 1 video since the export: col_01.'])

    def test_videos_moved_added_and_removed(self):
        self.export()
        self.add_video('col_04')
        now = {'train': ['col_01', 'col_04'], 'val': ['col_03'], 'test': ['col_02']}
        self.assertEqual(self.changes(now), [
            'Moved to a different split since the export: 1 video, col_02.',
            'Added to train, val or test since the export: 1 video, col_04.',
        ])
        self.assertEqual(self.changes({'train': ['col_01'], 'val': ['col_03']}),
                         ['In the export but no longer in train, val or test: 1 video, col_02.'])

    def test_contributor_work_and_import_reviews(self):
        self.export()
        write(self.project / 'annotations/.intake.json', {'format': 1, 'videos': {'col_01': {'held': {'frames': [0]}}}})
        write(self.project / 'annotations/import_review.json', {
            'version': 1, 'shared': {},
            'frames': {'col_03': {'0': {'requirements': {}, 'completion': {'signature': 'abc'}}}}})
        self.assertEqual(self.changes(), [
            'Contributor work was taken in or accepted for 1 video since the export: col_01.',
            'Import reviews changed for 1 video since the export: col_03.',
        ])

    def test_settings_classes_and_the_export_code(self):
        self.export()
        settings = json.loads((self.project / 'annotations/project.json').read_text())
        settings['annotation_policy'] = {'version': 1, 'bee': 'every bee'}
        write(self.project / 'annotations/project.json', settings)
        with patch.object(coco_export_record, '_export_code_digest', return_value='updated code'):
            self.assertEqual(self.changes(classes=['bee', 'hive', 'pollen']), [
                'The class list changed since the export.',
                "The project's annotation settings (annotations/project.json) changed since the export.",
                "The app's export code changed since the export (the app was updated).",
            ])

    def test_coco_files_replaced_after_the_export(self):
        self.export()
        write(self.project / 'annotations/coco/val/col_03.json', {'video': 'from another computer'})
        self.assertEqual(len(self.changes()), 1)
        self.assertIn('The COCO files are not the ones the last export wrote', self.changes()[0])

    def test_no_record_for_old_or_unfinished_exports(self):
        self.assertEqual(self.changes(), [NO_RECORD])  # exported before the app kept records
        self.export()
        forget_export(self.project)  # an export that started and did not finish
        self.assertEqual(self.changes(), [NO_RECORD])
        write(self.project / RECORD, {'format': 99})
        self.assertEqual(self.changes(), [NO_RECORD])

    def test_long_lists_of_videos_are_shortened(self):
        many = {'train': [f'col_{n:02d}' for n in range(10, 16)]}
        for video in many['train']:
            self.add_video(video)
        self.export(many)
        for video in many['train']:
            write(self.project / f'annotations/json/{video}/frame_000000.json', [])
        self.assertEqual(self.changes(many), [
            'Annotations changed in 6 videos since the export: col_10, col_11, col_12 and 3 more.'])


if __name__ == '__main__':
    unittest.main()
