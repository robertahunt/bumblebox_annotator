"""Changing frame: no forced garbage collection, and a video's shared masks read once (disposable projects)."""

import gc
import os
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import Qt

from core.annotation import AnnotationManager, video_wide_files_signature
from scripts import test_assigned_work_gui as fixtures
from scripts.test_project_sync import annotation


class FrameChangeTests(unittest.TestCase):
    setUpClass = fixtures.AssignedWorkGuiTests.__dict__['setUpClass']
    setUp = fixtures.AssignedWorkGuiTests.setUp
    tearDown = fixtures.AssignedWorkGuiTests.tearDown
    make_window = fixtures.AssignedWorkGuiTests.make_window

    def open(self, video='alpha'):
        window = self.make_window(self.source)
        for row in range(window.video_list.count()):
            item = window.video_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == video:
                window.video_list.setCurrentItem(item)
                window._load_video_list_item(item)
        self.app.processEvents()
        self.assertEqual(window.current_video_id, video)
        return window

    def go(self, window, row):
        """Show the video's frame `row` (0 to 2)."""
        frames = [index for index in window.frame_list_to_frames_map
                  if window.frame_video_ids[index] == window.current_video_id]
        self.assertEqual(len(frames), 3)
        window.load_frame(frames[row])
        self.app.processEvents()

    def hive_pixels(self, window):
        return int(np.count_nonzero(window.canvas.hive_mask)) if window.canvas.hive_mask is not None else 0

    def test_changing_frame_forces_no_garbage_collection(self):
        window = self.open()
        self.go(window, 0)
        with patch.object(gc, 'collect', side_effect=AssertionError('a frame change forced a collection')):
            for row in (1, 2, 0, 1):
                self.go(window, row)
        self.assertEqual(self.hive_pixels(window), 8 * 15)  # the fixture's hive mask is on the canvas

    def test_a_video_s_shared_masks_are_read_once_and_again_only_after_they_change(self):
        window = self.open()
        manager = window.annotation_manager
        with patch.object(manager, 'load_video_annotations', wraps=manager.load_video_annotations) as read:
            for row in (0, 1, 2, 1, 0):
                self.go(window, row)
                self.assertEqual(self.hive_pixels(window), 8 * 15)
            self.assertLessEqual(read.call_count, 1)  # at most the first of these loads read them
            read.reset_mock()

            # A save by this app: the next frame reads the files again and shows the new hive.
            bigger = annotation(5, 'hive')
            bigger['mask'][20:24, 0:10] = 255
            manager.save_video_annotations(window.project_path, 'alpha', [bigger])
            read.reset_mock()  # the save itself may read the old file to see what changed
            self.go(window, 1)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)
            self.go(window, 2)
            self.assertEqual(read.call_count, 1)

            # Files replaced from outside the app (an update, a restore): read again too.
            before = video_wide_files_signature(window.project_path, 'alpha')
            other = AnnotationManager()
            other.contributor_session = self.coordinator
            other.save_video_annotations(window.project_path, 'alpha', [annotation(5, 'hive')])
            self.assertNotEqual(video_wide_files_signature(window.project_path, 'alpha'), before)
            read.reset_mock()
            self.go(window, 0)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(self.hive_pixels(window), 8 * 15)

            # Another video has its own.
            read.reset_mock()
            for row in range(window.video_list.count()):
                item = window.video_list.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == 'beta':
                    window.video_list.setCurrentItem(item)
                    window._load_video_list_item(item)
            self.app.processEvents()
            self.assertEqual(window.current_video_id, 'beta')
            self.assertGreaterEqual(read.call_count, 1)
            self.assertEqual(read.call_args.args[1], 'beta')

    def test_each_frame_gets_its_own_copy_of_the_shared_details_and_the_kept_masks_cannot_be_written(self):
        window = self.open()
        self.go(window, 0)
        details = window.canvas.annotation_metadata[5]
        self.assertEqual(details['category'], 'hive')
        details.setdefault('provenance', {})['scribble'] = 'changed on the canvas only'
        details['label'] = 'changed on the canvas only'
        self.go(window, 1)
        again = window.canvas.annotation_metadata[5]
        self.assertNotIn('scribble', again.get('provenance', {}))
        self.assertNotEqual(again.get('label'), 'changed on the canvas only')
        kept, _aruco = window._kept_video_annotations[1]
        self.assertTrue(all(not a['mask'].flags.writeable for a in kept if 'mask' in a))
        with self.assertRaises(ValueError):
            kept[0]['mask'][0, 0] = 255

    def test_the_signature_tells_a_changed_or_missing_shared_file_from_the_same_one(self):
        project = self.source
        first = video_wide_files_signature(project, 'alpha')
        self.assertEqual(first, video_wide_files_signature(project, 'alpha'))
        hive = project / 'annotations/png/alpha/video_annotations_hive.png'
        stat = hive.stat()
        os.utime(hive, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
        self.assertNotEqual(first, video_wide_files_signature(project, 'alpha'))
        hive.unlink()
        self.assertNotIn(first, (video_wide_files_signature(project, 'alpha'),))
        self.assertEqual(set(video_wide_files_signature(project, 'no-such-video')), {None})


if __name__ == '__main__':
    unittest.main()
