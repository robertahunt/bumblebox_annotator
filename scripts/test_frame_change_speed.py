"""Changing frame: no forced garbage collection, a video's shared masks read once, and a frame's own
annotations kept without copying their masks (disposable projects)."""

import gc
import os
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import Qt

import cv2

from core.annotation import AnnotationManager, video_wide_files_signature
from core.coco_masks import decode_segmentation, decode_segmentation_255, encode_mask
from core.frame_cache import FrameCache, PreloadWorker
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

    def test_a_frame_read_from_disk_is_kept_without_copying_its_masks(self):
        window = self.open()
        manager = window.annotation_manager
        manager.frame_annotations.clear()
        read = []
        real = manager.load_frame_annotations
        with patch.object(manager, 'load_frame_annotations', side_effect=lambda *a: read.append(real(*a)) or read[-1]):
            self.go(window, 1)
        [loaded] = [annotations for annotations in read if annotations]
        [kept] = [value for key, value in manager.frame_annotations.items() if key[0] == 'alpha']
        self.assertEqual(len(kept), len(loaded))
        for mine, theirs in zip(kept, loaded):
            self.assertIs(mine['mask'], theirs['mask'])          # the array itself
            self.assertIsNot(mine, theirs)                       # the rest is a copy
            self.assertEqual({k: v for k, v in mine.items() if k != 'mask'},
                             {k: v for k, v in theirs.items() if k != 'mask'})
            if isinstance(theirs.get('provenance'), dict):
                self.assertIsNot(mine['provenance'], theirs['provenance'])


class AnnotationMemoryTests(unittest.TestCase):
    def test_decoding_straight_to_255_gives_the_same_array_as_decoding_then_multiplying(self):
        rng = np.random.default_rng(1)
        cases = []
        for _ in range(30):
            mask = (rng.random((rng.integers(1, 60), rng.integers(1, 80))) < rng.random()).astype(np.uint8)
            cases.append((encode_mask(mask), mask.shape, mask * 255))
        polygons = [[5.0, 5.0, 40.0, 6.0, 38.0, 30.0, 6.0, 28.0], [50.0, 50.0, 60.0, 50.0, 60.0, 60.0]]
        cases += [(polygons, (70, 90), None), ([], (7, 9), np.zeros((7, 9), np.uint8)),
                  ({'size': [4, 5], 'counts': [3, 2, 5, 4, 6]}, (4, 5), None)]  # polygons, nothing, uncompressed
        for segmentation, (height, width), expected in cases:
            fast = decode_segmentation_255(segmentation, height, width)
            slow = decode_segmentation(segmentation, height, width) * 255
            self.assertEqual((fast.dtype, fast.shape), (slow.dtype, slow.shape))
            np.testing.assert_array_equal(fast, slow)
            if expected is not None:
                np.testing.assert_array_equal(fast, expected)
            self.assertTrue(fast.flags.writeable)

    def test_keeping_a_frame_copies_its_masks_unless_told_they_were_just_read(self):
        manager = AnnotationManager(max_cache_size=2)
        mask = np.zeros((6, 8), np.uint8)
        mask[1:3, 2:5] = 255
        given = [{'mask_id': 1, 'mask': mask, 'provenance': {'created_by': None}}]
        manager.set_frame_annotations(0, given, video_id='v')
        copied = manager.get_frame_annotations(0, video_id='v')[0]
        self.assertIsNot(copied['mask'], mask)
        np.testing.assert_array_equal(copied['mask'], mask)
        manager.set_frame_annotations(1, given, video_id='v', copy_masks=False)
        shared = manager.get_frame_annotations(1, video_id='v')[0]
        self.assertIs(shared['mask'], mask)
        self.assertIsNot(shared['provenance'], given[0]['provenance'])
        self.assertTrue(mask.flags.writeable)
        # A third frame pushes out the oldest, without a forced garbage collection.
        with patch.object(gc, 'collect', side_effect=AssertionError('forced collection')):
            manager.set_frame_annotations(2, given, video_id='v')
        self.assertEqual(set(manager.frame_annotations), {('v', 1), ('v', 2)})

    def test_reading_frames_ahead_does_not_read_their_annotations(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for index in range(5):
                paths.append(Path(folder) / f'frame_{index:06d}.jpg')
                cv2.imwrite(str(paths[-1]), np.full((12, 16, 3), 40 * index, np.uint8))
            manager = Mock()
            manager.get_frame_annotations.return_value = []
            cache = FrameCache(max_size=10)
            worker = PreloadWorker(cache, manager)  # not started: one request handled here
            worker.project_path, worker.current_video_id, worker.frame_video_ids = folder, 'v', ['v'] * 5
            with patch.object(gc, 'collect', side_effect=AssertionError('forced collection')):
                worker._process_request({'current_idx': 1, 'frame_paths': paths})
            self.assertEqual(sorted(index for index in range(5) if cache.is_cached(index)), [0, 2, 3, 4])
            manager.load_frame_annotations.assert_not_called()
            manager.set_frame_annotations.assert_not_called()


if __name__ == '__main__':
    unittest.main()
