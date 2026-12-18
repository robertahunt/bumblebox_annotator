"""Changing frame: no forced garbage collection, a video's shared masks read once, and a frame's own
annotations kept without copying their masks (disposable projects)."""

import gc
import os
import threading
import time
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
        # The once-a-second collection is not a frame change's doing. Left running, its timer could
        # fire in here and raise inside a Qt slot, which ends the whole test process.
        window.garbage_collector.timer.stop()
        try:
            with patch.object(gc, 'collect', side_effect=AssertionError('a frame change forced a collection')):
                for row in (1, 2, 0, 1):
                    self.go(window, row)
        finally:
            window.garbage_collector.timer.start()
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
        with patch.object(manager, 'load_frame_annotations', side_effect=lambda *a, **k: read.append(real(*a, **k)) or read[-1]):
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

    # ----- leaving an edited frame: the save goes to the save thread, the next frame does not wait -----
    def edit(self, window, instance_id, category, rows=slice(20, 24), columns=slice(0, 10)):
        """Paint a block onto an instance, as the brush does, and leave the edit open."""
        canvas = window.canvas
        canvas.start_editing_instance(instance_id, category=category)
        canvas.editing_mask[rows, columns] = 255
        window._mark_current_annotations_dirty()

    def held_saves(self, window):
        """Make the save thread wait before it writes; returns (release, which thread each save ran in)."""
        manager, go_ahead, threads = window.annotation_manager, threading.Event(), []
        real_frame, real_video = manager.save_frame_annotations, manager.save_video_annotations

        def frame(*args, **kwargs):
            threads.append(threading.current_thread() is threading.main_thread())
            go_ahead.wait(20)
            return real_frame(*args, **kwargs)

        def video(*args, **kwargs):
            threads.append(threading.current_thread() is threading.main_thread())
            go_ahead.wait(20)
            return real_video(*args, **kwargs)

        manager.save_frame_annotations, manager.save_video_annotations = frame, video

        def restore():
            go_ahead.set()
            manager.save_frame_annotations, manager.save_video_annotations = real_frame, real_video
        self.addCleanup(restore)
        return go_ahead, threads

    def wait_saved(self, window):
        end = time.monotonic() + 20
        worker = window.save_worker
        while worker.save_queue.unfinished_tasks or worker.pending_snapshots:
            self.app.processEvents()
            time.sleep(0.01)
            self.assertLess(time.monotonic(), end, 'the save did not finish')
        self.app.processEvents()

    def on_disk(self, window, frame=0):
        manager = AnnotationManager()
        bees = manager.load_frame_annotations(window.project_path, 'alpha', frame)
        shared, _ = manager.load_video_annotations(window.project_path, 'alpha')
        return bees, shared

    def test_leaving_an_edited_frame_hands_the_save_to_the_save_thread(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 1, 'bee')
        release, in_main_thread = self.held_saves(window)
        with patch.object(window.canvas, 'get_annotations', side_effect=AssertionError('built every mask here')), \
                patch.object(window.canvas, 'rebuild_visualizations', wraps=window.canvas.rebuild_visualizations) as redraw:
            started = time.perf_counter()
            self.go(window, 1)
            took = time.perf_counter() - started
            redraws_before_new_frame = redraw.call_count
        self.assertLess(took, 5)  # did not sit out the 20 s the held save would take
        self.assertLessEqual(redraws_before_new_frame, 1)  # the new frame's own; not the frame left
        self.assertFalse(window.current_frame_modified)
        self.assertNotIn(('alpha', 0), window.dirty_frame_annotation_keys)
        self.assertNotIn('alpha', window.dirty_video_annotation_ids)
        self.assertEqual(self.hive_pixels(window), 8 * 15)  # frame 1 shows the video's hive meanwhile
        release.set()
        self.wait_saved(window)
        self.assertTrue(in_main_thread)
        self.assertFalse(any(in_main_thread))  # every save ran in the save thread
        self.assertFalse(window.save_worker.failed_tasks)
        bees, shared = self.on_disk(window)
        self.assertTrue((bees[0]['mask'][20:24, 0:10] == 255).all())
        self.assertEqual(int(np.count_nonzero(shared[0]['mask'])), 8 * 15)

    def test_save_hands_the_work_to_the_save_thread_and_the_frame_is_saved_when_it_is_written(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 1, 'bee')  # an edit left open: Save finishes it, as it always has
        release, in_main_thread = self.held_saves(window)
        with patch.object(window.canvas, 'get_annotations', side_effect=AssertionError('built every mask here')), \
                patch.object(window.save_worker, 'wait_until_idle', side_effect=AssertionError('waited for a save')):
            started = time.perf_counter()
            window.save_annotations()
            took = time.perf_counter() - started
        self.assertLess(took, 5)  # did not sit out the 20 s the held save would take
        self.assertEqual(window.canvas.editing_instance_id, -1)
        self.assertIn('Saving', window.status_label.text())
        # Not written yet, so not counted as saved yet.
        self.assertTrue(window.current_frame_modified)
        self.assertFalse((self.on_disk(window)[0][0]['mask'][20:24, 0:10] == 255).any())
        with patch.object(window, '_refresh_video_next_mask_id', wraps=window._refresh_video_next_mask_id) as next_id:
            release.set()
            self.wait_saved(window)
            next_id.assert_called_once_with('alpha')  # worked out from the files, once they are there
        self.assertFalse(any(in_main_thread))
        self.assertFalse(window.current_frame_modified)
        self.assertNotIn(('alpha', 0), window.dirty_frame_annotation_keys)
        self.assertFalse(window._next_id_refresh_after)
        self.assertFalse(window.save_worker.failed_tasks)
        bees, shared = self.on_disk(window)
        np.testing.assert_array_equal(bees[0]['mask'] > 0, window.canvas.bee_mask == 1)
        self.assertTrue((bees[0]['mask'][20:24, 0:10] == 255).all())
        # Nothing changed since: Save says so and queues nothing.
        window.save_annotations()
        self.assertFalse(window.save_worker.save_queue.unfinished_tasks)
        self.assertIn('✓', window.status_label.text())

    def test_save_during_an_autosave_still_writes_what_is_on_screen_now(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 1, 'bee')
        release, _threads = self.held_saves(window)
        window.workflow.autosave()  # an autosave of the first edit is now being written
        self.assertTrue(window.save_worker.save_queue.unfinished_tasks)
        window.canvas.editing_mask[26:30, 0:10] = 255  # a second stroke
        window._mark_current_annotations_dirty()
        window.save_annotations()
        self.assertEqual(len(window.save_worker.pending_snapshots), 2)  # queued behind the autosave
        release.set()
        self.wait_saved(window)
        self.assertFalse(window.current_frame_modified)
        bees, _shared = self.on_disk(window)
        self.assertTrue((bees[0]['mask'][20:24, 0:10] == 255).all())
        self.assertTrue((bees[0]['mask'][26:30, 0:10] == 255).all())
        # Asked again while a save of exactly this state is being written: nothing more is queued.
        hold, _threads = self.held_saves(window)
        self.edit(window, 2, 'bee')
        window.save_annotations()
        queued = set(window.save_worker.pending_snapshots)
        window.save_annotations()
        self.assertEqual(set(window.save_worker.pending_snapshots), queued)
        hold.set()
        self.wait_saved(window)
        self.assertFalse(window.save_worker.failed_tasks)

    def test_the_next_frame_shows_an_edited_shared_mask_before_its_save_is_written(self):
        window = self.open()
        self.go(window, 0)
        manager = window.annotation_manager
        self.edit(window, 5, 'hive')
        release, _threads = self.held_saves(window)
        with patch.object(manager, 'load_video_annotations', wraps=manager.load_video_annotations) as read:
            self.go(window, 1)
            self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)  # from memory: the file is still the old one
            self.assertEqual(int(np.count_nonzero(self.on_disk(window)[1][0]['mask'])), 8 * 15)
            read.assert_not_called()  # shared files are not read while a save of them is pending
            self.go(window, 2)
            self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)
            read.assert_not_called()
            release.set()
            self.wait_saved(window)
            read.reset_mock()
            self.go(window, 1)
            self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)
        self.assertEqual(int(np.count_nonzero(self.on_disk(window)[1][0]['mask'])), 8 * 15 + 4 * 10)
        self.assertFalse(window.save_worker.failed_tasks)

    def test_a_bee_edit_leaves_the_shared_files_alone_and_the_kept_copy_stays_good(self):
        window = self.open()
        self.go(window, 0)
        manager = window.annotation_manager
        hive_image = window.project_path / 'annotations/png/alpha/video_annotations_hive.png'
        hive_image_before = hive_image.stat().st_mtime_ns, hive_image.stat().st_ino
        # The fixture's shared metadata was written without the fields the app adds (label, area, box),
        # so the app's first save completes it. The hive image is the same and is left alone even then.
        self.edit(window, 1, 'bee', rows=slice(26, 28))
        self.go(window, 1)
        self.wait_saved(window)
        self.assertEqual((hive_image.stat().st_mtime_ns, hive_image.stat().st_ino), hive_image_before)
        self.go(window, 0)
        before = video_wide_files_signature(window.project_path, 'alpha')
        saves = manager.video_wide_saves
        self.edit(window, 1, 'bee')
        self.go(window, 1)
        self.wait_saved(window)
        self.assertEqual(video_wide_files_signature(window.project_path, 'alpha'), before)
        self.assertEqual(manager.video_wide_saves, saves)
        with patch.object(manager, 'load_video_annotations', wraps=manager.load_video_annotations) as read:
            self.go(window, 2)
            self.go(window, 0)
            read.assert_not_called()  # nothing shared was written, so nothing needs reading again
        self.assertEqual(self.hive_pixels(window), 8 * 15)
        self.assertTrue((self.on_disk(window)[0][0]['mask'][20:24, 0:10] == 255).all())

    def test_going_back_to_the_frame_being_saved_waits_for_its_save(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 1, 'bee')
        release, _threads = self.held_saves(window)
        self.go(window, 1)
        frames = [index for index in window.frame_list_to_frames_map if window.frame_video_ids[index] == 'alpha']
        self.assertTrue(window._frame_save_pending('alpha', frames[0]))
        self.assertFalse(window._frame_save_pending('alpha', frames[2]))
        threading.Timer(0.4, release.set).start()
        started = time.perf_counter()
        self.go(window, 0)
        self.assertGreater(time.perf_counter() - started, 0.3)  # waited for the write
        self.assertEqual(int(np.count_nonzero(window.canvas.bee_mask == 1)), 8 * 15 + 4 * 10)
        self.assertFalse(window._frame_save_pending('alpha', frames[0]))

    def test_leaving_while_an_autosave_of_the_same_state_is_writing_queues_no_second_save(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 1, 'bee')
        window.canvas.commit_editing()
        self.app.processEvents()
        release, _threads = self.held_saves(window)
        window.workflow.autosave()
        self.assertEqual(len(window.save_worker.pending_snapshots), 1)
        self.assertTrue(window.current_frame_modified)  # until that save has reached disk
        self.go(window, 1)
        self.assertEqual(len(window.save_worker.pending_snapshots), 1)
        self.assertEqual(window.save_worker.save_queue.unfinished_tasks, 1)
        self.assertFalse(window.current_frame_modified)
        release.set()
        self.wait_saved(window)
        self.assertTrue((self.on_disk(window)[0][0]['mask'][20:24, 0:10] == 255).all())

    def test_the_edit_is_saved_even_if_the_shared_masks_cannot_be_kept_in_memory(self):
        window = self.open()
        self.go(window, 0)
        self.edit(window, 5, 'hive')
        with patch.object(window.canvas, 'get_annotations_of', side_effect=RuntimeError('could not')):
            self.go(window, 1)  # waits for the save, then reads the files: nothing in memory to go by
        self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)
        self.wait_saved(window)
        self.assertFalse(window.save_worker.failed_tasks)
        self.assertEqual(int(np.count_nonzero(self.on_disk(window)[1][0]['mask'])), 8 * 15 + 4 * 10)

    def test_after_a_failed_save_the_next_frames_show_what_is_on_disk(self):
        window = self.open()
        self.go(window, 0)
        manager = window.annotation_manager
        self.edit(window, 5, 'hive')
        go_ahead = threading.Event()

        def fail(*args, **kwargs):
            go_ahead.wait(20)
            raise OSError('disk full')

        with patch.object(manager, 'save_video_annotations', side_effect=fail), \
                patch.object(manager, 'save_frame_annotations', side_effect=fail):
            self.go(window, 1)
            self.assertEqual(self.hive_pixels(window), 8 * 15 + 4 * 10)  # still from memory
            go_ahead.set()
            self.wait_saved(window)
        self.assertTrue(window.save_worker.failed_tasks)
        self.go(window, 2)
        self.assertEqual(self.hive_pixels(window), 8 * 15)  # the file never changed, and that is what shows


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


class SaveOnlyWhatChangedTests(unittest.TestCase):
    """A file is rewritten only when what it would hold differs from what it holds."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from core.contributors import new_session
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name)
        self.manager = AnnotationManager()
        self.manager.contributor_session = new_session('Annotator')

    @staticmethod
    def mask(rows, columns):
        mask = np.zeros((32, 40), np.uint8)
        mask[rows, columns] = 255
        return mask

    def files(self):
        return {path.relative_to(self.project).as_posix(): (path.stat().st_mtime_ns, path.stat().st_ino, path.stat().st_size)
                for path in self.project.rglob('*') if path.is_file() and not path.name.startswith('.')}

    def changed(self, before):
        after = self.files()
        return sorted(name for name in after.keys() | before.keys() if after.get(name) != before.get(name))

    def bees(self):
        return [{'mask_id': 1, 'category': 'bee', 'mask': self.mask(slice(4, 12), slice(7, 22)), 'source': 'manual'},
                {'mask_id': 2, 'category': 'bee', 'mask': self.mask(slice(14, 20), slice(3, 9)), 'source': 'manual'},
                {'mask_id': 3, 'category': 'bee', 'bbox_only': True, 'bbox': [1, 2, 3, 4], 'source': 'manual'}]

    def shared(self):
        return [{'mask_id': 5, 'category': 'hive', 'mask': self.mask(slice(0, 20), slice(0, 30)), 'source': 'manual'},
                {'mask_id': 6, 'category': 'pollen', 'mask': self.mask(slice(25, 30), slice(30, 36)), 'source': 'manual'}]

    def test_a_frame_saved_again_without_changes_is_not_rewritten_and_a_changed_one_is(self):
        self.manager.save_frame_annotations(self.project, 'v', 0, self.bees())
        first = self.files()
        self.assertEqual(sorted(first), ['annotations/bbox/v/frame_000000.json', 'annotations/json/v/frame_000000.json',
                                         'annotations/png/v/frame_000000.png'])
        reread = self.manager.load_frame_annotations(self.project, 'v', 0)
        self.manager.save_frame_annotations(self.project, 'v', 0, reread)
        self.assertEqual(self.changed(first), [])
        # A fresh manager (another session of the app) finds the same and leaves the files alone too.
        other = AnnotationManager()
        other.contributor_session = self.manager.contributor_session
        other.save_frame_annotations(self.project, 'v', 0, other.load_frame_annotations(self.project, 'v', 0))
        self.assertEqual(self.changed(first), [])
        # One bee edited: all three files hold it.
        reread = self.manager.load_frame_annotations(self.project, 'v', 0)
        reread[0]['mask'][0, 0] = 255
        self.manager.save_frame_annotations(self.project, 'v', 0, reread)
        self.assertEqual(self.changed(first), sorted(first))
        saved = AnnotationManager().load_frame_annotations(self.project, 'v', 0)
        self.assertEqual(int(saved[0]['mask'][0, 0]), 255)
        # Only the box-only annotation moved: the mask files stay.
        second = self.files()
        reread = self.manager.load_frame_annotations(self.project, 'v', 0)
        [box] = [annotation for annotation in reread if annotation.get('bbox_only')]
        box['bbox'] = [2, 2, 3, 4]
        self.manager.save_frame_annotations(self.project, 'v', 0, reread)
        self.assertEqual(self.changed(second), ['annotations/bbox/v/frame_000000.json'])

    def test_a_mask_image_that_does_not_match_its_metadata_is_written_again(self):
        self.manager.save_frame_annotations(self.project, 'v', 0, self.bees())
        image = self.project / 'annotations/png/v/frame_000000.png'
        cv2.imwrite(str(image), np.zeros((32, 40), np.uint16))  # the two files no longer belong together
        first = self.files()
        self.manager.save_frame_annotations(self.project, 'v', 0, self.manager.load_frame_annotations(self.project, 'v', 0))
        self.assertEqual(self.changed(first), ['annotations/png/v/frame_000000.png'])
        self.assertEqual(int(np.count_nonzero(cv2.imread(str(image), cv2.IMREAD_UNCHANGED))), 8 * 15 + 6 * 6)

    def test_only_the_shared_files_that_changed_are_rewritten_and_only_then_is_a_shared_save_counted(self):
        manager = self.manager
        manager.save_video_annotations(self.project, 'v', self.shared())
        first, counted = self.files(), manager.video_wide_saves
        self.assertEqual(counted, 2)
        self.assertEqual(sorted(first), ['annotations/json/v/video_annotations.json',
                                         'annotations/png/v/video_annotations_hive.png',
                                         'annotations/png/v/video_annotations_pollen.png'])
        reread, _ = manager.load_video_annotations(self.project, 'v')
        manager.save_video_annotations(self.project, 'v', reread)
        self.assertEqual(self.changed(first), [])
        self.assertEqual(manager.video_wide_saves, counted)
        # The hive edited: its image and the metadata (who edited it, its area) are rewritten; pollen is not.
        reread, _ = manager.load_video_annotations(self.project, 'v')
        [hive] = [annotation for annotation in reread if annotation['category'] == 'hive']
        hive['mask'][25:28, 0:5] = 255
        manager.save_video_annotations(self.project, 'v', reread)
        self.assertNotIn('annotations/png/v/video_annotations_pollen.png', self.changed(first))
        self.assertIn('annotations/png/v/video_annotations_hive.png', self.changed(first))
        self.assertEqual(manager.video_wide_saves, counted + 2)
        saved, _ = AnnotationManager().load_video_annotations(self.project, 'v')
        self.assertEqual(int(np.count_nonzero(saved[0]['mask'])), 20 * 30 + 3 * 5)
        # The pollen removed: its image goes, and that counts as a shared save.
        second, counted = self.files(), manager.video_wide_saves
        manager.save_video_annotations(self.project, 'v', [annotation for annotation in saved if annotation['category'] == 'hive'])
        self.assertIn('annotations/png/v/video_annotations_pollen.png', self.changed(second))
        self.assertNotIn('annotations/png/v/video_annotations_hive.png', self.changed(second))
        self.assertEqual(manager.video_wide_saves, counted + 2)


class CanvasCategoryAnnotationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_annotations_of_some_categories_equal_the_same_ones_from_get_annotations(self):
        from gui.canvas import ImageCanvas
        canvas = ImageCanvas()
        canvas.load_image(np.zeros((60, 80), np.uint8))

        def mask(rows, columns):
            array = np.zeros((60, 80), np.uint8)
            array[rows, columns] = 255
            return array

        canvas.set_annotations([
            {'mask_id': 1, 'category': 'bee', 'mask': mask(slice(5, 15), slice(5, 20)), 'source': 'manual'},
            {'mask_id': 2, 'category': 'bee', 'mask': mask(slice(10, 25), slice(15, 30)), 'source': 'manual'},  # overlaps 1
            {'mask_id': 7, 'category': 'hive', 'mask': mask(slice(0, 40), slice(0, 60)), 'label': 'nest',
             'provenance': {'created_by': {'name': 'A'}}},
            {'mask_id': 8, 'category': 'pollen', 'mask': mask(slice(50, 55), slice(70, 78)), 'source': 'manual'},
            {'mask_id': 9, 'category': 'pollen', 'bbox_only': True, 'bbox': [1, 2, 3, 4]},
            {'mask_id': 10, 'category': 'bee', 'bbox_only': True, 'bbox': [5, 6, 7, 8]},
        ])
        everything = canvas.get_annotations()
        for categories in (['hive', 'pollen'], ['bee'], ['chamber'], ['bee', 'hive', 'pollen']):
            wanted = [annotation for annotation in everything if annotation.get('category', 'bee') in categories]
            got = canvas.get_annotations_of(categories)
            self.assertEqual([(a['mask_id'], a['category']) for a in got], [(a['mask_id'], a['category']) for a in wanted])
            for mine, theirs in zip(got, wanted):
                self.assertEqual(mine.keys(), theirs.keys())
                for key in theirs:
                    if key == 'mask':
                        self.assertEqual((mine[key].dtype, mine[key].shape), (theirs[key].dtype, theirs[key].shape))
                        np.testing.assert_array_equal(mine[key], theirs[key])
                    else:
                        self.assertEqual(mine[key], theirs[key], key)
        got = canvas.get_annotations_of(['hive'])
        got[0]['provenance']['created_by']['name'] = 'changed'
        self.assertEqual(canvas.annotation_metadata[7]['provenance']['created_by']['name'], 'A')  # its own copy
        canvas.start_editing_instance(1, category='bee')
        with self.assertRaises(ValueError):
            canvas.get_annotations_of(['bee'])


if __name__ == '__main__':
    unittest.main()
