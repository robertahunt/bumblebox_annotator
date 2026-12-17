"""Clicking a video in the sidebar keeps the list where it was (disposable project, offscreen Qt)."""

import time
import unittest

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractItemView

from core.project_sync import _write_json
from scripts import test_assigned_work_gui as fixtures

VIDEOS = [f'v{index:02d}' for index in range(40)]


class VideoListPositionTests(unittest.TestCase):
    setUpClass = fixtures.AssignedWorkGuiTests.__dict__['setUpClass']
    setUp = fixtures.AssignedWorkGuiTests.setUp
    tearDown = fixtures.AssignedWorkGuiTests.tearDown
    make_window = fixtures.AssignedWorkGuiTests.make_window

    def add_videos(self):
        for video in VIDEOS:
            frame = self.source / f'frames/{video}/frame_000000.jpg'
            frame.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(frame), np.full((32, 40, 3), 90, np.uint8))
            _write_json(frame.parent / 'video_metadata.json', {'split': 'train', 'selected_frames': [0]})
            original = self.source / f'input_data/train/{video}.mp4'
            original.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes(b'original video')

    def settle(self, window):
        browser = window.annotation_work
        end = time.monotonic() + 10
        while browser.timer.isActive() or browser.apply_timer.isActive() or browser.worker or browser.pending:
            self.app.processEvents()
            QTest.qWait(10)
            self.assertLess(time.monotonic(), end, 'The sidebar did not settle')
        QTest.qWait(50)

    def rows(self, window):
        return {window.video_list.item(row).data(Qt.ItemDataRole.UserRole): window.video_list.item(row)
                for row in range(window.video_list.count())}

    def top_video(self, window):
        item = window.video_list.itemAt(QPoint(2, 2))
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def window_with_filtered_list(self):
        self.add_videos()
        window = self.make_window(self.source)
        window.resize(1400, 700)
        window.show()
        QTest.qWaitForWindowExposed(window)
        # Only my assigned videos: every other one, as when a filter hides much of the list.
        mine = {video: {'frames': [0]} for video in VIDEOS[::2]}
        window.video_browser.set_my_work(window.project_path, mine, enabled=True)
        window.video_browser.changed.emit()
        self.settle(window)
        hidden = [video for video, item in self.rows(window).items() if item.isHidden()]
        self.assertEqual(sorted(hidden), sorted(set(VIDEOS[1::2]) | {'alpha', 'beta'}))
        return window

    def test_clicking_a_video_does_not_move_the_list(self):
        window = self.window_with_filtered_list()
        rows = self.rows(window)
        window.video_list.scrollToItem(rows['v20'], QAbstractItemView.ScrollHint.PositionAtTop)
        self.app.processEvents()
        top = self.top_video(window)
        self.assertEqual(top, 'v20')
        target = rows['v24']
        rect = window.video_list.visualItemRect(target)
        self.assertTrue(window.video_list.viewport().rect().contains(rect.center()), 'v24 should be in view')
        QTest.mouseClick(window.video_list.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        self.settle(window)
        self.assertEqual(window.current_video_id, 'v24')
        self.assertEqual(self.top_video(window), top)
        clicked = self.rows(window)['v24']
        self.assertTrue(window.video_list.viewport().rect().contains(window.video_list.visualItemRect(clicked).center()))

    def test_the_list_stays_put_when_the_filters_are_applied_again(self):
        window = self.window_with_filtered_list()
        window.video_list.scrollToItem(self.rows(window)['v30'], QAbstractItemView.ScrollHint.PositionAtTop)
        self.app.processEvents()
        top = self.top_video(window)
        self.assertNotIn(top, (None, 'alpha', 'v00'))  # scrolled well away from the open video
        window.update_video_list()  # as after a save, an import or a setup change
        self.settle(window)
        self.assertEqual(self.top_video(window), top)


if __name__ == '__main__':
    unittest.main()
