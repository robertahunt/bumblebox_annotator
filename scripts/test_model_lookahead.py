#!/usr/bin/env python3
"""Running the next frame's bee and hive models ahead of time gives each frame its own results."""

import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.batch_video_processor import BatchVideoProcessor, _ModelLookahead


class FakeResult:
    def __init__(self, model, frame_value, on_device=True):
        self.model, self.frame_value, self.on_device = model, frame_value, on_device

    def cpu(self):
        return FakeResult(self.model, self.frame_value, on_device=False)


class FakeModel:
    """Stands in for a YOLO model: its 'result' says which frame it saw and which thread ran it."""

    def __init__(self, name):
        self.name = name
        self.threads = []

    def __call__(self, frame, **kwargs):
        self.threads.append(threading.current_thread().name)
        return [FakeResult(self.name, int(frame[0, 0, 0]))]


def capture_of(frame_count):
    frames = [(True, np.full((8, 8, 3), index + 1, dtype=np.uint8)) for index in range(frame_count)]
    capture = Mock()
    capture.get.return_value = frame_count
    capture.read.side_effect = frames + [(False, None)] * 4
    return capture


def run(frame_count, hive=True, **options):
    """Process a fake video; returns the processor, its capture, and per frame what the frame
    step was given: (frame value, bee result's frame, hive result's frame, results on device?)."""
    bee, hive_model = FakeModel('bee'), FakeModel('hive') if hive else None
    processor = BatchVideoProcessor(
        Path('synthetic.mp4'), 'synthetic', bee, hive_model, None, None, 0.5, 0.5,
        enable_aruco=False, compute_spatial_metrics=False, log_callback=lambda message: None, **options)
    seen = []

    def frame_step(frame, number):
        ready, processor._lookahead_models = processor._lookahead_models, None
        if ready is None:
            ready = processor._run_bee_and_hive_models(frame)
        bee_results, hive_results = ready[0], ready[1]
        seen.append((number, int(frame[0, 0, 0]), bee_results[0].frame_value,
                     None if hive_results is None else hive_results[0].frame_value, bee_results[0].on_device))

    processor._process_frame = frame_step
    capture = capture_of(frame_count)
    with patch('core.batch_video_processor.cv2.VideoCapture', return_value=capture):
        complete = processor.process()
    return processor, capture, seen, complete, bee


class LookaheadTests(unittest.TestCase):
    def test_each_frame_gets_its_own_results_in_order(self):
        for hive in (True, False):
            ahead_processor, _, ahead, complete, bee = run(7, hive=hive)
            self.assertTrue(complete)
            self.assertTrue(ahead_processor._lookahead_used)
            _, _, inline, _, inline_bee = run(7, hive=hive, model_lookahead=False)
            expected = [(n, n, n, n if hive else None) for n in range(1, 8)]
            self.assertEqual([row[:4] for row in ahead], expected)
            self.assertEqual([row[:4] for row in inline], expected)
            # ahead of time: made in the look-ahead thread and handed over off the device
            self.assertTrue(all(name.startswith('model-lookahead') for name in bee.threads))
            self.assertFalse(any(row[4] for row in ahead))
            self.assertFalse(any(name.startswith('model-lookahead') for name in inline_bee.threads))
            self.assertTrue(all(row[4] for row in inline))

    def test_no_frame_is_read_past_the_limit(self):
        processor, capture, seen, complete, bee = run(9, max_frames=3)
        self.assertTrue(complete)
        self.assertEqual([row[0] for row in seen], [1, 2, 3])
        self.assertEqual(capture.read.call_count, 3)
        self.assertEqual(len(bee.threads), 3)
        capture.release.assert_called_once()

    def test_end_of_video(self):
        processor, capture, seen, complete, _ = run(4)
        self.assertTrue(complete)
        self.assertEqual(processor.frame_count, 4)
        self.assertEqual(len(seen), 4)
        capture.release.assert_called_once()

    def test_stop_finishes_the_current_frame_only(self):
        bee = FakeModel('bee')
        processor = BatchVideoProcessor(Path('synthetic.mp4'), 'synthetic', bee, None, None, None, 0.5, 0.5,
                                        enable_aruco=False, compute_spatial_metrics=False,
                                        log_callback=lambda message: None)
        stop = threading.Event()
        processed = []
        processor.stop_callback = stop.is_set
        processor._process_frame = lambda frame, number: (processed.append(number), stop.set())
        capture = capture_of(6)
        with patch('core.batch_video_processor.cv2.VideoCapture', return_value=capture):
            self.assertFalse(processor.process())
        self.assertEqual(processed, [1])
        self.assertEqual(processor.frame_count, 1)
        self.assertLessEqual(capture.read.call_count, 2)  # at most the one frame begun ahead
        capture.release.assert_called_once()

    def test_not_used_with_models_that_run_mid_frame(self):
        def make(bee=FakeModel('bee'), chamber=None, **options):
            return BatchVideoProcessor(Path('synthetic.mp4'), 'synthetic', bee, None, chamber, None, 0.5, 0.5,
                                       enable_aruco=False, log_callback=lambda message: None, **options)

        self.assertTrue(make()._model_lookahead_possible())
        self.assertFalse(make(chamber=FakeModel('chamber'))._model_lookahead_possible())
        self.assertFalse(make(pollen_model=FakeModel('pollen'))._model_lookahead_possible())
        self.assertFalse(make(bee=None)._model_lookahead_possible())
        self.assertFalse(make(model_lookahead=False)._model_lookahead_possible())
        with_brood = make()
        with_brood.brood_model = FakeModel('brood')
        self.assertFalse(with_brood._model_lookahead_possible())

    def test_a_model_error_reaches_the_caller(self):
        def broken(frame, **kwargs):
            raise RuntimeError('model failed')

        processor = BatchVideoProcessor(Path('synthetic.mp4'), 'synthetic', broken, None, None, None, 0.5, 0.5,
                                        enable_aruco=False, log_callback=lambda message: None)
        processor._process_frame = lambda frame, number: None
        with patch('core.batch_video_processor.cv2.VideoCapture', return_value=capture_of(3)):
            with self.assertRaisesRegex(RuntimeError, 'model failed'):
                processor.process()


class LookaheadHelperTests(unittest.TestCase):
    def test_one_at_a_time_and_in_order(self):
        made = []
        ahead = _ModelLookahead(lambda: (made.append(len(made)), made[-1])[1])
        ahead.start()
        ahead.start()  # already begun: nothing more
        self.assertEqual(ahead.take(), 0)
        self.assertEqual(ahead.take(), 1)  # take() begins the work if needed
        ahead.start()
        ahead.close()  # waits for the one in progress
        self.assertEqual(made, [0, 1, 2])

    def test_close_swallows_a_pending_error(self):
        def broken():
            raise ValueError('late')

        ahead = _ModelLookahead(broken)
        ahead.start()
        ahead.close()


if __name__ == '__main__':
    unittest.main()
