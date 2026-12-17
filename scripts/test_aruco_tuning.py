#!/usr/bin/env python3
"""ArUco tuning: frame sampling, automatic tag-size cap, and one bank per folder of videos."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

import core.aruco_parameter_optimizer as optimizer
from core.aruco_parameter_optimizer import (
    automatic_max_perimeter_rate, measure_tag_perimeter_rates, optimize_aruco_parameter_bank,
    parameter_space, sample_frames_across_videos, sample_video_frames)
from gui.batch_video_inference_dialog import BatchVideoInferenceConfigDialog
from gui.batch_video_inference_worker import BatchVideoInferenceWorker
import batch_video_inference_cli as cli
from scripts.test_aruco_bee_crops import synthetic_frame

REAL_CAPTURE = cv2.VideoCapture


class NoFrameCount:
    """A capture that reports a nonsense frame count, as raw 2021 MJPEG files do."""

    def __init__(self, path):
        self._capture = REAL_CAPTURE(path)

    def get(self, prop):
        return -192153584101141.0 if prop == cv2.CAP_PROP_FRAME_COUNT else self._capture.get(prop)

    def __getattr__(self, name):
        return getattr(self._capture, name)


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (width, height))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame)
    writer.release()


def numbered_frames(count, start_brighter=0, size=(96, 128)):
    """Frames with their index written in pixel (0, 0); the first `start_brighter` are 20% brighter."""
    frames = []
    for index in range(count):
        frame = np.full(size, 150 if index >= start_brighter else 180, np.uint8)
        frame[:16, :16] = index * 3  # survives JPEG well enough to identify the frame
        frames.append(frame)
    return frames


def frame_number(frame):
    return int(round(float(frame[4:12, 4:12].mean()) / 3))


class SamplingTests(unittest.TestCase):
    def test_spread_through_video_without_its_frame_count_and_skips_exposure_change(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'clip.avi'
            write_video(video, numbered_frames(75, start_brighter=20))
            for capture in (REAL_CAPTURE, NoFrameCount):
                with patch('core.aruco_parameter_optimizer.cv2.VideoCapture', capture):
                    details = {}
                    frames, indices, total = sample_video_frames(video, 12, details=details)
                self.assertEqual(total, 75)
                self.assertEqual(details['frame_count_reported'], capture is REAL_CAPTURE)
                self.assertEqual(len(indices), 12)
                self.assertGreaterEqual(min(indices), 20)  # not the brighter start
                self.assertGreaterEqual(max(indices), 65)  # and spread to the end
                self.assertTrue(details['skipped_for_brightness'])
                self.assertTrue(all(i < 20 for i in details['skipped_for_brightness']))
                self.assertEqual([frame_number(f) for f in frames], indices)

    def test_short_video_gives_what_it_has(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'short.avi'
            write_video(video, numbered_frames(3))
            with patch('core.aruco_parameter_optimizer.cv2.VideoCapture', NoFrameCount):
                frames, indices, total = sample_video_frames(video, 12)
            self.assertEqual((indices, total), ([0, 1, 2], 3))

    def test_across_videos_spreads_over_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = []
            for hour in range(8):
                video = Path(folder) / f'col_1-2021-06-09_{hour:02d}-00-01.avi'
                write_video(video, numbered_frames(30, start_brighter=8))
                videos.append(video)
            (Path(folder) / 'col_1-2021-06-09_99-00-01.avi').write_bytes(b'not a video')
            videos.append(Path(folder) / 'col_1-2021-06-09_99-00-01.avi')
            frames, sources = sample_frames_across_videos(list(reversed(videos)), 4)
            names = [name for name, _ in sources]
            self.assertEqual(len(frames), 4)
            self.assertEqual(len(set(names)), 4)
            self.assertIn(videos[0].name, names)  # first and last readable recordings of the day
            self.assertTrue(all(index >= 8 for _, index in sources))


class TagSizeTests(unittest.TestCase):
    def test_measured_sizes_match_drawn_tags(self):
        frame, _, tags = synthetic_frame()
        sides = {1: 40, 2: 44, 4: 46, 5: 40, 6: 40, 7: 42, 8: 36}
        space = parameter_space('daily', {'minMarkerPerimeterRate': [0.06], 'adaptiveThreshWinSizeMin': [3],
                                          'adaptiveThreshWinSizeMax': [23, 45], 'adaptiveThreshWinSizeStep': [3],
                                          'adaptiveThreshConstant': [5, 7]})
        rates = measure_tag_perimeter_rates([frame, frame], '4x4_50', space)
        self.assertGreaterEqual(len(rates), 12)  # once per tag per frame, whichever settings read it
        measured = [rate * 2000 / 4 for rate in rates]
        for side in measured:  # the corner perimeter gives the drawn side at any rotation
            self.assertLess(min(abs(side - drawn) for drawn in sides.values()), 2.0)
        self.assertAlmostEqual(max(measured), 46, delta=2.0)
        only_two = measure_tag_perimeter_rates([frame], '4x4_50', space, allowed_tag_ids={1, 2})
        np.testing.assert_allclose(sorted(rate * 500 for rate in only_two), [40, 44], atol=2.0)

    def test_cap_ignores_outliers_and_needs_enough_tags(self):
        rates = [0.05] * 20 + [0.06, 0.2]
        self.assertAlmostEqual(automatic_max_perimeter_rate(rates), 0.066)
        self.assertIsNone(automatic_max_perimeter_rate([0.05] * 9))

    def test_tuning_finds_tags_larger_than_the_configured_cap(self):
        frame = np.full((800, 1000), 90, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for index, tag_id in enumerate(range(1, 13)):
            x, y = 60 + (index % 6) * 150, 150 + (index // 6) * 300
            frame[y - 15:y + 75, x - 15:x + 75] = 200
            frame[y:y + 60, x:x + 60] = cv2.aruco.generateImageMarker(dictionary, tag_id, 60)
        sweep = {'minMarkerPerimeterRate': [0.05], 'maxMarkerPerimeterRate': [0.2], 'adaptiveThreshWinSizeMin': [3],
                 'adaptiveThreshWinSizeMax': [23, 45], 'adaptiveThreshWinSizeStep': [4],
                 'polygonalApproxAccuracyRate': [0.08], 'adaptiveThreshConstant': [7]}
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'big_tags.avi'
            write_video(video, [frame] * 8)
            common = dict(video_path=video, output_dir=Path(folder) / 'out', dictionary_name='4x4_50',
                          profile='daily', sample_frames=4, max_combinations=10, bank_size=2,
                          sweep_overrides=sweep, workers=1)
            capped = optimize_aruco_parameter_bank(**common)
            measured = optimize_aruco_parameter_bank(**common, auto_tag_size=True, run_name='auto')
        self.assertEqual(capped.selected_candidates[0].mean_detected, 0)  # 60 px tags exceed 0.2 x 1000 / 4
        self.assertEqual(measured.selected_candidates[0].mean_detected, 12)
        self.assertAlmostEqual(measured.tag_size['max_perimeter_rate'], 0.264, places=2)
        self.assertAlmostEqual(measured.tag_size['largest_side_px'], 60, delta=1.5)
        self.assertEqual(measured.tag_size['ignored_as_too_large'], 0)
        self.assertEqual(measured.parameter_bank[0]['maxMarkerPerimeterRate'], measured.tag_size['max_perimeter_rate'])
        self.assertTrue(measured.output_dir.endswith(str(Path('auto') / 'aruco_parameter_bank')))
        self.assertIsNone(capped.tag_size)


class FolderTuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def worker(self, scope, output):
        return BatchVideoInferenceWorker({
            'enable_aruco': True, 'output_folder': str(output), 'aruco_dictionary': '4x4_50',
            'aruco_optimization': {'enabled': True, 'dictionary': '4x4_50', 'tuning_scope': scope,
                                   'auto_tag_size': True, 'workers': 1}})

    def test_one_bank_per_folder_tuned_across_its_videos(self):
        with tempfile.TemporaryDirectory() as root:
            a1, a2, b1 = Path(root, 'day_a', 'v1.mjpeg'), Path(root, 'day_a', 'v2.mjpeg'), Path(root, 'day_b', 'v1.mjpeg')
            worker = self.worker('folder', Path(root) / 'out')
            worker._batch_video_files = [a1, a2, b1]
            results = iter([SimpleNamespace(parameter_bank=[{'adaptiveThreshConstant': n}], workers=1,
                                            summary_json_path=f'summary_{n}.json', selected_candidates=[],
                                            sampled_frame_indices=[]) for n in (1, 2)])
            with patch('gui.batch_video_inference_worker.optimize_aruco_parameter_bank',
                       side_effect=lambda **kwargs: next(results)) as tune:
                configs = [worker._prepare_aruco_runtime_config(path, i, 3) for i, path in enumerate((a1, a2, b1), 1)]
            self.assertEqual(tune.call_count, 2)
            first, second = (call.kwargs for call in tune.call_args_list)
            self.assertEqual(first['tuning_videos'], [a1, a2])
            self.assertTrue(first['run_name'].startswith('folder_day_a_'))
            self.assertTrue(first['auto_tag_size'])
            self.assertEqual(second['tuning_videos'], [b1])
            self.assertEqual([c['aruco_params_bank'][0]['adaptiveThreshConstant'] for c in configs], [1, 1, 2])
            self.assertEqual(configs[1]['optimization_elapsed_seconds'], 0.0)

    def test_per_video_tunes_every_video(self):
        with tempfile.TemporaryDirectory() as root:
            worker = self.worker('video', Path(root) / 'out')
            result = SimpleNamespace(parameter_bank=[{}], workers=1, summary_json_path='s.json',
                                     selected_candidates=[], sampled_frame_indices=[])
            with patch('gui.batch_video_inference_worker.optimize_aruco_parameter_bank', return_value=result) as tune:
                for path in (Path(root, 'a', 'v1.mjpeg'), Path(root, 'a', 'v2.mjpeg')):
                    worker._prepare_aruco_runtime_config(path, 1, 2)
            self.assertEqual(tune.call_count, 2)
            self.assertIsNone(tune.call_args.kwargs['tuning_videos'])

    def test_given_bank_skips_tuning(self):
        with tempfile.TemporaryDirectory() as root:
            bank = [{'adaptiveThreshWinSizeMax': 90, 'adaptiveThreshConstant': 7}, {'adaptiveThreshConstant': 11}]
            worker = BatchVideoInferenceWorker({
                'enable_aruco': True, 'output_folder': str(Path(root) / 'out'), 'aruco_dictionary': '4x4_50',
                'aruco_params_bank': bank,
                'aruco_optimization': {'enabled': True, 'dictionary': '4x4_50', 'tuning_scope': 'folder'}})
            with patch('gui.batch_video_inference_worker.optimize_aruco_parameter_bank') as tune:
                config = worker._prepare_aruco_runtime_config(Path(root, 'a', 'v1.mjpeg'), 1, 1)
            tune.assert_not_called()
            self.assertEqual(config['aruco_params_bank'], bank)
            self.assertEqual(config['aruco_dicts'], ['4x4_50'])
            self.assertEqual(config['optimization_elapsed_seconds'], 0.0)
            other = BatchVideoInferenceWorker({**worker.config, 'aruco_params_bank': bank[:1]})
            self.assertNotEqual(worker.config_signature, other.config_signature)  # a different bank is a different run

    def test_resume_signature_ignores_defaults_only(self):
        base = {'aruco_optimization': {'enabled': True, 'profile': 'daily'}}
        plain = BatchVideoInferenceWorker(base).config_signature
        defaults = BatchVideoInferenceWorker({'aruco_optimization': {
            'enabled': True, 'profile': 'daily', 'tuning_scope': 'video', 'auto_tag_size': False}}).config_signature
        self.assertEqual(plain, defaults)
        for change in ({'tuning_scope': 'folder'}, {'auto_tag_size': True}):
            other = BatchVideoInferenceWorker({'aruco_optimization': {**base['aruco_optimization'], **change}})
            self.assertNotEqual(plain, other.config_signature)

    def test_cli_and_dialog_options(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, model = root / 'sample.mp4', root / 'bee.pt'
            video.touch()
            model.touch()
            defaults = cli.load_saved_defaults()
            defaults.update({key: None for key in (
                'bee_model', 'hive_model', 'pollen_model', 'chamber_model', 'tag_map', 'exclude_tags')})
            base = ['cli', '--video', str(video), '--bee-model', str(model), '--output-folder', str(root / 'out')]
            for extra, scope, auto in (([], 'video', False),
                                       (['--aruco-tune-per', 'folder', '--aruco-auto-tag-size'], 'folder', True)):
                with patch.object(cli, 'load_saved_defaults', return_value=defaults), \
                        patch.object(sys, 'argv', base + extra):
                    optimization = cli.build_config(cli.parse_args())['aruco_optimization']
                self.assertEqual((optimization['tuning_scope'], optimization['auto_tag_size']), (scope, auto))

            settings = QSettings(str(root / 'settings.ini'), QSettings.Format.IniFormat)
            with patch('gui.batch_video_inference_dialog.QSettings', return_value=settings):
                dialog = BatchVideoInferenceConfigDialog()
                dialog.enable_aruco_check.setChecked(True)
                dialog.aruco_optimize_check.setChecked(True)
                dialog.aruco_dictionary_combo.setCurrentIndex(dialog.aruco_dictionary_combo.findText('4x4_50'))
                self.assertTrue(dialog.aruco_tuning_scope_combo.isEnabled())
                dialog.aruco_tuning_scope_combo.setCurrentIndex(dialog.aruco_tuning_scope_combo.findData('folder'))
                dialog.aruco_auto_tag_size_check.setChecked(True)
                dialog.input_folder_edit.setText(folder)
                dialog.bee_model_edit.setText(str(model))
                for edit in (dialog.hive_model_edit, dialog.pollen_model_edit, dialog.chamber_model_edit,
                             dialog.brood_model_edit, dialog.aruco_tag_list_edit, dialog.aruco_exclude_tag_list_edit):
                    edit.clear()
                dialog.output_folder_edit.setText(str(root / 'output'))
                with patch('gui.batch_video_inference_dialog.QMessageBox.warning') as warning:
                    dialog.accept()
                    warning.assert_not_called()
                optimization = dialog.config['aruco_optimization']
                self.assertEqual((optimization['tuning_scope'], optimization['auto_tag_size']), ('folder', True))
                second = BatchVideoInferenceConfigDialog()
                self.assertEqual(second.aruco_tuning_scope_combo.currentData(), 'folder')
                self.assertTrue(second.aruco_auto_tag_size_check.isChecked())
                settings.sync()
                with patch('batch_video_inference_cli.QSettings',
                           return_value=QSettings(str(root / 'settings.ini'), QSettings.Format.IniFormat)):
                    saved = cli.load_saved_defaults()  # what the dialog saved becomes the CLI default
                self.assertEqual((saved['aruco_tuning_scope'], saved['aruco_auto_tag_size']), ('folder', True))
                dialog.close()
                second.close()


if __name__ == '__main__':
    unittest.main()
