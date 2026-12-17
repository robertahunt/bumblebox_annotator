"""Depth as a fourth input channel (training/depth_channel.py, docs/depth_channel.md).

Synthetic frames, labels and depth maps in a temporary folder; small random-weight models built from
Ultralytics' yaml (nothing is downloaded). Checks the channel order the model sees (R, G, B, depth), the flat
grey in every place depth is missing or padded, that colour augmentation leaves depth alone, that a model
widened from a colour model starts out giving that model's results, and where depth models are allowed.
"""

import json
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel

from training.depth_channel import (FLAT_DEPTH, RUN_INFO, UNUSABLE_VIDEOS, check_depth_folder, input_channels,
                                    load_depth8, rgbd, scale_depth, start_new_inputs)
from training.raster_masks import RasterMaskDataset, build_raster_dataset, mask_record, raster_training_options, \
    write_mask_labels

VIDEO = 'col_15-2021-06-13_22-46-01'  # underscores, as real video names have


def tensors(output):
    """Every tensor in a model's output (tensors, tuples, lists and dicts of them), in order."""
    if isinstance(output, torch.Tensor):
        yield output
    elif isinstance(output, dict):
        for value in output.values():
            yield from tensors(value)
    elif isinstance(output, (tuple, list)):
        for value in output:
            yield from tensors(value)


def bee(shape, centre, axes):
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, centre, axes, 30, 0, 360, 1, -1)
    return mask


class DepthFixture(unittest.TestCase):
    """A yolo_format-like folder (images/train, labels/train) and a depth folder beside it."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / 'yolo_format'
        self.depth = self.root / 'depth'
        self.depth.mkdir()
        (self.depth / RUN_INFO).write_text('{}')

    def write_frame(self, video, frame, shape=(120, 160), colour=None, depth=None, seed=0):
        """A frame (random colour unless given), its label file, and optionally its 16-bit depth map."""
        images, labels = self.data / 'images/train', self.data / 'labels/train'
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        name = f'{video}_{frame}'
        generator = np.random.default_rng(seed)
        image = (np.full((*shape, 3), colour, np.uint8) if colour is not None
                 else generator.integers(0, 255, (*shape, 3), dtype=np.uint8))
        cv2.imwrite(str(images / f'{name}.png'), image)
        h, w = shape
        records = [mask_record(bee(shape, (w // 3, h // 2), (18, 9))), mask_record(bee(shape, (2 * w // 3, h // 2),
                                                                                       (16, 8)))]
        write_mask_labels(labels / f'{name}.json', shape, records, video=video, frame=frame)
        if depth is not None:
            (self.depth / video).mkdir(exist_ok=True)
            cv2.imwrite(str(self.depth / video / f'{frame}.png'), depth.astype(np.uint16))
        return image

    @staticmethod
    def ramp_depth(shape=(60, 80)):
        """Depth increasing left to right (left nearest), at about half the frame's size, as the depth run is."""
        h, w = shape
        return np.tile(np.linspace(1000, 60000, w), (h, 1)).astype(np.uint16)

    def args(self, imgsz=192, **overrides):
        return get_cfg(overrides={
            **raster_training_options(), 'imgsz': imgsz, 'mask_ratio': 4, 'hsv_h': 0.0, 'hsv_s': 0.0,
            'hsv_v': 0.0, 'scale': 0.0, 'translate': 0.0, 'degrees': 0.0, 'shear': 0.0, 'fliplr': 0.0,
            'flipud': 0.0, 'augment': False, **overrides})

    def dataset(self, channels=4, augment=False, imgsz=192, **overrides):
        return RasterMaskDataset(img_path=str(self.data / 'images/train'), imgsz=imgsz, batch_size=1,
                                 hyp=self.args(imgsz, **overrides), augment=augment, rect=False, stride=32,
                                 pad=0.0, channels=channels, depth_root=self.depth if channels == 4 else None)

    @staticmethod
    def sample(dataset, index=0, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        for transform in (dataset.geometry, dataset.blur):
            if transform is not None:
                transform.set_random_seed(seed)
        return dataset._format_sample(dataset.get_image_and_label(index))


class DepthScalingTests(unittest.TestCase):
    def test_near_is_bright_and_the_1st_to_99th_percentile_is_stretched(self):
        depth = np.tile(np.arange(1000, dtype=np.uint16), (10, 1))
        scaled = scale_depth(depth)
        self.assertEqual(scaled.dtype, np.uint8)
        self.assertEqual(scaled[0, 0], 255)  # nearest
        self.assertEqual(scaled[0, -1], 0)  # farthest
        self.assertTrue(np.all(np.diff(scaled[0].astype(int)) <= 0))

    def test_depth_without_range_is_flat(self):
        self.assertTrue(np.all(scale_depth(np.full((5, 5), 300, np.uint16)) == FLAT_DEPTH))

    def test_rgbd_is_red_green_blue_depth(self):
        bgr = np.zeros((4, 6, 3), np.uint8)
        bgr[..., 0], bgr[..., 1], bgr[..., 2] = 10, 20, 30
        depth = np.full((4, 6), 77, np.uint8)
        array = rgbd(bgr, depth)
        self.assertEqual(array.shape, (4, 6, 4))
        self.assertEqual(array[0, 0].tolist(), [30, 20, 10, 77])
        self.assertTrue(np.all(rgbd(bgr, None)[..., 3] == FLAT_DEPTH))

    def test_a_folder_without_run_info_is_not_a_depth_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                check_depth_folder(folder)
            (Path(folder) / RUN_INFO).write_text('{}')
            self.assertEqual(check_depth_folder(folder), Path(folder))
        with self.assertRaises(ValueError):
            check_depth_folder('')


class DepthDatasetTests(DepthFixture):
    def test_the_model_sees_red_green_blue_then_depth(self):
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        colour = self.sample(self.dataset(channels=3))['img']
        both = self.sample(self.dataset(channels=4))['img']
        self.assertEqual(tuple(colour.shape[:1]), (3,))
        self.assertEqual(tuple(both.shape[:1]), (4,))
        # The colour channels are exactly the colour-only sample's, in the same (RGB) order.
        self.assertTrue(torch.equal(both[:3], colour))
        # Depth is last, near = bright: the ramp's near (left) side is brighter than its far side.
        label = self.dataset().get_image_and_label(0)
        h, w = label['resized_shape']
        expected = load_depth8(self.depth, VIDEO, 'frame_000040', (w, h))
        top, left = (192 - h) // 2, (192 - w) // 2
        self.assertTrue(np.array_equal(both[3, top:top + h, left:left + w].numpy(), expected))
        self.assertGreater(int(both[3, top + h // 2, left + 2]), int(both[3, top + h // 2, left + w - 3]))

    def test_letterbox_padding_is_flat_grey_in_depth(self):
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        sample = self.sample(self.dataset())['img']
        h, w = self.dataset().get_image_and_label(0)['resized_shape']
        top = (192 - h) // 2
        self.assertGreater(top, 0)
        self.assertTrue(torch.all(sample[:, :top] == FLAT_DEPTH))
        self.assertTrue(torch.all(sample[:, top + h:] == FLAT_DEPTH))

    def test_affine_borders_are_flat_grey_in_depth(self):
        depth = np.full((60, 80), 1000, np.uint16)
        depth[:10, :10] = 60000  # 2% far pixels (over the 99th percentile): everything else scales to 255
        self.write_frame(VIDEO, 'frame_000040', colour=10, depth=depth)
        dataset = self.dataset(augment=True, translate=0.4, degrees=30.0)
        border_seen = 0
        for seed in range(6):
            image = self.sample(dataset, seed=seed)['img'].numpy()
            border = np.all(image[:3] == 114, axis=0)  # the frame itself is 10 in every colour channel
            border_seen += int(border.sum())
            self.assertTrue(np.all(image[3][border] == FLAT_DEPTH))
            # Inside the frame depth is near (255), apart from the far corner and its blend.
            self.assertGreater(np.mean(image[3][image[0] == 10] == 255), 0.9)
        self.assertGreater(border_seen, 0)

    def test_colour_augmentation_leaves_depth_alone(self):
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        plain = self.sample(self.dataset(augment=True), seed=3)['img']
        coloured = self.sample(self.dataset(augment=True, hsv_h=0.5, hsv_s=0.9, hsv_v=0.9), seed=3)['img']
        self.assertFalse(torch.equal(plain[:3], coloured[:3]))
        self.assertTrue(torch.equal(plain[3], coloured[3]))

    def test_frames_without_usable_depth_get_a_flat_channel(self):
        self.write_frame(VIDEO, 'frame_000001')  # no depth file
        self.write_frame('bumblebox-19_2026-02-22_17_40_05', 'frame_000002', depth=self.ramp_depth())
        (self.depth / UNUSABLE_VIDEOS).write_text('# out of focus\nbumblebox-19_2026-02-22_17_40_05\n')
        dataset = self.dataset()
        self.assertEqual(dataset.flat_depth_frames, 2)
        for index in range(2):
            self.assertTrue(torch.all(self.sample(dataset, index)['img'][3] == FLAT_DEPTH))

    def test_frame_names_come_from_the_label_file_or_the_image_name(self):
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        sidecar = next((self.data / 'labels/train').glob('*.json'))
        record = json.loads(sidecar.read_text())
        self.assertEqual((record['video'], record['frame']), (VIDEO, 'frame_000040'))
        del record['frame']
        sidecar.write_text(json.dumps(record))
        label = self.dataset().labels[0]
        self.assertEqual((label['video'], label['frame']), (VIDEO, 'frame_000040'))

    def test_dataset_yaml_must_agree_with_the_depth_folder(self):
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        data = {'mask_format': 'bumblebox-coco-rle-v1', 'channels': 4}
        args = self.args()
        with self.assertRaises(ValueError):
            build_raster_dataset(args, str(self.data / 'images/train'), 1, data, 'val')
        with self.assertRaises(ValueError):
            build_raster_dataset(args, str(self.data / 'images/train'), 1,
                                 {**data, 'channels': 3, 'depth_root': str(self.depth)}, 'val')
        dataset = build_raster_dataset(args, str(self.data / 'images/train'), 1,
                                       {**data, 'depth_root': str(self.depth)}, 'val')
        self.assertEqual(dataset.channels, 4)

    def test_dataset_yaml_says_how_the_depth_input_starts(self):
        from training.yolo_trainer import YOLOTrainingWorker
        self.write_frame(VIDEO, 'frame_000040', depth=self.ramp_depth())
        worker = YOLOTrainingWorker(self.root, {'depth_root': str(self.depth)})
        self.assertEqual(worker._depth_settings(str(self.depth), self.data)['depth_start'], 'zero')
        worker.config['depth_start'] = 'colour_mean'
        self.assertEqual(worker._depth_settings(str(self.depth), self.data)['depth_start'], 'colour_mean')
        worker.config['depth_start'] = 'random'
        with self.assertRaisesRegex(ValueError, 'depth start'):
            worker._depth_settings(str(self.depth), self.data)


class DepthModelTests(unittest.TestCase):
    @staticmethod
    def colour_model():
        torch.manual_seed(0)
        model = SegmentationModel('yolov8n-seg.yaml', nc=1, ch=3, verbose=False)
        # Non-trivial batch-norm statistics, as a trained model has.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.1, 0.1)
                module.running_var.uniform_(0.5, 1.5)
        return model.eval()

    def test_a_widened_model_starts_as_the_colour_model_it_loads(self):
        from training.precision import PrecisionSegmentationTrainer
        start = self.colour_model()
        trainer = PrecisionSegmentationTrainer.__new__(PrecisionSegmentationTrainer)
        trainer.data = {'nc': 1, 'channels': 4}
        widened = trainer.get_model(cfg=deepcopy(start.yaml), weights=start, verbose=False).eval()
        self.assertEqual(input_channels(widened), 4)
        self.assertTrue(torch.all(widened.model[0].conv.weight[:, 3] == 0))
        self.assertTrue(torch.equal(widened.model[0].conv.weight[:, :3], start.model[0].conv.weight))
        colour = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            expected = list(tensors(start(colour)))
            for depth in (torch.zeros(1, 1, 64, 64), torch.rand(1, 1, 64, 64)):
                got = list(tensors(widened(torch.cat([colour, depth], 1))))
                self.assertEqual(len(got), len(expected))
                for a, b in zip(got, expected):
                    self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_a_widened_model_can_start_depth_from_the_colour_filters(self):
        from training.precision import PrecisionSegmentationTrainer
        start = self.colour_model()
        trainer = PrecisionSegmentationTrainer.__new__(PrecisionSegmentationTrainer)
        trainer.data = {'nc': 1, 'channels': 4, 'depth_start': 'colour_mean'}
        widened = trainer.get_model(cfg=deepcopy(start.yaml), weights=start, verbose=False).eval()
        colour = start.model[0].conv.weight
        weight = widened.model[0].conv.weight
        self.assertTrue(torch.equal(weight[:, :3], colour))
        self.assertTrue(torch.allclose(weight[:, 3], colour.mean(dim=1)))
        self.assertGreater(float(weight[:, 3].abs().sum()), 0)
        # The model now responds to depth.
        image = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            flat = list(tensors(widened(torch.cat([image, torch.zeros(1, 1, 64, 64)], 1))))
            ramp = list(tensors(widened(torch.cat([image, torch.rand(1, 1, 64, 64)], 1))))
        self.assertFalse(all(torch.allclose(a, b, atol=1e-5) for a, b in zip(flat, ramp)))

    def test_an_unknown_depth_start_is_refused(self):
        start = self.colour_model()
        widened = SegmentationModel(deepcopy(start.yaml), nc=1, ch=4, verbose=False)
        with self.assertRaisesRegex(ValueError, 'depth start'):
            start_new_inputs(widened, 3, 'random')

    def test_start_new_inputs_leaves_a_colour_model_alone(self):
        model = self.colour_model()
        before = model.model[0].conv.weight.clone()
        for how in ('zero', 'colour_mean'):
            self.assertEqual(start_new_inputs(model, 3, how), 0)
        self.assertTrue(torch.equal(model.model[0].conv.weight, before))

    def test_checkpoints_of_depth_models_record_the_depth_input(self):
        from training.precision import PrecisionSegmentationTrainer
        trainer = PrecisionSegmentationTrainer.__new__(PrecisionSegmentationTrainer)
        trainer.data = {'channels': 3}
        self.assertIsNone(trainer.depth_input_record())
        trainer.data = {'channels': 4, 'depth_root': '/depth'}
        record = trainer.depth_input_record()
        self.assertEqual(record['channel_order'], ['R', 'G', 'B', 'depth'])
        self.assertEqual(record['folder'], '/depth')
        self.assertEqual(record['flat_value'], FLAT_DEPTH)

    def test_only_callers_that_add_depth_may_load_a_depth_model(self):
        from core.gpu import DepthModelNotSupported, place_model
        colour = YOLO('yolov8n-seg.yaml')
        self.assertIs(place_model(colour), colour)
        depth = YOLO('yolov8n-seg.yaml')
        depth.model.yaml['channels'] = 4
        with self.assertRaises(DepthModelNotSupported):
            place_model(depth)
        self.assertIs(place_model(depth, allow_depth=True), depth)


class StartFromTests(unittest.TestCase):
    def check(self, channels, depth_root):
        from training.yolo_trainer import YOLOTrainingWorker
        model = SegmentationModel('yolov8n-seg.yaml', nc=1, ch=channels, verbose=False)
        model.names = {0: 'bee'}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights' / 'best.pt'
            path.parent.mkdir()
            torch.save({'ema': model, 'epoch': 9, 'train_args': {'imgsz': 640}}, path)
            worker = YOLOTrainingWorker(folder, {'start_weights': str(path), 'model_type': 'bee',
                                                 'depth_root': depth_root})
            return worker._check_start_weights()

    def test_a_depth_model_needs_the_depth_channel(self):
        with self.assertRaisesRegex(ValueError, 'depth channel'):
            self.check(4, None)
        self.assertEqual(self.check(4, '/depth').epoch, 10)

    def test_a_colour_model_may_start_a_depth_model(self):
        self.assertEqual(self.check(3, '/depth').image_size, 640)
        self.assertEqual(self.check(3, None).image_size, 640)


class RunOnCurrentFrameTests(DepthFixture):
    def window(self, folder):
        return SimpleNamespace(_depth_folder_for=lambda model: folder)

    def test_a_depth_model_gets_red_green_blue_depth(self):
        from gui.main_window import MainWindow
        frames = self.root / 'frames' / VIDEO
        frames.mkdir(parents=True)
        bgr = np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        frame = frames / 'frame_000040.jpg'
        cv2.imwrite(str(frame), bgr, [cv2.IMWRITE_JPEG_QUALITY, 100])
        (self.depth / VIDEO).mkdir()
        cv2.imwrite(str(self.depth / VIDEO / 'frame_000040.png'), self.ramp_depth())
        model = YOLO('yolov8n-seg.yaml')
        model.model.yaml['channels'] = 4

        array, note = MainWindow._depth_model_input(self.window(self.depth), model, frame)
        read = cv2.imread(str(frame))
        self.assertIsNone(note)
        self.assertEqual(array.shape, (120, 160, 4))
        self.assertTrue(np.array_equal(array[..., :3], read[..., ::-1]))
        self.assertTrue(np.array_equal(array[..., 3], load_depth8(self.depth, VIDEO, 'frame_000040', (160, 120))))

        array, note = MainWindow._depth_model_input(self.window(None), model, frame)
        self.assertIn('flat depth', note)
        self.assertTrue(np.all(array[..., 3] == FLAT_DEPTH))

    def test_a_colour_model_is_given_the_frame_file_as_before(self):
        from gui.main_window import MainWindow
        self.assertEqual(MainWindow._depth_model_input(self.window(self.depth), YOLO('yolov8n-seg.yaml'),
                                                       self.root / 'missing.jpg'), (None, None))

    def test_the_depth_folder_comes_from_settings_then_the_checkpoint(self):
        from gui.main_window import MainWindow
        model = SimpleNamespace(ckpt={'bumblebox_depth': {'folder': str(self.depth)}})
        settings = SimpleNamespace(value=lambda key, default='': '')
        with patch('gui.main_window.QSettings', return_value=settings):
            self.assertEqual(MainWindow._depth_folder_for(None, model), self.depth)
            self.assertIsNone(MainWindow._depth_folder_for(None, SimpleNamespace(ckpt={})))
        other = self.root / 'other'
        other.mkdir()
        (other / RUN_INFO).write_text('{}')
        settings = SimpleNamespace(value=lambda key, default='': str(other))
        with patch('gui.main_window.QSettings', return_value=settings):
            self.assertEqual(MainWindow._depth_folder_for(None, model), other)


if __name__ == '__main__':
    unittest.main()
