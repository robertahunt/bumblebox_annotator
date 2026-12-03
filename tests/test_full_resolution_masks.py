"""Mask scoring at the frame's own size (training/full_resolution_masks.py)."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from training.full_resolution_masks import FrameMasks, mask_iou_at_frame_size, scoring_device
from training.raster_masks import mask_record, write_mask_labels


def full_frame_masks(proto, coefficients, boxes, frame_shape, ratio_pad, input_shape):
    """Every predicted mask drawn over the whole frame, the slow and obvious way."""
    (gain_h, gain_w), (left, top) = ratio_pad
    height, width = frame_shape
    _, cells_h, cells_w = proto.shape
    ys = ((torch.arange(height) + 0.5) * gain_h + top) / (input_shape[0] / cells_h) - 0.5
    xs = ((torch.arange(width) + 0.5) * gain_w + left) / (input_shape[1] / cells_w) - 0.5
    grid = torch.stack(torch.meshgrid(xs / (cells_w - 1) * 2 - 1, ys / (cells_h - 1) * 2 - 1, indexing='xy'), -1)
    logits = torch.einsum('nc,chw->nhw', coefficients, proto)
    values = F.grid_sample(logits[:, None], grid[None].expand(len(logits), -1, -1, -1), mode='bilinear',
                           padding_mode='border', align_corners=True)[:, 0]
    columns, rows = torch.arange(width)[None, None, :], torch.arange(height)[None, :, None]
    x1 = (boxes[:, 0] - left) / gain_w
    x2 = (boxes[:, 2] - left) / gain_w
    y1 = (boxes[:, 1] - top) / gain_h
    y2 = (boxes[:, 3] - top) / gain_h
    inside = ((columns >= x1[:, None, None]) & (columns < x2[:, None, None])
              & (rows >= y1[:, None, None]) & (rows < y2[:, None, None]))
    return (values > 0) & inside


def iou_matrix(annotated, predicted):
    a = annotated.reshape(len(annotated), -1).float()
    p = predicted.reshape(len(predicted), -1).float()
    overlap = a @ p.T
    union = a.sum(1)[:, None] + p.sum(1)[None, :] - overlap
    return torch.where(union > 0, overlap / union.clamp(min=1), torch.zeros_like(union))


def blobs(shape, count, seed):
    generator = np.random.default_rng(seed)
    masks = []
    for _ in range(count):
        mask = np.zeros(shape, np.uint8)
        centre = (int(generator.integers(0, shape[1])), int(generator.integers(0, shape[0])))
        axes = (int(generator.integers(4, 20)), int(generator.integers(3, 12)))
        cv2.ellipse(mask, centre, axes, int(generator.integers(0, 180)), 0, 360, 1, -1)
        masks.append(mask)
    return masks


class FullResolutionMaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def frame(self, shape, masks):
        path = Path(self.temp.name) / f'frame_{len(list(Path(self.temp.name).iterdir()))}.json'
        write_mask_labels(path, shape, [mask_record(m) for m in masks])
        return FrameMasks.read(path)

    def test_annotated_masks_are_drawn_exactly_even_where_they_overlap(self):
        shape = (90, 120)
        masks = blobs(shape, 25, seed=1)
        frame = self.frame(shape, masks)
        layers, areas = frame.targets(range(len(masks)), 'cpu')
        self.assertGreater(layers.shape[0], 1)  # some of them overlap
        for number, mask in enumerate(masks, start=1):
            drawn = (layers == number).any(0).numpy()
            self.assertTrue(np.array_equal(drawn, mask.astype(bool)))
            self.assertEqual(areas[number - 1].item(), mask.sum())

    def test_matches_drawing_every_mask_over_the_whole_frame(self):
        generator = torch.Generator().manual_seed(0)
        cases = [  # frame shape, network input shape, gains (h, w), padding (left, top)
            ((97, 131), (96, 128), (95 / 97, 128 / 131), (0, 0)),
            ((97, 131), (128, 160), (95 / 97, 128 / 131), (16, 16)),   # validation letterbox padding
            ((150, 110), (96, 64), (88 / 150, 64 / 110), (0, 4)),     # reduced, portrait
        ]
        for frame_shape, input_shape, gains, pad in cases:
            with self.subTest(frame=frame_shape, input=input_shape):
                masks = blobs(frame_shape, 12, seed=frame_shape[0])
                frame = self.frame(frame_shape, masks)
                layers, areas = frame.targets(range(len(masks)), 'cpu')
                proto = torch.randn((8, input_shape[0] // 4, input_shape[1] // 4), generator=generator)
                coefficients = torch.randn((40, 8), generator=generator)
                corner = torch.rand((40, 2), generator=generator) * torch.tensor([input_shape[1], input_shape[0]])
                size = torch.rand((40, 2), generator=generator) * 40 + 1
                boxes = torch.cat([corner - 5, corner + size], 1)  # some cross the frame's edges
                boxes[3] = torch.tensor([0, 0, input_shape[1], input_shape[0]])  # one over the whole input
                ratio_pad = (gains, pad)
                fast = mask_iou_at_frame_size(proto, coefficients, boxes, layers, areas, ratio_pad, input_shape,
                                              pixel_budget=2000)  # several chunks
                slow = iou_matrix(torch.from_numpy(np.stack(masks)).bool(),
                                  full_frame_masks(proto, coefficients, boxes, frame_shape, ratio_pad, input_shape))
                self.assertEqual(fast.shape, (len(masks), len(boxes)))
                self.assertGreater(int((slow > 0).sum()), 10)
                torch.testing.assert_close(fast, slow, atol=1e-6, rtol=0)

    def test_targets_follow_the_validation_order(self):
        shape = (60, 80)
        masks = blobs(shape, 6, seed=3)
        frame = self.frame(shape, masks)
        layers, areas = frame.targets([4, 1], 'cpu')
        self.assertEqual(areas.tolist(), [masks[4].sum(), masks[1].sum()])
        self.assertTrue(np.array_equal((layers == 1).any(0).numpy(), masks[4].astype(bool)))

    def test_masks_are_scored_on_an_nvidia_card_or_the_cpu_never_an_apple_gpu(self):
        self.assertEqual(scoring_device(torch.device('cuda', 0)), torch.device('cuda', 0))
        self.assertEqual(scoring_device('mps'), torch.device('cpu'))
        self.assertEqual(scoring_device(torch.device('mps', 0)), torch.device('cpu'))
        self.assertEqual(scoring_device('cpu'), torch.device('cpu'))

    def test_no_detections_or_no_targets(self):
        frame = self.frame((40, 40), blobs((40, 40), 3, seed=5))
        layers, areas = frame.targets(range(3), 'cpu')
        proto = torch.randn((8, 10, 10))
        empty = mask_iou_at_frame_size(proto, torch.zeros((0, 8)), torch.zeros((0, 4)), layers, areas,
                                       ((1.0, 1.0), (0, 0)), (40, 40))
        self.assertEqual(empty.shape, (3, 0))


class ValidatorTests(unittest.TestCase):
    def test_validation_scores_masks_at_frame_size_with_plots_on(self):
        """The app validates with plots on; Ultralytics' confusion matrix then filters every detection entry."""
        from ultralytics import YOLO

        from training.raster_masks import MASK_FORMAT, RasterSegmentationValidator

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ('images/val', 'labels/val'):
                (root / split).mkdir(parents=True)
            for index, shape in enumerate([(150, 200), (120, 160)]):
                generator = np.random.default_rng(index)
                cv2.imwrite(str(root / 'images/val' / f'frame_{index}.png'),
                            generator.integers(0, 255, (*shape, 3), dtype=np.uint8))
                write_mask_labels(root / 'labels/val' / f'frame_{index}.json', shape,
                                  [mask_record(m) for m in blobs(shape, 5, seed=index)])
            (root / 'data.yaml').write_text(f'path: {root}\ntrain: images/val\nval: images/val\nnc: 1\n'
                                            f'names:\n  0: bee\nmask_format: {MASK_FORMAT}\n')
            torch.manual_seed(0)
            model = YOLO('yolov8n-seg.yaml').model  # untrained: plenty of low-confidence detections
            scored = []

            class Counting(RasterSegmentationValidator):
                def _process_batch(self, preds, batch):
                    scored.append(preds['cls'].shape[0])
                    return super()._process_batch(preds, batch)

            validator = Counting(args=dict(data=str(root / 'data.yaml'), imgsz=128, batch=1, device='cpu',
                                           plots=True, conf=0.0, save_json=False, overlap_mask=False,
                                           project=str(root / 'runs'), name='val', verbose=False))
            validator(model=model)
            self.assertEqual(len(scored), 2)
            self.assertTrue(all(count > 0 for count in scored))
            self.assertEqual(len(validator.frame_masks), 2)  # both frames' annotations read at full size
            self.assertTrue(np.isfinite(validator.metrics.seg.map))


if __name__ == '__main__':
    unittest.main()
