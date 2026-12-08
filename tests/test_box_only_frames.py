"""Validation frames with boxes only: export, loading as Run on Current Frame loads them, and counting."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox

from training.box_only_frames import (BOX_FORMAT, BOX_ONLY_SPLIT, BoxOnlyFrames, box_instance, box_only_folder,
                                      count_objects, write_box_labels)
from training.epoch_metrics import BOX_ONLY_FALSE_KEY, BOX_ONLY_FOUND_KEY, BOX_ONLY_MISSED_KEY
from training.raster_masks import MASK_FORMAT
from training.yolo_trainer import YOLOTrainingWorker


def test_each_annotated_box_is_found_once_most_confident_detection_first():
    true_boxes = [[0, 0, 10, 10], [20, 0, 30, 10]]
    detections = [[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [50, 50, 60, 60]]
    # The second detection also overlaps the first bee, but the more confident one takes it: a false detection.
    assert count_objects(detections, [0.6, 0.9, 0.7, 0.8], [0, 0, 0, 0], true_boxes, [0, 0]) == (2, 2, 0)


def test_a_match_needs_box_iou_of_one_half_and_the_same_class():
    true_boxes = [[0, 0, 10, 10]]
    assert count_objects([[0, 0, 10, 20]], [0.9], [0], true_boxes, [0]) == (1, 0, 0)  # IoU exactly 0.5
    assert count_objects([[0, 0, 10, 21]], [0.9], [0], true_boxes, [0]) == (0, 1, 1)
    assert count_objects([[0, 0, 10, 10]], [0.9], [1], true_boxes, [0]) == (0, 1, 1)


def test_nothing_detected_or_nothing_annotated():
    assert count_objects([], [], [], [[0, 0, 10, 10]], [0]) == (0, 0, 1)
    assert count_objects([[0, 0, 10, 10]], [0.9], [0], [], []) == (0, 1, 0)


def test_a_box_is_kept_as_shares_of_the_frame_and_clipped_to_it():
    assert box_instance([10, 20, 30, 40], 0, 100, 200) == {'cls': 0, 'bbox': [0.25, 0.2, 0.3, 0.2]}
    assert box_instance([-10, 0, 20, 10], 2, 100, 100)['bbox'] == [0.05, 0.05, 0.1, 0.1]
    assert box_instance([200, 0, 20, 10], 0, 100, 100) is None


def coco_file(path, frames):
    """frames: [(image file, [(category, bbox, has mask)])]."""
    images, annotations = [], []
    square = [[10, 10, 30, 10, 30, 30, 10, 30]]
    for image_id, (file_name, objects) in enumerate(frames, 1):
        images.append({'id': image_id, 'file_name': file_name, 'width': 64, 'height': 48})
        for category, bbox, masked in objects:
            annotations.append({'id': len(annotations) + 1, 'image_id': image_id, 'category_id': category,
                                'bbox': bbox, 'area': bbox[2] * bbox[3], 'iscrowd': 0,
                                **({'segmentation': square} if masked else {})})
    path.write_text(json.dumps({'images': images, 'annotations': annotations,
                                'categories': [{'id': 1, 'name': 'bee'}, {'id': 2, 'name': 'hive'}]}))


def test_the_export_keeps_validation_frames_with_boxes_only_apart(tmp_path):
    project = tmp_path / 'project'
    frames = project / 'frames' / 'col_40-2021-06-25_05-04-01'
    frames.mkdir(parents=True)
    for index in range(4):
        cv2.imwrite(str(frames / f'frame_{index:06d}.jpg'), np.full((48, 64, 3), 100, np.uint8))
    name = 'frames/col_40-2021-06-25_05-04-01/frame_{:06d}.jpg'
    contents = [(name.format(0), [(1, [10, 10, 20, 20], True)]),                       # masked: validation
                (name.format(1), [(1, [5, 6, 10, 12], False), (1, [30, 20, 8, 8], False)]),  # boxes only
                (name.format(2), [(2, [0, 0, 64, 48], False)]),                       # no bee at all
                (name.format(3), [])]
    for split in ('train', 'val'):
        (project / 'annotations/coco' / split).mkdir(parents=True)
        coco_file(project / 'annotations/coco' / split / 'col_40-2021-06-25_05-04-01.json', contents)
    worker = YOLOTrainingWorker(project, {'model_type': 'bee'})
    output, dataset_yaml = worker._prepare_yolo_dataset()

    data = yaml.safe_load(dataset_yaml.read_text())
    assert data[BOX_ONLY_SPLIT] == f'images/{BOX_ONLY_SPLIT}'
    stem = 'col_40-2021-06-25_05-04-01_frame_{:06d}'
    assert sorted(p.name for p in (output / 'images/val').iterdir()) == [stem.format(0) + '.jpg']
    assert sorted(p.name for p in (output / 'images/train').iterdir()) == [stem.format(0) + '.jpg']
    assert sorted(p.name for p in (output / 'images' / BOX_ONLY_SPLIT).iterdir()) == [stem.format(1) + '.jpg']
    record = json.loads((output / 'labels' / BOX_ONLY_SPLIT / (stem.format(1) + '.json')).read_text())
    assert record['format'] == BOX_FORMAT and record['shape'] == [48, 64]
    assert (record['video'], record['frame']) == ('col_40-2021-06-25_05-04-01', 'frame_000001')
    assert record['instances'] == [{'cls': 0, 'bbox': [10 / 64, 12 / 48, 10 / 64, 12 / 48]},
                                   {'cls': 0, 'bbox': [34 / 64, 24 / 48, 8 / 64, 8 / 48]}]
    assert box_only_folder({**data, 'path': str(output)}) == output / 'images' / BOX_ONLY_SPLIT
    assert worker.box_only_frames == 1


def test_without_box_only_frames_dataset_yaml_names_none(tmp_path):
    assert box_only_folder({'path': str(tmp_path)}) is None
    (tmp_path / 'images' / BOX_ONLY_SPLIT).mkdir(parents=True)
    assert box_only_folder({'path': str(tmp_path), BOX_ONLY_SPLIT: f'images/{BOX_ONLY_SPLIT}'}) is None  # empty


@pytest.fixture
def box_frames(tmp_path):
    """One 4056 x 3040 frame (the 2021 size whose height validation rounds differently) with one dark bee."""
    images, labels = tmp_path / 'images' / BOX_ONLY_SPLIT, tmp_path / 'labels' / BOX_ONLY_SPLIT
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    image = np.full((3040, 4056, 3), 200, np.uint8)
    image[1000:1400, 2000:2600] = 20
    cv2.imwrite(str(images / 'col_41-2021-07-21_03-42-01_frame_000000.png'), image)
    write_box_labels(labels / 'col_41-2021-07-21_03-42-01_frame_000000.json', (3040, 4056),
                     [box_instance([2000, 1000, 600, 400], 0, 4056, 3040)], video='col_41-2021-07-21_03-42-01',
                     frame='frame_000000')
    data = {'path': str(tmp_path), BOX_ONLY_SPLIT: f'images/{BOX_ONLY_SPLIT}', 'names': {0: 'bee'}, 'nc': 1,
            'mask_format': MASK_FORMAT}
    args = get_cfg(overrides={'imgsz': 1920, 'workers': 0, 'task': 'segment'})
    return BoxOnlyFrames(box_only_folder(data), args, data), image


def test_frames_are_resized_and_padded_as_run_on_current_frame_does(box_frames):
    frames, image = box_frames
    sample = frames.dataset[0]
    expected = LetterBox((1920, 1920), auto=True, stride=32)(image=image)[..., ::-1]  # as prediction feeds it, RGB
    assert tuple(sample['img'].shape) == (3, 1440, 1920)  # 1439 rows (rounded) plus one of padding
    assert sample['resized_shape'] == (1439, 1920)
    np.testing.assert_array_equal(sample['img'].permute(1, 2, 0).numpy(), expected)
    # The box lands on the dark rectangle: x 2000-2600, y 1000-1400 at the frame's size
    x, y, w, h = (sample['bboxes'][0] * torch.tensor([1920, 1440, 1920, 1440])).tolist()
    across, down = 1920 / 4056, 1439 / 3040  # each side's own scale, as the pixels were resized
    assert x - w / 2 == pytest.approx(2000 * across, abs=0.01)
    assert y - h / 2 == pytest.approx(1000 * down, abs=0.01)  # no padding above (top 0, bottom 1)
    assert (w, h) == (pytest.approx(600 * across, abs=0.01), pytest.approx(400 * down, abs=0.01))


class OneDetection(torch.nn.Module):
    """Stands in for a segmentation model: one box at the given input-pixel corners, with its confidence."""

    def __init__(self, corners, confidence):
        super().__init__()
        x1, y1, x2, y2 = corners
        column = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, confidence, *[0.0] * 32]
        self.register_buffer('raw', torch.tensor(column)[None, :, None])
        self.stride = torch.tensor([32.0])
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        return self.raw.expand(len(images), -1, -1), None


def test_counting_uses_what_run_on_current_frame_keeps(box_frames):
    frames, _ = box_frames
    scale = 1920 / 4056
    on_the_bee = [2000 * scale, 1000 * scale, 2600 * scale, 1400 * scale]
    assert frames.count(OneDetection(on_the_bee, 0.9), torch.device('cpu'), nc=1) == {
        BOX_ONLY_FOUND_KEY: 1.0, BOX_ONLY_FALSE_KEY: 0.0, BOX_ONLY_MISSED_KEY: 0.0}
    # Below confidence 0.5 the app does not show it: the bee is missed, nothing is false
    assert frames.count(OneDetection(on_the_bee, 0.4), torch.device('cpu'), nc=1) == {
        BOX_ONLY_FOUND_KEY: 0.0, BOX_ONLY_FALSE_KEY: 0.0, BOX_ONLY_MISSED_KEY: 1.0}
    elsewhere = [0, 0, 100, 100]
    model = OneDetection(elsewhere, 0.9).train()
    assert frames.count(model, torch.device('cpu'), nc=1) == {
        BOX_ONLY_FOUND_KEY: 0.0, BOX_ONLY_FALSE_KEY: 1.0, BOX_ONLY_MISSED_KEY: 1.0}
    assert model.training  # left as it was found
