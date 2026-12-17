"""Validation frames whose objects have boxes but no masks: counted each epoch, not scored for masks.

The segmentation export can train and score masks only where objects have them, so frames annotated with boxes
alone never reached training at all (in 2026_CV4E in December 2026: 125 of the 165 validation frames with bees,
2,514 bees). They still show whether a model finds the bees. Each epoch, after the usual validation, the model
being trained runs on them at Run on Current Frame's settings (confidence 0.5, NMS IoU 0.5, one class per box), and
each detection, most confident first, is matched to at most one annotated box of its class that it overlaps at
box IoU 0.5 or more. Found, false and missed go into results.csv, the training window and saved_models.json.
They do not choose best.pt or best_pq.pt, and early stopping does not watch them.

The export writes these frames to images/val_boxes and labels/val_boxes (BOX_FORMAT label files) and names the
folder in dataset.yaml under 'val_boxes'. Training frames with boxes only are still left out.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.build import build_dataloader
from ultralytics.utils import LOGGER, nms, ops
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import unwrap_model

from training.depth_channel import load_depth8, with_depth
from training.epoch_metrics import APP_CONFIDENCE, BOX_ONLY_FALSE_KEY, BOX_ONLY_FOUND_KEY, BOX_ONLY_MISSED_KEY
from training.panoptic_quality import APP_NMS_IOU
from training.raster_masks import RasterMaskDataset, build_raster_dataset, frame_of, label_sidecar

BOX_FORMAT = 'bumblebox-boxes-v1'
BOX_ONLY_SPLIT = 'val_boxes'  # folder under images/ and labels/, and the dataset.yaml key
MATCH_IOU = 0.5


def box_instance(bbox, class_id, width, height):
    """A label-file entry from a COCO box [x, y, w, h] in pixels: class and box as centre x, y, width, height,
    each a share of the frame's size. None for a box with no area inside the frame."""
    x, y, w, h = (float(v) for v in bbox)
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return {'cls': int(class_id),
            'bbox': [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height]}


def write_box_labels(path, shape, instances, video=None, frame=None):
    """Label file of a box-only frame. shape: (height, width); video and frame as write_mask_labels keeps them."""
    record = {'format': BOX_FORMAT, 'shape': list(shape), 'instances': instances}
    if video:
        record['video'] = str(video)
    if frame:
        record['frame'] = str(frame)
    with Path(path).open('w') as stream:
        json.dump(record, stream)


def box_only_folder(data):
    """The box-only frames' image folder named by dataset.yaml, or None when there is none or it is empty."""
    value = (data or {}).get(BOX_ONLY_SPLIT)
    if not value:
        return None
    folder = Path(value)
    if not folder.is_absolute():
        folder = Path(data.get('path') or '.') / folder
    return folder if folder.is_dir() and any(folder.iterdir()) else None


def count_objects(boxes, confidences, classes, true_boxes, true_classes, threshold=MATCH_IOU):
    """(found, false, missed) for one frame. boxes and true_boxes are x1, y1, x2, y2 in the same pixels.

    Most confident detection first, each takes the annotated box of its class it overlaps most among those not
    yet taken, if that overlap is at least `threshold`.
    """
    boxes, true_boxes = np.asarray(boxes, float).reshape(-1, 4), np.asarray(true_boxes, float).reshape(-1, 4)
    classes, true_classes = np.asarray(classes).reshape(-1), np.asarray(true_classes).reshape(-1)
    if not len(boxes) or not len(true_boxes):
        return 0, len(boxes), len(true_boxes)
    overlaps = box_iou(torch.as_tensor(boxes), torch.as_tensor(true_boxes)).numpy()
    taken = np.zeros(len(true_boxes), bool)
    found = 0
    for detection in np.argsort(-np.asarray(confidences, float).reshape(-1), kind='stable'):
        allowed = ~taken & (true_classes == classes[detection])
        if not allowed.any():
            continue
        candidates = np.where(allowed, overlaps[detection], -1.0)
        target = int(candidates.argmax())
        if candidates[target] >= threshold:
            taken[target] = True
            found += 1
    return found, len(boxes) - found, len(true_boxes) - found


class BoxOnlyDataset(RasterMaskDataset):
    """The box-only frames, loaded as validation loads frames (same resizing and letterbox, depth included)."""

    def get_labels(self):
        labels = []
        for image_path in self.im_files:
            sidecar = label_sidecar(image_path)
            with sidecar.open() as stream:
                record = json.load(stream)
            if record.get('format') != BOX_FORMAT:
                raise ValueError(f'Not a box-only label file: {sidecar}')
            instances = record['instances']
            video, frame = frame_of(image_path, record)
            labels.append(dict(
                im_file=image_path, shape=tuple(record['shape']),
                cls=np.array([r['cls'] for r in instances], dtype=np.float32).reshape(-1, 1),
                bboxes=np.array([r['bbox'] for r in instances], dtype=np.float32).reshape(-1, 4),
                segments=[], normalized=True, bbox_format='xywh', mask_sidecar=str(sidecar),
                video=video, frame=frame,
            ))
        return labels

    def build_transforms(self, hyp=None):
        return self._letterbox

    def load_image(self, i, rect_mode=True):
        """The frame resized as Run on Current Frame's prediction resizes it (Ultralytics' LetterBox): long side to
        imgsz, the other side rounded. Validation rounds it up instead, which for a 4056 x 3040 frame at 1920 gives
        1440 rows rather than 1439 and changes a few detections. Depth, when the run has it, as RasterMaskDataset."""
        image = imread(self.im_files[i], flags=self.cv2_flag)
        if image is None:
            raise FileNotFoundError(f'Image not found: {self.im_files[i]}')
        h0, w0 = image.shape[:2]
        ratio = min(self.imgsz / h0, self.imgsz / w0)
        size = (int(round(w0 * ratio)), int(round(h0 * ratio)))
        if size != (w0, h0):
            image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            image = image[..., None]
        if self.channels == 4:
            label = self.labels[i]
            depth = None
            if label['frame'] is not None:
                depth = load_depth8(self.depth_root, label['video'], label['frame'], size, self.depth_unusable)
            image = with_depth(image, depth)
        return image, (h0, w0), image.shape[:2]

    def _letterbox(self, label):
        """Pad the resized image as Run on Current Frame's prediction does (Ultralytics' LetterBox with auto=True):
        each side up to the next multiple of the stride, centred. Validation's batch shapes add half a stride more
        (1952 x 1472 rather than 1920 x 1472 for a 4032 x 3040 frame at 1920), which moves a few detections across
        confidence 0.5. Boxes follow, as shares of the padded image."""
        image = label['img']
        h, w = image.shape[:2]
        pad_h, pad_w = (self.imgsz - h) % self.stride, (self.imgsz - w) % self.stride
        top, bottom = round(pad_h / 2 - 0.1), round(pad_h / 2 + 0.1)
        left, right = round(pad_w / 2 - 0.1), round(pad_w / 2 + 0.1)
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                   value=(114,) * image.shape[2])
        height, width = image.shape[:2]
        boxes = np.asarray(label['bboxes'], dtype=np.float32).reshape(-1, 4).copy()
        boxes[:, 0] = (boxes[:, 0] * w + left) / width
        boxes[:, 1] = (boxes[:, 1] * h + top) / height
        boxes[:, 2] *= w / width
        boxes[:, 3] *= h / height
        classes = np.zeros((len(boxes), 1), np.float32) if self.single_cls else label['cls']
        # BGR to RGB; depth stays last, as RasterMaskDataset feeds it.
        image = image[..., ::-1] if image.shape[2] == 3 else image[..., [2, 1, 0, *range(3, image.shape[2])]]
        return dict(
            img=torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            cls=torch.as_tensor(classes, dtype=torch.float32).reshape(-1, 1),
            bboxes=torch.from_numpy(boxes), batch_idx=torch.zeros(len(boxes)), im_file=label['im_file'],
            ori_shape=label['ori_shape'], resized_shape=(h, w), ratio_pad=(label['ratio_pad'], (left, top)),
        )


class BoxOnlyFrames:
    """The run's box-only validation frames, read once, counted with the model of each epoch."""

    def __init__(self, folder, args, data, stride=32):
        self.dataset = build_raster_dataset(args, str(folder), 1, data, 'val', stride, dataset=BoxOnlyDataset)
        self.loader = build_dataloader(self.dataset, 1, args.workers, shuffle=False, rank=-1, pin_memory=False)
        self.frames = len(self.dataset)
        self.objects = int(sum(len(label['cls']) for label in self.dataset.labels))
        self.single_cls = bool(args.single_cls)
        self.agnostic = bool(args.single_cls or getattr(args, 'agnostic_nms', False))
        self.max_det = args.max_det

    @classmethod
    def for_validator(cls, validator, model):
        """The frames dataset.yaml names, or None. model: the one being validated (for its stride)."""
        folder = box_only_folder(validator.data)
        if folder is None:
            return None
        stride = max(int(unwrap_model(model).stride.max()), 32)
        return cls(folder, validator.args, validator.data, stride)

    def predictions(self, model, images, nc, end2end=False):
        """What Run on Current Frame keeps, per image: rows of x1, y1, x2, y2, confidence, class."""
        preds = model(images)
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds
        raw = raw[0] if isinstance(raw, (list, tuple)) else raw
        return nms.non_max_suppression(raw, APP_CONFIDENCE, APP_NMS_IOU, nc=nc, multi_label=False,
                                       agnostic=self.agnostic, max_det=self.max_det, end2end=end2end)

    def count(self, model, device, nc, end2end=False):
        """{key: number} of objects found, false and missed over all the frames, at full precision."""
        started = time.time()
        found = false = missed = 0
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for batch in self.loader:
                    images = batch['img'].to(device).float() / 255
                    height, width = images.shape[2:]
                    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
                    for index, rows in enumerate(self.predictions(model, images, nc, end2end)):
                        mine = batch['batch_idx'] == index
                        true_boxes = ops.xywh2xyxy(batch['bboxes'][mine]) * scale
                        rows = rows.detach().float().cpu()
                        classes = torch.zeros(len(rows)) if self.single_cls else rows[:, 5]
                        counts = count_objects(rows[:, :4].numpy(), rows[:, 4].numpy(), classes.numpy(),
                                               true_boxes.numpy(), batch['cls'][mine].reshape(-1).numpy())
                        found, false, missed = found + counts[0], false + counts[1], missed + counts[2]
        finally:
            model.train(was_training)
        LOGGER.info(f'Box-only validation frames ({self.frames}): {found} of {self.objects} objects found, '
                    f'{false} false, at confidence {APP_CONFIDENCE} ({time.time() - started:.0f} s)')
        return {BOX_ONLY_FOUND_KEY: float(found), BOX_ONLY_FALSE_KEY: float(false), BOX_ONLY_MISSED_KEY: float(missed)}
