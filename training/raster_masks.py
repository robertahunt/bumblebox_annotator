"""Lossless instance labels for Ultralytics segmentation training and validation.

YOLO TXT polygons cannot encode holes or disconnected regions of one instance.
JSON sidecars contain COCO RLE masks; the model and checkpoint format are unchanged.
"""

import json
from copy import copy
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from scipy import ndimage
from ultralytics.data.augment import RandomHSV
from ultralytics.data.base import BaseDataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, nms, ops
from ultralytics.utils.torch_utils import unwrap_model

from core.coco_masks import encode_mask, segmentation_rle
from training.depth_channel import FLAT_DEPTH, check_depth_folder, depth_file, load_depth8, unusable_videos, with_depth
from training.epoch_metrics import APP_CONFIDENCE
from training.full_resolution_masks import FrameMasks, mask_iou_at_frame_size, scoring_device
from training.panoptic_quality import APP_NMS_IOU, PanopticTally, group_of
from training.precision import PrecisionSegmentationTrainer, PrecisionSegmentationValidator, require_finite


MASK_FORMAT = 'bumblebox-coco-rle-v1'


def mask_record(mask, class_id=0):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return {
        'cls': int(class_id),
        'bbox': [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h],
        'segmentation': encode_mask(mask),
    }


def write_mask_labels(path, shape, instances, video=None, frame=None):
    """video: the frame's video name, kept so validation can score each colony (training/panoptic_quality.py).
    frame: the frame file's name without extension (frame_NNNNNN), kept so its depth map can be found."""
    record = {'format': MASK_FORMAT, 'shape': list(shape), 'instances': instances}
    if video:
        record['video'] = str(video)
    if frame:
        record['frame'] = str(frame)
    with Path(path).open('w') as stream:
        json.dump(record, stream)


def raster_training_options():
    # These transforms use polygon-only Ultralytics code. Do not silently apply
    # them to images while leaving the raster labels unchanged.
    return dict(overlap_mask=False, mosaic=0.0, mixup=0.0, cutmix=0.0,
                copy_paste=0.0, perspective=0.0, erasing=0.0, close_mosaic=0,
                multi_scale=False)


def grid_mask(layer, label, rows, cols, ratio, grid_shape):
    """One instance's mask on the model's mask grid: a cell is inside when at least half of its pixels are.

    layer: a label image at the network input's size; label: this instance's number in it; rows, cols: the
    instance's box (slices); ratio: input pixels per grid cell (mask_ratio).

    Cell (r, c) stands for input pixels [ratio * r, ratio * (r + 1)) x [ratio * c, ratio * (c + 1)); the model's
    masks are drawn back to full size that way, so these targets sit on the annotation. Taking each block's
    top-left pixel instead (cv2.INTER_NEAREST) put the targets 1.5 input pixels down and to the right, and
    models trained on them drew every mask that much off.
    """
    grid_h, grid_w = grid_shape
    top, left = rows.start // ratio, cols.start // ratio
    bottom, right = min(-(-rows.stop // ratio), grid_h), min(-(-cols.stop // ratio), grid_w)
    target = np.zeros(grid_shape, np.uint8)
    if bottom > top and right > left:
        block = layer[top * ratio:bottom * ratio, left * ratio:right * ratio] == label
        covered = block.reshape(bottom - top, ratio, right - left, ratio).sum(axis=(1, 3))
        target[top:bottom, left:right] = 2 * covered >= ratio * ratio
    return target


def label_sidecar(image_path):
    """The label file of an exported frame: images/<split>/<name>.jpg -> labels/<split>/<name>.json."""
    image = Path(image_path)
    return image.parent.parent.parent / 'labels' / image.parent.name / f'{image.stem}.json'


def frame_of(image_path, record):
    """(video, frame name) of an exported frame: from its label file, else from its name <video>_frame_NNNNNN."""
    stem = Path(image_path).stem
    video, frame = record.get('video'), record.get('frame')
    if frame is None and '_frame_' in stem:
        head, number = stem.rsplit('_frame_', 1)
        video, frame = video or head, f'frame_{number}'
    return video, frame


class RasterMaskDataset(BaseDataset):
    """channels=4 adds each frame's depth map as a fourth channel (training/depth_channel.py), read from
    depth_root; with 3 channels it is the plain colour dataset."""
    collate_fn = staticmethod(YOLODataset.collate_fn)

    def __init__(self, *args, depth_root=None, **kwargs):
        # Set before BaseDataset.__init__, which reads the labels.
        self.depth_root = Path(depth_root) if depth_root else None
        self.depth_unusable = unusable_videos(depth_root) if depth_root else frozenset()
        super().__init__(*args, **kwargs)
        if self.channels == 4:
            flat = sum(1 for label in self.labels if not self._has_depth(label))
            self.flat_depth_frames = flat
            LOGGER.info(f'{self.prefix}depth for {len(self.labels) - flat} of {len(self.labels)} frames; '
                        f'{flat} get a flat depth channel ({FLAT_DEPTH})')

    def _has_depth(self, label):
        return (label['video'] not in self.depth_unusable and label['frame'] is not None
                and depth_file(self.depth_root, label['video'], label['frame']).is_file())

    def get_labels(self):
        labels = []
        for image_path in self.im_files:
            sidecar = label_sidecar(image_path)
            with sidecar.open() as stream:
                record = json.load(stream)
            if record.get('format') != MASK_FORMAT:
                raise ValueError(f'Unsupported raster label format: {sidecar}')
            instances = record['instances']
            video, frame = frame_of(image_path, record)
            labels.append(dict(
                im_file=image_path, shape=tuple(record['shape']),
                cls=np.array([r['cls'] for r in instances], dtype=np.float32).reshape(-1, 1),
                bboxes=np.array([r['bbox'] for r in instances], dtype=np.float32).reshape(-1, 4),
                segments=[], normalized=True, bbox_format='xywh',
                mask_sidecar=str(sidecar), video=video, frame=frame,
            ))
        return labels

    def load_image(self, i, rect_mode=True):
        """The colour image as Ultralytics loads and resizes it, plus depth at the same size with 4 channels."""
        image, original, resized = super().load_image(i, rect_mode)
        if self.channels != 4:
            return image, original, resized
        label = self.labels[i]
        depth = None
        if label['frame'] is not None:
            depth = load_depth8(self.depth_root, label['video'], label['frame'], (image.shape[1], image.shape[0]),
                                self.depth_unusable)
        return with_depth(image, depth), original, resized

    def build_transforms(self, hyp=None):
        if hyp.overlap_mask:
            raise ValueError('Raster masks require overlap_mask=False to preserve instance overlap')
        if getattr(hyp, 'classes', None) is not None:
            raise ValueError('Raster training datasets are already class-filtered at export')
        self.mask_ratio = max(1, int(hyp.mask_ratio))
        self.geometry = A.Compose([
            A.Affine(scale=(max(0.01, 1 - hyp.scale), 1 + hyp.scale),
                     translate_percent=(-hyp.translate, hyp.translate),
                     rotate=(-hyp.degrees, hyp.degrees), shear=(-hyp.shear, hyp.shear),
                     interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                     cval=114, cval_mask=0, mode=cv2.BORDER_CONSTANT, p=1.0),
            A.HorizontalFlip(p=hyp.fliplr), A.VerticalFlip(p=hyp.flipud),
        ]) if self.augment else None
        if self.geometry is not None and self.geometry.transforms[0].mask_interpolation != cv2.INTER_NEAREST:
            raise ValueError('Instance label images need nearest-neighbour sampling')
        self.hsv = RandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v)
        self.blur = A.Compose([
            A.Blur(blur_limit=(3, 15), p=0.15), A.MedianBlur(blur_limit=15, p=0.15),
        ]) if self.augment and hyp.augment else None
        return self._format_sample

    @staticmethod
    def _instance_layers(record):
        """Draw every instance mask into a few label images at the label file's size.

        One label image holds instances that share no pixel, numbered 1, 2, ...;
        overlapping instances go into different images, so no pixel is lost. Each
        image is then resized, padded and augmented once, rather than every instance
        on a full-size canvas of its own. Nearest-neighbour sampling takes the same
        source pixel for every output pixel whatever it holds, so each instance comes
        out exactly as it would have on its own.

        Returns (label images, how many labels each holds, and per instance its
        (image, label), or None for an empty mask).
        """
        height, width = record['shape']
        layers, counts, places = [], [], []
        for instance in record['instances']:
            rle = segmentation_rle(instance['segmentation'], height, width)
            x, y, box_w, box_h = (int(v) for v in mask_utils.toBbox(rle)) if rle is not None else (0, 0, 0, 0)
            if not box_w or not box_h:
                places.append(None)
                continue
            # The box from the RLE always contains the mask, so only that part is touched.
            mask = mask_utils.decode(rle)[y:y + box_h, x:x + box_w] > 0
            for index, layer in enumerate(layers):
                region = layer[y:y + box_h, x:x + box_w]
                if counts[index] < 255 and not region[mask].any():
                    break
            else:
                layers.append(np.zeros((height, width), np.uint8))
                counts.append(0)
                index, region = len(layers) - 1, layers[-1][y:y + box_h, x:x + box_w]
            counts[index] += 1
            region[mask] = counts[index]
            places.append((index, counts[index]))
        return layers, counts, places

    def _format_sample(self, label):
        image = label['img']
        h, w = image.shape[:2]
        with open(label['mask_sidecar']) as stream:
            record = json.load(stream)
        if tuple(record['shape']) != tuple(label['ori_shape']):
            raise ValueError(f"Raster label/image shape mismatch: {label['im_file']}")
        layers, counts, places = self._instance_layers(record)
        # Each resized pixel takes the label under its centre, as the image's own resize samples. Plain
        # INTER_NEAREST takes the pixel at its top-left corner, moving labels half a pixel down and right.
        layers = [cv2.resize(layer, (w, h), interpolation=cv2.INTER_NEAREST_EXACT) for layer in layers]
        classes = [0 if self.single_cls else instance['cls'] for instance in record['instances']]

        target_h, target_w = label.get('rect_shape', (self.imgsz, self.imgsz))
        top, left = (int(target_h) - h) // 2, (int(target_w) - w) // 2
        bottom, right = int(target_h) - h - top, int(target_w) - w - left
        if min(top, left, bottom, right) < 0:
            raise ValueError('Raster letterbox target is smaller than the resized image')
        # The same grey in every channel, depth included (a 3-value fill leaves a fourth channel at 0).
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                   value=(114,) * image.shape[2])
        layers = [cv2.copyMakeBorder(m, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0) for m in layers]
        if self.geometry is not None:
            # Albumentations 1.4.24's Affine.apply_to_masks delegates to the
            # image path (linear interpolation, image fill). A multi-channel
            # `mask` uses apply_to_mask and preserves nearest/zero-fill semantics.
            stacked = np.stack(layers, axis=-1) if layers else np.zeros(image.shape[:2], np.uint8)
            transformed = self.geometry(image=image, mask=stacked)
            image = transformed['image']
            if layers:
                moved = transformed['mask']
                if moved.ndim == 2:
                    moved = moved[..., None]
                layers = list(np.moveaxis(moved, -1, 0))
            if image.shape[2] == 3:
                image = self.hsv({'img': image})['img']
            else:
                # Colour augmentation on the colour channels only; Ultralytics skips non-3-channel images.
                colour = self.hsv({'img': np.ascontiguousarray(image[..., :3])})['img']
                image = np.concatenate([colour, image[..., 3:]], axis=2)
            if self.blur is not None:
                image = self.blur(image=image)['image']

        # Recompute boxes after paired geometry. Keep one target per original
        # instance, irrespective of how many disconnected regions it contains.
        h, w = image.shape[:2]
        mh, mw = h // self.mask_ratio, w // self.mask_ratio
        extents = []
        for layer, count in zip(layers, counts):
            if layer.max(initial=0) > count:
                raise ValueError('Raster augmentation produced non-binary instance labels')
            extents.append(ndimage.find_objects(layer, max_label=count))  # each label's exact box
        boxes, kept_classes, targets, kept = [], [], [], []
        for number, (class_id, place) in enumerate(zip(classes, places)):
            found = extents[place[0]][place[1] - 1] if place else None
            if found is None:
                continue  # an empty mask, or one moved out of the frame
            (y1, y2), (x1, x2) = ((part.start, part.stop) for part in found)
            boxes.append([(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h])
            kept_classes.append(class_id)
            targets.append(grid_mask(layers[place[0]], place[1], *found, self.mask_ratio, (mh, mw)))
            kept.append(number)
        mask_array = np.stack(targets) if targets else np.zeros((0, mh, mw), dtype=np.uint8)
        sem_mask = np.zeros((mh, mw), dtype=np.int64)
        for class_id, mask in zip(kept_classes, mask_array):
            sem_mask[mask > 0] = class_id
        # BGR to RGB. Depth stays last: the model sees R, G, B, depth, as prediction feeds it.
        image = image[..., ::-1] if image.shape[2] == 3 else image[..., [2, 1, 0, *range(3, image.shape[2])]]
        return dict(
            img=torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            cls=torch.tensor(kept_classes, dtype=torch.float32).reshape(-1, 1),
            bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            masks=torch.from_numpy(mask_array), sem_masks=torch.from_numpy(sem_mask),
            batch_idx=torch.zeros(len(boxes)), im_file=label['im_file'],
            ori_shape=label['ori_shape'], resized_shape=(h, w),
            ratio_pad=(label['ratio_pad'], (left, top)),
            # Which label-file instance each target is, so validation can find its mask at full size.
            instance_index=torch.tensor(kept, dtype=torch.long),
        )

    def close_mosaic(self, hyp):
        pass  # No polygon-only mixing is used in this dataset.


def build_raster_dataset(args, img_path, batch, data, mode, stride=32, dataset=None):
    """dataset: the class to build, RasterMaskDataset unless given (box-only frames use a subclass)."""
    dataset = dataset or RasterMaskDataset
    if data.get('mask_format') != MASK_FORMAT:
        raise ValueError('Re-export training data with BumbleBox before using the raster trainer')
    channels = int(data.get('channels', 3))
    if channels not in (3, 4):
        raise ValueError(f'Raster training takes 3 (colour) or 4 (colour + depth) channels, not {channels}')
    depth_root = data.get('depth_root')
    if channels == 4:
        depth_root = check_depth_folder(depth_root)
    elif depth_root:
        raise ValueError('dataset.yaml names a depth folder but has channels: 3. Re-export the training data.')
    return dataset(
        img_path=img_path, imgsz=args.imgsz, batch_size=batch,
        augment=mode == 'train', hyp=args, rect=mode == 'val', cache=False,
        single_cls=args.single_cls, stride=stride, pad=0.0 if mode == 'train' else 0.5,
        prefix=f'{mode}: ', fraction=args.fraction if mode == 'train' else 1.0,
        channels=channels, depth_root=depth_root if channels == 4 else None,
    )


class RasterSegmentationValidator(PrecisionSegmentationValidator):
    """Scores masks at each frame's own size (training/full_resolution_masks.py); boxes as Ultralytics does.

    Mask precision, recall and mAP, and so the fitness that chooses best.pt, come from comparing each predicted
    mask, drawn as Run on Current Frame draws it, with the annotated mask at the frame's size, instead of on
    Ultralytics' prototype grid a quarter of the network input across.

    It also scores panoptic quality at the app's settings (training/panoptic_quality.py): the same masks, but only
    the detections Run on Current Frame keeps (confidence APP_CONFIDENCE, NMS IoU APP_NMS_IOU, one class per box),
    matched one-to-one at IoU above 0.5 and averaged over 2021 colonies. Its values are added to the validation
    results (and so to results.csv); `panoptic` keeps each colony's own values from the latest pass.

    During training it also counts the objects found, false and missed on the validation frames that have boxes
    only (training/box_only_frames.py), when dataset.yaml names them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_masks = {}  # label file -> FrameMasks, read once per run
        self.panoptic = None  # PanopticResults of the latest validation pass
        self.box_only = None  # BoxOnlyFrames, read at the first validation in training
        self.box_only_checked = False

    def __call__(self, trainer=None, model=None):
        results = super().__call__(trainer=trainer, model=model)
        if trainer is None:
            return results
        from training.box_only_frames import BoxOnlyFrames  # it builds on this module

        validated = trainer.ema.ema or trainer.model
        if not self.box_only_checked:
            self.box_only_checked = True
            self.box_only = BoxOnlyFrames.for_validator(self, validated)
        if self.box_only is None:
            return results
        counts = self.box_only.count(validated, self.device, self.nc, end2end=getattr(self, 'end2end', False))
        return {**results, **counts}

    def build_dataset(self, img_path, mode='val', batch=None):
        return build_raster_dataset(self.args, img_path, batch, self.data, mode, self.stride)

    def init_metrics(self, model):
        super().init_metrics(model)
        self.panoptic_tally = PanopticTally()

    def get_stats(self):
        stats = super().get_stats()
        self.panoptic = self.panoptic_tally.results()
        return {**stats, **self.panoptic.metrics()}

    def postprocess(self, preds):
        # As SegmentationValidator.postprocess (8.4.16), keeping the batch's prototypes and each detection's mask
        # coefficients. The prototypes stay off the detections: Ultralytics' confusion matrix filters every
        # entry of a detection dict detection by detection.
        require_finite(preds, 'validation predictions')
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        self.protos = proto
        self.app_predictions = self._app_predictions(preds[0])
        outputs = DetectionValidator.postprocess(self, preds[0])
        imgsz = [4 * x for x in proto.shape[2:]]
        for index, pred in enumerate(outputs):
            coefficients = pred.pop('extra')
            pred['coefficients'] = coefficients
            # Prototype-grid masks are still made for Ultralytics' plots.
            pred['masks'] = (self.process(proto[index], coefficients, pred['bboxes'], shape=imgsz)
                             if coefficients.shape[0] else
                             torch.zeros((0, *(imgsz if self.process is ops.process_mask_native
                                               else proto.shape[2:])),
                                         dtype=torch.uint8, device=pred['bboxes'].device))
        return outputs

    def _app_predictions(self, raw):
        """The detections Run on Current Frame keeps, per image: NMS as its predict() runs it.

        Ultralytics' NMS rewrites the boxes of the tensor it is given in place, so it gets a copy here and the
        validation's own NMS (confidence 0.001, IoU 0.7, every class above it per box) still sees the original.
        """
        raw = raw[0] if isinstance(raw, (list, tuple)) else raw
        outputs = nms.non_max_suppression(
            raw.clone(), APP_CONFIDENCE, APP_NMS_IOU, nc=self.nc, multi_label=False,
            agnostic=bool(self.args.single_cls or self.args.agnostic_nms), max_det=self.args.max_det,
            end2end=getattr(self, 'end2end', False))
        return [{'bboxes': x[:, :4], 'cls': x[:, 5] * 0 if self.args.single_cls else x[:, 5],
                 'coefficients': x[:, 6:]} for x in outputs]

    def _prepare_batch(self, si, batch):
        prepared = super()._prepare_batch(si, batch)
        prepared['instance_index'] = batch['instance_index'][si]
        prepared['image'] = si  # which of self.protos belongs to this image
        return prepared

    def _frame(self, batch):
        sidecar = str(label_sidecar(batch['im_file']))
        if sidecar not in self.frame_masks:
            self.frame_masks[sidecar] = FrameMasks.read(sidecar)
        frame = self.frame_masks[sidecar]
        if frame.shape != tuple(int(v) for v in batch['ori_shape']):
            raise ValueError(f"Raster label/image shape mismatch: {batch['im_file']}")
        return frame

    def _process_batch(self, preds, batch):
        tp = DetectionValidator._process_batch(self, preds, batch)
        frame = self._frame(batch)
        proto = self.protos[batch['image']]
        device = scoring_device(proto.device)  # the CPU on a Mac: see scoring_device
        targets = batch['cls'].shape[0]
        layers, areas = frame.targets(batch['instance_index'], device) if targets else (None, None)

        def frame_iou(detections):
            if not targets or not detections['cls'].shape[0]:
                return torch.zeros((targets, detections['cls'].shape[0]), device=device)
            return mask_iou_at_frame_size(proto.to(device), detections['coefficients'].to(device),
                                          detections['bboxes'].to(device), layers, areas, batch['ratio_pad'],
                                          batch['imgsz'])

        if not targets or not preds['cls'].shape[0]:
            tp['tp_m'] = np.zeros((preds['cls'].shape[0], self.niou), dtype=bool)
        else:
            tp['tp_m'] = self.match_predictions(preds['cls'], batch['cls'], frame_iou(preds).to(proto.device)).cpu().numpy()
        app = self.app_predictions[batch['image']]
        self.panoptic_tally.add_frame(group_of(frame.video, batch['im_file']), frame_iou(app).cpu().numpy(),
                                      batch['cls'].cpu().numpy(), app['cls'].cpu().numpy())
        return tp


class RasterSegmentationTrainer(PrecisionSegmentationTrainer):
    def build_dataset(self, img_path, mode='train', batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()) if self.model is not None else 0, 32)
        return build_raster_dataset(self.args, img_path, batch, self.data, mode, stride)

    def get_validator(self):
        validator = super().get_validator()
        return RasterSegmentationValidator(self.test_loader, save_dir=self.save_dir,
                                           args=copy(validator.args), _callbacks=self.callbacks)
