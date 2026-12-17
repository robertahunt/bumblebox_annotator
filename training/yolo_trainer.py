"""
YOLO training worker for GUI integration
"""

import sys
from core.categories import UNCLEAR_BROOD, category_label, training_categories
import numpy as np
import json
import shutil
import yaml
from pathlib import Path
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal
from training.gpu import require_training_device
from training.image_size import resolve_image_size
from training.apple_gpu import assign_targets_on_cpu
from core.coco_masks import decode_segmentation
from .carbon_tracking import CarbonTrainingRun
from .epoch_metrics import EpochReporter, final_metrics as saved_model_metrics
from collections import namedtuple

# Neutral grey, the colour Ultralytics pads images with.
IGNORE_GREY = 114


def _grey_out(image_path, region):
    """Paint a region of a training image copy neutral grey, so it teaches no class there."""
    import cv2
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[:2] != region.shape:
        raise ValueError(f'Cannot grey out {image_path.name}: unreadable or a different size from its labels.')
    image[region] = IGNORE_GREY
    if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 100]):
        raise ValueError(f'Cannot write {image_path.name}')

# A trained model to continue from: its file, run folder name, training image size and epoch (1-based).
StartWeights = namedtuple('StartWeights', 'path run image_size epoch')

try:
    from ultralytics import YOLO
    import torch
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

class YOLOTrainingWorker(QThread):
    """Background worker for YOLO model training"""
    
    # Signals
    progress_update = pyqtSignal(int, int, dict)  # epoch, total_epochs, metrics
    training_complete = pyqtSignal(str, dict)  # model_path, final_metrics
    training_failed = pyqtSignal(str)  # error_message
    stage_update = pyqtSignal(str)  # stage description
    
    def __init__(self, project_path, training_config):
        """
        Initialize YOLO training worker
        
        Args:
            project_path: Path to project directory
            training_config: Dict with training parameters
        """
        super().__init__()
        self.project_path = Path(project_path)
        self.config = training_config
        self.should_stop = False
        self._last_carbon_metrics = {}
        self.start_weights = None  # checked trained model to continue from; None: standard weights
        self._epoch_reporter = None

    def _check_start_weights(self):
        """Check the trained model chosen to start from, before any data is prepared.

        Returns a StartWeights, or None for the standard pretrained weights.
        """
        start = self.config.get('start_weights')
        if not start:
            return None
        path = Path(start)
        if not path.is_file():
            raise FileNotFoundError(f'The model to start from is missing: {path}')
        from ultralytics.nn.tasks import guess_model_task
        from training.precision import checkpoint_model, load_checked_checkpoint
        checkpoint = load_checked_checkpoint(path)
        model = checkpoint_model(checkpoint)
        task = guess_model_task(model)
        if task != 'segment':
            raise ValueError(f'{path.name} is a {task} model. Whole-frame training needs a segmentation model.')
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        expected = dict(enumerate(training_categories(self.config.get('model_type', 'bee'))))
        if dict(names) != expected:
            raise ValueError(
                f'{path.name} predicts {", ".join(map(str, names.values()))}, but this training is for '
                f'{", ".join(expected.values())}. Choose a model trained for the same annotation type.')
        from training.depth_channel import input_channels
        channels = input_channels(model)
        if channels == 4 and not self.config.get('depth_root'):
            raise ValueError(f'{path.name} takes a depth channel. Tick Depth channel and choose the depth folder, '
                             'or start from a colour-only model.')
        if channels not in (3, 4):
            raise ValueError(f'{path.name} takes {channels} input channels; whole-frame training uses 3 or 4.')
        run = path.parent.parent.name if path.parent.name == 'weights' else path.parent.name
        epoch = checkpoint.get('epoch')
        return StartWeights(path, run, (checkpoint.get('train_args') or {}).get('imgsz'),
                            None if epoch is None or epoch < 0 else epoch + 1)

    def stop(self):
        """Request training to stop"""
        self.should_stop = True
        
    def run(self):
        """Run training workflow"""
        try:
            if not YOLO_AVAILABLE:
                self.training_failed.emit("Ultralytics YOLO not installed. Install with: pip install ultralytics")
                return
                
            # A wrong model to start from should fail now, not after the data is prepared.
            self.start_weights = self._check_start_weights()

            # Step 1: Prepare data
            self.stage_update.emit("Preparing training data...")
            yolo_dir, dataset_yaml = self._prepare_yolo_dataset()
            
            if self.should_stop:
                return
                
            # Step 2: Backup current model
            self.stage_update.emit("Backing up current model...")
            self._backup_current_model()
            
            if self.should_stop:
                return
                
            # Step 3: Train model
            self.stage_update.emit("Training model...")
            model_path = self._train_model(dataset_yaml)
            
            if self.should_stop:
                return
                
            # Step 4: Get final metrics
            final_metrics = self._get_final_metrics(model_path)
            
            self.training_complete.emit(str(model_path), final_metrics)
            
        except Exception as e:
            import traceback
            error_msg = f"Training failed: {str(e)}\n{traceback.format_exc()}"
            # Also in the terminal: the window may be closed or stuck when this arrives.
            print(error_msg, file=sys.stderr, flush=True)
            self.training_failed.emit(error_msg)
            
    def _prepare_yolo_dataset(self):
        """Convert COCO format to YOLO format"""
        if self.config.get('model_type') == 'brood' and not self.config.get('brood_reviewed', False):
            raise ValueError('Confirm that all visible brood stages, including queen brood, are labeled in the selected training and validation frames')
        # Look for per-video JSON files in train and val folders
        train_dir = self.project_path / 'annotations/coco/train'
        val_dir = self.project_path / 'annotations/coco/val'
        
        train_jsons = list(train_dir.glob('*.json')) if train_dir.exists() else []
        val_jsons = list(val_dir.glob('*.json')) if val_dir.exists() else []
        from core.import_review import validate_coco_reviews
        validate_coco_reviews(self.project_path, train_jsons + val_jsons)
        
        if not train_jsons and not val_jsons:
            raise FileNotFoundError("COCO format annotations not found. Export annotations first.")
        
        # Create YOLO format directory
        yolo_dir = self.project_path / 'yolo_format'
        yolo_dir.mkdir(exist_ok=True)

        # Clean previous outputs to avoid mixing stale frames with new splits
        images_root = yolo_dir / 'images'
        labels_root = yolo_dir / 'labels'
        if images_root.exists():
            shutil.rmtree(images_root)
        if labels_root.exists():
            shutil.rmtree(labels_root)
        
        # Convert train and val sets (processing multiple JSON files)
        model_type = self.config.get('model_type', 'bee')
        self.unclear_brood_frames = {'train': [], 'val': []}
        self.box_only_frames = 0
        train_count = sum(self._coco_to_yolo(json_file, yolo_dir, 'train', model_type) for json_file in train_jsons)
        val_count = sum(self._coco_to_yolo(json_file, yolo_dir, 'val', model_type) for json_file in val_jsons)
        unclear = self.unclear_brood_frames
        if unclear['train'] or unclear['val']:
            note = (f"Greyed out {category_label(UNCLEAR_BROOD)} in {len(unclear['train'])} training and "
                    f"{len(unclear['val'])} validation frames: it is not a brood model class.")
            self.stage_update.emit(note)
            print(note)

        if train_count == 0:
            raise ValueError(
                f"No training images with {model_type} segmentation annotations were found. "
                "Make sure this annotation type exists in the selected training videos, "
                "then re-export COCO annotations before training."
            )
        if val_count == 0:
            raise ValueError(
                f"No validation images with {model_type} segmentation annotations were found. "
                "Make sure this annotation type exists in the selected validation videos, "
                "then re-export COCO annotations before training."
            )
        
        # Create dataset YAML - single class model for the selected type
        dataset_yaml = yolo_dir / 'dataset.yaml'
        yaml_content = {
            'path': str(yolo_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'names': dict(enumerate(training_categories(model_type))),
            'nc': len(training_categories(model_type)),
            'mask_format': 'bumblebox-coco-rle-v1',
        }
        if self.box_only_frames:
            from training.box_only_frames import BOX_ONLY_SPLIT
            yaml_content[BOX_ONLY_SPLIT] = f'images/{BOX_ONLY_SPLIT}'
        depth_root = self.config.get('depth_root')
        if depth_root:
            yaml_content.update(self._depth_settings(depth_root, yolo_dir))

        with open(dataset_yaml, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)
        
        prepared = f"Dataset prepared for {model_type.upper()} model: {train_count} train, {val_count} val"
        if self.box_only_frames:
            prepared += (f", and {self.box_only_frames} validation frames with boxes only (objects found there "
                         "are counted each epoch)")
        self.stage_update.emit(prepared)

        return yolo_dir, dataset_yaml

    def _depth_settings(self, depth_root, yolo_dir):
        """dataset.yaml entries for a depth channel, after checking how many exported frames have depth."""
        from training.depth_channel import (DEPTH_FORMAT, DEPTH_START_ZERO, DEPTH_STARTS, check_depth_folder,
                                            depth_file, unusable_videos)
        from training.raster_masks import frame_of
        start = self.config.get('depth_start') or DEPTH_START_ZERO
        if start not in DEPTH_STARTS:
            raise ValueError(f'Unknown depth start {start!r}; expected one of {", ".join(DEPTH_STARTS)}.')
        folder = check_depth_folder(depth_root)
        unusable = unusable_videos(folder)
        total = with_depth = 0
        for sidecar in (yolo_dir / 'labels').glob('*/*.json'):
            with sidecar.open() as stream:
                video, frame = frame_of(sidecar, json.load(stream))
            total += 1
            if video not in unusable and frame and depth_file(folder, video, frame).is_file():
                with_depth += 1
        if not with_depth:
            raise FileNotFoundError(
                f'None of the {total} training and validation frames has depth in {folder}. '
                'Choose the depth folder made for this project.')
        note = (f"Depth channel from {folder}: depth for {with_depth} of {total} frames; "
                f"{total - with_depth} get a flat depth channel.")
        self.stage_update.emit(note)
        print(note)
        return {'channels': 4, 'depth_root': str(folder), 'depth_format': DEPTH_FORMAT, 'depth_start': start}
        
    def _coco_to_yolo(self, coco_json_path, output_dir, split='train', model_type='bee'):
        """Convert COCO masks to lossless labels for the raster YOLO trainer.
        
        Args:
            coco_json_path: Path to COCO JSON file
            output_dir: Output directory for YOLO format
            split: 'train' or 'val'
            model_type: Category key (including 'nectar'), or 'brood' for all brood stages.
        """
        from training.box_only_frames import BOX_ONLY_SPLIT, box_instance, write_box_labels
        from training.raster_masks import mask_record, write_mask_labels

        with open(coco_json_path, 'r') as f:
            coco = json.load(f)
        
        # Map model type to COCO category ID. Prefer the exported COCO
        # categories so this stays correct if class order ever changes.
        category_map = {
            cat.get('name'): cat.get('id')
            for cat in coco.get('categories', [])
            if cat.get('name') and cat.get('id') is not None
        }
        if not category_map:
            category_map = {
                'bee': 1,
                'hive': 2,
                'chamber': 3,
                'pollen': 4,
            }
        selected_categories = training_categories(model_type)
        missing = [name for name in selected_categories if name not in category_map]
        if missing:
            raise ValueError(
                f"COCO file {Path(coco_json_path).name} does not define category "
                f"{', '.join(missing)!r}. Re-export COCO annotations with Export COCO checked.")
        target_classes = {category_map[name]: index
                          for index, name in enumerate(selected_categories)}
        # Not Clear brood is not a model class, and it is common. Dropping only its masks would teach
        # the model that visible brood is background, and leaving out its frames would drop whole
        # videos once brood is shared across a video. Instead its pixels are painted neutral grey
        # in the training copy of the image: neither brood nor background is taught there.
        unclear_id = category_map.get(UNCLEAR_BROOD) if model_type == 'brood' else None
        unclear_segmentations = {}
        for ann in coco.get('annotations', []) if unclear_id is not None else ():
            if ann.get('category_id') == unclear_id and ann.get('segmentation'):
                unclear_segmentations.setdefault(ann.get('image_id'), []).append(ann['segmentation'])
        unclear_frames = getattr(self, 'unclear_brood_frames', None)
        if unclear_frames is None:
            unclear_frames = self.unclear_brood_frames = {'train': [], 'val': []}

        # Create output directories
        images_dir = output_dir / 'images' / split
        labels_dir = output_dir / 'labels' / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Build image mapping
        images_dict = {img['id']: img for img in coco['images']}
        
        # Group annotations by image
        img_annotations = {}
        for ann in coco['annotations']:
            img_id = ann['image_id']
            if img_id not in img_annotations:
                img_annotations[img_id] = []
            img_annotations[img_id].append(ann)
        
        converted_count = 0
        for img_id, img_info in images_dict.items():
            src_img_path = Path(img_info['file_name'])
            if not src_img_path.is_absolute():
                src_img_path = self.project_path / img_info['file_name']
            
            if not src_img_path.exists():
                continue
            
            # Get actual image dimensions
            try:
                with Image.open(src_img_path) as img:
                    img_width = img.width
                    img_height = img.height
            except Exception:
                img_width = img_info.get('width', 0)
                img_height = img_info.get('height', 0)
                if img_width == 0 or img_height == 0:
                    continue
            
            # Create unique filename
            video_name = src_img_path.parent.name
            original_name = src_img_path.stem
            extension = src_img_path.suffix
            unique_filename = f"{video_name}_{original_name}{extension}"
            
            # Copy image
            dst_img_path = images_dir / unique_filename
            shutil.copy2(src_img_path, dst_img_path)
            
            # Create label file
            label_file = labels_dir / f"{video_name}_{original_name}.json"
            annotations = img_annotations.get(img_id, [])
            
            # Collect valid segmentation annotation lines before writing
            # Only process annotations that have actual segmentation masks (not bbox-only)
            instances = []
            brood_stage_pixels = np.zeros((img_height, img_width), np.uint8) if model_type == 'brood' else None
            unclear = None
            if img_id in unclear_segmentations:
                unclear = np.zeros((img_height, img_width), bool)
                for segmentation in unclear_segmentations[img_id]:
                    unclear |= decode_segmentation(segmentation, img_height, img_width) > 0
            
            for ann in annotations:
                # Filter by category - only include annotations matching the model type
                if ann.get('category_id') not in target_classes:
                    continue
                
                # Skip bbox-only annotations as they don't have real masks.
                if 'segmentation' not in ann or not ann['segmentation']:
                    continue
                
                mask = decode_segmentation(ann['segmentation'], img_height, img_width)
                class_id = target_classes[ann['category_id']]
                if brood_stage_pixels is not None:
                    occupied = mask > 0
                    if np.any(occupied & (brood_stage_pixels != 0) & (brood_stage_pixels != class_id + 1)):
                        raise ValueError(
                            f'Conflicting brood stages overlap in {src_img_path.name}. '
                            'Label only the visible top surface with one brood appearance stage; hive overlap is allowed.')
                    brood_stage_pixels[occupied] = class_id + 1
                    if unclear is not None and np.any(occupied & unclear):
                        raise ValueError(
                            f'{category_label(UNCLEAR_BROOD)} overlaps a brood stage in {src_img_path.name}. '
                            'Give each visible brood surface one brood label.')
                instance = mask_record(mask, class_id=class_id)
                if instance is not None:
                    instances.append(instance)
            
            # Only write label file and include image if there are valid segmentation annotations
            if instances:
                if unclear is not None and unclear.any():
                    _grey_out(dst_img_path, unclear)
                    unclear_frames.setdefault(split, []).append(img_info['file_name'])
                write_mask_labels(label_file, (img_height, img_width), instances, video=video_name,
                                  frame=original_name)
                converted_count += 1
                continue
            # A validation frame whose objects have boxes only is kept apart, for counting the objects each
            # model finds (training/box_only_frames.py). Elsewhere, and with no boxes either, it is left out.
            boxes = []
            if split == 'val':
                for ann in annotations:
                    if ann.get('category_id') in target_classes and ann.get('bbox'):
                        box = box_instance(ann['bbox'], target_classes[ann['category_id']], img_width, img_height)
                        if box is not None:
                            boxes.append(box)
            if boxes:
                box_images = output_dir / 'images' / BOX_ONLY_SPLIT
                box_labels = output_dir / 'labels' / BOX_ONLY_SPLIT
                box_images.mkdir(parents=True, exist_ok=True)
                box_labels.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst_img_path), str(box_images / unique_filename))
                write_box_labels(box_labels / label_file.name, (img_height, img_width), boxes, video=video_name,
                                 frame=original_name)
                self.box_only_frames = getattr(self, 'box_only_frames', 0) + 1
            elif dst_img_path.exists():
                dst_img_path.unlink()

        return converted_count
        
    def _backup_current_model(self):
        """Backup the currently used model"""
        current_model = self.config.get('current_model_path')
        if current_model and Path(current_model).exists():
            backup_path = Path(current_model).parent / 'backup_best.pt'
            shutil.copy2(current_model, backup_path)
            self.stage_update.emit(f"Current model backed up to: {backup_path.name}")
        
    def _train_model(self, dataset_yaml):
        """Train YOLO model"""
        device, device_label = require_training_device()
        images = Path(dataset_yaml).parent / 'images'
        image_size, size_note = resolve_image_size(self.config.get('imgsz', 640), [images / 'train', images / 'val'])
        if size_note:
            self.stage_update.emit(size_note)
            print(size_note)
        self.stage_update.emit(f"Using GPU: {device_label}")
        print(f"YOLO training using GPU: {device_label}")

        # Initialize model: the standard pretrained weights, or a trained model chosen to continue from
        start = self.start_weights
        model = YOLO(str(start.path) if start else 'yolov8s-seg.pt')

        # Training parameters
        output_dir = self.project_path / 'models' / 'yolo_runs'
        training_params = {
            'data': str(dataset_yaml),
            'epochs': self.config.get('epochs', 50),
            'imgsz': image_size,
            'batch': self.config.get('batch', 8),
            'name': self.config.get('name', 'bee_segmentation'),
            'project': str(output_dir.absolute()),
            'patience': self.config.get('patience', 10),
            'save': True,
            'save_period': -1,
            'val': True,  # Enable validation during training
            'plots': True,  # Save validation prediction plots
            'device': device,
            'optimizer': 'AdamW',
            'lr0': self.config.get('lr0', 0.001),
            'lrf': 0.01,
            'warmup_epochs': 3.0,
            # Keep segmentation training memory sane. overlap_mask=True is the
            # Ultralytics default and is much lighter than separate full-size
            # binary masks for every bee in high-resolution frames.
            'overlap_mask': True,
            'amp': True,
            'cache': False,
            'verbose': True,
            'workers': self.config.get('workers', 0),  # Stable in GUI: avoid orphaned dataloader processes
            #'freeze':10,
            
            # Enhanced augmentation parameters
            'hsv_v': 0.2,
            'degrees': 20.0,
            'translate': 0.2,
            'scale': 0.4,
            'shear': 5.0,
            'perspective': 0.0005,
            'flipud': 0.5,
            'fliplr': 0.5,
            'mosaic': 0.1,
            'mixup': 0.05,
            'cutmix': 0.05,
            'copy_paste': 0.05,
            'copy_paste_mode': 'mixup',
            'erasing': 0.05,
            
            # Multi-scale training
            'rect': False,
            'close_mosaic': 10,
            'visualize': False,
            'augment': True,  # Image-only blur in the raster dataset
        }
        
        # Every loss and validation score of each epoch, for the training window
        self._epoch_reporter = EpochReporter(self)
        self._epoch_reporter.attach(model)

        from training.raster_masks import RasterSegmentationTrainer, raster_training_options
        training_params.update(raster_training_options())
        self.stage_update.emit(
            "Using exact instance masks (holes and disconnected regions preserved). "
            "Paired affine/flips and color augmentation enabled; mosaic, mixup, "
            "copy-paste, cutmix and perspective disabled."
        )
        from training.saved_models import configured_trainer
        trainer, note = configured_trainer(RasterSegmentationTrainer, self.config,
                                           training_params['epochs'], training_params['patience'])
        self.stage_update.emit(note)
        if self.config.get('depth_root'):
            from training.depth_channel import DEPTH_START_ZERO, input_channels
            start_channels = input_channels(model)
            if start_channels != 3:
                how = "Continuing a model that already takes depth."
            elif (self.config.get('depth_start') or DEPTH_START_ZERO) == DEPTH_START_ZERO:
                how = "The depth input starts at zero weight, so the model begins as the one it starts from."
            else:
                how = ("The depth input starts as the mean of the colour filters, so the model responds to depth "
                       "from the first step.")
            note = "Input: colour + depth (4 channels). " + how
            self.stage_update.emit(note)
            print(note)
        if start:
            # The default warm-up starts the bias learning rate at 0.1, a jolt that suits fresh
            # weights but undoes some of what a trained model learned. Keep it at the run's rate.
            training_params['warmup_bias_lr'] = training_params['lr0']
            details = ([f'epoch {start.epoch}'] if start.epoch else []) + (
                [f'trained at {start.image_size} px'] if start.image_size else [])
            known = f" ({', '.join(details)})" if details else ''
            note = (f"Starting from {start.run} / {start.path.name}{known}, at {image_size} px. "
                    f"Bias warm-up kept at the learning rate ({training_params['lr0']}).")
            self.stage_update.emit(note)
            print(note)

        training_name = self.config.get('name', 'bee_segmentation')
        model_kind = f"yolo_segmentation_{self.config.get('model_type', 'bee')}"
        carbon_run = CarbonTrainingRun(
            self.project_path,
            model_kind=model_kind,
            training_name=training_name,
            config=training_params,
        )

        carbon_run.start()
        try:
            # Train
            with assign_targets_on_cpu():
                results = model.train(trainer=trainer, **training_params)

            # Return best model path
            best_model_path = output_dir / training_name / 'weights' / 'best.pt'
            status = "cancelled" if self.should_stop else "completed"
            carbon_run.finish(status=status, model_path=best_model_path)
            self._last_carbon_metrics = carbon_run.metrics_for_final_report()
        except Exception as exc:
            carbon_run.finish(status="failed", error=f"{type(exc).__name__}: {exc}")
            self._last_carbon_metrics = carbon_run.metrics_for_final_report()
            raise

        return best_model_path
        
    def _get_final_metrics(self, model_path):
        """The saved model's validation scores (Ultralytics checks best.pt once more after the last epoch)."""
        metrics = saved_model_metrics(self._epoch_reporter.saved_model) if self._epoch_reporter else {}
        metrics.update(self._last_carbon_metrics)
        return metrics
