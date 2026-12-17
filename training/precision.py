"""Precision-safe checkpoints and validation for the pinned Ultralytics trainer.

Training still uses AMP. Validation and saved models use FP32, and optimizer
state is never compressed to FP16. No installed Ultralytics files are patched.

Besides last.pt and best.pt the trainer keeps best_pq.pt (highest panoptic quality, when the validator scores
it) and a few weights-only snapshots, records them in saved_models.json, and stops early only once the scores
it watches have all stalled (training/saved_models.py).
"""

from copy import copy, deepcopy
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import tempfile

import torch
import ultralytics
from ultralytics.models.yolo.segment import SegmentationTrainer, SegmentationValidator
from ultralytics.utils import GIT, LOGGER
from ultralytics.utils.torch_utils import unwrap_model

from training.depth_channel import DEPTH_START_ZERO, depth_record, first_conv, start_new_inputs
from training.epoch_metrics import PQ_KEY
from training.saved_models import (
    BEST_PQ_NAME, DEFAULT_SNAPSHOTS, MAX_SNAPSHOTS, STOP_ON_BOTH, STOP_ON_LABELS, SavedModels, ScoreStopping,
    checkpoint_space, read_saved_models, snapshot_epoch, snapshot_epochs, snapshot_name, write_comparison,
)


CHECKPOINT_FORMAT = 'bumblebox-fp32-v1'


def tensor_items(value, prefix='state'):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensor_items(item, f'{prefix}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensor_items(item, f'{prefix}[{index}]')
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise FloatingPointError(f'Non-finite value in {prefix}: {value}')


def require_finite(value, label):
    for name, tensor in tensor_items(value, label):
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise FloatingPointError(
                f'Non-finite tensor in {name}. Stop and inspect the run; '
                'do not resume or replace a healthy checkpoint with this state.'
            )


def cpu_snapshot(value):
    """Copy tensor trees without quantizing or sharing storage with live state."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return deepcopy(value)


def checkpoint_model(checkpoint):
    model = checkpoint.get('ema')
    if model is None:
        model = checkpoint.get('model')
    if not isinstance(model, torch.nn.Module):
        raise ValueError('Checkpoint has no saved model or EMA model.')
    return model


def check_checkpoint(checkpoint, *, resume=False):
    require_finite(checkpoint_model(checkpoint).state_dict(), 'checkpoint model')
    if not resume:
        return
    optimizer = checkpoint.get('optimizer')
    if optimizer is None or checkpoint.get('epoch', -1) < 0:
        raise ValueError('This checkpoint has no resumable optimizer/epoch state. Use weights-only training.')
    require_finite(optimizer, 'checkpoint optimizer')
    require_finite(checkpoint.get('scaler'), 'checkpoint scaler')
    require_finite(checkpoint.get('train_metrics'), 'checkpoint metrics')
    require_finite(checkpoint.get('best_fitness'), 'checkpoint best fitness')
    for name, tensor in tensor_items(optimizer):
        if tensor.dtype in (torch.float16, torch.bfloat16):
            raise ValueError(
                f'Unsafe low-precision optimizer state: {name} ({tensor.dtype}). '
                'Use verified model weights in a NEW run with resume=False and a fresh optimizer. '
                'Casting this checkpoint to FP32 cannot recover lost precision.'
            )


def load_checked_checkpoint(path, *, resume=False):
    # Full model checkpoints use pickle. Only load files from trusted sources.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    check_checkpoint(checkpoint, resume=resume)
    return checkpoint


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class PrecisionSegmentationValidator(SegmentationValidator):
    def __call__(self, trainer=None, model=None):
        self.args.half = False
        self.args.batch = 1
        if trainer is None:
            if isinstance(model, (str, Path)):
                load_checked_checkpoint(model)
            elif isinstance(model, torch.nn.Module):
                require_finite(model.state_dict(), 'validation model')
            results = super().__call__(trainer=trainer, model=model)
        else:
            validation_model = trainer.ema.ema if trainer.ema is not None else trainer.model
            require_finite(validation_model.state_dict(), 'pre-validation model')
            # 8.4.16 ignores args.half during training and uses trainer.amp.
            # Scope this flag to validation; the training scaler is untouched.
            training_amp = trainer.amp
            trainer.amp = False
            try:
                results = super().__call__(trainer=trainer, model=model)
            finally:
                trainer.amp = training_amp
            require_finite(validation_model.state_dict(), 'post-validation model')
        require_finite(results, 'validation metrics/loss')
        return results

    def postprocess(self, preds):
        # NMS can discard invalid boxes and leave deceptively normal metrics.
        require_finite(preds, 'validation predictions')
        return super().postprocess(preds)


class PrecisionSegmentationTrainer(SegmentationTrainer):
    """stop_on: which scores early stopping waits for ('both', 'map' or 'pq'; see ScoreStopping).
    snapshots: how many weights-only snapshots to keep across the run (0 to MAX_SNAPSHOTS).

    Ultralytics accepts no options of its own here, so pass these with functools.partial:
    model.train(trainer=partial(RasterSegmentationTrainer, stop_on='both', snapshots=5), ...).
    """

    stop_on = STOP_ON_BOTH
    snapshot_count = DEFAULT_SNAPSHOTS
    best_pq = None  # highest PQ so far; the epoch whose PQ equals it is saved as best_pq.pt
    panoptic_groups = None  # this epoch's PQ per colony, from the validator
    checkpoint_bytes = None  # space the weights folder takes after the latest save
    snapshot_count_saved = None  # snapshot files in the weights folder after the latest save

    def __init__(self, *args, stop_on=STOP_ON_BOTH, snapshots=DEFAULT_SNAPSHOTS, **kwargs):
        if stop_on not in STOP_ON_LABELS:
            raise ValueError(f'Early stopping watches {", ".join(STOP_ON_LABELS)}, not {stop_on!r}')
        if not 0 <= int(snapshots) <= MAX_SNAPSHOTS:
            raise ValueError(f'Keep between 0 and {MAX_SNAPSHOTS} snapshots, not {snapshots}')
        super().__init__(*args, **kwargs)
        self.stop_on = stop_on
        self.snapshot_count = int(snapshots)

    @property
    def best_pq_path(self):
        return self.wdir / BEST_PQ_NAME

    def epoch_pq(self):
        """This epoch's PQ, or None when the validator does not score it."""
        value = (self.metrics or {}).get(PQ_KEY)
        return None if value is None else float(value)

    def _setup_train(self):
        super()._setup_train()
        # Replaces Ultralytics' EarlyStopping, made in the same place; on resume it starts afresh as that one does.
        self.stopper = ScoreStopping(self.args.patience, self.stop_on, pq=self.epoch_pq)

    def validate(self):
        metrics, fitness = super().validate()
        if metrics is not None:
            pq = metrics.get(PQ_KEY)
            # As Ultralytics keeps best_fitness: a new best only when higher; an equal PQ still re-saves.
            if pq is not None and (self.best_pq is None or pq > self.best_pq):
                self.best_pq = float(pq)
            panoptic = getattr(self.validator, 'panoptic', None)
            self.panoptic_groups = dict(panoptic.groups) if panoptic is not None else {}
        return metrics, fitness

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        return super().get_dataloader(dataset_path, 1 if mode == 'val' else batch_size, rank, mode)

    def get_validator(self):
        validator = super().get_validator()
        return PrecisionSegmentationValidator(self.test_loader, save_dir=self.save_dir,
                                              args=copy(validator.args), _callbacks=self.callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        start_channels = None
        if isinstance(weights, torch.nn.Module):
            require_finite(weights.state_dict(), 'initial model')
            # Read from the weights: building the new model rewrites the shared yaml's channel count.
            try:
                start_channels = first_conv(weights).shape[1]
            except ValueError:
                start_channels = None
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if start_channels is not None and first_conv(model).shape[1] > start_channels:
            # Ultralytics leaves the added inputs (depth) random. At zero (the default) the model starts as the
            # one it loaded; dataset.yaml's depth_start can start them from the colour filters instead.
            how = (getattr(self, 'data', None) or {}).get('depth_start', DEPTH_START_ZERO)
            started = start_new_inputs(model, start_channels, how)
            LOGGER.info(f'Started {started} added input channel(s) '
                        + ('at zero weight' if how == DEPTH_START_ZERO else 'from the mean of the colour filters'))
        require_finite(model.state_dict(), 'initial model')
        return model

    def depth_input_record(self):
        """The depth input's record for checkpoints, or None for a colour-only model."""
        data = getattr(self, 'data', None) or {}
        if int(data.get('channels', 3)) != 4:
            return None
        return depth_record(data.get('depth_root'))

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            load_checked_checkpoint(self.args.resume, resume=True)

    def _load_checkpoint_state(self, checkpoint):
        check_checkpoint(checkpoint, resume=True)
        super()._load_checkpoint_state(checkpoint)
        self.best_pq = checkpoint.get('best_pq')

    def run_callbacks(self, event):
        if event == 'on_train_batch_end':
            require_finite(self.loss_items, 'training batch loss')
            require_finite(self.loss, 'training batch total loss')
        elif event == 'on_train_epoch_end':
            require_finite(self.tloss, 'training epoch loss')
            require_finite(unwrap_model(self.model).state_dict(), 'training model')
        super().run_callbacks(event)

    def _handle_nan_recovery(self, epoch):
        # Fail closed instead of silently reloading an older, quantized state.
        require_finite(self.tloss, 'training epoch loss')
        require_finite(self.metrics, 'validation metrics/loss')
        require_finite(self.fitness, 'validation fitness')
        return False

    def save_model(self):
        require_finite(unwrap_model(self.model).state_dict(), 'training model')
        require_finite(self.tloss, 'training epoch loss')
        require_finite(self.metrics, 'validation metrics/loss')
        require_finite(self.fitness, 'validation fitness')
        require_finite(self.best_fitness, 'best fitness')
        model = deepcopy(unwrap_model(self.ema.ema)).cpu().float()
        if hasattr(model, 'criterion'):
            model.criterion = None
        checkpoint = {
            'epoch': self.epoch,
            'best_fitness': self.best_fitness,
            'model': None,
            'ema': model,
            'updates': self.ema.updates,
            'optimizer': cpu_snapshot(self.optimizer.state_dict()),
            'scaler': cpu_snapshot(self.scaler.state_dict()),
            'train_args': cpu_snapshot(vars(self.args)),
            'train_metrics': {**self.metrics, 'fitness': self.fitness},
            'train_results': self.read_results_csv(),
            'date': datetime.now(timezone.utc).isoformat(),
            'version': ultralytics.__version__,
            'git': {'root': str(GIT.root), 'branch': GIT.branch,
                    'commit': GIT.commit, 'origin': GIT.origin},
            'license': 'AGPL-3.0 (https://ultralytics.com/license)',
            'docs': 'https://docs.ultralytics.com',
            'bumblebox_checkpoint_format': CHECKPOINT_FORMAT,
            'best_pq': self.best_pq,
        }
        depth = self.depth_input_record()
        if depth is not None:
            checkpoint['bumblebox_depth'] = depth
        check_checkpoint(checkpoint, resume=True)
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        data = buffer.getbuffer()
        epoch = self.epoch + 1  # counted from 1, as in results.csv and the training window
        saved = ['last.pt']
        atomic_write(self.last, data)
        if self.best_fitness == self.fitness:
            atomic_write(self.best, data)
            saved.append(self.best.name)
        pq = self.epoch_pq()
        if pq is not None and pq == self.best_pq:
            atomic_write(self.best_pq_path, data)
            saved.append(self.best_pq_path.name)
        if self.save_period > 0 and self.epoch % self.save_period == 0:
            atomic_write(self.wdir / f'epoch{self.epoch}.pt', data)
        planned = snapshot_epochs(self.epochs, self.snapshot_count)
        if self.snapshot_count and (epoch in planned or self.stop or epoch >= self.epochs):
            # Weights only: about a third of the size, and plainly not something to resume from.
            weights = {**checkpoint, 'optimizer': None, 'scaler': None, 'bumblebox_weights_only': True}
            check_checkpoint(weights)
            buffer = io.BytesIO()
            torch.save(weights, buffer)
            atomic_write(self.wdir / snapshot_name(epoch), buffer.getbuffer())
            saved.append(snapshot_name(epoch))
        self._record_saved(saved, epoch, planned)

    def _record_saved(self, saved, epoch, planned):
        """Note the files this epoch wrote in saved_models.json, keep at most snapshot_count snapshots, and
        measure the weights folder."""
        record = SavedModels(self.wdir, self.stop_on, self.args.patience, planned)
        removed = self._prune_snapshots(planned)
        for name in removed:
            record.forget(name)
        scores = {**self.metrics, 'fitness': self.fitness}
        for name in saved:
            if name in removed:
                continue
            record.record(name, epoch, scores, (self.wdir / name).stat().st_size,
                          weights_only=snapshot_epoch(name) is not None, colonies=self.panoptic_groups)
        record.write(atomic_write)
        self.checkpoint_bytes, self.snapshot_count_saved = checkpoint_space(self.wdir)

    def _prune_snapshots(self, planned):
        """A resumed run whose epochs changed can leave snapshots outside the plan. Remove snapshots, those outside
        the plan first and each group earliest first, until no more than snapshot_count remain. Returns their
        names."""
        snapshots = sorted((snapshot_epoch(path), path) for path in self.wdir.glob('snapshot_epoch*.pt')
                           if snapshot_epoch(path) is not None)
        excess = len(snapshots) - self.snapshot_count
        if excess <= 0:
            return []
        unplanned = [item for item in snapshots if item[0] not in planned]
        order = unplanned + [item for item in snapshots if item not in unplanned]
        removed = []
        for _, path in order[:excess]:
            path.unlink(missing_ok=True)
            removed.append(path.name)
        return removed

    def final_eval(self):
        # Upstream strip_optimizer() halves models and destroys resume state.
        # Keep best.pt/last.pt intact; ordinary YOLO inference can load them.
        if self.best.exists():
            LOGGER.info(f'Validating FP32 checkpoint {self.best} (resume state preserved)...')
            self.validator.args.plots = self.args.plots
            self.validator.args.compile = False
            self.validator.args.augment = False
            self.metrics = self.validator(model=str(self.best))
            self.metrics.pop('fitness', None)
            self.run_callbacks('on_fit_epoch_end')
        path = write_comparison(self.save_dir, read_saved_models(self.wdir), atomic_write)
        if path is not None:
            LOGGER.info(f'Saved models and their validation scores: {path}')
