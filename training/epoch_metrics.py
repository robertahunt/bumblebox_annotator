"""What a YOLO training run reports to the training window after each epoch.

Values keep Ultralytics' own names, the column names of the run's results.csv, so a number in the window can
be found in that file. Added for boxes and masks: recall at confidence 0.5. Added for masks, by the raster
validator and also written to results.csv: panoptic quality at the app's settings (training/panoptic_quality.py)
with the objects found, false and missed there, and the same counts on the validation frames that have boxes
only (training/box_only_frames.py). And the bookkeeping of the two saved bests, early stopping and
the space the run's checkpoints take (training/saved_models.py).
"""
import math

import numpy as np

# Run on Current Frame keeps detections at this confidence or higher.
APP_CONFIDENCE = 0.5

# Panoptic quality at the app's settings, full-size masks, mean over 2021 colonies (training/panoptic_quality.py)
PQ_KEY, SQ_KEY, RQ_KEY = 'metrics/PQ(M)', 'metrics/SQ(M)', 'metrics/RQ(M)'
# Objects at the app's settings: matched to an annotated object, matching none, annotated but not matched
FOUND_KEY = f'metrics/found_conf{APP_CONFIDENCE}(M)'
FALSE_KEY = f'metrics/false_conf{APP_CONFIDENCE}(M)'
MISSED_KEY = f'metrics/missed_conf{APP_CONFIDENCE}(M)'
PANOPTIC_KEYS = (PQ_KEY, SQ_KEY, RQ_KEY, FOUND_KEY, FALSE_KEY, MISSED_KEY)
# Objects at the app's settings on the validation frames that have boxes only (training/box_only_frames.py),
# matched by box overlap: those frames cannot be scored for masks, but they can be counted.
BOX_ONLY_FOUND_KEY = f'metrics/box_only_found_conf{APP_CONFIDENCE}(B)'
BOX_ONLY_FALSE_KEY = f'metrics/box_only_false_conf{APP_CONFIDENCE}(B)'
BOX_ONLY_MISSED_KEY = f'metrics/box_only_missed_conf{APP_CONFIDENCE}(B)'
BOX_ONLY_KEYS = (BOX_ONLY_FOUND_KEY, BOX_ONLY_FALSE_KEY, BOX_ONLY_MISSED_KEY)
# Names this project adds to Ultralytics' own
ADDED_KEYS = PANOPTIC_KEYS + BOX_ONLY_KEYS


def recall_at_confidence_key(kind):
    """kind: 'B' for boxes, 'M' for masks, as in Ultralytics' names."""
    return f'metrics/recall_conf{APP_CONFIDENCE}({kind})'


def recall_at_confidence(metric, confidence=APP_CONFIDENCE):
    """Share of annotated objects matched (overlap 0.5) by a detection at or above `confidence`.

    Read from the recall curve Ultralytics keeps for each class. With several classes, the mean over the
    classes in the validation frames. None if the validation produced no curve.
    """
    curve, grid = getattr(metric, 'r_curve', None), getattr(metric, 'px', None)
    if curve is None or grid is None:
        return None
    curve, grid = np.asarray(curve, dtype=float), np.asarray(grid, dtype=float)
    if curve.ndim != 2 or not curve.size or grid.shape != curve.shape[1:]:
        return None
    return float(np.interp(confidence, grid, curve.mean(axis=0)))


def epoch_report(trainer):
    """Losses, validation scores and fitness of the epoch that just ended, as {name: float}.

    'fitness' is what Ultralytics ranks epochs by (box plus mask mAP50-95 for segmentation; the raster trainer
    scores masks at each frame's own size); the epoch where it equals 'best_fitness' is the one saved as best.pt.
    Likewise the epoch whose PQ equals 'best_pq' is saved as best_pq.pt. 'patience' is the early-stopping limit in
    epochs and 'waited' how many epochs the score(s) early stopping watches have gone without improving.
    'checkpoint_bytes' is the space the run's weights folder takes after this epoch's saves.
    """
    report = {}
    tloss = getattr(trainer, 'tloss', None)
    if tloss is not None:
        report.update(trainer.label_loss_items(tloss, prefix='train'))
    report.update(getattr(trainer, 'metrics', None) or {})
    validation = getattr(getattr(trainer, 'validator', None), 'metrics', None)
    for attribute, kind in (('box', 'B'), ('seg', 'M')):
        value = recall_at_confidence(getattr(validation, attribute, None))
        if value is not None:
            report[recall_at_confidence_key(kind)] = value
    report['fitness'] = getattr(trainer, 'fitness', None)
    report['best_fitness'] = getattr(trainer, 'best_fitness', None)
    stopper = getattr(trainer, 'stopper', None)
    report['patience'] = getattr(stopper, 'patience', None)
    report['waited'] = getattr(stopper, 'waited', None)
    report['best_pq'] = getattr(trainer, 'best_pq', None)
    report['checkpoint_bytes'] = getattr(trainer, 'checkpoint_bytes', None)
    report['snapshot_count'] = getattr(trainer, 'snapshot_count_saved', None)
    return _numbers(report)


def _numbers(values):
    numbers = {}
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(number):
            numbers[name] = number
    return numbers


class EpochReporter:
    """Ultralytics callbacks that send each epoch's report through the worker's progress_update signal.

    After the last epoch Ultralytics validates the saved model (best.pt) once more; that report is kept in
    `saved_model` instead of being sent as another epoch.
    """

    def __init__(self, worker):
        self.worker = worker
        self.epoch_ended = False  # an epoch has trained and its report is not sent yet
        self.saved_model = {}

    def attach(self, model):
        model.add_callback('on_train_epoch_end', self.on_train_epoch_end)
        model.add_callback('on_fit_epoch_end', self.on_fit_epoch_end)

    def on_train_epoch_end(self, trainer):
        if self.worker.should_stop:
            trainer.stop = True
            return
        self.epoch_ended = True

    def on_fit_epoch_end(self, trainer):
        if self.worker.should_stop:
            return
        report = epoch_report(trainer)
        if self.epoch_ended:
            self.epoch_ended = False
            self.worker.progress_update.emit(trainer.epoch + 1, trainer.epochs, report)
        else:
            self.saved_model = {name: value for name, value in report.items() if name.startswith('metrics/')}


# Names for the completion message, in its order.
FINAL_NAMES = {
    'metrics/mAP50(B)': 'Box mAP50',
    'metrics/mAP50-95(B)': 'Box mAP50-95',
    'metrics/precision(B)': 'Box precision',
    'metrics/recall(B)': 'Box recall',
    recall_at_confidence_key('B'): f'Box recall at confidence {APP_CONFIDENCE}',
    'metrics/mAP50(M)': 'Mask mAP50',
    'metrics/mAP50-95(M)': 'Mask mAP50-95',
    'metrics/precision(M)': 'Mask precision',
    'metrics/recall(M)': 'Mask recall',
    recall_at_confidence_key('M'): f'Mask recall at confidence {APP_CONFIDENCE}',
    # The counts found, false and missed are in the saved-model comparison the training log ends with.
    PQ_KEY: f'Mask PQ at confidence {APP_CONFIDENCE}', SQ_KEY: f'Mask SQ at confidence {APP_CONFIDENCE}',
    RQ_KEY: f'Mask RQ at confidence {APP_CONFIDENCE}',
}


def final_metrics(saved_model):
    """The saved model's validation scores under readable names, for the completion message."""
    return {label: saved_model[name] for name, label in FINAL_NAMES.items() if name in saved_model}
