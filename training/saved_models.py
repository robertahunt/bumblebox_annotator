"""Which models a segmentation run keeps, why, and how they compare.

A run's weights folder holds:

- last.pt: the latest epoch, with the optimizer state, so training can resume;
- best.pt: the epoch with the highest Ultralytics fitness (box plus mask mAP50-95), as Ultralytics chooses it;
- best_pq.pt: the epoch with the highest panoptic quality at the app's settings (training/panoptic_quality.py);
- snapshot_epochNNN.pt: a few epochs spread across the run, weights only (no optimizer state; about a third of
  the size with AdamW), loadable for Run on Current Frame or scoring like any model. With the default of 5 they are at 20, 40,
  60 and 80% of the planned epochs and the last epoch trained.

saved_models.json beside them records, for each file, the epoch it came from (counted from 1, as in results.csv
and the training window), why it was kept, its size and that epoch's validation scores, with PQ for each colony.
At the end of training model_comparison.csv in the run folder lists the same side by side. The scores are those
the epoch was validated with during training: the saved weights are exactly the ones validated.
"""

import csv
import io
import json
import re
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from ultralytics.utils import LOGGER

from training.epoch_metrics import (BOX_ONLY_FALSE_KEY, BOX_ONLY_FOUND_KEY, FALSE_KEY, FOUND_KEY, MISSED_KEY,
                                    PQ_KEY, RQ_KEY, SQ_KEY)

STOP_ON_BOTH, STOP_ON_MAP, STOP_ON_PQ = 'both', 'map', 'pq'
STOP_ON_LABELS = {
    STOP_ON_BOTH: 'neither mAP fitness nor PQ improved',
    STOP_ON_MAP: 'mAP fitness did not improve',
    STOP_ON_PQ: 'PQ did not improve',
}
DEFAULT_SNAPSHOTS = 5
MAX_SNAPSHOTS = 10

BEST_PQ_NAME = 'best_pq.pt'
RECORD_NAME = 'saved_models.json'
COMPARISON_NAME = 'model_comparison.csv'
RECORD_FORMAT = 'bumblebox-saved-models-v1'
SNAPSHOT_PATTERN = re.compile(r'^snapshot_epoch(\d+)\.pt$')

CHOSEN_BY = {
    'best.pt': 'highest fitness (box + mask mAP50-95), as Ultralytics chooses it; the app offers this one',
    BEST_PQ_NAME: 'highest PQ at confidence 0.5, full-size masks, mean over colonies',
    'last.pt': 'latest epoch, with optimizer state for resuming',
}


def snapshot_name(epoch):
    """epoch: counted from 1."""
    return f'snapshot_epoch{int(epoch):03d}.pt'


def snapshot_epoch(name):
    found = SNAPSHOT_PATTERN.match(Path(name).name)
    return int(found.group(1)) if found else None


def snapshot_epochs(epochs, count):
    """Epochs (from 1) planned for snapshots: count - 1 spread evenly, and the last epoch.

    With 50 epochs and 5 snapshots: 10, 20, 30, 40, 50. A run that stops early also keeps its last epoch.
    """
    epochs, count = int(epochs), max(0, min(int(count), MAX_SNAPSHOTS))
    if count <= 0 or epochs <= 0:
        return []
    planned = {max(1, int(step * epochs / count + 0.5)) for step in range(1, count)}
    return sorted(planned | {epochs})


def configured_trainer(trainer_class, config, epochs, patience):
    """The trainer with a run's choice of early stopping and snapshots (config 'stop_on', 'snapshots'), and a line
    for the training log saying what will be kept."""
    stop_on = config.get('stop_on') or STOP_ON_BOTH
    snapshots = int(config.get('snapshots', DEFAULT_SNAPSHOTS))
    planned = snapshot_epochs(epochs, snapshots)
    kept = (f"weights-only snapshots at epochs {', '.join(map(str, planned))} (or the last epoch trained)"
            if planned else 'no snapshots')
    note = (f"Keeping best.pt (highest mAP fitness), {BEST_PQ_NAME} (highest PQ at confidence 0.5) and {kept}. "
            f"Training stops early after {patience} epochs in which {STOP_ON_LABELS[stop_on]}.")
    return partial(trainer_class, stop_on=stop_on, snapshots=snapshots), note


def checkpoint_space(folder):
    """(bytes, snapshot files) of the .pt files in a weights folder."""
    folder = Path(folder)
    files = [path for path in folder.glob('*.pt') if path.is_file()] if folder.is_dir() else []
    return sum(path.stat().st_size for path in files), sum(snapshot_epoch(path) is not None for path in files)


def megabytes(size):
    return f'{size / 1e6:.0f} MB' if size < 1e9 else f'{size / 1e9:.2f} GB'


class ScoreStopping:
    """Ultralytics' EarlyStopping (8.4.16), watching mAP fitness, PQ, or both.

    Each score counts as improved, as in Ultralytics, when it rises above its best so far (or its best is still 0).
    Training stops once every watched score has gone `patience` epochs without improving, so with 'both' neither
    best.pt nor best_pq.pt is cut short. Without PQ (a validator that does not score it) fitness alone is watched.
    `waited` is how many epochs that has been at the latest check.
    """

    def __init__(self, patience=50, stop_on=STOP_ON_BOTH, pq=lambda: None):
        if stop_on not in STOP_ON_LABELS:
            raise ValueError(f'Early stopping watches {", ".join(STOP_ON_LABELS)}, not {stop_on!r}')
        self.patience = patience or float('inf')
        self.stop_on = stop_on
        self.pq = pq
        self.best = {}  # 'fitness' / 'pq' -> (value, epoch)
        self.possible_stop = False
        self.waited = 0

    def watched(self):
        names = {STOP_ON_MAP: ('fitness',), STOP_ON_PQ: ('pq',), STOP_ON_BOTH: ('fitness', 'pq')}[self.stop_on]
        return [name for name in names if name in self.best] or ['fitness']

    @property
    def best_fitness(self):
        return self.best.get('fitness', (0.0, 0))[0]

    @property
    def best_epoch(self):
        return max((self.best[name][1] for name in self.watched() if name in self.best), default=0)

    def __call__(self, epoch, fitness):
        if fitness is None:  # no validation this epoch
            return False
        for name, value in (('fitness', fitness), ('pq', self.pq())):
            if value is None:
                continue
            best = self.best.get(name)
            if best is None or value > best[0] or best[0] == 0:
                self.best[name] = (float(value), epoch)
        self.waited = epoch - self.best_epoch
        self.possible_stop = self.waited >= self.patience - 1
        stop = self.waited >= self.patience
        if stop:
            bests = ', '.join(f"{'mAP fitness' if name == 'fitness' else 'PQ'} at epoch {self.best[name][1]}"
                              for name in ('fitness', 'pq') if name in self.best)
            LOGGER.info(f'EarlyStopping: training stopped after {self.waited} epochs in which '
                        f'{STOP_ON_LABELS[self.stop_on]}. Best {bests}.')
        return stop


class SavedModels:
    """saved_models.json in a run's weights folder: what each kept file is."""

    def __init__(self, folder, stop_on=STOP_ON_BOTH, patience=None, planned=()):
        self.path = Path(folder) / RECORD_NAME
        self.data = self._read() or {'format': RECORD_FORMAT, 'models': {}}
        self.data.update({'stop_on': stop_on, 'patience': patience, 'planned_snapshot_epochs': list(planned)})

    def _read(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get('format') == RECORD_FORMAT else None

    @property
    def models(self):
        return self.data['models']

    def record(self, name, epoch, scores, size, weights_only=False, colonies=None):
        """name: file in the weights folder; epoch: counted from 1; scores: that epoch's validation values."""
        snapshot = snapshot_epoch(name)
        self.models[name] = {
            'epoch': int(epoch),
            'chosen_by': CHOSEN_BY.get(name) or (f'snapshot at epoch {snapshot}' if snapshot else 'saved'),
            'weights_only': bool(weights_only),
            'bytes': int(size),
            'saved': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'scores': {key: float(value) for key, value in scores.items()},
            'colonies': colonies or {},
        }

    def forget(self, name):
        self.models.pop(name, None)

    def write(self, atomic_write):
        atomic_write(self.path, json.dumps(self.data, indent=1).encode())


def read_saved_models(folder):
    """The models recorded in a weights folder, or {} when there is no record."""
    try:
        data = json.loads((Path(folder) / RECORD_NAME).read_text())
    except (OSError, ValueError):
        return {}
    return data.get('models', {}) if isinstance(data, dict) else {}


# Columns of the comparison: (heading, score name in the record).
COMPARISON_SCORES = (
    ('Box mAP50-95', 'metrics/mAP50-95(B)'),
    ('Mask mAP50-95', 'metrics/mAP50-95(M)'),
    ('Fitness', 'fitness'),
    ('PQ', PQ_KEY),
    ('SQ', SQ_KEY),
    ('RQ', RQ_KEY),
    ('Found', FOUND_KEY),
    ('False', FALSE_KEY),
    ('Missed', MISSED_KEY),
    # On the validation frames that have boxes only (training/box_only_frames.py)
    ('Found (boxes only)', BOX_ONLY_FOUND_KEY),
    ('False (boxes only)', BOX_ONLY_FALSE_KEY),
)
BOX_ONLY_COLUMNS = (BOX_ONLY_FOUND_KEY, BOX_ONLY_FALSE_KEY)
COUNT_KEYS = (FOUND_KEY, FALSE_KEY, MISSED_KEY, *BOX_ONLY_COLUMNS)


def _model_order(item):
    name, entry = item
    order = {'best.pt': 0, BEST_PQ_NAME: 1, 'last.pt': 3}
    return order.get(name, 2), entry.get('epoch', 0), name


def comparison_rows(models):
    """One row per kept file: file, epoch, size and the comparison scores, then PQ per colony."""
    groups = []
    for entry in models.values():
        for group in entry.get('colonies') or {}:
            if group not in groups:
                groups.append(group)
    header = ['File', 'Epoch', 'Size (MB)', *(heading for heading, _ in COMPARISON_SCORES),
              *(f'PQ {group}' for group in groups)]
    rows = []
    for name, entry in sorted(models.items(), key=_model_order):
        scores, colonies = entry.get('scores', {}), entry.get('colonies') or {}
        rows.append([name, entry.get('epoch'), round(entry.get('bytes', 0) / 1e6, 1),
                     *(_score(key, scores.get(key)) for _, key in COMPARISON_SCORES),
                     *((colonies.get(group) or {}).get('PQ') for group in groups)])
    return header, rows


def _score(key, value):
    return int(value) if value is not None and key in COUNT_KEYS else value


def write_comparison(folder, models, atomic_write):
    """model_comparison.csv in a run folder; returns its path, or None without models."""
    if not models:
        return None
    header, rows = comparison_rows(models)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for row in rows:
        writer.writerow(['' if value is None else (f'{value:.5g}' if isinstance(value, float) else value)
                         for value in row])
    path = Path(folder) / COMPARISON_NAME
    atomic_write(path, buffer.getvalue().encode())
    return path


def comparison_text(models):
    """The comparison as fixed-width lines (without the per-colony columns, or the box-only counts of a run that
    had no box-only frames), for the training log."""
    header, rows = comparison_rows(models)
    width = 3 + len(COMPARISON_SCORES)
    optional = {3 + index for index, (_, key) in enumerate(COMPARISON_SCORES) if key in BOX_ONLY_COLUMNS}
    columns = [column for column in range(width)
               if column not in optional or any(row[column] is not None for row in rows)]
    header, rows = [header[column] for column in columns], [[row[column] for column in columns] for row in rows]
    width = len(columns)
    cells = [header] + [[_cell(value, column) for column, value in enumerate(row)] for row in rows]
    sizes = [max(len(row[column]) for row in cells) for column in range(width)]
    return '\n'.join('  '.join(cell.ljust(size) if column == 0 else cell.rjust(size)
                               for column, (cell, size) in enumerate(zip(row, sizes)))
                     for row in cells)


def _cell(value, column):
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.1f}' if column == 2 else f'{value:.4f}'  # column 2: size in MB
    return str(value)
