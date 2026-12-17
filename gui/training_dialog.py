"""
Training progress dialog for YOLO model training
"""

from pathlib import Path

from core.categories import BROOD_CATEGORIES, BROOD_MODEL_LABEL
from training.epoch_metrics import (ADDED_KEYS, APP_CONFIDENCE, BOX_ONLY_FALSE_KEY, BOX_ONLY_FOUND_KEY, BOX_ONLY_KEYS,
                                    BOX_ONLY_MISSED_KEY, FALSE_KEY, FOUND_KEY, MISSED_KEY, PQ_KEY, RQ_KEY, SQ_KEY,
                                    recall_at_confidence_key)
from training.image_size import FULL_RESOLUTION, FULL_RESOLUTION_LABEL
from training.saved_models import (BEST_PQ_NAME, COMPARISON_NAME, DEFAULT_SNAPSHOTS, MAX_SNAPSHOTS, STOP_ON_BOTH,
                                   STOP_ON_LABELS, STOP_ON_MAP, STOP_ON_PQ, comparison_text, megabytes,
                                   read_saved_models)
from collections import namedtuple

from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QProgressBar, QTextEdit, QGroupBox,
                             QFormLayout, QSpinBox, QComboBox, QCheckBox, QSlider, QMessageBox,
                             QFileDialog, QSplitter, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit)

STANDARD_WEIGHTS_LABEL = 'Standard pretrained weights (yolov8s-seg)'
# App setting: the depth folder last chosen for a depth-channel model (docs/depth_channel.md).
DEPTH_FOLDER_SETTING = 'training/depth_root'
from PyQt6.QtCore import Qt, QSettings, pyqtSlot
from PyQt6.QtGui import QFont
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


TRAINING, VALIDATION = 'Training', 'Validation'
# Sizes of yolov8s-seg checkpoints in FP32, for the space estimate: with AdamW's optimizer state, and weights only.
FULL_CHECKPOINT_BYTES, WEIGHTS_ONLY_BYTES = 146e6, 48e6
STOP_ON_CHOICES = (
    (STOP_ON_BOTH, 'When neither mAP nor PQ improves'),
    (STOP_ON_MAP, 'When mAP fitness stops improving'),
    (STOP_ON_PQ, 'When PQ stops improving'),
)
AT_APP_CONFIDENCE = f'at conf {APP_CONFIDENCE}'
# A panel's lines take these colours in order (checked for colour-blind separation on white).
LINE_COLOURS = ('#2a78d6', '#eb6834', '#1baf7a')
REFERENCE_INK = '#52514e'

# key: name in the worker's report; legend: in the plot; row: in the numbers table.
Line = namedtuple('Line', 'key legend row')
# group: lines of the same group share one line of the training log.
Panel = namedtuple('Panel', 'title axis lines group')


def _loss_panel(title, name):
    return Panel(title, 'Loss', (Line(f'train/{name}', TRAINING, f'{title}, training'),
                                 Line(f'val/{name}', VALIDATION, f'{title}, validation')), 'loss')


def _score_panels(kind, word, how=''):
    return (
        Panel(f'{word} mAP (validation{how})', 'mAP', (
            Line(f'metrics/mAP50({kind})', 'mAP50', f'{word} mAP50'),
            Line(f'metrics/mAP50-95({kind})', 'mAP50-95', f'{word} mAP50-95')), word),
        Panel(f'{word} precision and recall (validation{how})', 'Share', (
            Line(f'metrics/precision({kind})', 'Precision', f'{word} precision'),
            Line(f'metrics/recall({kind})', 'Recall', f'{word} recall'),
            Line(recall_at_confidence_key(kind), f'Recall {AT_APP_CONFIDENCE}', f'{word} recall {AT_APP_CONFIDENCE}')), word),
    )


PANELS = (
    # What Ultralytics reports for whole-frame mask and box training (results.csv names)
    _loss_panel('Box loss', 'box_loss'),
    _loss_panel('Mask loss', 'seg_loss'),
    _loss_panel('Class (confidence) loss', 'cls_loss'),
    _loss_panel('Box edge (DFL) loss', 'dfl_loss'),
    *_score_panels('B', 'Box'),
    # Masks are scored at each frame's own size (training/full_resolution_masks.py), not on Ultralytics' grid
    *_score_panels('M', 'Mask', ', full-size masks'),
    # What Run on Current Frame keeps, matched one-to-one at IoU 0.5, mean over colonies (training/panoptic_quality.py)
    Panel(f'Panoptic quality (validation, full-size masks, {AT_APP_CONFIDENCE})', 'Quality', (
        Line(PQ_KEY, 'PQ', 'PQ (picks best_pq.pt)'),
        Line(SQ_KEY, 'SQ', 'SQ, outlines of found objects'),
        Line(RQ_KEY, 'RQ', 'RQ, finding objects')), 'PQ'),
    Panel(f'Objects {AT_APP_CONFIDENCE} (validation)', 'Objects', (
        Line(FOUND_KEY, 'Found', f'Found {AT_APP_CONFIDENCE}'),
        Line(FALSE_KEY, 'False', f'False {AT_APP_CONFIDENCE}'),
        Line(MISSED_KEY, 'Missed', f'Missed {AT_APP_CONFIDENCE}')), 'PQ'),
    # The validation frames that have boxes only, counted by box overlap (training/box_only_frames.py)
    Panel(f'Objects {AT_APP_CONFIDENCE} on box-only frames (validation)', 'Objects', (
        Line(BOX_ONLY_FOUND_KEY, 'Found', f'Found {AT_APP_CONFIDENCE}, box-only frames'),
        Line(BOX_ONLY_FALSE_KEY, 'False', f'False {AT_APP_CONFIDENCE}, box-only frames'),
        Line(BOX_ONLY_MISSED_KEY, 'Missed', f'Missed {AT_APP_CONFIDENCE}, box-only frames')), 'Boxes only'),
    # Names the other trainings send
    Panel('Loss', 'Loss', (Line('train_loss', TRAINING, 'Loss, training'),
                           Line('val_loss', VALIDATION, 'Loss, validation')), None),
    Panel('Validation mAP', 'mAP', (Line('mAP50', 'mAP50', 'mAP50'), Line('mAP50-95', 'mAP50-95', 'mAP50-95'),
                                    Line('mAP75', 'mAP75', 'mAP75')), None),
    Panel('Validation mask IoU', 'IoU', (Line('Mask_IoU@0.5', 'Mask IoU@0.5', 'Mask IoU@0.5'),
                                         Line('Mask_IoU@0.5:0.95', 'Mask IoU@0.5:0.95', 'Mask IoU@0.5:0.95')), None),
    Panel('Validation box IoU', 'IoU', (Line('Box_IoU@0.5', 'Box IoU@0.5', 'Box IoU@0.5'),
                                        Line('Box_IoU@0.5:0.95', 'Box IoU@0.5:0.95', 'Box IoU@0.5:0.95')), None),
)
LOSS_WORDS = {'train/box_loss': 'box', 'train/seg_loss': 'mask', 'train/cls_loss': 'class', 'train/dfl_loss': 'DFL'}
FITNESS_ROW = 'Fitness (picks best.pt)'
# Reported but not for the table: the saved-model bookkeeping, learning rates, and a loss these runs do not use
NOT_LISTED = ('best_fitness', 'patience', 'waited', 'best_pq', 'checkpoint_bytes', 'snapshot_count',
              'train/sem_loss', 'val/sem_loss')
COUNT_KEYS = (FOUND_KEY, FALSE_KEY, MISSED_KEY, *BOX_ONLY_KEYS)
BEST_COLUMN, BEST_PQ_COLUMN = 3, 4
ROW_TIPS = {
    'loss': 'Lower is better. Validation loss rising while training loss falls means the model is fitting the '
            'training frames at the expense of new ones. A validation class loss far above the training one means '
            'the model is less confident on new frames than on the frames it trained on.',
    'mAP': "Ultralytics' average precision. It gives some credit beyond the most objects the model ever finds, so "
           'read it together with recall at conf 0.5.',
    'recall_app': f'Share of the annotated objects found by detections at confidence {APP_CONFIDENCE} or higher, '
                  'the cut-off Run on Current Frame uses. Measured the validation way, so it can differ by a few '
                  'percent from what the app finds on the same frames.',
    'fitness': 'Ultralytics ranks epochs by this: box mAP50-95, plus mask mAP50-95 for mask models. The epoch with '
               'the highest value is saved as best.pt.',
    'pq': f'Panoptic quality of what Run on Current Frame keeps (confidence {APP_CONFIDENCE}, NMS IoU 0.5), masks '
          'at full size, each prediction matched to at most one annotated object at IoU above 0.5. '
          'SQ: mean IoU of the matched pairs, how well found objects are outlined. RQ: found / (found + half the '
          'false + half the missed), how well objects are found. PQ = SQ x RQ. Each is the mean over 2021 '
          'colonies (other videos count as their own group). The epoch with the highest PQ is saved as best_pq.pt.',
    'objects': f'Objects at confidence {APP_CONFIDENCE} on all validation frames: found (matched to an annotated '
               'object at mask IoU above 0.5), false (matched to none) and missed (annotated, not found).',
    'box_only': f'Objects at confidence {APP_CONFIDENCE} on the validation frames that have boxes only (no masks), '
                'which mask scores cannot use: found (box overlapping an annotated box at IoU 0.5 or more, most '
                'confident first), false and missed. They do not choose best.pt or best_pq.pt.',
}


def _lower_is_better(key):
    return 'loss' in key or key in (FALSE_KEY, MISSED_KEY, BOX_ONLY_FALSE_KEY, BOX_ONLY_MISSED_KEY)


def _settling_epochs(count):
    """How many first epochs a chart's scale leaves out: none for short runs, then 1 in 20 (at least 2)."""
    return 0 if count <= 10 else max(2, count // 20)


def _has_best(key):
    return 'lr' not in key.split('/')[0] and 'learning_rate' not in key


def choose_model_to_load(parent, title, message, model_path):
    """Ask whether to load the model training saved. best.pt stays the default; when the run also kept
    best_pq.pt from a different epoch, it is offered as a second button. Returns the path to load, or None."""
    weights = Path(model_path).parent
    models = read_saved_models(weights)
    best, best_pq = models.get('best.pt'), models.get(BEST_PQ_NAME)
    if not (best and best_pq and (weights / BEST_PQ_NAME).exists() and best_pq.get('epoch') != best.get('epoch')):
        reply = QMessageBox.question(parent, title, message,
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.Yes)
        return model_path if reply == QMessageBox.StandardButton.Yes else None

    def scores(entry):
        values = entry.get('scores', {})
        return ', '.join(f'{label} {values[key]:.4f}' for label, key in (('mAP fitness', 'fitness'), ('PQ', PQ_KEY))
                         if values.get(key) is not None)

    details = (f"\n\nThis run kept two best models:\n"
               f"  best.pt: epoch {best['epoch']}, highest mAP fitness ({scores(best)})\n"
               f"  {BEST_PQ_NAME}: epoch {best_pq['epoch']}, highest PQ at confidence {APP_CONFIDENCE} "
               f"({scores(best_pq)})")
    box = QMessageBox(QMessageBox.Icon.Question, title, message + details, parent=parent)
    load_best = box.addButton(f"Load best.pt (epoch {best['epoch']})", QMessageBox.ButtonRole.AcceptRole)
    load_pq = box.addButton(f"Load {BEST_PQ_NAME} (epoch {best_pq['epoch']})", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Don't Load", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(load_best)
    box.exec()
    clicked = box.clickedButton()
    if clicked is load_best:
        return model_path
    return str(weights / BEST_PQ_NAME) if clicked is load_pq else None


class TrainingProgressDialog(QDialog):
    """Dialog showing YOLO training progress with metrics"""

    def __init__(self, parent=None, instance_focused=False):
        super().__init__(parent)
        self.setWindowTitle("YOLO Training Progress")
        self.setModal(True)
        self.setMinimumSize(900, 700)

        self.instance_focused = instance_focused  # Track if this is instance-focused training
        self.training_worker = None
        self.history = {}  # name -> [(epoch, value), ...]
        self.best = {}  # name -> (value, epoch)
        self.latest = {}  # name -> value in the latest report
        self.latest_epoch = None
        self.saved_epoch = None  # the epoch saved as best.pt
        self.saved_values = {}
        self.pq_epoch = None  # the epoch saved as best_pq.pt
        self.pq_values = {}
        self.stop_on = STOP_ON_BOTH  # which scores early stopping waits for (set_worker reads the run's choice)

        # Track completion status
        self.training_completed = False
        self.training_failed = False
        self.model_path = None
        self.final_metrics = {}

        self.init_ui()
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(1450, int(available.width() * 0.9)), min(1000, int(available.height() * 0.9)))

    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout(self)

        # Status label
        self.status_label = QLabel("Initializing...")
        self.status_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        layout.addWidget(self.status_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)

        # Checkpoints live in the project (often in Dropbox), so their space is shown as it grows.
        self.space_label = QLabel()
        self.space_label.setToolTip(
            'last.pt keeps the optimizer state so training can resume; best.pt and best_pq.pt are the epochs with '
            'the highest mAP fitness and PQ; snapshots are weights only, a few epochs spread across the run.')
        self.space_label.hide()
        layout.addWidget(self.space_label)

        # Training curves, then the numbers and the log; the dividers can be dragged.
        self.figure = Figure(figsize=(12, 5))
        self.canvas = FigureCanvas(self.figure)
        self._init_empty_plot()

        numbers_group = QGroupBox("Numbers")
        numbers_layout = QVBoxLayout(numbers_group)
        self.metrics_table = QTableWidget(0, 5)
        self.metrics_table.setHorizontalHeaderLabels(['', 'This epoch', 'Best so far', 'best.pt', BEST_PQ_NAME])
        self.metrics_table.horizontalHeaderItem(BEST_COLUMN).setToolTip(
            'The epoch saved as best.pt: the highest fitness (box + mask mAP50-95) so far. '
            'The app offers to load this one after training.')
        self.metrics_table.horizontalHeaderItem(BEST_PQ_COLUMN).setToolTip(
            f'The epoch saved as {BEST_PQ_NAME}: the highest panoptic quality at confidence {APP_CONFIDENCE} so far.')
        self.metrics_table.setColumnHidden(BEST_PQ_COLUMN, True)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metrics_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.metrics_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        header = self.metrics_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, BEST_COLUMN, BEST_PQ_COLUMN):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        numbers_layout.addWidget(self.metrics_table)

        log_group = QGroupBox("Training Log")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Courier", 9))
        log_layout.addWidget(self.log_text)

        lower = QSplitter(Qt.Orientation.Horizontal)
        lower.addWidget(numbers_group)
        lower.addWidget(log_group)
        lower.setStretchFactor(0, 2)
        lower.setStretchFactor(1, 3)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.canvas)
        splitter.addWidget(lower)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        layout.addWidget(splitter, 1)

        # Buttons
        button_layout = QHBoxLayout()

        self.stop_btn = QPushButton("Stop Training")
        self.stop_btn.clicked.connect(self.stop_training)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)

        button_layout.addStretch()

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        self.close_btn.setEnabled(False)
        button_layout.addWidget(self.close_btn)

        layout.addLayout(button_layout)

    def set_worker(self, worker):
        """Set the training worker and connect signals"""
        self.training_worker = worker
        self.stop_on = (getattr(worker, 'config', None) or {}).get('stop_on', STOP_ON_BOTH)

        worker.stage_update.connect(self.on_stage_update)
        worker.progress_update.connect(self.on_progress_update)
        worker.training_complete.connect(self.on_training_complete)
        worker.training_failed.connect(self.on_training_failed)
        worker.finished.connect(self.on_worker_finished)  # Connect to QThread's finished signal

        self.stop_btn.setEnabled(True)

    def stop_training(self):
        """Request training to stop"""
        if self.training_worker:
            self.log("Stopping training...")
            self.status_label.setText("Stopping training...")
            self.training_worker.stop()
            self.stop_btn.setEnabled(False)
            # Enable close button immediately so user can close once worker stops
            self.close_btn.setEnabled(True)

    @pyqtSlot()
    def on_worker_finished(self):
        """Handle worker thread finishing (for any reason)"""
        # Make sure close button is enabled when worker thread finishes
        if not self.close_btn.isEnabled():
            self.close_btn.setEnabled(True)
            if not self.training_completed and not self.training_failed:
                # Training was stopped by user
                self.status_label.setText("Training stopped by user")
                self.log("Training stopped.")

    @pyqtSlot(str)
    def on_stage_update(self, message):
        """Handle stage update"""
        self.status_label.setText(message)
        self.log(message)

    @pyqtSlot(int, int, dict)
    def on_progress_update(self, epoch, total_epochs, metrics):
        """One epoch's report: plot every value, update the numbers table, and log them."""
        self.progress_bar.setValue(int((epoch / total_epochs) * 100) if total_epochs else 0)
        self.status_label.setText(f"Training: Epoch {epoch}/{total_epochs}")

        metrics = metrics or {}
        saved = self._record(epoch, metrics)
        if metrics:
            self.update_plot()
            self._fill_table()
            self._show_space(metrics)
        if any('/' in name and name not in ADDED_KEYS for name in metrics):  # Ultralytics' own names
            self.log(self._epoch_log(epoch, total_epochs, metrics, saved))
        else:
            self.log(self._short_log(epoch, total_epochs, metrics))

    def _record(self, epoch, metrics):
        """Keep the epoch's values.

        Returns {file: how this epoch became that saved model}, for best.pt and best_pq.pt: 'better' than before,
        'equal' (Ultralytics replaces best.pt on equal fitness too, and best_pq.pt follows the same rule, so the
        saved model is then this later epoch), or None when this epoch was not saved as it.
        """
        previous_fitness = self.saved_values.get('fitness')
        previous_pq = self.pq_values.get(PQ_KEY)
        earlier_pq = [value for _, value in self.history.get(PQ_KEY, [])]
        self.latest, self.latest_epoch = dict(metrics), epoch
        for name, value in metrics.items():
            if name in NOT_LISTED or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            self.history.setdefault(name, []).append((epoch, value))
            if _has_best(name):
                best = self.best.get(name)
                if name == 'fitness':
                    better = best is None or value >= best[0]  # as Ultralytics picks the saved model
                else:
                    better = best is None or (value < best[0] if _lower_is_better(name) else value > best[0])
                if better:
                    self.best[name] = (value, epoch)
        saved = {'best.pt': None, BEST_PQ_NAME: None}
        fitness, best_fitness = metrics.get('fitness'), metrics.get('best_fitness')
        if fitness is not None and best_fitness is not None and fitness == best_fitness:
            self.saved_epoch, self.saved_values = epoch, dict(metrics)
            saved['best.pt'] = 'equal' if previous_fitness is not None and fitness <= previous_fitness else 'better'
        pq = metrics.get(PQ_KEY)
        if pq is not None:
            # The trainer says which PQ is best_pq.pt's; a trainer that does not is held to the same rule here.
            best_pq = metrics.get('best_pq', max(earlier_pq + [pq]))
            if pq == best_pq:
                self.pq_epoch, self.pq_values = epoch, dict(metrics)
                saved[BEST_PQ_NAME] = 'equal' if previous_pq is not None and pq <= previous_pq else 'better'
        return saved

    def _rows(self):
        """(name, label, tip) for each value to list, in plotting order."""
        rows, listed = [], set()
        for panel in PANELS:
            for line in panel.lines:
                if line.key in self.history:
                    tip = ROW_TIPS['loss'] if panel.axis == 'Loss' else (
                        ROW_TIPS['box_only'] if line.key in BOX_ONLY_KEYS else
                        ROW_TIPS['recall_app'] if line.key.startswith('metrics/recall_conf') else
                        ROW_TIPS['mAP'] if panel.axis == 'mAP' else
                        ROW_TIPS['pq'] if panel.axis == 'Quality' else
                        ROW_TIPS['objects'] if panel.axis == 'Objects' else '')
                    rows.append((line.key, line.row, tip))
                    listed.add(line.key)
        if 'fitness' in self.history:
            rows.append(('fitness', FITNESS_ROW, ROW_TIPS['fitness']))
            listed.add('fitness')
        # Anything else a trainer sends under its own name (learning rates are left out)
        rows += [(name, name, '') for name in self.history
                 if name not in listed and '/' not in name]
        return rows

    def _fill_table(self):
        rows = self._rows()
        table = self.metrics_table
        table.setRowCount(len(rows))
        table.horizontalHeaderItem(BEST_COLUMN).setText(
            f'best.pt (epoch {self.saved_epoch})' if self.saved_epoch else 'best.pt')
        table.horizontalHeaderItem(BEST_PQ_COLUMN).setText(
            f'{BEST_PQ_NAME} (epoch {self.pq_epoch})' if self.pq_epoch else BEST_PQ_NAME)
        table.setColumnHidden(BEST_PQ_COLUMN, self.pq_epoch is None)
        table.horizontalHeaderItem(1).setText(f'Epoch {self.latest_epoch}' if self.latest_epoch else 'This epoch')
        for row, (name, label, tip) in enumerate(rows):
            best = self.best.get(name)
            cells = (
                label,
                self._number(self.latest.get(name), name),
                f'{self._number(best[0], name)} (epoch {best[1]})' if best else '',
                self._number(self.saved_values.get(name), name),
                self._number(self.pq_values.get(name), name),
            )
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if tip:
                    item.setToolTip(tip)
                table.setItem(row, column, item)

    @staticmethod
    def _number(value, name=None):
        if value is None:
            return ''
        return f'{value:.0f}' if name in COUNT_KEYS else f'{value:.4f}'

    def _show_space(self, metrics):
        size = metrics.get('checkpoint_bytes')
        if size is None:
            return
        snapshots = int(metrics.get('snapshot_count') or 0)
        kept = 'last.pt, best.pt' + (f', {BEST_PQ_NAME}' if self.pq_epoch else '')
        if snapshots:
            kept += f" and {snapshots} weights-only snapshot{'s' if snapshots != 1 else ''}"
        self.space_label.setText(f'Checkpoints in this run: {megabytes(size)} ({kept})')
        self.space_label.show()

    def _epoch_log(self, epoch, total_epochs, metrics, saved):
        """Every value of the epoch, a few lines per epoch."""
        lines = [f"Epoch {epoch}/{total_epochs}"]
        losses = []
        for train, word in LOSS_WORDS.items():
            validation = 'val/' + train.split('/', 1)[1]
            if train in metrics or validation in metrics:
                losses.append(f"{word} {self._number(metrics.get(train)) or '-'} / "
                              f"{self._number(metrics.get(validation)) or '-'}")
        if losses:
            lines.append("  Loss (training / validation): " + ", ".join(losses))
        for word, title in (('Box', 'Box'), ('Mask', 'Mask'), ('PQ', AT_APP_CONFIDENCE.capitalize()),
                            ('Boxes only', f'Box-only frames {AT_APP_CONFIDENCE}')):
            values = [f"{line.legend} {self._number(metrics[line.key], line.key)}" for panel in PANELS
                      if panel.group == word for line in panel.lines if line.key in metrics]
            if values:
                lines.append(f"  {title}: " + ", ".join(values))
        for name, epoch_saved, score, value in (
                ('best.pt', self.saved_epoch, 'fitness', metrics.get('fitness')),
                (BEST_PQ_NAME, self.pq_epoch, 'PQ', metrics.get(PQ_KEY))):
            if not epoch_saved or value is None:
                continue
            note = f"  {name}: epoch {epoch_saved}"
            if saved.get(name) == 'better':
                note += f", new best ({score} {value:.4f})"
            elif saved.get(name) == 'equal':
                note += f", same {score} as the best before ({value:.4f}), so {name} is replaced"
            else:
                waited = epoch - epoch_saved
                note += f"; {waited} epoch{'s' if waited != 1 else ''} without a higher {score}"
            lines.append(note)
        stopping = self._stopping_note(epoch, metrics)
        if stopping:
            lines.append(stopping)
        return "\n".join(lines)

    def _stopping_note(self, epoch, metrics):
        """How long the score(s) early stopping waits for have stalled, and its limit."""
        patience = metrics.get('patience')
        if patience is None or patience == float('inf') or not self.saved_epoch:
            return None
        stop_on = self.stop_on if PQ_KEY in metrics else STOP_ON_MAP
        waited = metrics.get('waited')
        if waited is None:  # a trainer that does not say: Ultralytics' rule on fitness
            waited, stop_on = epoch - self.saved_epoch, STOP_ON_MAP
        waited = int(waited)
        if not waited:
            return None
        return (f"  Early stopping: {waited} of {int(patience)} epochs in which "
                f"{STOP_ON_LABELS.get(stop_on, STOP_ON_LABELS[STOP_ON_BOTH])}")

    def _short_log(self, epoch, total_epochs, metrics):
        """The one-line log the other trainings have always had."""
        log_msg = f"Epoch {epoch}/{total_epochs}"
        if metrics:
            log_msg += f" - Loss: {metrics.get('train_loss', 0):.4f}"
            if self.instance_focused:
                log_msg += f" - Mask IoU@0.5: {metrics.get('Mask_IoU@0.5', 0):.4f}"
            else:
                log_msg += f" - mAP50: {metrics.get('mAP50', 0):.4f}"
            if PQ_KEY in metrics:
                log_msg += f" - PQ {AT_APP_CONFIDENCE}: {metrics[PQ_KEY]:.4f}"
        return log_msg

    def _init_empty_plot(self):
        """Initialize empty plot structure"""
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(0.5, 0.5, 'Waiting for the first epoch...', ha='center', va='center',
                  transform=axis.transAxes, fontsize=10, color='gray')
        self.canvas.draw()

    def update_plot(self):
        """One small chart per panel that has values, with the saved model's epoch marked."""
        panels = [panel for panel in PANELS if any(line.key in self.history for line in panel.lines)]
        if not panels:
            return
        self.figure.clear()
        columns = len(panels) if len(panels) <= 2 else 3 if len(panels) <= 6 else 4
        rows = -(-len(panels) // columns)
        for index, panel in enumerate(panels):
            axis = self.figure.add_subplot(rows, columns, index + 1)
            colour, plotted, later = iter(LINE_COLOURS), 0, []
            for line in panel.lines:
                series_colour = next(colour)
                if line.key not in self.history:
                    continue
                epochs, values = zip(*self.history[line.key])
                later += values[_settling_epochs(len(values)):]
                axis.plot(epochs, values, color=series_colour, linewidth=2,
                          linestyle='--' if line.legend == VALIDATION else '-',
                          marker='o' if len(epochs) == 1 else None, markersize=4, label=line.legend)
                plotted += 1
            if later and len(later) < sum(len(self.history[line.key]) for line in panel.lines if line.key in self.history):
                # The first epochs can be far off (a validation mask loss of 7 against 1.3 later), which would
                # flatten everything after them; scale to the later epochs and let the first ones leave the chart.
                low, high = min(later), max(later)
                margin = (high - low) * 0.08 or abs(high) * 0.05 or 0.05
                axis.set_ylim(low - margin, high + margin)
            if self.saved_epoch:
                axis.axvline(self.saved_epoch, color=REFERENCE_INK, linestyle=':', linewidth=1)
            if self.pq_epoch:
                axis.axvline(self.pq_epoch, color=REFERENCE_INK, linestyle='-.', linewidth=1)
            axis.set_title(panel.title, fontsize=9)
            axis.set_xlabel('Epoch', fontsize=8)
            axis.set_ylabel(panel.axis, fontsize=8)
            axis.tick_params(labelsize=7)
            axis.xaxis.get_major_locator().set_params(integer=True)
            axis.grid(True, alpha=0.3)
            for side in ('top', 'right'):
                axis.spines[side].set_visible(False)
            if plotted > 1:
                axis.legend(fontsize=7, frameon=False)
        marks = ([f'Dotted line: best.pt (mAP fitness), epoch {self.saved_epoch}'] if self.saved_epoch else []) + (
            [f'Dash-dot line: {BEST_PQ_NAME} (PQ), epoch {self.pq_epoch}'] if self.pq_epoch else [])
        if marks:
            self.figure.suptitle('. '.join(marks), fontsize=8, color=REFERENCE_INK)
        self.figure.tight_layout(rect=(0, 0, 1, 0.96) if marks else (0, 0, 1, 1))
        self.canvas.draw()

    @pyqtSlot(str, dict)
    def on_training_complete(self, model_path, final_metrics):
        """Handle training completion"""
        self.training_completed = True
        self.model_path = model_path
        self.final_metrics = final_metrics

        self.progress_bar.setValue(100)
        self.status_label.setText("✓ Training Complete!")

        msg = f"Training complete!\nModel saved to: {model_path}\n\n"
        if self.saved_epoch:
            msg += f"best.pt: epoch {self.saved_epoch} (highest mAP fitness), validated again after the last epoch.\n"
        if self.pq_epoch:
            msg += f"{BEST_PQ_NAME}: epoch {self.pq_epoch} (highest PQ).\n"
        msg += "Final Metrics (best.pt):\n"
        for key, value in final_metrics.items():
            msg += f"  {key}: {value:.4f}\n"
        msg += self.saved_models_summary(model_path)

        self.log(msg)

        self.stop_btn.setEnabled(False)
        self.close_btn.setEnabled(True)

    @staticmethod
    def saved_models_summary(model_path):
        """The run's kept models side by side, from saved_models.json beside best.pt; '' when there is none."""
        weights = Path(model_path).parent if model_path else None
        models = read_saved_models(weights) if weights else {}
        if not models:
            return ''
        text = ('\nSaved models (scores from the epoch each was validated during training; '
                f'found, false and missed at confidence {APP_CONFIDENCE}):\n' + comparison_text(models) + '\n')
        comparison = weights.parent / COMPARISON_NAME
        if comparison.exists():
            text += f'Also in {comparison}, with PQ for each colony.\n'
        return text

    @pyqtSlot(str)
    def on_training_failed(self, error_message):
        """Handle training failure"""
        self.training_failed = True

        self.status_label.setText("✗ Training Failed")
        self.log(f"ERROR: {error_message}")

        self.stop_btn.setEnabled(False)
        self.close_btn.setEnabled(True)

    def log(self, message):
        """Append message to log"""
        self.log_text.append(message)
        # Auto-scroll to bottom
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )


class TrainingConfigDialog(QDialog):
    """Dialog for configuring YOLO training parameters"""
    
    def __init__(self, parent=None, current_model_path=None, stage2=False, sahi=False, beehavesque=False,
                 instance_focused=False, start_from=False):
        super().__init__(parent)
        self.start_from = start_from  # offer to continue from a trained model (whole-frame segmentation)
        self.stage2 = stage2
        self.sahi = sahi
        self.beehavesque = beehavesque
        self.instance_focused = instance_focused
        
        if beehavesque:
            title = "Configure Beehavesque Training"
        elif sahi:
            title = "Configure SAHI Training"
        elif instance_focused:
            title = "Configure Instance-Focused Training"
        elif stage2:
            title = "Configure Stage 2 Training"
        else:
            title = "Configure YOLO Training"
        
        self.setWindowTitle(title)
        self.setModal(True)
        self.current_model_path = current_model_path
        
        self.init_ui()
        
    def init_ui(self):
        """Initialize UI"""
        layout = QVBoxLayout(self)
        
        # Info label
        if self.beehavesque:
            info_text = (
                "Configure parameters for training the Beehavesque model with temporal context.\n"
                "This model uses previous/current/next frames as RGB channels to learn motion patterns.\n"
                "Training uses tiled crops with enhanced augmentation for improved detection.\n"
                "The current model will be backed up before training starts."
            )
        elif self.sahi:
            info_text = (
                "Configure parameters for training the SAHI model with enhanced augmentation.\n"
                "This model is trained on full images with aggressive data augmentation,\n"
                "optimized for sliced inference on large images.\n"
                "The current model will be backed up before training starts."
            )
        elif self.instance_focused:
            info_text = (
                "Configure parameters for training the Instance-Focused refinement model.\n"
                "Training crops are generated around each bee with configurable padding, resized to uniform size.\n"
                "Only the primary instance is labeled in each crop (other bees are ignored).\n"
                "The current model will be backed up before training starts."
            )
        elif self.stage2:
            info_text = (
                "Configure parameters for training the Stage 2 fine-grained refinement model.\n"
                "Training crops are generated around each bee, with all visible bees labeled.\n"
                "The current model will be backed up before training starts."
            )
        else:
            info_text = (
                "Configure parameters for training the YOLO coarse detection model.\n"
                "The current model will be backed up before training starts."
            )
        info_label = QLabel(info_text)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        # Training parameters
        params_group = QGroupBox("Training Parameters")
        params_layout = QFormLayout()
        
        # Epochs
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 1000)
        if self.sahi or self.beehavesque:
            self.epochs_spin.setValue(100)  # More epochs for SAHI/Beehavesque training
        elif self.instance_focused:
            self.epochs_spin.setValue(100)  # More epochs for instance-focused training
        else:
            self.epochs_spin.setValue(50)
        self.epochs_spin.setSuffix(" epochs")
        params_layout.addRow("Epochs:", self.epochs_spin)
        
        # Batch size
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        if self.sahi or self.beehavesque:
            self.batch_spin.setValue(8)  # Smaller batch for larger images
        elif self.instance_focused:
            self.batch_spin.setValue(16)  # Larger batch for uniform-sized crops
        else:
            self.batch_spin.setValue(4)  # Safer default for full-frame segmentation masks
        params_layout.addRow("Batch Size:", self.batch_spin)
        
        # Image size
        self.imgsz_combo = QComboBox()
        if self.sahi or self.beehavesque:
            self.imgsz_combo.addItems(['640', '800', '1024', '1280', '1536'])
            self.imgsz_combo.setCurrentText('640')  # Larger size for SAHI/Beehavesque
        else:
            self.imgsz_combo.addItems(['320', '480', '640', '800', '1024', '1280', '1536', '1920'])
            self.imgsz_combo.setCurrentText('640')
        if not (self.stage2 or self.sahi or self.beehavesque or self.instance_focused):
            self.imgsz_combo.addItems(['2560', '3072', '3584'])
            self.imgsz_combo.addItem(FULL_RESOLUTION_LABEL, FULL_RESOLUTION)
        self.imgsz_combo.setToolTip(
            'Model input size in pixels, not the display size. Aspect ratio is preserved with padding. '
            'Higher sizes retain more detail but need more GPU memory. '
            'For 2560 and above, start with batch size 1 and compare held-out masks '
            'at the same input size.')
        params_layout.addRow("Image Size:", self.imgsz_combo)
        self.imgsz_combo.currentIndexChanged.connect(self.on_image_size_changed)

        if self.start_from:
            self.start_combo = QComboBox()
            self.start_combo.addItem(STANDARD_WEIGHTS_LABEL, None)
            self.start_combo.setToolTip(
                'Standard pretrained weights start from a general-purpose model. '
                'A trained model of the same annotation type continues from what it learned, '
                'for example at a larger image size. Its file is not changed.')
            choose = QPushButton('Choose Model...')
            choose.clicked.connect(self.choose_start_weights)
            start_row = QHBoxLayout()
            start_row.addWidget(self.start_combo, 1)
            start_row.addWidget(choose)
            params_layout.addRow("Start From:", start_row)

            self.depth_check = QCheckBox('Add depth')
            self.depth_check.setToolTip(
                'Give the model each frame\'s depth map as a fourth input channel, next to colour. '
                'Starting from a colour-only model, the depth input begins at zero weight, so the model '
                'starts as that model and learns what depth is worth. See docs/depth_channel.md.')
            self.depth_folder_edit = QLineEdit(str(QSettings().value(DEPTH_FOLDER_SETTING, '') or ''))
            self.depth_folder_edit.setPlaceholderText('Depth folder (holds run_info.json and one folder per video)')
            choose_depth = QPushButton('Choose Folder...')
            choose_depth.clicked.connect(self.choose_depth_folder)
            depth_row = QHBoxLayout()
            depth_row.addWidget(self.depth_check)
            depth_row.addWidget(self.depth_folder_edit, 1)
            depth_row.addWidget(choose_depth)
            params_layout.addRow("Depth Channel:", depth_row)
            self.depth_check.toggled.connect(self.depth_folder_edit.setEnabled)
            self.depth_check.toggled.connect(choose_depth.setEnabled)
            self.depth_folder_edit.setEnabled(False)
            choose_depth.setEnabled(False)

        # Learning rate
        self.lr_combo = QComboBox()
        self.lr_combo.addItems(['0.0001', '0.0005', '0.001', '0.005', '0.01'])
        self.lr_combo.setCurrentText('0.001')
        params_layout.addRow("Learning Rate:", self.lr_combo)
        
        # Patience (early stopping)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(1, 100)
        if self.sahi or self.beehavesque:
            self.patience_spin.setValue(20)  # More patience for SAHI/Beehavesque
        elif self.instance_focused:
            self.patience_spin.setValue(20)  # More patience for instance-focused
        else:
            self.patience_spin.setValue(10)
        self.patience_spin.setSuffix(" epochs")
        self.patience_spin.setToolTip("Stop training if no improvement for this many epochs")
        params_layout.addRow("Patience:", self.patience_spin)

        # Mask trainings keep best.pt (mAP fitness), best_pq.pt (PQ) and weights-only snapshots.
        self.keeps_models = not (self.stage2 or self.sahi or self.beehavesque)
        if self.keeps_models:
            self.stop_on_combo = QComboBox()
            for value, label in STOP_ON_CHOICES:
                self.stop_on_combo.addItem(label, value)
            self.stop_on_combo.setToolTip(
                'Training keeps two best models: best.pt, the epoch with the highest mAP fitness (box + mask '
                f'mAP50-95, as Ultralytics chooses), and {BEST_PQ_NAME}, the epoch with the highest panoptic quality '
                f'at confidence {APP_CONFIDENCE}. Early stopping waits Patience epochs without improvement in the '
                'score(s) chosen here; with both, neither best is cut short.')
            params_layout.addRow("Early Stopping:", self.stop_on_combo)

            self.snapshots_spin = QSpinBox()
            self.snapshots_spin.setRange(0, MAX_SNAPSHOTS)
            self.snapshots_spin.setValue(DEFAULT_SNAPSHOTS)
            self.snapshots_spin.setToolTip(
                'Weights-only checkpoints spread across the run, named by epoch (with 5: at 20, 40, 60 and 80% of '
                'the epochs and the last epoch). Each is about a third of a full checkpoint and loads like any '
                'model, for Run on Current Frame or scoring. 0 keeps none.')
            self.snapshots_spin.valueChanged.connect(self.on_snapshots_changed)
            params_layout.addRow("Snapshots:", self.snapshots_spin)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        if self.keeps_models:
            # Below the group, as the full-resolution note: a wrapped label in a form row is cut short.
            self.space_note = QLabel()
            self.space_note.setWordWrap(True)
            layout.addWidget(self.space_note)
            self.on_snapshots_changed(self.snapshots_spin.value())

        # Below the group, not inside the form: a wrapped label in a form row is cut short.
        self.full_resolution_note = QLabel(
            'Full resolution uses the longest image side in the training data, so no image is '
            'reduced. The training log shows the size in pixels. It needs the most memory, so '
            'Batch Size has been set to 1. Raise it only after a run at 1 has worked.')
        self.full_resolution_note.setWordWrap(True)
        self.full_resolution_note.hide()
        layout.addWidget(self.full_resolution_note)
        
        # Data Export Options
        export_group = QGroupBox("Data Export")
        export_layout = QFormLayout()
        
        self.export_coco_checkbox = QCheckBox()
        self.export_coco_checkbox.setChecked(True)
        self.export_coco_checkbox.setToolTip(
            "Export COCO annotations before training starts.\n"
            "Recommended to ensure training uses latest annotations."
        )
        export_layout.addRow("Export COCO Annotations:", self.export_coco_checkbox)
        
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)
        
        # Model Type Selection (only for coarse YOLO training)
        if not (self.stage2 or self.sahi or self.beehavesque or self.instance_focused):
            model_type_group = QGroupBox("Model Type")
            model_type_layout = QFormLayout()
            
            self.model_type_combo = QComboBox()
            self.model_type_combo.addItems(["Bee", "Chamber", "Hive", "Pollen", "Nectar source", BROOD_MODEL_LABEL])
            self.model_type_combo.setCurrentText("Bee")
            self.model_type_combo.setToolTip(
                "Select which annotation type to train on:\n"
                "• Bee: Per-frame multi-instance bee annotations\n"
                "• Chamber: Video-level chamber masks\n"
                "• Hive: Visible nest masks (scope follows project settings)\n"
                "• Pollen: Video-level pollen masks\n"
                "• Nectar source: Frame-specific visible nectar source masks\n"
                "• Brood: Eight frame-specific appearance classes, including queen brood (experimental)"
            )
            self.model_type_combo.currentTextChanged.connect(self.on_model_type_changed)
            model_type_layout.addRow("Annotation Type:", self.model_type_combo)
            self.brood_review_check = QCheckBox('All visible brood reviewed in train/validation frames')
            self.brood_review_check.setToolTip(
                f'Include only frames reviewed for all {len(BROOD_CATEGORIES)} brood appearance classes, '
                'including queen brood. Unlabeled visible brood would otherwise become background during training. '
                'Not Clear brood is greyed out in the training images, not learned. '
                'Label visible pixels only, not history-reconstructed or hidden surfaces.')
            self.brood_review_check.hide()
            model_type_layout.addRow(self.brood_review_check)
            
            model_type_group.setLayout(model_type_layout)
            layout.addWidget(model_type_group)
        
        # SAHI/Beehavesque specific parameters
        if self.sahi or self.beehavesque:
            if self.beehavesque:
                param_group = QGroupBox("Temporal Crop Parameters")
            else:
                param_group = QGroupBox("SAHI Random Crop Parameters")
            sahi_layout = QFormLayout()
            
            # Crop size
            self.crop_size_spin = QSpinBox()
            self.crop_size_spin.setRange(320, 1536)
            self.crop_size_spin.setSingleStep(64)
            self.crop_size_spin.setValue(640)
            self.crop_size_spin.setSuffix(" px")
            if self.beehavesque:
                self.crop_size_spin.setToolTip("Size of temporal image crops (should match slice size at inference)")
            else:
                self.crop_size_spin.setToolTip("Size of random crops (should match SAHI slice size at inference)")
            sahi_layout.addRow("Crop Size:", self.crop_size_spin)
            
            # Maximum number of crops per image
            self.max_crops_spin = QSpinBox()
            self.max_crops_spin.setRange(1, 20)
            self.max_crops_spin.setValue(10)
            self.max_crops_spin.setToolTip(
                "Maximum crops per image. Actual number is determined by instance count:\n"
                "1-2 instances → 2 crops, 3-5 instances → 3 crops,\n"
                "6-10 instances → 5 crops, 11+ instances → 8 crops"
            )
            sahi_layout.addRow("Max Crops Per Image:", self.max_crops_spin)
            
            # Include full images checkbox
            self.include_full_checkbox = QCheckBox()
            self.include_full_checkbox.setChecked(True)
            if self.beehavesque:
                self.include_full_checkbox.setToolTip("Include full temporal images in addition to crops")
            else:
                self.include_full_checkbox.setToolTip("Include full images in addition to crops")
            sahi_layout.addRow("Include Full Images:", self.include_full_checkbox)
            
            param_group.setLayout(sahi_layout)
            layout.addWidget(param_group)
            
            # Data augmentation parameters for SAHI
            aug_group = QGroupBox("Data Augmentation")
            aug_layout = QFormLayout()
            
            # HSV augmentation
            hsv_h_layout = QHBoxLayout()
            self.hsv_h_slider = QSlider(Qt.Orientation.Horizontal)
            self.hsv_h_slider.setRange(0, 50)
            self.hsv_h_slider.setValue(15)  # 0.015 * 1000
            self.hsv_h_slider.setTickInterval(5)
            self.hsv_h_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.hsv_h_label = QLabel("0.015")
            self.hsv_h_slider.valueChanged.connect(lambda v: self.hsv_h_label.setText(f"{v/1000:.3f}"))
            hsv_h_layout.addWidget(self.hsv_h_slider)
            hsv_h_layout.addWidget(self.hsv_h_label)
            aug_layout.addRow("HSV-Hue:", hsv_h_layout)
            
            hsv_s_layout = QHBoxLayout()
            self.hsv_s_slider = QSlider(Qt.Orientation.Horizontal)
            self.hsv_s_slider.setRange(0, 100)
            self.hsv_s_slider.setValue(70)  # 0.7 * 100
            self.hsv_s_slider.setTickInterval(10)
            self.hsv_s_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.hsv_s_label = QLabel("0.70")
            self.hsv_s_slider.valueChanged.connect(lambda v: self.hsv_s_label.setText(f"{v/100:.2f}"))
            hsv_s_layout.addWidget(self.hsv_s_slider)
            hsv_s_layout.addWidget(self.hsv_s_label)
            aug_layout.addRow("HSV-Saturation:", hsv_s_layout)
            
            hsv_v_layout = QHBoxLayout()
            self.hsv_v_slider = QSlider(Qt.Orientation.Horizontal)
            self.hsv_v_slider.setRange(0, 100)
            self.hsv_v_slider.setValue(40)  # 0.4 * 100
            self.hsv_v_slider.setTickInterval(10)
            self.hsv_v_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.hsv_v_label = QLabel("0.40")
            self.hsv_v_slider.valueChanged.connect(lambda v: self.hsv_v_label.setText(f"{v/100:.2f}"))
            hsv_v_layout.addWidget(self.hsv_v_slider)
            hsv_v_layout.addWidget(self.hsv_v_label)
            aug_layout.addRow("HSV-Value:", hsv_v_layout)
            
            # Geometric augmentation
            self.degrees_spin = QSpinBox()
            self.degrees_spin.setRange(0, 45)
            self.degrees_spin.setValue(10)
            self.degrees_spin.setSuffix("°")
            self.degrees_spin.setToolTip("Image rotation range")
            aug_layout.addRow("Rotation:", self.degrees_spin)
            
            translate_layout = QHBoxLayout()
            self.translate_slider = QSlider(Qt.Orientation.Horizontal)
            self.translate_slider.setRange(0, 50)
            self.translate_slider.setValue(20)  # 0.2 * 100
            self.translate_slider.setTickInterval(5)
            self.translate_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.translate_label = QLabel("0.20")
            self.translate_slider.valueChanged.connect(lambda v: self.translate_label.setText(f"{v/100:.2f}"))
            translate_layout.addWidget(self.translate_slider)
            translate_layout.addWidget(self.translate_label)
            aug_layout.addRow("Translation:", translate_layout)
            
            scale_layout = QHBoxLayout()
            self.scale_slider = QSlider(Qt.Orientation.Horizontal)
            self.scale_slider.setRange(0, 100)
            self.scale_slider.setValue(90)  # 0.9 * 100
            self.scale_slider.setTickInterval(10)
            self.scale_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.scale_label = QLabel("0.90")
            self.scale_slider.valueChanged.connect(lambda v: self.scale_label.setText(f"{v/100:.2f}"))
            scale_layout.addWidget(self.scale_slider)
            scale_layout.addWidget(self.scale_label)
            aug_layout.addRow("Scale:", scale_layout)
            
            # Flip probabilities
            flipud_layout = QHBoxLayout()
            self.flipud_slider = QSlider(Qt.Orientation.Horizontal)
            self.flipud_slider.setRange(0, 100)
            self.flipud_slider.setValue(50)  # 0.5 * 100
            self.flipud_slider.setTickInterval(10)
            self.flipud_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.flipud_label = QLabel("0.50")
            self.flipud_slider.valueChanged.connect(lambda v: self.flipud_label.setText(f"{v/100:.2f}"))
            flipud_layout.addWidget(self.flipud_slider)
            flipud_layout.addWidget(self.flipud_label)
            aug_layout.addRow("Flip Up-Down:", flipud_layout)
            
            fliplr_layout = QHBoxLayout()
            self.fliplr_slider = QSlider(Qt.Orientation.Horizontal)
            self.fliplr_slider.setRange(0, 100)
            self.fliplr_slider.setValue(50)  # 0.5 * 100
            self.fliplr_slider.setTickInterval(10)
            self.fliplr_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.fliplr_label = QLabel("0.50")
            self.fliplr_slider.valueChanged.connect(lambda v: self.fliplr_label.setText(f"{v/100:.2f}"))
            fliplr_layout.addWidget(self.fliplr_slider)
            fliplr_layout.addWidget(self.fliplr_label)
            aug_layout.addRow("Flip Left-Right:", fliplr_layout)
            
            # Advanced augmentation probabilities
            mosaic_layout = QHBoxLayout()
            self.mosaic_slider = QSlider(Qt.Orientation.Horizontal)
            self.mosaic_slider.setRange(0, 100)
            self.mosaic_slider.setValue(10)  # 0.1 * 100
            self.mosaic_slider.setTickInterval(10)
            self.mosaic_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.mosaic_label = QLabel("0.10")
            self.mosaic_slider.valueChanged.connect(lambda v: self.mosaic_label.setText(f"{v/100:.2f}"))
            mosaic_layout.addWidget(self.mosaic_slider)
            mosaic_layout.addWidget(self.mosaic_label)
            aug_layout.addRow("Mosaic:", mosaic_layout)
            
            mixup_layout = QHBoxLayout()
            self.mixup_slider = QSlider(Qt.Orientation.Horizontal)
            self.mixup_slider.setRange(0, 50)
            self.mixup_slider.setValue(5)  # 0.05 * 100
            self.mixup_slider.setTickInterval(5)
            self.mixup_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.mixup_label = QLabel("0.05")
            self.mixup_slider.valueChanged.connect(lambda v: self.mixup_label.setText(f"{v/100:.2f}"))
            mixup_layout.addWidget(self.mixup_slider)
            mixup_layout.addWidget(self.mixup_label)
            aug_layout.addRow("Mixup:", mixup_layout)
            
            aug_group.setLayout(aug_layout)
            layout.addWidget(aug_group)
        
        # Stage 2 specific parameters
        if self.stage2:
            stage2_group = QGroupBox("Stage 2 Crop Parameters")
            stage2_layout = QFormLayout()
            
            # Crop padding
            self.crop_padding_spin = QSpinBox()
            self.crop_padding_spin.setRange(0, 100)
            self.crop_padding_spin.setValue(30)
            self.crop_padding_spin.setSuffix("%")
            self.crop_padding_spin.setToolTip("Percentage of bbox size to add as padding around crops")
            stage2_layout.addRow("Crop Padding:", self.crop_padding_spin)
            
            # Min crop size
            self.min_crop_size_spin = QSpinBox()
            self.min_crop_size_spin.setRange(32, 512)
            self.min_crop_size_spin.setValue(128)
            self.min_crop_size_spin.setSuffix(" px")
            self.min_crop_size_spin.setToolTip("Minimum crop size (smaller crops will be skipped)")
            stage2_layout.addRow("Min Crop Size:", self.min_crop_size_spin)
            
            stage2_group.setLayout(stage2_layout)
            layout.addWidget(stage2_group)
        
        # Instance-focused specific parameters
        if self.instance_focused:
            instance_group = QGroupBox("Instance-Focused Crop Parameters")
            instance_layout = QFormLayout()
            
            # Padding mode
            self.padding_mode_combo = QComboBox()
            self.padding_mode_combo.addItems(['absolute', 'relative'])
            self.padding_mode_combo.setCurrentText('absolute')
            self.padding_mode_combo.setToolTip("Use absolute padding (pixels) or relative padding (percentage)")
            instance_layout.addRow("Padding Mode:", self.padding_mode_combo)
            
            # Absolute padding
            self.padding_px_spin = QSpinBox()
            self.padding_px_spin.setRange(0, 500)
            self.padding_px_spin.setValue(50)
            self.padding_px_spin.setSuffix(" px")
            self.padding_px_spin.setToolTip("Absolute padding in pixels (used when mode is 'absolute')")
            instance_layout.addRow("Padding (Absolute):", self.padding_px_spin)
            
            # Relative padding
            self.padding_pct_spin = QSpinBox()
            self.padding_pct_spin.setRange(0, 100)
            self.padding_pct_spin.setValue(30)
            self.padding_pct_spin.setSuffix("%")
            self.padding_pct_spin.setToolTip("Relative padding as percentage of bbox size (used when mode is 'relative')")
            instance_layout.addRow("Padding (Relative):", self.padding_pct_spin)
            
            # Target crop size
            self.target_crop_size_spin = QSpinBox()
            self.target_crop_size_spin.setRange(320, 1536)
            self.target_crop_size_spin.setSingleStep(64)
            self.target_crop_size_spin.setValue(640)
            self.target_crop_size_spin.setSuffix(" px")
            self.target_crop_size_spin.setToolTip("All crops will be resized to this size")
            instance_layout.addRow("Target Crop Size:", self.target_crop_size_spin)
            
            # Maintain aspect ratio
            self.maintain_aspect_checkbox = QCheckBox()
            self.maintain_aspect_checkbox.setChecked(False)
            self.maintain_aspect_checkbox.setToolTip("If checked, pad to maintain aspect ratio; if unchecked, resize to square")
            instance_layout.addRow("Maintain Aspect Ratio:", self.maintain_aspect_checkbox)
            
            # Min crop size
            self.instance_min_crop_size_spin = QSpinBox()
            self.instance_min_crop_size_spin.setRange(32, 512)
            self.instance_min_crop_size_spin.setValue(128)
            self.instance_min_crop_size_spin.setSuffix(" px")
            self.instance_min_crop_size_spin.setToolTip("Minimum crop size (smaller crops will be skipped)")
            instance_layout.addRow("Min Crop Size:", self.instance_min_crop_size_spin)
            
            instance_group.setLayout(instance_layout)
            layout.addWidget(instance_group)
        
        # Model name
        name_group = QGroupBox("Model Name")
        name_layout = QFormLayout()
        
        self.name_combo = QComboBox()
        self.name_combo.setEditable(True)
        if self.beehavesque:
            self.name_combo.addItems(['bee_segmentation_beehavesque', 'bee_segmentation_beehavesque_v2', 'bee_beehavesque'])
            self.name_combo.setCurrentText('bee_segmentation_beehavesque')
        elif self.sahi:
            self.name_combo.addItems(['bee_segmentation_sahi', 'bee_segmentation_sahi_v2', 'bee_sahi'])
            self.name_combo.setCurrentText('bee_segmentation_sahi')
        elif self.instance_focused:
            self.name_combo.addItems(['bee_segmentation_instance_focused', 'bee_segmentation_instance_v2', 'bee_instance'])
            self.name_combo.setCurrentText('bee_segmentation_instance_focused')
        elif self.stage2:
            self.name_combo.addItems(['bee_segmentation_stage2', 'bee_segmentation_stage2_v2', 'bee_stage2'])
            self.name_combo.setCurrentText('bee_segmentation_stage2')
        else:
            self.name_combo.addItems([
                'bee_segmentation',
                'pollen_segmentation',
                'nectar_segmentation',
                'hive_segmentation',
                'chamber_segmentation',
                'bee_segmentation2',
                'bee_segmentation_v2'
            ])
            self.name_combo.setCurrentText('bee_segmentation')
        name_layout.addRow("Experiment Name:", self.name_combo)
        
        name_group.setLayout(name_layout)
        layout.addWidget(name_group)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        start_btn = QPushButton("Start Training")
        start_btn.clicked.connect(self.accept)
        button_layout.addWidget(start_btn)
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)
        
        layout.addLayout(button_layout)

    def on_image_size_changed(self):
        full = self.imgsz_combo.currentData() == FULL_RESOLUTION
        if full:
            self.batch_spin.setValue(1)
        if full != self.full_resolution_note.isHidden():
            return  # the note already matches the choice; leave the window's size alone
        self.full_resolution_note.setVisible(full)
        # A wrapped label does not make the window grow by itself; without this the rows above are squeezed.
        self.layout().activate()
        self.adjustSize()

    def on_snapshots_changed(self, count):
        total = 3 * FULL_CHECKPOINT_BYTES + count * WEIGHTS_ONLY_BYTES
        self.space_note.setText(
            f'Checkpoints per run, in the project folder: last.pt, best.pt and {BEST_PQ_NAME} with optimizer state '
            f'(about {megabytes(FULL_CHECKPOINT_BYTES)} each for yolov8s-seg) and {count} weights-only '
            f'snapshot{"s" if count != 1 else ""} (about {megabytes(WEIGHTS_ONLY_BYTES)} each): '
            f'about {megabytes(total)} in all.')

    def on_model_type_changed(self, type_text):
        """Keep the default experiment name aligned with the selected model type."""
        if self.stage2 or self.sahi or self.beehavesque or self.instance_focused:
            return

        self.brood_review_check.setVisible(type_text == BROOD_MODEL_LABEL)
        defaults = {
            'Bee': 'bee_segmentation',
            'Pollen': 'pollen_segmentation',
            'Nectar source': 'nectar_segmentation',
            'Hive': 'hive_segmentation',
            'Chamber': 'chamber_segmentation',
            BROOD_MODEL_LABEL: 'brood_segmentation',
        }
        known_defaults = set(defaults.values()) | {'bee_segmentation2', 'bee_segmentation_v2'}
        current_name = self.name_combo.currentText()
        if current_name in known_defaults:
            self.name_combo.setCurrentText(defaults.get(type_text, 'bee_segmentation'))
        
    def choose_start_weights(self):
        project = getattr(self.parent(), 'project_path', None)
        folder = Path(project) / 'models' if project else None
        if folder is None or not folder.is_dir():
            folder = Path(self.current_model_path).parent if self.current_model_path else Path.home()
        path, _ = QFileDialog.getOpenFileName(self, 'Choose a Trained Model', str(folder), 'Model weights (*.pt)')
        if not path:
            return
        index = self.start_combo.findData(path)
        if index < 0:
            weights = Path(path)
            run = weights.parent.parent.name if weights.parent.name == 'weights' else weights.parent.name
            self.start_combo.addItem(f'{run} / {weights.name}', path)
            index = self.start_combo.count() - 1
            self.start_combo.setItemData(index, path, Qt.ItemDataRole.ToolTipRole)
        self.start_combo.setCurrentIndex(index)

    def choose_depth_folder(self):
        current = self.depth_folder_edit.text().strip()
        path = QFileDialog.getExistingDirectory(self, 'Choose the Depth Folder', current or str(Path.home()))
        if path:
            self.depth_folder_edit.setText(path)

    def depth_root(self):
        """The chosen depth folder, or None when the depth channel is off."""
        if not (self.start_from and self.depth_check.isChecked()):
            return None
        return self.depth_folder_edit.text().strip() or None

    def accept(self):
        if self.start_from and self.depth_check.isChecked():
            from training.depth_channel import check_depth_folder
            try:
                folder = check_depth_folder(self.depth_root())
            except (ValueError, FileNotFoundError) as error:
                QMessageBox.warning(self, 'Depth Folder', str(error))
                return
            QSettings().setValue(DEPTH_FOLDER_SETTING, str(folder))
        if (hasattr(self, 'model_type_combo')
                and self.model_type_combo.currentText() == BROOD_MODEL_LABEL
                and not self.brood_review_check.isChecked()):
            QMessageBox.warning(self, 'Brood Review Required',
                                'Review and label all visible brood stages, including queen brood, in the selected train/validation frames, '
                                'then confirm the review checkbox. Exclude unfinished frames.')
            return
        super().accept()

    def get_config(self):
        """Get training configuration"""
        config = {
            'epochs': self.epochs_spin.value(),
            'batch': self.batch_spin.value(),
            # A number, or FULL_RESOLUTION for the trainer to work out from the prepared images.
            'imgsz': self.imgsz_combo.currentData() or int(self.imgsz_combo.currentText()),
            'lr0': float(self.lr_combo.currentText()),
            'patience': self.patience_spin.value(),
            'name': self.name_combo.currentText(),
            'current_model_path': self.current_model_path,
            'export_coco': self.export_coco_checkbox.isChecked()
        }
        if self.start_from:
            config['start_weights'] = self.start_combo.currentData()  # None: standard weights
            config['depth_root'] = self.depth_root()  # None: colour only
        if self.keeps_models:
            config['stop_on'] = self.stop_on_combo.currentData()
            config['snapshots'] = self.snapshots_spin.value()

        # Add model type for coarse YOLO training
        if not (self.stage2 or self.sahi or self.beehavesque or self.instance_focused):
            model_type_map = {'Bee': 'bee', 'Chamber': 'chamber', 'Hive': 'hive', 'Pollen': 'pollen',
                              'Nectar source': 'nectar', BROOD_MODEL_LABEL: 'brood'}
            config['model_type'] = model_type_map.get(self.model_type_combo.currentText(), 'bee')
            config['brood_reviewed'] = self.brood_review_check.isChecked()
        
        # Add SAHI/Beehavesque specific parameters
        if self.sahi or self.beehavesque:
            config['crop_size'] = self.crop_size_spin.value()
            config['max_crops_per_image'] = self.max_crops_spin.value()
            config['include_full_images'] = self.include_full_checkbox.isChecked()
            
            # Add augmentation parameters
            config['hsv_h'] = self.hsv_h_slider.value() / 1000.0
            config['hsv_s'] = self.hsv_s_slider.value() / 100.0
            config['hsv_v'] = self.hsv_v_slider.value() / 100.0
            config['degrees'] = self.degrees_spin.value()
            config['translate'] = self.translate_slider.value() / 100.0
            config['scale'] = self.scale_slider.value() / 100.0
            config['flipud'] = self.flipud_slider.value() / 100.0
            config['fliplr'] = self.fliplr_slider.value() / 100.0
            config['mosaic'] = self.mosaic_slider.value() / 100.0
            config['mixup'] = self.mixup_slider.value() / 100.0
        
        # Add Stage 2 specific parameters
        if self.stage2:
            config['crop_padding'] = self.crop_padding_spin.value() / 100.0  # Convert to decimal
            config['min_crop_size'] = self.min_crop_size_spin.value()
        
        # Add Instance-Focused specific parameters
        if self.instance_focused:
            config['crop_padding_mode'] = self.padding_mode_combo.currentText()
            config['crop_padding_px'] = self.padding_px_spin.value()
            config['crop_padding_pct'] = self.padding_pct_spin.value() / 100.0  # Convert to decimal
            config['target_crop_size'] = self.target_crop_size_spin.value()
            config['maintain_aspect_ratio'] = self.maintain_aspect_checkbox.isChecked()
            config['min_crop_size'] = self.instance_min_crop_size_spin.value()
        
        return config
