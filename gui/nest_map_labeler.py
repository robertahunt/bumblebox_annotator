"""Nest Map Labeler: draw and edit circles, polygons and points on BumbleBox composite nest images.

It replaces the legacy BumbleBox LabelNests tool and the LabelMe window it opened: folder navigation
by day, the previous and next day beside the current one, seeding an unlabelled day from the day
before, LabelMe's shape editing, CSV export and the annotated overview image. Files stay in LabelMe's
format; see core/nest_maps.py.

Run it from the annotator's File menu, or on its own: ``python -m gui.nest_map_labeler [folder]``.
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import cv2
from PyQt6.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (QAction, QActionGroup, QColor, QIcon, QImage, QIntValidator, QKeySequence, QPainter,
                         QPixmap)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox,
                             QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
                             QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressDialog,
                             QPushButton,
                             QSizePolicy, QSlider, QSpinBox, QSplitter, QToolBar, QToolButton, QVBoxLayout, QWidget,
                             QAbstractItemView)

from core.nest_maps import (SHAPE_TYPES, LabelSet, Saver, file_status, find_nest_images_folder, json_path,
                            labels_for, list_nest_images, neighbours, new_map_data, new_shape, read_labels_file,
                            read_nest_map, seeded_map_data, shape_type_for_label, shapes_signature,
                            write_folder_csvs)
from core.nest_maps import EJECTED_LARVAE_BGR, PROBE_TIP_RECTANGLE, colony_of, composite_part, part_composite
from core.ejected_larvae import SEEN_KEY, TABLE_NAME, seen_details, seen_text
from core.nest_composites import PART_LABELS, PARTS, part_frames
from core.nest_videos import (RECORDING_FPS, DayFolders, Recording, composite_frame, day_frames, day_name,
                              day_recordings, find_frames_folder, find_recordings_folder, recording_time, spread)
from core.ramp_phases import PHASES, RampData, composite_day, find_ramp_data
from core.nest_map_project import (CopyCancelled, NestMapProject, create_project, find_nest_map_project,
                                   is_nest_map_project, plan_copy)
from gui.nest_map_canvas import NestMapCanvas

SETTINGS = 'nest_maps/'
UNDO_LIMIT = 100
IMAGE_CACHE = 6
# What can be shown beside the image being edited.
BESIDE = (('none', 'Nothing'), ('previous', 'Previous day'), ('next', 'Next day'),
          ('both', 'Previous and next day'), ('videos', "This day's recordings"))
MAX_VIDEOS = 6
WHOLE_DAY = 'whole_day'  # the background: the day's own composite
# Where a project keeps the folders that are otherwise labeler settings.
PROJECT_KEYS = {'videos_folder': 'recordings', 'frames_folder': 'frames', 'ramp_folder': 'ramp_tables'}
# On-screen colours, one per label in labelmerc order; bright enough to see on wax and brood.
DISPLAY_COLORS = [
    (255, 225, 25), (245, 130, 48), (230, 25, 75), (60, 180, 75), (0, 130, 200), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (250, 190, 212), (0, 128, 128), (255, 255, 255), (170, 110, 40),
    (128, 0, 0), (210, 245, 60), (255, 215, 180), (128, 128, 0), (0, 0, 128), (170, 255, 195),
    (220, 190, 255), (128, 128, 128),
]
MODE_NAMES = {'polygon': 'Polygon', 'rectangle': 'Rectangle', 'circle': 'Circle', 'line': 'Line',
              'point': 'Point', 'linestrip': 'Line Strip'}
MODE_SHORTCUTS = {'polygon': ('Ctrl+N', 'N'), 'rectangle': ('Ctrl+R', 'R'), 'circle': ('C',), 'line': ('L',),
                  'point': ('P',), 'linestrip': ()}


def _flag(settings, key, default):
    value = settings.value(SETTINGS + key, default)
    return value in (True, 'true', '1', 1) if not isinstance(value, bool) else value


def _swatch(color):
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(60, 60, 60))  # a border, so white and pale labels show on a white list
    painter = QPainter(pixmap)
    painter.fillRect(1, 1, 10, 10, color)
    painter.end()
    return QIcon(pixmap)


class LabelDialog(QDialog):
    """LabelMe's label popup: label (with start-of-word completion), group ID and description."""

    MIXED = '(several values, unchanged)'

    def __init__(self, parent, labels, label='', group_id=None, description='', mixed_group=False, title='Label'):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.label_edit = QLineEdit(label)
        completer = QCompleter(labels, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchStartsWith)
        self.label_edit.setCompleter(completer)
        self.label_list = QListWidget()
        self.label_list.addItems(labels)
        matches = self.label_list.findItems(label, Qt.MatchFlag.MatchExactly)
        if matches:
            self.label_list.setCurrentItem(matches[0])
        self.label_list.currentTextChanged.connect(self.label_edit.setText)
        self.label_list.itemDoubleClicked.connect(lambda item: self.accept())
        self.group_edit = QLineEdit('' if group_id is None else str(group_id))
        self.group_edit.setValidator(QIntValidator(-2 ** 31, 2 ** 31 - 1, self))
        self.group_edit.setPlaceholderText(self.MIXED if mixed_group else 'none')
        self.mixed_group = mixed_group
        self.description_edit = QLineEdit(description or '')
        form = QFormLayout()
        form.addRow('Label:', self.label_edit)
        form.addRow('Group ID:', self.group_edit)
        form.addRow('Description:', self.description_edit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.label_list)
        layout.addWidget(buttons)
        self.label_edit.selectAll()
        self.label_edit.setFocus()

    def accept(self):
        if not self.label_edit.text().strip():
            QMessageBox.warning(self, 'Label Needed', 'Choose or type a label.')
            return
        super().accept()

    def values(self):
        """(label, group ID or None, group changed, description)."""
        text = self.group_edit.text().strip()
        group = int(text) if text else None
        changed = not (self.mixed_group and not text)
        return self.label_edit.text().strip(), group, changed, self.description_edit.text()


class NewProjectDialog(QDialog):
    """Name a new nest map project and choose what it copies."""

    def __init__(self, labeler):
        super().__init__(labeler)
        self.setWindowTitle('New Nest Map Project')
        self.setMinimumWidth(720)
        project = labeler.project
        images = project.images_folder if project else labeler.folder or find_nest_images_folder()
        ramp = labeler._ramp_data.folder if labeler._ramp_data else find_ramp_data(images) if images else None
        location = (labeler.settings.value(SETTINGS + 'projects_dir') or labeler.projects_dir_hint
                    or (project.root.parent if project else Path.home()))
        self.name = QLineEdit()
        self.name.setPlaceholderText('for example 2021_vosnesenskii')
        self.fields = {}
        form = QFormLayout()
        form.addRow('Project name:', self.name)
        for key, label, value, tip in (
                ('location', 'Create it in:', location, 'The folder the project folder is made in'),
                ('images', 'Copy composites from:', images, 'A folder of composites with their labels, or of '
                                                         'colony folders; everything in it is copied'),
                ('ramp', 'Copy ramp tables from:', ramp, 'The analysis data folder with ramp_metadata.csv and '
                                                         'temperature_minutes.csv.gz (optional)'),
                ('recordings', 'Recordings (not copied):', labeler.recordings_root(), 'Where the videos are'),
                ('frames', 'Composite frames (not copied):', labeler.frames_root(), 'Where the composite frames are')):
            edit = QLineEdit(str(value) if value else '')
            edit.setToolTip(tip)
            button = QToolButton()
            button.setText('...')
            button.clicked.connect(lambda checked=False, e=edit, l=label: self._browse(e, l))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(button)
            form.addRow(label, row)
            self.fields[key] = edit
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.fields['images'].textChanged.connect(self._summarize)
        self.fields['ramp'].textChanged.connect(self._summarize)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Copy and Create')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.summary)
        layout.addWidget(buttons)
        self._summarize()

    def _browse(self, edit, label):
        folder = QFileDialog.getExistingDirectory(self, label.rstrip(':'), edit.text() or str(Path.home()))
        if folder:
            edit.setText(folder)

    def _folder(self, key):
        text = self.fields[key].text().strip()
        return Path(text).expanduser() if text else None

    def _summarize(self):
        images, ramp = self._folder('images'), self._folder('ramp')
        try:
            files, skipped = plan_copy(images, ramp) if images and images.is_dir() else ([], [])
        except OSError as error:
            self.summary.setText(str(error))
            return
        size = sum(source.stat().st_size for source, _ in files)
        self.summary.setText(f'{len(files)} files ({size / 1e9:.2f} GB) will be copied and each copy checked; '
                             f'the originals are not changed.'
                             + (f' {len(skipped)} file-system leftovers (such as macOS ._ files) are left out.'
                                if skipped else ''))

    def values(self):
        return {'destination': self._folder('location') / self.name.text().strip(),
                'images': self._folder('images'), 'ramp': self._folder('ramp'),
                'recordings': self._folder('recordings'), 'frames': self._folder('frames')}

    def accept(self):
        name = self.name.text().strip()
        location, images, ramp = self._folder('location'), self._folder('images'), self._folder('ramp')
        problem = None
        if not name or any(c in name for c in '/\\:*?"<>|') or name.startswith('.'):
            problem = 'Give the project a name that can be a folder name.'
        elif location is None or not location.is_dir():
            problem = 'Choose an existing folder to create the project in.'
        elif (location / name).exists():
            problem = f'{location / name} already exists.'
        elif images is None or not images.is_dir() or not list_nest_images(images):
            problem = 'Choose a folder of composite nest images to copy.'
        elif ramp is not None and not all((ramp / f).is_file() for f in ('ramp_metadata.csv', 'temperature_minutes.csv.gz')):
            problem = f'{ramp} does not hold ramp_metadata.csv and temperature_minutes.csv.gz. Clear it to copy none.'
        if problem:
            QMessageBox.warning(self, 'New Nest Map Project', problem)
            return
        super().accept()


class BrightnessDialog(QDialog):
    def __init__(self, parent, brightness, contrast, apply):
        super().__init__(parent)
        self.setWindowTitle('Brightness and Contrast')
        self.apply = apply
        self.brightness = QSlider(Qt.Orientation.Horizontal)
        self.brightness.setRange(-100, 100)
        self.brightness.setValue(brightness)
        self.contrast = QSlider(Qt.Orientation.Horizontal)
        self.contrast.setRange(20, 300)
        self.contrast.setValue(contrast)
        for slider in (self.brightness, self.contrast):
            slider.valueChanged.connect(lambda value: self.apply(self.brightness.value(), self.contrast.value()))
        reset = QPushButton('Reset')
        reset.clicked.connect(lambda: (self.brightness.setValue(0), self.contrast.setValue(100)))
        form = QFormLayout(self)
        form.addRow('Brightness:', self.brightness)
        form.addRow('Contrast (%):', self.contrast)
        form.addRow(reset)


class DayPane(QWidget):
    """The previous or next day of the same colony, read-only, beside the image being edited."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.kind = title
        self.title = QLabel(title)
        self.title.setWordWrap(True)
        self.shapes_check = QCheckBox('Shapes')
        self.shapes_check.setChecked(True)
        self.fit_button = QToolButton()
        self.fit_button.setText('Fit')
        self.canvas = NestMapCanvas(editable=False)
        self.shapes_check.toggled.connect(self._toggle_shapes)
        self.fit_button.clicked.connect(lambda: (self.canvas.fit_window(), self.canvas.userMovedView.emit()))
        header = QHBoxLayout()
        header.addWidget(self.title, 1)
        header.addWidget(self.shapes_check)
        header.addWidget(self.fit_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)
        self.image = None

    def _toggle_shapes(self, shown):
        self.canvas.show_shapes = shown
        self.canvas.viewport().update()


def _open_recording(path):
    """Runs in a worker thread: open a recording and decode the frame it gave the composite."""
    recording = Recording(path)
    frame = composite_frame(recording.count)
    image, scale = recording.frame(frame)
    return recording, (frame, image, scale)


def _close_result(future):
    if not future.cancelled() and future.exception() is None:
        future.result()[0].close()


ANY_TIME = 'any'


def _compact(widget):
    """Let a list or label shrink with its view; the full text shows when opened or hovered."""
    if isinstance(widget, QComboBox):
        widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        widget.setMinimumContentsLength(6)
        widget.view().setMinimumWidth(260)
    else:
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        widget.setMinimumWidth(40)
    return widget


@dataclass
class DayRecordings:
    """A composite's day: its recordings (or frames) and, on the ramp day, each one's ramp phase."""
    folder: Path
    files: list
    phases: dict = field(default_factory=dict)  # path -> RecordingPhase; empty off the ramp day

    def in_phase(self, key):
        """The files of a ramp phase, of a part of the day a composite is made of, or (ANY_TIME) all."""
        if key == ANY_TIME:
            return list(self.files)
        if key in PARTS:  # such as cooling and recovery: the frames of that part's composite
            return part_frames(self.files, self.phases, key)
        return [p for p in self.files if p in self.phases and self.phases[p].phase is not None
                and self.phases[p].phase.key == key]

    def counts(self):
        return {phase.key: len(self.in_phase(phase.key)) for phase in PHASES}

    def _ramp_details(self, path):
        """The ramp phase and ambient temperature of a recording, when known."""
        info = self.phases.get(path)
        if info is None or info.analysis_phase is None:
            return []
        details = [info.phase.label.lower() if info.phase else info.analysis_phase.replace('_', ' ')]
        if info.temperature is not None:
            details.append(f'{info.temperature:.1f} \N{DEGREE SIGN}C')
        return details

    def describe(self, path):
        """'13:00:01' plus the ramp phase and ambient temperature when known."""
        return '  '.join([recording_time(path)] + self._ramp_details(path))

    def seen(self, path, view, frame=None, frames=None):
        """Where a point placed on this recording's frame was seen (core/ejected_larvae.py's seen_details):
        the view, the recording's time, the frame of a recording and, on the ramp day, its ramp phase."""
        info = self.phases.get(path)
        ramp = {} if info is None or info.analysis_phase is None else dict(
            analysis_phase=info.analysis_phase, phase=info.phase.key if info.phase else None,
            ambient_c=info.temperature)
        return seen_details(view, recording_time(path), frame=frame, frames=frames, **ramp)


def _fill_phase_choice(combo, day, current, any_text):
    """Offer the phases that have recordings, with their counts, keeping `current` if it can."""
    combo.blockSignals(True)
    combo.clear()
    combo.addItem(f'{any_text} ({len(day.files)})', ANY_TIME)
    if day.phases:
        for part in PARTS:
            count = len(day.in_phase(part))
            combo.addItem(f'{PART_LABELS[part]} ({count})', part)
            if not count:
                combo.model().item(combo.count() - 1).setEnabled(False)
        for phase, count in zip(PHASES, day.counts().values()):
            combo.addItem(f'{phase.label}, {phase.low:g}\N{EN DASH}{phase.high:g} \N{DEGREE SIGN}C ({count})', phase.key)
            if not count:
                combo.model().item(combo.count() - 1).setEnabled(False)
    index = combo.findData(current)
    combo.setCurrentIndex(index if index >= 0 and combo.model().item(index).isEnabled() else 0)
    combo.blockSignals(False)
    return combo.currentData()


class VideoPane(QWidget):
    """One recording of the composite's day beside it: choose it by ramp phase and time, play it, step
    through its frames.

    The current map is drawn over the frame, so what the median composite shows can be checked against
    what the nest looked like at that moment.
    """

    def __init__(self, labeler, parent=None):
        super().__init__(parent)
        self.labeler = labeler
        self.day = None
        self.recordings = []
        self.recording = None
        self.frame_index = 0
        # A recording opens in a worker thread. The worker never touches Qt objects (this pane may be
        # gone when it finishes); the pane checks on it from the window's thread instead.
        self._pending = None
        self._poll = QTimer(self)
        self._poll.setInterval(25)
        self._poll.timeout.connect(self._check_pending)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance)

        self.phase_choice = QComboBox()
        self.phase_choice.setToolTip('Show recordings from one ramp phase of the 2021 experiment, or any time of day')
        self.phase_choice.currentIndexChanged.connect(lambda index: self.set_phase(self.phase_choice.itemData(index)))
        self.choice = QComboBox()
        self.choice.setToolTip('Which recording to show: time of day, ramp phase and ambient temperature')
        self.choice.currentIndexChanged.connect(self._chosen)
        self.earlier_button = QToolButton()
        self.earlier_button.setText('\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}')
        self.earlier_button.setToolTip('The recording before this one')
        self.earlier_button.clicked.connect(lambda: self._step_recording(-1))
        self.later_button = QToolButton()
        self.later_button.setText('\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}')
        self.later_button.setToolTip('The recording after this one')
        self.later_button.clicked.connect(lambda: self._step_recording(1))
        self.shapes_check = QCheckBox('Shapes')
        self.shapes_check.setChecked(True)
        self.shapes_check.setToolTip('Draw the map being edited over this recording')
        self.shapes_check.toggled.connect(self._toggle_shapes)
        self.play_button = QToolButton()
        self.play_button.setText('Play')
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.set_playing)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(lambda: self.show_frame(self.slider.value()))
        self.frame_label = _compact(QLabel())
        self.composite_button = QToolButton()
        self.composite_button.setText('Composite')
        self.composite_button.setToolTip('Go to the frame this recording gave the median composite (its halfway frame)')
        self.composite_button.clicked.connect(
            lambda: self.recording is not None and self.show_frame(composite_frame(self.recording.count)))
        self.canvas = labeler._recording_canvas(self)
        for combo in (self.phase_choice, self.choice):
            _compact(combo)
        self.slider.setMinimumWidth(40)
        top = QHBoxLayout()
        top.addWidget(self.phase_choice, 1)
        top.addWidget(self.earlier_button)
        top.addWidget(self.choice, 1)
        top.addWidget(self.later_button)
        top.addWidget(self.shapes_check)
        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_label, 1)
        controls.addWidget(self.composite_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)
        self._enable(False)

    def _enable(self, on):
        for widget in (self.play_button, self.slider, self.composite_button):
            widget.setEnabled(on)

    def _toggle_shapes(self, shown):
        self.canvas.show_shapes = shown
        self.canvas.viewport().update()

    def set_day(self, day, phase, pick=None):
        """Offer a day's recordings, showing `phase` (a PHASES key or ANY_TIME); open `pick` or the middle one."""
        self.day = day
        phase = _fill_phase_choice(self.phase_choice, day, phase, 'Any time')
        self.set_phase(phase, pick)

    @property
    def phase(self):
        return self.phase_choice.currentData()

    def set_phase(self, phase, pick=None):
        if self.day is None:
            return
        index = self.phase_choice.findData(phase)
        if index != self.phase_choice.currentIndex():
            self.phase_choice.blockSignals(True)
            self.phase_choice.setCurrentIndex(max(index, 0))
            self.phase_choice.blockSignals(False)
        self.recordings = self.day.in_phase(self.phase)
        self.choice.blockSignals(True)
        self.choice.clear()
        for path in self.recordings:
            self.choice.addItem(self.day.describe(path))
            self.choice.setItemData(self.choice.count() - 1, path.name, Qt.ItemDataRole.ToolTipRole)
        pick = len(self.recordings) // 2 if pick is None else pick
        self.choice.setCurrentIndex(pick if self.recordings else -1)
        self.choice.blockSignals(False)
        self._chosen(self.choice.currentIndex())

    def _step_recording(self, step):
        index = self.choice.currentIndex() + step
        if 0 <= index < self.choice.count():
            self.choice.setCurrentIndex(index)

    def clear(self, message=''):
        self.stop()
        self.day = None
        self.recordings = []
        for combo in (self.choice, self.phase_choice):
            combo.blockSignals(True)
            combo.clear()
            combo.blockSignals(False)
        self.canvas.set_image(None)
        self.frame_label.setText(message)

    def _chosen(self, index):
        self.stop()
        self.earlier_button.setEnabled(index > 0)
        self.later_button.setEnabled(0 <= index < len(self.recordings) - 1)
        if not (0 <= index < len(self.recordings)):
            self.canvas.set_image(None)
            self.frame_label.setText('No recordings in this phase' if self.day is not None else '')
            return
        self.frame_label.setText('Loading...')
        self._pending = self.labeler.video_loader().submit(_open_recording, self.recordings[index])
        self._poll.start()

    def _check_pending(self):
        future = self._pending
        if future is None or not future.done():
            return
        self._poll.stop()
        self._pending = None
        try:
            recording, payload = future.result()
        except Exception as error:  # includes cv2.error from a damaged recording; never crash the window
            self.frame_label.setText(f'Cannot open: {error}')
            self.canvas.set_image(None)
            return
        self.recording = recording
        self.slider.blockSignals(True)
        self.slider.setRange(0, recording.count - 1)
        self.slider.blockSignals(False)
        self._enable(recording.count > 1)
        self._display(*payload)
        self.labeler._sync_pane(self.canvas)
        if self.labeler.play_all_button.isChecked():
            self.play_button.setChecked(True)

    def show_frame(self, index, reduced=False):
        if self.recording is None:
            return
        try:
            image, scale = self.recording.frame(index, reduced)
        except Exception as error:  # includes cv2.error from a damaged frame
            if self.timer.isActive():
                self.set_playing(False)
            self.frame_label.setText(str(error))
            return
        self._display(index, image, scale)

    def _display(self, index, image, scale):
        self.frame_index = index
        self.canvas.set_image(self.labeler._qimage(image), scale)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        count = self.recording.count
        mark = '  (composite)' if count > 1 and index == composite_frame(count) else ''
        self.frame_label.setText(f'frame {index + 1}/{count}{mark}')
        self.frame_label.setToolTip(self.frame_label.text())

    def seen(self):
        """Where a point placed on this view now was seen: the recording, its frame and its ramp phase."""
        if self.recording is None or self.day is None:
            return None
        return self.day.seen(self.recording.path, 'recording', self.frame_index + 1, self.recording.count)

    def refresh_image(self):
        if self.recording is not None:
            self.show_frame(self.frame_index, reduced=self.timer.isActive())

    def _slider_moved(self, value):
        if value != self.frame_index:
            self.show_frame(value, reduced=self.slider.isSliderDown() or self.timer.isActive())

    def set_playing(self, on):
        playing = on and self.recording is not None and self.recording.count > 1
        self.play_button.blockSignals(True)
        self.play_button.setChecked(playing)
        self.play_button.blockSignals(False)
        self.play_button.setText('Pause' if playing else 'Play')
        if playing:
            self.timer.start(self.labeler.frame_interval())
        elif self.timer.isActive():
            self.timer.stop()
            self.show_frame(self.frame_index)  # back to full resolution

    def set_interval(self, milliseconds):
        if self.timer.isActive():
            self.timer.setInterval(milliseconds)

    def _advance(self):
        self.show_frame((self.frame_index + 1) % self.recording.count, reduced=True)

    def stop(self):
        self.timer.stop()
        self.play_button.blockSignals(True)
        self.play_button.setChecked(False)
        self.play_button.setText('Play')
        self.play_button.blockSignals(False)
        if self._pending is not None:  # a recording still opening is closed when it arrives
            self._poll.stop()
            self._pending.add_done_callback(_close_result)
            self._pending = None
        if self.recording is not None:
            self.recording.close()
            self.recording = None
        self._enable(False)


TIMELAPSE_SCALE = 4  # timelapse frames play at a quarter of full size
TIMELAPSE_AHEAD = 12  # frames decoded ahead while playing
TIMELAPSE_CACHE = 96
TIMELAPSE_FULL_CACHE = 8  # of them at full size: 37 MB each for the 4056 x 3040 frames of 2021


def _decode_frame(path, reduced):
    """Runs in a worker thread: one still frame, at a quarter size for playing or at full size."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read {Path(path).name}')
    if reduced:
        image = cv2.resize(image, None, fx=1 / TIMELAPSE_SCALE, fy=1 / TIMELAPSE_SCALE, interpolation=cv2.INTER_AREA)
        return image, float(TIMELAPSE_SCALE)
    return image, 1.0


class TimelapsePane(QWidget):
    """The frames a median composite was made from, one per recording, played through the day.

    Frames decode ahead in worker threads (about 0.12 s each, and as long again to read from a USB drive) and
    play at a quarter of full size; a paused frame is shown at full size.

    Skipping (the slider, the step buttons) decodes one frame at a time, always the latest one asked for, and
    shows each as it arrives. Queuing every frame the slider passed made a drag across the day show nothing
    for 20 seconds or more (2026-12-05).
    """

    def __init__(self, labeler, parent=None):
        super().__init__(parent)
        self.labeler = labeler
        self.day = None
        self.frames = []
        self.frame_index = 0
        self._want = None  # (index, reduced) to end on, until it is shown
        self._seeking = None  # (index, key, ask) being decoded for a skip, or None
        self._asked = 0  # skips asked for so far; a frame on the way is shown only if asked after the one shown
        self._shown = 0
        self._cache = OrderedDict()  # (path, reduced) -> (image, scale)
        self._pending = {}  # (path, reduced) -> future
        self._poll = QTimer(self)
        self._poll.setInterval(25)
        self._poll.timeout.connect(self._collect)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance)

        self.title = QLabel('Composite timelapse')
        self.title.setToolTip('The frames the median composite was made from: the halfway frame of each recording')
        self.phase_choice = QComboBox()
        self.phase_choice.setToolTip('Play the whole day, or only one ramp phase')
        self.phase_choice.currentIndexChanged.connect(lambda index: self.set_phase(self.phase_choice.itemData(index)))
        self.shapes_check = QCheckBox('Shapes')
        self.shapes_check.setChecked(True)
        self.shapes_check.toggled.connect(self._toggle_shapes)
        self.play_button = QToolButton()
        self.play_button.setText('Play')
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.set_playing)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.5, 30.0)
        self.speed.setSingleStep(1.0)
        self.speed.setDecimals(1)
        self.speed.setSuffix(' fps')
        self.speed.setValue(float(labeler.settings.value(SETTINGS + 'timelapse_fps', 8.0)))
        self.speed.setToolTip('Timelapse speed: recordings per second')
        self.speed.valueChanged.connect(self._set_speed)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(lambda: self.show_frame(self.slider.value(), reduced=self.timer.isActive()))
        self.back_button, self.forward_button = QToolButton(), QToolButton()
        for button, text, step, tip in ((self.back_button, '\N{BLACK LEFT-POINTING SMALL TRIANGLE}', -1, 'before'),
                                        (self.forward_button, '\N{BLACK RIGHT-POINTING SMALL TRIANGLE}', 1, 'after')):
            button.setText(text)
            button.setToolTip(f'The frame {tip} this one (hold to keep stepping)')
            button.setAutoRepeat(True)
            button.clicked.connect(lambda _=False, step=step: self.step(step))
        self.frame_label = _compact(QLabel())
        self.canvas = labeler._recording_canvas(self)
        _compact(self.phase_choice)
        self.slider.setMinimumWidth(40)
        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addWidget(self.phase_choice, 1)
        top.addWidget(self.shapes_check)
        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.speed)
        controls.addWidget(self.back_button)
        controls.addWidget(self.forward_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_label, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)

    def _toggle_shapes(self, shown):
        self.canvas.show_shapes = shown
        self.canvas.viewport().update()

    def _set_speed(self, fps):
        self.labeler._store('timelapse_fps', fps)
        if self.timer.isActive():
            self.timer.setInterval(max(int(round(1000 / fps)), 1))

    def set_day(self, day, phase=ANY_TIME):
        self.stop()
        self.day = day
        self._cache.clear()
        phase = _fill_phase_choice(self.phase_choice, day, phase, 'Whole day')
        self.set_phase(phase)

    def set_phase(self, phase):
        if self.day is None:
            return
        self.set_playing(False)
        index = self.phase_choice.findData(phase)
        if index != self.phase_choice.currentIndex():
            self.phase_choice.blockSignals(True)
            self.phase_choice.setCurrentIndex(max(index, 0))
            self.phase_choice.blockSignals(False)
        self.frames = self.day.in_phase(self.phase_choice.currentData())
        self._want = self._seeking = None  # a decode still running for the old list lands in the cache only
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(self.frames) - 1, 0))
        self.slider.blockSignals(False)
        for widget in (self.play_button, self.back_button, self.forward_button):
            widget.setEnabled(len(self.frames) > 1)
        if self.frames:
            self.show_frame(0)
        else:
            self.canvas.set_image(None)
            self.frame_label.setText('No frames in this phase')

    def clear(self, message=''):
        self.stop()
        self.day = None
        self.frames = []
        self._cache.clear()
        self.phase_choice.blockSignals(True)
        self.phase_choice.clear()
        self.phase_choice.blockSignals(False)
        self.canvas.set_image(None)
        self.frame_label.setText(message)
        for widget in (self.play_button, self.back_button, self.forward_button):
            widget.setEnabled(False)

    def _request(self, index, reduced):
        key = (self.frames[index], reduced)
        if key not in self._cache and key not in self._pending:
            self._pending[key] = self.labeler.frame_loader().submit(_decode_frame, *key)
            self._poll.start()

    def show_frame(self, index, reduced=False):
        """Go to a frame: shown as soon as it is decoded, a quarter-size copy standing in for a full one.

        Frames still queued from before (read ahead for playing, or an earlier skip) are dropped, and frames
        decoded on the way to this one are shown as they arrive.
        """
        if not (0 <= index < len(self.frames)):
            return
        self._want = (index, reduced)
        self._asked += 1
        key, quick = (self.frames[index], reduced), (self.frames[index], True)
        for pending, future in list(self._pending.items()):
            if pending != key and (self._seeking is None or pending != self._seeking[1]) and future.cancel():
                del self._pending[pending]
        if not reduced and key not in self._cache and quick in self._cache:
            self._display(index, *self._cache[quick])
            self._shown = self._asked
        self._collect()

    def step(self, step):
        """Go one frame back (-1) or forward (1), from the frame being skipped to if there is one; stops playing."""
        if len(self.frames) < 2:
            return
        self.set_playing(False)
        target = (self._want[0] if self._want is not None else self.frame_index) + step
        if not 0 <= target < len(self.frames):
            return
        if self.slider.value() == target:
            self.show_frame(target)
        else:
            self.slider.setValue(target)  # shows it, through _slider_moved

    def _collect(self):
        failed = set()
        for key, future in list(self._pending.items()):
            if future.done():
                del self._pending[key]
                if future.cancelled():
                    continue
                try:
                    self._cache[key] = future.result()
                except Exception as error:  # a damaged frame: say so, keep going
                    self.frame_label.setText(str(error))
                    failed.add(key)
                    continue
                self._trim_cache()
        wanted = None
        if self._want is not None and self._want[0] < len(self.frames):
            wanted = (self.frames[self._want[0]], self._want[1])
        if self._seeking is not None and self._seeking[1] not in self._pending:
            (index, key, ask), self._seeking = self._seeking, None
            if (wanted is not None and key != wanted and ask > self._shown and key in self._cache
                    and index < len(self.frames) and self.frames[index] == key[0]):
                self._display(index, *self._cache[key])  # a frame on the way to the one wanted
                self._shown = ask
        if self._want is not None:
            index, reduced = self._want
            key = wanted
            if key is None or key in failed:
                self._want = None
            elif key in self._cache:
                self._want = None
                self._cache.move_to_end(key)
                self._display(index, *self._cache[key])
                self._shown = self._asked
            elif self._seeking is None:  # one skip decoding at a time, always the latest
                self._seeking = (index, key, self._asked)
                self._request(index, reduced)
        if not self._pending:
            self._poll.stop()

    def _trim_cache(self):
        """Keep the most recent frames: TIMELAPSE_CACHE in all, TIMELAPSE_FULL_CACHE of them at full size."""
        full = [key for key in self._cache if not key[1]]
        for key in full[:max(len(full) - TIMELAPSE_FULL_CACHE, 0)]:
            del self._cache[key]
        while len(self._cache) > TIMELAPSE_CACHE:
            self._cache.popitem(last=False)

    def _display(self, index, image, scale):
        self.frame_index = index
        first = self.canvas.image_size is None
        self.canvas.set_image(self.labeler._qimage(image), scale)  # keeps the view the user has
        if not self.slider.isSliderDown() and (self._want is None or self._want[0] == index):
            # Not under a drag, and not back from the frame being skipped to: the slider is there already.
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
        self.frame_label.setText(f'{self.day.describe(self.frames[index])}  ({index + 1}/{len(self.frames)})')
        self.frame_label.setToolTip(self.frame_label.text())
        if first:
            self.labeler._sync_pane(self.canvas)

    def seen(self):
        """Where a point placed on this view now was seen: the recording whose frame is shown, and its ramp phase."""
        if self.day is None or not (0 <= self.frame_index < len(self.frames)):
            return None
        return self.day.seen(self.frames[self.frame_index], 'timelapse')

    def refresh_image(self):
        if self.frames:
            self._cache.clear()
            self.show_frame(self.frame_index, reduced=self.timer.isActive())

    def _slider_moved(self, value):
        # A quarter-size frame while dragging or playing; a click, arrow key or wheel step when paused goes
        # straight to full size (a PNG frame decodes in about the same time either way).
        self.show_frame(value, reduced=self.slider.isSliderDown() or self.timer.isActive())

    def set_playing(self, on):
        playing = on and len(self.frames) > 1
        self.play_button.blockSignals(True)
        self.play_button.setChecked(playing)
        self.play_button.blockSignals(False)
        self.play_button.setText('Pause' if playing else 'Play')
        if playing:
            self.timer.start(max(int(round(1000 / self.speed.value())), 1))
        elif self.timer.isActive():
            self.timer.stop()
            self.show_frame(self.frame_index)  # full size when paused

    def _advance(self):
        if self._want is not None or self.slider.isSliderDown():
            self._collect()  # skipping: carry on from the frame skipped to once it is shown
            return
        count = len(self.frames)
        for ahead in range(1, TIMELAPSE_AHEAD + 1):
            self._request((self.frame_index + ahead) % count, True)
        following = (self.frame_index + 1) % count
        key = (self.frames[following], True)
        if key in self._cache:  # otherwise wait for it: the timelapse slows rather than skipping frames
            self._cache.move_to_end(key)
            self._display(following, *self._cache[key])
        self._collect()

    def stop(self):
        self.timer.stop()
        self.play_button.blockSignals(True)
        self.play_button.setChecked(False)
        self.play_button.setText('Play')
        self.play_button.blockSignals(False)
        for future in self._pending.values():
            future.cancel()
        self._pending.clear()
        self._poll.stop()
        self._want = self._seeking = None


class NestMapLabeler(QMainWindow):
    project_created = pyqtSignal(str)  # its folder, for the annotator's recent projects

    def __init__(self, folder=None, start_image=None, parent=None):
        super().__init__(parent)
        self.projects_dir_hint = None  # where the annotator keeps its projects, when opened from it
        self.setWindowTitle('Nest Map Labeler')
        self.settings = QSettings()
        self.folder = None
        self.project = None  # a NestMapProject, when one is open
        self.images = []
        self.index = -1
        self.label_set = LabelSet()
        self.colors = {}
        self.data = None
        self.shapes = []
        self.saved_signature = None
        self.seeded_from = None
        self.undo_stack = []
        self.redo_stack = []
        self.hidden_labels = set()
        self.hidden_shapes = set()
        self.clipboard = []
        self.last_label = {}
        self.brightness, self.contrast = 0, 100
        self._image_cache = OrderedDict()
        self._syncing_lists = False
        self._syncing_images = False

        self.saver = Saver(write_csv=_flag(self.settings, 'write_csv', True),
                           write_annotated=_flag(self.settings, 'write_annotated', True))
        self._built = False  # the side views wait until every control exists
        self._build_canvas()
        self._build_docks()
        self._build_actions()
        self._build_menus_and_toolbar()
        self._built = True
        self.statusBar().addPermanentWidget(self.mode_label)
        geometry = self.settings.value(SETTINGS + 'geometry')
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            self.resize(1700, 1000)
        state = self.settings.value(SETTINGS + 'window_state')
        if state is not None:
            self.restoreState(state)
        self.set_mode('edit')
        self._update_enabled()
        self._update_beside()

        if start_image and not folder:
            folder = Path(start_image).parent
        if folder:
            self.open_folder(folder, start_image)
        else:
            self.banner.setText('Open a folder of nest images (File > Open Folder...). '
                                'A folder of colony folders, such as "Composite Nest Images", lists every colony.')

    # ------------------------------------------------------------------------------- layout
    def _build_canvas(self):
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.banner.setStyleSheet('QLabel { padding: 6px; background: #202020; color: #ffd84d; }')
        self.canvas = NestMapCanvas()
        self.canvas.color_for = self.color_for
        self.canvas.is_visible = self._shape_visible
        self.canvas.shapeDrawn.connect(self.on_shape_drawn)
        self.canvas.edited.connect(self.on_canvas_edited)
        self.canvas.selectionChanged.connect(self._sync_shape_list_selection)
        self._sharing_selection = False
        self.canvas.selectionChanged.connect(lambda: self._share_selection(self.canvas))
        self.canvas.labelEditRequested.connect(self.edit_label)
        self.canvas.statusChanged.connect(lambda text: self.statusBar().showMessage(text))
        self._syncing_views = False
        self._watch_view(self.canvas)
        self.canvas.contextMenuRequested.connect(self._show_context_menu)
        self.canvas.escapePressed.connect(lambda: self.set_mode('edit'))
        self.previous_pane = DayPane('Previous day')
        self.next_pane = DayPane('Next day')
        for pane in (self.previous_pane, self.next_pane):
            pane.canvas.color_for = self.color_for
            self._watch_view(pane.canvas)
            pane.hide()
        self.video_panes = []
        self.timelapse_pane = None
        self._recordings_key = None
        self._day_folders = {}  # root -> DayFolders
        self._ramp_data = None
        self._video_loader = None
        self._frame_loader = None
        self.video_area = QWidget()
        self.video_grid = QGridLayout(self.video_area)
        self.video_grid.setContentsMargins(0, 0, 0, 0)
        self.video_area.hide()
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        # The image being edited, with its own Shapes switch like the views beside it.
        self.shapes_check = QCheckBox('Shapes')
        self.shapes_check.setChecked(True)
        self.shapes_check.setToolTip('Show or hide the shapes on the image being edited (View > Show Shapes, Ctrl+H)')
        self.shapes_check.toggled.connect(lambda on: self.show_shapes_action.setChecked(on))
        # Which composite of the day is behind the labels; the labels are the same for both.
        self.background_choice = QComboBox()
        self.background_choice.addItem('Whole day', WHOLE_DAY)
        for part in PARTS:
            self.background_choice.addItem(PART_LABELS[part], part)
        # The preferred background; a day without that composite shows (and lists) its whole-day one.
        self._preferred_background = self.settings.value(SETTINGS + 'background', WHOLE_DAY)
        self.background_choice.setCurrentIndex(max(self.background_choice.findData(self._preferred_background), 0))
        self.background_choice.setToolTip('The composite shown behind the labels (B switches). The labels belong to '
                                          'the colony-day and are saved with the whole-day composite either way.')
        self.background_choice.currentIndexChanged.connect(self._background_chosen)
        main_pane = QWidget()
        header = QHBoxLayout()
        header.addWidget(QLabel('Editing'))
        header.addStretch()
        header.addWidget(QLabel('Background:'))
        header.addWidget(self.background_choice)
        header.addWidget(self.shapes_check)
        main_layout = QVBoxLayout(main_pane)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addLayout(header)
        main_layout.addWidget(self.canvas, 1)
        self.splitter.addWidget(self.previous_pane)
        self.splitter.addWidget(main_pane)
        self.splitter.addWidget(self.next_pane)
        self.splitter.addWidget(self.video_area)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setStretchFactor(3, 2)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.banner)
        layout.addWidget(self._build_beside_bar())
        layout.addWidget(self.splitter, 1)
        self.setCentralWidget(central)
        self.mode_label = QLabel()

    def _build_beside_bar(self):
        """Beside the image: nothing, neighbouring days, or recordings of this day."""
        settings = self.settings
        self.beside_combo = QComboBox()
        for key, text in BESIDE:
            self.beside_combo.addItem(text, key)
        saved = settings.value(SETTINGS + 'beside')
        if saved is None:  # earlier settings had one switch per day; with none, the day's recordings if found
            previous, following = _flag(settings, 'previous_pane', False), _flag(settings, 'next_pane', False)
            saved = ('both' if previous and following else 'previous' if previous else 'next' if following
                     else 'videos' if self.recordings_root() is not None else 'none')
        self.beside_combo.setCurrentIndex(max(self.beside_combo.findData(saved), 0))
        self.beside_combo.currentIndexChanged.connect(lambda index: self.set_beside(self.beside_combo.itemData(index)))
        self.timelapse_check = QCheckBox('Composite timelapse')
        self.timelapse_check.setChecked(_flag(settings, 'timelapse', True))
        self.timelapse_check.setToolTip('Also play the frames the median composite was made from, through the day')
        self.timelapse_check.toggled.connect(lambda on: (self._store('timelapse', on), self._update_beside()))
        self.video_count = QSpinBox()
        self.video_count.setRange(0, MAX_VIDEOS)
        self.video_count.setValue(int(settings.value(SETTINGS + 'video_count', len(PHASES))))
        self.video_count.setToolTip('How many recordings to show. On the ramp day they start with one per ramp '
                                    'phase; each can be changed in its own lists.')
        self.video_count.valueChanged.connect(lambda value: (self._store('video_count', value), self._update_beside()))
        self.play_all_button = QPushButton('Play All')
        self.play_all_button.setCheckable(True)
        self.play_all_button.toggled.connect(self._play_all)
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.5, 30.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSuffix(' fps')
        self.fps_spin.setValue(float(settings.value(SETTINGS + 'video_fps', RECORDING_FPS)))
        self.fps_spin.setToolTip(f'Playing speed. The 2021 recordings ran at about {RECORDING_FPS} frames per second.')
        self.fps_spin.valueChanged.connect(self._set_fps)
        self.folders_button = QToolButton()
        self.folders_button.setText('Folders')
        self.folders_button.setToolTip('Where the recordings, composite frames and ramp tables are found')
        self.folders_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.videos_status = _compact(QLabel())  # long: shown in full in its tooltip
        self.video_controls = QWidget()
        controls = QHBoxLayout(self.video_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        for widget in (self.timelapse_check, QLabel('Recordings:'), self.video_count, self.play_all_button,
                       self.fps_spin, self.folders_button):
            controls.addWidget(widget)
        controls.addWidget(self.videos_status, 1)
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel('Beside the image:'))
        row.addWidget(self.beside_combo)
        row.addWidget(self.video_controls, 1)
        row.addStretch()
        return bar

    def _dock(self, title, widget, name):
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        return dock

    def _build_docks(self):
        self.label_list = QListWidget()
        self.label_list.setToolTip('Tick to show a label, untick to hide it. The selected label is used for new '
                                   'shapes when "Ask for a Label" is off.')
        self.label_list.itemChanged.connect(self._label_visibility_changed)
        self.shape_list = QListWidget()
        self.shape_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.shape_list.itemSelectionChanged.connect(self._shape_list_selection_changed)
        self.shape_list.itemChanged.connect(self._shape_visibility_changed)
        self.shape_list.itemDoubleClicked.connect(lambda item: self.edit_label())
        self.image_filter = QLineEdit()
        self.image_filter.setPlaceholderText('Filter images')
        self.image_filter.textChanged.connect(self._filter_images)
        self.ramp_only_check = QCheckBox('Ramp days only')
        self.ramp_only_check.setChecked(_flag(self.settings, 'ramp_days_only', True))
        self.ramp_only_check.setToolTip('List and step through only each colony\'s ramp-day composite, '
                                        'as recorded in the 2021 ramp tables')
        self.ramp_only_check.toggled.connect(self._set_ramp_only)
        self._ramp_rows = None  # rows of ramp-day composites; None when ramp days are unknown here
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self._image_row_chosen)
        images = QWidget()
        layout = QVBoxLayout(images)
        layout.setContentsMargins(0, 0, 0, 0)
        filters = QHBoxLayout()
        filters.addWidget(self.image_filter, 1)
        filters.addWidget(self.ramp_only_check)
        layout.addLayout(filters)
        layout.addWidget(self.image_list)
        self.label_dock = self._dock('Labels', self.label_list, 'nest_labels')
        self.shape_dock = self._dock('Shapes', self.shape_list, 'nest_shapes')
        self.image_dock = self._dock('Images', images, 'nest_images')

    def _action(self, text, slot, shortcuts=(), checkable=False, checked=False, tip=None):
        action = QAction(text, self)
        if shortcuts:
            action.setShortcuts([QKeySequence(s) for s in shortcuts])
        if checkable:
            action.setCheckable(True)
            action.setChecked(checked)
            action.toggled.connect(slot)
        else:
            action.triggered.connect(lambda checked=False: slot())
        if tip:
            action.setToolTip(tip)
            action.setStatusTip(tip)
        self.addAction(action)
        return action

    def _build_actions(self):
        settings = self.settings
        self.new_project_action = self._action('New Project...', self.new_project,
                                               tip='Copy composites, labels and ramp tables into a new project folder')
        self.open_project_action = self._action('Open Project...', self.choose_project, ('Ctrl+Shift+O',))
        self.open_folder_action = self._action('Open Folder...', self.choose_folder, ('Ctrl+U',))
        self.open_image_action = self._action('Open Image...', self.choose_image, ('Ctrl+O',))
        self.previous_action = self._action('Previous Image', self.previous_image, ('A', 'Ctrl+Shift+A'))
        self.next_action = self._action('Next Image', self.next_image, ('D', 'Ctrl+Shift+D'))
        self.save_action = self._action('Save', self.save, ('Ctrl+S',))
        self.auto_save_action = self._action('Save Automatically', lambda on: self._store('auto_save', on),
                                             checkable=True, checked=_flag(settings, 'auto_save', False),
                                             tip='Save when moving to another image instead of asking.')
        self.seed_action = self._action(
            'Start Unlabelled Days From the Day Before', lambda on: self._store('seed', on), ('Ctrl+P',),
            checkable=True, checked=_flag(settings, 'seed', True),
            tip='An image without labels starts with a copy of the previous day\'s shapes (not saved until you save).')
        self.ask_label_action = self._action(
            'Ask for a Label After Each Shape', lambda on: self._store('ask_label', on), checkable=True,
            checked=_flag(settings, 'ask_label', True),
            tip='When off, new shapes take the label selected in the Labels list.')
        self.write_csv_action = self._action('Write CSV When Saving', self._set_write_csv, checkable=True,
                                             checked=self.saver.write_csv)
        self.write_annotated_action = self._action('Write Annotated Image When Saving', self._set_write_annotated,
                                                   checkable=True, checked=self.saver.write_annotated)
        self.write_all_csv_action = self._action('Write CSVs for Every Labelled Image...', self.write_all_csvs)
        self.labels_file_action = self._action('Load Labels File (labelmerc)...', self.choose_labels_file)
        self.remove_labels_action = self._action('Remove This Image\'s Labels...', self.remove_labels,
                                                 ('Ctrl+Delete',))
        self.close_action = self._action('Close', self.close, ('Ctrl+W',))

        self.mode_group = QActionGroup(self)
        self.mode_actions = {}
        for mode in SHAPE_TYPES:
            action = self._action(f'Create {MODE_NAMES[mode]}', lambda on, m=mode: on and self.set_mode(m),
                                  MODE_SHORTCUTS[mode], checkable=True)
            self.mode_group.addAction(action)
            self.mode_actions[mode] = action
        self.edit_mode_action = self._action('Edit Shapes', lambda on: on and self.set_mode('edit'), ('Ctrl+J',),
                                             checkable=True)
        self.mode_group.addAction(self.edit_mode_action)
        self.mode_actions['edit'] = self.edit_mode_action

        self.edit_label_action = self._action('Edit Label...', self.edit_label, ('Ctrl+E',))
        self.duplicate_action = self._action('Duplicate', self.duplicate, ('Ctrl+D',))
        self.copy_action = self._action('Copy', self.copy_shapes, ('Ctrl+C',))
        self.paste_action = self._action('Paste', self.paste_shapes, ('Ctrl+V',))
        self.delete_action = self._action('Delete', self.delete_shapes, ('Delete',))
        self.select_all_action = self._action('Select All', self.select_all, ('Ctrl+A',))
        self.undo_action = self._action('Undo', self.undo, ('Ctrl+Z',))
        self.redo_action = self._action('Redo', self.redo, ('Ctrl+Shift+Z', 'Ctrl+Y'))
        self.add_point_action = self._action('Add Point to Edge', self.canvas.add_point_to_edge, ('Ctrl+Shift+P',),
                                             tip='Insert a vertex where the cursor is on a polygon outline '
                                                 '(or double-click the outline).')
        self.remove_point_action = self._action('Remove Point', self.remove_point, ('Backspace', 'Meta+H'),
                                                tip='Remove the vertex under the cursor; while drawing, the last point.')

        self.show_shapes_action = self._action('Show Shapes', self._set_show_shapes, ('Ctrl+H',), checkable=True,
                                               checked=True)
        self.fill_action = self._action('Fill Shapes', self._set_fill, checkable=True,
                                        checked=_flag(settings, 'fill', False))
        self.beside_group = QActionGroup(self)
        self.beside_actions = {}
        for key, text in BESIDE:
            action = self._action(text, lambda on, k=key: on and self.set_beside(k), checkable=True)
            self.beside_group.addAction(action)
            self.beside_actions[key] = action
        self.beside_actions[self.beside].setChecked(True)
        self.videos_folder_action = self._action('Recordings Folder...', self.choose_videos_folder,
                                                 tip='The folder of each day\'s videos, such as Spring_2021_low_elevation')
        self.frames_folder_action = self._action('Composite Frames Folder...', self.choose_frames_folder,
                                                 tip='The folder of each day\'s composite frames, such as '
                                                     '2021 Data Nest Images')
        self.ramp_folder_action = self._action('Ramp Tables Folder...', self.choose_ramp_folder,
                                               tip='The 2021 analysis data folder holding ramp_metadata.csv and '
                                                   'temperature_minutes.csv.gz')
        self.sync_action = self._action('Keep Side Views in Step', lambda on: (self._store('sync', on),
                                                                               self._sync_panes()),
                                        checkable=True, checked=_flag(settings, 'sync', True),
                                        tip='Zoom and scroll the days and recordings beside the image with it.')
        self.zoom_in_action = self._action('Zoom In', lambda: self.canvas.zoom_by(1.25), ('Ctrl++', 'Ctrl+='))
        self.zoom_out_action = self._action('Zoom Out', lambda: self.canvas.zoom_by(0.8), ('Ctrl+-',))
        self.zoom_original_action = self._action('Original Size', self.canvas.zoom_original, ('Ctrl+0',))
        self.fit_action = self._action('Fit Window', self.fit_all, ('Ctrl+F',))
        self.fit_width_action = self._action('Fit Width', self.canvas.fit_width, ('Ctrl+Shift+F',))
        self.brightness_action = self._action('Brightness and Contrast...', self.show_brightness_dialog)
        self.background_action = self._action(
            'Switch Background', self.switch_background, ('B',),
            tip='Show the whole-day or the cooling-and-recovery composite behind the labels')
        self.ramp_only_action = self._action(
            'Ramp Days Only', lambda on: self.ramp_only_check.setChecked(on), checkable=True,
            checked=self.ramp_only_check.isChecked(),
            tip='List and step through only each colony\'s ramp-day composite')
        self.shortcuts_action = self._action('Shortcuts', self.show_shortcuts, ('F1',))

    def _build_menus_and_toolbar(self):
        menus = self.menuBar()
        file_menu = menus.addMenu('&File')
        for item in (self.new_project_action, self.open_project_action, None, self.open_folder_action,
                     self.open_image_action, None, self.previous_action,
                     self.next_action, None, self.save_action, self.auto_save_action, self.seed_action, None,
                     self.write_csv_action, self.write_annotated_action, self.write_all_csv_action, None,
                     self.labels_file_action, self.remove_labels_action, None, self.close_action):
            file_menu.addSeparator() if item is None else file_menu.addAction(item)
        edit_menu = menus.addMenu('&Edit')
        for item in ([self.mode_actions[m] for m in SHAPE_TYPES] + [self.edit_mode_action, None,
                     self.ask_label_action, self.edit_label_action, self.duplicate_action, self.copy_action,
                     self.paste_action, self.delete_action, self.select_all_action, None, self.undo_action,
                     self.redo_action, None, self.add_point_action, self.remove_point_action]):
            edit_menu.addSeparator() if item is None else edit_menu.addAction(item)
        view_menu = menus.addMenu('&View')
        for item in (self.show_shapes_action, self.fill_action, None):
            view_menu.addSeparator() if item is None else view_menu.addAction(item)
        beside = view_menu.addMenu('Beside the Image')
        for key, _ in BESIDE:
            beside.addAction(self.beside_actions[key])
        folders = QMenu(self)
        for action in (self.videos_folder_action, self.frames_folder_action, self.ramp_folder_action):
            folders.addAction(action)
        self.folders_button.setMenu(folders)
        for item in (self.videos_folder_action, self.frames_folder_action, self.ramp_folder_action,
                     self.sync_action, None, self.zoom_in_action, self.zoom_out_action,
                     self.zoom_original_action, self.fit_action, self.fit_width_action, None,
                     self.brightness_action):
            view_menu.addSeparator() if item is None else view_menu.addAction(item)
        view_menu.addAction(self.background_action)
        view_menu.addAction(self.ramp_only_action)
        docks = view_menu.addMenu('Panels')
        for dock in (self.label_dock, self.shape_dock, self.image_dock):
            docks.addAction(dock.toggleViewAction())
        help_menu = menus.addMenu('&Help')
        help_menu.addAction(self.shortcuts_action)

        toolbar = QToolBar('Tools', self)
        toolbar.setObjectName('nest_tools')
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, toolbar)
        for item in ([self.open_folder_action, self.previous_action, self.next_action, self.save_action, None]
                     + [self.mode_actions[m] for m in SHAPE_TYPES]
                     + [self.edit_mode_action, None, self.duplicate_action, self.delete_action, self.undo_action,
                        None, self.zoom_in_action, self.zoom_out_action, self.fit_action]):
            toolbar.addSeparator() if item is None else toolbar.addAction(item)

    def _store(self, key, value):
        self.settings.setValue(SETTINGS + key, value)

    # ------------------------------------------------------------------------------- colours & visibility
    def color_for(self, label):
        if label not in self.colors and label in EJECTED_LARVAE_BGR:  # fixed, as in the annotated image
            blue, green, red = EJECTED_LARVAE_BGR[label]
            self.colors[label] = QColor(red, green, blue)
        if label not in self.colors and label in PROBE_TIP_RECTANGLE:  # a probe's tip in its rectangle's colour
            self.colors[label] = self.color_for(PROBE_TIP_RECTANGLE[label])
        if label not in self.colors:
            labels = self.label_set.labels
            index = labels.index(label) if label in labels else len(labels) + len(
                [c for c in self.colors if c not in labels])
            self.colors[label] = QColor(*DISPLAY_COLORS[index % len(DISPLAY_COLORS)])
        return self.colors[label]

    def _shape_visible(self, index, shape):
        return shape.get('label') not in self.hidden_labels and index not in self.hidden_shapes

    # ------------------------------------------------------------------------------- folders & images
    # ------------------------------------------------------------------------------- projects
    def _copied_into_project(self):
        """The last project, when the folder open (not as a project) is the one it was copied from."""
        last = self.settings.value(SETTINGS + 'project') or self.settings.value(SETTINGS + 'last_project')
        if self.project is not None or not last or not is_nest_map_project(last):
            return None
        try:
            source = NestMapProject(last).data.get('copied_from', {}).get('images')
        except (OSError, ValueError):
            return None
        if source and self.folder is not None and Path(source) in (self.folder, *self.folder.parents):
            return Path(last)
        return None

    def _set_project(self, project):
        self.project = project
        self._store('project', str(project.root) if project is not None else '')
        if project is not None:
            self._store('last_project', str(project.root))
        self._ramp_data = None
        self._day_folders = {}
        self._recordings_key = None

    def choose_project(self):
        start = str(self.project.root.parent if self.project else self.settings.value(SETTINGS + 'projects_dir')
                    or Path.home())
        folder = QFileDialog.getExistingDirectory(self, 'Open Nest Map Project', start)
        if folder:
            self.open_project(folder)

    def open_project(self, folder, start_image=None):
        """Open a nest map project: its copied composites, labels and ramp tables."""
        try:
            project = NestMapProject(folder)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, 'Not a Nest Map Project', f'{folder} is not a nest map project: {error}')
            return False
        if not self._may_leave():
            return False
        self._set_project(project)
        self._store('projects_dir', str(project.root.parent))
        if self.settings.value(SETTINGS + 'beside') is None and self.recordings_root() is not None:
            self.beside_combo.setCurrentIndex(self.beside_combo.findData('videos'))  # no choice made yet
        if start_image is None:
            last = self.settings.value(SETTINGS + 'image')
            start_image = last if last and project.root in Path(last).parents else None
        return self.open_folder(project.images_folder, start_image)

    def new_project(self):
        """Copy a folder of composites, its labels and the ramp tables into a new project, then open it."""
        dialog = NewProjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        files, _ = plan_copy(values['images'], values['ramp'])
        total = sum(source.stat().st_size for source, _ in files)
        progress = QProgressDialog('Copying...', 'Cancel', 0, 1000, self)
        progress.setWindowTitle('New Nest Map Project')
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        def report(done, size, relative):
            progress.setValue(int(1000 * done / max(size, 1)))
            progress.setLabelText(f'Copying and checking {relative}\n{done / 1e9:.2f} of {size / 1e9:.2f} GB')
            QApplication.processEvents()
            if progress.wasCanceled():
                raise CopyCancelled()
        try:
            project = create_project(values['destination'], values['images'], values['ramp'],
                                     values['recordings'], values['frames'], progress=report)
        except CopyCancelled:
            progress.close()
            QMessageBox.information(self, 'Not Created', 'The copy was cancelled; nothing was kept.')
            return
        except (OSError, ValueError) as error:
            progress.close()
            QMessageBox.critical(self, 'Not Created', f'The project was not created: {error}')
            return
        progress.close()
        QMessageBox.information(self, 'Project Created', f'{project.name}: copied and checked '
                                f'{project.data["files_copied"]} files ({total / 1e9:.2f} GB) into {project.root}.')
        self.open_project(project.root)
        self.project_created.emit(str(project.root))

    def choose_folder(self):
        start = str(self.folder or self.settings.value(SETTINGS + 'folder', '') or Path.home())
        folder = QFileDialog.getExistingDirectory(self, 'Open Folder of Nest Images', start)
        if folder:
            self.open_folder(folder)

    def choose_image(self):
        start = str(self.folder or self.settings.value(SETTINGS + 'folder', '') or Path.home())
        image, _ = QFileDialog.getOpenFileName(self, 'Open Nest Image', start,
                                               'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
        if image:
            self.open_folder(Path(image).parent, image, keep_start=True)

    def open_folder(self, folder, start_image=None, keep_start=False):
        """List a folder's images and open `start_image` (if listed) or the first listed one.

        With `keep_start`, an image hidden by Ramp Days Only is opened anyway: the switch turns off.
        """
        if not self._may_leave():
            return False
        folder = Path(folder)
        if self.project is not None and self.project.root not in (folder, *folder.parents):
            self._set_project(None)  # a folder outside the project: plain folder labeling
        images = list_nest_images(folder)
        self.folder, self.images, self.index = folder, images, -1
        self._store('folder', str(folder))
        self.label_set = labels_for(images[0].parent if images else folder)
        self.colors = {}
        self.hidden_labels = set()
        self.data = None
        self.shapes = []
        self._fill_image_list()
        if not images:
            self.banner.setText(f'No nest images in {folder}. Add .png or .jpg images, or open the folder of '
                                'colony folders.')
            self.canvas.set_image(None)
            self.canvas.set_shapes([])
            for pane in self._recording_panes():
                pane.canvas.set_shapes(self.shapes)
            self._update_enabled()
            return True
        start = None
        if start_image is not None:
            start_image = Path(start_image)
            matches = [i for i, image in enumerate(images) if image == start_image or image.name == start_image.name]
            start = matches[0] if matches else None
        if start is not None and not self._row_shown(start):
            if keep_start:
                self.ramp_only_check.setChecked(False)
            else:
                start = None
        if start is None:
            start = next((row for row in range(len(images)) if self._row_shown(row)), 0)
        self.go_to(start, check=False)
        return True

    def _display_name(self, image):
        if self.folder is not None and image.parent != self.folder:
            return f'{image.parent.name}/{image.name}'
        return image.name

    def _fill_image_list(self):
        self._ramp_rows = self._find_ramp_rows()
        self.image_list.clear()
        for index, image in enumerate(self.images):
            item = QListWidgetItem(self._display_name(image))
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.image_list.addItem(item)
            self._mark_image_item(index)
        self._filter_images(self.image_filter.text())

    def _mark_image_item(self, index):
        item = self.image_list.item(index)
        if item is None:
            return
        status = file_status(self.images[index])
        if status.labelled:
            saved = datetime.fromtimestamp(status.labels).strftime('%Y-%m-%d %H:%M')
            tip = f'Labels saved {saved}'
            if status.csv_stale:
                tip += '\nThe CSV is missing or older than the labels.'
            item.setText(f'✓ {self._display_name(self.images[index])}')
        else:
            tip = 'No labels yet'
            item.setText(f'  {self._display_name(self.images[index])}')
        item.setToolTip(tip)

    def _set_image_row(self, row):
        self._syncing_images = True
        self.image_list.setCurrentRow(row)
        self._syncing_images = False

    def _image_row_chosen(self, row):
        if not self._syncing_images and row >= 0:
            self.go_to(row)

    def _find_ramp_rows(self):
        """Rows of the ramp-day composites, or None when there are none here or no ramp tables."""
        ramp = self.ramp_data() if self.images else None
        rows = {row for row, image in enumerate(self.images) if ramp is not None and ramp.is_ramp_day(image)}
        return rows or None

    def _row_shown(self, row):
        """Whether an image is listed (and stepped to) under the filter text and Ramp Days Only."""
        if self.ramp_only_check.isChecked() and self._ramp_rows is not None and row not in self._ramp_rows:
            return False
        text = self.image_filter.text().lower()
        item = self.image_list.item(row)
        return not text or item is None or text in item.text().lower()

    def _filter_images(self, text=None):
        for row in range(self.image_list.count()):
            self.image_list.item(row).setHidden(not self._row_shown(row))
        if self._built:
            self._update_enabled()

    def _set_ramp_only(self, on):
        self._store('ramp_days_only', on)
        if hasattr(self, 'ramp_only_action'):
            self.ramp_only_action.setChecked(on)
        self._filter_images()
        if on and self.image is not None and not self._row_shown(self.index):
            following = self._shown_neighbour(1)
            self.go_to(following if following is not None else self._shown_neighbour(-1))
        if self.image is not None:
            self._refresh_banner()

    def _load_image(self, path):
        key = Path(path)
        if key in self._image_cache:
            self._image_cache.move_to_end(key)
            return self._image_cache[key]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Cannot read {key.name}')
        self._image_cache[key] = bgr
        while len(self._image_cache) > IMAGE_CACHE:
            self._image_cache.popitem(last=False)
        return bgr

    def _qimage(self, bgr):
        if self.brightness or self.contrast != 100:
            bgr = cv2.convertScaleAbs(bgr, alpha=self.contrast / 100, beta=self.brightness)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        return QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()

    def go_to(self, index, check=True):
        if index is None or not (0 <= index < len(self.images)):
            return False
        if index == self.index:
            return True
        if check and not self._may_leave():
            self._set_image_row(self.index)
            return False
        image = self.images[index]
        try:
            bgr = self._load_image(image)
            data = read_nest_map(image)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, 'Cannot Open Image', f'{image.name}: {error}')
            return False
        size = (bgr.shape[1], bgr.shape[0])
        self.seeded_from = None
        if data is None:
            previous = neighbours(self.images, image)[0]
            previous_data = read_nest_map(previous) if previous is not None and self.seed_action.isChecked() else None
            if previous_data and previous_data.get('shapes'):
                data = seeded_map_data(previous_data, image, size)
                self.seeded_from = previous
                self.saved_signature = None
            else:
                data = new_map_data(image, size)
                self.saved_signature = shapes_signature([])
        else:
            self.saved_signature = shapes_signature(data['shapes'])
        self.index = index
        self._store('image', str(image))  # the next opening returns here
        self.data = data
        self.shapes = data['shapes']
        self.undo_stack, self.redo_stack = [], []
        self.hidden_shapes = set()
        self.canvas.cancel_drawing()
        self.canvas.select([])
        self._show_background(bgr)
        self.canvas.set_shapes(self.shapes)
        self._set_image_row(index)
        self._update_beside()
        self._refresh()
        return True

    def _shown_neighbour(self, step):
        """The nearest listed image before (-1) or after (1) the current one."""
        row = self.index + step
        while 0 <= row < len(self.images):
            if self._row_shown(row):
                return row
            row += step
        return None

    def previous_image(self):
        row = self._shown_neighbour(-1)
        if row is not None:
            self.go_to(row)

    def next_image(self):
        row = self._shown_neighbour(1)
        if row is not None:
            self.go_to(row)

    @property
    def image(self):
        return self.images[self.index] if 0 <= self.index < len(self.images) else None

    # ------------------------------------------------------------------------------- saving
    def is_dirty(self):
        return self.image is not None and shapes_signature(self.shapes) != self.saved_signature

    def _may_leave(self):
        if not self.is_dirty():
            return True
        if self.auto_save_action.isChecked():
            return self.save()
        answer = QMessageBox.question(
            self, 'Unsaved Changes', f'Save the changes to {self.image.name}?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save)
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def save(self):
        if self.image is None:
            return False
        self.canvas.cancel_drawing()
        self.data['shapes'] = self.shapes
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.saver.save(self.image, self.data, self._image_cache.get(self.image))
        except (OSError, ValueError) as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, 'Not Saved', f'{self.image.name} was not saved: {error}')
            return False
        QApplication.restoreOverrideCursor()
        self.saved_signature = shapes_signature(self.shapes)
        self.seeded_from = None
        self._mark_image_item(self.index)
        self._refresh()
        self.statusBar().showMessage(f'Saved {json_path(self.image).name}', 5000)
        return True

    def _set_write_csv(self, on):
        self.saver.write_csv = on
        self._store('write_csv', on)
        self._refresh_banner()

    def _set_write_annotated(self, on):
        self.saver.write_annotated = on
        self._store('write_annotated', on)
        self._refresh_banner()

    def write_all_csvs(self):
        labelled = [image for image in self.images if json_path(image).is_file()]
        if not labelled:
            QMessageBox.information(self, 'No Labels', 'No image here has labels yet.')
            return
        answer = QMessageBox.question(
            self, 'Write CSVs?',
            f'Write a CSV for each of the {len(labelled)} labelled images, and list their ejected larvae '
            f'afresh in {TABLE_NAME}?\n\n'
            'Existing CSVs with the same names are overwritten. Their previous versions are kept in the '
            '.nest_map_history folder beside them. Unsaved changes to the current image are not included; '
            'save first.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            count = write_folder_csvs(labelled, self.saver)
            tables = self.saver.rebuild_ejected_larvae(labelled)
        except (OSError, ValueError) as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, 'Not Written', str(error))
            return
        QApplication.restoreOverrideCursor()
        for index in range(len(self.images)):
            self._mark_image_item(index)
        self._refresh_banner()
        listed = ''.join(f'\n\nListed {rows} ejected larvae in {table}.' for table, rows in tables)
        QMessageBox.information(self, 'CSVs Written', f'Wrote {count} CSV files.{listed}')

    def remove_labels(self):
        image = self.image
        if image is None or not json_path(image).is_file():
            return
        answer = QMessageBox.question(
            self, 'Remove Labels?',
            f'Remove the labels of {image.name}? The JSON moves into the .nest_map_history folder beside it, '
            f'so it can be put back by hand. Its CSV and annotated image are left as they are; its ejected '
            f'larvae leave {TABLE_NAME}.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.saver.remove_labels(image)
        index, self.index = self.index, -1
        self.go_to(index, check=False)
        self._mark_image_item(index)

    def choose_labels_file(self):
        start = str(self.label_set.source or self.folder or Path.home())
        path, _ = QFileDialog.getOpenFileName(self, 'Load Labels File', start, 'labelmerc (*labelmerc*);;All files (*)')
        if not path:
            return
        try:
            self.label_set = read_labels_file(path)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, 'Cannot Read Labels', str(error))
            return
        self.colors = {}
        self._refresh()

    # ------------------------------------------------------------------------------- editing
    def set_mode(self, mode):
        self.canvas.set_mode(mode)
        for pane in self._recording_panes():
            pane.canvas.set_mode(mode)  # the point tool places points there too
        self.mode_actions[mode].setChecked(True)
        self.mode_label.setText('Editing shapes' if mode == 'edit' else f'Drawing: {MODE_NAMES[mode]}')
        self._update_enabled()

    def _checkpoint(self, before=None):
        self.undo_stack.append(deepcopy(self.shapes) if before is None else before)
        del self.undo_stack[:-UNDO_LIMIT]
        self.redo_stack.clear()

    def _replace_shapes(self, shapes):
        self.shapes[:] = shapes
        self.hidden_shapes = set()
        self.canvas.select([])
        self.canvas.set_shapes(self.shapes)
        self._refresh()

    def undo(self):
        if self.canvas.undo_last_point():
            return
        if self.undo_stack:
            self.redo_stack.append(deepcopy(self.shapes))
            self._replace_shapes(self.undo_stack.pop())

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(deepcopy(self.shapes))
            self._replace_shapes(self.redo_stack.pop())

    def on_canvas_edited(self, before):
        self._checkpoint(before)
        self._refresh()

    def _default_label(self, shape_type):
        if shape_type in self.last_label:
            return self.last_label[shape_type]
        return next((label for label in self.label_set.labels if shape_type_for_label(label) == shape_type),
                    self.label_set.labels[0] if self.label_set.labels else '')

    def _all_labels(self):
        labels = list(self.label_set.labels)
        labels += sorted({shape.get('label') for shape in self.shapes} - set(labels) - {None})
        return labels

    def on_shape_drawn(self, shape_type, points, description='', seen=None):
        """Label a shape just drawn and add it. `seen` is where a point placed on a recording was seen."""
        group = None
        current = self.label_list.currentItem()
        if self.ask_label_action.isChecked() or current is None:
            dialog = LabelDialog(self, self._all_labels(), self._default_label(shape_type), description=description,
                                 title='New Shape')
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            label, group, _, description = dialog.values()
        else:
            label = current.data(Qt.ItemDataRole.UserRole)
        if label not in self.label_set.labels:
            self.label_set.labels.append(label)
        self.last_label[shape_type] = label
        self._checkpoint()
        shape = new_shape(label, shape_type, points, group, description)
        if seen:
            shape[SEEN_KEY] = seen
        self.shapes.append(shape)
        self.canvas.set_shapes(self.shapes)
        self.canvas.select([len(self.shapes) - 1])
        self._refresh()

    def edit_label(self):
        indices = list(self.canvas.selected)
        if not indices:
            return
        shapes = [self.shapes[i] for i in indices]
        groups = {shape.get('group_id') for shape in shapes}
        mixed = len(groups) > 1
        dialog = LabelDialog(self, self._all_labels(), shapes[0].get('label', ''),
                             None if mixed else next(iter(groups)), shapes[0].get('description', ''),
                             mixed_group=mixed, title='Edit Label' if len(shapes) == 1 else f'Edit {len(shapes)} Labels')
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        label, group, group_changed, description = dialog.values()
        before = deepcopy(self.shapes)
        for shape in shapes:
            shape['label'] = label
            if group_changed:
                shape['group_id'] = group
            if len(shapes) == 1 or description:
                shape['description'] = description
        if self.shapes != before:
            self._checkpoint(before)
        if label not in self.label_set.labels:
            self.label_set.labels.append(label)
        self._refresh()

    def duplicate(self):
        if not self.canvas.selected:
            return
        self._checkpoint()
        start = len(self.shapes)
        self.shapes.extend(deepcopy([self.shapes[i] for i in self.canvas.selected]))
        self.canvas.set_shapes(self.shapes)
        self.canvas.select(range(start, len(self.shapes)))
        self._refresh()

    def copy_shapes(self):
        if self.canvas.selected:
            self.clipboard = deepcopy([self.shapes[i] for i in self.canvas.selected])
            self.statusBar().showMessage(f'Copied {len(self.clipboard)} shapes', 3000)

    def paste_shapes(self):
        if not self.clipboard or self.image is None:
            return
        self._checkpoint()
        start = len(self.shapes)
        self.shapes.extend(deepcopy(self.clipboard))
        self.canvas.set_shapes(self.shapes)
        self.canvas.select(range(start, len(self.shapes)))
        self._refresh()

    def delete_shapes(self):
        selected = set(self.canvas.selected)
        if not selected:
            return
        self._checkpoint()
        self.shapes[:] = [shape for i, shape in enumerate(self.shapes) if i not in selected]
        self.hidden_shapes = set()
        self.canvas.select([])
        self.canvas.set_shapes(self.shapes)
        self._refresh()

    def select_all(self):
        self.set_mode('edit')
        self.canvas.select([i for i, shape in enumerate(self.shapes) if self._shape_visible(i, shape)])

    def remove_point(self):
        if not self.canvas.undo_last_point():
            self.canvas.remove_hovered_vertex()

    # ------------------------------------------------------------------------------- view
    def _set_show_shapes(self, on):
        self.canvas.show_shapes = on
        self.shapes_check.setChecked(on)
        self.canvas.viewport().update()

    def _recording_panes(self):
        return ([self.timelapse_pane] if self.timelapse_pane is not None else []) + self.video_panes

    def _recording_canvas(self, pane):
        """The canvas of a view of recordings: it draws the map being edited over each frame, and takes points.

        Ejected larvae are seen in the recordings, not in the composite (the median leaves out what moves),
        so the point tool places points on a recording too. A point is saved with the colony-day's map, at
        the frame's pixel, which is the composite's pixel (the composite is the median of these frames).
        Points can be picked, moved, relabelled and deleted there; other shapes are drawn but are edited on
        the composite.
        """
        canvas = NestMapCanvas(shape_types=('point',))
        canvas.color_for = self.color_for
        canvas.is_visible = self._shape_visible
        canvas.fill = self.fill_action.isChecked()
        canvas.set_mode(self.canvas.mode)
        canvas.shapeDrawn.connect(lambda kind, points: self._shape_drawn_on_recording(pane, kind, points))
        canvas.edited.connect(self.on_canvas_edited)
        canvas.selectionChanged.connect(lambda: self._share_selection(canvas))
        canvas.labelEditRequested.connect(self.edit_label)
        canvas.statusChanged.connect(lambda text: self.statusBar().showMessage(text))
        canvas.contextMenuRequested.connect(self._show_context_menu)
        canvas.escapePressed.connect(lambda: self.set_mode('edit'))
        self._watch_view(canvas)
        return canvas

    def _shape_drawn_on_recording(self, pane, shape_type, points):
        """A point placed on a recording: note the frame it was seen on, and stop there if it was playing."""
        if self.image is None:
            return
        seen = pane.seen()  # the frame on screen when it was clicked, before anything moves on
        pane.set_playing(False)
        self.on_shape_drawn(shape_type, points, seen_text(seen) if seen else '', seen)

    def _share_selection(self, source):
        """One selection for the map in every view that edits it, so Delete and Edit Label act on it."""
        if self._sharing_selection:
            return
        self._sharing_selection = True
        try:
            for canvas in [self.canvas] + [pane.canvas for pane in self._recording_panes()]:
                if canvas is not source:
                    canvas.select(source.selected)
        finally:
            self._sharing_selection = False

    def _repaint_maps(self):
        """Redraw the map being edited, on the composite and over the recordings."""
        for canvas in [self.canvas] + [pane.canvas for pane in self._recording_panes()]:
            canvas.viewport().update()

    def _side_canvases(self):
        return [self.previous_pane.canvas, self.next_pane.canvas] + [pane.canvas for pane in self._recording_panes()]

    def _set_fill(self, on):
        self._store('fill', on)
        for canvas in [self.canvas] + self._side_canvases():
            canvas.fill = on
            canvas.viewport().update()

    @property
    def beside(self):
        return self.beside_combo.currentData()

    def set_beside(self, key):
        """Show nothing, the previous and/or next day, or this day's recordings beside the image."""
        index = self.beside_combo.findData(key)
        if index != self.beside_combo.currentIndex():
            self.beside_combo.setCurrentIndex(index)  # comes back here through its signal
            return
        if self._built:  # a choice, not the window being built: remember it
            self.beside_actions[key].setChecked(True)
            self._store('beside', key)
        self._update_beside()

    def _update_beside(self):
        if not self._built:
            return
        key = self.beside
        videos = key == 'videos'
        self.video_controls.setVisible(videos)
        self.video_area.setVisible(videos)
        if not videos:
            self._stop_videos()
        self._update_day_panes(key in ('previous', 'both'), key in ('next', 'both'))
        if videos:
            self._update_videos()
        self._sync_panes()

    def _update_day_panes(self, show_previous, show_next):
        image = self.image
        previous, following = neighbours(self.images, image) if image is not None else (None, None)
        for pane, neighbour, shown in ((self.previous_pane, previous, show_previous),
                                       (self.next_pane, following, show_next)):
            pane.setVisible(shown)
            if not shown:
                continue
            pane.image = neighbour
            if neighbour is None:
                pane.title.setText(f'{pane.kind}: none in this folder')
                pane.canvas.set_image(None)
                pane.canvas.set_shapes([])
                continue
            try:
                bgr = self._load_image(neighbour)
                data = read_nest_map(neighbour)
            except (OSError, ValueError) as error:
                pane.title.setText(f'{pane.kind}: {neighbour.name} cannot be read ({error})')
                continue
            pane.title.setText(f'{pane.kind}: {neighbour.stem}' + ('' if data else ' (no labels)'))
            pane.canvas.fill = self.fill_action.isChecked()
            pane.canvas.set_image(self._qimage(bgr))
            pane.canvas.set_shapes(data['shapes'] if data else [])

    # ------------------------------------------------------------------------------- recordings
    def _chosen_folder(self, key):
        """A folder chosen for the open project (or, without one, for the labeler), or None."""
        if self.project is not None:
            value = self.project.data.get(PROJECT_KEYS[key])
            return Path(self.project.root, value) if value else None
        value = self.settings.value(SETTINGS + key)
        return Path(value) if value else None

    def _found_folder(self, key, find):
        """The chosen folder if it is there; in a project, or before any choice, one found by name."""
        chosen = self._chosen_folder(key)
        if chosen is not None and chosen.is_dir():
            return chosen
        return find() if chosen is None or self.project is not None else None

    def recordings_root(self):
        """The chosen recordings folder; else the 2021 recordings on a connected drive."""
        return self._found_folder('videos_folder', find_recordings_folder)

    def frames_root(self):
        """The chosen folder of composite frames; else the 2021 halfway frames on a connected drive."""
        return self._found_folder('frames_folder', find_frames_folder)

    def ramp_data(self):
        """The 2021 ramp boundaries and temperatures: the project's copies, or the analysis tables found
        beside the composites."""
        folder = self._found_folder('ramp_folder', lambda: find_ramp_data(self.folder))
        if folder is None:
            return None
        if self._ramp_data is None or self._ramp_data.folder != folder:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._ramp_data = RampData(folder)
            except (OSError, ValueError, KeyError) as error:
                self._ramp_data = None
                self.statusBar().showMessage(f'Cannot read the ramp tables in {folder}: {error}', 10000)
            finally:
                QApplication.restoreOverrideCursor()
        return self._ramp_data

    def video_loader(self):
        if self._video_loader is None:
            self._video_loader = ThreadPoolExecutor(max_workers=3, thread_name_prefix='nest-recordings')
        return self._video_loader

    def frame_loader(self):
        if self._frame_loader is None:
            self._frame_loader = ThreadPoolExecutor(max_workers=2, thread_name_prefix='nest-timelapse')
        return self._frame_loader

    def frame_interval(self):
        return max(int(round(1000 / self.fps_spin.value())), 1)

    def _set_fps(self, fps):
        self._store('video_fps', fps)
        for pane in self.video_panes:
            pane.set_interval(self.frame_interval())

    def _play_all(self, on):
        self.play_all_button.setText('Pause All' if on else 'Play All')
        for pane in self._recording_panes():
            pane.set_playing(on)

    def _choose_folder_setting(self, key, title, current):
        folder = QFileDialog.getExistingDirectory(self, title, str(current or Path.home()))
        if folder:
            self._set_chosen_folder(key, folder)

    def _set_chosen_folder(self, key, folder):
        """Remember a folder for the open project (in its project file), or for the labeler."""
        if self.project is not None:
            self.project.set_folder(PROJECT_KEYS[key], folder)
        else:
            self._store(key, str(folder))
        self._day_folders = {}
        self._recordings_key = None
        if self.beside == 'videos':
            self._update_beside()
        else:
            self.set_beside('videos')

    def choose_videos_folder(self):
        self._choose_folder_setting('videos_folder', "Folder of Each Day's Recordings", self.recordings_root())

    def choose_frames_folder(self):
        self._choose_folder_setting('frames_folder', "Folder of Each Day's Composite Frames", self.frames_root())

    def choose_ramp_folder(self):
        self._choose_folder_setting('ramp_folder', 'Folder of the Ramp Tables (ramp_metadata.csv)',
                                    self._ramp_data.folder if self._ramp_data else self.folder)
        self._fill_image_list()  # which images are ramp days may have changed
        self._set_image_row(self.index)

    def set_videos_folder(self, folder):
        self._set_chosen_folder('videos_folder', folder)

    def _stop_videos(self):
        self.play_all_button.setChecked(False)
        for pane in self._recording_panes():
            pane.stop()

    def _day_folder(self, root, day, frames=False):
        if root is None or day is None:
            return None
        finder = self._day_folders.get(root)
        if finder is None:
            finder = self._day_folders[root] = DayFolders(root)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return finder.find(day, frames=frames)
        finally:
            QApplication.restoreOverrideCursor()

    def _day_recordings(self, folder, files):
        ramp = self.ramp_data()
        phases = {}
        if ramp is not None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # the first use reads the temperatures
            try:
                phases = {path: ramp.phase_of(path) for path in files}
            finally:
                QApplication.restoreOverrideCursor()
            if not any(info.analysis_phase for info in phases.values()):
                phases = {}  # not the ramp day
        return DayRecordings(folder, files, phases)

    def _ramp_note(self, day):
        """What the status line says about the ramp phases of the day shown."""
        ramp = self._ramp_data
        colony = colony_of(self.image) if self.image is not None else None
        if ramp is None:
            return 'ramp phases unavailable (no ramp tables found; View > Ramp Tables Folder...)'
        if colony is None or ramp.ramp_day(colony) is None:
            return 'no ramp recorded for this colony'
        if not day.phases:
            return f'not the ramp day (colony {colony} was ramped on {ramp.ramp_day(colony)})'
        counts = ', '.join(f'{phase.label.lower()} {count}' for phase, count in zip(PHASES, day.counts().values()))
        note = f'ramp day: {counts}'
        if not ramp.recovery_split(colony):
            note += '; ambient probe flagged, so recovery is not separated from heating'
        if all(info.temperature is None for info in day.phases.values() if info.analysis_phase == 'cooling'):
            note += '; no ambient temperature'
        return note

    def _arrange_recording_panes(self):
        count = self.video_count.value()
        while len(self.video_panes) > count:
            pane = self.video_panes.pop()
            pane.stop()
            pane.setParent(None)
            pane.deleteLater()
        while len(self.video_panes) < count:
            self.video_panes.append(VideoPane(self))
        if self.timelapse_check.isChecked() and self.timelapse_pane is None:
            self.timelapse_pane = TimelapsePane(self)
        elif not self.timelapse_check.isChecked() and self.timelapse_pane is not None:
            self.timelapse_pane.stop()
            self.timelapse_pane.setParent(None)
            self.timelapse_pane.deleteLater()
            self.timelapse_pane = None
        panes = self._recording_panes()
        columns = 1 if len(panes) <= 2 else 2 if len(panes) <= 4 else 3
        for pane in panes:
            self.video_grid.removeWidget(pane)
        for index, pane in enumerate(panes):
            self.video_grid.addWidget(pane, index // columns, index % columns)
            pane.canvas.set_shapes(self.shapes)
            pane.canvas.selected = [i for i in self.canvas.selected if i < len(self.shapes)]
            pane.canvas.fill = self.fill_action.isChecked()

    def _update_videos(self):
        """Show this day's composite timelapse and recordings, one per ramp phase on the ramp day."""
        self._arrange_recording_panes()
        image = self.image
        day = day_name(image) if image is not None else None
        videos_root, frames_root = self.recordings_root(), self.frames_root()
        videos = self._day_folder(videos_root, day)
        frames = self._day_folder(frames_root, day, frames=True)
        key = (videos, frames, self.video_count.value(), self.timelapse_pane is not None)
        if key == self._recordings_key:
            return  # the same day and views: keep the recordings and frames already chosen
        self._recordings_key = key

        notes = []
        if image is None:
            notes.append('Open a nest image first.')
        elif day is None:
            notes.append(f'{image.name} is not named like a composite (<day>-nest_image), so its day is unknown.')
        recordings_day = self._day_recordings(videos, day_recordings(videos)) if videos else None
        if day is not None and recordings_day is None:
            saved = self.settings.value(SETTINGS + 'videos_folder')
            notes.append(f'The recordings folder {saved} is not available. Is its drive connected?' if saved and
                         videos_root is None else f'No recordings folder named {day} under {videos_root}.'
                         if videos_root else "No recordings: choose their folder (View > Recordings Folder...).")
        else:
            if recordings_day is not None:
                notes.append(f'{len(recordings_day.files)} recordings; {self._ramp_note(recordings_day)}')
        if self.timelapse_pane is not None:
            if frames:  # it starts with the frames of the composite behind the labels
                self.timelapse_pane.set_day(self._day_recordings(frames, day_frames(frames)),
                                            self.background_part() or ANY_TIME)
            else:
                message = (f'No composite frames named {day} under {frames_root}.' if frames_root and day else
                           'No composite frames: choose their folder (View > Composite Frames Folder...).')
                self.timelapse_pane.clear(message)
        self.videos_status.setText(' '.join(notes))
        self.videos_status.setToolTip('\n'.join([' '.join(notes)] + [str(f) for f in (videos, frames) if f]))

        if recordings_day is None:
            for pane in self.video_panes:
                pane.clear()
            return
        # One view per ramp phase on the ramp day (phases without recordings are skipped); the rest,
        # and every view on other days, spread through the day.
        counts = recordings_day.counts() if recordings_day.phases else {}
        phases = [phase.key for phase in PHASES if counts.get(phase.key)]
        assignments = phases[:len(self.video_panes)]
        spare = len(self.video_panes) - len(assignments)
        picks = spread(len(recordings_day.files), spare)
        for pane, phase in zip(self.video_panes, assignments):
            pane.set_day(recordings_day, phase)
        for pane, pick in zip(self.video_panes[len(assignments):], picks):
            pane.set_day(recordings_day, ANY_TIME, pick)
        for pane in self.video_panes[len(assignments) + len(picks):]:
            pane.clear()

    def _watch_view(self, canvas):
        """Views kept in step follow this one when the user pans, scrolls or zooms it."""
        canvas.userMovedView.connect(lambda: self._view_moved(canvas))

    def _view_moved(self, source):
        """Give every other view in step the moved view's zoom and centre (the same image point)."""
        if self._syncing_views or not self.sync_action.isChecked() or source.image_size is None:
            return
        state = source.view_state()
        self._syncing_views = True  # moving them must not move the others back
        try:
            for canvas in [self.canvas] + self._side_canvases():
                if canvas is not source and canvas.isVisible() and canvas.image_size == source.image_size:
                    canvas.set_view_state(state)
        finally:
            self._syncing_views = False

    def _sync_pane(self, canvas):
        """Give one view the image being edited's zoom and centre (when it is first shown)."""
        if self._syncing_views or not self.sync_action.isChecked() or self.canvas.image_size is None:
            return
        if canvas.isVisible() and canvas.image_size == self.canvas.image_size:
            self._syncing_views = True
            try:
                canvas.set_view_state(self.canvas.view_state())
            finally:
                self._syncing_views = False

    def _sync_panes(self):
        for canvas in self._side_canvases():
            self._sync_pane(canvas)

    def fit_all(self):
        """Fit the image being edited; views in step follow it (otherwise each fits by itself)."""
        self.canvas.fit_window()
        if self.sync_action.isChecked():
            self._view_moved(self.canvas)
            return
        for canvas in self._side_canvases():
            if canvas.isVisible():
                canvas.fit_window()

    # ------------------------------------------------------------------------------- background
    def background_part(self):
        """The part of the day whose composite is behind the labels, or None for the whole-day composite."""
        part = self._preferred_background
        if part == WHOLE_DAY or part not in PARTS or self.image is None or part_composite(self.image, part) is None:
            return None
        return part

    def _show_background(self, whole_day=None):
        """Put the chosen composite of the day behind the labels (the whole-day one if the other is missing)."""
        if self.image is None:
            return
        whole_day = self._load_image(self.image) if whole_day is None else whole_day
        shown, part = whole_day, self.background_part()
        if part is not None:
            try:
                shown = self._load_image(part_composite(self.image, part))
            except (OSError, ValueError) as error:
                shown, part = whole_day, None
                self.statusBar().showMessage(f'Cannot show the {PART_LABELS[self.background_part()].lower()} '
                                             f'composite: {error}', 8000)
            if shown.shape[:2] != whole_day.shape[:2]:
                shown = whole_day
                self.statusBar().showMessage('The other composite is a different size from this one, so the '
                                             'whole-day composite is shown.', 8000)
        self.canvas.set_image(self._qimage(shown))
        model = self.background_choice.model()
        for row in range(1, self.background_choice.count()):  # only composites made for this day can be chosen
            model.item(row).setEnabled(part_composite(self.image, self.background_choice.itemData(row)) is not None)
        self.background_choice.blockSignals(True)  # show what is behind the labels, keeping the preference
        self.background_choice.setCurrentIndex(self.background_choice.findData(part or WHOLE_DAY))
        self.background_choice.blockSignals(False)

    def _background_chosen(self, index):
        self._preferred_background = self.background_choice.itemData(index)
        self._store('background', self._preferred_background)
        self._show_background()
        if self.timelapse_pane is not None and self.timelapse_pane.day is not None:
            self.timelapse_pane.set_phase(self.background_part() or ANY_TIME)
        self._refresh_banner()

    def switch_background(self):
        """B: the next composite of this day behind the labels."""
        if self.image is None:
            return
        choices = [row for row in range(self.background_choice.count())
                   if row == 0 or part_composite(self.image, self.background_choice.itemData(row)) is not None]
        current = self.background_choice.currentIndex()
        following = choices[(choices.index(current) + 1) % len(choices)] if current in choices else 0
        self.background_choice.setCurrentIndex(following)

    def show_brightness_dialog(self):
        BrightnessDialog(self, self.brightness, self.contrast, self._set_brightness).exec()

    def _set_brightness(self, brightness, contrast):
        self.brightness, self.contrast = brightness, contrast
        if self.image is not None:
            self._show_background()
        for pane in (self.previous_pane, self.next_pane):
            if pane.isVisible() and pane.image is not None:
                pane.canvas.set_image(self._qimage(self._load_image(pane.image)))
        for pane in self._recording_panes():
            pane.refresh_image()

    def show_shortcuts(self):
        rows = [(action.text(), ', '.join(s.toString(QKeySequence.SequenceFormat.NativeText)
                                         for s in action.shortcuts()))
                for action in self.actions() if action.shortcuts()]
        text = '\n'.join(f'{keys:<22} {name}' for name, keys in rows)
        box = QMessageBox(self)
        box.setWindowTitle('Nest Map Labeler Shortcuts')
        box.setText('Mouse: drag a circle or point to move it; drag its outline or a vertex to reshape it. '
                    'Click a polygon to select it, then drag to move it; dragging elsewhere pans. Ctrl+wheel '
                    'zooms. Double-click an outline to add a vertex, or a shape to edit its label. Arrow keys '
                    'nudge the selection (Shift: 10 px). While drawing a polygon, click the first point, '
                    'double-click or press Enter to close it, and Esc to cancel.')
        box.setDetailedText(text)
        box.exec()

    def _show_context_menu(self, position):
        menu = QMenu(self)
        for item in ([self.mode_actions[m] for m in SHAPE_TYPES] + [self.edit_mode_action, None,
                     self.edit_label_action, self.duplicate_action, self.copy_action, self.paste_action,
                     self.delete_action, None, self.undo_action, self.add_point_action, self.remove_point_action]):
            menu.addSeparator() if item is None else menu.addAction(item)
        menu.exec(position)

    # ------------------------------------------------------------------------------- lists & status
    def _refresh(self):
        self.canvas.viewport().update()
        for pane in self._recording_panes():
            pane.canvas.set_shapes(self.shapes)  # they draw and take points on the map being edited
        self._fill_label_list()
        self._fill_shape_list()
        self._refresh_banner()
        self._update_enabled()

    def _fill_label_list(self):
        self._syncing_lists = True
        current = self.label_list.currentItem().data(Qt.ItemDataRole.UserRole) if self.label_list.currentItem() else None
        counts = {}
        for shape in self.shapes:
            counts[shape.get('label')] = counts.get(shape.get('label'), 0) + 1
        self.label_list.clear()
        for label in self._all_labels():
            item = QListWidgetItem(_swatch(self.color_for(label)), f'{label}  ({counts.get(label, 0)})')
            item.setData(Qt.ItemDataRole.UserRole, label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if label in self.hidden_labels else Qt.CheckState.Checked)
            self.label_list.addItem(item)
            if label == current:
                self.label_list.setCurrentItem(item)
        self._syncing_lists = False

    def _fill_shape_list(self):
        self._syncing_lists = True
        self.shape_list.clear()
        for index, shape in enumerate(self.shapes):
            text = shape.get('label', '')
            if shape.get('group_id') is not None:
                text += f'  [group {shape["group_id"]}]'
            if shape.get('description'):
                text += f'  "{shape["description"]}"'
            item = QListWidgetItem(_swatch(self.color_for(shape.get('label'))), f'{index + 1}. {text}')
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if index in self.hidden_shapes else Qt.CheckState.Checked)
            self.shape_list.addItem(item)
            item.setSelected(index in self.canvas.selected)
        self._syncing_lists = False

    def _sync_shape_list_selection(self):
        self._syncing_lists = True
        for row in range(self.shape_list.count()):
            self.shape_list.item(row).setSelected(row in self.canvas.selected)
        if self.canvas.selected and self.shape_list.count() > self.canvas.selected[-1]:
            self.shape_list.scrollToItem(self.shape_list.item(self.canvas.selected[-1]))
        self._syncing_lists = False
        self._update_enabled()

    def _shape_list_selection_changed(self):
        if self._syncing_lists:
            return
        rows = sorted(item.data(Qt.ItemDataRole.UserRole) for item in self.shape_list.selectedItems())
        if self.canvas.mode != 'edit':
            self.set_mode('edit')
        self.canvas.select(rows)
        self._update_enabled()

    def _shape_visibility_changed(self, item):
        if self._syncing_lists:
            return
        index = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden_shapes.discard(index)
        else:
            self.hidden_shapes.add(index)
            self.canvas.select([i for i in self.canvas.selected if i != index])
        self._repaint_maps()

    def _label_visibility_changed(self, item):
        if self._syncing_lists:
            return
        label = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden_labels.discard(label)
        else:
            self.hidden_labels.add(label)
            self.canvas.select([i for i in self.canvas.selected if self.shapes[i].get('label') != label])
        self._repaint_maps()

    def _refresh_banner(self):
        image = self.image
        if image is None:
            return
        same_folder = [p for p in self.images if p.parent == image.parent]
        where = f'day {same_folder.index(image) + 1} of {len(same_folder)} in {image.parent.name}'
        ramp, day = self._ramp_data, composite_day(image)
        if ramp is not None and day is not None and ramp.ramp_day(day[0]):
            where += ', the ramp day' if ramp.is_ramp_day(image) else f'; the ramp day was {ramp.ramp_day(day[0])}'
        part = self.background_part()
        if part is not None:
            where += f'; shown behind the labels: the {PART_LABELS[part].lower()} composite'
        lines = [f'{image.name}   ({where})']
        status = file_status(image)
        if self.seeded_from is not None:
            lines.append(f'Not saved yet: {len(self.shapes)} shapes start as a copy of {self.seeded_from.stem}. '
                         'Edit them for this day and save to keep them.')
        elif status.labelled:
            saved = datetime.fromtimestamp(status.labels).strftime('%Y-%m-%d %H:%M')
            text = f'Labels saved {saved}.'
            if status.csv_stale:
                text += (' The CSV is missing or older than the labels; saving rewrites it.' if self.saver.write_csv
                         else ' The CSV is missing or older than the labels (File > Write CSVs...).')
            if status.annotated_stale:
                text += (' The annotated image is older than the labels; saving redraws it.'
                         if self.saver.write_annotated else ' The annotated image is older than the labels.')
            lines.append(text)
        else:
            first = same_folder.index(image) == 0
            lines.append('No labels yet' + (': the first image in this folder.' if first else
                                            ', and the day before has none to start from.'
                                            if self.seed_action.isChecked() else '.'))
        copied_to = self._copied_into_project()
        if copied_to is not None:
            lines.append(f'This folder was copied into the project {copied_to.name}; edits here change the '
                         'original. Open the project to edit the copy (File > Open Project...).')
        if self.is_dirty():
            lines.append('Unsaved changes.')
        self.banner.setText('\n'.join(lines))
        project = f'{self.project.name} - ' if self.project is not None else ''
        self.setWindowTitle(f'Nest Map Labeler - {project}{self._display_name(image)}{" *" if self.is_dirty() else ""}')

    def _update_enabled(self):
        has_image = self.image is not None
        selected = bool(self.canvas.selected)
        for action in [self.save_action, self.select_all_action, self.write_all_csv_action,
                       *self.mode_actions.values()]:
            action.setEnabled(has_image)
        for action in (self.edit_label_action, self.duplicate_action, self.copy_action, self.delete_action):
            action.setEnabled(has_image and selected)
        self.paste_action.setEnabled(has_image and bool(self.clipboard))
        self.previous_action.setEnabled(self._shown_neighbour(-1) is not None)
        self.next_action.setEnabled(self._shown_neighbour(1) is not None)
        self.remove_labels_action.setEnabled(has_image and json_path(self.image).is_file())

    def closeEvent(self, event):
        if not self._may_leave():
            event.ignore()
            return
        self._store('geometry', self.saveGeometry())
        self._store('window_state', self.saveState())
        self._stop_videos()
        for loader in (self._video_loader, self._frame_loader):
            if loader is not None:
                loader.shutdown(wait=False, cancel_futures=True)
        self._video_loader = self._frame_loader = None
        super().closeEvent(event)


def open_where_left(window):
    """Open the project, folder and image last worked on; before any, the 2021 composites if found."""
    project = window.settings.value(SETTINGS + 'project')
    if project and is_nest_map_project(project) and window.open_project(project):
        return
    if window.settings.value(SETTINGS + 'folder') is None:  # never used: a project in the projects folder
        places = [window.settings.value(SETTINGS + 'projects_dir'), window.projects_dir_hint]
        project = find_nest_map_project([place for place in places if place])
        if project is not None and window.open_project(project):
            return
    last = window.settings.value(SETTINGS + 'folder')
    folder = Path(last) if last and Path(last).is_dir() else find_nest_images_folder()
    if folder is not None:
        image = window.settings.value(SETTINGS + 'image')
        window.open_folder(folder, image if image and Path(image).is_file() else None)


def open_nest_map_labeler(parent=None, project=None, projects_dir=None):
    """Show one labeler window per app (kept on the parent so it is not garbage collected).

    With `project`, open that nest map project; otherwise continue where the labeler was left.
    `projects_dir` is where the annotator keeps projects, offered for new ones.
    """
    window = getattr(parent, '_nest_map_labeler', None) if parent is not None else None
    fresh = window is None or not window.isVisible()
    if fresh:
        window = NestMapLabeler()
        if parent is not None:
            parent._nest_map_labeler = window
            if hasattr(parent, 'add_recent_project'):
                window.project_created.connect(parent.add_recent_project)
    window.projects_dir_hint = projects_dir
    if project is not None:
        if window.project is None or window.project.root != Path(project):
            window.open_project(project)
    elif fresh:
        open_where_left(window)
    window.show()
    window.raise_()
    window.activateWindow()
    return window


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Draw and edit nest map circles, polygons and points.')
    parser.add_argument('folder', nargs='?', help='Folder of nest images, or of colony folders')
    parser.add_argument('--start-image', help='Image to open first')
    args, qt_args = parser.parse_known_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName('Bee Annotator')
    app.setOrganizationName('BeeWhere')
    if args.folder and is_nest_map_project(args.folder):
        window = NestMapLabeler()
        window.open_project(args.folder, args.start_image)
    else:
        window = NestMapLabeler(args.folder, args.start_image)
        if not args.folder and not args.start_image:
            open_where_left(window)
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
