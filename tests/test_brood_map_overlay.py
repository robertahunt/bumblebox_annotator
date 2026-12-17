"""The brood map drawn over the frames of the main annotator (core/brood_map_overlay.py, gui/brood_map_overlay.py)."""
import json
import os
import time

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QRectF, QSettings, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QApplication, QMainWindow, QMenu

import gui.brood_map_overlay as overlay
from core.brood_map_overlay import SHOWN_LABELS, BroodMaps, recording_day
from core.nest_map_project import KIND, PROJECT_FILE
from core.nest_maps import HISTORY_DIR
from gui.canvas import ImageCanvas

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
LABELS = ['Arena perimeter (polygon)', 'Nest perimeter (polygon)', 'Eggs perimeter (polygons)', 'Eggs (points)',
          'Larvae (circles)', 'Pupae (circles)', 'nectar source (circle)', 'left temp probe (rectangle)',
          'Ejected larvae 1, start of cooling (points)']


def _shape(label, kind, points):
    return {'label': label, 'points': points, 'group_id': None, 'description': '', 'shape_type': kind,
            'flags': {}, 'mask': None}


MAP = [
    _shape('Pupae (circles)', 'circle', [[100, 100], [130, 100]]),
    _shape('Larvae (circles)', 'circle', [[200, 120], [200, 140]]),
    _shape('Eggs perimeter (polygons)', 'polygon', [[10, 10], [60, 10], [60, 50]]),
    _shape('Eggs (points)', 'point', [[30, 25]]),
    _shape('nectar source (circle)', 'circle', [[350, 250], [370, 250]]),  # not nest, but drawn
    _shape('Nest perimeter (polygon)', 'polygon', [[0, 0], [290, 0], [290, 190], [0, 190]]),
    _shape('left temp probe (rectangle)', 'rectangle', [[150, 150], [170, 170]]),
    _shape('Ejected larvae 1, start of cooling (points)', 'point', [[280, 180]]),
    _shape('Larvae (circles)', 'circle', [[50, 50]]),  # broken: a circle needs two points
]


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'nests'
    images = root / 'Composite Nest Images'
    (images / 'Colony_17').mkdir(parents=True)
    (root / PROJECT_FILE).write_text(json.dumps({'kind': KIND, 'name': 'nests'}))
    (images / 'labelmerc').write_text('labels: [' + ', '.join(f"'{label}'" for label in LABELS) + ']\n')
    day = images / 'Colony_17' / 'col_17-2021-06-19-nest_image.json'
    day.write_text(json.dumps({'shapes': MAP}))
    # Not maps of the day: a composite of part of it, and a saved earlier version.
    (images / 'Colony_17' / 'col_17-2021-06-19-cooling_recovery-nest_image.json').write_text(json.dumps({'shapes': []}))
    (images / 'Colony_17' / HISTORY_DIR).mkdir()
    (images / 'Colony_17' / HISTORY_DIR / 'col_17-2021-06-19-nest_image.json').write_text(json.dumps({'shapes': []}))
    return root


def test_a_recording_belongs_to_the_colony_day_its_name_starts_with():
    assert recording_day('col_17-2021-06-19_14-00-01') == 'col_17-2021-06-19'
    assert recording_day('col_5-2021-06-08_23-22-01') == 'col_5-2021-06-08'
    assert recording_day('frame_000037') is None
    assert recording_day(None) is None


def test_only_the_whole_day_map_is_found_and_only_brood_and_nest_components_are_shown(project):
    maps = BroodMaps(project)
    path = maps.map_for('col_17-2021-06-19_14-00-01')
    assert path == project / 'Composite Nest Images' / 'Colony_17' / 'col_17-2021-06-19-nest_image.json'
    assert maps.map_for('col_17-2021-06-20_14-00-01') is None
    shapes = maps.shapes(path)
    assert [(s.label, s.kind) for s in shapes] == [
        ('Pupae (circles)', 'circle'), ('Larvae (circles)', 'circle'),
        ('Eggs perimeter (polygons)', 'polygon'), ('Eggs (points)', 'point'), ('nectar source (circle)', 'circle')]
    assert all(s.label in SHOWN_LABELS for s in shapes)
    assert shapes[0].points == ((100.0, 100.0), 30.0)
    assert [s.label_index for s in shapes] == [5, 4, 2, 3, 6]  # places in the project's labelmerc


def test_a_map_is_read_again_after_it_changes_and_a_new_map_is_found(project):
    maps = BroodMaps(project)
    path = maps.map_for('col_17-2021-06-19_14-00-01')
    assert len(maps.shapes(path)) == 5
    path.write_text(json.dumps({'shapes': MAP[:1]}))
    later = time.time() + 5
    os.utime(path, (later, later))
    assert len(maps.shapes(path)) == 1
    new = project / 'Composite Nest Images' / 'Colony_17' / 'col_17-2021-06-21-nest_image.json'
    new.write_text(json.dumps({'shapes': MAP}))
    assert maps.map_for('col_17-2021-06-21_13-00-01') == new


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.canvas = ImageCanvas()
        self.setCentralWidget(self.canvas)
        self.current_video_id = None
        self.menu = QMenu('View', self)


@pytest.fixture
def window(project, tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])  # noqa: F841 (kept alive for the test)
    settings = tmp_path / 'settings.ini'
    monkeypatch.setattr(overlay, 'QSettings', lambda: QSettings(str(settings), QSettings.Format.IniFormat))
    QSettings(str(settings), QSettings.Format.IniFormat).setValue(overlay.LABELER_PROJECT_KEY, str(project))
    win = Window()
    win.layer = overlay.BroodMapLayer(win, win.canvas, win.menu)
    yield win
    win.close()


def _items(win):
    return [item for item in win.canvas.scene.items() if isinstance(item, overlay.BroodMapItem)]


def test_the_map_is_drawn_over_every_frame_of_its_day_while_shown(window):
    assert window.layer.show_action in window.menu.actions()
    assert not window.layer.show_action.isChecked()  # off until asked for
    window.current_video_id = 'col_17-2021-06-19_14-00-01'
    window.canvas.load_image(np.zeros((300, 400), np.uint8))
    assert _items(window) == []
    window.layer.show_action.setChecked(True)
    [item] = _items(window)
    assert len(item.shapes) == 5 and 'col_17-2021-06-19-nest_image.json' in window.layer.message
    window.canvas.load_image(np.zeros((300, 400), np.uint8))  # the next frame clears the scene: drawn again
    assert len(_items(window)) == 1
    window.current_video_id = 'col_17-2021-06-20_14-00-01'
    window.canvas.load_image(np.zeros((300, 400), np.uint8))
    assert _items(window) == [] and 'none for col_17-2021-06-20' in window.layer.message
    window.current_video_id = 'col_17-2021-06-19_14-00-01'
    window.canvas.load_image(np.zeros((300, 400), np.uint8))
    window.layer.show_action.setChecked(False)
    assert _items(window) == []


def test_the_outlines_take_no_clicks_and_sit_above_masks_below_the_selection(window):
    window.current_video_id = 'col_17-2021-06-19_14-00-01'
    window.layer.show_action.setChecked(True)
    window.canvas.load_image(np.zeros((300, 400), np.uint8))
    [item] = _items(window)
    assert item.acceptedMouseButtons() == Qt.MouseButton.NoButton
    assert 5 < item.zValue() < 10
    assert item.boundingRect().contains(QPointF(130, 100))
    image = QImage(400, 300, QImage.Format.Format_RGB32)
    image.fill(0)
    painter = QPainter(image)
    window.canvas.scene.render(painter, QRectF(0, 0, 400, 300), QRectF(0, 0, 400, 300))
    painter.end()
    # The pupa circle (centre 100, 100; radius 30) is drawn in the labeler's colour for pupae.
    from gui.nest_map_labeler import DISPLAY_COLORS
    edge = QColor(image.pixel(130, 100))
    assert (edge.red(), edge.green(), edge.blue()) != (0, 0, 0)
    assert QColor(image.pixel(100, 100)).getRgb()[:3] == (0, 0, 0)  # inside is left clear
    assert DISPLAY_COLORS[5] == (145, 30, 180)


def test_the_shown_choice_is_remembered(window, tmp_path):
    window.layer.show_action.setChecked(True)
    stored = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat).value(overlay.SHOW_KEY)
    assert str(stored).lower() == 'true'
    again = overlay.BroodMapLayer(window, window.canvas, QMenu(window))
    assert again.show_action.isChecked()
