"""The brood map of a recording's colony-day drawn over its frames in the main annotator (owner's request,
2026-12-08).

View > Show Brood Map draws the brood, pots, pollen balls and nectar source of the colony-day's brood map (core/brood_map_overlay.py)
as thin outlines over the frame, in the Nest Map Labeler's colours, so a hive mask can be drawn or checked against
them. The outlines take no clicks: every annotation tool works through them as before. The map comes from the
nest map project the labeler was last left in, or one chosen with View > Brood Map Project. It is read again
whenever its file changes, so edits saved in the labeler show at once.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6 import sip
from PyQt6.QtCore import QFileSystemWatcher, QObject, QPointF, QRectF, QSettings, Qt, QTimer
from PyQt6.QtGui import QAction, QBrush, QColor, QPen, QPolygonF
from PyQt6.QtWidgets import QFileDialog, QGraphicsItem, QMessageBox

from core.brood_map_overlay import BroodMaps, recording_day

SHOW_KEY = 'display/brood_map'
PROJECT_KEY = 'display/brood_map_project'  # chosen here; otherwise the labeler's own
LABELER_PROJECT_KEY = 'nest_maps/project'  # where the Nest Map Labeler was last left
# Above masks (1) and their outlines (5); below the selection border (10), boxes (100) and the brush cursor (250).
Z_VALUE = 6
POINT_RADIUS = 9.0  # scene pixels: an egg dot, about 0.45 mm across at 205 px per cm
UNKNOWN_COLOR = (255, 0, 255)


def display_color(shape):
    """The labeler's on-screen colour of a shape's label (its place in the labelmerc)."""
    from gui.nest_map_labeler import DISPLAY_COLORS
    if shape.label_index < 0:
        return QColor(*UNKNOWN_COLOR)
    return QColor(*DISPLAY_COLORS[shape.label_index % len(DISPLAY_COLORS)])


def _setting_flag(value, default=False):
    if value is None:
        return default
    return value if isinstance(value, bool) else str(value).lower() in ('true', '1')


class BroodMapItem(QGraphicsItem):
    """Outlines of a brood map's components, drawn with a dark edge so they show on pale wax and dark bees."""

    def __init__(self, shapes, image_rect):
        super().__init__()
        self.shapes = tuple(shapes)
        rect = QRectF(image_rect)
        for shape in self.shapes:
            rect = rect.united(self._bounds(shape))
        self._rect = rect.adjusted(-2, -2, 2, 2)
        self._colors = {}
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, False)
        self.setZValue(Z_VALUE)

    @staticmethod
    def _bounds(shape):
        if shape.kind == 'circle':
            (cx, cy), r = shape.points
            return QRectF(cx - r, cy - r, 2 * r, 2 * r)
        if shape.kind == 'point':
            (x, y), = shape.points
            return QRectF(x - POINT_RADIUS, y - POINT_RADIUS, 2 * POINT_RADIUS, 2 * POINT_RADIUS)
        xs, ys = [p[0] for p in shape.points], [p[1] for p in shape.points]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def boundingRect(self):
        return self._rect

    def _color(self, shape):
        if shape.label not in self._colors:
            self._colors[shape.label] = display_color(shape)
        return self._colors[shape.label]

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        edge = QPen(QColor(0, 0, 0, 190))
        edge.setCosmetic(True)  # line widths in screen pixels, whatever the zoom
        edge.setWidthF(3.5)
        for outline in (True, False):
            for shape in self.shapes:
                if outline:
                    pen = edge
                else:
                    pen = QPen(self._color(shape))
                    pen.setCosmetic(True)
                    pen.setWidthF(1.6)
                painter.setPen(pen)
                if shape.kind == 'point':
                    painter.setBrush(QBrush(self._color(shape)) if not outline else Qt.BrushStyle.NoBrush)
                    (x, y), = shape.points
                    painter.drawEllipse(QPointF(x, y), POINT_RADIUS, POINT_RADIUS)
                    continue
                painter.setBrush(Qt.BrushStyle.NoBrush)
                if shape.kind == 'circle':
                    (cx, cy), r = shape.points
                    painter.drawEllipse(QPointF(cx, cy), r, r)
                else:
                    painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in shape.points]))


class BroodMapLayer(QObject):
    """Adds Show Brood Map and Brood Map Project to a menu, and keeps the map drawn over each frame the canvas
    shows. The window needs current_video_id (the recording the frame comes from) and a status bar."""

    def __init__(self, window, canvas, menu):
        super().__init__(window)
        self.window = window
        self.canvas = canvas
        self.settings = QSettings()
        self.item = None
        self.message = ''
        self._maps = None
        self._watched = None
        self.watcher = QFileSystemWatcher(self)
        # A save may replace the file in steps: read it once the labeler has finished.
        self.watcher.fileChanged.connect(lambda _path: QTimer.singleShot(300, self.refresh))

        self.show_action = QAction('Show Brood &Map', window)
        self.show_action.setCheckable(True)
        self.show_action.setChecked(_setting_flag(self.settings.value(SHOW_KEY), False))
        self.show_action.setShortcut('Ctrl+Shift+N')
        self.show_action.setToolTip(
            "Outline the brood, pots, pollen balls and nectar source of this recording's colony-day brood map "
            "(from the nest map project) over the frame, to draw or check the hive mask against them. Pollen balls "
            "and the nectar source are not nest. The outlines take no clicks.")
        self.show_action.toggled.connect(self._toggled)
        self.project_action = QAction('Brood Map &Project...', window)
        self.project_action.setToolTip('Choose the nest map project whose brood maps are shown '
                                       '(otherwise the one the Nest Map Labeler was last left in)')
        self.project_action.triggered.connect(self.choose_project)
        menu.addAction(self.show_action)
        menu.addAction(self.project_action)
        canvas.image_loaded_hooks.append(self.refresh)

    # ------------------------------------------------------------------------------------------- project
    def project_root(self):
        from core.nest_map_project import is_nest_map_project
        for value in (self.settings.value(PROJECT_KEY), self.settings.value(LABELER_PROJECT_KEY)):
            if value and is_nest_map_project(value):
                return Path(value)
        return None

    def maps(self):
        root = self.project_root()
        if root is None:
            return None
        if self._maps is None or self._maps.root != root:
            try:
                self._maps = BroodMaps(root)
            except (OSError, ValueError):
                self._maps = None
        return self._maps

    def choose_project(self):
        from core.nest_map_project import is_nest_map_project
        start = str(self.project_root() or Path.home())
        folder = QFileDialog.getExistingDirectory(self.window, 'Nest map project with the brood maps', start)
        if not folder:
            return
        if not is_nest_map_project(folder):
            QMessageBox.warning(self.window, 'Brood Map Project',
                                f'{folder} is not a nest map project (it has no nest_map_project.json).')
            return
        self.settings.setValue(PROJECT_KEY, folder)
        self._maps = None
        if not self.show_action.isChecked():
            self.show_action.setChecked(True)  # refreshes
        else:
            self.refresh()

    # ------------------------------------------------------------------------------------------- drawing
    def _toggled(self, on):
        self.settings.setValue(SHOW_KEY, bool(on))
        self.refresh()

    def _remove(self):
        if self.item is not None and not sip.isdeleted(self.item) and self.item.scene() is not None:
            self.item.scene().removeItem(self.item)
        self.item = None

    def _watch(self, path):
        path = str(path) if path else None
        if self._watched and (path != self._watched or self._watched not in self.watcher.files()):
            self.watcher.removePaths(self.watcher.files())
            self._watched = None
        if path and Path(path).is_file() and path not in self.watcher.files():
            self.watcher.addPath(path)  # again after a save that replaced the file
            self._watched = path

    def _tell(self, text):
        if text != self.message:
            self.message = text
            bar = getattr(self.window, 'statusBar', None)
            if callable(bar) and text:
                bar().showMessage(text, 10000)

    def refresh(self):
        """Draw the current recording's brood map over the frame now shown, or nothing."""
        self._remove()
        image = getattr(self.canvas, 'image_item', None)
        if not self.show_action.isChecked() or image is None or sip.isdeleted(image):
            self._watch(None)
            self._tell('')
            return
        video = getattr(self.window, 'current_video_id', None)
        day = recording_day(video)
        if day is None:
            self._watch(None)
            self._tell(f'Brood map: {video or "this frame"} is not a recording named by colony, day and time')
            return
        maps = self.maps()
        if maps is None:
            self._watch(None)
            self._tell('Brood map: no nest map project found. Choose one with View > Brood Map Project.')
            return
        found = maps.maps_for_day(day)
        if len(found) != 1:
            self._watch(None)
            self._tell(f'Brood map: {"more than one" if found else "none"} for {day} in {maps.root.name}')
            return
        try:
            shapes = maps.shapes(found[0])
        except (OSError, ValueError) as exc:
            self._tell(f'Brood map: could not read {found[0].name}: {exc}')
            return
        self._watch(found[0])
        self.item = BroodMapItem(shapes, image.boundingRect())
        self.canvas.scene.addItem(self.item)
        self._tell(f'Brood map: {found[0].name}, {len(shapes)} outlines (brood, pots, pollen balls, nectar source)')
