"""The drawing surface of the nest map labeler: an image with LabelMe shapes drawn and edited on it.

Shapes are LabelMe dicts (``label``, ``points``, ``shape_type``...) in image pixel coordinates. The
canvas edits them in place and emits ``edited`` with a copy of the shapes from before each change, so
the window can keep undo history and know the map changed.
"""

from __future__ import annotations

import math
from copy import deepcopy

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from core.nest_maps import MIN_POINTS, circle_radius

EPSILON = 10.0  # screen pixels for grabbing a vertex or outline, LabelMe's epsilon
HANDLE = 4.0  # half size of a vertex handle, screen pixels
POINT_RADIUS = 5.0  # a point shape's dot, screen pixels
MIN_SCALE, MAX_SCALE = 0.02, 40.0
TWO_POINT_SHAPES = ('circle', 'rectangle', 'line')
# Shapes picked by clicking inside them; they move on the first drag. Polygons and rectangles move
# only once selected, so dragging inside a large outline such as the nest perimeter pans instead.
MOVE_ON_FIRST_DRAG = ('circle', 'point', 'line', 'linestrip')


def _distance(a, b):
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def _segment_projection(point, a, b):
    """The nearest point to `point` on segment a-b, and its distance."""
    dx, dy = b.x() - a.x(), b.y() - a.y()
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((point.x() - a.x()) * dx + (point.y() - a.y()) * dy) / length))
    nearest = QPointF(a.x() + t * dx, a.y() + t * dy)
    return nearest, _distance(point, nearest)


def points_of(shape):
    return [QPointF(float(x), float(y)) for x, y in shape.get('points', [])]


def shape_area(shape):
    points = shape.get('points', [])
    kind = shape.get('shape_type')
    if kind == 'circle' and len(points) >= 2:
        return math.pi * circle_radius(points) ** 2
    if kind == 'rectangle' and len(points) >= 2:
        return abs(points[1][0] - points[0][0]) * abs(points[1][1] - points[0][1])
    if kind == 'polygon' and len(points) >= 3:
        return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]))) / 2
    return 0.0


def shape_path(shape):
    """The outline of a shape in image coordinates (points are drawn separately)."""
    path = QPainterPath()
    points = points_of(shape)
    kind = shape.get('shape_type')
    if kind == 'circle' and len(points) >= 2:
        radius = _distance(points[0], points[1])
        path.addEllipse(points[0], radius, radius)
    elif kind == 'rectangle' and len(points) >= 2:
        path.addRect(QRectF(points[0], points[1]).normalized())
    elif kind == 'polygon' and len(points) >= 2:
        path.addPolygon(QPolygonF(points))
        path.closeSubpath()
    elif kind in ('line', 'linestrip') and len(points) >= 2:
        path.moveTo(points[0])
        for point in points[1:]:
            path.lineTo(point)
    return path


class NestMapCanvas(QGraphicsView):
    shapeDrawn = pyqtSignal(str, list)  # shape type, [(x, y), ...]
    edited = pyqtSignal(object)  # the shapes before the change
    selectionChanged = pyqtSignal()
    labelEditRequested = pyqtSignal()
    statusChanged = pyqtSignal(str)
    viewChanged = pyqtSignal()  # any change of zoom or position, including ones made in code
    userMovedView = pyqtSignal()  # a pan, scroll or zoom by the user: views kept in step follow it
    contextMenuRequested = pyqtSignal(object)  # global position
    escapePressed = pyqtSignal()  # Esc with nothing being drawn

    def __init__(self, parent=None, editable=True, shape_types=None):
        super().__init__(parent)
        self.editable = editable
        # The shape types drawn and edited here, or None for all. Other shapes are drawn but cannot be picked,
        # and the tools for them pan instead: the views of recordings take points only.
        self.shape_types = shape_types
        self.setScene(QGraphicsScene(self))
        self.pixmap_item = QGraphicsPixmapItem()
        self.pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self.pixmap_item)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor(40, 40, 40))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.horizontalScrollBar().valueChanged.connect(self.viewChanged)
        self.verticalScrollBar().valueChanged.connect(self.viewChanged)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            # Dragging or clicking a scroll bar, scroll wheel or keys: announced once the value has moved.
            bar.actionTriggered.connect(lambda action: QTimer.singleShot(0, self.userMovedView.emit))

        self.shapes = []
        self.selected = []
        self.mode = 'edit'
        self.show_shapes = True
        self.fill = False
        self.color_for = lambda label: QColor(0, 255, 0)
        self.is_visible = lambda index, shape: True
        self.drawing = []
        self.cursor_pos = None
        self.hover = None  # (shape index, vertex index or None)
        self.image_size = None
        self._drag = None
        self._fitted = False

    # ------------------------------------------------------------------------------- image & view
    def set_image(self, image, scale=1.0):
        """Show a QImage (or None). Keeps the zoom and position when the size is unchanged.

        `scale` shows a reduced image (a video frame decoded at half size) at full size, so shapes in
        full-image coordinates still fall in place.
        """
        size = None if image is None else (round(image.width() * scale), round(image.height() * scale))
        self.pixmap_item.setPixmap(QPixmap() if image is None else QPixmap.fromImage(image))
        self.pixmap_item.setScale(scale)
        if size != self.image_size:
            self.image_size = size
            self.scene().setSceneRect(QRectF(0, 0, *(size or (1, 1))))
            self._fitted = False
        if not self._fitted and size and self.viewport().width() > 1:
            self.fit_window()
        self.viewport().update()

    def scale_factor(self):
        return self.transform().m11()

    def _set_scale(self, scale):
        scale = max(MIN_SCALE, min(MAX_SCALE, scale))
        self.setTransform(self.transform().fromScale(scale, scale))
        self.viewChanged.emit()

    def zoom_by(self, factor, at=None):
        """Zoom about a viewport point (the cursor), or about the middle of the view."""
        at = self.viewport().rect().center() if at is None else at
        anchor = self.mapToScene(at)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self._set_scale(self.scale_factor() * factor)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        drift = self.mapFromScene(anchor) - at
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + drift.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + drift.y())
        self.viewChanged.emit()
        self.userMovedView.emit()

    def zoom_original(self):
        self._set_scale(1.0)
        self.userMovedView.emit()

    def fit_window(self):
        if self.image_size:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._fitted = True
            self.viewChanged.emit()

    def fit_width(self):
        if self.image_size:
            self._set_scale(self.viewport().width() / self.image_size[0])
            self.userMovedView.emit()

    def view_state(self):
        return self.scale_factor(), self.mapToScene(self.viewport().rect().center())

    def set_view_state(self, state):
        scale, center = state
        if abs(self.scale_factor() - scale) > 1e-9 * max(scale, 1e-9):
            self.setTransform(self.transform().fromScale(scale, scale))
        self.centerOn(center)
        self._fitted = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._fitted and self.image_size:
            self.fit_window()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_by(1.25 ** (event.angleDelta().y() / 120), event.position().toPoint())
            event.accept()
        else:
            super().wheelEvent(event)

    # ------------------------------------------------------------------------------- shapes
    def set_shapes(self, shapes):
        self.shapes = shapes
        self.selected = [i for i in self.selected if i < len(shapes)]
        self.hover = None
        self.viewport().update()

    def select(self, indices):
        indices = [i for i in dict.fromkeys(indices) if 0 <= i < len(self.shapes)]
        if indices != self.selected:
            self.selected = indices
            self.selectionChanged.emit()
        self.viewport().update()

    def set_mode(self, mode):
        self.mode = mode
        self.drawing = []
        self._drag = None
        if mode != 'edit':
            self.select([])
        self._update_cursor()
        self.viewport().update()

    def _visible_indices(self):
        if not self.show_shapes:
            return []
        return [i for i, shape in enumerate(self.shapes) if self.is_visible(i, shape)]

    def draws(self, mode):
        """Whether a drawing tool draws here (otherwise its clicks pan)."""
        return self.editable and mode != 'edit' and (self.shape_types is None or mode in self.shape_types)

    def _editable_shape(self, index):
        return 0 <= index < len(self.shapes) and (self.shape_types is None
                                                  or self.shapes[index].get('shape_type') in self.shape_types)

    def _pickable_indices(self):
        """The visible shapes that can be picked, moved and reshaped here."""
        return [i for i in self._visible_indices() if self._editable_shape(i)]

    def _epsilon(self):
        return EPSILON / max(self.scale_factor(), 1e-6)

    def _clamp(self, point):
        if not self.image_size:
            return point
        width, height = self.image_size
        return QPointF(min(max(point.x(), 0.0), width - 1.0), min(max(point.y(), 0.0), height - 1.0))

    def vertex_at(self, pos):
        """(shape, vertex) of the handle under pos: selected shapes first, then the topmost."""
        epsilon = self._epsilon()
        visible = self._pickable_indices()
        order = [i for i in self.selected if i in visible] + [i for i in reversed(visible) if i not in self.selected]
        for index in order:
            for vertex, point in enumerate(points_of(self.shapes[index])):
                if _distance(point, pos) <= epsilon:
                    return index, vertex
        return None

    def circle_edge_at(self, pos):
        """The circle whose outline passes under pos (for resizing), closest first."""
        epsilon = self._epsilon()
        best = None
        for index in self._pickable_indices():
            shape = self.shapes[index]
            if shape.get('shape_type') != 'circle' or len(shape.get('points', [])) < 2:
                continue
            centre = points_of(shape)[0]
            gap = abs(_distance(centre, pos) - circle_radius(shape['points']))
            if gap <= epsilon and (best is None or gap < best[1]):
                best = (index, gap)
        return None if best is None else best[0]

    def edge_at(self, pos, indices=None):
        """(shape, insert position, point) on a polygon or line strip outline under pos."""
        epsilon = self._epsilon()
        for index in (indices if indices is not None else reversed(self._pickable_indices())):
            shape = self.shapes[index]
            kind = shape.get('shape_type')
            if kind not in ('polygon', 'linestrip', 'line'):
                continue
            points = points_of(shape)
            pairs = list(zip(points, points[1:])) + ([(points[-1], points[0])] if kind == 'polygon' else [])
            for segment, (a, b) in enumerate(pairs):
                nearest, distance = _segment_projection(pos, a, b)
                if distance <= epsilon:
                    return index, segment + 1, nearest
        return None

    def _contains(self, shape, pos):
        kind = shape.get('shape_type')
        points = points_of(shape)
        if not points:
            return False
        epsilon = self._epsilon()
        if kind == 'point':
            return _distance(points[0], pos) <= max(epsilon, POINT_RADIUS / self.scale_factor())
        if kind in ('line', 'linestrip'):
            return any(_segment_projection(pos, a, b)[1] <= epsilon for a, b in zip(points, points[1:]))
        return shape_path(shape).contains(pos)

    def shape_at(self, pos):
        """The smallest visible shape under pos, so a cell inside the nest outline wins over it."""
        hits = [i for i in self._pickable_indices() if self._contains(self.shapes[i], pos)]
        return min(hits, key=lambda i: (shape_area(self.shapes[i]), -i)) if hits else None

    # ------------------------------------------------------------------------------- painting
    def drawForeground(self, painter, rect):
        if not self.image_size:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = max(self.scale_factor(), 1e-6)
        if self.show_shapes:
            for index in self._visible_indices():
                self._paint_shape(painter, index, scale)
        if self.drawing:
            self._paint_drawing(painter, scale)

    def _pen(self, color, width):
        pen = QPen(color, width)
        pen.setCosmetic(True)
        return pen

    def _paint_shape(self, painter, index, scale):
        shape = self.shapes[index]
        color = QColor(self.color_for(shape.get('label')))
        selected = index in self.selected
        hovered = self.hover is not None and self.hover[0] == index
        painter.setPen(self._pen(QColor(255, 255, 255) if selected else color, 3 if selected or hovered else 2))
        fill = QColor(color)
        fill.setAlpha(110 if selected else 50)
        painter.setBrush(QBrush(fill) if (self.fill or selected) else Qt.BrushStyle.NoBrush)
        points = points_of(shape)
        if shape.get('shape_type') == 'point':
            if points:
                painter.setBrush(QBrush(color))
                radius = POINT_RADIUS / scale * (1.4 if selected or hovered else 1.0)
                painter.drawEllipse(points[0], radius, radius)
        else:
            if shape.get('shape_type') in ('line', 'linestrip'):
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shape_path(shape))
        if selected or hovered:
            self._paint_vertices(painter, index, points, color, scale)

    def _paint_vertices(self, painter, index, points, color, scale):
        size = HANDLE / scale
        for vertex, point in enumerate(points):
            hot = self.hover == (index, vertex)
            painter.setPen(self._pen(QColor(0, 0, 0), 1))
            painter.setBrush(QBrush(QColor(255, 255, 255) if hot else color))
            half = size * (1.6 if hot else 1.0)
            painter.drawRect(QRectF(point.x() - half, point.y() - half, 2 * half, 2 * half))

    def _paint_drawing(self, painter, scale):
        points = list(self.drawing) + ([self.cursor_pos] if self.cursor_pos is not None else [])
        painter.setPen(self._pen(QColor(0, 255, 0), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.mode == 'circle' and len(points) >= 2:
            radius = _distance(points[0], points[1])
            painter.drawEllipse(points[0], radius, radius)
            painter.drawLine(points[0], points[1])
        elif self.mode == 'rectangle' and len(points) >= 2:
            painter.drawRect(QRectF(points[0], points[1]).normalized())
        elif len(points) >= 2:
            for a, b in zip(points, points[1:]):
                painter.drawLine(a, b)
        size = HANDLE / scale
        for i, point in enumerate(self.drawing):
            closing = (i == 0 and self.mode == 'polygon' and len(self.drawing) >= 3 and self.cursor_pos is not None
                       and _distance(point, self.cursor_pos) <= self._epsilon())
            painter.setBrush(QBrush(QColor(255, 255, 255) if closing else QColor(0, 255, 0)))
            half = size * (2 if closing else 1)
            painter.drawRect(QRectF(point.x() - half, point.y() - half, 2 * half, 2 * half))

    # ------------------------------------------------------------------------------- drawing
    def _finish(self, points):
        kind = self.mode
        points = [p for i, p in enumerate(points) if i == 0 or _distance(p, points[i - 1]) > 1e-6]
        self.drawing = []
        self.viewport().update()
        if len(points) >= MIN_POINTS[kind]:
            self.shapeDrawn.emit(kind, [(p.x(), p.y()) for p in points])

    def finish_drawing(self):
        """Close the polygon or line strip being drawn (Enter or double-click)."""
        if self.mode in ('polygon', 'linestrip') and len(self.drawing) >= MIN_POINTS[self.mode]:
            self._finish(self.drawing)

    def undo_last_point(self):
        if self.drawing:
            self.drawing.pop()
            self.viewport().update()
            return True
        return False

    def cancel_drawing(self):
        if self.drawing:
            self.drawing = []
            self.viewport().update()
            return True
        return False

    # ------------------------------------------------------------------------------- mouse
    def _scene_pos(self, event):
        return self.mapToScene(event.position().toPoint())

    def mousePressEvent(self, event):
        pos = self._scene_pos(event)
        self.setFocus()
        idle_tool = event.button() == Qt.MouseButton.LeftButton and self.mode != 'edit' and not self.draws(self.mode)
        if event.button() == Qt.MouseButton.MiddleButton or not self.editable or not self.image_size or idle_tool:
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
                self._start_pan(event)
            return
        if event.button() == Qt.MouseButton.RightButton:
            if self.mode == 'edit':
                hit = self.shape_at(pos)
                if hit is not None and hit not in self.selected:
                    self.select([hit])
            self.contextMenuRequested.emit(event.globalPosition().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.mode == 'edit':
            self._press_edit(event, pos)
        else:
            self._press_draw(pos)

    def _press_draw(self, pos):
        point = self._clamp(pos)
        if self.mode == 'point':
            self.drawing = [point]
            self._finish(self.drawing)
        elif self.mode in TWO_POINT_SHAPES:
            if not self.drawing:
                self.drawing = [point]
                self._drag = {'kind': 'draw', 'start': point}
            else:
                self._finish([self.drawing[0], point])
        elif self.mode == 'polygon':
            if len(self.drawing) >= 3 and _distance(self.drawing[0], point) <= self._epsilon():
                self._finish(self.drawing)
            else:
                self.drawing.append(point)
        elif self.mode == 'linestrip':
            self.drawing.append(point)
        self.viewport().update()

    def _press_edit(self, event, pos):
        additive = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        before = deepcopy(self.shapes)
        vertex = self.vertex_at(pos)
        if vertex is not None and not additive:
            index, number = vertex
            if index not in self.selected:
                self.select([index])
            kind = self.shapes[index].get('shape_type')
            if kind == 'circle' and number == 0:
                self._drag = {'kind': 'move', 'last': pos, 'before': before, 'moved': False, 'indices': [index]}
            else:
                self._drag = {'kind': 'vertex', 'index': index, 'vertex': number, 'before': before, 'moved': False}
            return
        ring = None if additive else self.circle_edge_at(pos)
        hit = self.shape_at(pos)
        if ring is not None and (hit is None or hit == ring or hit not in self.selected):
            if ring not in self.selected:
                self.select([ring])
            self._drag = {'kind': 'vertex', 'index': ring, 'vertex': 1, 'before': before, 'moved': False}
            return
        if hit is None:
            if not additive:
                self.select([])
            self._start_pan(event)
            return
        if additive:
            self.select([i for i in self.selected if i != hit] if hit in self.selected else self.selected + [hit])
            return
        kind = self.shapes[hit].get('shape_type')
        if hit in self.selected or kind in MOVE_ON_FIRST_DRAG:
            if hit not in self.selected:
                self.select([hit])
            indices = [i for i in self.selected if self._editable_shape(i)]
            self._drag = {'kind': 'move', 'last': pos, 'before': before, 'moved': False, 'indices': indices}
        else:
            # An unselected polygon or rectangle: a click selects it, a drag pans.
            self._drag = {'kind': 'pick', 'index': hit, 'origin': event.position(),
                          'scroll': (self.horizontalScrollBar().value(), self.verticalScrollBar().value())}

    def _start_pan(self, event):
        self._drag = {'kind': 'pan', 'origin': event.position(),
                      'scroll': (self.horizontalScrollBar().value(), self.verticalScrollBar().value())}
        self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def _pan_to(self, drag, event):
        delta = event.position() - drag['origin']
        self.horizontalScrollBar().setValue(int(drag['scroll'][0] - delta.x()))
        self.verticalScrollBar().setValue(int(drag['scroll'][1] - delta.y()))
        self.userMovedView.emit()

    def mouseMoveEvent(self, event):
        pos = self._scene_pos(event)
        self.cursor_pos = self._clamp(pos) if self.mode != 'edit' else pos
        drag = self._drag
        if drag is None:
            self._update_hover(pos)
        elif drag['kind'] == 'pan':
            self._pan_to(drag, event)
        elif drag['kind'] == 'pick':
            if (event.position() - drag['origin']).manhattanLength() > 4:
                drag['kind'] = 'pan'
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                self._pan_to(drag, event)
        elif drag['kind'] == 'vertex':
            point = self._clamp(pos)
            self.shapes[drag['index']]['points'][drag['vertex']] = [point.x(), point.y()]
            drag['moved'] = True
        elif drag['kind'] == 'move':
            self._move_selected(pos - drag['last'], drag['indices'])
            drag['last'] = pos
            drag['moved'] = True
        self._emit_status(pos)
        self.viewport().update()

    def _move_selected(self, delta, indices):
        """Move shapes together, stopping at the image edge."""
        if not self.image_size or not indices:
            return
        xs = [x for i in indices for x, _ in self.shapes[i]['points']]
        ys = [y for i in indices for _, y in self.shapes[i]['points']]
        width, height = self.image_size
        dx = min(max(delta.x(), -min(xs)), width - 1 - max(xs))
        dy = min(max(delta.y(), -min(ys)), height - 1 - max(ys))
        for index in indices:
            self.shapes[index]['points'] = [[x + dx, y + dy] for x, y in self.shapes[index]['points']]

    def mouseReleaseEvent(self, event):
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if drag['kind'] == 'draw':
            point = self._clamp(self._scene_pos(event))
            if self.drawing and _distance(point, drag['start']) * self.scale_factor() > EPSILON:
                self._finish([drag['start'], point])
        elif drag['kind'] == 'pick':
            self.select([drag['index']])
        elif drag['kind'] in ('vertex', 'move') and drag['moved']:
            self.edited.emit(drag['before'])
        self._update_cursor()
        self.viewport().update()

    def mouseDoubleClickEvent(self, event):
        if not self.editable or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = self._scene_pos(event)
        if self.mode in ('polygon', 'linestrip'):
            self.finish_drawing()
        elif self.mode == 'edit':
            edge = self.edge_at(pos)
            if edge is not None and self.shapes[edge[0]].get('shape_type') != 'line':
                self.insert_vertex(*edge)
            elif self.shape_at(pos) is not None:
                self.select([self.shape_at(pos)])
                self.labelEditRequested.emit()
        # Other drawing modes ignore the second click of a double-click: it would repeat the first.

    def leaveEvent(self, event):
        self.cursor_pos = None
        if self.hover is not None:
            self.hover = None
            self.viewport().update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------------------- vertices
    def insert_vertex(self, index, position, point):
        before = deepcopy(self.shapes)
        self.shapes[index]['points'].insert(position, [point.x(), point.y()])
        self.select([index])
        self.hover = (index, position)
        self.edited.emit(before)

    def add_point_to_edge(self):
        """LabelMe's Add Point to Edge: insert a vertex where the cursor is on an outline."""
        if self.cursor_pos is None:
            return False
        edge = self.edge_at(self.cursor_pos, indices=self.selected or None)
        if edge is None or self.shapes[edge[0]].get('shape_type') == 'line':
            return False
        self.insert_vertex(*edge)
        return True

    def remove_hovered_vertex(self):
        """LabelMe's Remove Selected Point: delete the vertex under the cursor, keeping a valid shape."""
        if self.hover is None or self.hover[1] is None:
            return False
        index, vertex = self.hover
        shape = self.shapes[index]
        if shape.get('shape_type') not in ('polygon', 'linestrip') or len(shape['points']) <= MIN_POINTS[shape['shape_type']]:
            return False
        before = deepcopy(self.shapes)
        del shape['points'][vertex]
        self.hover = None
        self.edited.emit(before)
        self.viewport().update()
        return True

    def nudge(self, dx, dy):
        indices = [i for i in self.selected if self._editable_shape(i)]
        if not indices:
            return
        before = deepcopy(self.shapes)
        self._move_selected(QPointF(dx, dy), indices)
        self.edited.emit(before)
        self.viewport().update()

    # ------------------------------------------------------------------------------- hover & keys
    def _update_hover(self, pos):
        hover = None
        if self.editable and self.mode == 'edit':
            vertex = self.vertex_at(pos)
            if vertex is not None:
                hover = vertex
            else:
                ring = self.circle_edge_at(pos)
                hit = self.shape_at(pos)
                hover = (ring if ring is not None else hit, None) if (ring is not None or hit is not None) else None
        if hover != self.hover:
            self.hover = hover
            self.viewport().update()
        self._update_cursor(pos)

    def _update_cursor(self, pos=None):
        if self.draws(self.mode):
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        elif self.hover is not None and self.hover[1] is not None:
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        elif self.hover is not None:
            self.viewport().setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def _emit_status(self, pos):
        text = f'x {pos.x():.0f}, y {pos.y():.0f}   zoom {self.scale_factor() * 100:.0f}%'
        if self.hover is not None and self.hover[0] < len(self.shapes):
            shape = self.shapes[self.hover[0]]
            text += f'   {shape.get("label")}'
            if shape.get('group_id') is not None:
                text += f' (group {shape["group_id"]})'
            if shape.get('shape_type') == 'circle' and len(shape.get('points', [])) >= 2:
                text += f', radius {circle_radius(shape["points"]):.1f} px'
        self.statusChanged.emit(text)

    def keyPressEvent(self, event):
        key = event.key()
        if self.editable and self.drawing:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.finish_drawing()
                return
            if key == Qt.Key.Key_Escape:
                self.cancel_drawing()
                return
        if self.editable and key == Qt.Key.Key_Escape:
            self.escapePressed.emit()
            return
        arrows = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if self.editable and self.mode == 'edit' and self.selected and key in arrows:
            step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            self.nudge(arrows[key][0] * step, arrows[key][1] * step)
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):
        event.accept()  # the right-button press already asked for the menu
