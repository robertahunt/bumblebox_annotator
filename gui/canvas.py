"""
Image canvas with zoom, pan, and annotation capabilities
"""

from core.categories import (CATEGORIES, BROOD_ANNOTATION_CATEGORIES, CATEGORY_COLORS,
                             MASK_ATTRIBUTES, category_label)
from gui.category_menu import add_category_menu_actions

import copy
import numpy as np
import math
from PyQt6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
                             QGraphicsTextItem, QMenu, QGraphicsRectItem,
                             QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem,
                             QGraphicsPolygonItem, QGraphicsPathItem,
                             QWidget, QHBoxLayout, QPushButton, QLabel)
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF, QTimer
from PyQt6.QtGui import (QPixmap, QImage, QPen, QBrush, QColor, QPainter,
                        QTransform, QCursor, QPolygonF, QPainterPath, QFont, QAction)
from pathlib import Path
import cv2
import time
from core.mask_editing import enclosed_mask_region
from core.mask_geometry import (WHOLE_ARRAY, MaskGeometry, MaskGeometryCache, measure_mask,
                                write_mask_into)
from core.instance_colors import contrasting_instance_colors, random_vivid_color, vivid_color
from gui.keypoint_layer import KeypointLayer
from gui.magnifier import CursorViews
from gui.mask_overlay import MaskOverlayItem, premultiplied_argb
from PyQt6 import sip
from core import keypoints as keypoints_module


_UNMEASURED = object()  # the edit buffer has changed since it was last measured


class OutwardBBoxRectItem(QGraphicsRectItem):
    """BBox rectangle whose painted stroke stays outside the stored rectangle."""

    def boundingRect(self):
        pen = self.pen()
        margin = pen.widthF() if pen.style() != Qt.PenStyle.NoPen else 0
        return self.rect().adjusted(-margin, -margin, margin, margin)

    def paint(self, painter, option, widget=None):
        pen = self.pen()
        painter.setPen(pen)
        painter.setBrush(self.brush())

        width = pen.widthF()
        if width <= 0 or pen.style() == Qt.PenStyle.NoPen:
            painter.drawRect(self.rect())
            return

        # QGraphicsRectItem normally centers the stroke on rect(). Expanding the
        # painted rect by half the pen width makes the stroke's inner edge match
        # rect(), so the true bbox pixels are not covered by the line.
        visual_rect = self.rect().adjusted(-width / 2, -width / 2,
                                           width / 2, width / 2)
        painter.drawRect(visual_rect)


class ImageCanvas(QGraphicsView):
    """Image canvas with zoom, pan, and annotation capabilities"""
    
    point_clicked = pyqtSignal(int, int, bool)  # x, y, is_positive
    box_drawn = pyqtSignal(int, int, int, int)  # x1, y1, x2, y2
    annotation_changed = pyqtSignal()
    view_only_blocked = pyqtSignal()  # input that would change a frame which may only be viewed
    masks_visibility_changed = pyqtSignal(bool)  # Signal when mask visibility changes
    bboxes_visibility_changed = pyqtSignal(bool)  # Signal when bbox visibility changes
    instance_visibility_changed = pyqtSignal(int, str, bool)  # instance_id, category, visible
    bee_visibility_changed = pyqtSignal(int)  # focal bee ID, or 0 for all bees
    instance_visibility_toggle_blocked = pyqtSignal(int, str)  # instance_id, category
    instance_selected = pyqtSignal(int, str)  # instance_id, category
    brush_size_step_requested = pyqtSignal(int)  # +1 larger, -1 smaller
    brush_size_unit_step_requested = pyqtSignal(int)  # exact +1 larger, -1 smaller
    brush_eraser_toggle_requested = pyqtSignal()
    instance_switch_tap_progress = pyqtSignal(int, str, int)  # instance_id, category, taps remaining
    new_instance_requested = pyqtSignal(str)  # category
    measurement_line_completed = pyqtSignal(float)  # source-image pixel length
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        # Setup view
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#303030"))
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        
        # Image
        self.image_item = None
        self.current_image = None
        self.image_path = None
        # Called with no arguments after each image is shown. Loading an image clears the scene, so a layer
        # drawn over every frame (gui/brood_map_overlay.py) adds its items again here.
        self.image_loaded_hooks = []

        # Tool state
        self.current_tool = 'pan'
        self.brush_size = 10
        self.mask_opacity = 64  # Default opacity for masks (0-255) - 25%
        
        # Annotation type - determines which category is being added
        self.current_annotation_type = 'bee'
        
        # Separate instance-ID arrays allow masks from different categories to overlap.
        for _, attribute in MASK_ATTRIBUTES:
            setattr(self, attribute, None)
        
        # Legacy compatibility: provide combined view of all masks (readonly, dynamically generated)
        self._combined_mask_cache = None
        self._combined_mask_dirty = True
        
        self.mask_items = []  # List of QGraphicsPixmapItem for visualization
        self.mask_colors = {}  # Dict mapping instance_id -> (r,g,b) color
        self.distinct_bee_colors_enabled = True
        self._bee_display_colors = {}
        self._bee_color_preferences = {}
        self._bee_color_context = None
        self.next_mask_id = 1  # Counter for assigning unique IDs
        self.selected_mask_idx = -1
        self.selected_instance_category = None
        self.masks_visible = True  # Track mask visibility state
        self.label_items = []  # List of QGraphicsTextItem for instance labels
        self._labels = {}  # {(instance ID, category): ((x, y, colour), its item in label_items)}
        self.labels_visible = True  # Track label visibility state
        self.labels_visible_before_hiding = True  # Remember label state while masks are toggled off
        self.aruco_label_items = []  # List of QGraphicsTextItem for ArUco labels
        self.aruco_labels_visible = False
        self.aruco_instance_labels = {}  # Dict mapping instance_id -> ArUco ID
        self.annotation_metadata = {}  # Dict mapping instance_id -> metadata dict (for marker data, etc.)
        
        # Annotation type visibility and colors
        self.annotation_type_colors = {'bee': None, **CATEGORY_COLORS}
        self.annotation_type_visibility = {cat: cat == 'bee' for cat in CATEGORIES}
        
        # Performance optimization: cache instance IDs and mask geometry
        self._cached_instance_ids = None  # Cached sorted list of instance IDs
        self._geometry_cache = MaskGeometryCache()
        
        # Editing isolation - temporary mask for current edit
        self.editing_mask = None  # Binary H×W mask for instance being edited
        self.editing_instance_id = -1  # ID of instance being edited
        self.editing_instance_category = None
        self._editing_started_with_pixels = False
        # The instance being edited, drawn above the others from the edit buffer by a second
        # in-place layer. _edit_overlay_shows says it currently pictures an edit.
        self.edit_overlay = None
        self._edit_overlay_shows = False
        self.editing_bbox_item = None  # Visualization item for active editing bbox
        # The coloured masks of finished instances: one layer drawn from an array that is changed in
        # place (gui/mask_overlay.py). _overlay_current says its pixels match the masks; rectangles
        # where they no longer do, after an edit, wait in _stale_overlay_regions for the next redraw.
        self.mask_overlay = None
        self._overlay_current = False
        self._stale_overlay_regions = []
        self._overlay_painted_with = None  # _overlay_inputs() when the overlay was last painted
        self._outline_paths = {}  # {(category, instance ID): (its measurement, its traced outline)}
        self._is_actively_drawing = False  # Flag to skip expensive updates during drawing
        self.brush_history_limit = 10
        self.brush_undo_stack = []
        self.brush_redo_stack = []
        self._brush_step_active = False
        self._brush_step_start_snapshot = None
        self.brush_bbox_guard_extra_padding = 80
        self.brush_bbox_guard_max_padding = 240
        self.brush_cursor_preview_enabled = True
        self.brush_cursor_items = []
        self._last_brush_cursor_pos = None
        self._brush_cursor_style = None
        self._brush_cursor_timer = QTimer(self)
        self._brush_cursor_timer.setSingleShot(True)
        self._brush_cursor_timer.setInterval(16)
        self._brush_cursor_timer.timeout.connect(self._flush_brush_cursor_preview)
        self._switch_tap_required = 3
        self._switch_tap_max_interval_seconds = 0.8
        self._switch_tap_candidate = None
        self._switch_tap_count = 0
        self._switch_tap_last_time = 0.0
        self._pending_switch_tap = None
        self._tap_move_tolerance_px = 8.0
        
        # Throttling for brush/eraser to improve performance
        self._pending_viz_update = False  # Flag indicating viz update is pending
        self._dirty_region = None  # Union of stroke bounds, not a full-image boolean array
        self._viz_update_timer = QTimer()
        self._viz_update_timer.setSingleShot(True)
        self._viz_update_timer.setInterval(16)  # ~60fps max update rate
        self._viz_update_timer.timeout.connect(self._flush_pending_viz_update)
        
        # SAM2 prompts
        self.positive_points = []  # List of (x, y) tuples
        self.negative_points = []  # List of (x, y) tuples
        self.prompt_items = []  # List of graphics items for visualization
        self.active_sam2_mask_idx = -1  # Index of mask being edited with SAM2 prompts
        
        # Selection marker. The variable name is kept for compatibility with
        # the existing selection cleanup/show-hide paths.
        self.selection_border_item = None
        
        # Drawing state
        self.is_drawing = False
        self.drawing_start = None
        self.temp_item = None
        
        # Inference box (for box inference mode)
        self.inference_box_rect = None  # QRectF or None
        self.inference_box_item = None  # QGraphicsRectItem
        self.inference_box_handles = []  # Corner/edge handle items
        self.dragging_box = False
        self.dragging_handle = None  # 'tl', 'tr', 'bl', 'br', 'move'
        self.drag_offset = None
        
        # View toggles
        self.show_segmentations = True  # Whether to show segmentation masks
        self.show_bboxes = False  # Whether to show bounding boxes
        self.hidden_instance_keys = set()  # Per-frame individual object display toggles
        self.hidden_bbox_instance_ids = set()  # Legacy alias for older bbox-only paths
        self._space_restore_visibility = None  # Previous layer state for Space overlay toggle
        self._view_restore_token = 0  # Guards stale queued fit/restore callbacks
        
        # Bbox editing (for bbox annotation mode)
        self.bbox_items_map = {}  # Dict mapping mask_id -> QGraphicsRectItem
        self.drawing_new_bbox = False  # Whether currently drawing a new bbox
        self.selected_bbox_id = None  # ID of currently selected bbox
        self.bbox_handles = []  # Corner handle items for selected bbox
        self.dragging_bbox = False
        self.dragging_bbox_handle = None  # 'tl', 'tr', 'bl', 'br', 'move'
        self.bbox_drag_offset = None
        self.bbox_original_rect = None  # Original rect before editing

        # Temporary per-frame polygons that protect pixels from brush/eraser
        # strokes. These are editing guides, not exported annotations.
        self.no_draw_zone_polygons = []
        self.no_draw_zone_items = []
        self.no_draw_zone_mask = None
        self.no_draw_polygon_points = []
        self.no_draw_preview_item = None

        # Physical measurement. The scale is video-level state supplied by the
        # main window; measurement graphics are temporary and never exported.
        self.pixels_per_cm = None
        self.measurement_start = None
        self.measurement_end = None
        self.measurement_line_item = None
        self.measurement_label_item = None
        self.bbox_dimension_label_item = None
        self.polygon_dimension_label_item = None
        self._last_no_draw_cursor_pos = None
        
        # Undo/redo
        self.history = []
        self.history_idx = -1
        
        self.zoom_factor = 1.0
        
        # Enable focus to receive keyboard events
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._create_brush_size_overlay()
        
        # Optional keypoints: inactive until a project keypoint config is set.
        self.keypoint_layer = KeypointLayer(self)

        # A close-up and a zoomed-out view of the image around the cursor, in the top-left corner.
        self.cursor_views = CursorViews(self)
        # A frame outside an assignment can be looked at but not changed.
        self.view_only = False
        self._view_only_label = QLabel('View only: not one of your assigned frames', self.viewport())
        self._view_only_label.setStyleSheet(
            'background: rgba(40, 40, 40, 215); color: #ffd966; padding: 4px 10px;'
            ' border-radius: 4px; font-weight: bold;')
        self._view_only_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._view_only_label.hide()
        self.magnifier = self.cursor_views.magnifier
        self.overview = self.cursor_views.overview

    VIEWING_TOOLS = frozenset({'pan', 'measure'})

    @property
    def editing_mask(self):
        """The edit buffer: a binary H x W mask of the instance being edited, or None.

        Whoever takes it from outside may write into it, so its kept measurements are dropped on
        every access here. The canvas itself reads self._editing_mask and says when it wrote.
        """
        self._edit_buffer_changed()
        return self._editing_mask

    @editing_mask.setter
    def editing_mask(self, mask):
        self._editing_mask = mask
        self._edit_buffer_changed()

    def _edit_buffer_changed(self):
        self._edit_bbox_memo = self._edit_geometry_memo = _UNMEASURED

    def _edit_bbox(self):
        """(x, y, width, height) around the edit buffer's pixels, or None if it has none.

        Reading a 4056 x 3040 buffer to find this takes about a millisecond and a click used to do
        it a dozen times over; now it is read once after each change.
        """
        if self._edit_bbox_memo is _UNMEASURED:
            self._edit_bbox_memo = self.get_mask_bbox(self._editing_mask)
        return self._edit_bbox_memo

    def _edit_geometry(self):
        """Area, bounding box and centroid of the edit buffer, measured once after each change."""
        if self._edit_geometry_memo is _UNMEASURED:
            bbox = self._edit_bbox()
            self._edit_geometry_memo = (MaskGeometry() if bbox is None
                                        else measure_mask(self._editing_mask, bbox=bbox))
        return self._edit_geometry_memo

    def set_view_only(self, view_only):
        """Let the frame be looked at but not changed: editing tools ignore the mouse and keys."""
        self.view_only = bool(view_only)
        self._view_only_label.setVisible(self.view_only)
        self._place_view_only_label()

    def _place_view_only_label(self):
        label = self._view_only_label
        label.adjustSize()
        label.move(max(0, (self.viewport().width() - label.width()) // 2), 8)
        label.raise_()

    def keyPressEvent(self, event):
        """Handle key press events"""
        if not self.view_only and self.current_tool == 'keypoint' and self.keypoint_layer.handle_key(event):
            event.accept()
            return
        if not self.view_only and self.current_tool == 'no_draw_zone':
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._finish_no_draw_polygon()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Backspace:
                self._undo_no_draw_polygon_point()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                self._cancel_no_draw_polygon()
                event.accept()
                return

        if event.key() == Qt.Key.Key_Space:
            if event.isAutoRepeat():
                event.accept()
                return

            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.toggle_selected_instance_visibility()
            else:
                self.toggle_annotation_overlays()
            event.accept()
        elif (event.modifiers() & Qt.KeyboardModifier.ControlModifier and
              event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal) and
              not event.isAutoRepeat()):
            self.zoom_in()
            event.accept()
        elif (event.modifiers() & Qt.KeyboardModifier.ControlModifier and
              event.key() in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore) and
              not event.isAutoRepeat()):
            self.zoom_out()
            event.accept()
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal) and not event.isAutoRepeat():
            self.brush_size_step_requested.emit(1)
            event.accept()
        elif event.key() in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore) and not event.isAutoRepeat():
            self.brush_size_step_requested.emit(-1)
            event.accept()
        elif event.key() == Qt.Key.Key_F and not event.isAutoRepeat():
            # Fit image to window (reset zoom)
            self.fit_to_window()
        else:
            super().keyPressEvent(event)
    
    def keyReleaseEvent(self, event):
        """Handle key release events"""
        if event.key() == Qt.Key.Key_Space:
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def _create_brush_size_overlay(self):
        """Create floating +/- brush-size controls over the viewport."""
        self._brush_size_overlay = QWidget(self.viewport())
        self._brush_size_overlay.setObjectName("brushSizeOverlay")
        self._brush_size_overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._brush_size_overlay.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self._brush_size_overlay)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self._brush_decrease_button = self._create_brush_size_button("-", -1)
        self._brush_increase_button = self._create_brush_size_button("+", 1)
        layout.addWidget(self._brush_decrease_button)
        layout.addWidget(self._brush_increase_button)

        self._brush_size_overlay.setStyleSheet("""
            QWidget#brushSizeOverlay {
                background-color: rgba(30, 34, 42, 190);
                border: 1px solid rgba(255, 255, 255, 80);
                border-radius: 8px;
            }
            QPushButton {
                background-color: rgba(255, 255, 255, 235);
                border: 1px solid rgba(20, 24, 30, 120);
                border-radius: 5px;
                color: rgb(20, 24, 30);
                font-size: 22px;
                font-weight: 700;
                min-width: 36px;
                max-width: 36px;
                min-height: 34px;
                max-height: 34px;
            }
            QPushButton:hover {
                background-color: rgb(255, 246, 170);
            }
            QPushButton:pressed {
                background-color: rgb(238, 221, 94);
            }
        """)
        self._brush_size_overlay.adjustSize()
        self._position_brush_size_overlay()
        # Brush size only matters for Brush/Eraser; elsewhere the buttons look like zoom.
        self._brush_size_overlay.setVisible(self.current_tool in ('brush', 'eraser'))

    def _create_brush_size_button(self, label, direction):
        button = QPushButton(label, self._brush_size_overlay)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setToolTip("Brush size: smaller by 1" if direction < 0 else "Brush size: larger by 1")
        button.clicked.connect(lambda checked=False, step=direction: self._request_brush_size_step(step))
        return button

    def _request_brush_size_step(self, direction):
        self.brush_size_unit_step_requested.emit(direction)
        self.setFocus()

    def _position_brush_size_overlay(self):
        if not hasattr(self, '_brush_size_overlay') or self._brush_size_overlay is None:
            return
        self._brush_size_overlay.adjustSize()
        viewport_rect = self.viewport().rect()
        x = int((viewport_rect.width() - self._brush_size_overlay.width()) / 2 + 110)
        y = int(viewport_rect.height() - self._brush_size_overlay.height() - 24)
        x = max(8, min(x, viewport_rect.width() - self._brush_size_overlay.width() - 8))
        y = max(8, y)
        self._brush_size_overlay.move(x, y)
        self._brush_size_overlay.raise_()

    def _clear_brush_cursor_preview(self):
        """Remove the brush footprint cursor from the scene."""
        self._brush_cursor_timer.stop()
        for item in getattr(self, 'brush_cursor_items', []):
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                pass
        self.brush_cursor_items = []
        self._brush_cursor_style = None

    def _brush_cursor_preview_should_show(self):
        return (
            self.brush_cursor_preview_enabled and
            self.current_tool in {'brush', 'eraser'} and
            self.current_image is not None
        )

    def _set_default_cursor_for_current_tool(self):
        """Set the native cursor for the active tool."""
        if self.current_tool == 'pan':
            shape = Qt.CursorShape.OpenHandCursor
        elif self.current_tool in {
            'sam2_prompt',
            'brush',
            'eraser',
            'sam2_box',
            'inference_box',
            'bbox',
            'no_draw_zone',
            'measure'
        }:
            shape = Qt.CursorShape.CrossCursor
        else:
            shape = Qt.CursorShape.ArrowCursor
        if self.cursor().shape() != shape:
            self.setCursor(shape)

    def _ensure_brush_cursor_preview_items(self):
        """Create scene items used for the brush footprint cursor."""
        if len(self.brush_cursor_items) == 3:
            return

        self._clear_brush_cursor_preview()

        circle = QGraphicsEllipseItem()
        h_line = QGraphicsLineItem()
        v_line = QGraphicsLineItem()

        circle.setZValue(251)
        h_line.setZValue(250)
        v_line.setZValue(250)

        for item in (circle, h_line, v_line):
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene.addItem(item)

        self.brush_cursor_items = [circle, h_line, v_line]

    def _queue_brush_cursor_preview(self, scene_pos):
        """Coalesce display-only motion; the stroke path still receives every point."""
        self._last_brush_cursor_pos = QPointF(scene_pos)
        if not self._brush_cursor_preview_should_show():
            self._update_brush_cursor_preview()
            return
        h, w = self.current_image.shape[:2]
        if not (0 <= scene_pos.x() < w and 0 <= scene_pos.y() < h):
            self._update_brush_cursor_preview()
            return
        if not self.brush_cursor_items:
            self._update_brush_cursor_preview()
        elif not self._brush_cursor_timer.isActive():
            self._brush_cursor_timer.start()

    def _flush_brush_cursor_preview(self):
        self._update_brush_cursor_preview()

    def _update_brush_cursor_preview(self, scene_pos=None):
        """Show a brush-size cursor matching the actual image-space stroke."""
        self._brush_cursor_timer.stop()
        if scene_pos is not None:
            self._last_brush_cursor_pos = QPointF(scene_pos)

        if not self._brush_cursor_preview_should_show() or self._last_brush_cursor_pos is None:
            self._clear_brush_cursor_preview()
            self._set_default_cursor_for_current_tool()
            return

        x = float(self._last_brush_cursor_pos.x())
        y = float(self._last_brush_cursor_pos.y())
        h, w = self.current_image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            self._clear_brush_cursor_preview()
            self._set_default_cursor_for_current_tool()
            return

        if self.cursor().shape() != Qt.CursorShape.BlankCursor:
            self.setCursor(Qt.CursorShape.BlankCursor)
        self._ensure_brush_cursor_preview_items()
        circle, h_line, v_line = self.brush_cursor_items

        style = (self.brush_size, self.current_tool)
        if self._brush_cursor_style != style:
            radius = max(0.5, float(self.brush_size) / 2.0)
            diameter = radius * 2.0
            circle.setRect(-radius, -radius, diameter, diameter)
            h_line.setLine(-radius, 0, radius, 0)
            v_line.setLine(0, -radius, 0, radius)
            color = QColor(255, 80, 80, 235) if self.current_tool == 'eraser' else QColor(255, 246, 80, 235)
            pen = QPen(color)
            pen.setWidthF(1.5)
            pen.setCosmetic(True)
            circle.setPen(pen)
            circle.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            line_pen = QPen(color)
            line_pen.setWidthF(1.0)
            line_pen.setCosmetic(True)
            h_line.setPen(line_pen)
            v_line.setPen(line_pen)
            self._brush_cursor_style = style
        for item in self.brush_cursor_items:
            item.setPos(x, y)

    def set_brush_cursor_preview_enabled(self, enabled):
        """Enable or disable the brush-size cursor preview."""
        self.brush_cursor_preview_enabled = bool(enabled)
        self._update_brush_cursor_preview()
        if not self.brush_cursor_preview_enabled:
            self._set_default_cursor_for_current_tool()

    @staticmethod
    def _line_length_pixels(start, end):
        """Return Euclidean length between two scene/image points."""
        if start is None or end is None:
            return 0.0
        return math.hypot(float(end.x() - start.x()), float(end.y() - start.y()))

    def _format_physical_distance(self, length_pixels):
        """Format one image-space distance using the active video scale."""
        pixel_text = f"{float(length_pixels):.1f} px"
        if self.pixels_per_cm is None:
            return pixel_text
        return f"{pixel_text} | {float(length_pixels) / self.pixels_per_cm:.3f} cm"

    def _set_dimension_label(self, attribute_name, text, anchor, accent_color):
        """Create or update a fixed-screen-size measurement label."""
        item = getattr(self, attribute_name, None)
        try:
            item_is_valid = item is not None and item.scene() == self.scene
        except RuntimeError:
            item_is_valid = False

        if not item_is_valid:
            item = QGraphicsTextItem()
            item.setFlag(
                QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations,
                True
            )
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(265)
            self.scene.addItem(item)
            setattr(self, attribute_name, item)

        red, green, blue = accent_color
        html_text = text.replace("\n", "<br>")
        item.setHtml(
            '<div style="background-color: rgba(20, 24, 30, 220); '
            'color: rgb(255, 255, 255); '
            f'border: 2px solid rgb({red}, {green}, {blue}); '
            'padding: 3px 6px; font-size: 13px; font-weight: 600;">'
            f'{html_text}</div>'
        )
        item.setPos(float(anchor.x()) + 10.0, float(anchor.y()) + 10.0)
        item.setVisible(True)

    def _remove_dimension_label(self, attribute_name):
        """Remove a measurement label, tolerating a scene that was cleared."""
        item = getattr(self, attribute_name, None)
        if item is not None:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                pass
        setattr(self, attribute_name, None)

    def set_pixels_per_cm(self, pixels_per_cm):
        """Set or clear the scalar pixel-to-centimeter conversion."""
        if pixels_per_cm is None:
            self.pixels_per_cm = None
        else:
            value = float(pixels_per_cm)
            self.pixels_per_cm = value if math.isfinite(value) and value > 0 else None

        if self.measurement_start is not None and self.measurement_end is not None:
            self._update_measurement_line(
                self.measurement_start,
                self.measurement_end
            )
        if (
            self.current_tool == 'bbox' and
            self.selected_bbox_id in self.bbox_items_map
        ):
            self._update_bbox_dimension_label(
                self.bbox_items_map[self.selected_bbox_id].rect()
            )
        if self.no_draw_polygon_points and self._last_no_draw_cursor_pos is not None:
            self._update_polygon_dimension_label(self._last_no_draw_cursor_pos)

    def _update_measurement_line(self, start, end):
        """Draw/update the temporary ruler and its live distance label."""
        start = self._clamp_point_to_image(start)
        end = self._clamp_point_to_image(end)
        self.measurement_start = QPointF(start)
        self.measurement_end = QPointF(end)

        try:
            line_is_valid = (
                self.measurement_line_item is not None and
                self.measurement_line_item.scene() == self.scene
            )
        except RuntimeError:
            line_is_valid = False

        if not line_is_valid:
            self.measurement_line_item = QGraphicsLineItem()
            pen = QPen(QColor(0, 255, 255), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.measurement_line_item.setPen(pen)
            self.measurement_line_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.measurement_line_item.setZValue(260)
            self.scene.addItem(self.measurement_line_item)

        self.measurement_line_item.setLine(
            start.x(), start.y(), end.x(), end.y()
        )
        midpoint = QPointF(
            (start.x() + end.x()) / 2.0,
            (start.y() + end.y()) / 2.0
        )
        length = self._line_length_pixels(start, end)
        self._set_dimension_label(
            'measurement_label_item',
            f"Length: {self._format_physical_distance(length)}",
            midpoint,
            (0, 255, 255)
        )

    def get_measurement_pixel_length(self):
        """Return the current temporary ruler length in source-image pixels."""
        return self._line_length_pixels(self.measurement_start, self.measurement_end)

    def clear_measurement_line(self):
        """Remove the temporary ruler without changing video calibration."""
        if self.measurement_line_item is not None:
            try:
                if self.measurement_line_item.scene() == self.scene:
                    self.scene.removeItem(self.measurement_line_item)
            except (RuntimeError, AttributeError):
                pass
        self.measurement_line_item = None
        self.measurement_start = None
        self.measurement_end = None
        self._remove_dimension_label('measurement_label_item')

    def _update_bbox_dimension_label(self, rect):
        """Show live source-pixel and physical width/height for a bbox."""
        if rect is None:
            self._remove_dimension_label('bbox_dimension_label_item')
            return
        text = (
            f"Width (x): {self._format_physical_distance(rect.width())}\n"
            f"Height (y): {self._format_physical_distance(rect.height())}"
        )
        self._set_dimension_label(
            'bbox_dimension_label_item',
            text,
            rect.bottomRight(),
            (255, 225, 0)
        )

    def _update_polygon_dimension_label(self, cursor_pos):
        """Show the live length of the active protected-polygon segment."""
        if not self.no_draw_polygon_points or cursor_pos is None:
            self._remove_dimension_label('polygon_dimension_label_item')
            return
        cursor_pos = self._clamp_point_to_image(cursor_pos)
        self._last_no_draw_cursor_pos = QPointF(cursor_pos)
        length = self._line_length_pixels(
            self.no_draw_polygon_points[-1], cursor_pos
        )
        self._set_dimension_label(
            'polygon_dimension_label_item',
            f"Segment: {self._format_physical_distance(length)}",
            cursor_pos,
            (255, 45, 45)
        )

    def _clear_temporary_dimension_graphics(self):
        """Clear frame-specific ruler and live dimension labels."""
        self.clear_measurement_line()
        self._remove_dimension_label('bbox_dimension_label_item')
        self._remove_dimension_label('polygon_dimension_label_item')
        self._last_no_draw_cursor_pos = None
    
    def hide_masks(self):
        """Hide all masks until toggled visible again."""
        self.set_show_segmentations(False)
    
    def show_masks(self):
        """Show all masks again"""
        self.set_show_segmentations(True)

    def toggle_annotation_overlays(self):
        """Toggle segmentation and bbox layers without changing class/instance switches."""
        layer = getattr(self, 'keypoint_layer', None)
        keypoints_showing = bool(layer is not None and layer.enabled and layer.visible and not layer.peeking)
        if self.show_segmentations or self.show_bboxes or keypoints_showing:
            # Space shows the bare frame: masks, boxes and keypoints all go, and all come back.
            self._space_restore_visibility = (self.show_segmentations, self.show_bboxes)
            if layer is not None:
                layer.set_peeking(True)
            self.set_annotation_overlay_visibility(False, False)
            return False

        show_segmentations, show_bboxes = self._space_restore_visibility or (True, True)
        self._space_restore_visibility = None
        if layer is not None:
            layer.set_peeking(False)
        self.set_annotation_overlay_visibility(show_segmentations, show_bboxes)
        return bool(show_segmentations or show_bboxes)

    def _segmentation_overlays_visible(self):
        """Return whether segmentation-derived visuals should be shown."""
        return self.show_segmentations and self.masks_visible

    def _normalize_color(self, color):
        """Return a plain RGB tuple or None."""
        if color is None:
            return None
        if isinstance(color, np.ndarray):
            return tuple(int(c) for c in color.tolist())
        return tuple(int(c) for c in color)

    def color_for_category(self, category, instance_id=None, preferred_color=None):
        """Return the display color for a category/instance.

        Bees keep per-instance colors. Chamber, hive, and pollen always use
        fixed category colors so their labels cannot drift after category edits.
        """
        fixed_color = self.annotation_type_colors.get(category)
        if fixed_color is not None:
            return fixed_color

        if preferred_color is not None:
            return self._normalize_color(preferred_color)

        if instance_id is not None and instance_id in self.mask_colors:
            return self._normalize_color(self.mask_colors[instance_id])

        return random_vivid_color()

    def ensure_instance_color(self, instance_id, category=None, preferred_color=None):
        """Store and return the correct display color for an instance."""
        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get('category', 'bee')
        color = self.color_for_category(
            category,
            instance_id=instance_id,
            preferred_color=preferred_color
        )
        self.mask_colors[instance_id] = color
        return color

    def display_color_for_instance(self, instance_id, category=None):
        """Keep local-contrast colors separate from saved/cached identity colors."""
        category = category or self.annotation_metadata.get(instance_id, {}).get('category', 'bee')
        if category == 'bee' and self.distinct_bee_colors_enabled:
            color = self._bee_display_colors.get(instance_id)
            if color is not None:
                return color
        color = self.ensure_instance_color(instance_id, category)
        if self.annotation_type_colors.get(category) is None:
            # Stored identity colours (old saves, tracking) may be grey, which disappears
            # on greyscale frames. Category colours are fixed and left alone.
            color = vivid_color(color)
        return color

    def set_bee_color_context(self, context):
        """Carry color preferences between frames, but not unrelated projects/videos."""
        if context != self._bee_color_context:
            self._bee_color_context = context
            self._bee_color_preferences.clear()
            self._bee_display_colors.clear()

    def _update_bee_display_colors(self, *, force=False):
        if not self.distinct_bee_colors_enabled or self._is_actively_drawing:
            return False
        bee_ids = {i for i, metadata in self.annotation_metadata.items()
                   if metadata.get('category', 'bee') == 'bee'}
        self._bee_display_colors = {i: color for i, color in self._bee_display_colors.items()
                                    if i in bee_ids}
        if not force and bee_ids <= self._bee_display_colors.keys():
            return False

        boxes = {}
        for instance_id in sorted(bee_ids):
            bbox = self.get_instance_bbox_cached(instance_id, 'bee')
            if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
                boxes[instance_id] = bbox
        colors = contrasting_instance_colors(
            boxes, preferred=self._bee_color_preferences,
            fixed=None if force else self._bee_display_colors)
        changed = colors != self._bee_display_colors
        self._bee_display_colors = colors
        self._bee_color_preferences.update(colors)
        return changed

    def set_distinct_bee_colors(self, enabled):
        if self.distinct_bee_colors_enabled == bool(enabled):
            return
        self.distinct_bee_colors_enabled = bool(enabled)
        self.rebuild_visualizations()
        self._update_editing_visualization()

    def refresh_bee_colors(self):
        """Explicitly recompute contrast after geometry changes; never edit masks."""
        if not self.distinct_bee_colors_enabled or self._is_actively_drawing:
            return
        self._update_bee_display_colors(force=True)
        self.rebuild_visualizations()
        self._update_editing_visualization()

    def _event_view_pos(self, event):
        if hasattr(event, 'position'):
            return QPointF(event.position())
        return QPointF(event.pos())

    def _reset_instance_switch_tap_sequence(self):
        self._switch_tap_candidate = None
        self._switch_tap_count = 0
        self._switch_tap_last_time = 0.0

    def _cancel_pending_instance_switch_tap(self, reset_sequence=False):
        self._pending_switch_tap = None
        if reset_sequence:
            self._reset_instance_switch_tap_sequence()

    def _active_brush_instance(self):
        if self.editing_instance_id > 0:
            return self.editing_instance_id, (
                self.editing_instance_category or
                self.annotation_metadata.get(self.editing_instance_id, {}).get('category', self.current_annotation_type)
            )
        if self.selected_mask_idx > 0:
            return self.selected_mask_idx, (
                self.selected_instance_category or
                self.annotation_metadata.get(self.selected_mask_idx, {}).get('category', self.current_annotation_type)
            )
        return -1, None

    def _is_active_brush_instance(self, instance_id, category):
        active_id, active_category = self._active_brush_instance()
        if active_id != instance_id:
            return False
        return category is None or active_category is None or category == active_category

    def _active_brush_bbox_rect(self):
        """Use current mask geometry, independent of bbox visibility or redraws."""
        active_id, category = self._active_brush_instance()
        if active_id <= 0:
            return None

        # The live edit buffer is measured as it is; a finished mask's box is cached.
        bbox = self.get_instance_geometry(active_id, category).bbox
        if bbox is not None:
            x, y, width, height = bbox
            return QRectF(float(x), float(y), float(width), float(height))

        # Box-only annotations and blank new instances do not yet have mask bounds.
        bbox = self.annotation_metadata.get(active_id, {}).get('bbox')
        if not bbox or len(bbox) < 4:
            return None

        x, y, width, height = bbox[:4]
        width = float(width)
        height = float(height)
        if width <= 0 or height <= 0:
            return None

        return QRectF(float(x), float(y), width, height)

    def _can_start_brush_stroke_at(self, scene_pos):
        if self.current_image is None:
            return False
        height, width = self.current_image.shape[:2]
        if not (0 <= scene_pos.x() < width and 0 <= scene_pos.y() < height):
            return False
        bbox_rect = self._active_brush_bbox_rect()
        if bbox_rect is None:
            return True

        brush_radius = max(1.0, float(self.brush_size) / 2.0)
        padding = min(
            float(self.brush_bbox_guard_max_padding),
            brush_radius + float(self.brush_bbox_guard_extra_padding)
        )
        padded_rect = bbox_rect.adjusted(-padding, -padding, padding, padding)
        return padded_rect.contains(scene_pos)

    def _brush_switch_target_at(self, scene_pos):
        x, y = int(scene_pos.x()), int(scene_pos.y())

        if (
            self.editing_instance_id > 0 and
            self._editing_mask is not None and
            0 <= y < self._editing_mask.shape[0] and
            0 <= x < self._editing_mask.shape[1] and
            self._editing_mask[y, x] > 0
        ):
            return self.editing_instance_id, (
                self.editing_instance_category or
                self.current_annotation_type
            )

        instance_id, category = self._find_instance_entry_at_point(x, y)
        if instance_id > 0:
            return instance_id, category

        if self.show_bboxes:
            bbox_id = self._get_bbox_at_pos(scene_pos)
            if bbox_id:
                return bbox_id, self.annotation_metadata.get(
                    bbox_id, {}
                ).get('category', self.current_annotation_type)

        return 0, None

    def _begin_pending_instance_switch_tap(self, instance_id, category, scene_pos, event):
        self._pending_switch_tap = {
            'instance_id': instance_id,
            'category': category,
            'scene_pos': QPointF(scene_pos),
            'view_pos': self._event_view_pos(event),
        }

    def _pending_switch_tap_moved(self, event):
        if not self._pending_switch_tap:
            return False
        start_pos = self._pending_switch_tap['view_pos']
        current_pos = self._event_view_pos(event)
        dx = current_pos.x() - start_pos.x()
        dy = current_pos.y() - start_pos.y()
        return (dx * dx + dy * dy) ** 0.5 > self._tap_move_tolerance_px

    def _complete_instance_switch_tap(self, instance_id, category):
        now = time.monotonic()
        candidate = (instance_id, category)
        if (
            self._switch_tap_candidate != candidate or
            now - self._switch_tap_last_time > self._switch_tap_max_interval_seconds
        ):
            self._switch_tap_candidate = candidate
            self._switch_tap_count = 0

        self._switch_tap_count += 1
        self._switch_tap_last_time = now
        remaining = self._switch_tap_required - self._switch_tap_count

        if remaining <= 0:
            self._reset_instance_switch_tap_sequence()
            self.start_editing_instance(instance_id, category=category)
            self.instance_switch_tap_progress.emit(instance_id, category, 0)
            return True

        self.instance_switch_tap_progress.emit(instance_id, category, remaining)
        return False

    def _start_brush_stroke_at(self, scene_pos):
        active_id, _ = self._active_brush_instance()
        if active_id <= 0:
            return False

        if not self._can_start_brush_stroke_at(scene_pos):
            return False

        if self.editing_instance_id <= 0 and self.selected_mask_idx > 0:
            self.start_editing_instance(
                self.selected_mask_idx,
                category=self.selected_instance_category or self.current_annotation_type
            )

        self._begin_brush_history_step()
        self.is_drawing = True
        self.last_point = scene_pos
        return True
        
    def load_image(self, image_path_or_array, preserve_view=False):
        """Load an image file or numpy array.

        Args:
            image_path_or_array: Path or numpy image array to display.
            preserve_view: Keep the current zoom/pan transform after replacing
                the frame image. Used for frame-to-frame navigation.
        """
        view_state = self.get_view_state() if preserve_view else None
        self._cancel_pending_instance_switch_tap(reset_sequence=True)

        # Explicitly clear old resources before loading new image
        if self.image_item:
            try:
                if self.image_item.scene() == self.scene:
                    self.scene.removeItem(self.image_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            self.image_item = None
        
        # Clear all visualization items
        for item in self.mask_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.mask_items.clear()
        
        self._clear_instance_labels()

        for item in self.aruco_label_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.aruco_label_items.clear()
        
        for item in self.prompt_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.prompt_items.clear()
        
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            self.selection_border_item = None
        
        self._remove_editing_bbox_item()
        
        # The overlays' arrays are kept for the next frame; the scene, cleared below, must not own them.
        self._detach_overlay()
        self._detach_edit_overlay()
        
        # Delete old image data
        old_image = self.current_image
        self.current_image = None
        del old_image
        
        # Check if input is a numpy array
        if isinstance(image_path_or_array, np.ndarray):
            # Already a numpy array (grayscale H×W or RGB H×W×3)
            self.current_image = image_path_or_array
            self.image_path = None
        else:
            # It's a file path
            self.image_path = Path(image_path_or_array)
            
            # Load as grayscale to save memory (3× reduction)
            self.current_image = cv2.imread(str(image_path_or_array), cv2.IMREAD_GRAYSCALE)
            
            # Check if image was loaded successfully
            if self.current_image is None or self.current_image.size == 0:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(None, "Error", f"Failed to load image: {image_path_or_array}")
                return
        
        # Convert to QPixmap for display
        # If grayscale (H×W), convert to RGB (H×W×3) for display only
        if len(self.current_image.shape) == 2:
            # Grayscale: convert to RGB for display
            h, w = self.current_image.shape
            display_image = cv2.cvtColor(self.current_image, cv2.COLOR_GRAY2RGB)
            bytes_per_line = 3 * w
            # Convert display image to bytes and immediately create QImage, then pixmap
            # Using tobytes() creates a copy, so QImage doesn't reference display_image
            pixmap = QPixmap.fromImage(
                QImage(display_image.tobytes(), w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
            )
            # Explicitly delete temporary display image
            del display_image
        else:
            # Already RGB
            h, w, ch = self.current_image.shape
            bytes_per_line = ch * w
            pixmap = QPixmap.fromImage(
                QImage(self.current_image.tobytes(), w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
            )
        
        # Clear remaining scene items
        self.clear_no_draw_zones()
        self._clear_temporary_dimension_graphics()
        self._clear_brush_cursor_preview()
        self._last_brush_cursor_pos = None
        self._set_default_cursor_for_current_tool()
        self.scene.clear()
        for _category, mask_attr in MASK_ATTRIBUTES:
            setattr(self, mask_attr, None)
        self._geometry_cache.invalidate()
        self.next_mask_id = 1
        self.mask_colors = {}
        self._bee_display_colors.clear()
        self.positive_points = []
        self.negative_points = []
        self.active_sam2_mask_idx = -1
        self.selected_instance_category = None
        self.editing_instance_category = None
        self.editing_bbox_item = None
        self.hidden_instance_keys.clear()
        self.hidden_bbox_instance_ids.clear()
        self.aruco_instance_labels = {}
        self._clear_brush_history()
        
        # Add image to scene
        self.image_item = QGraphicsPixmapItem(pixmap)
        self.scene.addItem(self.image_item)
        self._update_pan_extent()
        
        self._view_restore_token += 1
        view_token = self._view_restore_token
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(
            0,
            lambda token=view_token, state=view_state: self._apply_initial_view(token, state)
        )
        for hook in list(self.image_loaded_hooks):
            hook()

    def clear_image(self):
        """Clear the current image and all annotations"""
        self.clear_no_draw_zones()
        self._clear_temporary_dimension_graphics()
        self._clear_brush_cursor_preview()
        self._last_brush_cursor_pos = None
        self.cursor_views.clear()
        self._set_default_cursor_for_current_tool()
        self._detach_overlay()
        self._detach_edit_overlay()
        self.mask_overlay = self.edit_overlay = None  # no image: give the memory back
        self.scene.clear()
        self.keypoint_layer.forget_items()
        self.keypoint_layer.reset_for_frame()
        self.scene.setSceneRect(QRectF())
        self.current_image = None
        self.image_path = None
        self.image_item = None
        for _category, mask_attr in MASK_ATTRIBUTES:
            setattr(self, mask_attr, None)
        self._geometry_cache.invalidate()
        self.next_mask_id = 1
        self.mask_items = []  # QGraphicsPixmapItems for visualization 
        self.mask_colors = {}  # Dict mapping instance_id -> (r,g,b) color
        self._bee_display_colors.clear()
        self._bee_color_preferences.clear()
        self.label_items = []  # Clear instance label items
        self._labels = {}
        self.aruco_label_items = []
        self.aruco_instance_labels = {}
        self.positive_points = []
        self.negative_points = []
        self.prompt_items = []
        self.active_sam2_mask_idx = -1
        self.selection_border_item = None
        self.selected_instance_category = None
        self.editing_instance_category = None
        self.editing_bbox_item = None
        self.hidden_instance_keys.clear()
        self.hidden_bbox_instance_ids.clear()
        self._clear_brush_history()
        
    def fit_to_window(self):
        """Fit image to window"""
        if self.image_item:
            self.fitInView(self.image_item, Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_factor = 1.0

    # The display-only margin around the image, in fitted viewports per side.
    PAN_PAD = 0.75
    # How far out the view zooms, as a fraction of the fit-to-window scale. From
    # 1 / (1 + PAN_PAD) down, the whole image is in view wherever the view has
    # been scrolled to.
    ZOOM_OUT_LIMIT = 0.5

    def _update_pan_extent(self):
        """Add display-only room to center edge pixels, even at fit-to-window."""
        if self.image_item is None:
            return
        rect = self.image_item.boundingRect()
        viewport = self.viewport().rect()
        aspect = max(1, viewport.width()) / max(1, viewport.height())
        # Reserve most of a fitted viewport on each side. Derive this from the
        # image and viewport, never annotation items, so overlays cannot move it.
        pad_x = self.PAN_PAD * max(rect.width(), rect.height() * aspect)
        pad_y = self.PAN_PAD * max(rect.height(), rect.width() / aspect)
        self.scene.setSceneRect(rect.adjusted(-pad_x, -pad_y, pad_x, pad_y))

    def _apply_initial_view(self, token, view_state):
        """Apply the queued fit/restore for the latest loaded image only."""
        if token != self._view_restore_token:
            return
        if view_state is not None:
            self.restore_view_state(view_state)
        else:
            self.fit_to_window()

    def get_view_state(self):
        """Capture current zoom and pan state."""
        viewport_center = self.viewport().rect().center()
        return {
            'transform': QTransform(self.transform()),
            'center': QPointF(self.mapToScene(viewport_center)),
            'viewport_size': (self.viewport().width(), self.viewport().height()),
            'h_scroll': self.horizontalScrollBar().value(),
            'v_scroll': self.verticalScrollBar().value(),
            'zoom_factor': self.zoom_factor,
        }

    def restore_view_state(self, state):
        """Restore a zoom and pan state captured before frame navigation."""
        if not state or not self.image_item:
            return

        self.setTransform(state['transform'])
        if state.get('viewport_size') == (self.viewport().width(), self.viewport().height()):
            # Re-centering a rounded viewport center loses a pixel per frame.
            self.horizontalScrollBar().setValue(state['h_scroll'])
            self.verticalScrollBar().setValue(state['v_scroll'])
        elif 'center' in state:
            self.centerOn(state['center'])
        else:
            self.horizontalScrollBar().setValue(state['h_scroll'])
            self.verticalScrollBar().setValue(state['v_scroll'])
        self.zoom_factor = state.get('zoom_factor', self.transform().m11())
            
    def resizeEvent(self, event):
        """Handle resize event to fit image to new window size"""
        view_state = self.get_view_state() if self.image_item and self.zoom_factor != 1.0 else None
        if view_state is not None and event.oldSize().isValid():
            # Qt has already resized the viewport when this handler is entered.
            old_size = event.oldSize()
            view_state['center'] = self.mapToScene(
                (old_size.width() - 1) // 2, (old_size.height() - 1) // 2)
            view_state['viewport_size'] = (old_size.width(), old_size.height())
        super().resizeEvent(event)
        self._position_brush_size_overlay()
        self.cursor_views.place()
        self._place_view_only_label()
        if self.image_item:
            self._update_pan_extent()
            if view_state is not None:
                self.restore_view_state(view_state)
            else:
                self.fit_to_window()
            
    def scrollContentsBy(self, dx, dy):
        # Qt scrolls the viewport's child widgets along with the image, so the
        # overlays (cursor views, brush size buttons, counters) would wander off.
        overlays = [(widget, widget.pos()) for widget in self.viewport().findChildren(
            QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)]
        super().scrollContentsBy(dx, dy)
        for widget, pos in overlays:
            widget.move(pos)

    def paintEvent(self, event):
        super().paintEvent(event)
        self.cursor_views.view_painted(event.region())

    def zoom_in(self):
        """Zoom in"""
        self.scale(1.1, 1.1)
        self.zoom_factor *= 1.1
        
    def zoom_out(self):
        """Zoom out, as far as half the fit-to-window size.

        Zooming keeps the point under the mouse where it is, so at fit-to-window
        size part of the image can still be out of view. Going on to half that
        size brings all of it in, wherever the view was, so any other part can
        be pointed at and zoomed in on.
        """
        if not self.image_item:
            return
        viewport_rect = self.viewport().rect()
        image_rect = self.image_item.boundingRect()
        fit_scale = min(viewport_rect.width() / image_rect.width(),
                        viewport_rect.height() / image_rect.height())
        step = max(1 / 1.1, self.ZOOM_OUT_LIMIT * fit_scale / self.transform().m11())
        if step < 1:
            self.scale(step, step)
            self.zoom_factor *= step

    def wheelEvent(self, event):
        """Handle mouse wheel for zooming"""
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta > 0:
            self.zoom_in()
        elif delta < 0:
            self.zoom_out()
        event.accept()
            
    def set_tool(self, tool_name):
        """Set current tool"""
        # Flush any pending visualization updates when switching tools
        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()
        self._cancel_pending_instance_switch_tap(reset_sequence=True)

        previous_tool = self.current_tool
        if previous_tool == 'no_draw_zone' and tool_name != 'no_draw_zone':
            self._cancel_no_draw_polygon()
        if previous_tool == 'bbox' and tool_name != 'bbox':
            self._remove_dimension_label('bbox_dimension_label_item')
        if previous_tool == 'measure' and tool_name != 'measure':
            self.is_drawing = False
        if previous_tool == 'keypoint' and tool_name != 'keypoint':
            self.keypoint_layer.on_tool_left()
        
        self.current_tool = tool_name
        self._brush_size_overlay.setVisible(tool_name in ('brush', 'eraser'))
        
        if tool_name == 'pan':
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            
            if tool_name == 'sam2_prompt':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'brush':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'eraser':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'sam2_box':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'inference_box':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'bbox':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'no_draw_zone':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'measure':
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif tool_name == 'keypoint':
                self.setCursor(Qt.CursorShape.CrossCursor)

        if (
            tool_name == 'bbox' and
            self.selected_bbox_id in self.bbox_items_map
        ):
            self._update_bbox_dimension_label(
                self.bbox_items_map[self.selected_bbox_id].rect()
            )
        self._update_brush_cursor_preview()

    def mouseDoubleClickEvent(self, event):
        """Treat brush/eraser double-clicks as regular taps for switch counting."""
        if self.view_only and self.current_tool not in self.VIEWING_TOOLS:
            self.mousePressEvent(event)  # refused there, with the same notice
            return
        if self.current_tool == 'keypoint' and self.keypoint_layer.enabled:
            self.mousePressEvent(event)  # quick successive keypoint clicks
            return
        if (
            self.current_tool == 'no_draw_zone' and
            event.button() == Qt.MouseButton.LeftButton
        ):
            self._finish_no_draw_polygon()
            event.accept()
            return
        if (
            self.current_tool in {'brush', 'eraser'} and
            event.button() == Qt.MouseButton.LeftButton
        ):
            scene_pos = self.mapToScene(event.pos())
            instance_id, category = self._brush_switch_target_at(scene_pos)
            if (
                instance_id > 0 and
                not self._is_active_brush_instance(instance_id, category)
            ):
                # A Qt double-click represents the second press in the click
                # sequence. Count it immediately instead of depending on a
                # matching release event; some touchpad/platform event streams
                # do not deliver that release back to the graphics view.
                self._cancel_pending_instance_switch_tap(reset_sequence=False)
                self._complete_instance_switch_tap(instance_id, category)
                event.accept()
                return
            self.mousePressEvent(event)
            return
        super().mouseDoubleClickEvent(event)
                
    def mousePressEvent(self, event):
        """Handle mouse press"""
        if self.current_image is None:
            return

        if self.view_only and self.current_tool not in self.VIEWING_TOOLS:
            # No tool starts, so nothing on this frame can change. Pan and measure still work.
            self.view_only_blocked.emit()
            event.accept()
            return

        if self.current_tool == 'keypoint' and self.keypoint_layer.handle_mouse_press(
                event, self.mapToScene(event.pos())):
            event.accept()
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            if self.current_tool in {'brush', 'eraser'}:
                self.brush_eraser_toggle_requested.emit()
                event.accept()
                return
        
        # Handle right-click for context menu (category change). Avoid
        # intercepting active annotation tools: SAM2 uses right-click for
        # negative prompts, and brush/eraser right-clicks are easy accidents.
        if event.button() == Qt.MouseButton.RightButton:
            if self.current_tool == 'sam2_prompt':
                pass
            elif self.current_tool == 'no_draw_zone':
                self._undo_no_draw_polygon_point()
                event.accept()
                return
            elif self.is_drawing:
                event.accept()
                return
            elif self.current_tool in {'brush', 'eraser'}:
                self._show_brush_context_menu(event)
                return
            elif self.current_tool == 'bbox':
                self._show_category_context_menu(event, allow_active_fallback=True)
                return
            else:
                self._show_category_context_menu(event)
                return
            
        # Get scene position
        scene_pos = self.mapToScene(event.pos())
        
        if self.current_tool == 'measure':
            if event.button() == Qt.MouseButton.LeftButton:
                point = self._clamp_point_to_image(scene_pos)
                self.clear_measurement_line()
                self.is_drawing = True
                self.drawing_start = point
                self._update_measurement_line(point, point)
                event.accept()
                return

        elif self.current_tool == 'no_draw_zone':
            if event.button() == Qt.MouseButton.LeftButton:
                self._add_no_draw_polygon_point(scene_pos)
                event.accept()
                return

        elif self.current_tool == 'sam2_prompt':
            # SAM2 point prompting
            x, y = int(scene_pos.x()), int(scene_pos.y())
            is_positive = event.button() == Qt.MouseButton.LeftButton
            
            # Store and visualize the point
            if is_positive:
                self.positive_points.append((x, y))
            else:
                self.negative_points.append((x, y))
            self.add_prompt_marker(x, y, is_positive)
            
            # Emit signal for SAM2 prediction
            self.point_clicked.emit(x, y, is_positive)
            
        elif self.current_tool == 'sam2_box':
            # Start drawing box
            if event.button() == Qt.MouseButton.LeftButton:
                self.is_drawing = True
                self.drawing_start = scene_pos
                
        elif self.current_tool == 'inference_box':
            # Check if clicking on inference box or its handles
            if event.button() == Qt.MouseButton.LeftButton:
                if self.inference_box_rect:
                    # Check if clicking on a handle
                    handle = self._get_handle_at_pos(scene_pos)
                    if handle:
                        self.dragging_box = True
                        self.dragging_handle = handle
                        self.drag_offset = scene_pos
                    elif self.inference_box_rect.contains(scene_pos):
                        # Clicking inside box - move it
                        self.dragging_box = True
                        self.dragging_handle = 'move'
                        self.drag_offset = QPointF(scene_pos.x() - self.inference_box_rect.x(),
                                                   scene_pos.y() - self.inference_box_rect.y())
                    else:
                        # Start drawing new box
                        self.is_drawing = True
                        self.drawing_start = scene_pos
                        self.clear_inference_box()
                else:
                    # Start drawing new box
                    self.is_drawing = True
                    self.drawing_start = scene_pos
                
        elif self.current_tool == 'brush' or self.current_tool == 'eraser':
            # Start drawing/erasing
            if event.button() == Qt.MouseButton.LeftButton:
                clicked_instance_id, clicked_category = self._brush_switch_target_at(scene_pos)

                if (clicked_instance_id > 0 and
                    not self._is_active_brush_instance(clicked_instance_id, clicked_category)):
                    self._begin_pending_instance_switch_tap(
                        clicked_instance_id,
                        clicked_category,
                        scene_pos,
                        event
                    )
                    event.accept()
                    return

                self._reset_instance_switch_tap_sequence()
                self._start_brush_stroke_at(scene_pos)
                event.accept()
                return
        
        elif self.current_tool == 'bbox':
            if event.button() == Qt.MouseButton.LeftButton:
                # If there's a selected instance, check if it already has a bbox
                if self.selected_mask_idx > 0:
                    if self.selected_mask_idx in self.bbox_items_map:
                        # Instance has a bbox - interact with it only if the
                        # click lands on this bbox or one of its handles.
                        # Check if clicking on handle
                        handle = self._get_bbox_handle_at_pos(scene_pos)
                        if handle:
                            self._select_bbox(self.selected_mask_idx, zoom=False)
                            self.dragging_bbox_handle = handle
                            self.dragging_bbox = True
                            self.bbox_drag_offset = scene_pos
                            self.bbox_original_rect = QRectF(
                                self.bbox_items_map[self.selected_mask_idx].rect()
                            )
                            return
                        elif self.bbox_items_map[self.selected_mask_idx].rect().contains(scene_pos):
                            self._select_bbox(self.selected_mask_idx, zoom=False)
                            # Clicking inside bbox - start dragging
                            self.dragging_bbox = True
                            self.dragging_bbox_handle = 'move'
                            rect = self.bbox_items_map[self.selected_mask_idx].rect()
                            self.bbox_drag_offset = QPointF(scene_pos.x() - rect.x(), scene_pos.y() - rect.y())
                            return

                        bbox_id = self._get_bbox_at_pos(scene_pos)
                        if bbox_id and bbox_id != self.selected_mask_idx:
                            self._select_bbox(bbox_id, zoom=False)
                            self.dragging_bbox = True
                            self.dragging_bbox_handle = 'move'
                            rect = self.bbox_items_map[bbox_id].rect()
                            self.bbox_drag_offset = QPointF(scene_pos.x() - rect.x(), scene_pos.y() - rect.y())
                            return

                        event.accept()
                        return
                    else:
                        # Instance doesn't have a bbox yet - allow drawing one
                        self.is_drawing = True
                        self.drawing_new_bbox = True
                        self.drawing_start = scene_pos
                        return
                
                # No selected instance - check general bbox interactions
                # Check if clicking on existing bbox handle
                if self.selected_bbox_id:
                    handle = self._get_bbox_handle_at_pos(scene_pos)
                    if handle:
                        self.dragging_bbox_handle = handle
                        self.dragging_bbox = True
                        self.bbox_drag_offset = scene_pos
                        self.bbox_original_rect = QRectF(
                            self.bbox_items_map[self.selected_bbox_id].rect()
                        )
                        return
                
                # Check if clicking inside existing bbox
                bbox_id = self._get_bbox_at_pos(scene_pos)
                if bbox_id:
                    self._select_bbox(bbox_id, zoom=False)
                    self.dragging_bbox = True
                    self.dragging_bbox_handle = 'move'
                    rect = self.bbox_items_map[bbox_id].rect()
                    self.bbox_drag_offset = QPointF(scene_pos.x() - rect.x(), scene_pos.y() - rect.y())
                else:
                    event.accept()
                    return

        elif self.current_tool == 'pan':
            if event.button() == Qt.MouseButton.LeftButton:
                self._select_instance_or_bbox_at_scene_pos(scene_pos)
            super().mousePressEvent(event)
                
        else:
            if event.button() == Qt.MouseButton.LeftButton:
                if self._select_instance_or_bbox_at_scene_pos(scene_pos):
                    event.accept()
                    return
            super().mousePressEvent(event)

    def _find_instance_entry_at_point(self, x, y, category=None):
        """Find the visible instance and category at an image coordinate."""
        if not self._segmentation_overlays_visible():
            return 0, None

        if category in CATEGORIES:
            masks_to_search = [(category, self._get_mask_array_by_category(category))]
        else:
            # Search in approximate visual top-to-bottom order.
            masks_to_search = [
                ('bee', self.bee_mask),
                *[(cat, self._get_mask_array_by_category(cat)) for cat in reversed(BROOD_ANNOTATION_CATEGORIES)],
                ('nectar', self.nectar_mask),
                ('pollen', self.pollen_mask),
                ('hive', self.hive_mask),
                ('chamber', self.chamber_mask),
            ]

        for candidate_category, mask_array in masks_to_search:
            if not self.annotation_type_visibility.get(candidate_category, True):
                continue
            if mask_array is None:
                continue
            if not (0 <= x < mask_array.shape[1] and 0 <= y < mask_array.shape[0]):
                continue
            instance_id = int(mask_array[y, x])
            if instance_id > 0 and self.is_instance_enabled(instance_id, candidate_category):
                return instance_id, candidate_category

        return 0, None

    def _select_instance_or_bbox_at_scene_pos(self, scene_pos):
        """Select a visible instance or bbox under the cursor."""
        x, y = int(scene_pos.x()), int(scene_pos.y())
        instance_id, category = self._find_instance_entry_at_point(x, y)

        if instance_id > 0:
            self.highlight_instance(instance_id, category=category)
            return True

        bbox_id = self._get_bbox_at_pos(scene_pos)
        if bbox_id:
            self._select_bbox(bbox_id, zoom=False)
            return True

        return False
    
    def _context_instance_at_scene_pos(self, scene_pos, allow_active_fallback=False):
        """Return the best category-aware instance target for a context menu."""
        x, y = int(scene_pos.x()), int(scene_pos.y())

        instance_id, category = self._find_instance_entry_at_point(x, y)
        if instance_id > 0:
            return int(instance_id), category

        bbox_id = self._get_bbox_at_pos(scene_pos)
        if bbox_id:
            category = self.annotation_metadata.get(bbox_id, {}).get(
                'category',
                self.selected_instance_category or self.current_annotation_type
            )
            return int(bbox_id), category

        if not allow_active_fallback:
            return 0, None

        if self.editing_instance_id > 0:
            category = self.editing_instance_category or self.annotation_metadata.get(
                self.editing_instance_id, {}
            ).get('category', self.current_annotation_type)
            return int(self.editing_instance_id), category

        if self.selected_mask_idx > 0:
            category = self.selected_instance_category or self.annotation_metadata.get(
                self.selected_mask_idx, {}
            ).get('category', self.current_annotation_type)
            return int(self.selected_mask_idx), category

        return 0, None

    def _add_change_category_menu(self, menu, instance_id, current_category):
        """Add the shared change-category submenu for one instance."""
        if instance_id <= 0:
            disabled_action = QAction("Change Instance Category (select an instance first)", self)
            disabled_action.setEnabled(False)
            menu.addAction(disabled_action)
            return

        change_category_menu = menu.addMenu(f"Change Instance {instance_id} Category")

        current_category = current_category or self.annotation_metadata.get(
            instance_id, {}
        ).get('category', 'bee')

        actions = add_category_menu_actions(change_category_menu, current_category)
        for category, action in actions.items():
            action.triggered.connect(
                lambda checked=False, iid=instance_id, old_cat=current_category, new_cat=category:
                self.change_instance_category(iid, new_cat, old_category=old_cat)
            )

    def _category_label(self, category):
        return category_label(category)

    def _preferred_new_instance_category(self, context_category=None):
        """Choose the category for context-menu same-kind creation."""
        for category in (
            context_category,
            self.editing_instance_category,
            self.selected_instance_category,
            self.current_annotation_type,
        ):
            if category in CATEGORIES:
                return category
        return 'bee'

    def _add_new_instance_context_actions(self, menu, context_category=None):
        """Add context-menu actions for creating a new instance."""
        same_category = self._preferred_new_instance_category(context_category)
        same_label = self._category_label(same_category)

        menu.addSeparator()

        same_kind_action = QAction(f"New Instance of Same Kind ({same_label})", self)
        same_kind_action.triggered.connect(
            lambda checked=False, category=same_category:
            self.new_instance_requested.emit(category)
        )
        menu.addAction(same_kind_action)

        new_instance_menu = menu.addMenu("New Instance")
        for category, action in add_category_menu_actions(new_instance_menu).items():
            action.triggered.connect(
                lambda checked=False, cat=category:
                self.new_instance_requested.emit(cat)
            )

    def _show_category_context_menu(self, event, allow_active_fallback=False):
        """Show context menu for changing categories and creating instances."""
        # Get scene position
        scene_pos = self.mapToScene(event.pos())

        # Find which instance (if any) is at this position
        instance_id, current_category = self._context_instance_at_scene_pos(
            scene_pos,
            allow_active_fallback=allow_active_fallback
        )

        menu = QMenu(self)

        self.add_bee_visibility_actions(menu, instance_id, current_category)

        if instance_id > 0:
            self._add_change_category_menu(menu, instance_id, current_category)
        else:
            current_category = self._preferred_new_instance_category(current_category)

        self._add_new_instance_context_actions(menu, current_category)
        self._add_split_hovered_segment_action(menu, scene_pos)
        menu.exec(self._event_global_pos(event))

    def _event_global_pos(self, event):
        """Return the global cursor position for PyQt6/PyQt5 mouse events."""
        if hasattr(event, 'globalPosition'):
            return event.globalPosition().toPoint()
        return event.globalPos()

    def _next_available_instance_id(self):
        """Return a globally unused instance ID and advance next_mask_id."""
        self._cached_instance_ids = None
        existing_ids = set(self.get_instance_ids())
        new_id = max(1, int(self.next_mask_id))
        while new_id in existing_ids:
            new_id += 1
        self.next_mask_id = new_id + 1
        return new_id

    def _split_source_at_scene_pos(self, scene_pos):
        """Find a split-capable segmentation source at a scene position."""
        x, y = int(scene_pos.x()), int(scene_pos.y())

        if self.editing_instance_id > 0 and self._editing_mask is not None:
            if (
                0 <= y < self._editing_mask.shape[0] and
                0 <= x < self._editing_mask.shape[1] and
                self._editing_mask[y, x] > 0 and
                self._is_editing_mask_visible()
            ):
                category = self.editing_instance_category or self.annotation_metadata.get(
                    self.editing_instance_id, {}
                ).get('category', self.current_annotation_type)
                return {
                    'kind': 'editing',
                    'x': x,
                    'y': y,
                    'instance_id': int(self.editing_instance_id),
                    'category': category,
                    'mask_pixels': self._editing_mask > 0,
                }

        instance_id, category = self._find_instance_entry_at_point(x, y)
        if instance_id <= 0:
            return None

        mask_array, category = self._get_mask_array_for_instance(instance_id, category)
        if mask_array is None:
            return None
        if not (0 <= y < mask_array.shape[0] and 0 <= x < mask_array.shape[1]):
            return None
        if int(mask_array[y, x]) != int(instance_id):
            return None

        return {
            'kind': 'mask',
            'x': x,
            'y': y,
            'instance_id': int(instance_id),
            'category': category,
            'mask_array': mask_array,
            'mask_pixels': mask_array == int(instance_id),
        }

    def _hovered_segment_split_info(self, scene_pos):
        """Return split info for the connected component under the cursor."""
        source = self._split_source_at_scene_pos(scene_pos)
        if source is None:
            return None, "hover over a mask first"

        mask_pixels = source['mask_pixels']
        if mask_pixels is None or not np.any(mask_pixels):
            return None, "hover over a mask first"

        x, y = source['x'], source['y']
        binary = mask_pixels.astype(np.uint8)
        if not (0 <= y < binary.shape[0] and 0 <= x < binary.shape[1]):
            return None, "hover over a mask first"
        if binary[y, x] == 0:
            return None, "hover over a mask first"

        _num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        component_label = int(labels[y, x])
        if component_label <= 0:
            return None, "hover over a mask first"

        component_pixels = labels == component_label
        remaining_pixels = mask_pixels & ~component_pixels
        if not np.any(remaining_pixels):
            return None, "only one connected piece found"

        source['component_pixels'] = component_pixels
        source['remaining_pixels'] = remaining_pixels
        return source, None

    def _update_metadata_for_segment(self, instance_id, category, pixels):
        """Update basic metadata for a mask-backed segment."""
        if instance_id not in self.annotation_metadata:
            self.annotation_metadata[instance_id] = {}

        metadata = self.annotation_metadata[instance_id]
        metadata['mask_id'] = int(instance_id)
        metadata['category'] = category
        metadata.pop('bbox_only', None)

        bbox = self.get_mask_bbox(pixels.astype(np.uint8) * 255)
        if bbox is not None:
            metadata['bbox'] = [int(value) for value in bbox]

    def _metadata_for_split_instance(self, old_instance_id, new_instance_id, category, pixels):
        """Build metadata for a split-off instance without copying identity markers."""
        old_metadata = self.annotation_metadata.get(old_instance_id, {})
        skip_keys = {
            'marker', 'bbox', 'bbox_only', 'mask', 'mask_rle', 'mask_id',
            'instance_id', 'id', 'label', 'area',
            'keypoints',  # one bee's landmarks; they stay with the original instance
        }
        metadata = {
            key: value
            for key, value in old_metadata.items()
            if key not in skip_keys
        }
        metadata['mask_id'] = int(new_instance_id)
        metadata['label'] = f'instance_{new_instance_id}'
        metadata['category'] = category

        bbox = self.get_mask_bbox(pixels.astype(np.uint8) * 255)
        if bbox is not None:
            metadata['bbox'] = [int(value) for value in bbox]

        return metadata

    def split_hovered_segment_at(self, scene_pos):
        """Move the connected segment under the cursor to a new same-class ID."""
        split_info, reason = self._hovered_segment_split_info(scene_pos)
        if split_info is None:
            print(f"Split hovered segment skipped: {reason}")
            return False

        old_id = split_info['instance_id']
        category = split_info['category']
        component_pixels = split_info['component_pixels']
        remaining_pixels = split_info['remaining_pixels']
        new_id = self._next_available_instance_id()

        if split_info['kind'] == 'editing':
            self._editing_mask[component_pixels] = 0
            self._edit_buffer_changed()
            mask_array = self._get_mask_array_by_category(category)
            if mask_array is None:
                mask_array = np.zeros(self._editing_mask.shape, dtype=np.int32)
                self._set_mask_array_by_category(category, mask_array)
            mask_array[component_pixels] = new_id
        else:
            mask_array = split_info['mask_array']
            mask_array[component_pixels] = new_id

        self._update_metadata_for_segment(old_id, category, remaining_pixels)
        self.annotation_metadata[new_id] = self._metadata_for_split_instance(
            old_id,
            new_id,
            category,
            component_pixels
        )
        self.ensure_instance_color(new_id, category)
        self.set_instance_visible(new_id, category, True, rebuild=False)

        self._combined_mask_dirty = True
        self._cached_instance_ids = None
        self._overlay_current = False
        self._geometry_cache.invalidate_instances(category, (old_id, new_id))
        self._clear_brush_history()

        self.selected_mask_idx = new_id
        self.selected_instance_category = category
        self.selected_bbox_id = None

        if self.current_tool in {'brush', 'eraser'}:
            self.start_editing_instance(new_id, category=category)
        else:
            self.rebuild_visualizations()
            self.set_selected_instance(new_id, category=category, zoom=False)
            self.instance_selected.emit(new_id, category)

        self.annotation_changed.emit()
        print(
            f"Split {category} instance {old_id}: "
            f"hovered segment is now instance {new_id}"
        )
        return True

    def _add_split_hovered_segment_action(self, menu, scene_pos):
        """Add a context-menu action for assigning the hovered segment a new ID."""
        split_info, reason = self._hovered_segment_split_info(scene_pos)

        menu.addSeparator()
        action = QAction("Split Hovered Segment Into New Instance", self)
        action.setEnabled(split_info is not None)
        if split_info is None:
            action.setText(f"Split Hovered Segment ({reason})")
        action.triggered.connect(
            lambda checked=False, pos=QPointF(scene_pos):
            self.split_hovered_segment_at(pos)
        )
        menu.addAction(action)

    def _show_brush_context_menu(self, event):
        """Show brush-specific actions at the cursor."""
        scene_pos = self.mapToScene(event.pos())
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        instance_id, current_category = self._context_instance_at_scene_pos(
            scene_pos,
            allow_active_fallback=True
        )

        # While drawing, the focal mask is the active edit, even if the
        # right-click lands on another bee or empty pixels.
        focal_id, focal_category = self._active_brush_instance()
        self.add_bee_visibility_actions(menu, focal_id, focal_category)

        fill_action = QAction("Fill Enclosed Area", self)
        fill_action.setEnabled(
            self._editing_mask is not None and self.editing_instance_id > 0
        )
        fill_action.triggered.connect(
            lambda checked=False, pos=QPointF(scene_pos): self.fill_enclosed_region_at(pos)
        )
        menu.addAction(fill_action)

        if not fill_action.isEnabled():
            fill_action.setText("Fill Enclosed Area (select/draw an instance first)")

        neighbor_fill_action = QAction("Fill to Neighboring Masks", self)
        neighbor_fill_action.setEnabled(fill_action.isEnabled())
        neighbor_scope = (
            "other brood masks of every stage, including queen brood and Not Clear,"
            if self.editing_instance_category in BROOD_ANNOTATION_CATEGORIES
            else "other masks of the same category"
        )
        neighbor_fill_action.setToolTip(
            f"Use {neighbor_scope} as part of the fill boundary. "
            "Their pixels are excluded, even if hidden."
        )
        neighbor_fill_action.triggered.connect(
            lambda checked=False, pos=QPointF(scene_pos):
            self.fill_enclosed_region_at(pos, use_neighbor_masks=True)
        )
        menu.addAction(neighbor_fill_action)

        if self.editing_instance_category == 'hive':
            bee_fill_action = QAction("Fill to Bee Masks", self)
            bee_fill_action.setEnabled(fill_action.isEnabled())
            bee_fill_action.setToolTip(
                "Fill visible hive up to bee masks, including hidden bees. "
                "Bee pixels are excluded; this does not reconstruct hive behind bees."
            )
            bee_fill_action.triggered.connect(
                lambda checked=False, pos=QPointF(scene_pos):
                self.fill_enclosed_region_at(pos, use_bee_masks=True)
            )
            menu.addAction(bee_fill_action)

        subtract_action = QAction("Subtract Filled Area", self)
        subtract_action.setEnabled(
            self._editing_mask is not None and self.editing_instance_id > 0
        )
        subtract_action.triggered.connect(
            lambda checked=False, pos=QPointF(scene_pos): self.subtract_enclosed_region_at(pos)
        )
        menu.addAction(subtract_action)

        if not subtract_action.isEnabled():
            subtract_action.setText("Subtract Filled Area (select/draw an instance first)")

        self._add_new_instance_context_actions(menu, current_category)

        menu.addSeparator()
        self._add_change_category_menu(menu, instance_id, current_category)

        menu.addSeparator()

        undo_action = QAction("Undo Brush Step", self)
        undo_action.setEnabled(bool(self.brush_undo_stack))
        undo_action.triggered.connect(lambda checked=False: self.undo())
        menu.addAction(undo_action)

        redo_action = QAction("Redo Brush Step", self)
        redo_action.setEnabled(bool(self.brush_redo_stack))
        redo_action.triggered.connect(lambda checked=False: self.redo())
        menu.addAction(redo_action)

        self._add_split_hovered_segment_action(menu, scene_pos)

        menu.exec(self._event_global_pos(event))
            
    def mouseMoveEvent(self, event):
        """Handle mouse move"""
        if self.current_image is None:
            self._clear_brush_cursor_preview()
            self.cursor_views.clear()
            return

        self.cursor_views.track(event.pos())
        scene_pos = self.mapToScene(event.pos())
        self._queue_brush_cursor_preview(scene_pos)

        if self.current_tool == 'keypoint' and self.keypoint_layer.handle_mouse_move(event, scene_pos):
            event.accept()
            return

        if self.current_tool == 'no_draw_zone':
            if self.no_draw_polygon_points:
                self._update_no_draw_polygon_preview(scene_pos)
                self._update_polygon_dimension_label(scene_pos)
            event.accept()
            return

        if self._pending_switch_tap is not None:
            if self._pending_switch_tap_moved(event):
                press_scene_pos = self._pending_switch_tap['scene_pos']
                self._cancel_pending_instance_switch_tap(reset_sequence=True)
                active_id, _ = self._active_brush_instance()
                if active_id > 0 and self._start_brush_stroke_at(press_scene_pos):
                    self._is_actively_drawing = True
                    self.draw_on_mask(self.last_point, scene_pos)
                    self.last_point = scene_pos
            event.accept()
            return
        
        if self.is_drawing:
            if self.current_tool == 'measure':
                self._update_measurement_line(self.drawing_start, scene_pos)
            elif self.drawing_new_bbox:
                # Update bbox preview
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                
                # Draw temporary rectangle
                rect = QRectF(self.drawing_start, scene_pos).normalized()
                self.temp_item = OutwardBBoxRectItem(rect)
                pen = QPen(QColor(255, 255, 0))  # Yellow
                pen.setWidth(3)
                pen.setStyle(Qt.PenStyle.DashLine)
                self.temp_item.setPen(pen)
                self.temp_item.setZValue(150)
                self.scene.addItem(self.temp_item)
                self._update_bbox_dimension_label(rect)
            elif self.current_tool == 'sam2_box':
                # Update box preview
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                    
                from PyQt6.QtWidgets import QGraphicsRectItem
                rect = QRectF(self.drawing_start, scene_pos).normalized()
                self.temp_item = QGraphicsRectItem(rect)
                self.temp_item.setPen(QPen(QColor(0, 255, 0), 2))
                self.scene.addItem(self.temp_item)
                
            elif self.current_tool == 'inference_box':
                # Update inference box preview
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                    
                from PyQt6.QtWidgets import QGraphicsRectItem
                rect = QRectF(self.drawing_start, scene_pos).normalized()
                self.temp_item = QGraphicsRectItem(rect)
                self.temp_item.setPen(QPen(QColor(255, 165, 0), 3))  # Orange
                self.temp_item.setZValue(1000)  # Draw on top
                self.scene.addItem(self.temp_item)
                
            elif self.current_tool == 'brush' or self.current_tool == 'eraser':
                # Draw/erase on mask
                self._is_actively_drawing = True
                self.draw_on_mask(self.last_point, scene_pos)
                self.last_point = scene_pos
                
        elif self.dragging_box and self.current_tool == 'inference_box':
            # Handle dragging/resizing inference box
            if self.dragging_handle == 'move':
                # Move entire box
                new_x = scene_pos.x() - self.drag_offset.x()
                new_y = scene_pos.y() - self.drag_offset.y()
                self.inference_box_rect.moveTo(new_x, new_y)
                self._update_inference_box_display()
            elif self.dragging_handle in ['tl', 'tr', 'bl', 'br']:
                # Resize from corner
                rect = self.inference_box_rect
                if self.dragging_handle == 'tl':
                    rect.setTopLeft(scene_pos)
                elif self.dragging_handle == 'tr':
                    rect.setTopRight(scene_pos)
                elif self.dragging_handle == 'bl':
                    rect.setBottomLeft(scene_pos)
                elif self.dragging_handle == 'br':
                    rect.setBottomRight(scene_pos)
                self.inference_box_rect = rect.normalized()
                self._update_inference_box_display()
        
        elif self.dragging_bbox and self.show_bboxes:
            # Handle dragging/resizing bbox
            if self.dragging_bbox_handle == 'move':
                # Move entire bbox
                if self.selected_bbox_id and self.selected_bbox_id in self.bbox_items_map:
                    rect_item = self.bbox_items_map[self.selected_bbox_id]
                    rect = rect_item.rect()
                    new_x = scene_pos.x() - self.bbox_drag_offset.x()
                    new_y = scene_pos.y() - self.bbox_drag_offset.y()
                    if self.current_image is not None:
                        image_h, image_w = self.current_image.shape[:2]
                        new_x = max(0.0, min(new_x, image_w - rect.width()))
                        new_y = max(0.0, min(new_y, image_h - rect.height()))
                    rect.moveTo(new_x, new_y)
                    rect_item.setRect(rect)
                    self._update_bbox_handles()
                    self._update_bbox_dimension_label(rect)
            elif self.dragging_bbox_handle in [
                'tl', 'tm', 'tr', 'ml', 'mr', 'bl', 'bm', 'br'
            ]:
                # Resize from a fixed opposite edge/corner. Using the original
                # rectangle prevents a dragged handle from changing identity.
                if self.selected_bbox_id and self.selected_bbox_id in self.bbox_items_map:
                    rect_item = self.bbox_items_map[self.selected_bbox_id]
                    original_rect = self.bbox_original_rect or QRectF(rect_item.rect())
                    bounds = None
                    if self.current_image is not None:
                        image_h, image_w = self.current_image.shape[:2]
                        bounds = QRectF(0, 0, image_w, image_h)
                    rect = self._resize_bbox_rect(
                        original_rect,
                        self.dragging_bbox_handle,
                        scene_pos,
                        minimum_size=3.0,
                        bounds=bounds
                    )
                    rect_item.setRect(rect)
                    self._update_bbox_handles()
                    self._update_bbox_dimension_label(rect)
                
        else:
            super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        """Hide brush footprint cursor when the mouse leaves the canvas."""
        self._clear_brush_cursor_preview()
        self._last_brush_cursor_pos = None
        self.cursor_views.clear()
        self._set_default_cursor_for_current_tool()
        super().leaveEvent(event)
            
    def mouseReleaseEvent(self, event):
        """Handle mouse release"""
        if self.current_image is None:
            return

        if self.current_tool == 'keypoint' and self.keypoint_layer.handle_mouse_release(
                event, self.mapToScene(event.pos())):
            event.accept()
            return

        if self._pending_switch_tap is not None:
            pending_tap = self._pending_switch_tap
            moved = self._pending_switch_tap_moved(event)
            self._cancel_pending_instance_switch_tap(reset_sequence=moved)
            if not moved:
                self._complete_instance_switch_tap(
                    pending_tap['instance_id'],
                    pending_tap['category']
                )
            event.accept()
            return
            
        scene_pos = self.mapToScene(event.pos())
        
        if self.is_drawing:
            if self.current_tool == 'measure':
                self._update_measurement_line(self.drawing_start, scene_pos)
                length = self.get_measurement_pixel_length()
                if length > 0:
                    self.measurement_line_completed.emit(length)
                else:
                    self.clear_measurement_line()

            elif self.drawing_new_bbox:
                # Finish drawing new bbox
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                    self.temp_item = None
                
                # Create the new bbox
                rect = QRectF(self.drawing_start, scene_pos).normalized()
                
                # Only create if bbox has minimum size
                if rect.width() > 10 and rect.height() > 10:
                    self._create_new_bbox(rect)
                else:
                    self._remove_dimension_label('bbox_dimension_label_item')
                
                self.drawing_new_bbox = False
                self.is_drawing = False
                self.setToolTip("Click on a bbox to select and edit")
                
            elif self.current_tool == 'sam2_box':
                # Emit box drawn signal
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                    self.temp_item = None
                    
                x1, y1 = int(self.drawing_start.x()), int(self.drawing_start.y())
                x2, y2 = int(scene_pos.x()), int(scene_pos.y())
                self.box_drawn.emit(x1, y1, x2, y2)
                
            elif self.current_tool == 'inference_box':
                # Finish drawing inference box
                if self.temp_item:
                    try:
                        self.scene.removeItem(self.temp_item)
                    except RuntimeError:
                        pass
                    self.temp_item = None
                    
                # Store the box
                rect = QRectF(self.drawing_start, scene_pos).normalized()
                self.set_inference_box(rect)
                self.box_drawn.emit(int(rect.x()), int(rect.y()),
                                   int(rect.right()), int(rect.bottom()))
                
            elif self.current_tool == 'brush' or self.current_tool == 'eraser':
                # Flush any pending visualization updates before finishing
                if self._viz_update_timer.isActive():
                    self._viz_update_timer.stop()
                    self._flush_pending_viz_update()
                
                # Finish drawing - update border now
                self._is_actively_drawing = False
                self._finish_brush_history_step()
                # A new instance has no location until its first stroke ends.
                if self._update_bee_display_colors():
                    self._update_editing_visualization(update_labels=False)
                deleted_empty_instance = False
                if (
                    self._editing_mask is not None and
                    self._edit_bbox() is None and
                    self._should_delete_empty_editing_instance()
                ):
                    instance_id = self.editing_instance_id
                    category = self.editing_instance_category
                    self.delete_instance(instance_id, category=category)
                    deleted_empty_instance = True
                elif self._editing_mask is not None and self.selected_mask_idx == self.editing_instance_id:
                    self.add_selection_border(None, centroid=self._edit_geometry().centroid)
                    self.update_instance_labels()
                
                # Emit annotation_changed now that drawing is complete
                if not deleted_empty_instance:
                    self.annotation_changed. emit()
                
            self.is_drawing = False
        elif self.dragging_box:
            # Finish dragging inference box
            self.dragging_box = False
            self.dragging_handle = None
            self.drag_offset = None
        elif self.dragging_bbox:
            # Finish dragging/resizing bbox
            if self.selected_bbox_id and self.selected_bbox_id in self.bbox_items_map:
                # Update the annotation metadata with new bbox coordinates
                rect_item = self.bbox_items_map[self.selected_bbox_id]
                rect = rect_item.rect()
                self.annotation_metadata[self.selected_bbox_id]['bbox'] = [
                    int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height())
                ]
                # Update labels to reflect new position
                self.update_instance_labels()
                # Emit annotation changed signal
                self.annotation_changed.emit()
            self.dragging_bbox = False
            self.dragging_bbox_handle = None
            self.bbox_drag_offset = None
            self.bbox_original_rect = None
        else:
            super().mouseReleaseEvent(event)
    
    def set_inference_box(self, rect):
        """Set the inference box rectangle and display it with handles"""
        self.inference_box_rect = rect
        self._update_inference_box_display()
    
    def clear_inference_box(self):
        """Remove the inference box from display"""
        if self.inference_box_item:
            try:
                self.scene.removeItem(self.inference_box_item)
            except RuntimeError:
                pass
            self.inference_box_item = None
        for handle in self.inference_box_handles:
            try:
                self.scene.removeItem(handle)
            except RuntimeError:
                pass
        self.inference_box_handles = []
        self.inference_box_rect = None
    
    def get_inference_box(self):
        """Get the current inference box coordinates as (x1, y1, x2, y2)"""
        if self.inference_box_rect:
            return (int(self.inference_box_rect.x()), int(self.inference_box_rect.y()),
                    int(self.inference_box_rect.right()), int(self.inference_box_rect.bottom()))
        return None
    
    def _update_inference_box_display(self):
        """Update the visual display of the inference box with handles"""
        # Remove old graphics items
        if self.inference_box_item:
            try:
                self.scene.removeItem(self.inference_box_item)
            except RuntimeError:
                pass
        for handle in self.inference_box_handles:
            try:
                self.scene.removeItem(handle)
            except RuntimeError:
                pass
        self.inference_box_handles = []
        
        if not self.inference_box_rect:
            return
        
        from PyQt6.QtWidgets import QGraphicsRectItem, QGraphicsEllipseItem
        
        # Draw main box
        self.inference_box_item = QGraphicsRectItem(self.inference_box_rect)
        self.inference_box_item.setPen(QPen(QColor(255, 165, 0), 3))  # Orange
        self.inference_box_item.setZValue(1000)
        self.scene.addItem(self.inference_box_item)
        
        # Draw corner handles
        handle_size = 10
        corners = [
            ('tl', self.inference_box_rect.topLeft()),
            ('tr', self.inference_box_rect.topRight()),
            ('bl', self.inference_box_rect.bottomLeft()),
            ('br', self.inference_box_rect.bottomRight())
        ]
        
        for corner_name, point in corners:
            handle = QGraphicsEllipseItem(
                point.x() - handle_size/2, point.y() - handle_size/2,
                handle_size, handle_size
            )
            handle.setPen(QPen(QColor(255, 165, 0), 2))
            handle.setBrush(QBrush(QColor(255, 255, 255)))
            handle.setZValue(1001)
            handle.setData(0, corner_name)  # Store corner name in item data
            self.scene.addItem(handle)
            self.inference_box_handles.append(handle)
    
    def _get_handle_at_pos(self, pos):
        """Check if position is near a handle or inside box, return handle type"""
        if not self.inference_box_rect:
            return None
        
        handle_size = 15  # Slightly larger hit area
        
        # Check corners
        corners = {
            'tl': self.inference_box_rect.topLeft(),
            'tr': self.inference_box_rect.topRight(),
            'bl': self.inference_box_rect.bottomLeft(),
            'br': self.inference_box_rect.bottomRight()
        }
        
        for corner_name, point in corners.items():
            dx = abs(pos.x() - point.x())
            dy = abs(pos.y() - point.y())
            if dx < handle_size and dy < handle_size:
                return corner_name
        
        return None

    def _clamp_point_to_image(self, point):
        """Return a scene point constrained to valid image pixel coordinates."""
        if self.current_image is None:
            return QPointF(point)
        image_h, image_w = self.current_image.shape[:2]
        return QPointF(
            max(0.0, min(float(point.x()), float(image_w - 1))),
            max(0.0, min(float(point.y()), float(image_h - 1)))
        )

    def _add_no_draw_polygon_point(self, scene_pos):
        """Append a vertex to the in-progress protected polygon."""
        point = self._clamp_point_to_image(scene_pos)
        if self.no_draw_polygon_points:
            previous = self.no_draw_polygon_points[-1]
            if (
                abs(previous.x() - point.x()) < 0.5 and
                abs(previous.y() - point.y()) < 0.5
            ):
                return
        self.no_draw_polygon_points.append(point)
        self._last_no_draw_cursor_pos = None
        self._remove_dimension_label('polygon_dimension_label_item')
        self._update_no_draw_polygon_preview()

    def _update_no_draw_polygon_preview(self, cursor_pos=None):
        """Draw the open polygon and its vertices above annotation overlays."""
        if not self.no_draw_polygon_points:
            self._remove_no_draw_polygon_preview()
            return

        path = QPainterPath()
        first = self.no_draw_polygon_points[0]
        path.moveTo(first)
        for point in self.no_draw_polygon_points[1:]:
            path.lineTo(point)
        if cursor_pos is not None:
            path.lineTo(self._clamp_point_to_image(cursor_pos))
        for point in self.no_draw_polygon_points:
            path.addEllipse(QRectF(point.x() - 3, point.y() - 3, 6, 6))

        if self.no_draw_preview_item is None:
            self.no_draw_preview_item = QGraphicsPathItem()
            pen = QPen(QColor(255, 45, 45), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.no_draw_preview_item.setPen(pen)
            self.no_draw_preview_item.setBrush(QBrush(QColor(255, 45, 45)))
            self.no_draw_preview_item.setZValue(242)
            self.scene.addItem(self.no_draw_preview_item)
        self.no_draw_preview_item.setPath(path)

    def _remove_no_draw_polygon_preview(self):
        if self.no_draw_preview_item is not None:
            try:
                if self.no_draw_preview_item.scene() == self.scene:
                    self.scene.removeItem(self.no_draw_preview_item)
            except (RuntimeError, AttributeError):
                pass
        self.no_draw_preview_item = None

    def _undo_no_draw_polygon_point(self):
        """Remove the most recently placed vertex from the open polygon."""
        if not self.no_draw_polygon_points:
            return False
        self.no_draw_polygon_points.pop()
        self._update_no_draw_polygon_preview()
        if self.no_draw_polygon_points and self._last_no_draw_cursor_pos is not None:
            self._update_polygon_dimension_label(self._last_no_draw_cursor_pos)
        else:
            self._remove_dimension_label('polygon_dimension_label_item')
        return True

    def _cancel_no_draw_polygon(self):
        """Discard only the currently open polygon."""
        self.no_draw_polygon_points = []
        self._last_no_draw_cursor_pos = None
        self._remove_no_draw_polygon_preview()
        self._remove_dimension_label('polygon_dimension_label_item')

    def _finish_no_draw_polygon(self):
        """Close and activate the current protected polygon."""
        if len(self.no_draw_polygon_points) < 3:
            return False

        polygon = [
            (int(round(point.x())), int(round(point.y())))
            for point in self.no_draw_polygon_points
        ]
        contour = np.asarray(polygon, dtype=np.int32)
        if abs(cv2.contourArea(contour)) < 1.0:
            return False

        self.no_draw_zone_polygons.append(polygon)
        self.no_draw_polygon_points = []
        self._last_no_draw_cursor_pos = None
        self._remove_no_draw_polygon_preview()
        self._remove_dimension_label('polygon_dimension_label_item')

        polygon_item = QGraphicsPolygonItem(
            QPolygonF([QPointF(x, y) for x, y in polygon])
        )
        pen = QPen(QColor(255, 35, 35), 2, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        polygon_item.setPen(pen)
        fill = QBrush(QColor(255, 35, 35, 80))
        fill.setStyle(Qt.BrushStyle.BDiagPattern)
        polygon_item.setBrush(fill)
        polygon_item.setZValue(240)
        self.scene.addItem(polygon_item)
        self.no_draw_zone_items.append(polygon_item)
        self._rebuild_no_draw_zone_mask()
        return True

    def _rebuild_no_draw_zone_mask(self):
        """Rasterize the union of completed polygons for fast stroke clipping."""
        if self.current_image is None or not self.no_draw_zone_polygons:
            self.no_draw_zone_mask = None
            return
        image_h, image_w = self.current_image.shape[:2]
        protected = np.zeros((image_h, image_w), dtype=np.uint8)
        contours = [
            np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
            for polygon in self.no_draw_zone_polygons
        ]
        cv2.fillPoly(protected, contours, 255)
        self.no_draw_zone_mask = protected

    def clear_no_draw_zones(self):
        """Remove all current-frame protected polygons and return their count."""
        removed_count = len(self.no_draw_zone_polygons)
        self._cancel_no_draw_polygon()
        for item in self.no_draw_zone_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                pass
        self.no_draw_zone_items = []
        self.no_draw_zone_polygons = []
        self.no_draw_zone_mask = None
        return removed_count
            
    def draw_on_mask(self, start_pos, end_pos):
        """Draw on the current mask with brush/eraser"""
        # Initialize appropriate mask if needed
        if self.current_image is not None:
            h, w = self.current_image.shape[:2]
        else:
            return
        
        if self._get_mask_array_by_category(self.current_annotation_type) is None:
            self._set_mask_array_by_category(
                self.current_annotation_type, np.zeros((h, w), dtype=np.int32))

        if self.selected_mask_idx <= 0:
            return
        
        # Start editing mode if not already active
        was_tracking_brush_step = self._brush_step_active
        selected_category = self.selected_instance_category or self.current_annotation_type
        if (self.editing_instance_id != self.selected_mask_idx or
            self.editing_instance_category != selected_category):
            self.start_editing_instance(
                self.selected_mask_idx,
                category=selected_category
            )
            if was_tracking_brush_step:
                self._brush_step_active = True
                self._brush_step_start_snapshot = None
        self._capture_brush_step_start_if_needed()
            
        instance_id = self.selected_mask_idx
        
        # Convert to image coordinates
        x1, y1 = int(start_pos.x()), int(start_pos.y())
        x2, y2 = int(end_pos.x()), int(end_pos.y())
        
        # Calculate a small stroke raster so protected pixels never reach the
        # editing mask. This applies equally to additive and erasing strokes.
        half_brush = self.brush_size // 2 + 1
        min_x = max(0, min(x1, x2) - half_brush)
        max_x = min(self._editing_mask.shape[1], max(x1, x2) + half_brush + 1)
        min_y = max(0, min(y1, y2) - half_brush)
        max_y = min(self._editing_mask.shape[0], max(y1, y2) + half_brush + 1)

        if max_x <= min_x or max_y <= min_y:
            return

        stroke_mask = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
        cv2.line(
            stroke_mask,
            (x1 - min_x, y1 - min_y),
            (x2 - min_x, y2 - min_y),
            255,
            self.brush_size
        )
        allowed_pixels = stroke_mask > 0
        if (
            self.no_draw_zone_mask is not None and
            self.no_draw_zone_mask.shape == self._editing_mask.shape
        ):
            allowed_pixels &= (
                self.no_draw_zone_mask[min_y:max_y, min_x:max_x] == 0
            )
        if not np.any(allowed_pixels):
            return

        editing_crop = self._editing_mask[min_y:max_y, min_x:max_x]
        editing_crop[allowed_pixels] = 255 if self.current_tool == 'brush' else 0
        self._edit_buffer_changed()
        
        # Repaint from the actual edit mask, so unchanged/protected pixels in the
        # bounding rectangle retain their exact values without a full-frame dirty mask.
        if self._dirty_region is None:
            self._dirty_region = (min_x, min_y, max_x, max_y)
        else:
            left, top, right, bottom = self._dirty_region
            self._dirty_region = (min(left, min_x), min(top, min_y),
                                  max(right, max_x), max(bottom, max_y))
        
        # Schedule throttled visualization update
        if not self._viz_update_timer.isActive():
            self._viz_update_timer.start()
        
        # Only emit annotation_changed for final stroke (on release) to avoid slowdown

    def fill_enclosed_region_at(self, scene_pos, *, use_neighbor_masks=False,
                                use_bee_masks=False):
        """Fill the enclosed blank region under the cursor in the editing mask.

        The current instance's nonzero pixels act as the boundary. Optionally,
        other same-category masks also act as boundaries, regardless of display
        visibility; for brood, every brood stage (queen brood included) counts,
        since neighbouring cells are often at different stages. Hive editing can
        explicitly use bee masks as boundaries too.
        Bounding boxes never block filling; existing overlap pixels are kept.
        If the region reaches the image edge, no fill is applied.
        """
        if self.current_image is None:
            return False

        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()

        if self._editing_mask is None or self.editing_instance_id <= 0:
            print("Fill skipped: no active brush-edit instance.")
            return False

        if use_bee_masks and self.editing_instance_category != 'hive':
            print("Fill skipped: select a hive instance to fill to bee masks.")
            return False

        x = int(scene_pos.x())
        y = int(scene_pos.y())
        h, w = self._editing_mask.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            print("Fill skipped: click was outside the image.")
            return False

        if self._editing_mask[y, x] > 0:
            print("Fill skipped: click inside the unfilled enclosed area, not on the outline.")
            return False

        boundary_mask = None
        if use_neighbor_masks:
            category = self.editing_instance_category
            for neighbor_category in (BROOD_ANNOTATION_CATEGORIES if category in BROOD_ANNOTATION_CATEGORIES
                                      else (category,)):
                neighbors = self._get_mask_array_by_category(neighbor_category)
                if neighbors is None:
                    continue
                # Instance IDs are unique across categories, so this only drops the active mask.
                pixels = (neighbors > 0) & (neighbors != self.editing_instance_id)
                boundary_mask = pixels if boundary_mask is None else boundary_mask | pixels
        if use_bee_masks:
            bees = self._get_mask_array_by_category('bee')
            if bees is not None:
                boundary_mask = bees > 0 if boundary_mask is None else boundary_mask | (bees > 0)
        if boundary_mask is not None and boundary_mask[y, x]:
            print("Fill skipped: click in the unfilled area, not on a boundary mask.")
            return False

        fill_region = enclosed_mask_region(
            self._editing_mask, (x, y), protected_mask=self.no_draw_zone_mask,
            boundary_mask=boundary_mask,
        )
        if fill_region is None:
            print("Fill skipped: the clicked region is open or protected.")
            return False

        self._push_current_brush_undo_snapshot()
        self._editing_mask[fill_region] = 255
        self._edit_buffer_changed()
        self._update_editing_visualization_incremental(fill_region)

        if self.selected_mask_idx == self.editing_instance_id:
            self.add_selection_border(None, centroid=self._edit_geometry().centroid)
            self.update_instance_labels()

        self.annotation_changed.emit()
        return True

    def subtract_enclosed_region_at(self, scene_pos):
        """Remove the enclosed filled region under the cursor from the editing mask.

        This is the inverse of fill_enclosed_region_at: blank pixels act as the
        boundary, so the user should erase/trace a closed outline inside the
        active mask, then right-click inside the filled area to subtract it.
        """
        if self.current_image is None:
            return False

        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()

        if self._editing_mask is None or self.editing_instance_id <= 0:
            print("Subtract skipped: no active brush-edit instance.")
            return False

        x = int(scene_pos.x())
        y = int(scene_pos.y())
        h, w = self._editing_mask.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            print("Subtract skipped: click was outside the image.")
            return False

        if self._editing_mask[y, x] == 0:
            print("Subtract skipped: click inside the filled area to remove, not on the erased outline.")
            return False

        subtract_region = enclosed_mask_region(
            self._editing_mask, (x, y), filled=True,
            protected_mask=self.no_draw_zone_mask,
        )
        if subtract_region is None:
            print("Subtract skipped: the clicked region is open or protected.")
            return False

        current_pixels = self._editing_mask > 0
        if not np.any(current_pixels & ~subtract_region):
            print("Subtract skipped: region would remove the entire active mask.")
            return False

        self._push_current_brush_undo_snapshot()
        self._editing_mask[subtract_region] = 0
        self._edit_buffer_changed()
        self._update_editing_visualization_incremental(subtract_region)

        if self.selected_mask_idx == self.editing_instance_id:
            self.add_selection_border(None, centroid=self._edit_geometry().centroid)
            self.update_instance_labels()

        self.annotation_changed.emit()
        return True

    def _clear_brush_history(self):
        """Clear brush/eraser undo history for the active edit session."""
        self.brush_undo_stack = []
        self.brush_redo_stack = []
        self._brush_step_active = False
        self._brush_step_start_snapshot = None

    def _make_editing_mask_snapshot(self):
        """Return a compressed binary snapshot of the active editing mask."""
        if self._editing_mask is None or self.editing_instance_id <= 0:
            return None

        # One bit per pixel inside the mask's bounding box. Packing the whole frame took 4 ms at
        # the start of every stroke and again at its end.
        bbox = self._edit_bbox()
        if bbox is None:
            data = np.zeros(0, dtype=np.uint8)
        else:
            x, y, width, height = bbox
            data = np.packbits(self._editing_mask[y:y + height, x:x + width].reshape(-1) > 0)
        return {
            'instance_id': self.editing_instance_id,
            'category': self.editing_instance_category,
            'shape': self._editing_mask.shape,
            'bbox': bbox,
            'data': data
        }

    def _snapshots_equal(self, first, second):
        """Compare two compressed editing-mask snapshots."""
        if first is None or second is None:
            return first is second
        return (
            first['instance_id'] == second['instance_id'] and
            first.get('category') == second.get('category') and
            first['shape'] == second['shape'] and
            first['bbox'] == second['bbox'] and
            np.array_equal(first['data'], second['data'])
        )

    def _restore_editing_mask_snapshot(self, snapshot):
        """Restore a compressed editing-mask snapshot."""
        if snapshot is None:
            return False

        instance_id = snapshot['instance_id']
        category = snapshot.get('category') or self.annotation_metadata.get(
            instance_id, {}
        ).get('category', self.current_annotation_type)
        restored = np.zeros(snapshot['shape'], dtype=np.uint8)
        if snapshot['bbox'] is not None:
            x, y, width, height = snapshot['bbox']
            bits = np.unpackbits(snapshot['data'], count=width * height)
            restored[y:y + height, x:x + width] = bits.reshape(height, width) * 255
        self.editing_mask = restored
        self.editing_instance_id = instance_id
        self.editing_instance_category = category
        self.selected_mask_idx = instance_id
        self.selected_instance_category = category
        self._dirty_region = None

        self._update_editing_visualization()
        self.annotation_changed.emit()
        return True

    def _trim_brush_stack(self, stack):
        """Keep a brush history stack within the configured limit."""
        overflow = len(stack) - self.brush_history_limit
        if overflow > 0:
            del stack[:overflow]

    def _push_current_brush_undo_snapshot(self):
        """Push the current editing mask onto the undo stack."""
        snapshot = self._make_editing_mask_snapshot()
        if snapshot is None:
            return False
        self.brush_undo_stack.append(snapshot)
        self._trim_brush_stack(self.brush_undo_stack)
        self.brush_redo_stack.clear()
        return True

    def _begin_brush_history_step(self):
        """Start tracking one brush/eraser drag as a single undo step."""
        self._brush_step_active = True
        self._brush_step_start_snapshot = None
        self._capture_brush_step_start_if_needed()

    def _capture_brush_step_start_if_needed(self):
        """Capture the pre-edit mask once the editing mask exists."""
        if not self._brush_step_active or self._brush_step_start_snapshot is not None:
            return
        self._brush_step_start_snapshot = self._make_editing_mask_snapshot()

    def _finish_brush_history_step(self):
        """Finish the active brush/eraser drag and save it if it changed."""
        if not self._brush_step_active:
            return

        start_snapshot = self._brush_step_start_snapshot
        current_snapshot = self._make_editing_mask_snapshot()
        self._brush_step_active = False
        self._brush_step_start_snapshot = None

        if start_snapshot is None or current_snapshot is None:
            return
        if self._snapshots_equal(start_snapshot, current_snapshot):
            return

        self.brush_undo_stack.append(start_snapshot)
        self._trim_brush_stack(self.brush_undo_stack)
        self.brush_redo_stack.clear()
        
    def add_mask(self, mask, mask_id=None, color=None, rebuild_viz=True, category=None):
        """Add a new mask based on current annotation type
        
        Args:
            mask: Binary mask array (H×W with 0/255 or True/False values)
            mask_id: Optional persistent ID for bee masks (ignored for chamber/hive)
            color: Optional (r,g,b) color tuple. If None, uses default for type
            rebuild_viz: If True, rebuild visualization immediately
            category: Override annotation type ('bee', 'chamber', 'hive'). Defaults to current_annotation_type.
        """
        if not isinstance(mask, np.ndarray):
            return
        
        # Resolve effective category
        effective_category = category if category is not None else self.current_annotation_type

        # Convert binary mask to boolean
        binary_mask = mask > 0 if mask.dtype != bool else mask
        
        if effective_category not in CATEGORIES:
            raise ValueError(f'Unknown annotation category: {effective_category}')
        self._add_bee_mask(binary_mask, mask_id, color, rebuild_viz, category=effective_category)

    def _add_bee_mask(self, binary_mask, mask_id=None, color=None, rebuild_viz=True, category='bee'):
        """Add an instance mask to the appropriate mask array (bee, chamber, or hive)
        
        Args:
            binary_mask: Boolean array indicating instance pixels
            mask_id: Optional persistent ID for this instance
            color: Optional (r,g,b) color tuple
            rebuild_viz: If True, rebuild visualization immediately
            category: Instance category ('bee', 'chamber', 'hive', or 'pollen')
        """
        mask_array_name = f'{category}_mask'
        if category not in CATEGORIES:
            raise ValueError(f'Unknown annotation category: {category}')

        # Initialize mask if needed
        if getattr(self, mask_array_name) is None:
            h, w = binary_mask.shape[:2]
            setattr(self, mask_array_name, np.zeros((h, w), dtype=np.int32))
            self._overlay_current = False
        
        mask_array = getattr(self, mask_array_name)
        
        # Guard against stale callbacks (e.g. async SAM2) where the mask shape
        # no longer matches the re-initialised mask array (different video frame size).
        if binary_mask.shape[:2] != mask_array.shape[:2]:
            print(f"Warning: add_mask ignored – binary_mask shape {binary_mask.shape[:2]} "
                  f"doesn't match {mask_array_name} shape {mask_array.shape[:2]} "
                  f"(likely stale async result from previous video)")
            return
        
        # Assign or use provided mask ID
        if mask_id is None:
            mask_id = self.next_mask_id
            self.next_mask_id += 1
        else:
            # Update next_mask_id if necessary to avoid conflicts
            if mask_id >= self.next_mask_id:
                self.next_mask_id = mask_id + 1

        self.set_instance_visible(mask_id, category, True, rebuild=False)
        
        # Include neighbors whose pixels are replaced by this mask. Saying where the mask is lets
        # each of them be found again there instead of in the whole frame.
        affected_ids = set(np.unique(mask_array[binary_mask])) | {mask_id}
        mask_array[binary_mask] = mask_id
        added_box = self.get_mask_bbox(binary_mask)
        self._geometry_cache.invalidate_instances(category, affected_ids, region=added_box or (0, 0, 0, 0))
        if added_box is not None:
            self._stale_overlay_regions.append(added_box)
        
        # Mark combined mask cache as dirty
        self._combined_mask_dirty = True
        
        # Invalidate cached instance IDs since we added a new one
        self._cached_instance_ids = None
        
        # Store color based on category. Non-bee categories always use fixed
        # category colors, even if a stale per-instance color was passed in.
        self.ensure_instance_color(mask_id, category, preferred_color=color)
        
        # Initialize metadata and store category
        if mask_id not in self.annotation_metadata:
            self.annotation_metadata[mask_id] = {}
        self.annotation_metadata[mask_id]['category'] = category
        
        # Rebuild visualization only if requested
        if rebuild_viz:
            self.rebuild_visualizations()
        self.selected_mask_idx = mask_id
        
        # Emit signal to notify that annotations have changed
        self.annotation_changed.emit()
    
    def _add_chamber_mask(self, binary_mask, mask_id=None, color=None, rebuild_viz=True):
        """Add chamber instance to combined mask with category='chamber'
        
        Args:
            binary_mask: Boolean array indicating chamber pixels
            mask_id: Optional persistent ID for this instance
            color: Optional (r,g,b) color tuple. If None, uses default red for chamber
            rebuild_viz: If True, rebuild visualization immediately
        """
        # Add as a regular instance with chamber category
        self._add_bee_mask(binary_mask, mask_id=mask_id, color=color, rebuild_viz=rebuild_viz, category='chamber')
    
    def _add_hive_mask(self, binary_mask, mask_id=None, color=None, rebuild_viz=True):
        """Add hive instance to combined mask with category='hive'
        
        Args:
            binary_mask: Boolean array indicating hive pixels
            mask_id: Optional persistent ID for this instance
            color: Optional (r,g,b) color tuple. If None, uses default yellow for hive
            rebuild_viz: If True, rebuild visualization immediately
        """
        # Add as a regular instance with hive category
        self._add_bee_mask(binary_mask, mask_id=mask_id, color=color, rebuild_viz=rebuild_viz, category='hive')
    
    def _add_pollen_mask(self, binary_mask, mask_id=None, color=None, rebuild_viz=True):
        """Add pollen instance to combined mask with category='pollen'
        
        Args:
            binary_mask: Boolean array indicating pollen pixels
            mask_id: Optional persistent ID for this instance
            color: Optional (r,g,b) color tuple. If None, uses default orange for pollen
            rebuild_viz: If True, rebuild visualization immediately
        """
        # Add as a regular instance with pollen category
        self._add_bee_mask(binary_mask, mask_id=mask_id, color=color, rebuild_viz=rebuild_viz, category='pollen')
    
    def _get_mask_array_for_instance(self, instance_id, category=None):
        """Get the appropriate mask array for a given instance ID
        
        Args:
            instance_id: Instance ID to look up
            category: Optional explicit category CATEGORIES
            
        Returns:
            Tuple of (mask_array, category) or (None, None) if not found
        """
        if instance_id <= 0:
            return None, None
        
        # Use explicit category first. Otherwise prefer selection/editing state
        # before falling back to metadata; duplicate same-ID masks can otherwise
        # make the wrong category win.
        if category is None and instance_id == self.editing_instance_id:
            category = self.editing_instance_category
        if category is None and instance_id == self.selected_mask_idx:
            category = self.selected_instance_category
        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get('category')
        if category is None:
            for candidate_category, candidate_mask in self._mask_sources():
                if candidate_mask is not None and np.any(candidate_mask == instance_id):
                    category = candidate_category
                    break
        if category is None:
            category = 'bee'
        
        return self._get_mask_array_by_category(category), category

    def _find_instance_at_point(self, x, y, category=None):
        """Find which instance (if any) is at the given point

        Args:
            x: X coordinate
            y: Y coordinate
            category: If given ('bee', 'chamber', 'hive', or 'pollen'), only search that
                      type's mask. Otherwise all masks are searched.

        Returns:
            Instance ID at that point, or 0 if no instance
        """
        instance_id, _ = self._find_instance_entry_at_point(x, y, category)
        return instance_id
    
    def _get_binary_mask_for_instance(self, instance_id):
        """Get binary mask for a specific instance ID
        
        Args:
            instance_id: Instance ID to extract
            
        Returns:
            Binary mask (H×W uint8) or None if instance not found
        """
        if instance_id <= 0:
            return None
        
        # Find which mask contains this instance
        mask_array, category = self._get_mask_array_for_instance(instance_id)
        if mask_array is not None:
            return (mask_array == instance_id).astype(np.uint8) * 255
        
        return None
    
    def change_instance_category(self, instance_id, new_category, old_category=None):
        """Move an instance from its current category to a new category
        
        Args:
            instance_id: Instance ID to move
            new_category: New category ('bee', 'chamber', 'hive', or 'pollen')
            old_category: Optional current category, used when the same numeric
                instance ID exists in multiple category masks.
        """
        if instance_id <= 0:
            return

        valid_categories = CATEGORIES
        if new_category not in valid_categories:
            print(f"Warning: Unknown category '{new_category}'")
            return

        categories = MASK_ATTRIBUTES
        found_categories = []
        mask_shape = None

        editing_matches = (
            self.editing_instance_id == instance_id and
            self._editing_mask is not None and
            (
                old_category is None or
                self.editing_instance_category is None or
                self.editing_instance_category == old_category
            )
        )
        if editing_matches:
            mask_shape = self._editing_mask.shape
            if self.editing_instance_category:
                found_categories.append(self.editing_instance_category)

        for category, mask_attr in categories:
            mask_array = getattr(self, mask_attr)
            if mask_array is None:
                continue
            if mask_shape is None:
                mask_shape = mask_array.shape
            if mask_array.shape != mask_shape:
                continue
            if np.any(mask_array == instance_id):
                found_categories.append(category)

        if mask_shape is None and self.current_image is not None:
            mask_shape = self.current_image.shape[:2]

        source_pixels = (
            np.zeros(mask_shape, dtype=bool)
            if mask_shape is not None else None
        )
        if editing_matches and source_pixels is not None:
            source_pixels |= self._editing_mask > 0

        for _category, mask_attr in categories:
            mask_array = getattr(self, mask_attr)
            if mask_array is None or source_pixels is None:
                continue
            if mask_array.shape != source_pixels.shape:
                continue
            source_pixels |= mask_array == instance_id

        has_pixels = source_pixels is not None and np.any(source_pixels)
        if not has_pixels and instance_id not in self.annotation_metadata:
            print(f"Warning: Instance {instance_id} not found in any mask")
            return

        old_color = self.mask_colors.get(instance_id)
        old_metadata = dict(self.annotation_metadata.get(instance_id, {}))
        old_category_label = old_category or old_metadata.get('category')
        if not old_category_label and found_categories:
            old_category_label = ','.join(sorted(set(found_categories)))
        if not old_category_label:
            old_category_label = 'unknown'

        # Remove this numeric ID from every stored category mask first. The app
        # treats instance IDs as globally unique, so moving a category should also
        # clean up stale duplicate rows from previous failed moves.
        for _category, mask_attr in categories:
            mask_array = getattr(self, mask_attr)
            if mask_array is not None:
                mask_array[mask_array == instance_id] = 0
                if _category in found_categories or _category == new_category:
                    self._geometry_cache.invalidate_instances(_category, (instance_id,))

        # Active edits are exported through their category's mask array too.
        # Ensure a newly used category exists before changing the edit's category.
        if has_pixels and self._get_mask_array_by_category(new_category) is None:
            self._set_mask_array_by_category(new_category, np.zeros(mask_shape, dtype=np.int32))

        if editing_matches:
            if source_pixels is not None:
                self.editing_mask = source_pixels.astype(np.uint8) * 255
            self.editing_instance_category = new_category
            self.selected_mask_idx = instance_id
            self.selected_instance_category = new_category
            # Brush undo/redo changes pixels, not an independently chosen category.
            snapshots = self.brush_undo_stack + self.brush_redo_stack + [self._brush_step_start_snapshot]
            for snapshot in snapshots:
                if snapshot is not None and snapshot['instance_id'] == instance_id:
                    snapshot['category'] = new_category
        elif has_pixels:
            # Add instance to the new mask array with the same ID.
            new_mask_array = self._get_mask_array_by_category(new_category)
            affected_ids = set(np.unique(new_mask_array[source_pixels])) | {instance_id}
            new_mask_array[source_pixels] = instance_id
            self._geometry_cache.invalidate_instances(new_category, affected_ids)

        self.annotation_metadata[instance_id] = old_metadata
        self.annotation_metadata[instance_id]['category'] = new_category

        for category, _mask_attr in categories:
            self.hidden_instance_keys.discard(self._instance_key(instance_id, category))
        self.set_instance_visible(instance_id, new_category, True, rebuild=False)

        # Update color. Non-bee categories have fixed colors; bees keep their
        # prior bee color when available.
        previous_category = old_category or old_metadata.get('category')
        preferred_color = old_color if previous_category == 'bee' else None
        self.ensure_instance_color(
            instance_id,
            new_category,
            preferred_color=preferred_color
        )
        
        # Invalidate caches
        self._combined_mask_dirty = True
        self._cached_instance_ids = None
        
        # Rebuild visualization
        self.rebuild_visualizations()
        if editing_matches:
            self._update_editing_visualization(update_labels=False)
        
        # Emit signal that annotations changed
        self.annotation_changed.emit()
        self.instance_selected.emit(instance_id, new_category)
        
        print(f"Moved instance {instance_id} from {old_category_label} to {new_category}")
    
    def _mask_sources(self):
        return [(category, getattr(self, attr, None)) for category, attr in MASK_ATTRIBUTES]

    def _stored_instance_ids(self, category, mask_array):
        return self._geometry_cache.instance_ids(category, mask_array)

    def get_instance_geometry(self, instance_id, category=None):
        mask_array, category = self._get_mask_array_for_instance(instance_id, category)
        if (instance_id == self.editing_instance_id and category == self.editing_instance_category
                and self._editing_mask is not None):
            # The edit buffer is also written by SAM2/refinement and undo/redo, so it is
            # measured apart from the stored masks, once after each change to it.
            return self._edit_geometry()
        return self._geometry_cache.geometry(category, mask_array, instance_id)

    def _get_mask_array_by_category(self, category):
        return getattr(self, f'{category}_mask', None) if category in CATEGORIES else None

    def _set_mask_array_by_category(self, category, mask_array):
        if category not in CATEGORIES:
            raise ValueError(f'Unknown annotation category: {category}')
        setattr(self, f'{category}_mask', mask_array)
        self._geometry_cache.invalidate(category)

    def _instance_key(self, instance_id, category=None):
        """Stable key for per-instance UI state."""
        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get('category')
        if category is None and instance_id == self.editing_instance_id:
            category = self.editing_instance_category
        if category is None and instance_id == self.selected_mask_idx:
            category = self.selected_instance_category
        if category is None:
            category = 'bee'
        return (str(category), int(instance_id))

    def _erase_stored_instance(self, category, mask_array, instance_id):
        """Zero one instance in an ID array, reading and writing only its bounding box.

        Returns the (x, y, width, height) that held it, or None if it had no pixels there. The box
        comes from the geometry cache, so nothing is scanned to find out the instance is absent.
        """
        bbox = self._geometry_cache.geometry(category, mask_array, instance_id).bbox
        if bbox is None:
            return None
        x, y, width, height = bbox
        region = mask_array[y:y + height, x:x + width]
        region[region == instance_id] = 0
        self._geometry_cache.invalidate_instances(category, (instance_id,), region=bbox)
        self._stale_overlay_regions.append(bbox)
        self._combined_mask_dirty = True
        return bbox

    def _remove_instance_from_other_category_masks(self, instance_id, keep_category):
        """Ensure one instance ID is represented by only one category mask."""
        removed_categories = []
        for category, mask_attr in MASK_ATTRIBUTES:
            if category == keep_category:
                continue

            mask_array = getattr(self, mask_attr)
            if mask_array is not None and self._erase_stored_instance(
                    category, mask_array, instance_id) is not None:
                removed_categories.append(category)

        if removed_categories:
            self._combined_mask_dirty = True
            self._cached_instance_ids = None
            print(
                f"Removed duplicate instance {instance_id} mask(s) from "
                f"{', '.join(removed_categories)}; keeping {keep_category}."
            )

    def _normalize_duplicate_instance_categories(self):
        """Remove stale duplicate same-ID masks from non-metadata categories."""
        categories = MASK_ATTRIBUTES
        appearances = {}
        for category, mask_attr in categories:
            mask_array = getattr(self, mask_attr)
            if mask_array is None:
                continue
            # The one scan that finds every instance; the instance list and the overlay reuse it.
            for instance_id in self._stored_instance_ids(category, mask_array):
                appearances.setdefault(int(instance_id), []).append(category)

        removed_messages = []
        for instance_id, present_categories in appearances.items():
            if len(present_categories) <= 1:
                continue

            keep_category = self.annotation_metadata.get(instance_id, {}).get('category')
            if keep_category not in present_categories:
                keep_category = present_categories[-1]
                self.annotation_metadata.setdefault(instance_id, {})['category'] = keep_category

            removed_categories = []
            for category, mask_attr in categories:
                if category == keep_category:
                    continue
                mask_array = getattr(self, mask_attr)
                if mask_array is not None and np.any(mask_array == instance_id):
                    mask_array[mask_array == instance_id] = 0
                    removed_categories.append(category)
                    self._geometry_cache.invalidate_instances(category, (instance_id,))

            if removed_categories:
                removed_messages.append(
                    f"{instance_id}: removed {', '.join(removed_categories)}, kept {keep_category}"
                )

        if removed_messages:
            self._combined_mask_dirty = True
            self._cached_instance_ids = None
            print(
                "Cleaned duplicate category masks for instance IDs: " +
                "; ".join(removed_messages)
            )
            return True
        return False

    def get_instance_entries(self):
        """Return category-aware instance entries for UI display."""
        entries = []
        seen = set()

        for category, mask_array in self._mask_sources():
            if mask_array is None:
                continue
            instance_ids = self._stored_instance_ids(category, mask_array)
            for instance_id in instance_ids:
                key = self._instance_key(int(instance_id), category)
                if key not in seen:
                    seen.add(key)
                    entries.append({'id': int(instance_id), 'category': category})

        for instance_id, metadata in self.annotation_metadata.items():
            category = metadata.get('category', 'bee')
            key = self._instance_key(instance_id, category)
            if key not in seen:
                seen.add(key)
                entries.append({'id': int(instance_id), 'category': category})

        if self.editing_instance_id > 0 and self._editing_mask is not None:
            category = self.editing_instance_category or self.annotation_metadata.get(
                self.editing_instance_id, {}
            ).get('category', self.current_annotation_type)
            key = self._instance_key(self.editing_instance_id, category)
            if key not in seen:
                entries.append({'id': int(self.editing_instance_id), 'category': category})

        category_order = {cat: i for i, cat in enumerate(CATEGORIES)}
        return sorted(entries, key=lambda entry: (entry['id'], category_order.get(entry['category'], 99)))
    
    @property
    def combined_mask(self):
        """Legacy compatibility property: provides a readonly combined view of all masks
        
        This dynamically generates a single mask with all instances for backward compatibility.
        Note: This is readonly - modifications won't affect the underlying separate masks.
        Use the appropriate mask (bee_mask, chamber_mask, hive_mask, pollen_mask) directly for modifications.
        
        Returns:
            H×W int32 array with all instance IDs, or None if no masks exist
        """
        sources = [(category, mask) for category, mask in self._mask_sources() if mask is not None]
        if not sources:
            return None
        if self._combined_mask_cache is not None and not self._combined_mask_dirty:
            return self._combined_mask_cache
        h, w = sources[0][1].shape
        combined = np.zeros((h, w), dtype=np.int32)
        for category, mask in sources:
            if mask.shape == (h, w):
                combined[mask > 0] = mask[mask > 0]

        # Cache for future reads
        self._combined_mask_cache = combined
        self._combined_mask_dirty = False
        
        return combined
    
    @combined_mask.setter
    def combined_mask(self, value):
        """Setter for backward compatibility - mark cache as dirty"""
        # Setting to None clears all masks
        if value is None:
            for _category, mask_attr in MASK_ATTRIBUTES:
                setattr(self, mask_attr, None)
            self._geometry_cache.invalidate()
            self._combined_mask_cache = None
            self._combined_mask_dirty = True
        else:
            # For other values, just mark cache as dirty
            # Direct assignment not supported - use set_annotations instead
            self._combined_mask_dirty = True
            self._geometry_cache.invalidate()
            
    def _detach_overlay(self):
        """Take the overlay out of the scene, which deletes the items it owns when it is cleared."""
        self._overlay_current = False
        self._stale_overlay_regions = []
        overlay = self.mask_overlay
        if overlay is None:
            return
        if sip.isdeleted(overlay):
            self.mask_overlay = None
        elif overlay.scene() is not None:
            overlay.scene().removeItem(overlay)

    def _hide_overlay(self, forget=True):
        """Stop showing the overlay. forget says its pixels no longer match the masks; without it
        they are kept, with the rectangles still to repaint, for when it is shown again."""
        if forget:
            self._overlay_current = False
            self._stale_overlay_regions = []
        overlay = self.mask_overlay
        if overlay is None:
            return
        if sip.isdeleted(overlay):
            self.mask_overlay = None
            self._overlay_current = False
        else:
            overlay.setVisible(False)

    def _overlay_for(self, height, width):
        """The overlay layer for a frame of this size, in the scene and visible."""
        overlay = self.mask_overlay
        if overlay is None or sip.isdeleted(overlay) or overlay.frame_shape != (height, width):
            if overlay is not None and not sip.isdeleted(overlay) and overlay.scene() is not None:
                overlay.scene().removeItem(overlay)
            overlay = self.mask_overlay = MaskOverlayItem(height, width)
            self._overlay_current = False
        if overlay.scene() is not self.scene:
            self.scene.addItem(overlay)
        overlay.setVisible(True)
        return overlay

    def overlay_pixels(self):
        """The colours shown for finished masks, or None while no such overlay is shown.

        An H x W array with one premultiplied ARGB value per pixel
        (gui.mask_overlay.premultiplied_argb); 0 is transparent.
        """
        overlay = self.mask_overlay
        if not self._overlay_current or overlay is None or sip.isdeleted(overlay) or not overlay.isVisible():
            return None
        return overlay.pixels

    def _overlay_inputs(self):
        """The switches that decide which finished masks are coloured, and how strongly."""
        return (tuple(sorted(self.annotation_type_visibility.items())),
                frozenset(self.hidden_instance_keys), int(self.mask_opacity),
                bool(self.distinct_bee_colors_enabled))

    def _shown_mask_instances(self):
        """(instance IDs in painting order, {instance ID: (category, ID array)}) for the finished
        instances whose class switch and own switch are on. Later ones are painted over earlier."""
        mask_lookup = {}
        for category, mask_array in self._mask_sources():
            if mask_array is None or not self.annotation_type_visibility.get(category, True):
                continue
            for instance_id in self._stored_instance_ids(category, mask_array):
                if instance_id > 0 and self.is_instance_enabled(instance_id, category):
                    mask_lookup[instance_id] = (category, mask_array)
        render_order = ('chamber', 'hive', 'pollen', 'nectar') + BROOD_ANNOTATION_CATEGORIES + ('bee',)
        instance_ids = [iid for cat in render_order
                        for iid, (category, _) in mask_lookup.items() if category == cat]
        return instance_ids, mask_lookup

    def _paint_overlay(self, instance_ids, mask_lookup, regions=()):
        """Colour the overlay from the ID arrays: all of it if its pixels are not current, else
        only inside the given (x, y, width, height) rectangles, leaving every other pixel as it is."""
        h, w = next(mask.shape for _, mask in self._mask_sources() if mask is not None)
        overlay = self._overlay_for(h, w)
        if not self._overlay_current:
            overlay.clear()
            clips = [(0, 0, w, h)]
        else:
            clips = []
            for x, y, width, height in regions:
                left, top = max(0, int(x)), max(0, int(y))
                right, bottom = min(w, int(x + width)), min(h, int(y + height))
                if right > left and bottom > top:
                    overlay.clear_rectangle(left, top, right, bottom)
                    clips.append((left, top, right, bottom))
        alpha = min(max(int(self.mask_opacity), 0), 255)
        for instance_id in instance_ids:
            category, mask_array = mask_lookup[instance_id]
            # Asked for every instance: this also replaces a stale stored colour of a
            # fixed-colour category.
            color = self.display_color_for_instance(instance_id, category)
            if mask_array.shape[:2] != (h, w):
                print(f"Warning: rebuild_visualizations skipping instance {instance_id} – "
                      f"mask shape {mask_array.shape[:2]} != overlay shape {(h, w)}")
                continue
            bbox = self.get_instance_geometry(instance_id, category).bbox
            if bbox is None:
                continue
            x, y, width, height = bbox
            value = premultiplied_argb(color, alpha)
            for clip_left, clip_top, clip_right, clip_bottom in clips:
                left, top = max(x, clip_left), max(y, clip_top)
                right, bottom = min(x + width, clip_right), min(y + height, clip_bottom)
                if right > left and bottom > top:
                    overlay.paint_where(left, top, right, bottom,
                                        mask_array[top:bottom, left:right] == instance_id, value)
        self._overlay_current = True
        self._overlay_painted_with = self._overlay_inputs()

    def rebuild_visualizations(self):
        """Rebuild all visualizations (masks and/or bboxes) based on display flags"""
        self._redraw(everything=True)

    def _redraw_changed_instances(self):
        """Redraw after an edit changed finished masks only inside the rectangles noted in
        _stale_overlay_regions: the overlay is repainted there and nowhere else, then the items
        drawn per instance (boxes, outlines, labels) are made again. The same serves when only the
        mask or box layer was switched on or off, which changes no mask colour.

        A change to which masks are coloured or how (a class or instance switched, opacity,
        colours) needs rebuild_visualizations() instead.
        """
        self._redraw(everything=False)

    def _redraw(self, everything):
        if self._update_bee_display_colors():
            self._update_editing_visualization(update_labels=False)
            everything = True  # bees were given colours, so all of them are painted again
        if not everything and self._overlay_current and self._overlay_painted_with != self._overlay_inputs():
            # A switch was changed with its redraw put off (rebuild=False): pixels outside the
            # edited rectangles may be out of date too.
            everything = True
        if everything:
            self._overlay_current = False
            self._stale_overlay_regions = []
        # Clear existing visualization items
        for item in self.mask_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.mask_items = []
        self.editing_bbox_item = None
        
        # Clear bbox items properly before clearing the map
        for mask_id, rect_item in list(self.bbox_items_map.items()):
            try:
                if rect_item.scene() == self.scene:
                    self.scene.removeItem(rect_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.bbox_items_map = {}
        
        # Check if any masks exist
        has_masks = any(mask is not None for _, mask in self._mask_sources())

        if not has_masks:
            self._hide_overlay()
            # Still draw bbox-only annotations if we have them
            if self.show_bboxes:
                self._draw_bboxes_from_metadata()
                self._draw_or_update_editing_bbox()
            self._sync_editing_mask_visibility()
            self.keypoint_layer.redraw()  # bbox-only instances may carry keypoints
            return
        
        all_instance_ids, mask_lookup = self._shown_mask_instances()

        # Draw segmentation masks if enabled
        if self._segmentation_overlays_visible() and len(all_instance_ids) > 0:
            regions, self._stale_overlay_regions = self._stale_overlay_regions, []
            self._paint_overlay(all_instance_ids, mask_lookup, regions)
            
            # Add marker for selected instance using the optimized method
            if self.selected_mask_idx > 0:
                self.update_selection_border()
            
            # Draw outlines for hive and chamber instances (helps distinguish overlapping regions)
            self._draw_instance_outlines(all_instance_ids, mask_lookup)
        else:
            # Hidden by the layer switch, the pixels stay good for when it is switched back on.
            # With no instance to colour, the next one has the whole overlay painted.
            self._hide_overlay(forget=len(all_instance_ids) == 0)
        
        # Draw bounding boxes if enabled
        if self.show_bboxes:
            self._draw_bboxes()
        
        # Update instance labels
        self.update_instance_labels()
        self.update_aruco_labels()
        self._sync_editing_mask_visibility()
        self.keypoint_layer.redraw()
    
    def _draw_bboxes(self):
        """Draw bounding boxes for all instances from masks and metadata"""
        from PyQt6.QtGui import QPen, QColor
        from PyQt6.QtCore import Qt
        
        # Draw bboxes for all instance types from their separate masks
        mask_sources = self._mask_sources()
        
        for category, mask_array in mask_sources:
            if mask_array is None:
                continue
            if not self.annotation_type_visibility.get(category, True):
                continue
            
            instance_ids = self._stored_instance_ids(category, mask_array)
            
            for instance_id in instance_ids:
                if not self.is_bbox_instance_visible(instance_id, category):
                    continue
                if instance_id in self.bbox_items_map:
                    continue  # Already drawn
                # Get bbox from mask
                bbox = self.get_instance_geometry(instance_id, category).bbox
                
                if bbox is not None:
                    x, y, w, h = bbox
                    color = self.display_color_for_instance(instance_id, category)
                    
                    rect_item = OutwardBBoxRectItem(x, y, w, h)
                    pen = QPen(QColor(color[0], color[1], color[2]))
                    pen.setWidth(4)
                    rect_item.setPen(pen)
                    rect_item.setZValue(100)
                    
                    self.scene.addItem(rect_item)
                    self.mask_items.append(rect_item)
                    self.bbox_items_map[instance_id] = rect_item
        
        # Also draw bbox-only annotations from metadata
        self._draw_bboxes_from_metadata()
        self._draw_or_update_editing_bbox()
    
    def _draw_bboxes_from_metadata(self):
        """Draw bounding boxes from bbox-only annotations in metadata"""
        from PyQt6.QtGui import QPen, QColor
        from PyQt6.QtCore import Qt
        
        # Draw bbox-only annotations (those not already in bbox_items_map)
        for instance_id, metadata in self.annotation_metadata.items():
            # Skip if already drawn from a mask
            if instance_id in self.bbox_items_map:
                continue
            
            # Skip if this instance is currently being edited
            if instance_id == self.editing_instance_id:
                continue
            
            # Use the instance's own category for visibility check
            category = metadata.get('category', 'bee')
            if not self.annotation_type_visibility.get(category, True):
                continue
            if not self.is_bbox_instance_visible(instance_id, category):
                continue
            
            # Only draw if it's a bbox-only annotation with a valid bbox
            if 'bbox' in metadata and metadata['bbox'] != [0, 0, 0, 0]:
                x, y, w, h = metadata['bbox']
                color = self.display_color_for_instance(instance_id, category)
                
                rect_item = OutwardBBoxRectItem(x, y, w, h)
                pen = QPen(QColor(color[0], color[1], color[2]))
                pen.setWidth(4)
                rect_item.setPen(pen)
                rect_item.setZValue(100)
                
                self.scene.addItem(rect_item)
                self.mask_items.append(rect_item)
                self.bbox_items_map[instance_id] = rect_item

    def _remove_editing_bbox_item(self):
        """Remove the active-edit bbox item without touching annotation data."""
        if not self.editing_bbox_item:
            return

        try:
            if self.editing_bbox_item.scene() == self.scene:
                self.scene.removeItem(self.editing_bbox_item)
        except (RuntimeError, AttributeError):
            pass

        self.mask_items = [
            item for item in self.mask_items
            if item is not self.editing_bbox_item
        ]
        for instance_id, item in list(self.bbox_items_map.items()):
            if item is self.editing_bbox_item:
                del self.bbox_items_map[instance_id]
        self.editing_bbox_item = None

    def _get_editing_bbox(self):
        """Return the bbox for the active edit mask or bbox-only metadata."""
        if self.editing_instance_id <= 0:
            return None

        bbox = self._edit_bbox()
        if bbox is not None:
            return bbox

        metadata = self.annotation_metadata.get(self.editing_instance_id, {})
        bbox = metadata.get('bbox')
        if metadata.get('bbox_only', False) and bbox and bbox != [0, 0, 0, 0]:
            return tuple(bbox)

        return None

    def _draw_or_update_editing_bbox(self):
        """Draw the active edit bbox above all regular boxes."""
        if self.editing_instance_id <= 0 or not self.show_bboxes:
            self._remove_editing_bbox_item()
            return

        category = self.editing_instance_category or self.annotation_metadata.get(
            self.editing_instance_id, {}
        ).get('category', self.current_annotation_type)
        if not self.is_annotation_instance_visible(self.editing_instance_id, category):
            self._remove_editing_bbox_item()
            return

        bbox = self._get_editing_bbox()
        if bbox is None:
            self._remove_editing_bbox_item()
            return

        x, y, w, h = bbox
        color = self.display_color_for_instance(self.editing_instance_id, category)
        if self.editing_bbox_item is None:
            self.editing_bbox_item = OutwardBBoxRectItem(x, y, w, h)
            self.scene.addItem(self.editing_bbox_item)
            self.mask_items.append(self.editing_bbox_item)
        else:
            self.editing_bbox_item.setRect(QRectF(x, y, w, h))

        pen = QPen(QColor(color[0], color[1], color[2]))
        pen.setWidth(6)
        self.editing_bbox_item.setPen(pen)
        self.editing_bbox_item.setZValue(140)
        self.editing_bbox_item.setVisible(True)
        self.bbox_items_map[self.editing_instance_id] = self.editing_bbox_item

    def _sync_editing_bbox_visibility(self):
        """Apply current bbox/class/instance visibility to the active edit bbox."""
        if not self.editing_bbox_item or self.editing_instance_id <= 0:
            return

        category = self.editing_instance_category or self.annotation_metadata.get(
            self.editing_instance_id, {}
        ).get('category', self.current_annotation_type)
        self.editing_bbox_item.setVisible(
            self.show_bboxes and
            self.is_annotation_instance_visible(self.editing_instance_id, category)
        )
    
    def _draw_instance_outlines(self, instance_ids, mask_lookup):
        """Draw contour outlines for hive, chamber, and pollen instances to better distinguish overlapping regions
        
        Args:
            instance_ids: List of instance IDs to potentially draw outlines for
            mask_lookup: Dict mapping instance_id -> (category, mask_array)
        """
        from PyQt6.QtWidgets import QGraphicsPathItem
        from PyQt6.QtGui import QPen, QColor
        
        # Only draw outlines for hive, chamber, and pollen instances
        categories_to_outline = set(CATEGORIES) - {'bee'}
        paths = {}
        
        for instance_id in instance_ids:
            if instance_id not in mask_lookup:
                continue
            
            category, mask_array = mask_lookup[instance_id]
            
            # Only draw outlines for hive and chamber
            if category not in categories_to_outline:
                continue
            
            # Check if this category is visible
            if not self.annotation_type_visibility.get(category, True):
                continue
            
            geometry = self.get_instance_geometry(instance_id, category)
            if geometry.bbox is None:
                continue
            # Tracing a hive mask takes a few milliseconds. The traced path is kept for as long as
            # the geometry cache keeps this very measurement, which it drops when the mask changes.
            kept = self._outline_paths.get((category, instance_id))
            if kept is not None and kept[0] is geometry:
                path = kept[1]
            else:
                path = self._trace_outline(mask_array, instance_id, geometry.bbox)
            paths[(category, instance_id)] = (geometry, path)
            if path is None:
                continue
            
            # Create graphics item with contrasting outline
            # Use white outline with black shadow for good visibility
            outline_item = QGraphicsPathItem(path)
            
            # Use a brighter/contrasting color for the outline
            # White outline is most visible on colored backgrounds
            pen = QPen(QColor(255, 255, 255), 2)  # White, 2px thick
            outline_item.setPen(pen)
            outline_item.setZValue(5)  # Above masks (1) but below selection border (10)
            outline_item.setVisible(self._segmentation_overlays_visible())
            
            self.scene.addItem(outline_item)
            self.mask_items.append(outline_item)
        self._outline_paths = paths  # instances no longer outlined are forgotten

    @staticmethod
    def _trace_outline(mask_array, instance_id, bbox):
        """The outer and inner contours of one instance as a painter path, or None if it has none."""
        x, y, width, height = bbox
        binary_mask = (mask_array[y:y + height, x:x + width] == instance_id).astype(np.uint8)
        
        # Find contours (both external and internal/holes)
        contours, _hierarchy = cv2.findContours(
            binary_mask,
            cv2.RETR_CCOMP,  # Retrieve both external and internal contours
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(x, y),
        )
        if not contours:
            return None
        
        path = QPainterPath()
        for contour in contours:
            count = len(contour)
            if count < 3:  # Skip degenerate contours
                continue
            # Move to the first point, line to each of the others, close: the points are copied
            # into the polygon in one go instead of one call each.
            polygon = QPolygonF([QPointF()] * count)
            points = polygon.data()
            points.setsize(16 * count)  # two doubles per point
            np.frombuffer(points, dtype=np.float64).reshape(count, 2)[:] = contour.reshape(count, 2)
            path.addPolygon(polygon)
            path.closeSubpath()
        return path
    
    def add_mask_visualization(self, mask, color=None):
        """Add mask visualization overlay
        
        Args:
            mask: Binary mask array
            color: Optional (r,g,b) color tuple. If None, generates random color
        """
        # Create colored overlay
        h, w = mask.shape
        overlay = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Use provided color or generate random one
        if color is None:
            color = random_vivid_color()
        self.mask_colors.append(color)
        overlay[mask > 0] = [color[0], color[1], color[2], self.mask_opacity]
        
        # Convert to QPixmap (make copy to avoid memory leak)
        q_image = QImage(overlay.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        pixmap = QPixmap.fromImage(q_image.copy())
        
        # Add to scene
        mask_item = QGraphicsPixmapItem(pixmap)
        mask_item.setZValue(1)  # Above image
        mask_item.setVisible(self._segmentation_overlays_visible())
        self.scene.addItem(mask_item)
        self.mask_items.append(mask_item)
        
    def update_mask_visualization(self, idx):
        """DEPRECATED: Use rebuild_visualizations() instead"""
        # This method is no longer used with integer mask format
        # Just call rebuild_visualizations to update everything
        self.rebuild_visualizations()

    def _clear_instance_labels(self):
        for label_item in self.label_items:
            try:
                if label_item.scene() == self.scene:
                    self.scene.removeItem(label_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.label_items = []
        self._labels = {}

    def _make_instance_label(self, instance_id, color):
        """A compact fixed-size number label in the instance's colour, not yet placed."""
        text_item = QGraphicsTextItem()
        text_item.setHtml(
            f'<div style="background-color: rgba(0, 0, 0, 175); '
            f'color: rgb(255, 255, 255); '
            f'border: 2px solid rgb({color[0]}, {color[1]}, {color[2]}); '
            f'padding: 2px 5px; font-size: 14px; font-weight: bold;">'
            f'{instance_id}</div>'
        )
        text_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        text_item.setZValue(155)
        self.scene.addItem(text_item)
        return text_item

    @staticmethod
    def _place_instance_label(text_item, center_x, center_y):
        """Put a label just right of an instance's centroid."""
        text_item.setPos(float(center_x) + 8.0,
                         float(center_y) - text_item.boundingRect().height() / 2.0 - 8.0)

    def update_instance_labels(self):
        """Create or update text labels showing instance numbers on the canvas.

        A label that is still wanted in the same place and colour is left as it is, so finishing
        one bee does not remake (and repaint the view around) the label of every other bee.
        """
        wanted = {}  # (instance ID, category) -> (centre x, centre y, colour)

        def want(instance_id, category, center_x, center_y):
            if self.is_annotation_instance_visible(instance_id, category):
                color = self.display_color_for_instance(instance_id, category)
                wanted[(instance_id, category)] = (float(center_x), float(center_y), tuple(color[:3]))

        if self.labels_visible:
            self._collect_instance_labels(want)

        labels = {}
        for key, (shown, text_item) in self._labels.items():
            try:
                alive = text_item.scene() == self.scene
            except (RuntimeError, AttributeError):
                alive = False  # deleted with the scene
            target = wanted.get(key)
            if alive and target is not None and target[2] == shown[2]:
                if target != shown:
                    self._place_instance_label(text_item, target[0], target[1])
                labels[key] = (target, text_item)
            elif alive:
                self.scene.removeItem(text_item)
        for key, target in wanted.items():
            if key not in labels:
                text_item = self._make_instance_label(key[0], target[2])
                self._place_instance_label(text_item, target[0], target[1])
                labels[key] = (target, text_item)
        self._labels = labels
        self.label_items = [text_item for _, text_item in labels.values()]

    def _collect_instance_labels(self, want):
        """Call want(instance ID, category, x, y) for every instance that gets a number label."""
        labeled_keys = set()

        if self._segmentation_overlays_visible():
            for category, mask_array in [
                ('chamber', self.chamber_mask),
                ('hive', self.hive_mask),
                ('pollen', self.pollen_mask),
                ('nectar', self.nectar_mask),
                *[(cat, self._get_mask_array_by_category(cat)) for cat in BROOD_ANNOTATION_CATEGORIES],
                ('bee', self.bee_mask),
            ]:
                if mask_array is None:
                    continue
                if not self.annotation_type_visibility.get(category, True):
                    continue

                instance_ids = self._stored_instance_ids(category, mask_array)
                for instance_id in instance_ids:
                    instance_id = int(instance_id)
                    if not self.is_instance_enabled(instance_id, category):
                        continue

                    geometry = self.get_instance_geometry(instance_id, category)
                    if geometry.centroid is None:
                        continue

                    want(instance_id, category, *geometry.centroid)
                    labeled_keys.add((instance_id, category))

            if self.editing_instance_id > 0 and self._editing_mask is not None:
                category = self.editing_instance_category or self.annotation_metadata.get(
                    self.editing_instance_id, {}
                ).get('category', self.current_annotation_type)
                if self._is_editing_mask_visible():
                    geometry = self.get_instance_geometry(self.editing_instance_id, category)
                    if geometry.centroid is not None:
                        want(self.editing_instance_id, category, *geometry.centroid)
                        labeled_keys.add((self.editing_instance_id, category))

        # If bboxes are visible, use bbox centers for bbox-only instances or for
        # cases where masks are hidden.
        if self.show_bboxes and self.bbox_items_map:
            to_remove = []

            for instance_id, rect_item in self.bbox_items_map.items():
                try:
                    category = self.annotation_metadata.get(instance_id, {}).get('category', 'bee')
                    if not self.annotation_type_visibility.get(category, True):
                        continue
                    if not self.is_instance_enabled(instance_id, category):
                        continue
                    if (instance_id, category) in labeled_keys:
                        continue

                    rect = rect_item.rect()
                    want(instance_id, category, rect.center().x(), rect.center().y())
                    labeled_keys.add((instance_id, category))

                except (RuntimeError, AttributeError):
                    to_remove.append(instance_id)

            for instance_id in to_remove:
                if instance_id in self.bbox_items_map:
                    del self.bbox_items_map[instance_id]
    
    def set_labels_visible(self, visible):
        """Show or hide instance number labels
        
        Args:
            visible: True to show labels, False to hide
        """
        self.labels_visible = visible
        
        if visible:
            # Update and show labels
            self.update_instance_labels()
        else:
            # Hide all labels
            self._clear_instance_labels()
    
    def toggle_labels(self):
        """Toggle visibility of instance number labels"""
        self.set_labels_visible(not self.labels_visible)

    def _clear_aruco_label_items(self):
        """Remove ArUco overlay labels from the scene."""
        for label_item in self.aruco_label_items:
            try:
                if label_item.scene() == self.scene:
                    self.scene.removeItem(label_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        self.aruco_label_items = []

    def set_aruco_labels_visible(self, visible):
        """Show or hide ArUco marker labels on the canvas."""
        self.aruco_labels_visible = visible
        if visible:
            self.update_aruco_labels()
        else:
            self._clear_aruco_label_items()

    def set_aruco_instance_labels(self, instance_to_aruco, rebuild=True):
        """Set video-level ArUco labels keyed by instance ID."""
        self.aruco_instance_labels = {
            int(instance_id): aruco_id
            for instance_id, aruco_id in (instance_to_aruco or {}).items()
        }
        if rebuild:
            self.update_aruco_labels()

    def update_aruco_labels(self):
        """Draw ArUco IDs next to matching bee instances."""
        self._clear_aruco_label_items()

        if not self.aruco_labels_visible or not self.aruco_instance_labels:
            return

        for instance_id, aruco_id in sorted(self.aruco_instance_labels.items()):
            metadata = self.annotation_metadata.get(instance_id, {})
            if metadata.get('category', 'bee') != 'bee':
                continue
            if not self.annotation_type_visibility.get('bee', True):
                continue
            if not self.is_instance_enabled(instance_id, 'bee'):
                continue

            bbox = None
            if instance_id in self.bbox_items_map:
                rect = self.bbox_items_map[instance_id].rect()
                bbox = (rect.x(), rect.y(), rect.width(), rect.height())
            else:
                bbox = self.get_instance_bbox_cached(instance_id)

            if not bbox:
                continue

            x, y, _w, _h = bbox
            label_text = f"ArUco {aruco_id}"
            text_item = QGraphicsTextItem()
            text_item.setHtml(
                '<div style="'
                'background-color: rgba(0, 0, 0, 190); '
                'color: rgb(0, 255, 255); '
                'font-size: 24px; '
                'font-weight: bold; '
                'padding: 2px 4px;'
                f'">{label_text}</div>'
            )
            text_item.setPos(float(x) + 5, max(0.0, float(y) - 34))
            text_item.setZValue(120)
            self.scene.addItem(text_item)
            self.aruco_label_items.append(text_item)

    def is_instance_enabled(self, instance_id, category=None):
        """Return whether an individual instance switch is enabled."""
        return self._instance_key(instance_id, category) not in self.hidden_instance_keys

    def is_annotation_instance_visible(self, instance_id, category=None):
        """Return effective visibility: class switch first, then instance switch."""
        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get('category', 'bee')
        return (
            self.annotation_type_visibility.get(category, True) and
            self.is_instance_enabled(instance_id, category)
        )

    def set_instance_visible(self, instance_id, category, visible, rebuild=True):
        """Show or hide one instance without changing annotation data."""
        key = self._instance_key(instance_id, category)
        if visible:
            self.hidden_instance_keys.discard(key)
        else:
            self.hidden_instance_keys.add(key)
            if self.selected_bbox_id == instance_id:
                self._deselect_bbox()

        if rebuild:
            self.rebuild_visualizations()

    def add_bee_visibility_actions(self, menu, instance_id=None, category=None):
        """Share focal-bee display controls across canvas and instance menus."""
        if not instance_id or instance_id <= 0:
            instance_id = self.selected_mask_idx
            category = self.selected_instance_category
        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get('category', 'bee')
        layers_visible = (self._segmentation_overlays_visible() and
                          self.annotation_type_visibility.get('bee', True))
        focal = menu.addAction('Show Only This Bee Mask')
        focal.setEnabled(bool(instance_id and instance_id > 0 and category == 'bee' and layers_visible))
        focal.setToolTip('Hide other bees while keeping the focal bee visible. Turn on bee masks first.')
        focal.triggered.connect(lambda checked=False, iid=instance_id: self.show_only_bee_mask(iid))
        restore = menu.addAction('Show All Bee Masks')
        restore.setEnabled(layers_visible and any(cat == 'bee' for cat, _ in self.hidden_instance_keys))
        restore.setToolTip('Show all bees in this frame; other annotation categories keep their visibility.')
        restore.triggered.connect(lambda checked=False: self.show_all_bee_masks())
        menu.addSeparator()

    def show_only_bee_mask(self, instance_id):
        """Hide other bees in one redraw, preserving masks and pending edits."""
        bee_ids = {entry['id'] for entry in self.get_instance_entries() if entry['category'] == 'bee'}
        if instance_id not in bee_ids:
            return False
        hidden = {key for key in self.hidden_instance_keys if key[0] != 'bee'}
        hidden.update(('bee', iid) for iid in bee_ids if iid != instance_id)
        self._set_bee_mask_visibility(hidden, instance_id)
        return True

    def show_all_bee_masks(self):
        """Restore all bee instance switches without changing other classes."""
        hidden = {key for key in self.hidden_instance_keys if key[0] != 'bee'}
        self._set_bee_mask_visibility(hidden, 0)

    def _set_bee_mask_visibility(self, hidden, focal_id):
        if hidden == self.hidden_instance_keys:
            return
        self.hidden_instance_keys = hidden
        if self.selected_bbox_id is not None and not self.is_instance_enabled(self.selected_bbox_id):
            self._deselect_bbox()
        # Do not toggle checkboxes one by one: each used to rebuild the whole
        # overlay. Visibility is display-only and must not commit brush edits.
        self.rebuild_visualizations()
        self.bee_visibility_changed.emit(focal_id)

    def toggle_selected_instance_visibility(self):
        """Toggle visibility for the currently selected instance."""
        if self.selected_mask_idx <= 0:
            return False

        category = (
            self.selected_instance_category or
            self.annotation_metadata.get(self.selected_mask_idx, {}).get('category', self.current_annotation_type)
        )

        if not self.annotation_type_visibility.get(category, True):
            self.instance_visibility_toggle_blocked.emit(self.selected_mask_idx, category)
            return False

        visible = not self.is_instance_enabled(self.selected_mask_idx, category)
        self.set_instance_visible(self.selected_mask_idx, category, visible)
        self.instance_visibility_changed.emit(self.selected_mask_idx, category, visible)
        return True

    def is_bbox_instance_visible(self, instance_id, category=None):
        """Backward-compatible alias for the unified instance visibility switch."""
        return self.is_instance_enabled(instance_id, category)

    def set_bbox_instance_visible(self, instance_id, visible, rebuild=True, category=None):
        """Backward-compatible alias for the unified instance visibility switch."""
        self.set_instance_visible(instance_id, category, visible, rebuild=rebuild)
            
    def set_annotations(self, annotations, mask_colors=None, mask_boxes=None):
        """Load annotations for current frame
        
        Args:
            annotations: List of annotation dictionaries (all types: bee, chamber, hive)
            mask_colors: Optional dict mapping mask_id to (r,g,b) color tuple
            mask_boxes: Optional {id(mask array): (x, y, width, height)} for masks whose box the
                caller knows for certain (it has just decoded them and nothing has touched them
                since); the others are scanned for theirs.
        """
        # Commit any pending edits first
        if self.editing_instance_id > 0:
            self.commit_editing(rebuild=False)
        self._geometry_cache.invalidate()
        
        # Clear existing masks and free memory
        for mask_attr in [attr for _, attr in MASK_ATTRIBUTES]:
            if getattr(self, mask_attr) is not None:
                delattr(self, mask_attr)
                setattr(self, mask_attr, None)
        
        # Nothing is shown until the new masks are painted
        self._hide_overlay()
        
        for item in self.mask_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            # Explicitly delete the item to free Qt resources
            try:
                item.setPixmap(None)  # Release pixmap data
            except:
                pass
            del item
        
        # Clear mask references
        self.mask_items = []
        self.mask_colors = {}  # Reset to dict
        self._bee_display_colors.clear()
        self.next_mask_id = 1
        self.annotation_metadata = {}  # Clear metadata
        self.keypoint_layer.reset_for_frame()
        
        # Clear selection border
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            try:
                self.selection_border_item.setPixmap(None)
            except:
                pass
            del self.selection_border_item
            self.selection_border_item = None
        
        # Reset selection
        self.selected_mask_idx = -1
        self.selected_instance_category = None
        self.active_sam2_mask_idx = -1
        self.editing_instance_category = None
        self.hidden_instance_keys.clear()
        self.hidden_bbox_instance_ids.clear()
        self._clear_aruco_label_items()
        self._clear_brush_history()
        
        # Clear cached data for performance optimization
        self._cached_instance_ids = None

        if not annotations:
            return
        
        # Determine dimensions from current image or first mask
        has_masks = any('mask' in ann for ann in annotations)
        h, w = None, None
        
        if self.current_image is not None:
            h, w = self.current_image.shape[:2]
        elif has_masks:
            first_mask_ann = next((ann for ann in annotations if 'mask' in ann), None)
            if first_mask_ann:
                h, w = first_mask_ann['mask'].shape[:2]
        
        if h is None or w is None:
            return  # Can't determine size
        
        for _category, attr in MASK_ATTRIBUTES:
            setattr(self, attr, None)

        # Where each instance is written, so that the ID arrays need not be scanned for them after
        written = {}  # {category: {instance ID: (x, y, width, height), or None if not known}}

        # Build separate masks from annotations
        for ann in annotations:
            # Get instance ID
            mask_id = ann.get('mask_id', self.next_mask_id)
            if mask_id >= self.next_mask_id:
                self.next_mask_id = mask_id + 1
            
            # Get category (defaults to 'bee' for backward compatibility)
            category = ann.get('category', 'bee')
            
            if category not in CATEGORIES:
                raise ValueError(f'Unknown annotation category: {category}')
            mask_array = self._get_mask_array_by_category(category)
            if mask_array is None:
                mask_array = np.zeros((h, w), dtype=np.int32)
                self._set_mask_array_by_category(category, mask_array)

            # Store or assign color. Fixed-color categories ignore stale saved
            # per-instance colors; bees can keep their saved color.
            preferred_color = mask_colors.get(mask_id) if mask_colors else None
            self.ensure_instance_color(mask_id, category, preferred_color=preferred_color)
            
            if 'mask' in ann:
                # Annotation with mask
                mask = ann['mask']
                if not isinstance(mask, np.ndarray):
                    continue
                
                # Validate mask dimensions
                if mask.shape[:2] != (h, w):
                    print(f"Warning: Skipping instance {mask_id} - mask dimensions {mask.shape[:2]} don't match image dimensions {(h, w)}")
                    # Still store metadata for bbox-only fallback
                    metadata = {k: v for k, v in ann.items() if k != 'mask'}
                    metadata['bbox_only'] = True
                    metadata['category'] = category
                    self.annotation_metadata[mask_id] = metadata
                    continue
                
                # Store metadata (everything except mask)
                metadata = {k: v for k, v in ann.items() if k != 'mask'}
                metadata['category'] = category
                self.annotation_metadata[mask_id] = metadata
                
                # Add to the appropriate mask array
                box = write_mask_into(mask_array, mask, mask_id,
                                      box=mask_boxes.get(id(mask)) if mask_boxes else None)
                if box is not None:
                    places = written.setdefault(category, {})
                    if box == WHOLE_ARRAY or places.get(mask_id, box) is None:
                        places[mask_id] = None
                    elif mask_id in places:  # the same ID twice: it may be in either place
                        x, y = min(box[0], places[mask_id][0]), min(box[1], places[mask_id][1])
                        right = max(box[0] + box[2], places[mask_id][0] + places[mask_id][2])
                        bottom = max(box[1] + box[3], places[mask_id][1] + places[mask_id][3])
                        places[mask_id] = (x, y, right - x, bottom - y)
                    else:
                        places[mask_id] = box
            else:
                # Bbox-only annotation - store metadata for later drawing
                metadata = ann.copy()
                metadata['category'] = category
                self.annotation_metadata[mask_id] = metadata
        
        for category, _attr in MASK_ATTRIBUTES:
            mask_array = self._get_mask_array_by_category(category)
            if mask_array is not None:
                self._geometry_cache.start_from(category, mask_array, written.get(category, {}))

        # Mark combined mask cache as dirty since we modified masks
        self._combined_mask_dirty = True
        cleaned_duplicates = self._normalize_duplicate_instance_categories()
        
        # Rebuild visualizations once at the end
        self.rebuild_visualizations()
        if cleaned_duplicates:
            self.annotation_changed.emit()
    
    def _set_bbox_annotations(self, bbox_annotations, mask_colors=None):
        """DEPRECATED: Bbox-only annotations are now handled in main set_annotations flow
        
        This method is kept for backward compatibility but should not be called
        since bbox-only annotations now go through the unified annotation path.
        """
        # This method is deprecated - bbox annotations are handled in set_annotations
        pass
    
    def get_annotations(self):
        """Get all current annotations (bee, chamber, hive, and pollen)
        
        Includes the editing mask if currently editing.
        Also includes bbox-only annotations if present.
        Preserves metadata including category.
        """
        # Flush any pending visualization updates from throttled drawing
        self._flush_pending_viz_update()
        
        annotations = []
        
        # Process all four mask types
        mask_sources = self._mask_sources()
        
        for category, mask_array in mask_sources:
            if mask_array is None:
                continue
            
            # Get unique instance IDs from this mask (excluding background 0)
            instance_ids = np.unique(mask_array)
            instance_ids = instance_ids[instance_ids > 0].tolist()
            
            # Add editing instance ID if currently editing and matches this category
            if (self.editing_instance_id > 0 and 
                self._editing_mask is not None and 
                self.annotation_metadata.get(self.editing_instance_id, {}).get('category', 'bee') == category):
                if self.editing_instance_id not in instance_ids:
                    instance_ids.append(self.editing_instance_id)
            
            for instance_id in instance_ids:
                # Check if this is the editing instance
                if instance_id == self.editing_instance_id and self._editing_mask is not None:
                    # Use editing mask
                    binary_mask = self._editing_mask.copy()
                else:
                    # Extract binary mask from the appropriate mask array
                    binary_mask = (mask_array == instance_id).astype(np.uint8) * 255
                
                # Start with stored metadata if available
                if instance_id in self.annotation_metadata:
                    ann = self.annotation_metadata[instance_id].copy()
                else:
                    ann = {}
                
                # Always update/add these core fields
                ann['mask'] = binary_mask
                ann['label'] = ann.get('label', f'instance_{instance_id}')
                ann['area'] = int(np.sum(binary_mask > 0))
                ann['mask_id'] = int(instance_id)
                ann['category'] = category
                
                # Auto-compute bbox from mask
                bbox = self.get_mask_bbox(binary_mask)
                if bbox is not None:
                    ann['bbox'] = list(bbox)  # [x, y, width, height]
                
                annotations.append(ann)
        
        # Also return bbox-only annotations (stored in metadata but not in combined_mask)
        # These don't have masks, just bboxes
        # Track which IDs were already added from combined_mask to avoid duplicates
        added_ids = {ann['mask_id'] for ann in annotations}
        
        for instance_id, metadata in self.annotation_metadata.items():
            if metadata.get('bbox_only', False) and instance_id not in added_ids:
                # Skip placeholder bboxes (0,0,0,0)
                if 'bbox' not in metadata or metadata['bbox'] == [0, 0, 0, 0]:
                    continue
                
                # This is a bbox-only annotation that wasn't already added
                ann = metadata.copy()
                ann['mask_id'] = int(instance_id)
                # Make sure bbox_only flag is set
                ann['bbox_only'] = True
                annotations.append(ann)
        
        return annotations
    
    def get_annotations_of(self, categories):
        """get_annotations(), for the instances of some categories only (a video's shared ones, say).

        Each instance's pixels are read inside its bounding box, which the geometry cache keeps, so
        this takes a few milliseconds where get_annotations takes hundreds for a frame of bees. An
        edit in progress must be committed first.
        """
        if self.editing_instance_id > 0 and self._editing_mask is not None:
            raise ValueError('Commit the edit in progress first')
        self._flush_pending_viz_update()
        categories = set(categories)
        annotations = []
        with_pixels = set()
        for category, mask_array in self._mask_sources():
            if mask_array is None:
                continue
            instance_ids = self._stored_instance_ids(category, mask_array)
            with_pixels.update(int(instance_id) for instance_id in instance_ids)
            if category not in categories:
                continue
            for instance_id in instance_ids:
                geometry = self.get_instance_geometry(instance_id, category)
                if geometry.bbox is None:
                    continue
                x, y, width, height = (int(value) for value in geometry.bbox)
                region = np.s_[y:y + height, x:x + width]
                binary_mask = np.zeros(mask_array.shape, dtype=np.uint8)
                binary_mask[region][mask_array[region] == instance_id] = 255
                ann = copy.deepcopy(self.annotation_metadata.get(instance_id, {}))
                ann['mask'] = binary_mask
                ann['label'] = ann.get('label', f'instance_{instance_id}')
                ann['area'] = int(geometry.area)
                ann['mask_id'] = int(instance_id)
                ann['category'] = category
                ann['bbox'] = [x, y, width, height]
                annotations.append(ann)
        for instance_id, metadata in self.annotation_metadata.items():
            if (metadata.get('bbox_only', False) and instance_id not in with_pixels
                    and metadata.get('category', 'bee') in categories):
                if 'bbox' not in metadata or metadata['bbox'] == [0, 0, 0, 0]:
                    continue
                ann = copy.deepcopy(metadata)
                ann['mask_id'] = int(instance_id)
                ann['bbox_only'] = True
                annotations.append(ann)
        return annotations

    def get_instance_ids(self):
        """
        Get list of all instance IDs (cached for performance)
        
        Returns:
            Sorted list of instance IDs
        """
        # Return cached list if available
        if self._cached_instance_ids is not None:
            return self._cached_instance_ids
        
        # Build instance ID list
        instance_ids_set = set()
        
        # 1. From all three mask arrays (instances with segmentations)
        for mask_array in [mask for _, mask in self._mask_sources()]:
            if mask_array is not None:
                mask_instance_ids = np.unique(mask_array)
                mask_instance_ids = mask_instance_ids[mask_instance_ids > 0]  # Exclude background (0)
                instance_ids_set.update(mask_instance_ids.tolist())
        
        # 2. From annotation_metadata (bbox-only instances)
        instance_ids_set.update(self.annotation_metadata.keys())
        
        # 3. Add editing instance if currently in editing mode
        if self.editing_instance_id > 0 and self._editing_mask is not None:
            instance_ids_set.add(self.editing_instance_id)
        
        # Cache and return sorted list
        self._cached_instance_ids = sorted(list(instance_ids_set))
        return self._cached_instance_ids
    
    def reassign_instance_id(self, old_id, new_id):
        """Reassign an instance from old_id to new_id (for ArUco tracking)
        
        Args:
            old_id: Current instance ID
            new_id: New instance ID to assign
            
        Returns:
            bool: True if successful, False if failed
        """
        if old_id == new_id:
            return True
        
        # Find which mask array contains this instance
        mask_array, category = self._get_mask_array_for_instance(old_id)
        
        if mask_array is None:
            # Try metadata-only (bbox-only annotation)
            if old_id not in self.annotation_metadata:
                return False
            mask_array = None  # Will handle metadata-only below
        
        # Check if new_id already exists
        existing_ids = self.get_instance_ids()
        if new_id in existing_ids and new_id != old_id:
            # Merge instances: new_id exists, so we're merging old_id into it
            print(f"  ArUco reassignment: Merging instance {old_id} into existing instance {new_id}")
            
            if mask_array is not None:
                # Get target mask array for new_id
                target_mask_array, target_category = self._get_mask_array_for_instance(new_id)
                
                if target_mask_array is not None and target_category == category:
                    # Merge masks: pixels from old_id become new_id
                    target_mask_array[mask_array == old_id] = new_id
                    # Clear old_id from original mask
                    mask_array[mask_array == old_id] = 0
                else:
                    print(f"  Warning: Cannot merge - target instance {new_id} not found or category mismatch")
                    return False
            
            # Merge metadata (prefer existing new_id metadata, but add marker info from old_id if present)
            if old_id in self.annotation_metadata:
                old_metadata = self.annotation_metadata.pop(old_id)
                # Only transfer marker info if new_id doesn't have it
                if new_id in self.annotation_metadata:
                    if 'marker' in old_metadata and 'marker' not in self.annotation_metadata[new_id]:
                        self.annotation_metadata[new_id]['marker'] = old_metadata['marker']
                    # Keypoints: keep new_id's points, fill names it lacks from old_id.
                    if keypoints_module.get_keypoints(old_metadata):
                        keypoints_module.set_keypoints(
                            self.annotation_metadata[new_id],
                            keypoints_module.merge_keypoints(
                                keypoints_module.get_keypoints(self.annotation_metadata[new_id]),
                                keypoints_module.get_keypoints(old_metadata),
                            ),
                        )
            
            # Keep color of new_id
            if old_id in self.mask_colors:
                self.mask_colors.pop(old_id)
                
        else:
            # Simple reassignment: old_id becomes new_id
            if mask_array is not None:
                # Update mask array
                mask_array[mask_array == old_id] = new_id
            
            # Update metadata
            if old_id in self.annotation_metadata:
                metadata = self.annotation_metadata.pop(old_id)
                self.annotation_metadata[new_id] = metadata
            
            # Update colors
            if old_id in self.mask_colors:
                color = self.mask_colors.pop(old_id)
                category = self.annotation_metadata.get(new_id, {}).get('category', 'bee')
                self.ensure_instance_color(new_id, category, preferred_color=color)
            
            # Update next_mask_id if needed
            if new_id >= self.next_mask_id:
                self.next_mask_id = new_id + 1
        
        # Clear measurements for the renamed/merged instances only.
        self._cached_instance_ids = None
        self._geometry_cache.invalidate_instances(category, (old_id, new_id))
        self._combined_mask_dirty = True
        self._overlay_current = False
        
        # Update selection if needed
        if self.selected_mask_idx == old_id:
            self.selected_mask_idx = new_id
        if self.editing_instance_id == old_id:
            self.editing_instance_id = new_id
        self.keypoint_layer.on_instance_renamed(old_id, new_id)
        
        return True
    
    def get_instance_bbox_cached(self, instance_id, category=None):
        """
        Get bounding box for an instance (cached for performance)
        
        Args:
            instance_id: Instance ID
            
        Returns:
            tuple: (x, y, width, height) or None if mask is empty/invalid
        """
        bbox = self.get_instance_geometry(instance_id, category).bbox if instance_id > 0 else None
        
        # Try to get bbox from metadata (for bbox-only annotations)
        if bbox is None and instance_id in self.annotation_metadata:
            metadata = self.annotation_metadata[instance_id]
            if 'bbox' in metadata and metadata['bbox'] != [0, 0, 0, 0]:
                bbox = tuple(metadata['bbox'])
        
        return bbox
    
    def zoom_to_instance_fast(self, idx, padding=50, category=None):
        """Fast version of zoom_to_instance using cached bounding box
        
        Args:
            idx: Instance ID (mask_id) to zoom to
            padding: Extra space around the instance (in pixels)
        """
        bbox = self.get_instance_bbox_cached(idx, category)
        if bbox:
            x, y, width, height = bbox
            self.zoom_to_rect(x, y, width, height, padding)
        
    def set_selected_instance(self, idx, category=None, zoom=True):
        """Set selected instance by ID.

        Args:
            idx: Instance ID.
            category: Optional explicit category for duplicate numeric IDs.
            zoom: Whether to recenter/zoom the view on the selected instance.
        """
        self.selected_mask_idx = idx
        self.selected_instance_category = category or self.annotation_metadata.get(idx, {}).get(
            'category', self.current_annotation_type
        )
        
        # If brush/eraser tool is active and instance has a segmentation, start editing mode
        # For bbox-only instances, wait until user actually starts drawing
        if self.current_tool in ['brush', 'eraser']:
            # Check if instance has segmentation data
            has_segmentation = self.get_instance_geometry(idx, self.selected_instance_category).area > 0
            if has_segmentation:
                if zoom:
                    self.zoom_to_instance_fast(idx, category=self.selected_instance_category)
                
                # Now start editing
                self.start_editing_instance(idx, category=self.selected_instance_category)
                return
            # For bbox-only, just select and wait for user to start drawing
        
        # Try to zoom to the instance using cached bbox (much faster)
        # If bbox graphics item exists (bboxes are visible), use it
        if idx in self.bbox_items_map:
            self._select_bbox(idx, zoom=zoom)
        elif zoom:
            # Use cached bbox for fast zooming
            self.zoom_to_instance_fast(idx, category=self.selected_instance_category)
    
    def get_mask_bbox(self, mask):
        """
        Get bounding box of a mask
        
        Args:
            mask: numpy array representing the mask
            
        Returns:
            tuple: (x, y, width, height) or None if mask is empty
        """
        if mask is None:
            return None
        binary = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(binary)
        return (x, y, width, height) if width and height else None
    
    def zoom_to_rect(self, x, y, width, height, padding=50):
        """
        Zoom and center view on a specific rectangle
        
        Args:
            x, y: Top-left corner of rectangle
            width, height: Size of rectangle
            padding: Extra space around the rectangle (in pixels)
        """
        if not self.image_item:
            return
        
        # Add padding
        x_padded = max(0, x - padding)
        y_padded = max(0, y - padding)
        width_padded = width + 2 * padding
        height_padded = height + 2 * padding
        
        # Create QRectF for the region
        rect = QRectF(x_padded, y_padded, width_padded, height_padded)
        
        # Fit the view to this rectangle
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        
        # Update zoom factor based on the transform
        transform = self.transform()
        self.zoom_factor = transform.m11()  # Get scale factor from transform matrix
    
    def zoom_to_instance(self, idx, padding=50):
        """Zoom to a specific instance by its mask_id
        
        Args:
            idx: Instance ID (mask_id) to zoom to
            padding: Extra space around the instance (in pixels)
        """
        if self.combined_mask is None or idx <= 0:
            return
        
        # Extract binary mask for this instance
        binary_mask = (self.combined_mask == idx).astype(np.uint8) * 255
        if not np.any(binary_mask > 0):
            return
        
        bbox = self.get_mask_bbox(binary_mask)
        if bbox is None:
            return
        
        x, y, width, height = bbox
        self.zoom_to_rect(x, y, width, height, padding)
    
    def highlight_instance(self, idx, category=None):
        """Highlight a specific instance by ID"""
        # Commit any edits to previous instance before switching
        target_category = category or self.annotation_metadata.get(idx, {}).get(
            'category', self.current_annotation_type
        )
        if (self.editing_instance_id > 0 and
            (self.editing_instance_id != idx or self.editing_instance_category != target_category)):
            self.commit_editing()

        # In bbox view mode, don't rebuild visualizations (would clear bbox selection)
        if self.show_bboxes:
            self.selected_mask_idx = idx
            self.selected_instance_category = target_category
            return
        
        self.selected_mask_idx = idx
        self.selected_instance_category = target_category
        
        # PERFORMANCE OPTIMIZATION: Only update the selection marker instead of rebuilding everything
        # This is much faster when there are many instances
        self.update_selection_border()
        self.instance_selected.emit(idx, target_category)
            
    def refresh_all_visualizations(self):
        """Refresh all mask visualizations with current selection highlighting"""
        self.rebuild_visualizations()
            
    def update_selection_border(self):
        """Update the selection marker for the currently selected instance
        
        This is a lightweight method that only updates the marker without rebuilding
        all visualizations. Much faster for instance switching.
        """
        # Remove old marker
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                pass
            self.selection_border_item = None

        if not self._segmentation_overlays_visible():
            return
        
        # Add new marker if we have a valid selection
        if self.selected_mask_idx > 0:
            # Check if the selected instance's category is visible
            category = (
                self.selected_instance_category or
                self.annotation_metadata.get(self.selected_mask_idx, {}).get('category', 'bee')
            )
            if not self.is_annotation_instance_visible(self.selected_mask_idx, category):
                # Category is hidden, don't show selection marker
                return
            geometry = self.get_instance_geometry(self.selected_mask_idx, category)
            if geometry.centroid is not None:
                self.add_selection_border(None, centroid=geometry.centroid)
    
    def add_selection_border(self, mask, centroid=None):
        """Add a centroid marker for the selected mask."""
        # Remove previous marker if it exists
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            self.selection_border_item = None

        if not self._segmentation_overlays_visible():
            return
        
        # Check if the selected instance's category is visible
        if self.selected_mask_idx > 0:
            category = (
                self.selected_instance_category or
                self.annotation_metadata.get(self.selected_mask_idx, {}).get('category', 'bee')
            )
            if not self.is_annotation_instance_visible(self.selected_mask_idx, category):
                # Category is hidden, don't show selection marker
                return
        
        if centroid is None:
            centroid = measure_mask(mask).centroid
        if centroid is None:
            return
        centroid_x, centroid_y = centroid

        radius = 6.0
        marker_item = QGraphicsEllipseItem(-radius, -radius, radius * 2, radius * 2)
        marker_item.setPos(centroid_x, centroid_y)
        marker_item.setBrush(QBrush(QColor(255, 255, 0, 230)))

        pen = QPen(QColor(0, 0, 0))
        pen.setWidthF(1.5)
        pen.setCosmetic(True)
        marker_item.setPen(pen)

        marker_item.setZValue(150)  # Above masks and bbox lines
        marker_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.scene.addItem(marker_item)
        self.selection_border_item = marker_item
        
    def start_editing_instance(self, instance_id, category=None):
        """Start editing an instance in isolation mode
        
        Extracts the instance to a temporary editing mask so edits don't affect other instances
        until committed.
        
        Args:
            instance_id: ID of instance to edit
            category: Optional explicit category to edit
        """
        category = category or self.selected_instance_category or self.annotation_metadata.get(
            instance_id, {}
        ).get('category', self.current_annotation_type)

        if (self.editing_instance_id == instance_id and
            self.editing_instance_category == category and
            self._editing_mask is not None):
            return

        # Commit any previous edits
        if (self.editing_instance_id > 0 and
            (self.editing_instance_id != instance_id or self.editing_instance_category != category)):
            self.commit_editing(rebuild=False)
        self._clear_brush_history()
        
        # Get the appropriate mask array for this instance
        mask_array, category = self._get_mask_array_for_instance(instance_id, category)
        
        # Ensure mask exists
        if mask_array is None:
            if self.current_image is not None:
                h, w = self.current_image.shape[:2]
                category = category or self.current_annotation_type
                mask_array = np.zeros((h, w), dtype=np.int32)
                self._set_mask_array_by_category(category, mask_array)
            else:
                return
        
        h, w = mask_array.shape
        self.editing_mask = np.zeros((h, w), dtype=np.uint8)
        self._remove_instance_from_other_category_masks(instance_id, category)
        
        # Move the instance's pixels to the edit buffer. They all lie inside its bounding box, which
        # the geometry cache knows; a bbox-only or new instance has none, and starts empty for the
        # user to draw with the brush or SAM2.
        bbox = self._geometry_cache.geometry(category, mask_array, instance_id).bbox
        self._editing_started_with_pixels = bbox is not None
        if bbox is not None:
            x, y, width, height = bbox
            region = np.s_[y:y + height, x:x + width]
            self._editing_mask[region][mask_array[region] == instance_id] = 255
            self._edit_buffer_changed()
            self._erase_stored_instance(category, mask_array, instance_id)
        
        self.editing_instance_id = instance_id
        self.editing_instance_category = category
        self.selected_mask_idx = instance_id  # Sync selected_mask_idx with editing_instance_id
        self.selected_instance_category = category
        self.set_instance_visible(instance_id, category, True, rebuild=False)
        
        # Stamp the correct category into annotation_metadata for new instances.
        # _get_mask_array_for_instance defaults to 'bee' when the instance is brand-new
        # (not yet in metadata), so we must record the actual current type here so
        # that get_annotations() and commit_editing() both resolve the right category.
        if instance_id not in self.annotation_metadata:
            self.annotation_metadata[instance_id] = {}
        self.annotation_metadata[instance_id]['category'] = category
        
        # Redraw the base visualization where this instance (and one just committed) was
        self._redraw_changed_instances()
        
        # Show editing mask on top
        self._update_editing_visualization(update_labels=False)
        self.instance_selected.emit(instance_id, category)
    
    def _should_delete_empty_editing_instance(self):
        """Return whether an empty editing mask means the instance should be deleted."""
        if self.editing_instance_id <= 0:
            return False

        metadata = self.annotation_metadata.get(self.editing_instance_id, {})
        bbox = metadata.get('bbox')
        is_empty_placeholder = (
            metadata.get('bbox_only', False) and
            (bbox is None or bbox == [0, 0, 0, 0])
        )
        return self._editing_started_with_pixels or is_empty_placeholder

    def commit_editing(self, rebuild=True):
        """Commit editing mask back to combined mask
        
        Merges the temporary editing mask back into the main combined mask.
        """
        # Flush any pending visualization updates first
        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            if rebuild:
                self._flush_pending_viz_update()
        if not rebuild:
            self._dirty_region = None
        
        if self.editing_instance_id <= 0 or self._editing_mask is None:
            return
        
        # Check if editing mask is empty (no pixels drawn). Everything below works inside the
        # rectangle around its pixels instead of on the whole frame.
        edit_x, edit_y, edit_width, edit_height = self._edit_bbox() or (0, 0, 0, 0)
        has_pixels = edit_width > 0 and edit_height > 0
        
        if not has_pixels:
            instance_id = self.editing_instance_id
            category = self.editing_instance_category or self.annotation_metadata.get(
                instance_id, {}
            ).get('category', self.current_annotation_type)

            if self._should_delete_empty_editing_instance():
                self.delete_instance(instance_id, category=category, rebuild=rebuild)
                return

            # Empty editing mask from a real bbox-only instance - don't commit,
            # just exit editing mode and keep the bbox annotation.
            self.editing_mask = None
            self.editing_instance_id = -1
            self.editing_instance_category = None
            self._editing_started_with_pixels = False
            
            # Remove editing visualization
            self._end_edit_overlay()
            
            # Redraw to restore bbox-only instances
            if rebuild:
                self._redraw_changed_instances()
            self._clear_brush_history()
            return
        
        # Create appropriate mask if it doesn't exist (e.g., when converting bbox-only to mask)
        if self.current_image is not None:
            h, w = self.current_image.shape[:2]
        else:
            return
        
        # Get category from metadata or use current annotation type
        category = self.editing_instance_category or self.annotation_metadata.get(
            self.editing_instance_id, {}
        ).get('category', self.current_annotation_type)
        
        mask_array = self._get_mask_array_by_category(category)
        if mask_array is None:
            mask_array = np.zeros((h, w), dtype=np.int32)
            self._set_mask_array_by_category(category, mask_array)

        # Merge editing mask back into appropriate mask array
        edit_box = (edit_x, edit_y, edit_width, edit_height)
        region = np.s_[edit_y:edit_y + edit_height, edit_x:edit_x + edit_width]
        editing_pixels = self._editing_mask[region] > 0
        stored = mask_array[region]
        affected_ids = set(np.unique(stored[editing_pixels]).tolist()) | {self.editing_instance_id}
        stored[editing_pixels] = self.editing_instance_id
        self._geometry_cache.invalidate_instances(category, affected_ids, region=edit_box)
        self._stale_overlay_regions.append(edit_box)
        
        # Mark combined mask cache as dirty
        self._combined_mask_dirty = True
        
        # Invalidate cached instance IDs (in case this was a new instance)
        self._cached_instance_ids = None
        
        # Persist the resolved category in annotation_metadata so subsequent
        # get_annotations() calls always return the right category.
        if self.editing_instance_id not in self.annotation_metadata:
            self.annotation_metadata[self.editing_instance_id] = {}
        self.annotation_metadata[self.editing_instance_id]['category'] = category
        
        # If this was a bbox-only annotation, remove the bbox_only flag from metadata
        if self.editing_instance_id in self.annotation_metadata:
            if 'bbox_only' in self.annotation_metadata[self.editing_instance_id]:
                del self.annotation_metadata[self.editing_instance_id]['bbox_only']
        
        # Clear editing state and free memory
        old_editing_mask = self._editing_mask
        self.editing_mask = None
        self.editing_instance_id = -1
        self.editing_instance_category = None
        self._editing_started_with_pixels = False
        del old_editing_mask
        
        # Remove editing visualization
        self._end_edit_overlay()
        
        # Redraw where the committed mask is
        if rebuild:
            self._redraw_changed_instances()
        self._clear_brush_history()
        
        self.annotation_changed.emit()
    
    def _remove_editing_items(self):
        """Remove the transient editing overlay and box from view."""
        self._end_edit_overlay()
        self._remove_editing_bbox_item()

    def delete_instance(self, instance_id, category=None, rebuild=True, emit_changed=True):
        """Delete one instance from masks, metadata, bboxes, and edit state."""
        if instance_id is None or instance_id <= 0:
            return False

        instance_id = int(instance_id)
        changed = False

        if category is None:
            category = self.annotation_metadata.get(instance_id, {}).get(
                'category',
                self.selected_instance_category or self.current_annotation_type
            )

        if self.editing_instance_id == instance_id:
            self.editing_mask = None
            self.editing_instance_id = -1
            self.editing_instance_category = None
            self._editing_started_with_pixels = False
            self._clear_brush_history()
            self._remove_editing_items()
            changed = True

        for _mask_category, mask_attr in MASK_ATTRIBUTES:
            mask_array = getattr(self, mask_attr, None)
            if mask_array is not None and self._erase_stored_instance(
                    _mask_category, mask_array, instance_id) is not None:
                changed = True

        if instance_id in self.annotation_metadata:
            del self.annotation_metadata[instance_id]
            changed = True

        if instance_id in self.mask_colors:
            del self.mask_colors[instance_id]
            changed = True

        for key in list(self.hidden_instance_keys):
            if (
                key == instance_id or
                (isinstance(key, tuple) and len(key) > 1 and key[1] == instance_id)
            ):
                self.hidden_instance_keys.discard(key)
        self.hidden_bbox_instance_ids.discard(instance_id)

        if instance_id in self.bbox_items_map:
            rect_item = self.bbox_items_map.pop(instance_id)
            try:
                if rect_item.scene() == self.scene:
                    self.scene.removeItem(rect_item)
            except (RuntimeError, AttributeError):
                pass
            changed = True

        if self.selected_bbox_id == instance_id:
            self.selected_bbox_id = None
        if self.selected_mask_idx == instance_id:
            self.selected_mask_idx = -1
            self.selected_instance_category = None
        if self.active_sam2_mask_idx == instance_id:
            self.active_sam2_mask_idx = -1

        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                pass
            self.selection_border_item = None

        for item in self.prompt_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                pass
        self.positive_points = []
        self.negative_points = []
        self.prompt_items = []

        self._combined_mask_dirty = True
        self._cached_instance_ids = None

        if rebuild:
            self._redraw_changed_instances()
        if emit_changed and changed:
            self.annotation_changed.emit()

        return changed

    @property
    def editing_mask_item(self):
        """The layer picturing the edit buffer, or None while there is no edit to picture."""
        overlay = self.edit_overlay
        if not self._edit_overlay_shows or overlay is None or sip.isdeleted(overlay):
            return None
        return overlay

    def edit_overlay_pixels(self):
        """The colours shown for the instance being edited, or None when none is pictured: an
        H x W array of premultiplied ARGB values (gui.mask_overlay.premultiplied_argb)."""
        item = self.editing_mask_item
        return None if item is None else item.pixels

    def _detach_edit_overlay(self):
        """Take the edit layer out of the scene, which deletes the items it owns when cleared."""
        self._edit_overlay_shows = False
        overlay = self.edit_overlay
        if overlay is None:
            return
        if sip.isdeleted(overlay):
            self.edit_overlay = None
        elif overlay.scene() is not None:
            overlay.scene().removeItem(overlay)

    def _end_edit_overlay(self):
        """The edit is over: its layer shows nothing until the next one is painted into it."""
        self._edit_overlay_shows = False
        overlay = self.edit_overlay
        if overlay is None:
            return
        if sip.isdeleted(overlay):
            self.edit_overlay = None
        else:
            overlay.setVisible(False)

    def _edit_colour_value(self):
        category = self.editing_instance_category or self.annotation_metadata.get(
            self.editing_instance_id, {}
        ).get('category', self.current_annotation_type)
        color = self.display_color_for_instance(self.editing_instance_id, category)
        return premultiplied_argb(color, min(max(int(self.mask_opacity), 0), 255))

    def _update_editing_visualization(self, update_labels=True):
        """Update visualization of the editing mask
        
        Shows the editing mask as an overlay on top of other instances.
        Paints the whole mask again - use for initialization or major changes.
        """
        if self._editing_mask is None or self.editing_instance_id <= 0:
            return
        
        h, w = self._editing_mask.shape
        overlay = self.edit_overlay
        if overlay is None or sip.isdeleted(overlay) or overlay.frame_shape != (h, w):
            if overlay is not None and not sip.isdeleted(overlay) and overlay.scene() is not None:
                overlay.scene().removeItem(overlay)
            # Over keypoint lines (125) and under keypoint markers (126), as the pixmap this
            # replaces was when an edit began. That one sat at 125 too, so the lines moved above it
            # whenever they were next redrawn; now the order no longer depends on what was drawn last.
            overlay = self.edit_overlay = MaskOverlayItem(h, w, z=125.5)
        if overlay.scene() is not self.scene:
            self.scene.addItem(overlay)

        # Wipe what the last edit left, then colour inside the rectangle around this mask. Nothing
        # outside it is read or written.
        overlay.clear()
        bbox = self._edit_bbox()
        if bbox is not None:
            x, y, width, height = bbox
            overlay.paint_where(x, y, x + width, y + height,
                                self._editing_mask[y:y + height, x:x + width] > 0,
                                self._edit_colour_value())
        self._edit_overlay_shows = True
        overlay.setVisible(self._is_editing_mask_visible())
        self._draw_or_update_editing_bbox()
        
        # Update selection border for editing mask (skip if actively drawing)
        if not self._is_actively_drawing and self.selected_mask_idx == self.editing_instance_id:
            self.add_selection_border(None, centroid=self._edit_geometry().centroid)
            if update_labels:
                self.update_instance_labels()

    def _is_editing_mask_visible(self):
        """Return whether the active editing overlay should be visible."""
        if self.editing_instance_id <= 0:
            return False
        category = self.editing_instance_category or self.annotation_metadata.get(
            self.editing_instance_id, {}
        ).get('category', self.current_annotation_type)
        return (
            self._segmentation_overlays_visible() and
            self.is_annotation_instance_visible(self.editing_instance_id, category)
        )

    def _sync_editing_mask_visibility(self):
        """Apply current global/class/instance visibility to the editing overlay."""
        item = self.editing_mask_item
        if item is not None:
            item.setVisible(self._is_editing_mask_visible())
        self._sync_editing_bbox_visibility()
    
    def _flush_pending_viz_update(self):
        """Flush pending visualization update (called by timer)"""
        if self._dirty_region is not None:
            self._update_editing_visualization_incremental(bounds=self._dirty_region)
            self._dirty_region = None
    
    def _update_editing_visualization_incremental(self, affected_pixels=None, *, bounds=None):
        """Update only the affected region of the editing visualization
        
        Much faster than a full repaint: only the rectangle that changed is coloured again, from
        the edit buffer itself.
        
        Args:
            affected_pixels: Boolean mask for fill/subtract operations
            bounds: Small source-image rectangle for batched brush/eraser strokes
        """
        if self._editing_mask is None or self.editing_instance_id <= 0:
            return
        
        overlay = self.editing_mask_item
        if overlay is None or overlay.frame_shape != self._editing_mask.shape:
            self._update_editing_visualization()
            return
        
        if bounds is None:
            # Fill and subtract say which pixels changed with a whole-frame array.
            changed = affected_pixels if affected_pixels.dtype == np.uint8 else (
                np.ascontiguousarray(affected_pixels).view(np.uint8)
                if affected_pixels.dtype == np.bool_ else (affected_pixels != 0).astype(np.uint8))
            x, y, width, height = cv2.boundingRect(changed)
            bounds = (x, y, x + width, y + height)
        left, top, right, bottom = bounds
        if right > left and bottom > top:
            overlay.set_rectangle(left, top, right, bottom,
                                  self._editing_mask[top:bottom, left:right] > 0,
                                  self._edit_colour_value())
        
        self._draw_or_update_editing_bbox()
        self._sync_editing_mask_visibility()
    
    def clear_selected_instance(self):
        """Remove the selected instance from the combined mask"""
        if self.selected_mask_idx <= 0:
            return
        self.delete_instance(
            self.selected_mask_idx,
            category=self.selected_instance_category
        )
        
    def undo(self):
        """Undo the last brush/eraser/fill edit for the active instance."""
        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()

        if self._editing_mask is None or self.editing_instance_id <= 0:
            print("Undo skipped: no active brush-edit instance.")
            return
        if not self.brush_undo_stack:
            print("Undo skipped: no brush history available.")
            return

        current_snapshot = self._make_editing_mask_snapshot()
        previous_snapshot = self.brush_undo_stack.pop()
        if current_snapshot is not None:
            self.brush_redo_stack.append(current_snapshot)
            self._trim_brush_stack(self.brush_redo_stack)

        self._brush_step_active = False
        self._brush_step_start_snapshot = None
        self._restore_editing_mask_snapshot(previous_snapshot)
        
    def redo(self):
        """Redo the last undone brush/eraser/fill edit for the active instance."""
        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()

        if self._editing_mask is None or self.editing_instance_id <= 0:
            print("Redo skipped: no active brush-edit instance.")
            return
        if not self.brush_redo_stack:
            print("Redo skipped: no brush redo history available.")
            return

        current_snapshot = self._make_editing_mask_snapshot()
        next_snapshot = self.brush_redo_stack.pop()
        if current_snapshot is not None:
            self.brush_undo_stack.append(current_snapshot)
            self._trim_brush_stack(self.brush_undo_stack)

        self._brush_step_active = False
        self._brush_step_start_snapshot = None
        self._restore_editing_mask_snapshot(next_snapshot)
        
    def set_brush_size(self, size):
        """Set brush size"""
        self.brush_size = max(1, int(size))
        self._update_brush_cursor_preview()
    
    def set_mask_opacity(self, opacity):
        """Set mask opacity and refresh all visualizations"""
        self.mask_opacity = opacity
        # Update all visualizations with new opacity
        self.rebuild_visualizations()
        
    def add_prompt_marker(self, x, y, is_positive):
        """Add a visual marker for SAM2 prompt point"""
        from PyQt6.QtWidgets import QGraphicsEllipseItem
        
        # Create circular marker
        radius = 5
        color = QColor(0, 255, 0) if is_positive else QColor(255, 0, 0)
        
        marker = QGraphicsEllipseItem(x - radius, y - radius, radius * 2, radius * 2)
        marker.setPen(QPen(color, 2))
        marker.setBrush(QBrush(color))
        marker.setZValue(10)  # Above everything
        
        self.scene.addItem(marker)
        self.prompt_items.append(marker)
        
    def clear_prompt_points(self):
        """Clear all SAM2 prompt points and remove active mask (only if it's a new temporary mask)"""
        # Remove visual markers
        for item in self.prompt_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        
        # Clear storage
        self.positive_points = []
        self.negative_points = []
        self.prompt_items = []
        
        # Remove the active SAM2 mask ONLY if it's not a selected instance
        # (i.e., it's a temporary mask being built, not an existing one being edited)
        if self.active_sam2_mask_idx > 0 and self.combined_mask is not None:
            # Only delete if it's NOT the selected instance (selected instances should be preserved)
            if self.active_sam2_mask_idx != self.selected_mask_idx:
                # Remove this instance from combined mask
                self.combined_mask[self.combined_mask == self.active_sam2_mask_idx] = 0
                
                # Remove color entry
                if self.active_sam2_mask_idx in self.mask_colors:
                    del self.mask_colors[self.active_sam2_mask_idx]
                
                # Rebuild visualizations
                self.rebuild_visualizations()
        
        # Remove selection border
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            self.selection_border_item = None
        
        # Reset active mask index
        self.active_sam2_mask_idx = -1
        self.selected_instance_category = None
        self._clear_brush_history()
    
    def start_new_sam2_instance(self):
        """Start annotating a new SAM2 instance"""
        # Clear prompts and reset for new instance
        for item in self.prompt_items:
            try:
                if item.scene() == self.scene:
                    self.scene.removeItem(item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
        
        self.positive_points = []
        self.negative_points = []
        self.prompt_items = []
        self.active_sam2_mask_idx = -1
        self.selected_mask_idx = -1
        self.selected_instance_category = None
        self._clear_brush_history()
        
        # Remove selection border
        if self.selection_border_item:
            try:
                if self.selection_border_item.scene() == self.scene:
                    self.scene.removeItem(self.selection_border_item)
            except (RuntimeError, AttributeError):
                # Item already deleted by Qt or invalid
                pass
            self.selection_border_item = None
    
    def get_prompt_points(self):
        """Get all accumulated prompt points for SAM2"""
        return {
            'positive': self.positive_points.copy(),
            'negative': self.negative_points.copy()
        }
    
    def set_show_segmentations(self, show):
        """Enable or disable segmentation mask display"""
        self.set_annotation_overlay_visibility(show_segmentations=show)

    def set_show_bboxes(self, show):
        """Enable or disable bounding box display"""
        self.set_annotation_overlay_visibility(show_bboxes=show)

    def set_annotation_overlay_visibility(self, show_segmentations=None, show_bboxes=None):
        """Set segmentation and bbox layer visibility together.

        Class-level and per-instance visibility are intentionally not changed here.
        """
        if show_segmentations is None:
            show_segmentations = self.show_segmentations
        if show_bboxes is None:
            show_bboxes = self.show_bboxes

        show_segmentations = bool(show_segmentations)
        show_bboxes = bool(show_bboxes)
        segmentation_changed = (
            self.show_segmentations != show_segmentations or
            self.masks_visible != show_segmentations
        )
        bboxes_changed = self.show_bboxes != show_bboxes

        if self._viz_update_timer.isActive():
            self._viz_update_timer.stop()
            self._flush_pending_viz_update()

        if not show_segmentations and self.show_segmentations:
            self.labels_visible_before_hiding = self.labels_visible
        if show_segmentations or show_bboxes:
            # Turning a layer back on ends a Space peek, so keypoints follow their own switch.
            layer = getattr(self, 'keypoint_layer', None)
            if layer is not None:
                layer.peeking = False

        self.show_segmentations = show_segmentations
        # Keep the old quick-mask state as an alias for the real segmentation
        # switch so Space, the toolbar checkbox, and the menu cannot disagree.
        self.masks_visible = show_segmentations
        self.show_bboxes = show_bboxes

        if not show_bboxes:
            self._deselect_bbox()

        # Switching a layer changes no mask colour: the overlay is shown or hidden as it is.
        self._redraw_changed_instances()

        if segmentation_changed:
            self.masks_visibility_changed.emit(show_segmentations)
        if bboxes_changed:
            self.bboxes_visibility_changed.emit(show_bboxes)
    
    def set_bbox_mode(self, enabled):
        """DEPRECATED: Use set_show_bboxes instead"""
        self.set_show_bboxes(enabled)
    
    def _get_bbox_at_pos(self, pos):
        """Get bbox ID at scene position.

        If multiple bboxes contain the point, keep the active selection when it
        is one of the hits. Otherwise the click is ambiguous and returns None.
        
        Args:
            pos: QPointF scene position
            
        Returns:
            mask_id of bbox at position, or None
        """
        # Clean up any deleted items while iterating
        to_remove = []
        hits = []
        
        for mask_id, rect_item in self.bbox_items_map.items():
            try:
                if rect_item.rect().contains(pos):
                    hits.append(mask_id)
            except (RuntimeError, AttributeError):
                # Item has been deleted by Qt or is invalid
                to_remove.append(mask_id)
        
        # Clean up deleted items from map
        for mask_id in to_remove:
            del self.bbox_items_map[mask_id]

        if not hits:
            return None

        for active_id in (
            self.editing_instance_id,
            self.selected_bbox_id,
            self.selected_mask_idx,
        ):
            if active_id and active_id in hits:
                return active_id

        if len(hits) == 1:
            return hits[0]
        
        return None
    
    def _select_bbox(self, mask_id, zoom=True):
        """Select a bbox for editing
        
        Args:
            mask_id: ID of bbox to select
            zoom: Whether to zoom to the bbox after selecting it.
        """
        if mask_id not in self.bbox_items_map:
            return
        
        # Deselect previous bbox
        if self.selected_bbox_id and self.selected_bbox_id != mask_id:
            self._deselect_bbox()
        
        self.selected_bbox_id = mask_id
        self.selected_mask_idx = mask_id  # Keep instance selection in sync
        self.selected_instance_category = self.annotation_metadata.get(mask_id, {}).get(
            'category', self.selected_instance_category or self.current_annotation_type
        )
        rect_item = self.bbox_items_map[mask_id]
        
        # Highlight selected bbox by increasing pen width
        color = self.display_color_for_instance(mask_id)
        pen = QPen(QColor(color[0], color[1], color[2]))
        pen.setWidth(6)  # Thicker for selected bbox
        rect_item.setPen(pen)
        rect_item.setZValue(101)  # Bring to front
        
        # Always allow bbox editing — the bbox is independent metadata
        # even when the instance also has a segmentation mask
        self._create_bbox_handles()
        self.setToolTip("Drag corners to resize, drag center to move bbox")
        
        if zoom:
            rect = rect_item.rect()
            self.zoom_to_rect(int(rect.x()), int(rect.y()),
                              int(rect.width()), int(rect.height()), padding=100)
        if self.current_tool == 'bbox':
            self._update_bbox_dimension_label(rect_item.rect())
        self.instance_selected.emit(mask_id, self.selected_instance_category)
    
    def _deselect_bbox(self):
        """Deselect currently selected bbox"""
        if self.selected_bbox_id and self.selected_bbox_id in self.bbox_items_map:
            rect_item = self.bbox_items_map[self.selected_bbox_id]
            
            # Reset pen to normal
            color = self.display_color_for_instance(self.selected_bbox_id)
            pen = QPen(QColor(color[0], color[1], color[2]))
            pen.setWidth(4)  # Normal width
            rect_item.setPen(pen)
            rect_item.setZValue(100)  # Normal z-order
        
        # Remove handles
        for handle in self.bbox_handles:
            try:
                self.scene.removeItem(handle)
            except RuntimeError:
                pass
        self.bbox_handles = []
        
        self.selected_bbox_id = None
        self._remove_dimension_label('bbox_dimension_label_item')
        if self.show_bboxes:
            self.setToolTip("Click on a bbox to select and edit")
    
    def _create_new_bbox(self, rect):
        """Create a new bbox annotation from a drawn rectangle
        
        Args:
            rect: QRectF of the drawn bbox
        """
        from PyQt6.QtGui import QPen, QColor
        
        # New bbox drawing only attaches to an explicitly selected instance.
        if self.selected_mask_idx <= 0:
            print("BBox creation skipped: create or select an instance first.")
            return

        mask_id = self.selected_mask_idx
        
        # Update or create metadata for this instance
        if mask_id not in self.annotation_metadata:
            self.annotation_metadata[mask_id] = {}

        # Preserve existing category if set; otherwise use current annotation type
        existing_category = self.annotation_metadata[mask_id].get('category', self.current_annotation_type)
        self.ensure_instance_color(mask_id, existing_category)

        # Create bbox metadata
        bbox = [int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height())]

        self.annotation_metadata[mask_id].update({
            'mask_id': mask_id,
            'bbox': bbox,
            'bbox_only': True,  # Mark as bbox-only until segmentation is added
            'category': existing_category
        })
        self._update_bee_display_colors()
        color = self.display_color_for_instance(mask_id, existing_category)
        
        # Invalidate cached instance IDs since we created a new one
        self._cached_instance_ids = None
        
        # Create rectangle item for visualization
        rect_item = OutwardBBoxRectItem(rect)
        pen = QPen(QColor(color[0], color[1], color[2]))
        pen.setWidth(4)
        rect_item.setPen(pen)
        rect_item.setZValue(100)
        
        self.scene.addItem(rect_item)
        self.mask_items.append(rect_item)
        self.bbox_items_map[mask_id] = rect_item
        
        # Update labels if visible
        self.update_instance_labels()
        
        # Select the newly created bbox
        self._select_bbox(mask_id)
        
        # Emit annotation changed signal
        self.annotation_changed.emit()
        
        print(f"Created new bbox with ID {mask_id}: {bbox}")
    
    def _create_bbox_handles(self):
        """Create corner and edge handles for the selected bbox."""
        from PyQt6.QtWidgets import QGraphicsEllipseItem
        
        # Remove old handles
        for handle in self.bbox_handles:
            try:
                self.scene.removeItem(handle)
            except RuntimeError:
                pass
        self.bbox_handles = []
        
        if not self.selected_bbox_id or self.selected_bbox_id not in self.bbox_items_map:
            return
        
        rect = self.bbox_items_map[self.selected_bbox_id].rect()
        handle_size = 10
        handle_color = QColor(255, 255, 0)  # Yellow handles
        
        positions = {
            'tl': rect.topLeft(),
            'tm': QPointF(rect.center().x(), rect.top()),
            'tr': rect.topRight(),
            'ml': QPointF(rect.left(), rect.center().y()),
            'mr': QPointF(rect.right(), rect.center().y()),
            'bl': rect.bottomLeft(),
            'bm': QPointF(rect.center().x(), rect.bottom()),
            'br': rect.bottomRight()
        }
        
        for handle_id, handle_pos in positions.items():
            handle = QGraphicsEllipseItem(
                handle_pos.x() - handle_size/2,
                handle_pos.y() - handle_size/2,
                handle_size, handle_size
            )
            handle.setBrush(QBrush(handle_color))
            handle.setPen(QPen(QColor(0, 0, 0), 1))
            handle.setZValue(102)  # Above bbox
            handle.setData(0, handle_id)
            self.scene.addItem(handle)
            self.bbox_handles.append(handle)
    
    def _update_bbox_handles(self):
        """Update corner and edge handle positions."""
        if not self.selected_bbox_id or self.selected_bbox_id not in self.bbox_items_map:
            return
        
        rect = self.bbox_items_map[self.selected_bbox_id].rect()
        handle_size = 10
        
        positions = {
            'tl': rect.topLeft(),
            'tm': QPointF(rect.center().x(), rect.top()),
            'tr': rect.topRight(),
            'ml': QPointF(rect.left(), rect.center().y()),
            'mr': QPointF(rect.right(), rect.center().y()),
            'bl': rect.bottomLeft(),
            'bm': QPointF(rect.center().x(), rect.bottom()),
            'br': rect.bottomRight()
        }
        
        for handle in self.bbox_handles:
            handle_id = handle.data(0)
            if handle_id in positions:
                handle_pos = positions[handle_id]
                handle.setRect(
                    handle_pos.x() - handle_size/2,
                    handle_pos.y() - handle_size/2,
                    handle_size, handle_size
                )

    @staticmethod
    def _resize_bbox_rect(original_rect, handle_id, scene_pos,
                          minimum_size=3.0, bounds=None):
        """Resize a bbox while keeping the opposite side/corner fixed."""
        left = float(original_rect.left())
        right = float(original_rect.right())
        top = float(original_rect.top())
        bottom = float(original_rect.bottom())
        x = float(scene_pos.x())
        y = float(scene_pos.y())
        minimum_size = max(1.0, float(minimum_size))

        bound_left = float(bounds.left()) if bounds is not None else float('-inf')
        bound_right = float(bounds.right()) if bounds is not None else float('inf')
        bound_top = float(bounds.top()) if bounds is not None else float('-inf')
        bound_bottom = float(bounds.bottom()) if bounds is not None else float('inf')

        if handle_id in {'tl', 'ml', 'bl'}:
            left = max(bound_left, min(x, right - minimum_size))
        if handle_id in {'tr', 'mr', 'br'}:
            right = min(bound_right, max(x, left + minimum_size))
        if handle_id in {'tl', 'tm', 'tr'}:
            top = max(bound_top, min(y, bottom - minimum_size))
        if handle_id in {'bl', 'bm', 'br'}:
            bottom = min(bound_bottom, max(y, top + minimum_size))

        return QRectF(left, top, right - left, bottom - top)
    
    def _get_bbox_handle_at_pos(self, pos):
        """Get bbox handle at scene position
        
        Args:
            pos: QPointF scene position
            
        Returns:
            Handle ID ('tl', 'tm', 'tr', 'ml', 'mr', 'bl', 'bm', 'br') or None
        """
        for handle in self.bbox_handles:
            try:
                if handle.sceneBoundingRect().adjusted(-3, -3, 3, 3).contains(pos):
                    return handle.data(0)
            except RuntimeError:
                # Handle has been deleted by Qt
                continue
        return None
    
    
    def set_annotation_type_visibility(self, annotation_type, visible, rebuild=True):
        """Set visibility for a specific annotation type
        
        Args:
            annotation_type: Annotation type ('bee', 'hive', or 'chamber')
            visible: Boolean visibility state
            rebuild: If True, rebuild visualizations immediately (default: True)
        """
        if annotation_type in self.annotation_type_visibility:
            self.annotation_type_visibility[annotation_type] = visible
            if rebuild:
                self.rebuild_visualizations()
    
    
    # Chamber and Hive mask management methods
    
    def set_annotation_type(self, annotation_type, rebuild=True):
        """Set the current annotation type (bee/chamber/hive)
        
        Args:
            annotation_type: 'bee', 'chamber', or 'hive'
            rebuild: If True, rebuild visualizations immediately (default: True)
        """
        if annotation_type not in CATEGORIES:
            return

        if annotation_type == self.current_annotation_type:
            return  # No change — nothing to do

        # Commit any active editing before switching type so the
        # edited mask is written back to the correct array and the
        # editing overlay is cleared.
        if self.editing_instance_id > 0:
            self.commit_editing()

        # Deselect current instance — it belongs to the old type
        self.selected_mask_idx = -1
        self.selected_instance_category = None
        self.active_sam2_mask_idx = -1

        self.current_annotation_type = annotation_type

        # Rebuild so only the new type's overlay is shown
        if rebuild:
            self.rebuild_visualizations()
    
    def get_annotation_type(self):
        """Get the current annotation type
        
        Returns:
            String: 'bee', 'chamber', or 'hive'
        """
        return self.current_annotation_type
