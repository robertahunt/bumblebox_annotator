"""A layer of coloured masks drawn from one array that is edited in place.

The canvas has two: the finished instances, and the instance being edited. The first used to be
rebuilt from nothing whenever an instance changed: a new full-frame colour array, a copy of it for
Qt, and a conversion of that copy to a pixmap (about 50 MB each on a 4056 x 3040 frame, 60-110 ms
in all). The second copied the whole box around the edited mask to a new pixmap on every update of
a stroke, 23 MB for a hive mask. Here Qt draws straight from the array the canvas writes into, so a
change costs the size of what changed, and the arrays are kept from frame to frame.
"""

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QGraphicsItem

# Past this many painted rectangles they are remembered as the one rectangle around them all.
MAX_TRACKED_RECTANGLES = 256


def premultiplied_argb(color, alpha):
    """The 32-bit pixel Qt shows for an (r, g, b) colour at this opacity (0-255).

    Qt composites images whose colour channels are already multiplied by alpha; this is the value
    QPixmap.fromImage produced from the plain (r, g, b, alpha) the overlay used to hold.
    """
    alpha = int(alpha)
    red, green, blue = ((int(channel) * alpha + 127) // 255 for channel in color[:3])
    return (alpha << 24) | (red << 16) | (green << 8) | blue


class MaskOverlayItem(QGraphicsItem):
    """A full-frame layer whose pixels are the uint32 array ``pixels`` (premultiplied ARGB)."""

    def __init__(self, height, width, z=1):
        super().__init__()
        self.pixels = np.zeros((height, width), dtype=np.uint32)
        # The image shares the array's memory; both live as long as this item.
        self._image = QImage(self.pixels.data, width, height, width * 4,
                             QImage.Format.Format_ARGB32_Premultiplied)
        self._bounds = QRectF(0, 0, width, height)
        self._painted = []  # (top, bottom, left, right) rectangles that may hold colour
        self.setZValue(z)  # 1: above the image, below outlines, boxes and labels
        # A picture only: clicks go to whatever is under it.
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    @property
    def frame_shape(self):
        """(height, width). Not called shape: that is QGraphicsItem's outline for hit tests."""
        return self.pixels.shape

    def boundingRect(self):
        return self._bounds

    def paint(self, painter, option, widget=None):
        # Nearest-neighbour scaling, as the pixmap item this replaces used: mask edges stay exact
        # and it is the fast path.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(0, 0, self._image)

    def clear(self):
        """Make every pixel transparent, touching only the rectangles that were painted."""
        for top, bottom, left, right in self._painted:
            self.pixels[top:bottom, left:right] = 0
        self._painted = []
        self.update()

    def _painted_in(self, left, top, right, bottom):
        self._painted.append((top, bottom, left, right))
        if len(self._painted) > MAX_TRACKED_RECTANGLES:
            tops, bottoms, lefts, rights = zip(*self._painted)
            self._painted = [(min(tops), max(bottoms), min(lefts), max(rights))]
        self.update(QRectF(left, top, right - left, bottom - top))

    def clear_rectangle(self, left, top, right, bottom):
        self.pixels[top:bottom, left:right] = 0
        self.update(QRectF(left, top, right - left, bottom - top))

    def paint_where(self, left, top, right, bottom, where, value):
        """Set the pixels of a rectangle selected by the boolean array ``where`` to one colour,
        leaving the others as they are."""
        self.pixels[top:bottom, left:right][where] = value
        self._painted_in(left, top, right, bottom)

    def set_rectangle(self, left, top, right, bottom, where, value):
        """Make a rectangle one colour where the boolean array ``where`` is set and transparent
        elsewhere."""
        np.multiply(where, np.uint32(value), out=self.pixels[top:bottom, left:right], casting='unsafe')
        self._painted_in(left, top, right, bottom)
