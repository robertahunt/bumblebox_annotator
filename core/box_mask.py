"""Bee masks held as cut-outs.

The segmentation model returns each bee's mask at the size of its own input, and the tracker
measures it at the size of the frame. Stretching every mask to a full-frame array (12 MB each for
a 3040 x 4056 frame, 30 to 50 bees a frame) and then reading those arrays for every measurement
was most of the tracker's time outside the models and the tag search.

A BoxMask keeps only the rectangle that contains the mask's pixels, and where that rectangle sits
in the frame. Every number taken from it here is the number the full-frame array gives:
scripts/test_box_mask.py compares them. Code that needs the full-frame array still gets it from
full(), or from the mask attribute of a BoxMaskDetection, which builds it on first use.
"""

from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from core.instance_tracker import Detection

_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)
_KERNEL_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


class BoxMask:
    """A 0/255 mask of one frame, stored as the smallest rectangle holding its pixels.

    frame_shape: (rows, columns) of the frame.
    x, y: frame column and row of pixels[0, 0].
    pixels: uint8 array, 0 or 255; shape (0, 0) for a mask with no pixels.
    """

    __slots__ = ('frame_shape', 'x', 'y', 'pixels', '_full', '_stats')

    # Full-frame arrays built since the program started. The tracker's own steps build none;
    # a rising count means some step is still reading whole frames.
    full_builds = 0

    def __init__(self, frame_shape: Tuple[int, int], x: int, y: int, pixels: np.ndarray):
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        self.x = int(x)
        self.y = int(y)
        self.pixels = pixels
        self._full = None
        self._stats = None

    @classmethod
    def from_full(cls, mask: np.ndarray) -> 'BoxMask':
        """The cut-out of a full-frame mask (any dtype; pixels are where mask > 0)."""
        if mask.dtype == np.uint8:
            binary = mask
        elif mask.dtype == np.bool_:
            binary = mask.view(np.uint8)
        else:
            binary = (mask > 0).astype(np.uint8)
        binary = np.ascontiguousarray(binary)
        x, y, w, h = cv2.boundingRect(binary)
        pixels = (binary[y:y + h, x:x + w] > 0).astype(np.uint8) * 255
        return cls(mask.shape[:2], x, y, pixels)

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the full-frame mask this stands for."""
        return self.frame_shape

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    def full(self) -> np.ndarray:
        """The full-frame 0/255 array (built once, then kept)."""
        if self._full is None:
            full = np.zeros(self.frame_shape, dtype=np.uint8)
            full[self.y:self.y + self.height, self.x:self.x + self.width] = self.pixels
            self._full = full
            BoxMask.full_builds += 1
        return self._full

    def stats(self) -> Tuple[int, Optional[Tuple[float, float]]]:
        """Pixel count and mean (x, y) of the pixels; (0, None) when there are none.

        The same sums, shift and division as mask_pixels_and_centroid makes on the full-frame
        array, whose bounding box is this rectangle.
        """
        if self._stats is None:
            if self.pixels.size == 0:
                self._stats = (0, None)
            else:
                moments = cv2.moments(self.pixels, binaryImage=True)
                count = moments['m00']
                centroid = (float((moments['m10'] + self.x * count) / count),
                            float((moments['m01'] + self.y * count) / count))
                self._stats = (int(count), centroid)
        return self._stats

    def hit(self, row: int, col: int) -> bool:
        """Whether frame pixel (row, col) is in the mask; False outside the frame."""
        r, c = row - self.y, col - self.x
        return bool(0 <= r < self.height and 0 <= c < self.width and self.pixels[r, c] > 0)

    def value_range(self) -> Tuple[int, int]:
        """(min, max) of the full-frame array."""
        if self.pixels.size == 0:
            return 0, 0
        covers_frame = self.pixels.shape == self.frame_shape
        return (int(self.pixels.min()) if covers_frame else 0), int(self.pixels.max())

    def window(self, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """The mask inside frame rectangle [x1, x2) x [y1, y2), as a new uint8 0/1 array."""
        out = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        ix1, iy1 = max(x1, self.x), max(y1, self.y)
        ix2, iy2 = min(x2, self.x + self.width), min(y2, self.y + self.height)
        if ix2 > ix1 and iy2 > iy1:
            out[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = (
                self.pixels[iy1 - self.y:iy2 - self.y, ix1 - self.x:ix2 - self.x] > 0)
        return out


class BoxMaskDetection(Detection):
    """A Detection whose mask is kept as a BoxMask.

    box_mask is what the tracker's own steps read. mask is still there for everything else: it
    builds the full-frame array the first time it is read. Setting mask to an array replaces
    the cut-out.
    """

    def __init__(self, bbox, box_mask: Optional[BoxMask] = None, **kwargs):
        self.box_mask = box_mask
        self._mask = None
        kwargs.pop('mask', None)
        super().__init__(bbox=bbox, mask=None, **kwargs)

    def __repr__(self):
        return (f'BoxMaskDetection(bbox={self.bbox!r}, confidence={self.confidence!r}, '
                f'source={self.source!r}, instance_id={self.instance_id!r})')

    @property
    def mask(self):
        if self._mask is None and self.box_mask is not None:
            return self.box_mask.full()
        return self._mask

    @mask.setter
    def mask(self, value):
        self._mask = value
        if value is not None:
            self.box_mask = None


def mask_of(detection):
    """A detection's mask without building a full frame: its BoxMask if it has one, else its
    mask array (or None)."""
    box_mask = getattr(detection, 'box_mask', None)
    return box_mask if box_mask is not None else detection.mask


def has_mask(detection) -> bool:
    return mask_of(detection) is not None


@lru_cache(maxsize=32)
def nearest_maps(src_shape: Tuple[int, int], dst_shape: Tuple[int, int],
                 dtype_name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Where OpenCV's nearest-neighbour resize reads each output pixel from.

    Returns (xmap, ymap) with resized[r, c] == source[ymap[r], xmap[c]] for
    cv2.resize(source, (dst columns, dst rows), interpolation=cv2.INTER_NEAREST) on an array of
    this shape and dtype, or None if that cannot be shown.

    The maps are read off OpenCV itself, not computed from a formula: images holding each
    pixel's own column number (then row number) are resized with the same call, and the result
    must be the same in every row (column). Different builds of OpenCV may round differently;
    whatever this build does is what the maps hold.
    """
    src_rows, src_cols = src_shape
    dst_rows, dst_cols = dst_shape
    if (src_rows, src_cols) == (dst_rows, dst_cols):
        return np.arange(src_cols, dtype=np.intp), np.arange(src_rows, dtype=np.intp)
    dtype = np.dtype(dtype_name)
    if dtype not in (np.dtype(np.uint8), np.dtype(np.float32), np.dtype(np.float64)):
        return None
    if min(src_rows, src_cols, dst_rows, dst_cols) < 1 or max(src_rows, src_cols) >= 65536:
        return None

    def resized_index(index_image):
        # uint8 cannot hold an index, so send its low and high bytes through separately.
        if dtype == np.uint8:
            low = cv2.resize((index_image & 255).astype(np.uint8), (dst_cols, dst_rows),
                             interpolation=cv2.INTER_NEAREST)
            high = cv2.resize((index_image >> 8).astype(np.uint8), (dst_cols, dst_rows),
                              interpolation=cv2.INTER_NEAREST)
            return low.astype(np.intp) | (high.astype(np.intp) << 8)
        return cv2.resize(index_image.astype(dtype), (dst_cols, dst_rows),
                          interpolation=cv2.INTER_NEAREST).astype(np.intp)

    columns = np.broadcast_to(np.arange(src_cols, dtype=np.int32)[None, :], (src_rows, src_cols))
    rows = np.broadcast_to(np.arange(src_rows, dtype=np.int32)[:, None], (src_rows, src_cols))
    x_image = resized_index(columns)
    y_image = resized_index(rows)
    xmap = x_image[0].copy()
    ymap = y_image[:, 0].copy()
    if not (x_image == xmap[None, :]).all() or not (y_image == ymap[:, None]).all():
        return None
    return xmap, ymap


def box_mask_from_model(binary: np.ndarray, frame_shape: Tuple[int, int],
                        maps: Tuple[np.ndarray, np.ndarray]) -> BoxMask:
    """The BoxMask of a model-size mask stretched to the frame.

    binary: the model's mask as a contiguous uint8 array, non-zero where the mask is set.
    maps: nearest_maps for the model mask's shape and dtype and this frame shape.

    Same pixels as cv2.resize(mask, frame size, INTER_NEAREST) followed by the threshold:
    a nearest-neighbour resize only copies pixels, so thresholding before or after is the same.
    """
    xmap, ymap = maps
    x, y, w, h = cv2.boundingRect(binary)
    if w == 0 or h == 0:
        return BoxMask(frame_shape, 0, 0, np.zeros((0, 0), dtype=np.uint8))
    cols = np.flatnonzero((xmap >= x) & (xmap < x + w))
    rows = np.flatnonzero((ymap >= y) & (ymap < y + h))
    if len(cols) == 0 or len(rows) == 0:
        return BoxMask(frame_shape, 0, 0, np.zeros((0, 0), dtype=np.uint8))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    pixels = binary[ymap[y0:y1][:, None], xmap[x0:x1][None, :]]
    pixels = np.ascontiguousarray((pixels > 0).astype(np.uint8) * 255)
    # The rectangle is already tight when the maps reach every source pixel in order (any
    # enlargement); trim it in case they do not.
    tx, ty, tw, th = cv2.boundingRect(pixels)
    if tw == 0 or th == 0:
        return BoxMask(frame_shape, 0, 0, np.zeros((0, 0), dtype=np.uint8))
    if (tx, ty, tw, th) != (0, 0, x1 - x0, y1 - y0):
        pixels = np.ascontiguousarray(pixels[ty:ty + th, tx:tx + tw])
    return BoxMask(frame_shape, x0 + tx, y0 + ty, pixels)


def contact_region(bbox_a, bbox_b, frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """The frame rectangle (x1, y1, x2, y2) two bees' contact is counted in: both boxes and one
    pixel around them, inside the frame."""
    frame_h, frame_w = frame_shape[:2]
    ax1, ay1, ax2, ay2 = [float(v) for v in bbox_a]
    bx1, by1, bx2, by2 = [float(v) for v in bbox_b]
    x1 = max(0, int(np.floor(min(ax1, bx1))) - 1)
    y1 = max(0, int(np.floor(min(ay1, by1))) - 1)
    x2 = min(frame_w, int(np.ceil(max(ax2, bx2))) + 1)
    y2 = min(frame_h, int(np.ceil(max(ay2, by2))) + 1)
    return x1, y1, x2, y2


def box_contact_stats(mask_a: BoxMask, mask_b: BoxMask,
                      region: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """(overlap pixels, contact pixels) of two masks inside a frame rectangle.

    Overlap: pixels in both masks. Contact: pixels of b in a, or next to a pixel of a (3 x 3
    neighbourhood). Only pixels inside the rectangle count, for both masks, exactly as when the
    rectangle is cut out of two full-frame masks and a is dilated there.

    Only b's pixels within one pixel of a's rectangle can count, so the work is done there:
    a window on b, and a's pixels one pixel further out so that its dilation is complete
    inside the window.
    """
    rx1, ry1, rx2, ry2 = region
    ax1, ay1 = max(mask_a.x, rx1), max(mask_a.y, ry1)
    ax2, ay2 = min(mask_a.x + mask_a.width, rx2), min(mask_a.y + mask_a.height, ry2)
    bx1, by1 = max(mask_b.x, rx1), max(mask_b.y, ry1)
    bx2, by2 = min(mask_b.x + mask_b.width, rx2), min(mask_b.y + mask_b.height, ry2)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0, 0
    wx1, wy1 = max(ax1 - 1, bx1), max(ay1 - 1, by1)
    wx2, wy2 = min(ax2 + 1, bx2), min(ay2 + 1, by2)
    if wx2 <= wx1 or wy2 <= wy1:
        return 0, 0
    ex1, ey1 = max(wx1 - 1, rx1), max(wy1 - 1, ry1)
    ex2, ey2 = min(wx2 + 1, rx2), min(wy2 + 1, ry2)
    a_wide = mask_a.window(ex1, ey1, ex2, ey2)
    inner = (slice(wy1 - ey1, wy2 - ey1), slice(wx1 - ex1, wx2 - ex1))
    b_window = mask_b.pixels[wy1 - mask_b.y:wy2 - mask_b.y, wx1 - mask_b.x:wx2 - mask_b.x] > 0
    overlap_pixels = int(np.logical_and(a_wide[inner] > 0, b_window).sum())
    dilated_a = cv2.dilate(a_wide, _KERNEL_3X3, iterations=1) > 0
    contact_pixels = int(np.logical_and(dilated_a[inner], b_window).sum())
    return overlap_pixels, contact_pixels


def may_touch(masks) -> np.ndarray:
    """For a list of BoxMask (or None), a square bool array: [i, j] is False only when masks i
    and j cannot overlap or touch (their rectangles are more than one pixel apart), in which
    case box_contact_stats(i, j, any rectangle) is (0, 0)."""
    n = len(masks)
    x1 = np.zeros(n, dtype=np.int64)
    y1 = np.zeros(n, dtype=np.int64)
    x2 = np.zeros(n, dtype=np.int64)
    y2 = np.zeros(n, dtype=np.int64)
    for index, mask in enumerate(masks):
        if mask is not None and mask.pixels.size:
            x1[index], y1[index] = mask.x, mask.y
            x2[index], y2[index] = mask.x + mask.width, mask.y + mask.height
        else:
            x1[index] = y1[index] = 1 << 40  # an empty rectangle far from every other
            x2[index] = y2[index] = (1 << 40) - 10
    # a grown by one pixel meets b
    return ((x1[:, None] - 1 < x2[None, :]) & (x2[:, None] + 1 > x1[None, :]) &
            (y1[:, None] - 1 < y2[None, :]) & (y2[:, None] + 1 > y1[None, :]))


def nearest_pixel_tree(mask: np.ndarray, points) -> Optional[cKDTree]:
    """A KD-tree giving, for each of `points`, the distance to the nearest pixel of mask > 0.

    tree.query(p)[0] is the same number as cKDTree(every pixel of the mask, as (x, y)).query(p)[0]
    for every p in `points` ((x, y) pairs, not necessarily whole numbers), but the tree holds
    only the pixels that can be nearest: the mask's edge pixels (those with a neighbour above,
    below, left or right that is not in the mask), and for each point the up to four pixels
    around it. Any other pixel is an inside pixel at least one whole step from the point along
    some axis, so its neighbour one step nearer along that axis is also in the mask and is at
    least as near, in exact arithmetic and in the tree's own (each axis' term can only shrink).
    Following such steps ends at an edge pixel or at one of the four around the point.

    A hive mask of 1.7 million pixels has about 20 thousand edge pixels; building the tree on
    all of them took 0.4 s per frame.

    Returns None for a mask with no pixels.
    """
    if mask.dtype == np.uint8:
        binary = mask
    elif mask.dtype == np.bool_:
        binary = mask.view(np.uint8)
    else:
        binary = (mask > 0).astype(np.uint8)
    binary = np.ascontiguousarray(binary)
    if cv2.countNonZero(binary) == 0:
        return None
    # Pixels whose four neighbours are all in the mask (outside the frame counts as not in it).
    inside = cv2.erode(binary, _KERNEL_CROSS, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    edge = cv2.findNonZero(cv2.compare(binary, inside, cv2.CMP_NE))
    coords = [edge.reshape(-1, 2).astype(np.int64)] if edge is not None else []
    rows, cols = binary.shape[:2]
    around = []
    for px, py in points:
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        for x in {int(np.floor(px)), int(np.ceil(px))}:
            for y in {int(np.floor(py)), int(np.ceil(py))}:
                if 0 <= x < cols and 0 <= y < rows and binary[y, x]:
                    around.append((x, y))
    if around:
        coords.append(np.array(around, dtype=np.int64))
    return cKDTree(np.vstack(coords))


def add_mask_to_counts(counts: np.ndarray, mask: np.ndarray) -> None:
    """counts += (mask > 0), touching only the rectangle that holds the mask's pixels."""
    if mask.dtype != np.uint8 or mask.ndim != 2:
        counts += mask > 0
        return
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(mask))
    if w and h:
        counts[y:y + h, x:x + w] += mask[y:y + h, x:x + w] > 0
