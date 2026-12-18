"""Standard COCO masks, distinct from the annotator's legacy row-major RLE.

An instance covers a small part of a frame, and a COCO RLE lists its pixels column by column. So
both directions work on the columns the instance is in and never on the whole frame: encoding or
decoding one bee on a 4056 x 3040 frame took 8 and 6.5 ms through whole-frame arrays, 30 times per
frame saved or read, and takes well under a millisecond this way. The results are the same bytes
and the same pixels.
"""

import numpy as np
from pycocotools import mask as mask_utils

from core.mask_geometry import mask_box, remember_mask_box  # noqa: F401 (used by callers of this module)


def rle_counts(text):
    """The run lengths in a compressed COCO RLE string (pycocotools' rleFrString), as an int64 array.

    Each number is written in 5-bit pieces, lowest first, one character per piece: the character's
    code minus 48 holds the piece, with 32 added while more pieces follow, and bit 16 of the last
    piece is the sign. From the fourth number on, a number is the difference from the one two before
    it.
    """
    codes = np.frombuffer(text.encode('ascii') if isinstance(text, str) else bytes(text), dtype=np.uint8)
    if not codes.size:
        return np.zeros(0, dtype=np.int64)
    codes = codes.astype(np.int64) - 48
    last = (codes & 0x20) == 0  # the last character of each number
    if not last[-1]:
        raise ValueError('Truncated COCO RLE counts')
    ends = np.flatnonzero(last)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    number = np.cumsum(last) - last  # which number each character belongs to
    place = np.arange(codes.size) - starts[number]
    values = np.add.reduceat((codes & 0x1f) << (5 * place), starts)
    negative = (codes[ends] & 0x10) != 0
    values[negative] -= np.int64(1) << (5 * (ends[negative] - starts[negative] + 1))
    counts = values.copy()
    counts[1::2] = np.cumsum(values[1::2])
    counts[2::2] = np.cumsum(values[2::2])
    return counts


# Beyond this many pixels in the box around a mask (a hive mask, say), pycocotools working through
# whole columns in C is quicker than NumPy working on the box.
BOX_PIXELS_FOR_NUMPY = 1_000_000


def _compressed(counts, height, width):
    """Run lengths to the compressed RLE pycocotools writes for them."""
    rle = mask_utils.frPyObjects({'size': [height, width], 'counts': counts.tolist()}, height, width)
    return {'size': [height, width], 'counts': rle['counts'].decode('ascii')}


def encode_mask(mask, box=None):
    """A mask as compressed COCO RLE: what pycocotools gives for the whole array, byte for byte.

    The runs are read from the box around the mask's pixels, not from the whole frame. box is that
    (x, y, width, height) when the caller already has it, which saves the one scan made to find it.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError('An instance mask must be two-dimensional')
    height, width = mask.shape
    total = height * width
    if box is None:
        box = mask_box(mask)
    if box is None:
        return _compressed(np.array([total] if total else [], dtype=np.int64), height, width)
    x, y, box_width, box_height = (int(value) for value in box)
    if box_width * box_height > BOX_PIXELS_FOR_NUMPY:
        # The columns the mask is in, encoded by pycocotools. Their run lengths are the whole
        # frame's but for the blank columns before and after, which lengthen the first and the
        # last run of blank pixels.
        columns = np.asfortranarray(mask[:, x:x + box_width] > 0, dtype=np.uint8)
        counts = rle_counts(mask_utils.encode(columns)['counts'])
        after = (width - x - box_width) * height
        if len(counts) % 2:  # an odd number of runs ends with blank pixels
            counts[-1] += after
        elif after:
            counts = np.append(counts, after)
        counts[0] += x * height
        return _compressed(counts, height, width)
    # Where each column's runs of mask pixels start and end: the steps up and down in the box,
    # with a blank row added above and below it.
    padded = np.zeros((box_height + 2, box_width), dtype=np.int8)
    padded[1:-1] = mask[y:y + box_height, x:x + box_width] > 0
    steps = np.diff(padded, axis=0).T  # one row per column, so that np.nonzero goes column by column
    start_column, start_row = np.nonzero(steps == 1)
    end_column, end_row = np.nonzero(steps == -1)
    starts = (x + start_column) * height + y + start_row  # counted down the columns of the frame
    ends = (x + end_column) * height + y + end_row
    edges = np.empty(2 * starts.size, dtype=np.int64)
    edges[0::2], edges[1::2] = starts, ends
    if box_height == height:
        # A run that reaches the bottom of the frame goes on at the top of the next column.
        joined = np.flatnonzero(ends[:-1] == starts[1:])
        edges = np.delete(edges, np.concatenate((2 * joined + 1, 2 * joined + 2)))
    counts = np.diff(edges, prepend=0, append=total)
    if counts[-1] == 0:
        counts = counts[:-1]  # the mask's last pixel is the frame's last: no blank run after it
    return _compressed(counts, height, width)


def _decode_compressed(text, height, width, value, box_of=None):
    """A compressed COCO RLE string as a new uint8 array, its pixels set to value.

    Only the box the runs fall in is built and written; the rest of the new array is never touched,
    so the system does not even give it memory. A mask too large for that to pay, or one with a run
    going on from one column into the next, is decoded by pycocotools as a whole.

    box_of, a dict, is given the box under id(the returned array) when the mask was built that way.
    """
    counts = rle_counts(text)
    if (counts < 0).any():
        raise ValueError('Negative run length in COCO RLE counts')
    edges = np.cumsum(counts)  # where each run ends, counting down the columns one after another
    if edges.size and edges[-1] != height * width:
        raise ValueError('COCO RLE counts do not add up to the image size')
    starts, ends = edges[0:-1:2], edges[1::2]  # the runs of mask pixels
    filled = ends > starts
    starts, ends = starts[filled], ends[filled]
    if not starts.size:
        return np.zeros((height, width), dtype=np.uint8)
    start_column, last_column = starts // height, (ends - 1) // height
    left, right = int(start_column[0]), int(last_column[-1]) + 1
    start_row, end_row = starts % height, (ends - 1) % height + 1
    top, bottom = int(start_row.min()), int(end_row.max())
    box_width, box_height = right - left, bottom - top
    if box_width * box_height > BOX_PIXELS_FOR_NUMPY or not np.array_equal(start_column, last_column):
        decoded = mask_utils.decode({'size': [height, width], 'counts': text.encode('ascii')})
        return np.multiply(decoded, np.uint8(value))
    # +1 where a run starts and -1 where it ends, column after column of the box; summed, that is
    # the mask. Two runs that touch cancel where they meet, which is why these are added, not set.
    change = np.zeros(box_width * box_height + 1, dtype=np.int8)
    np.add.at(change, (start_column - left) * box_height + start_row - top, 1)
    np.add.at(change, (last_column - left) * box_height + end_row - top, -1)
    columns = np.cumsum(change[:-1], dtype=np.int8).view(np.uint8).reshape(box_width, box_height)
    mask = np.zeros((height, width), dtype=np.uint8)
    np.multiply(columns.T, np.uint8(value), out=mask[top:bottom, left:right])
    if box_of is not None:
        box_of[id(mask)] = (left, top, box_width, box_height)
    return mask


def segmentation_rle(segmentation, height, width):
    """Polygons or compressed/uncompressed COCO RLE as one compressed RLE, ready for pycocotools. None if empty."""
    if isinstance(segmentation, dict):
        if list(segmentation.get('size', [])) != [height, width]:
            raise ValueError('COCO mask dimensions do not match the source image')
        rle = dict(segmentation)
        if isinstance(rle['counts'], list):
            rle = mask_utils.frPyObjects(rle, height, width)
        elif isinstance(rle['counts'], str):
            rle['counts'] = rle['counts'].encode('ascii')
    elif isinstance(segmentation, list):
        polygons = [p for p in segmentation if len(p) >= 6 and len(p) % 2 == 0]
        if not polygons:
            return None
        rle = mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))
    else:
        raise ValueError('Expected COCO polygons or RLE segmentation')
    return rle


def decode_segmentation_255(segmentation, height, width, box_of=None):
    """decode_segmentation(...) * 255, as a new array.

    A compressed RLE, which is how the annotator stores masks, is decoded inside the box around
    the mask (see _decode_compressed). box_of, a dict, is then given that box, (x, y, width,
    height), under id(the returned array): whoever uses the mask next, before anything can have
    changed it, need not scan the frame to find where it is.
    """
    if isinstance(segmentation, dict) and isinstance(segmentation.get('counts'), str):
        if list(segmentation.get('size', [])) != [height, width]:
            raise ValueError('COCO mask dimensions do not match the source image')
        return _decode_compressed(segmentation['counts'], height, width, 255, box_of)
    rle = segmentation_rle(segmentation, height, width)
    if rle is None:
        return np.zeros((height, width), dtype=np.uint8)
    decoded = mask_utils.decode(rle)  # uint8, 0 or 1: an RLE alternates runs of the two
    return np.multiply(decoded, 255)


def decode_segmentation(segmentation, height, width):
    """Decode polygons or compressed/uncompressed COCO RLE to one binary mask."""
    rle = segmentation_rle(segmentation, height, width)
    if rle is None:
        return np.zeros((height, width), dtype=np.uint8)
    return (mask_utils.decode(rle) > 0).astype(np.uint8)
