"""Mask overlap at each frame's own size, for scoring masks during validation.

Ultralytics' validator compares masks on the grid of the model's mask prototypes, a quarter of the network
input. For a 1920-pixel run on 4056 x 3040 frames that is 488 x 368 cells, each about 8 frame pixels across.
A predicted outline that sits a few pixels inside or outside the annotated one covers the same cells, so the
validator's mask scores cannot tell a tight mask from a loose one, and a model can gain there while its masks
get worse at full size.

Here every predicted mask is drawn the way Run on Current Frame draws it: the prototypes combined with the
detection's coefficients, sampled bilinearly at each frame pixel inside the detection's box, and kept where
the result is above zero (probability 0.5). It is then compared with the annotated mask at the frame's size.
Only the pixels inside each box are computed, so a frame with 300 detections costs a few small arrays rather
than 300 full frames.

On an NVIDIA card this runs on the card; anywhere else it runs on the CPU (see scoring_device).
"""

import json

import numpy as np
import torch
from scipy import ndimage

# Frame pixels handled at once while drawing predicted masks; bounds the memory a chunk of detections uses.
PIXEL_BUDGET = 4_000_000


def scoring_device(device):
    """Where to draw and compare the masks: on an NVIDIA card if the model is on one, otherwise on the CPU.

    The arrays here change shape with every frame and every group of detections. PyTorch on an Apple GPU keeps
    memory for each new shape it meets, outside its own count ("other allocations" in its out-of-memory error),
    and on a 96 GB Mac a 1920 training run that had used 60-65 GB ran out of memory once this scoring ran on the
    Apple GPU. The CPU keeps no such memory, and the shapes cost nothing extra on an NVIDIA card.
    """
    device = torch.device(device)
    return device if device.type == 'cuda' else torch.device('cpu')


class FrameMasks:
    """One frame's annotated masks at the frame's size, read once from its label file.

    `instances[i]` is (layer, top, left, mask) for the label file's instance i, or None for an empty mask.
    Instances in the same layer share no pixel, so each layer can be drawn as one label image.
    `video` is the frame's video name when the label file records it, else None.
    """

    def __init__(self, shape, instances, video=None):
        self.shape = tuple(int(v) for v in shape)
        self.instances = instances
        self.video = video

    @classmethod
    def read(cls, sidecar):
        from training.raster_masks import RasterMaskDataset

        with open(sidecar) as stream:
            record = json.load(stream)
        layers, counts, places = RasterMaskDataset._instance_layers(record)
        extents = [ndimage.find_objects(layer, max_label=count) for layer, count in zip(layers, counts)]
        instances = []
        for place in places:
            if place is None:
                instances.append(None)
                continue
            layer, label = place
            rows, cols = extents[layer][label - 1]
            mask = layers[layer][rows, cols] == label
            instances.append((layer, rows.start, cols.start, torch.from_numpy(np.ascontiguousarray(mask))))
        return cls(record['shape'], instances, record.get('video'))

    def targets(self, indices, device):
        """Label images of the chosen instances (target t drawn as t + 1) and each one's area, on `device`."""
        chosen = [self.instances[int(i)] for i in indices]
        if any(item is None for item in chosen):
            raise ValueError('A validation target has no mask in its label file')
        height, width = self.shape
        layer_count = 1 + max((item[0] for item in chosen), default=0)
        layers = torch.zeros((layer_count, height, width), dtype=torch.int32, device=device)
        areas = torch.zeros(len(chosen), dtype=torch.float32, device=device)
        for number, (layer, top, left, mask) in enumerate(chosen, start=1):
            mask = mask.to(device)
            region = layers[layer, top:top + mask.shape[0], left:left + mask.shape[1]]
            region[mask] = number
            areas[number - 1] = mask.sum()
        return layers, areas


def _sampling(positions, gain, pad, stride, cells):
    """Where frame pixels `positions` fall on the prototype grid: lower cell, upper cell and weight.

    A frame pixel's centre maps to network-input coordinate (p + 0.5) * gain + pad; the prototype cell k covers
    input pixels [stride * k, stride * (k + 1)). Bilinear sampling as torch's interpolate (align_corners=False).
    """
    where = (((positions.to(torch.float32) + 0.5) * gain + pad) / stride - 0.5).clamp(0, cells - 1)
    lower = where.floor().to(torch.long)
    return lower, (lower + 1).clamp(max=cells - 1), where - lower


def mask_iou_at_frame_size(proto, coefficients, boxes, layers, target_areas, ratio_pad, input_shape,
                           pixel_budget=PIXEL_BUDGET):
    """Overlap (IoU) of every annotated mask with every predicted mask, at the frame's size.

    proto: (c, ph, pw) mask prototypes for the network input; coefficients: (n, c), one row per detection;
    boxes: (n, 4) detection boxes as x1, y1, x2, y2 in network-input pixels; layers and target_areas: from
    FrameMasks.targets; ratio_pad: ((gain_h, gain_w), (left, top)) from frame to network input, as the
    validation batch gives it; input_shape: (height, width) of the network input.

    Returns an (m targets, n detections) tensor, the layout Ultralytics' match_predictions expects.
    """
    device = proto.device
    count, targets = coefficients.shape[0], target_areas.shape[0]
    if not count or not targets:
        return torch.zeros((targets, count), dtype=torch.float32, device=device)
    (gain_h, gain_w), (left, top) = ratio_pad
    gain_h, gain_w, left, top = float(gain_h), float(gain_w), float(left), float(top)
    channels, cells_h, cells_w = proto.shape
    stride_h, stride_w = input_shape[0] / cells_h, input_shape[1] / cells_w
    _, height, width = layers.shape
    flat_layers = layers.view(layers.shape[0], -1)
    proto = proto.to(torch.float32)
    coefficients = coefficients.to(torch.float32)

    # Each box on the frame. Pixel column j is inside when x1 <= j < x2, as Ultralytics' crop_mask decides.
    boxes = boxes.to(torch.float32)
    x1 = ((boxes[:, 0] - left) / gain_w).clamp(0, width).ceil().to(torch.long)
    x2 = ((boxes[:, 2] - left) / gain_w).clamp(0, width).ceil().to(torch.long)
    y1 = ((boxes[:, 1] - top) / gain_h).clamp(0, height).ceil().to(torch.long)
    y2 = ((boxes[:, 3] - top) / gain_h).clamp(0, height).ceil().to(torch.long)
    box_w, box_h = (x2 - x1).clamp(min=0), (y2 - y1).clamp(min=0)

    overlap = torch.zeros((count, targets + 1), dtype=torch.float32, device=device)
    predicted_area = torch.zeros(count, dtype=torch.float32, device=device)
    for chunk in _chunks(box_w.tolist(), box_h.tolist(), pixel_budget):
        chunk = torch.tensor(chunk, dtype=torch.long, device=device)
        span_h, span_w = int(box_h[chunk].max()), int(box_w[chunk].max())
        if not span_h or not span_w:
            continue
        steps_h = torch.arange(span_h, device=device)
        steps_w = torch.arange(span_w, device=device)
        rows = (y1[chunk, None] + steps_h).clamp(max=height - 1)  # (k, span_h)
        cols = (x1[chunk, None] + steps_w).clamp(max=width - 1)   # (k, span_w)
        row_lo, row_hi, row_w = _sampling(rows, gain_h, top, stride_h, cells_h)
        col_lo, col_hi, col_w = _sampling(cols, gain_w, left, stride_w, cells_w)

        # Combine the prototypes only over the cells each box touches.
        first_row, first_col = row_lo[:, :1], col_lo[:, :1]
        cells_down = int((row_hi - first_row).max()) + 1
        cells_across = int((col_hi - first_col).max()) + 1
        window_rows = (first_row + torch.arange(cells_down, device=device)).clamp(max=cells_h - 1)
        window_cols = (first_col + torch.arange(cells_across, device=device)).clamp(max=cells_w - 1)
        window = proto[:, window_rows[:, :, None], window_cols[:, None, :]]          # (c, k, down, across)
        logits = torch.einsum('kc,ckda->kda', coefficients[chunk], window)          # (k, down, across)

        # Bilinear: first down the rows, then across the columns.
        upper = (row_lo - first_row)[:, :, None].expand(-1, -1, cells_across)
        lower = (row_hi - first_row)[:, :, None].expand(-1, -1, cells_across)
        by_row = logits.gather(1, upper) * (1 - row_w)[:, :, None] + logits.gather(1, lower) * row_w[:, :, None]
        left_cell = (col_lo - first_col)[:, None, :].expand(-1, span_h, -1)
        right_cell = (col_hi - first_col)[:, None, :].expand(-1, span_h, -1)
        values = (by_row.gather(2, left_cell) * (1 - col_w)[:, None, :]
                  + by_row.gather(2, right_cell) * col_w[:, None, :])                # (k, span_h, span_w)
        inside = ((steps_h[None, :] < box_h[chunk, None])[:, :, None]
                  & (steps_w[None, :] < box_w[chunk, None])[:, None, :])
        predicted = (values > 0) & inside
        predicted_area[chunk] = predicted.sum(dim=(1, 2)).to(torch.float32)

        # Count each predicted mask's pixels on each annotated mask.
        pixels = (rows[:, :, None] * width + cols[:, None, :])[predicted]
        owner = torch.arange(chunk.numel(), device=device)[:, None, None].expand_as(predicted)[predicted]
        counts = torch.zeros((chunk.numel(), targets + 1), dtype=torch.float32, device=device)
        for flat in flat_layers:
            index = owner * (targets + 1) + flat[pixels].to(torch.long)
            counts.view(-1).scatter_add_(0, index, torch.ones_like(index, dtype=torch.float32))
        overlap[chunk] += counts
    overlap = overlap[:, 1:]
    union = predicted_area[:, None] + target_areas[None, :] - overlap
    iou = torch.where(union > 0, overlap / union.clamp(min=1), torch.zeros_like(union))
    return iou.T.contiguous()


def _chunks(widths, heights, budget):
    """Detection numbers in groups whose padded boxes stay within `budget` pixels, similar sizes together."""
    order = sorted(range(len(widths)), key=lambda i: widths[i] * heights[i])
    chunk, span_h, span_w = [], 0, 0
    for index in order:
        new_h, new_w = max(span_h, heights[index]), max(span_w, widths[index])
        if chunk and (len(chunk) + 1) * new_h * new_w > budget:
            yield chunk
            chunk, new_h, new_w = [], heights[index], widths[index]
        chunk.append(index)
        span_h, span_w = new_h, new_w
    if chunk:
        yield chunk
