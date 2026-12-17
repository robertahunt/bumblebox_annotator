# ArUco Tag Size Measurement

Open **Model > Batch Video Inference with Tracking**, choose a specific ArUco
dictionary, then click **Measure tag bounds...** next to the perimeter sweeps.
With one video selected, that video opens directly. For a folder or multiple
videos, choose a representative video in the file picker.

1. Select **Smallest tag** and click its four outer black-border corners in
   clockwise or counterclockwise order. Do not measure its internal grid or the
   surrounding white margin.
2. Select **Largest tag** and repeat. The two measurements may use different
   frames in the same video. The frame number shown in the dialog is one-based.
3. Scroll to zoom; right-drag or middle-drag to pan. Drag a corner to adjust it.
   The back-arrow beside the measurement selectors removes the last corner;
   the trash button clears that measurement. The top arrows navigate frames.
4. Check the perimeter rates and the margin, then click **Apply to batch**.
   Cancel leaves the batch configuration unchanged.

The perimeter is the sum of the four sides in original image pixels, divided
by the longest original frame dimension. Zoom does not affect the measurement.
With the default 10% margin:

```text
minMarkerPerimeterRate = smallest measured rate * 0.90
maxMarkerPerimeterRate = largest measured rate * 1.10
```

Crossed/degenerate quadrilaterals and reversed smallest/largest measurements
cannot be applied. The margin can be adjusted before applying.

Applying replaces the minimum and maximum perimeter sweep fields and enables
parameter-bank optimization. It does not change the other sweep fields, start
inference, or modify the source video. The bounds use the existing batch config
and settings persistence when the batch is started.

**Scope:** these are batch-wide bounds, not automatic per-video calibration.
Use separate batches or remeasure when the imaging setup or relative tag size
changes. OpenCV candidate filtering and the optimizer's decoded-marker size
check now use the same longest-dimension normalization as the measurement tool.
Tag allowlists and exclusions remain separate settings.

## Measuring the largest tag automatically

**Measure tag size from the tuning frames** (CLI `--aruco-auto-tag-size`) sets
the maximum perimeter for each tuning run instead of using **Sweep max
perimeter**. Before the sweep, tags are found on the tuning frames with no
upper size limit, using the sweep's smallest, middle and largest threshold
window. The largest tag sets the maximum, with the same 10% margin as above.
Sizes more than 1.5 times the median are ignored as likely misreads. If
fewer than 10 tags are found, **Sweep max perimeter** is used. The minimum
perimeter is not changed. Applying measured bounds from the dialog turns the
automatic size off.

Tag size differs between setups. In the 2021 recordings, colony 12's tags
measure about 56 px a side and reach 68 px on 4056 px frames, while colony
30's are about 47 px. The default maximum (0.052808, 53.5 px for an unrotated
tag) missed about a third of colony 12's tags.

The tuning run's `optimization_summary.json` records the sizes found
(`tag_size`): tags measured, median and largest side in pixels, and the
maximum used.

## Tuning frames and tuning once per folder

Tuning reads twice as many frames as **Sample frames/video**, spread through
the video, and leaves out those whose mean brightness is more than 3% from the
video's median, such as while the camera's exposure settles at the start of a
recording (2021 recordings take up to about 23 frames). The rest are thinned
evenly. Videos that don't report their frame count, such as raw MJPEG, are
counted first, so sampling still spreads through the whole video.

**Tune once for: Each folder** (CLI `--aruco-tune-per folder`) tunes one bank
per folder of videos in the batch and uses it for every video in that folder.
Its tuning frames are spread across the folder's videos, taken in name order
(recording order for time-stamped names): with 12 sample frames, one frame each
from 12 videos spread through the folder. With one folder per colony-day, as
in the 2021 recordings, this tunes once per colony-day. Videos with different
tag allow or exclude lists are tuned separately. The summary is written to
`aruco_optimization/folder_<name>_<hash>/`.

A batch configuration can also carry a bank tuned beforehand, as
`aruco_params_bank` (a list of parameter sets, such as an
`optimization_summary.json`'s `parameter_bank`). Then no tuning runs and every
video uses that bank. The spring 2021 tracking run uses this with one bank per
colony, tuned once on frames spread across the colony's clips. Resume treats a
different bank as a different configuration.

The viewer retains only the current decoded frame. For MJPEG streams without
a usable frame count, next-frame navigation reads sequentially; earlier frames
are reread from the beginning. The frame-number control can revisit frames
already reached without scanning the entire video on open.

## Implementation

- `gui/aruco_measurement_dialog.py`: Qt measurement view and dialog.
- `core/aruco_measurement.py`: image-space geometry and video reader.
- `gui/batch_video_inference_dialog.py`: batch settings integration.

This is independent of the separate BumbleBox checkout. The original Tk tool
is `BumbleBox/bumblebox_v2/gui_app.py::_open_tag_perimeter_measurement_dialog`;
its suggested rates are calculated in `bumblebox_v2/tracking_optimizer.py`.
The annotator retains the 10% tolerance convention but does not copy the
original helper's fixed camera-specific rate caps.

Run synthetic checks with the annotator environment:

```bash
python scripts/test_aruco_measurement.py
```
