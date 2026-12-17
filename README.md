# Bumblebox Annotator

A GUI-based annotation tool for video instance segmentation with human-in-the-loop training.

Written using Claude Sonnet 4.5

## Features

- **Video Processing**: Convert videos to frames for annotation
- **SAM2 Integration**: Interactive prompting for instance segmentation
- **Mask Editing**: Brush tools for refining segmentation masks
- **Zoom & Pan**: Navigate large images easily
- **Human-in-the-Loop Training**: Iteratively train instance segmentation models
- **Model Support**: YOLO, Mask2Former, and other instance segmentation architectures

## Installation

Follow the [new-computer setup guide](docs/setup.md) for the pinned Linux/NVIDIA
environment, CPU-only alternative, a partly tested Apple Silicon Mac recipe, CUDA
verification, optional SAM2, and project transfer steps. Clone `integration/annotation-batch` to use this integration
version; the upstream default branch is still `master`.

Use a fresh environment and the supplied `constraints-linux-py310.txt`. Install
the matching PyTorch/torchvision pair first, then the constrained requirements.
Do not use the legacy `install.sh` or `install.ps1` for this version: they target
an older CUDA setup and install unpinned SAM2.

## Segmentation Models

[BeeWhere segmentation models!](https://drive.google.com/drive/folders/1EDx2Gp3tX8OQCpdNEyMcNlSrJFp3Y0RC?usp=sharing) contains the `models` folder from the `2026_CV4E` project. Download the checkpoints you need and load them through the app's model controls.

## Usage

On a configured Linux computer, install an application-menu and optional desktop
shortcut once from the checkout you want to run:

```bash
conda activate bee_annotator
python scripts/desktop_launcher.py install --desktop
```

Then open **Bumblebox Annotator** from the applications menu or desktop and select
your profile. Students do not need a terminal, Conda activation, or CUDA to draw
masks. See [desktop launcher setup and troubleshooting](docs/setup.md#desktop-launcher).

The image canvas has a gray, display-only margin on every side. Use **Pan** to
bring bees at the edge of the image toward the center of the screen. Brush and
eraser strokes cannot start in the margin, and image/mask dimensions stay
unchanged. **Fit to Window** (F) recenters and fits the image, not the margin.

The mouse wheel zooms in and out around the point under the cursor. Zooming out goes
on past the fitted size, to half of it, where the whole image is in view wherever you
were working. Point at any other part of the reduced image and scroll to zoom in there.

A **magnifier** in the top-left corner of the canvas shows a close-up of whatever is
under the cursor (image, masks, boxes, keypoints), with a mark at the exact cursor
position. It starts as a 100-pixel frame at three times the main view's zoom, so it
zooms with the view. Change either under **View > Magnifier Size and Zoom** (frames
up to 600 pixels), or turn it off with **View > Show Magnifier** (Ctrl+Shift+M).

Below it, a **zoomed-out view** shows the surroundings of the cursor, so the close-up,
the main view and the wider picture are on screen together. It outlines the part the
main view shows and marks the cursor. It starts as a 200-pixel frame reaching twice
as far across as the main view; **View > Zoomed-Out View Size and Reach** sets the
frame size and how far it reaches, from 1.05 to 2 times the main view or the whole
frame, and **View > Show Zoomed-Out View** (Ctrl+Shift+O) turns it off. Number labels
and keypoint markers are left out of it, because they keep their size on screen and
would cover a small picture.

Both size menus end with **Half the canvas height**, which also says how many pixels
that is for the window as it stands. With both frames set to it they are equal squares
that fill the left side of the canvas, and they resize with the window.

Both remember their settings on that computer and let clicks pass through. They move
to another corner while the cursor is under them, and sit side by side when the canvas
is too short to stack them.

**Play** steps through the frames in view, at up to ten frames a second, and stops
on the last one. Pressing **Play** on the last frame starts again from the first.
While playing, the Instances panel waits; it refreshes when you pause.

Assignments can use **Bees + Hive (nest)** to request both mask types together.
**Mark Finished** checks off both, using the project's saved scope for each:
for example, frame-specific bees and a video-wide hive mask. Automatic review
submission waits for both types on every assigned frame. Update all annotating
computers before using this task; older versions do not recognize it.

For terminal use, the existing entry point remains available:

```bash
python main.py
```

Proposed reusable arena editing, chamber-position review, and image alignment tools are described in the [arena review work-in-progress outline](docs/wip/arena_review/README.md).

New projects show each category's annotation scope and label meaning. **Project > Annotation Policy...** reopens these settings; old projects keep their original scopes and show unconfirmed meanings. See the [annotation-policy status and roadmap](docs/wip/annotation_policy.md) for working features and remaining experimental/planned functionality.

See [video import and frame selection](docs/video_import.md) for full-video or sampled extraction and how unfinished annotations affect training.

**Distinct neighboring bees**, beside **Opacity**, gives nearby bee masks and
boxes contrasting display colors. It is on by default; uncheck it to restore the
original instance colors. The checkbox preference is remembered on this computer.
Colors stay fixed while drawing or hiding instances; the adjacent refresh icon
recalculates contrast after large edits. New frames favor previous colors within
the same video where contrast allows. This affects the annotation canvas only,
not annotation pixels, IDs, training data, or exported video colors.

In Brush or Eraser mode, **Fill to Neighboring Masks** in the right-click menu
uses other masks of the same category to complete an outline. For example, draw
the visible part of a bee up to an overlapping bee's mask, then right-click in
the empty interior and fill. New pixels stop exactly at the neighboring mask;
hidden masks still count, but bounding boxes and other categories do not.
The outline must meet the neighboring mask without a gap. Only the clicked
region is filled, protected areas remain untouched, and the fill is one undo
step. Existing brush overlaps are not trimmed. **Fill Enclosed Area** retains
its original behavior, using only the selected instance's outline.

When editing a hive instance, **Fill to Bee Masks** also lets bee masks complete
the outline. Right-click the empty hive area enclosed by your outline and the
bee masks. Bee pixels are excluded (even for hidden bees), and neither the bee
masks nor existing hive pixels are changed. The fill supports undo/redo and
protected areas. This labels **visible hive**, not hive hidden behind bees:
when your project's policy requires the complete hive, fill those occlusion
gaps separately before marking the annotation finished.

See [importing between projects](docs/project_import.md) to copy selected frames and annotations, including converting frame-specific hive masks into an editable video-wide mask.
Import previews disclose scope/meaning conflicts. **Project > Imported Frame Review...** opens the review queue; correct each affected frame and check **Imported labels reviewed for this frame** before training/export.

Training reads the COCO export, not the annotations. **Export COCO Annotations** in the training dialog, ticked by default, exports first; unticked, training uses the last export, which saves the export's time (about 5 minutes for 2026_CV4E on the lab's Linux computer). Each export keeps a record of what it read (`annotations/coco/export_record.json`): annotation files by content, selected frames, splits, contributor work awaiting acceptance, import reviews, project annotation settings, the class list and the app's export code. With the box unticked, training compares the project with that record in about a second, and if anything differs it lists what the last export is missing and offers **Export Now**, **Train on Last Export** or **Cancel**. An export made before the app kept records, or one that did not finish, has no record, so training says it cannot tell. Frame-level validation says the same before asking whether to export.

Training and export use only the frames selected for a video's split. **Project > Review Bee Training Candidates...** lists training-split frames that have saved bee masks but are not selected: **Complete** adds a frame to training and **Incomplete** leaves it out. The queue is made once and keeps every decision. Each time it is opened, frames that have gained bee masks since then join it as pending, and the **Pending, added later** view shows only those.

In the training dialog, **Image Size** is the model input: every image is scaled so that its longer side equals it. For whole frames the numbered sizes go up to 3584. **Full resolution**, offered for whole-frame mask and box training, uses the longest image side found in the training and validation images, rounded up to a multiple of 32, so no image is reduced. Images with a shorter long side are enlarged to match, and the training log lists the size and each enlargement. It needs the most memory, so choosing it sets **Batch Size** to 1; raise that only after a run at 1 has worked. So far, models trained at batch size 1 have found clearly fewer bees than one trained at 1920 with batch size 10 (see [what the second and third runs on a Mac showed](docs/setup.md#what-the-second-and-third-runs-showed)). Measured on four crowded 4096-pixel frames with an NVIDIA RTX A5000 at batch size 1: about 19 GB of graphics memory at full resolution, against 12 GB at 3072. Preparing a frame for training takes about a second and 1.2 GB of ordinary memory for a frame with 107 bees at 4096; before the preparation was rewritten it took 32 seconds and 5.4 GB at 3072, and was most of each training step. An Apple GPU trains at full precision. The first full-resolution run on one (a Mac Studio with 96 GB, batch size 1) took 4 to 6.6 seconds a step, held 108 GB of graphics memory, which is more than the Mac has, and stopped in its fourth epoch on a fault in PyTorch's Apple GPU support. The app has since been changed for both problems (see [what the first training run on a Mac showed](docs/setup.md#what-the-first-training-run-on-a-mac-showed)), and with those changes a full-resolution run on the Mac used about 60 GB.

Whole-frame mask training starts from the standard pretrained weights (`yolov8s-seg.pt`) unless **Start From** names a trained model: click **Choose Model...** and pick its `best.pt`. The model must be a segmentation model trained for the same annotation type; anything else is refused before the training data is prepared. Training then continues from what that model learned, at the image size chosen in this dialog, which need not be the size it was trained at. The training log names the model, its epoch and its training size. The chosen file is not changed; the run is saved as a new model. For such a run, the bias warm-up starts at the learning rate instead of the usual 0.1, which suits fresh weights but would undo part of a trained model.

While a whole-frame mask or box model trains, the training window charts every value Ultralytics records for each epoch. These are the box, mask, class (confidence) and box-edge losses, for training and for validation, and the validation mAP50, mAP50-95, precision and recall of boxes and masks. It also charts **recall at conf 0.5**: the share of annotated objects found by detections at confidence 0.5 or higher, the cut-off **Run on Current Frame** uses. On the 25 Nov validation frames this was 0.93 for `bee_segmentation_june23` and 0.76 for the November model, close to the 0.93 and 0.78 the app finds. Whole-frame and instance-focused mask training also chart **panoptic quality** (PQ, SQ and RQ) and the objects found, false and missed at the app's settings (confidence 0.5, NMS IoU 0.5, masks at full size, each prediction matched to at most one annotated object at IoU above 0.5), averaged over 2021 colonies; see [panoptic quality and the models a run keeps](docs/setup.md#panoptic-quality-and-the-models-a-run-keeps-december-2026). Whole-frame mask training also counts the objects found, false and missed on validation frames that have boxes only, which mask scores cannot use. A table beside the training log lists each value for the latest epoch, the best so far with its epoch, and the values of the two saved models: `best.pt`, the epoch with the highest Ultralytics fitness (box plus mask mAP50-95), marked on the charts with a dotted line, and `best_pq.pt`, the epoch with the highest PQ, marked with a dash-dot line. The log prints the same values every epoch, says which epoch each best came from, and counts the epochs without improvement against the early-stopping patience. **Early Stopping** in the training dialog chooses what it waits for: by default until neither mAP fitness nor PQ has improved for **Patience** epochs, so neither best is cut short. **Snapshots** (default 5, at most 10) keeps weights-only checkpoints named by epoch, at 20, 40, 60 and 80% of the epochs and the last epoch trained; each is about 48 MB for yolov8s-seg, a third of a full checkpoint (about 146 MB), and loads like any model. The dialog estimates the space a run will take (about 680 MB with the defaults), and the training window shows what the run's checkpoints take as they are saved. `weights/saved_models.json` records the epoch and scores of every kept file; at the end, the training log and `model_comparison.csv` in the run folder list them side by side, with PQ for each colony. When `best_pq.pt` comes from a different epoch than `best.pt`, the question after training offers **Load best.pt** (the default) or **Load best_pq.pt**. A validation class loss well above the training class loss means the model is less sure of new frames than of the frames it trains on. At their saved epochs it was 1.1 times the training value for the June model, and 2.4 to 4.6 times for the three batch-size-1 runs described in [what the second and third runs on a Mac showed](docs/setup.md#what-the-second-and-third-runs-showed).

See [ArUco tag size measurement](docs/aruco_tag_measurement.md) to measure minimum and maximum tag sizes before batch optimization, or to have each tuning run measure the largest tag itself. The same page covers which frames tuning uses and tuning once per folder (for example once per colony-day) instead of once per video. Tuning takes about the same time whatever the video's length (45–90 s on a 32-thread Linux computer), so for short recordings it is a large share: for the 2021 ones of 75 frames it added 30–75% to each video's time.

Batch ArUco **Detection workers** runs the parameter bank concurrently within each
frame (default ceiling: 8). In `batch_video_inference_cli.py`, use
`--aruco-detection-workers 8`, or `1` for serial execution. This is separate from
**Optimization workers** / `--aruco-workers`, which controls the initial sweep.
The actual concurrency is limited by the bank size, available CPUs, and OpenCV's
existing thread count, and is printed in the run log. More workers can use more
RAM. All parameter sets and their merge order are preserved; changing this option
does not invalidate completed results for resume. Stop finishes the current
frame, then cleans up the workers. OpenCV's global threading and training settings
are not changed; interactive annotation detection remains serial.

Batch inference looks for tags only around each detected bee, since only a tag
centred in a bee's box can be assigned to it. Each parameter set searches the box
plus a margin, keeps the tags centred in the box, and refines their corners on the
full frame. Only the "daily" optimization profile caps tag size. With another
profile, or without optimization, tags can be any size, and the whole frame is
searched as before. `--aruco-full-frame` searches the whole frame anyway.

**Crop margin around bees** in the batch dialog (`--aruco-crop-margin`) sets that
margin. **Tag size**, the default, leaves room for the largest allowed tag centred
anywhere in the box. Pixels near the crop's edge are then thresholded with OpenCV's
repeated edge pixels, and candidates just outside the crop are not seen. On 684
frames of the spring 2021 recordings (22 colonies, each with its own bank), it read
10,603 of the 10,607 tags the exact margin read, all with the same IDs, and added
none; tag search took 0.92 s a frame instead of 2.48 s. It lost 4 faint tags. In one
of those, a false tag appeared in the same bee's box, so the bee was left without a
read. Corners moved on 2 tags: one by 0.26 px, and two corners of the other by 1.8
and 3.2 px (its centre by 0.87 px). On 60 Raspberry Pi frames all 164 reads were
identical (0.07 s a frame instead of 0.12 s).

**Exact** also leaves room for the candidates a tag can be grouped with and half the
widest threshold window (75 px for a 151 px window), which gives the same tags and
corners as searching the whole frame: on 112 frames of a Raspberry Pi recording
there were no differences, and on 264 frames of 2021 recordings the 3,788 reads
matched exactly. OpenCV's decoding of a borderline candidate can depend on where a
crop starts, though, so very rarely a read differs slightly (one corner by 0.2 px in
a later check). On crowded frames exact crops add up to more than the frame, so the
search falls back to the whole frame. Exact and whole-frame runs resume each other
and runs from before these options; a run started with the tag margin resumes only
with the tag margin.

See [batch hive masks and exports](docs/hive_exports.md) for the difference between video overlays, per-video summaries, and temporal hive priors.

For CLI batch inference, `--fps-override 4.3` uses a measured acquisition rate
instead of container metadata for frame timing and annotated playback. It does not
resample video or change the 1-based CSV frame numbers. Without this option the
container rate is used. Choose a fresh output folder when changing timing;
resume treats a changed override as an analysis configuration change.
`bee_velocity.csv` remains in pixels/frame: multiply by FPS and `--pixel-size-mm`
to convert to mm/second.

See [nectar source segmentation](docs/nectar_segmentation.md) to annotate nectar sources, train a nectar-only model, and run it on the current frame.

See [contributors and optional project sync](docs/project_sync.md) for session attribution,
external-folder setup, deduplicated versioned backups, previewed changed-file
updates, local rollback history, and collaboration safeguards.

For smaller contributor laptops, [Assigned Work](docs/assigned_work.md) lets a
coordinator assign videos, download only selected frame images, and publish
annotation changes without copying the whole project. On the coordinator's computer, uploaded work is
[taken in automatically](docs/assigned_work.md#automatic-intake), never over local changes, and stays out of
export and training until accepted.

Contributor identities can be [shared between computers](docs/shared_profiles.md)
through an optional shared-folder profile directory, without exchanging files manually.

See [Project Home and workspaces](docs/workspaces.md) for the streamlined startup,
annotation/review/training views, local autosave, and shared-project update status.

## Project Structure

```
bee_annotator/
├── main.py                 # Application entry point
├── gui/
│   ├── main_window.py     # Main application window
│   ├── canvas.py          # Image canvas with zoom/pan
│   ├── toolbar.py         # Tool buttons and controls
│   └── dialogs.py         # Various dialog windows
├── core/
│   ├── video_processor.py # Video to frames conversion
│   ├── sam2_integrator.py # SAM2 model integration
│   ├── mask_editor.py     # Mask editing operations
│   └── annotation.py      # Annotation data structures
├── training/
│   ├── trainer.py         # Human-in-the-loop training
│   ├── models.py          # Model definitions
│   └── dataset.py         # Dataset preparation
└── utils/
    ├── io.py              # File I/O operations
    └── visualization.py   # Visualization utilities
```

## Experimental Brood Workflow

See [Brood Segmentation](docs/brood_segmentation.md) for visible-only brood labels,
ten-class training (including queen brood), a Not Clear label for brood whose stage
cannot be made out (annotation only, greyed out in brood training), brood stored
per video wherever hive is, and optional experimental history-informed batch maps.

## Nest Maps (Circles and Polygons)

**File > Nest Map Labeler (circles and polygons)...** draws and edits the LabelMe nest
maps of BumbleBox composite nest images, in place of the legacy LabelNests tool: circles
for brood and pots, polygons for egg patches, points for eggs. The maps are edited in
nest map projects, which hold copies so the originals stay as they were. Open one with
**File > Open Project...** like any project; the 2021 data is `2021_vosnesenskii`. See
[Nest Map Labeler](docs/nest_maps.md).

**View > Show Brood Map** (Ctrl+Shift+N) outlines the brood map of a recording's colony-day
over its frames in the main annotator, so a hive mask can be drawn against the brood and
pots it should cover. See
[the brood map in the main annotator](docs/nest_maps.md#the-brood-map-in-the-main-annotator).

## License

MIT
