# Depth Channel

A whole-frame segmentation model can take each frame's depth map as a fourth input channel, next to colour. The aim is to test whether depth helps the bee model find and outline bees. A motion channel may follow once depth works.

## The depth maps

Depth comes from Depth Anything 3 Mono-Large (`depth-anything/DA3MONO-LARGE`, Apache 2.0). It ran with `process_res=1008` and `upper_bound_resize` on every frame of a project. The model ran in its own conda environment (`da3`); the app does not run it.

Why these settings were chosen (checked 2026-12-06 on annotated frames):
- The check scored how well depth separates each bee from what is just around it.
- Mono-Large at 1008 beat 504, 1512, 2016 and 2520, and also beat Nested Giant-Large at every size.
- Full frame size (about 4000 px) loses nearly all detail.

For 2026_CV4E the run took 1.35 hours on the RTX A5000 for 29,481 frames and wrote 30 GB to `/home/august/bee_depth/2026_CV4E/da3_mono_large_1008/`. That folder is outside Dropbox and the project on purpose. Project sync does not copy it.

Folder format:
- `<video>/frame_NNNNNN.png`: one 16-bit greyscale map per frame, at the depth model's size (long side 1008, each side a multiple of 14). Larger values mean farther from the camera.
- `manifest.csv`: one row per frame. Depth = `lo + png / 65535 * (hi - lo)`. This is relative depth, so its scale differs from frame to frame.
- `run_info.json`: the model, weights snapshot, code commit and settings. The app takes a folder as a depth folder only if this file is there.
- `unusable_videos.txt` (optional): videos whose depth is useless, one per line, with `#` starting a note. For 2026_CV4E it lists 6 out-of-focus bumblebox-19 videos from 2026-02-22 17:40 to 2026-02-23 11:50, whose depth is a smooth blob.
- `compute_depth.py`: the script that made the folder. It is resumable and skips frames already in the manifest. `README.md` describes the run.

## What the model sees

`training/depth_channel.py` turns a depth map into the fourth channel the same way for training and for prediction:
- Scaling: per frame, the 1st to 99th percentile of depth is stretched to 0–255, with near = 255. Then it is resized with linear interpolation to the size of the image it goes with.
- Channel order: R, G, B, depth.
- Flat depth, 114 (the grey Ultralytics pads images with), is used in four cases:
  - letterbox padding;
  - borders that rotation and shifting bring in;
  - frames with no depth file;
  - frames from videos listed in `unusable_videos.txt`.

Training augmentation is the same as for colour models, with two differences:
- Colour (HSV) changes apply to R, G and B only.
- Blur applies to all four channels.

## Training a depth model

In the training window, Depth Channel sits under Start From:
1. Tick Add depth.
2. Choose the depth folder. The app remembers it in the setting `training/depth_root`.

Training then does the following:
- `dataset.yaml` gets `channels: 4`, `depth_root` and `depth_format`. Ultralytics builds a 4-channel model from this, and the training dataset and validator read depth from the folder, by each frame's video and frame name. Nothing is copied into `yolo_format/`.
- The training window reports how many training and validation frames have depth. If none do, training stops.
- Starting from a colour-only model, Ultralytics copies its colour filters into the first three input channels. The depth input is set to zero weight, so the new model first gives exactly the results of the model it started from, then learns what depth is worth.
- The training config's `depth_start` can change that start (it is not in the training window yet; `dataset.yaml` records it):
  - `zero` (default): as above.
  - `colour_mean`: each depth filter starts as the mean of that filter's colour weights, as if depth were a grey image. The model responds to depth from the first step, and training decides how much of that to keep.
- Starting from a depth model with Add depth off is refused.
- Every checkpoint records the depth input under `bumblebox_depth`: format, channel order, scaling, flat value and folder.

Training recovery (`scripts/recover_segmentation_training.py`) reuses the existing `dataset.yaml`, so a depth run recovers as a depth run.

### Comparing with and without depth

To see what depth adds, train twice with identical settings: Start From, image size, batch size, learning rate, epochs and patience. The two runs differ only in Add depth. Then compare them in the training window on:
- bees found at confidence 0.5;
- full-size mask scores;
- panoptic quality, overall and per colony.

Avoid batch size 1. The depth channel adds almost no GPU memory.

First test on 2026_CV4E (2026-12-07):
- Setup: both runs Start From June, 1920, batch 6, 50 epochs, on the RTX A5000. The depth input started at zero. Folder: `/home/august/bee_depth/2026_CV4E/depth_experiment/`.
- Result: a tie. Best PQ was 0.847 for both. The depth model's depth weights stayed at about 2.6% of the size of its colour weights. Blanking its depth at prediction hardly changed what it found.
- So this test showed the model ignored depth, not that depth is useless. The next test starts depth with `colour_mean`.

Second test (same evening, same settings, depth starting from `colour_mean`):
- The model kept depth weights at about 69% of the size of its colour weights, so it did use depth. It was slightly worse than the colour-only run:
  - best PQ 0.843 at epoch 32, against 0.847;
  - mean PQ over the last 10 epochs 0.838, against 0.843. The colour run was ahead in all 10 of them.
- Blanking its depth at prediction changed detections on 10 of the 32 validation frames that have depth. Overall it made no difference: real depth was better on 14 frames and worse on 17.
- Conclusion: these depth maps (Mono-Large at 1008) add nothing the bee model can use beyond colour, at least when fine-tuning from June. Each setting was run once, and there are 40 validation frames.

## Where depth models work so far

- **Training and validation:** yes.
- **Run on Current Frame:** yes.
  - It reads the frame, finds its depth (the folder last chosen for training, else the folder recorded in the checkpoint), and predicts on an R, G, B, depth array.
  - A frame without usable depth is predicted with flat depth, and the message after prediction says so.
- **Everything else refuses a depth model with a message:**
  - Propagate Through Video and Process Entire Video;
  - batch video and batch image inference;
  - tracking visualisation;
  - tracking and frame-level validation;
  - the bbox and crop-refinement models.

  `core.gpu.place_model` refuses 4-channel models unless the caller passes `allow_depth=True`, which only the coarse YOLO toolbar does.

## Another computer

Training elsewhere needs the depth maps there too:
- For training, only the frames in the COCO exports are read, roughly the annotated frames: about 1,900 files and 2 GB for 2026_CV4E.
- Copy them with the same `<video>/frame_NNNNNN.png` layout, together with `run_info.json` and `unusable_videos.txt`.
- Then choose that folder under Depth Channel.
- Run on Current Frame on other frames needs their depth maps as well.

Videos imported after the depth run have no depth until `compute_depth.py` runs again. It does only the frames that are missing.
