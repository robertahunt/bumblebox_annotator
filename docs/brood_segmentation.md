# Experimental Brood Segmentation

Labels describe **visible brood-cell surfaces by appearance**. They do not claim
to observe closed-cell contents, establish biological age, or identify successive
cohorts. Temporal maps are derived outputs, never manual training annotations.

## Labeling

Use **New Instance** (toolbar or canvas context menu), then **Brood** or
**Queen brood**, and choose a stage. The editor switches to Brush and enables
that category. Adjacent **Brood** and **Queen brood** visibility menus contain
the five ordinary stages plus **Not Clear**, and the five queen stages. Each menu has an adjacent
group checkbox: checked means all subclasses are enabled, unchecked means none,
and a partial check means only some are enabled. Changing one menu item updates
the group checkbox immediately. Clicking an unchecked or partial checkbox enables
all subclasses; clicking a checked one disables all. The two groups are independent.
These are select-all controls, not separate visibility overrides or saved subsets.
Sidebar instance switches and the global mask/box toggles still apply, and group
switches do not reset them. Brush, eraser, fill, undo, category changes, and counts
include these new instances.

| Category | Appearance estimate | Stable machine name |
| --- | --- | --- |
| Early brood: eggs | Eggs | `brood_early` |
| Uncertain: eggs to larvae | Late eggs to early larvae | `brood_early_middle` |
| Middle brood: larvae | Larvae | `brood_middle` |
| Uncertain: larvae to pupae | Late larvae to early pupae | `brood_middle_late` |
| Late brood: pupae | Pupae | `brood_late` |
| Brood: Not Clear | Visible brood whose stage cannot be made out (annotation only) | `brood_unclear` |
| Queen brood: eggs | Visually identified queen brood, egg stage | `queen_brood_early` |
| Queen brood uncertain: eggs to larvae | Queen brood, late eggs to early larvae | `queen_brood_early_middle` |
| Queen brood: larvae | Visually identified queen brood, larval stage | `queen_brood_middle` |
| Queen brood uncertain: larvae to pupae | Queen brood, late larvae to early pupae | `queen_brood_middle_late` |
| Queen brood: pupae | Visually identified queen brood, pupal stage | `queen_brood_late` |

Only choose queen brood once the cell's appearance supports that distinction.
Queen brood has the same five stages as ordinary brood. The original labels do not imply
confirmed worker caste. When a previously labeled larval cell becomes visibly
queen brood, use **Change Category > Queen brood** on that frame's instance;
this preserves its ID and pixels rather than adding an overlapping duplicate.
Earlier frames are not automatically relabeled, and this is not cohort tracking
or a claim of biologically confirmed caste.

### Not Clear brood

Choose **Brood > Brood: Not Clear** for visible brood whose stage you cannot make
out, rather than guessing a stage. It is different from the two **Uncertain**
labels, which say the brood is between two named stages, and from the
**unresolved stage** in batch brood maps, which the history computes and no one
annotates. Not Clear does not say whether the brood is queen brood.

Not Clear is an annotation label only. It is saved, counted, reviewed and
exported to COCO as its own category (`brood_unclear`, COCO id 16, appended
after every existing category), and it belongs to the assigned **Brood (all
stages)** task. The brood model never learns it: see Training below. Where brood
is shared across the video (below), Not Clear means the stage cannot be told in
any frame of that video.

### Brood follows the hive scope

Brood is stored the same way as hive, since brood does not change within a video:

- **Shared across video** (projects whose hive is shared, including older
  projects without a hive scope setting): each brood label is saved once for
  the whole video and shown on every frame, like the hive mask. Label each
  brood cell once, using clear views from the video. Under the usual **Full
  object extent** meaning, a cell a bee covers in some frames is still brood.
- **Per frame** (projects created with **Per frame (visible nest)**): brood is
  labelled on each frame, visible pixels only; exclude bee-covered or otherwise
  hidden surfaces. After copying a mask to another training frame, review that
  frame and remove pixels that are now hidden. Copying is not temporal
  reconstruction.

Brood labels saved per frame by an earlier version, in a project where brood is
now shared, keep showing on their frame. The next save of that frame stores them
once for the video, and from then on every frame of the video shows them. Brood
scope cannot be switched separately from hive in **Annotation Policy**; a policy
saved while brood was always per frame keeps its confirmed meaning. Every
computer that edits the project must run this version before anyone saves
shared brood: an older version re-saving a video's shared masks would drop it.

- Hive and brood masks can overlap independently, with different instance IDs.
- One brood surface should have one brood label. Training rejects overlapping
  different brood labels, including queen versus ordinary brood and Not Clear
  versus a stage, but permits overlap with hive annotations.
- Existing category IDs are unchanged; the new categories are appended.

## Training

1. Select training and validation frames, preferably from independent videos.
2. Review **all brood stages, including queen brood**, in each selected frame,
   or once per training video where brood is shared across the video. Exclude
   unfinished frames or videos; unlabeled brood otherwise becomes training
   background. Shared brood goes into every exported frame of its video,
   unchanged, like a shared hive mask.
3. Open **Train YOLO Model**, select **Brood (10 appearance classes)**, confirm the
   review checkbox, and leave **Export COCO Annotations** enabled.
4. Train a separate brood checkpoint alongside the existing independent models.

**Not Clear** brood is painted neutral grey in the training copy of each frame
(the project's own frames are not changed), so the model is taught neither brood
nor background there and the rest of the frame still trains. Dropping only
those masks would teach the model that brood is background, and leaving out
frames that contain Not Clear would drop whole videos where brood is shared. The
training log reports how many frames were greyed out. Not Clear does not change
the model's classes.

The ten-class model numbers its classes in the order the stages were added, not
in table order: the five ordinary stages at 0..4, queen larvae, larvae-to-pupae
and pupae at 5..7 (as in the eight-class model), then queen eggs at 8 and queen
eggs-to-larvae at 9. This is one brood model with two menu groups, not two
independently overlapping models. Re-export COCO before training on the new
categories. **Start from a trained model** needs a checkpoint with exactly these
ten classes, so an eight- or five-class brood checkpoint cannot be continued as a
ten-class run; train it from the standard starting weights instead. Source JSON, COCO,
and raster training labels preserve holes and disconnected visible pieces.
Images without any brood segmentation are currently skipped, consistent with
existing segmentation training. The review checkbox is an attestation, not an
automated completeness check; greying out Not Clear brood is the only per-pixel
ignore. Include examples of
every stage in train and validation before interpreting per-class scores.

## Batch Inference

In **Batch Video Inference**, choose a trained checkpoint under **Brood Model
(experimental)**. The normal bee model supplies occlusion masks, with conservative
bounding-box fallback. A chamber model supplies normalized chamber coordinates.
Older eight- and five-class brood checkpoints remain accepted, with a log warning
naming the stages they cannot find and their supported classes recorded in export
metadata. Five-class checkpoints do not distinguish queen brood, and eight-class
ones do not find queen eggs or queen eggs-to-larvae; scores for stages a model
lacks are not evidence of absence.
Use an **empty output folder**, with **Resume disabled**. Brood replay/resume is
not implemented; existing output is refused rather than silently skipping history.
Runs without a brood model keep their existing resume behavior.

The equivalent optional CLI argument, appended to a
`batch_video_inference_cli.py` command using a fresh output folder, is:

```bash
--brood-model "/path/to/brood_training/weights/best.pt"
```

The existing **Temporal prior window** controls evidence expiry (default 8 hours).
The GUI uses a 256 x 256 grid per chamber; CLI `--temporal-resolution` changes it.
Grid cells are not original-image pixels or square millimeters.

### History Rules

- Current usable evidence updates history **before** bee-overlap measurements.
- Eleven channels store background and the ten classes; class indices are never
  averaged as ages. Evidence decays with elapsed time and support is capped at
  eight observations so long recordings cannot permanently freeze a stage.
- A cell needs 1.5 effective observations to become known. Unseen, stale,
  unsupported and unavailable-chamber regions are unknown. Observations older
  than the time window cease to count as known even with residual weight.
- Known cells with brood probability at least 0.5 are brood. Assigning a stage
  needs conditional support of at least 0.6; otherwise it is **stage unresolved**.
  This algorithmic uncertainty is distinct from the transitional labels and from
  the **Not Clear** annotation label, which batch maps never produce.
- Bee-covered pixels do not add absence evidence. A successful empty prediction
  does add negative evidence in unoccluded pixels; missing inference does not.
  Contradictory overlapping stage predictions withhold evidence at those pixels.

Videos are sorted chronologically unless selected-file ordering was explicitly
requested. Backwards time within a shared context raises an error. Recognized
`bumblebox-N` contexts with parsed timestamps share history across videos; other
names or missing timestamps keep video-local history. Not all legacy filename
formats have timestamps recognized by the existing parser. Limit each batch to
one consistent recording study/setup.

Alignment uses chamber boxes/masks, not full image registration. If existing hive
stabilization is enabled, brood uses those stabilized coordinates. Missing chamber
detections withhold evidence; changing chamber counts within a video resets the
context history. Camera rotation, large moves, and changed chamber identities
still require review or separate runs. The thresholds are engineering starting
points, not biologically calibrated transition rates. A change to an earlier
stage could mean new brood above old brood, not reversal of the same cohort.

### Outputs

Files go under the batch output's `brood/` folder:

- `<video>_brood_maps.zip`: one NPZ record per frame/chamber plus `metadata.json`.
  Stores observed labels, updated labels, eleven-channel probabilities, evidence
  weight, last observation time, chamber box and frame time. Frames are one-based
  like batch CSVs. Metadata marks incomplete versus completed runs.
- `<video>_brood_overlap.csv`: emitted when tracked bees occur in chamber boxes.
  Fractions use **known grid cells within the normalized bee footprint** as
  denominator. `known_fraction` reports coverage; no coverage gives blank scores,
  not zero contact. These are 2-D overlap estimates, not verified interactions.
  `tracker_bee_id` is the online ID before later ArUco reassignment, not necessarily
  the final biological ID.
- `<video>_brood_annotated.mp4`: for videos selected for annotated output, respecting
  the preview frame limit. It displays the same updated map used for overlap.
  Gray is unresolved stage; unknown/background is untinted. This separate preview
  is an MP4 even when the main visualization format is PNG frames.

Observed label values: 0 background, 1..5 original stages, 6..8 queen larvae to
pupae, 9 queen eggs, 10 queen eggs-to-larvae, 255 unobserved. Updated label values:
0 unknown, 1 background, 2..6 original stages, 7 unresolved stage, 8..10 queen
larvae to pupae, 11 queen eggs, 12 queen eggs-to-larvae. Earlier values, including
unresolved=7, are preserved. Probability channels: background, then the ten stages
in class-index order. New archives use schema version 3 (version 2 had eight
stages) and explicitly record both label encodings, probability channel names,
and model classes.
Archives avoid thousands of loose files but may still be large for long videos.

## Current Limits

Synthetic tests cover editing/visibility, source round-trips, overlapping hive
masks, ten-class training/checkpoint reload, legacy model compatibility,
queen/ordinary category changes, Not Clear labels (save/reload, COCO export,
greyed out in training), brood shared across the video (storage, carry-over of
per-frame labels, export, policy, assigned work, overview), occlusion, stage changes, expiry,
ordering, and map/preview export. No real brood checkpoint or biological ground
truth has been evaluated. The bee/pollen validation GUI has not gained a brood
dashboard. Dated cohorts, chronological-age prediction, and stacked-generation
identities remain future experimental work.
