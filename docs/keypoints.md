# Keypoints (optional)

Keypoints are landmarks on each bee, such as head, thorax, abdomen tip, antenna tips, leg joints
and leg tips. They are saved with the bee's mask and exported to COCO. They are **off by
default**. A project that never turns them on looks and behaves exactly as before.

This is phase 1 of the SLEAP plan: placing keypoints by hand. It needs no extra packages.
Exporting to and importing from SLEAP (`.slp`), and training or predicting with SLEAP from
the app, come later.

## Turning keypoints on

**Project > Keypoints...** opens the settings:

- **Use keypoints in this project:** the on/off switch.
- **Keypoints (in order):** one name per line, in clicking order. The default has 24 points:
  the body axis first (`head`, `thorax`, `thorax_abdomen_joint`, `abdomen_tip`), then once
  around the bee: `left_antenna_tip`, the left front, mid and hind legs, the right hind, mid
  and front legs, and `right_antenna_tip`. Each leg has three points, clicked from the body
  outwards, for example `left_front_femur_tibia_joint`, `left_front_tibia_tarsus_joint`,
  `left_front_tarsus_tip` (see **The default keypoints** below).
  Antennae and legs are often hidden; skip those (right-click). Use letters, digits and
  underscores.
  **Left and right are the bee's own left and right**, not the image's. Names that start
  with `left_` and `right_` are recorded as mirror pairs (`symmetries`), which pose tools
  such as SLEAP use to swap the two sides when they flip images during training.
  **Restore Bee Defaults** puts the default list back. A project keeps the list it was
  saved with, so a project set up with an earlier default gets the newer points and names
  only when you press this and save (see **Earlier default lists** below).
- **Skeleton lines:** pairs to connect on screen and in the COCO skeleton, for example
  `head-thorax, thorax-thorax_abdomen_joint, head-left_antenna_tip`. The default runs along
  the body axis (head, thorax, thorax-abdomen joint, abdomen tip), joins the head to each
  antenna tip, and runs along each leg: thorax, femur-tibia joint, tibia-tarsus joint,
  tarsus tip. Points a list doesn't have are passed over, so a list without leg joints
  joins the thorax to each tip.
- **Fill from ArUco tag:** the keypoint that **Thorax from ArUco Tags** sets to each tag's
  centre. The default is `thorax`.

The settings are stored under `"keypoints"` in `annotations/project.json`. Like the
annotation policy, they can only be changed in the coordinator's full project, not in a
published backup or a contributor's assigned workspace.

Keypoint settings reach contributors without stopping their work: publish the project, and
each assigned working copy takes the new settings with its next **Download Assigned Work**.
Work already in progress keeps uploading. (A change to the annotation policy itself, a
category's scope or meaning, still sends outstanding work to the coordinator for review.)

### Publishing keypoint settings on their own

A full publish checks every project file before it publishes, and sends every other local
change with it. To send only a changed keypoint list, use **Project > Publish Keypoint
Settings...** in the coordinator's full project:

- It shows the shared project's keypoint list beside this project's, and what was added or
  removed, and asks before publishing.
- It publishes a new shared version that is the current one with this project's keypoint
  settings. One small file is uploaded. The annotation policy, every other setting, and all
  annotations stay as they were published, so other local changes wait for a full publish.
- Assigned copies take the settings with their next **Download Assigned Work**, as after a
  full publish. A changed list reopens keypoint work that was marked finished.
- The project must have been published once, as deduplicated versions.
- Videos whose keypoint work was already summarized are read again from the shared folder
  to refresh that summary, which takes a little while for a large project.

Turning keypoints off, or removing a name, never deletes saved keypoints. They stay in the
frame files and simply aren't shown or exported.

## The default keypoints

### Body axis

| Keypoint | Where to click |
|---|---|
| `head` | The centre of the head. |
| `thorax` | The centre of the thorax. On a tagged bee this is the tag's centre (**Thorax from ArUco Tags**). |
| `thorax_abdomen_joint` | The waist (petiole): the narrow point where the thorax ends and the abdomen begins. The body bends here, so this point is what shows a bee curved to one side. |
| `abdomen_tip` | The rear end of the abdomen. |

The back of the thorax and the front of the abdomen meet at the joint, so they share this
one point. A bee that curls its abdomen under, or lifts it, looks shorter from joint to tip.

### Legs

A bee's leg, from the body outwards, is the coxa and trochanter (under the body, not
labelled), the femur, the tibia, and the tarsus. From above, the tibia is usually the thick,
dark segment that stands out most. The two joints are its two ends:

| Keypoint | Where to click |
|---|---|
| `..._femur_tibia_joint` | The bend where the femur meets the tibia: the end of the thick tibia nearer the body. It is usually the part of the leg that sticks out furthest to the side. |
| `..._tibia_tarsus_joint` | Where the tibia meets the tarsus (its first segment, the basitarsus): the end of the thick tibia further from the body, where the leg narrows. |
| `..._tarsus_tip` | The end of the tarsus, where the leg meets the surface. |

The joints are usually easier to see than the tip, which thins to a faint line. Label the
joints you can see even when the tip is hidden, and skip a joint that is under the body or
another bee.

### Earlier default lists

A project keeps the list it was saved with until **Restore Bee Defaults**:

- five points (body axis and antenna tips, no legs);
- 11 points (adds one `..._leg_tip` per leg);
- 23 points (adds the two joints per leg).

The current list adds `thorax_abdomen_joint` and calls each leg's last point
`..._tarsus_tip` instead of `..._leg_tip`. After a project switches to the current list,
points saved as `..._leg_tip` are shown, edited and exported as `..._tarsus_tip`, so nothing
already labelled is lost. Frame files are rewritten with the new name as bees are edited.

## Placing keypoints

When keypoints are on, a **Keypoints** tool joins the editing tools. While it is active, the
keypoint options (Next, Place as hidden, Show keypoints, Thorax from ArUco Tags, ...) appear
under the tool row.

1. Choose the **Keypoints** tool.
2. Click a bee. The click selects it and places its first missing keypoint.
3. Keep clicking. Each click places the next keypoint, shown in **Next:**, for that same bee,
   even when the click lands on a neighbouring bee (for example an antenna tip). When the bee
   is complete, a click on another bee starts that one.
4. **Right-click anywhere** (off a point) to open the list of this bee's keypoints at the
   cursor. Choose a keypoint and the next click places it, so you can label points in any
   order, come back to one you passed, or move one that is already placed. In the list a
   filled dot is placed, a dashed ring is hidden, an open ring is not placed yet, and the
   next keypoint is in bold. Choosing a later keypoint doesn't skip the ones before it.
5. When the next point isn't visible, skip it: the list opens with **Skip ...** already under
   the cursor, so it is right-click, then click, without moving the mouse (or press N). A
   skipped point is left unlabelled and isn't offered again for this bee. Leave a point
   unlabelled rather than guessing. Use **hidden** only for a point whose position you can
   still tell, for example a tip just under a neighbour's wing.
6. The bee is done once every point is placed or skipped, so the next click starts another
   bee. To stop early, right-click and choose **Finish Bee** (or press Esc). Right-clicking a
   bee you haven't started starts it and opens its list. Coming back to a bee later offers
   its skipped points again.

| Action | How |
|---|---|
| Move a point | Drag it (any visible bee) |
| Place one point as hidden (occluded) | Shift+click where it goes |
| Switch an existing point between hidden and visible | Shift+click it, or right-click it > **Mark Hidden/Visible** |
| Place every following point as hidden | Tick **Place as hidden** (H); untick to stop |
| Choose which point to place next | Right-click anywhere that isn't a point, then pick it (or use **Next:**) |
| Skip the next point (leave it unlabelled) | Right-click, then click **Skip ...** (already under the cursor), or N |
| Point menu: hidden/visible, delete, finish or clear the bee | Right-click a point |
| Delete a point | Hover and press Backspace/Delete, or right-click it > **Delete** |
| Undo the last point placed, or the last skip | Backspace |
| Finish the bee early | Right-click > **Finish Bee**, or Esc |
| Undo/redo keypoint edits on this frame | Ctrl+Z / Ctrl+Shift+Z while the Keypoints tool is active |
| Thorax from every tag on the frame | **Thorax from ArUco Tags** (only fills missing points; one undo step) |

Points are drawn at a fixed screen size. Every `left_` point is green and every `right_`
point pink, so a left/right swap stands out. Hidden points are drawn as dashed rings, and
the bee being labelled is outlined in white.

### Showing and hiding

Keypoints have their own display switch, separate from masks and boxes: **Keypoints** beside
**Segmentations** and **BBoxes** in the visibility row, **View > Show Keypoints**
(Ctrl+Shift+K), or **Show keypoints** in the keypoint options. So you can:

- hide the masks and keep the keypoints, to see legs and antennae while placing points
  (bees can still be clicked with their masks hidden);
- hide the keypoints and keep the masks, while drawing.

Space still shows the bare frame: it hides masks, boxes and keypoints together, and puts
back whatever was showing. Keypoints also follow the bee's own visibility: they hide with
the bee class switch and with an individual bee's switch. Choosing the Keypoints tool, or
placing a point, turns the keypoints back on.

### Magnifier

The close-up in the top-left corner of the canvas follows the cursor, and its mark shows
exactly where a click will land. That helps with small targets such as leg and antenna
tips. Set its size and zoom under **View > Magnifier Size and Zoom**, or turn it off with
**View > Show Magnifier** (Ctrl+Shift+M).

The zoomed-out view below it shows where on the frame the cursor is, with the main view
outlined. It leaves keypoint markers out; set it up under **View > Zoomed-Out View Size
and Reach**, or turn it off with **View > Show Zoomed-Out View** (Ctrl+Shift+O).

## Assigning keypoint work

Keypoints are a kind of work beside the mask types, so they can be assigned with masks or
on their own. In a project that uses keypoints, **Work on** offers three more tasks:

| Task | Masks | Keypoints |
|---|---|---|
| Bee, Hive, Bees + Hive (nest), ... | yes | no |
| Bee keypoints | no | yes |
| Bees + keypoints | bees | yes |
| Bees + Hive (nest) + keypoints | bees and hive | yes |

- **Before assigning:** turn keypoints on and publish the project. Assigning a keypoint
  task is refused until the published project uses keypoints.
- **Finished marks are separate.** **Mark Finished** records the task chosen in **Work
  on**. Keypoints have their own mark per frame, so finishing a frame's bee masks does not
  finish its keypoints, and placing or moving keypoints does not reopen finished masks. A
  combined task is finished when both are. A video is ready for review when every assigned
  frame is finished for its assigned task.
- **What reopens finished keypoints:** adding, moving or deleting a point, a bee being added
  to or removed from the frame, or a change to the project's keypoint list.
- **No keypoints to place** (no bee has a visible landmark) can be marked finished too.
- **The Keypoints tool** appears in an assigned working copy only on videos whose
  assignment includes keypoints. Keypoints placed by others still display there.
- **A bee needs a mask first.** Keypoints belong to a bee's mask, so a keypoints-only
  assignment is for frames whose bee masks already exist.

## Stored format

Each bee in the frame JSON may carry:

```json
"keypoints": {"head": [412.5, 233.0, 2], "thorax": [430.0, 251.5, 2], "abdomen_tip": [455.0, 280.0, 1]}
```

Coordinates are full-resolution image pixels. The third value follows COCO: 2 = visible,
1 = labelled but hidden. Points that aren't labelled are omitted.

- **Merging IDs** (ArUco reassignment) keeps the target bee's points and fills in any names
  it lacks from the merged bee.
- **Splitting** a bee leaves its keypoints on the original instance.
- **Edit tracking:** keypoint edits count as edits and update `last_modified_by`. Keypoint
  work has its own finished mark (see Assigning keypoint work). A bee-mask mark made by an
  earlier version, when keypoints were part of the mask's mark, stays finished until its
  masks or keypoints next change; marking it finished again makes it independent.

## COCO export

With keypoints on, the bee category gets COCO `keypoints` (names) and a 1-based `skeleton`.
Every bee annotation gets `keypoints` (flat `x, y, v` triples in the configured order, with
`0, 0, 0` when unlabelled) and `num_keypoints`. The settings are recorded in
`info.keypoints`, including the left/right `symmetries`. With keypoints off, exports are
unchanged.

## Known limits (phase 1)

- Re-running model inference on a frame replaces its bees, which drops their keypoints,
  markers and other per-bee fields.
- The submission comparison preview draws masks and boxes only. A conflict that differs
  only in keypoints shows two identical panes, although it is still detected.
- YOLO raster/pose exports don't include keypoints yet.
