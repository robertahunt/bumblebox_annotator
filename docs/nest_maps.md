# Nest Map Labeler

**File > Nest Map Labeler (circles and polygons)...** opens a separate window for the
BumbleBox nest maps: circles for larvae, pupae and pots, polygons for egg patches and
the nest outline, and points for eggs. Each map is drawn on one composite nest image
per colony and day, such as `2021 Data Analysis/Composite Nest Images`. It replaces the
legacy BumbleBox `LabelNests_GUI` and the LabelMe window it opened. The window does not
need an annotation project open.

## Projects

Labels are edited in a **nest map project**: a folder holding copies of the composites,
their labels and the ramp tables, so the folder they were copied from stays as it was.
The 2021 data is the project `2021_vosnesenskii`, made on 2026-12-02 in
`/home/august/Dropbox/bee_annotator/projects/` next to the annotation projects:

```
2021_vosnesenskii/
    nest_map_project.json     what it is, what it was copied from, where the recordings are
    README.md                 the same, for people
    copy_manifest.csv         every copied file with its size and SHA-256
    Composite Nest Images/    the copied composites, labels, CSVs, annotated images, labelmerc
    analysis/outputs/data/    ramp_metadata.csv and temperature_minutes.csv.gz
```

It holds 316 files (1.51 GB) copied from
`~/Desktop/2021 Data Analysis/Composite Nest Images` and that analysis's
`outputs/data`. Each file was read back and checked against its original. The
originals were checked unchanged afterwards. File times are kept, so the banner's
"CSV older than the labels" warnings still hold. The 141 macOS `._` files and one
`.DS_Store` were not copied. Recordings and composite frames, hundreds of gigabytes, are
not copied. The project names their folders and they are also found on a connected
drive by name.

- **File > Open Project...** in the annotator, or **File > Recent Projects**, opens a
  nest map project in this window and leaves the annotation project open. In the
  labeler use **File > Open Project...** (Ctrl+Shift+O).
- **File > New Project...** makes another one. Name it, choose where to make it, and
  choose the folder of composites and the ramp tables to copy. The copy is made in a
  hidden folder and renamed into place only when every file has been copied and
  checked, so a cancelled or failed copy leaves nothing behind.
- While a project is open, its title is in the window title. Its ramp tables are used,
  and folder choices under **Folders** are saved in its project file.
- `core.nest_map_project.verify_project` rechecks a project against its manifest. It
  reports edited labels, CSVs and annotated images as edited, and any other difference
  as changed.

The labeler opens where you left off: the last project, folder and image. The first
time, it opens a nest map project in the annotator's projects folder. Without one, it
looks for the 2021 data by folder name:

- the composites: a `Composite Nest Images` folder on the Desktop or one folder below
  it, in a Dropbox folder, or in the home folder;
- the recordings: `Spring_2021_low_elevation` at the top of a connected drive (under
  `/media/<user>`, `/run/media/<user>` or `/Volumes`). If only the halfway frames are
  connected, it uses `2021 Data Nest Images` instead.

Opening a folder that was copied into a project, outside the project, works, but the
banner says that edits there change the original.

To run it without the annotator, give it a project or a folder:

```bash
python -m gui.nest_map_labeler "/home/august/Dropbox/bee_annotator/projects/2021_vosnesenskii"
```

## Files

The labeler reads and writes LabelMe files, so LabelMe, LabelNests and the 2021 analysis
(`BuzzAnalysis/nest_labeling.py`, `analysis/audit/prepare_nest_comparisons.py`) keep
working. Beside each `<name>.png`:

| File | Written when you save |
| --- | --- |
| `<name>.json` | LabelMe shapes. Other keys (version, flags, the embedded image) are kept. A map saved without changes is rewritten byte for byte. |
| `<name>.csv` | Brood-map rows: one per circle or point, one per polygon vertex. They match the LabelNests "Convert all JSON files to CSV" output byte for byte, except that [ejected larvae](#ejected-larvae) are left out. On by default (**File > Write CSV When Saving**). |
| `<name>_annotated.png` | The image with every shape and a legend, in the LabelNests colours. On by default (**File > Write Annotated Image When Saving**). |

One more file lists the [ejected larvae](#ejected-larvae) of every map:
`ejected_larvae.csv`, in the folder of colony folders (`Composite Nest Images`). Saving a
map updates its rows in it. See [The ejected-larvae table](#the-ejected-larvae-table).

Before the first save in a session overwrites a JSON or CSV, its previous version is
copied into the hidden `.nest_map_history/` folder beside it. Each file is copied once
per session, not once per save. The copies end in `.bak`, so searches for `*.json` or
`*.csv` do not find them. **File > Remove This Image's Labels...** (Ctrl+Delete) moves the
JSON into that folder rather than deleting it.

**File > Write CSVs for Every Labelled Image...** rewrites every CSV from its JSON, as the
LabelNests button did, and rebuilds `ejected_larvae.csv` from every map. As of 2026-12-02, one 2021 CSV was older than its JSON and two
rows short (colony 5, 2021-06-10), and colony 39 had no CSV. The banner reports a CSV or
annotated image that is missing or older than its labels.

The label list comes from a `labelmerc` beside the images or one folder up, the same
file LabelMe used. **File > Load Labels File (labelmerc)...** reads another one. Labels
found in a map but missing from the list are added to it.

## Days and colonies

Open a colony folder, or a folder of colony folders to list every colony. **A** and
**D** move to the previous and next image in the **Images** list. The previous and next
day are the neighbouring images in the same folder whose file names have the same
colony number. A folder with one image per colony, such as `start_of_ramp_images`,
therefore has no neighbouring days.

**Ramp days only** (beside the image filter, also **View > Ramp Days Only**, on by
default) lists only each colony's ramp-day composite. For the 2021 composites that is 45
images, one per colony, so **A** and **D** step from colony to colony. The ramp day of
each colony comes from the ramp tables (`ramp_metadata.csv`, see
[This day's recordings](#this-days-recordings)), and single frames such as those in
`start_of_ramp_images` are not composites. The banner says whether the image is its
colony's ramp day, or gives the ramp date. Without ramp tables every image is listed.
An image opened with **File > Open Image...** on another day turns the switch off.
Turning it on moves away from an image that is not a ramp day.

Note that a ramp-day composite is the median of the whole day: about 38% of its
frames are from the ramp (start to stop), and about half are from before it. The
composite timelapse shows each frame's phase.

- **Beside the image** (above the image, or **View > Beside the Image**) shows nothing,
  the previous day, the next day, both days, or **this day's recordings** (below),
  next to the image being edited. The other days are read-only; the recordings take
  points ([Points on the recordings](#points-on-the-recordings)). Each view has its own
  **Shapes** switch.
  **View > Keep Side Views in Step** zooms and scrolls them with the main view.
- An image without labels starts with a copy of the previous day's shapes (**File >
  Start Unlabelled Days From the Day Before**, Ctrl+P). LabelNests did the same. The copy
  is not saved until you save, and leaving the image asks first. Ejected larvae are not
  copied: they were seen in the previous day's recordings.
- Leaving an image with unsaved changes asks whether to save, unless **File > Save
  Automatically** is on.

## This day's recordings

A 2021 composite is the per-pixel median of one frame from each video recorded that
day: the halfway frame, frame 37 of 75. It shows what stayed put through the day, so a
cell covered by bees all day, or a pot that changed during the day, can look different
from any moment of it. To check, choose **This day's recordings** beside the image. It
shows the composite's own frames as a timelapse and a few of the day's videos; on the
ramp day, one video in each ramp phase.

### Composite timelapse

**Composite timelapse** plays the frames the composite was made from, one per
recording, through the day (717 for colony 12 on its ramp day). Each frame is labelled
with its time and, on the ramp day, its ramp phase and ambient temperature. Its list
plays the whole day or one ramp phase only. The slider moves through the frames, and
the fps box sets the speed (8 frames per second by default; read from the drive on the
coordinator's computer it played at 7.7 of 8). Frames play at a quarter of full size and show at full size when paused.

- The ◀ and ▶ buttons beside the speed go one frame back or forward, and stop playing.
  Hold one to keep stepping.
- Dragging the slider shows frames on the way and then the frame let go on, at full
  size. Clicking the slider, its arrow keys and the mouse wheel go straight to full
  size. On colony 12, read from the drive, a drag across 200 frames reached its frame
  at full size 0.2 s after letting go.
- While playing, skipping goes to the frame chosen and plays on from there.
- Each frame takes about 0.12 s to decode, plus the time to read it from the drive. Only
  the latest frame asked for is decoded (fixed 2026-12-05). Before, every frame passed
  was queued, so a drag across the day showed nothing for 20 s or more, and a click on
  the slider left a blurry quarter-size frame.

### Videos by ramp phase

**Recordings** sets how many videos to show (0–6, 4 by default). On the ramp day they
start one per phase, at the middle recording of each:

| Phase | Ramp segment | Ambient temperature |
| --- | --- | --- |
| Upper cooling | cooling: ramp start to coldest | 18–28 °C |
| Lower cooling | cooling | 8–18 °C |
| Lower recovery | recovery: coldest to the return to 27 °C | 8–18 °C |
| Upper recovery | recovery | 18–28 °C |

Each range includes its lower bound. A recording's phase comes from the 2021 analysis
tables (`analysis/outputs/data/ramp_metadata.csv` and `temperature_minutes.csv.gz`,
probe 2 for ambient). It is computed the way the analysis computes `ramp_phase` and
`ambient_temp_c`. On 2026-12-02 this matched the analysis for all 30,571 of its
videos, and it also covers the recordings without tracking data. Recovery is the
analysis's `return_to_baseline`.

Each video view has two lists, and every choice in them can be changed:

- The **phase** list holds **Any time** and the four phases, with how many recordings
  each has that day. Phases without recordings are greyed out.
- The **recording** list shows that phase's recordings by time and temperature. The
  ‹ and › buttons step to the one before or after.
- Off the ramp day, and when there are more views than phases, the views start
  spread evenly through the day.

The status line gives the counts per phase, or says why there are none:

- Colonies 13, 14 and 22 had a flagged ambient probe without temperatures, so they
  have no phases. Colony 28's probe was flagged too: it has cooling, but its recovery
  is not separated from heating.
- Colony 1's recordings on its ramp day stop at 11:56 and resume at 19:38, after the
  peak, so it has upper cooling only.

Each video opens at the frame it gave the composite, marked **(composite)**, and
**Composite** returns there. The slider steps through the frames. **Play** plays one
video, and **Play All** plays every video and the timelapse. Videos play at the 2021
recording rate, about 4.3 frames per second; change it in the fps box. Videos load in
the background. While playing they are decoded at half size, and at full size when
paused.

### Folders

The map being edited is drawn over every view, so shapes can be checked against the
live nest, and points can be placed there (below). Untick **Shapes** to see a frame
alone. **Folders** (also in **View**) sets
where the three sources are; until you choose, they are found by themselves:

- **Recordings Folder...**: the videos, such as
  `/media/august/Expansion/Spring_2021_low_elevation`, found on a connected drive.
- **Composite Frames Folder...**: the frames, such as
  `/media/august/2648c11d-6dd8-4009-b5d1-6a394fc13634/2021 Data Nest Images`.
- **Ramp Tables Folder...**: the analysis data folder, found by looking for
  `analysis/outputs/data` beside or above the composites.

Folders named for the day (for `col_12-2021-06-12-nest_image.png`, a folder
`col_12-2021-06-12`) are found up to five folders down. If a chosen folder's drive is
not connected, the status line says so.

### Points on the recordings

Some things the median composite leaves out, such as ejected larvae that lie outside the
nest and get moved around. They can be marked on the recordings instead (added
2026-12-05):

- With the point tool (P), a click on the composite timelapse or a video view adds a
  point to the map being edited. It goes at the frame's pixel. The composite is the
  median of these frames, so their pixels are its pixels: the point is in the same
  place on the composite and on every view.
- A playing view stops at the frame clicked. The point's description says where it was
  seen, for example `seen in timelapse 13:00:01 (upper cooling, 25.0 °C)` or
  `seen in recording 13:00:01 frame 37/75 (upper cooling, 25.0 °C)`. **Shapes** lists
  it. With **Ask for a Label After Each Shape** on, the label dialog shows it, so it can
  be kept or changed. Moving the point later does not change it. The same details are
  also saved as fields of the point, which the
  [ejected-larvae table](#the-ejected-larvae-table) reads, so editing the description
  does not change the table.
- In edit mode, points can be picked, dragged, relabelled (double-click) and deleted on
  these views. A selection made there is also the selection on the image being edited,
  and the other way round. **Edit Label**, **Delete** and **Undo** work wherever it was
  made.
- Other shapes are drawn over the recordings but are drawn and edited on the composite
  only. With another tool chosen, dragging a recording pans it.
- A point belongs to the colony-day's map like any other shape, and is saved with the
  whole-day composite. It is drawn on every frame, not only the one it was seen on.

## Composites of part of a day

A composite can be remade from only some of its day's frames. The first such part is
cooling and recovery, the analysis's `cooling` and `return_to_baseline`: ramp start to
the return to 27 °C. Its composite sits beside the whole-day one, named
`col_12-2021-06-12-cooling_recovery-nest_image.png`.

- It is made the way the 2021 composites were made
  (`generate_nest_images_lite_2021_dataset.py`). Each halfway frame is converted to
  grey, the per-pixel median is taken, and it is rounded to the nearest level, ties to
  even. Remade from all its 717 frames this way, colony 12's whole-day composite
  matched the stored one on every pixel.
- `core/nest_composites.py` makes them (`make_part_composite`). Each one is logged in
  the project's `derived_composites.csv`: frames used, first and last frame time,
  frames folder, method and when.
- It is not an image to label. The colony-day keeps one set of labels, saved with the
  whole-day composite (its `.json`, CSV and annotated image), and either composite can
  be shown behind them. **Background** above the image being edited chooses: **Whole
  day** or **Cooling and recovery**. **B** (or **View > Switch Background**) switches
  between them.
- Switching changes only what is shown: the labels, saving and the unsaved-changes
  state stay as they are. The choice is kept from day to day. A day whose cooling and
  recovery composite has not been made shows its whole-day composite, and **Background**
  says so.
- The **Composite timelapse** follows the background. It shows **Cooling and recovery**
  frames behind the cooling-and-recovery composite and **Whole day** behind the
  whole-day one. Its list still offers both, and single ramp phases, at any time.

On 2026-12-02 cooling-and-recovery composites were made in `2021_vosnesenskii` for 41
colonies, from 167 to 202 frames each, about 30 seconds per colony. Colony 1 has only 18,
because its ramp-day recordings stop at 11:56. Colonies 13, 14, 22 and 28 have none:
their flagged ambient probe leaves recovery unseparated from heating.

## Drawing and editing

The tools are those of LabelMe: polygon (Ctrl+N or N), rectangle (Ctrl+R or R), circle
(C), line (L), point (P) and line strip. **Edit Shapes** is Ctrl+J or Esc.

- **Circle**: click the centre, then the edge, or drag from the centre to the edge.
- **Polygon**: click the corners. Click the first corner, double-click or press Enter
  to close the shape. Backspace or Ctrl+Z removes the last corner. Esc cancels.
- After each shape, the label dialog asks for a label, group ID and description. Its
  label field completes from the start of a label. If you turn off **Edit > Ask for a
  Label After Each Shape**, new shapes take the label selected in the **Labels** panel,
  which is quicker for marking many cells.

In edit mode:

- Drag a circle, point or line to move it. Drag a circle's edge, or its edge handle, to
  resize it, and its centre handle to move it.
- Click a polygon or rectangle to select it, then drag it to move it. Dragging inside
  one that is not selected pans the view instead, so the nest or arena outline is not
  moved by accident. Dragging empty image also pans.
- A click picks the smallest shape under the cursor, so a cell inside the nest outline
  wins over the outline.
- Drag a vertex to move it. Double-click an outline, or press Ctrl+Shift+P, to add a
  vertex there. Backspace removes the vertex under the cursor.
- Shift- or Ctrl-click adds a shape to the selection, or removes it. Arrow keys move
  the selection by 1 px (Shift: 10 px).
- **Edit Label** (Ctrl+E, or double-click a shape or its row in **Shapes**) changes the
  label, group ID and description of every selected shape. A group ID left as "several
  values" keeps each shape's own.
- **Duplicate** (Ctrl+D), **Copy** and **Paste** (Ctrl+C/V, also between days), **Delete**,
  **Select All** (Ctrl+A), **Undo** (Ctrl+Z) and **Redo** (Ctrl+Shift+Z or Ctrl+Y). Undo
  keeps the last 100 changes to the image.

Ctrl+wheel zooms at the cursor. Ctrl++ and Ctrl+- zoom, Ctrl+0 shows the original size,
Ctrl+F fits the window and Ctrl+Shift+F fits the width. The tick boxes in **Labels** and
**Shapes** hide labels or single shapes. The **Shapes** box above the image being
edited (also **View > Show Shapes**, Ctrl+H) hides every shape on it, to see the
composite alone. **View > Fill Shapes** and **Brightness and Contrast...** change only
the display. F1 lists every shortcut.

## Ejected larvae

Ejected larvae are marked as points, separately at three times of the cold ramp, so the
count at each time can be compared (added 2026-12-05). The `2021_vosnesenskii` labelmerc
has three point labels for them:

| Label | Time | Colour |
| --- | --- | --- |
| `Ejected larvae 1, start of cooling (points)` | the ramp start | cyan |
| `Ejected larvae 2, end of cooling / start of recovery (points)` | the coldest time | yellow |
| `Ejected larvae 3, end of recovery (points)` | the return to 27 °C | deep pink |

These are the analysis's ramp boundaries: cooling runs from the ramp start to the coldest
time, and recovery from the coldest time to the return to 27 °C.

- Ejected larvae do not show in the composite, so they are marked on the recordings
  ([Points on the recordings](#points-on-the-recordings)). To see each time, choose
  **This day's recordings** beside the image and pick, in a video view's phase list:
  - for the start of cooling, the first recording of **Upper cooling**;
  - for the end of cooling, the last recording of **Lower cooling**;
  - for the end of recovery, the last recording of **Upper recovery**.

  Or choose the same phase in the **Composite timelapse** list and go to its first or
  last frame.
- With the point tool (P), click every ejected larva visible at that time, on that view,
  with that time's label. Each point's description records the recording it was seen
  on. A larva still lying there at a later time is marked again with the later label.
  With **Ask for a Label After Each Shape** off, every point takes the label selected
  in **Labels**.
- **Labels** shows how many of each are on the image. Untick the other two to see one
  time alone.
- They are saved in the `.json` and drawn in the annotated image in the colours above.
  They are left out of the `.csv`: they are not brood in the nest, and the analysis
  reads every label with "larva" in it as larvae. Any label beginning "Ejected" is left
  out (`core.nest_maps.is_ejected_larvae_label`). LabelNests' own JSON-to-CSV
  conversion still includes them. They are listed in `ejected_larvae.csv` instead
  (below).
- The original labelmerc is kept in the project's
  `Composite Nest Images/.nest_map_history/`. `verify_project` reports the labelmerc
  as changed.

### The ejected-larvae table

`ejected_larvae.csv` lists every ejected-larvae point of every map, one row each (added
2026-12-05). It sits in the folder of colony folders (in `2021_vosnesenskii`,
`Composite Nest Images/ejected_larvae.csv`), or beside the images when their folder is
not named after a colony. In Python, `pandas.read_csv` reads it, and
`groupby(['colony', 'time_point']).size()` gives the count at each time.

| Column | What it holds |
| --- | --- |
| `colony`, `day` | from the map's file name |
| `time_point` | 1, 2 or 3, from the label (`Ejected larvae 2, ...` is 2) |
| `label` | the full label |
| `x`, `y` | full-size composite pixels, the same as the frames' pixels |
| `seen_in` | `timelapse` or `recording`; empty for a point placed on the composite |
| `recording_time` | the recording's time, `HH:MM:SS` |
| `frame` | the frame of a recording, counting from 1; empty on the timelapse |
| `phase` | `upper_cooling`, `lower_cooling`, `lower_recovery` or `upper_recovery`; empty outside their temperature bands |
| `analysis_phase` | the analysis's `ramp_phase`, such as `cooling` or `return_to_baseline` |
| `ambient_c` | the ambient temperature at that recording, °C |
| `description` | the point's description |
| `map`, `object_index` | the map's `.json` from the table's folder, and the point's position in its shapes |

- Saving a map replaces that map's rows. Rows change only when its points do, so saving
  other maps leaves the table as it is. **Remove This Image's Labels...** takes the map's
  rows out.
- The table is started when the first map with ejected larvae is saved. It then lists
  every map in the folder, including those saved earlier.
- Points placed before 2026-12-05's update have no fields. Their recording, frame and
  phase are read from the description instead, and the temperature is to 0.1 °C.
- A map edited outside the labeler, in LabelMe for example, is not updated in the table
  until it is saved here or **Write CSVs for Every Labelled Image...** is run.
- Its previous version is kept in `.nest_map_history/`, like the CSVs.

## Probe tips

Each temperature probe's tip can be marked as one point, the most likely position of the
tip, so that distances can be measured from a single point instead of the probe's
rectangle (added 2026-12-10). The `2021_vosnesenskii` labelmerc has two point labels,
listed after the rectangles:

| Label | Its rectangle | Colour |
| --- | --- | --- |
| `left probe tip (point)` | `left temp probe (rectangle)` (probe 0) | the left rectangle's |
| `right probe tip (point)` | `right temp probe (rectangle)` (probe 1) | the right rectangle's |

- With the point tool (P), click once where the tip most likely is, with the label of
  that side. One tip per probe.
- Each tip is drawn in its rectangle's colour, on screen and in the annotated image (where
  left is red and right orange), so a tip and its rectangle read as one probe.
- They are saved in the `.json` and kept in the `.csv` as point rows, and carried onto
  the next day's map with the rectangles.
- The names leave out "temp probe", the phrase the 2021 analysis scripts use to find
  the probe rectangles, so a tip is never taken for a third probe; and "larva", which
  the analysis reads as larvae. `core.nest_maps.is_probe_tip_label` recognises them.
- The labelmerc as it was before they were added is kept in
  `Composite Nest Images/.nest_map_history/`.

## The brood map in the main annotator

To draw or check a hive mask against the brood map, the main annotator can outline the map
over a recording's frames. Turn it on with **View > Show Brood Map** (Ctrl+Shift+N).

- **Which map:** the map of the recording's colony-day. Recording
  `col_17-2021-06-19_14-00-01` gets `col_17-2021-06-19-nest_image.json`. Recordings and
  composites share the 4056 × 3040 pixel grid, so the map needs no shifting.
- **Which project:** the nest map project the labeler was last left in. Choose another with
  **View > Brood Map Project...**.
- **What is drawn:** the brood and nest components: egg patches and eggs, larvae, pupae,
  queen brood, and wax, nectar and empty pots.
  - Also drawn: pollen balls and the nectar source. They aren't nest, so a hive mask
    shouldn't cover them, but they're useful to see.
  - Left out: the nest and arena outlines, since the hive mask is the nest outline.
  - Also left out: the probes, the calibration line and ejected larvae.
- **How it looks:** thin outlines in this labeler's colours, with a dark edge so they show
  on pale wax and on bees.
- **Editing:** the outlines take no clicks, so every annotation tool works through them.
  The map can't be edited there; edit it here.
- **Updates:** a map saved here is read again at once.
- **Status bar:** names the map shown, or says why there is none (no map for that day, or
  no nest map project).
- **The map is a whole-day composite:** it shows the nest with the bees taken away. Brood
  under a bee standing at the nest's edge in the frame is outlined even though the frame
  doesn't show it.

## Differences from LabelNests and LabelMe

- Shapes are edited in this window. LabelMe is neither needed nor launched. LabelMe's
  **Save As** and flags panel are not included.
- A day copied from the day before stays unsaved until you save. LabelNests wrote the
  copied JSON to disk as soon as it opened LabelMe.
- Dragging inside a polygon that is not selected pans instead of moving it.
- Previous versions of JSON and CSV files are kept in `.nest_map_history/`.
- For calibration labels, load `labelmerc_calibration` with **Load Labels File...** and
  use the line tool.
- The nest maps are not linked to annotation projects or brood masks.
