# Assigned Work

Assigned Work is the small-local-copy workflow for contributors who do not have
room for the entire project. It is also a simpler annotation view: only assigned
videos and downloaded frames appear. It is not a separate undergraduate identity
or a security role. Use the same updated app version on every computer.

## Coordinator Setup

1. Open the **full local project**, finish its annotation policy, and save labels.
2. In **Settings > Project Sync**, test the shared folder and use
   **Deduplicated versions**. **Include original videos** may be unchecked;
   extracted frame images are still published. Publish a completed project backup.
3. Open the **Assignments** workspace. On first setup, choose **Set Project
   Director...** and explicitly confirm your active profile. Existing directors
   are preserved. The app no longer assigns the role implicitly when saving work.
   Missing connection, published policy, deduplicated backup, or frame prerequisites
   appear here with actions to resolve them. Check Setup Again after making changes.
   This check runs in the Assignments page, not a blocking startup dialog. You can
   switch to Annotate or cancel the check while the shared drive responds.
4. Use [Connect to Lab](shared_profiles.md) once on each computer using the same
   shared folder. In **Assignments > People > Add Contributor...**, select an
   existing lab identity or create a new one. This adds project membership without
   changing your active person; new profiles appear automatically on connected
   computers. **Import Profile...** inside People remains a fallback.
5. Search/filter the video table and check several videos, or **Select Visible**.
   Choose **Assign Selected Videos...**, choose a contributor and what to work on
   (a mask task is required), and choose **All
   extracted frames** or **Specific frames**, such as `0,5-10`. Review the list and
   confirm **Assign Work**. Frame ranges must exist in every selected video.
   **Title** is optional: it names the batch, such as `Nest maps to finish`.
Assignments are saved immediately; no downloads are started on another computer.
   Changing filters clears hidden checkbox selections. Table edits remain available
   separately through **Save Table Edits**; save or discard them before bulk assigning.
   Unsaved table choices require confirmation before reload, project/profile changes,
   or closing the app; annotation autosave does not save assignment choices.

Select the same shared director profile on another computer, or import its exported
profile; entering the same name does not recover its ID. One video has one assignee. Assignment choices do
not change train/validation splits or training-frame selections.

The director can use **Transfer Director Role...** to hand over to another
project member. This preserves existing assignments and requires confirmation;
it does not grant a second director or change annotation attribution.

Publish newly imported videos before assigning them. A completed annotation
policy is required before assigning or downloading work. Legacy projects need current
PNG/JSON annotation storage and valid video split metadata. Legacy full-folder
backups must first be published using deduplicated storage.

### Assignment titles

A title names a batch of assigned work, such as `Nest maps to finish (2021 colonies)`.
Check the videos and choose **Set Title...** to title their assignments, whoever has
them; leave the title empty to remove it. **Assign Selected Videos...** also takes an
optional title (left empty, videos keep the title they have). Titles are at most 120
characters.

A title is a label, not part of the assignment: setting or changing it keeps each
assignment's ID, assignee, frames and task. Contributors do not need to download
again, and unpublished work uploads as before. Reassigning a video keeps its title
unless you give a new one.

Titles appear in the **Title** column of Assignments (search finds them), in the
Home list of assigned videos (titled batches first), in **My Assigned Work**, and in
the annotation sidebar: with **Only my assigned videos** on, **Assignment:** shows
one titled batch at a time. App builds from before titles (2026-12-05) ignore them
and keep them when saving unchanged assignments.

## Select Work by Mask Type

The source header identifies the **Shared version**, who published it, and its
publication time. The folder icon opens that exact version's directory; the
information icon shows its version ID, manifest location, and the local project
path. **Last checked** is the time of a freshness check, not the publication time.

While this page is visible, a background check reads small publication pointers
once per minute, without opening masks. The refresh icon in the header checks
immediately. Changed publications show **Refresh Assignments**; the displayed
version and unsaved assignment choices are not replaced automatically. Refresh
retains the existing discard-confirmation step. A failed check is shown as a
failure, never as "up to date". Divergent shared histories still require resolution
through the existing guarded workflow; the check never chooses a winning branch.

In Assignments, choose **Work on: Hive**, then **Show: Not Started** for untouched
work or **Show: Not Checked** for started/unverified work, and **Unassigned**.
Use **Select Visible > Assign Selected Videos...** to assign the
matching videos. **More filters** includes Has masks, No masks, Some frames lack
masks, Unknown availability, and the train/validation/test/inference split.
Bee annotations have no effect when filtering hive work. Brood groups select all
their stages, and the Brood group also covers **Brood: Not Clear**; individual
stages are also available.

The Show filter offers **All Work**, **Not Started**, **Not Checked**, and
**Finished** in both Assignments and the annotation sidebar. Not Started means no
saved masks or completion records for the selected task. Not Checked includes
partially finished work, changed masks, pending import reviews, and unknown/unscanned status;
the specific status is still shown on each row. Finished includes work explicitly
checked as having no objects present. Alternating row backgrounds separate videos.

**Experiment / setup** filters by the project's existing named imaging setups,
such as `2021 bumblebox` or `2024 rig build`. Choose All experiments to remove this
filter, or No experiment assigned to find ungrouped videos. This is only a view
filter: it does not reassign videos or change calibration. It combines with the
mask, split, search and contributor filters; hidden checkbox selections are cleared.
The assignment table uses the published setup assignments.

**Sort > Recently modified** orders videos newest-first using annotation-file and
annotation-folder modification times in your local working project. The
**Modified (local)** column shows those dates; unavailable dates sort last. It
includes shared masks, frame masks, bounding boxes, completion records and folder
changes from deletions. It excludes original-video dates, extracted-frame dates,
COCO exports and calibration settings. Imports/downloads can change file dates,
so this is not a cross-computer edit audit trail. Dates are read in the background
only when requested, without loading images or masks. Table edits and selections
stay attached to their videos when sorting.

The Masks and Annotation work columns describe the **published annotations**,
over all published frame images. Publish local changes before expecting them in
this table. The assignment confirmation carries the selected mask type as its
task, alongside the contributor and frame range. Opening an assigned video
selects that task in the annotation sidebar. It is guidance, not a restriction
on editing other categories. One contributor still owns the video; this does not
enable concurrent category-specific assignments to the same video.

Mask availability is automatic; completion is not inferred from the existence of
an annotation. Empty instances and bounding-box-only annotations do not count as
masks. Missing/corrupt or unsupported legacy data appear as Unknown, not No masks.
Existing masks initially appear as Not checked. Shared masks count once per video;
frame-specific progress counts the available or assigned frames, not missing
frames from a selective download.

New backups include a sparse summary in the publication manifest. Unchanged video
summaries are reused by source fingerprint. Opening Assignments checks these saved
summaries but does not scan annotation payloads. Missing or stale summaries appear
as **Not scanned**, not Unknown or No masks; this is not a background scan in
progress. Choose **Scan Mask Status** to inspect older backups
from annotation metadata (and legacy mask rasters where needed), without downloading
frame images. Unresolved rows show **Scanning...** during that operation and remain
visible under work filters until results arrive; experiment, split, search, and
assignment filters still apply. **Unknown** after scanning means data could not be
read or interpreted; row tooltips show the reason, and scanning can be retried.
Cancellation or failure restores the previous summaries, never leaves Scanning
displayed, and does not claim the masks are absent.
The explicit scan reports video/frame progress and can be cancelled
after the current file operation; assignment table edits are preserved. Subsequent
filter changes use the in-memory index. Publishing a backup with this app includes
the summary for later sessions; merely inspecting a backup does not modify it.

In **Annotate**, `Hive: Loading...` (or another task label) means the app is checking
**local saved mask status**, not downloading masks or scanning the shared archive.
This scan checks only videos in the current assignment/experiment view and only
the selected **Work on** mask type. It starts with the current video and updates
each row as that video's result becomes available. Changing mask type or widening
the video view schedules the newly needed checks. Shared masks are checked once
per video; missing shared masks still trigger a check for legacy frame-local data.
Cached results are reused within the session only when source metadata matches.
Video navigation remains available while status loads; Mark Finished waits for a
valid status for the current task. The separate instance counter also runs in the
background. It counts the full local project, or assigned videos in a selective
working copy, without decoding mask pixels.

## Compare Local and Shared Work

**Review Local vs Shared Changes...** compares saved annotation files and project
annotation settings against the **exact shared version displayed in Assignments**.
It does not switch to a newer publication halfway through the comparison. Results
are grouped by video, with project-level files in their own group; filters search
by video/file and distinguish **Different**, **Only local**, and **Only shared**.
An undownloaded file is Only shared, never automatically considered deleted.

This is a read-only, file-level comparison, not an upload plan or a mask-pixel
viewer. It does not say which copy is newer, infer conflicts, merge, upload, or
approve annotations. Unsaved canvas edits, extracted image files, original videos,
models, and regenerated COCO exports are excluded. Save local annotation edits
before comparing them. If annotation files change while checking, the comparison
asks for a retry rather than presenting an inconsistent result. The operation is
cancellable after the current file read.

The upload workflow's existing Review Changes still compares with that contributor's
previous publication. Its baseline remains explicitly labeled; it is separate from
the Assignments comparison. Per-mask visual comparisons, per-class local/shared
completion columns, and persistent scan caching for older backups remain future work.

## Contributor Workflow

1. Select your contributor profile. On another computer, use Connect to Lab
   and select the existing shared identity, or import the same exported profile.
   Do not create a second identity with the same name.
2. Authenticate the drive if needed using **Sign In to Drive...** (Linux Kerberos)
   or your system tools. Connect to the same archive root. The path may differ between
   computers, but it must point to the same shared folder identity.
3. Select your project in **My Work**, or open **File > My Assigned Work...**. Choose assigned videos, then
   **Download Assigned Work...**. Review new/updated videos and the incremental
   transfer size. The app chooses a persistent local working folder automatically.
   Later downloads reuse it instead of making numbered copies.
4. The verified copy opens in the **Annotate** workspace in **Assigned Work** mode.
   Edits autosave locally after a brief idle period; **File > Save** is also
   available. Work can continue while the drive is disconnected.
5. Use **Mark Finished** for the assigned mask task. Saved progress uploads automatically
   when connected. Once all required assigned work for a video is finished, a verified
   upload makes it ready for director review. Offline work remains queued locally.
   **Retry Upload** retries paused work; conflicts need director review.

The download popup also has **Review > Active Work**, **Awaiting Review**,
**Accepted**, and **All Assigned**, with counts. It defaults to Active Work.
**On this computer** filters separately for videos needing download/refresh,
already downloaded videos, or unchecked local status. Each row shows its published
review status and its local availability. Mark Finished is local until an upload
is verified. Only the director can move a submitted video to Accepted.

Active videos that are not downloaded, have missing assigned frame images, have
changed assignments, or have newer published video data are preselected. So are
videos shown as **More frames to view**: working copies made before whole videos
were downloaded, which hold only the assigned frame images. Already downloaded
videos are unchecked. Hidden checkbox selections are cleared and never
requested as new downloads. Use **Open Working Copy** to resume the existing copy
without transferring files, or explicitly select downloaded videos to check for
updates. The refresh icon rechecks review and local-copy status.

This overview reads publication/assignment metadata and checks frame-file presence,
not mask contents or all local checksums. Downloaded does not mean finished, approved,
or free of local edits. Missing/unreadable saved copies and multiple older copies
show an explicit status problem rather than being guessed as not downloaded.
The transfer preview still checks local changes and conflicts. It may include
updates to previously downloaded videos outside the current filter to keep the
working copy consistent; unchanged files are not copied again. No local annotations
are overwritten just because a video is shown as needing a refresh.

Assignment status is checked in the background after choosing a profile or opening
a project, and on returning Home. A verified empty result opens a non-modal **No
Work Assigned Yet** notice once per contributor session/shared root, offering
Connect to Lab, Check Again, and Continue Locally. The status remains on Home.
Disconnected/unreadable drives say **Unable to check assignments**, never "no work".
An unconfigured connection or unpublished project has its own setup state. Results
from an older profile/project/drive check are discarded. Directors do not get the
empty-assignment notice for their own project. Roles are per project, not global
properties of the exported profile.

Reopen this local copy through **My Work** or **Recent Projects** on subsequent
sessions. Use **Download Assigned Work** again to add assignments or refresh clean
local videos. Already downloaded, unchanged files are not copied again. A
different active contributor cannot edit or publish this copy.

On Linux, new copies live under `$XDG_DATA_HOME/BeeWhere/assigned-work`, defaulting
to `~/.local/share/BeeWhere/assigned-work`, keyed by shared-root, project, and
contributor IDs. This is persistent data, not a disposable cache, and is outside
the application checkout. The download preview shows the actual folder. Project
or contributor renames do not create another copy. Each computer has its own copy.
Images and annotations still need local storage; this is not remote streaming.

If older downloaded copies are known in Recent Projects, the app asks which one
to keep using and remembers that choice. It does **not** choose by timestamp,
merge competing masks, move, or delete the other folders. If work is split across
copies, retain all of them and ask the director to compare/import their changes.
An older copy not listed in Recents can be opened first, then adopted on download.
A remembered copy that is unavailable is an error, not permission to silently
create another folder. Reconnect/restore that folder before continuing.

Project Home offers **Open Selected Project** and **Download Assigned Work**. See
[workspaces.md](workspaces.md) for startup preferences and save/upload indicators.

## Storage and Scope

- Every published frame image of an assigned video is downloaded, whichever frames
  are assigned, so the assigned frames can be judged in context: play the video or
  step to neighbouring frames to see what moves. Frames outside the assignment are
  **view only**. They are listed in italics as *View only*, the canvas shows a
  *View only* label on them, editing tools do nothing there, and nothing on them is
  saved or uploaded. Opening a video starts on an assigned frame, and **Next
  unfinished** skips view-only frames. No original videos, models, training
  outputs, or tracking sequences are downloaded.
- The annotation policy and other project settings are copied unchanged. Settings other
  than the annotation policy (for example keypoints) are refreshed by later downloads.
  Existing annotations for the selected videos are included for every frame, so
  shared masks and instance-ID allocation remain intact and the view-only frames
  show their published masks.
  Their size is included in the estimate; selecting very long, densely annotated
  videos can still consume substantial space.
- Only assigned frame annotations and the selected videos' shared masks can be
  published. **A shared-video mask still applies to the entire video**, including
  its view-only frames. The normal category policy guidance remains visible.
- Setup, imports, calibration, split changes, and training/export are coordinator
  tasks. Policy can be reviewed but not edited in an assigned copy.
- Publishing uploads new/changed annotation objects and a complete manifest
  referencing existing remote files. Files absent from the local working copy
  are preserved remotely, not treated as deletions. Explicit deletions of editable
  local annotation files do propagate in the new version; earlier versions remain.
- Original train/validation selections and other full-video metadata are retained.
  Only the instance-ID counter can be updated by assigned work.
- This does not provide streaming images, automatic cache eviction, or remote
  garbage collection. Downloaded media remain on the local disk. Publish and
  verify work with the coordinator before manually retiring an old working copy.

### Incremental Upload Checks

**Upload Assigned Annotations** carries unchanged remote file references forward
from the published manifest without scanning every stored object. It still checks
project/assignment conflicts and known backup damage, and verifies every newly
uploaded content object (or existing object being reused for changed content).
Missing local annotations remain explicit deletions; undownloaded remote files
remain in the new version.

The completion message counts uploaded file contents and their associated videos,
not all assigned or downloaded videos. Identical contents used by multiple videos
are transferred once. Deletions or reuse of already-stored content are reported
as published changes when no new file uploads are needed.

The first upload for a working copy in an app session reads its local files to
compute checksums. Later uploads reuse checksums only when size, modification
time, change time, device, and inode match. Local inventories are still checked
for additions, deletions and concurrent edits before publishing. The cache holds
only the last working copy's metadata/checksums in memory, not image/mask pixels;
it is never saved to the project or trusted across application restarts.

Progress distinguishes **Checking local file metadata**, **Reading local file
contents**, and **Keeping unchanged published file references**. A repeated
one-mask upload no longer visits every unrelated stored file. Manifest processing
still scales with project size, and older backups without current mask summaries
may need annotation-summary reads.

This routine upload is **not a backup integrity check**. Unknown missing,
truncated, linked, or same-size damaged unchanged objects may be discovered only
on download/restore or through **File > Check Backup Integrity...**. Known damage
still blocks publication until repaired and rechecked. Full-project backup
publication retains its separate presence/size checks; this change applies to
assigned-work uploads.

## Automatic Intake

On the director's computer, work that contributors upload on their assigned videos
is copied into the full project by itself, finished or not. Nothing has to be
submitted first and there is nothing to click.

- **When.** About every two minutes while the project is open and the shared folder
  is reachable, the app checks whether anyone has published. Only then does it
  compare files, in the background. Copying waits until nothing is being drawn or
  saved and no review is open, and shows a short progress dialog while it runs.
- **What.** Each contributor's latest publication, for the frames and video-wide
  masks of their assignments: the same files a review loads. Other videos,
  unassigned frames and project settings are not touched. An assigned frame image
  this project lacks is copied; an image that differs stops that video.
- **Never over your own changes.** If a video's assigned annotations were changed
  here since their last version arrived, the video is skipped and listed under
  **Project > Shared Work Intake...**, with two choices. **Use Their Version**
  replaces yours, which goes to Local Rollback History. **Keep Mine** leaves it,
  and asks again only when they upload again. An open, unapproved review is left
  alone as well. A version you accepted, including corrections you published with
  the approval, is replaced only by work they did after downloading it.
- **Reversible.** Every copy goes through the same verified, journalled update as a
  review and leaves a rollback bundle. Only the newest 30 intake bundles are kept;
  an older one holds a superseded published version, which stays in the shared folder.
- **Held until accepted.** Frames a contributor really changed, and video-wide masks
  they changed, are held: COCO export leaves them out and says how many, and
  training refuses an older cached export that contains them. A frame they only
  opened is not held (opening re-saves files without changing an annotation), and
  a held nest mask does not hold the video's bee frames. Accepting the work
  releases it.
- **Accepting.** **Review Submitted Work** works as before, and usually opens
  without a comparison step because the submitted version is already here. For
  submitted videos you have not changed, **Accept Selected** in the intake window
  accepts several at once. **Stop Holding** releases work without accepting it.
- **Off switch.** The checkbox at the top of the intake window, for that computer.

Intake does not submit anything for a contributor and does not merge two people's
edits. It does not advance this copy's shared history either: a full-project backup
still follows the usual update workflow.

Automatic submission needs a mask task, so every new assignment must name one.
**Select Without Task (N)** in Assignments checks the older assignments that have
none; assign them again with a task. That retires the old assignment, so the
contributor downloads the new one before their uploads resume.

## Review

The coordinator opens the **Assignments** workspace (also reachable through
**Project > Video Assignments**) to see:

| Status | Meaning |
| --- | --- |
| Assigned | Not yet downloaded or published under this assignment. |
| In Progress | Downloaded, or saved work has been published without submission. |
| Ready for Review | The contributor submitted the assigned frames. |
| Accepted | The coordinator accepted that exact submission. |
| Changed Since Submission | Later published changes affected this video. Review again. |

Local unsent edits cannot be seen remotely. These statuses describe published
work, except the initial download's In Progress indication.

In the annotation sidebar, **Review** separates locally available assignments:

- **Active Work** (default): Assigned, In Progress, Changed Since Submission,
  changed assignments needing attention, and work whose review status is not yet known.
- **Awaiting Review**: submitted videos marked Ready for Review.
- **Accepted**: submissions accepted by the director.
- **All Assigned**: every locally available assignment, regardless of review status.

These views appear automatically in selective working copies, and in full projects
when **Only my assigned videos** is checked. Counts refer to those local assignments;
experiment and mask-completion filters can narrow the list further. The current
canvas stays unchanged when a review filter hides its video from the list.
Submitting or accepting work does not remove its assignment, lock editing, or delete files.

Review status is checked in the background when opening assigned work, after an
upload, every minute while these controls are visible, and using the refresh icon
next to **Review**. It reads publication metadata, not every image or mask. Each
published version's listing is read once per app session, the first time it is seen;
later checks read only small pointer files unless someone has published since. A check
never starts in the middle of a brush stroke. If the
drive cannot be checked, the status is explicitly unavailable and unchecked work
stays accessible in Active Work and All Assigned. Unsaved or saved-but-unuploaded
edits do not change this published status until the automatic upload succeeds.

**Show > Finished** remains a separate, local, per-mask-task completion filter.
In assigned copies, completing every required frame for the assigned task queues
automatic submission. Other mask types are not required. Shared-video tasks need
one shared completion. Unknown tasks or outstanding import reviews block automatic
submission. Full-project backups and exceptional File-menu manual submissions
remain explicit. See [automatic work and computer reports](workspaces.md#automatic-assigned-work-and-computer-reports).

Click **N ready for review** on Home or in the header, or use **Project > Review
Submitted Work...**. The first submission opens automatically in the annotation
editor. A **Review Submissions** sidebar replaces the normal project-video browser
and lists only published submissions awaiting review, with contributor, assigned
task, and frame count. Selecting another entry opens that submission directly;
there is no separate Open for Review step. An unavailable drive is reported as
unavailable, not as an empty queue. If entry is cancelled or fails, the previous
view remains available rather than showing an unrelated video as a review.
Queue discovery reads published assignment receipts, not image/mask payloads.
Its progress lists only submitted candidates, not every assigned colony/video.
While focused review is active, the local mask-summary scanner is limited to the
current review video; it returns to the normal browser scope on exit.

When opening a submission, the app saves current edits, verifies the selected
publication and images, and loads only its
assigned frame annotations and video-wide masks into the director's local project.
Missing assigned images can be copied. Differing source images or annotation
scope/label-meaning policies still stop the update. Independent local annotation
edits instead open **Resolve Annotation Conflict** with side-by-side local and
submitted overlays on the same verified image. Zoom/pan are linked; choose a frame,
mask category, and opacity for inspection. The file-details expander also exposes
metadata/completion-record conflicts that may have identical-looking masks.

Neither version is selected by default. Choose **Keep local annotations** or
**Use submitted annotations**, then **Use Selection and Review**. This selects a
complete version for all annotation types on the assigned frames and shared-video
masks, including their metadata and completion records. It is **not** a per-instance
or per-category merge; the Show filter changes only the preview. Unassigned frame
files and other videos are untouched. The normal editor then opens for final edits,
and approval is still separate. Cancelling does not replace local files.

The original affected local files are retained in **File > Local Rollback History**,
including when the local version is chosen, and the submitted version remains in
its immutable published backup. The choice is saved in the local review state and
the eventual approval receipt. Files and submission freshness are rechecked after
comparison, so concurrent changes require reopening it.
Other videos and unassigned frame annotations are not replaced. Reopening the same
unfinished review preserves local corrections. If a newer submission supersedes an
unfinished review, its saved corrections become the local side of the comparison;
nothing is overwritten automatically.

The normal annotation editor shows the assigned frames with their source-video
frame numbers. Masks for the assigned task are made visible. Inspect each frame
and make corrections with the usual tools. Shared-mask changes still affect the
whole video. **Approve & Next** saves and publishes corrections for the reviewed
frames/shared masks, records the exact original submission and reviewer, removes
that submission from the queue, and opens the next item. Approval is an explicit
confirmation that all assigned frames and shared masks have been inspected; it
does not infer inspection from opening a frame. **Exit Review** (or closing the
sidebar) leaves saved corrections locally without approving and returns to the
previous project view, video, and frame. Completing the final submission also
exits review. Project-video navigation is unavailable until review is exited.

Approval and corrected geometry are stored in one immutable publication and become
visible together. Publication rechecks assignment identity, policy, original images,
and submission freshness. Concurrent changes to this video block approval; uploads
to unrelated videos are retained. Only the reviewed annotations and instance-ID
counter are uploaded, not unrelated local changes or the complete local dataset.
Local sync ancestry is not advanced as though all remote changes had been downloaded;
the normal shared-update workflow is still needed before a later full-project backup
when other shared work has changed. Rolling back local review files does not undo
an already published approval.

Use the same updated app on director and contributor computers: older versions do
not understand corrected-review receipts and can report Changed Since Submission
instead of Accepted. The older **Review Shared Updates > Accept Reviewed
Submission...** route remains available for accepting an unmodified submission;
that button still requires an exact local match. Students publishing different
assigned videos do not need to download each other's frames.

An unchanged repeat publication retains Accepted status. Further annotation edits
invalidate completion and return the video to In Progress until finished again
(the exceptional manual submit command can also resubmit). Acceptance is a
collaboration status, not a substitute for pending imported-frame reviews or a
new automatic training-eligibility rule; the existing training/export checks still
apply in the full project.

## Conflicts and Recovery

One contributor owns each video assignment, even if only some frames are assigned.
Two people should not edit the same video's shared masks concurrently.

Reassigning a video or changing its assigned frame range or mask task retires the old assignment.
Its local files remain intact. Until the working copy downloads the new assignment,
its uploads are refused and the changed videos are left out of My Work.

Downloading takes a changed assignment when the local video has no unpublished
changes. When it does have them, the download still goes through if the published
video itself is unchanged, the mask task is the same, and **every frame with
unpublished work is still assigned**. Adding frames therefore never needs the
student to upload first; their unpublished work is kept and uploads resume. Taking
away a frame that has unpublished work, or changing the mask task over unpublished
work, is refused with a message naming the frame or the task; nothing is
overwritten. Assign that frame again, or restore the task, and the download goes
through. Because the whole video is always downloaded for viewing, an assignment
does not need to grow just so that someone can see the other frames.

Incremental downloads include existing active assignments as well as the new
selection. They preserve local edits when the published video is unchanged, and
update clean videos when shared annotations change. If both sides changed any
part of the same video, the whole update stops: mask PNGs and annotation JSONs
are not merged file by file. A changed **annotation policy** (a category's scope or
meaning) also requires director review, because saved annotations are read through it.
Other project-wide settings do not: keypoint settings and the rest of
`annotations/project.json`, `annotations/imaging_setups.json` (each video's
imaging setup and scale calibration, which changes whenever the director adds
videos), and `annotations/training_review.json` (the director's bee training
review queue). Outstanding work keeps uploading, and a working copy takes the latest
version of those files with its next download. A simultaneous change after the preview requires a fresh check.
Reassigned videos are retained on disk, removed from active work, and excluded
from uploads when downloading other current assignments. They are never deleted
automatically; unpublished retained work still needs director review.

Publishing also stops if someone else changed any part of the assigned video, or
changed the annotation policy after the download. This includes two computers
using the same contributor profile on the same video. It does not choose a winner
or merge masks automatically. Keep both working copies and ask the coordinator to
compare/import the intended annotations into the full project, then issue fresh
assignments. **Do not delete `.assigned-work.json` to force a full backup.**

New downloads are verified in staging before opening. Updates of existing copies
stage and verify changed files, retain a rollback bundle, and use the normal local
update journal. Cancellation before replacement leaves the old copy unchanged;
an interrupted replacement must be recovered on reopening before editing. The
GUI saves pending edits and pauses preloading/autosaving during the operation,
then discards old mask caches before reopening the same path. Use **File > Local
Rollback History** to undo an update only if no newer edits have been made.
Updated copies use assigned-work record format 2; older apps must be upgraded
before opening them.

Upload cancellation
leaves local edits saved. If an upload finished but its final local receipt could
not be written, the next Upload Assigned Annotations recovers that receipt before checking new
edits. After a process crash, the existing sync lock may still require the manual
checks described in [project sync recovery](project_sync.md#connection-failures-and-recovery).

Contributor IDs and assignment checks are workflow protection, not authentication
or filesystem permissions. Anyone with write access to the shared folder could
alter its files. Keep independent backups and appropriate shared-drive permissions.

## Testing

`scripts/test_annotation_work.py` and `scripts/test_annotation_work_gui.py` cover
category filters, exact mask completion signatures, reviewed absence, shared masks,
import-review independence, sparse-frame navigation, and completion publication
without removing undownloaded files.

`scripts/test_assigned_work.py` and `scripts/test_assigned_work_gui.py` exercise
selective download, normal GUI saves, identity and scope guards, independent-video
publications, stale/same-video conflicts, review acceptance, cancellation, storage
failure, damaged downloads, and interrupted publication receipts using temporary
projects. No real research-drive projects are modified by these tests.

`scripts/test_assigned_upload.py` covers session checksum reuse, same-size edits,
atomic replacement, deletions, concurrent edits, upload verification, and the
separation between routine publishing and integrity checks. Its 28,000-reference
fixture rejects per-file probes of unchanged remote media or virtual compact
project paths.
