"""Whether a project already holds what was published after its recorded starting point.

A full publish (``sync_project`` in core/project_sync.py) records, per contributor, the published
versions the project started from (``annotations/.project-sync-state.json``), and refuses to publish
once the shared drive has moved on: publishing over versions this copy has not seen would undo them.

A director's project takes contributors' work in without a full publish. Automatic intake
(core/intake.py) copies their uploads, and approving a review (core/submission_review.py) publishes
the reviewed video. Neither moves that record, and students upload all the time, so until 2026-12-06
a director could not publish at all once anyone had uploaded.

``settled_heads`` decides from content whether the newer versions are already held here. Every file
that differs between the recorded starting version and the current published version must be:
  - the same here; or
  - the version intake last took in for that video, which the director may have edited since; or
  - the version the director approved in a review of that video, edited since or not; or
  - for a video's ``video_metadata.json``, merged key by key: each key they changed is the same here,
    and instance IDs (``max_mask_id``) only grow; or
  - the settings file this project itself published with a keypoint-settings publish
    (core/settings_publication.py), edited here since or not.
Anything else is work that publishing would undo, and the publish is refused, naming it.
"""

from __future__ import annotations

import json
from pathlib import Path

from core.assigned_work import _annotation_video, _editable
from core.project_delta import file_record
from core.project_sync import SyncConflictError, _require_current_heads, snapshot_file
from core.project_update import PublishedProject, _base_snapshot

LISTED = 8  # files named in a refusal


def _metadata_video(name):
    parts = name.split('/')
    return parts[1] if len(parts) == 3 and parts[0] == 'frames' and parts[2] == 'video_metadata.json' else None


def _published_json(snapshot, name):
    files = snapshot['manifest']['files']
    if name not in files:
        return {}
    return json.loads(snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name).read_bytes())


def _metadata_merged(name, base, current, local_path):
    """Whether this copy's video metadata keeps every change published since the starting version."""
    if not local_path.is_file():
        return False
    ours, theirs, before = json.loads(local_path.read_bytes()), _published_json(current, name), _published_json(base, name)
    for key in theirs.keys() | before.keys():
        if theirs.get(key) == before.get(key) or ours.get(key) == theirs.get(key):
            continue
        if (key == 'max_mask_id' and type(ours.get(key)) is int and type(theirs.get(key)) is int
                and ours[key] >= theirs[key]):
            continue  # IDs only grow; intake keeps the larger
        return False
    return True


def _covers(name, video, assignment):
    """Whether a file belongs to an assignment of the video (its frames, or video-wide)."""
    return _editable(name, {video: {'frames': list(assignment.get('frames') or [])}})


def _taken_in(name, theirs, video, intake, review):
    """Whether intake or an approved review brought in exactly this published version of the file."""
    record = intake.get(video) or {}
    if isinstance(record.get('files'), dict) and _covers(name, video, record):
        if record['files'].get(name) == theirs:
            return True
    if (review.get('approved') and isinstance(review.get('local_baseline'), dict)
            and _covers(name, video, review.get('assignment') or {})):
        if review['local_baseline'].get(name) == theirs:
            return True
    return False


def _video_of(name):
    parts = name.split('/')
    return _annotation_video(name) or (parts[1] if len(parts) == 3 and parts[0] == 'frames' else None)


def _moved_forward(view, contributor, stored, head):
    """Whether a contributor's published head is their recorded revision or a later one in their history.

    Revisions are named by UTC time to the second, then random letters, and each new one names the
    contributor's previous head as a parent, so a later second means a later revision. Within the same
    second, the history is followed.
    """
    if head == stored:
        return True
    if head is None or head[:15] < stored[:15]:
        return False
    if head[:15] > stored[:15]:
        return True
    reference = head
    for _ in range(1000):
        parent = view.snapshot((contributor, reference), metadata_only=True)['parents'].get(contributor)
        if parent == stored:
            return True
        if parent is None or parent[:15] < stored[:15]:
            return False
        reference = parent
    return False


def unsettled_files(project, view, stored, heads):
    """Files published after the version `stored` names that this project does not hold, as {name: video}.

    None when the published history cannot be compared (no single starting or current version, or a
    contributor's recorded version is newer than, or missing from, what is published).
    """
    from core.intake import read_state
    from core.submission_review import _state
    if not stored or not all(_moved_forward(view, contributor, revision, heads.get(contributor))
                             for contributor, revision in stored.items()):
        return None
    try:
        base = _base_snapshot(view, {'heads': stored})
        current = _base_snapshot(view, {'heads': heads})
    except ValueError:
        return None
    before, after = base['manifest']['files'], current['manifest']['files']
    try:
        intake = read_state(project)['videos']
    except ValueError:
        intake = {}
    from core.settings_publication import own_published_settings
    own_settings = own_published_settings(project, view.project_id, view.configuration['root_id'])
    reviews = {}
    missing = {}
    for name in sorted(before.keys() | after.keys()):
        theirs = after.get(name)
        if before.get(name) == theirs:
            continue
        path = project / name
        if file_record(path) == theirs:
            continue
        if theirs is not None and own_settings.get(name) == theirs:
            continue  # published from this very project; a full publish replaces it with the local file
        video = _annotation_video(name)
        if video is not None:
            if video not in reviews:
                reviews[video] = _state(project, video)
            if _taken_in(name, theirs, video, intake, reviews[video]):
                continue
        else:
            video = _metadata_video(name)
            if video is not None and theirs is not None and _metadata_merged(name, base, current, path):
                continue
        missing[name] = _video_of(name)
    return missing


def settled_heads(project, configuration, heads, stored):
    """The published heads, when this project holds everything published since `stored`.

    Raises SyncConflictError otherwise, naming what it lacks. `stored` is the recorded starting point.
    """
    if heads == stored:
        return dict(heads)
    project = Path(project).resolve()
    missing = unsettled_files(project, PublishedProject(project, configuration), stored, heads)
    if missing is None:
        _require_current_heads(heads, stored)  # the general refusal: nothing to compare against
    if missing:
        videos = sorted({video for video in missing.values() if video})
        listed = '\n'.join('  ' + name for name in list(missing)[:LISTED])
        more = f'\n  and {len(missing) - LISTED} more' if len(missing) > LISTED else ''
        raise SyncConflictError(
            f'{len(missing)} published file{"s" if len(missing) != 1 else ""} from after this project\'s last '
            f'full publish {"are" if len(missing) != 1 else "is"} not in it, so publishing would undo '
            f'{"them" if len(missing) != 1 else "it"}' + (f' (videos: {", ".join(videos[:LISTED])})' if videos else '')
            + ':\n' + listed + more + '\n\nTake that work in first: Project > Shared Work Intake... lists videos it '
            'skipped, and a submitted video can be reviewed and approved. Nothing was published.')
    return dict(heads)
