"""Video assignments and small local workspaces with guarded annotation-only publishing.

Assignments are workflow controls, not authenticated access control. Publications
remain complete manifests: omitted local files are never interpreted as deletions.
"""

from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading
from uuid import uuid4

from core.contributors import contributor_profile, utc_now
from core.project_delta import bytes_record, file_record
from core.project_sync import (
    WORK_STATE, PROJECT_MARKER, LOCATION_MARKERS, SyncConflictError,
    _read_json, _write_json, _safe_child, _uuid, _digest, _inventory,
    _clone_or_copy, _sync_location, object_path, snapshot_file,
    require_no_update, require_working_project,
)
from core.project_update import ManifestCache, PublishedProject, _base_snapshot

ASSIGNMENTS = 'assignments.json'
ANNOTATION_KINDS = ('json', 'png', 'bbox', 'work')


def _video(value):
    if not isinstance(value, str) or not value or Path(value).name != value or value.startswith('.') or '\\' in value:
        raise ValueError('Invalid video identifier.')
    return value


def workspace(project):
    if not project:
        return None
    path = _safe_child(Path(project), 'annotations/' + WORK_STATE)
    if not path.exists():
        return None
    state = _read_json(path)
    if state.get('format') not in (1, 2) or state.get('kind') != 'assigned-work':
        raise ValueError('Unsupported assigned-work record. Keep this copy and update the app.')
    _uuid(state['project_id'])
    _uuid(state['contributor']['id'])
    _uuid(state['workspace_id'])
    identity = _read_json(_safe_child(Path(project), 'annotations/' + PROJECT_MARKER))
    retained = state.get('retained_assignments', {})
    if (identity.get('project_id') != state['project_id'] or
            not (state['assignments'] or retained) or state['assignments'].keys() & retained.keys()):
        raise ValueError('Assigned-work identity does not match this project.')
    for video, assignment in {**retained, **state['assignments']}.items():
        from core.annotation_work import task_categories
        task_categories(assignment.get('task'))
        _video(video)
        _uuid(assignment['id'])
        if not assignment['frames'] or any(type(i) is not int or i < 0 for i in assignment['frames']):
            raise ValueError('Invalid assigned frames.')
    return state


def require_contributor(project, contributor):
    state = workspace(project)
    if state and (not contributor or state['contributor']['id'] != contributor['id']):
        raise ValueError('This working copy belongs to ' + state['contributor']['name'] +
                         '. Select/import that contributor profile or download your own assignments.')
    return state


def require_full_project(project):
    if workspace(project):
        raise ValueError('Project setup, imports, training, and split changes belong in the coordinator\'s full project.')


def require_assigned_frame(project, contributor, video, frame=None):
    if project:
        require_no_update(project)
    state = require_contributor(project, contributor)
    if state and (video not in state['assignments'] or
                  (frame is not None and frame not in state['assignments'][video]['frames'])):
        raise ValueError('This frame is outside your assigned work.')


def _annotation_video(name):
    # Names are normalized POSIX paths (project inventories and validated manifests), and
    # this runs for every file of every published version, so avoid building Path objects.
    parts = name.split('/')
    if len(parts) == 4 and parts[0] == 'annotations' and parts[1] in ANNOTATION_KINDS:
        return parts[2]
    return None


def _frame(name):
    match = re.fullmatch(r'frame_(\d+)(?:_[^.]+)?\.(jpg|png|json)', Path(name).name)
    return int(match[1]) if match else None


def _editable(name, assignments):
    video = _annotation_video(name)
    if video not in assignments:
        return False
    filename = Path(name).name
    return (filename == 'video_annotations.json' or
            (Path(name).parts[1] == 'work' and filename == 'video_work.json') or
            bool(re.fullmatch(r'video_annotations(?:_[A-Za-z0-9_]+)?\.png', filename)) or
            _frame(name) in assignments[video]['frames'])


def _video_files(files, video):
    return {name: record for name, record in files.items()
            if _annotation_video(name) == video or name.startswith('frames/' + video + '/') or
            (name.startswith('input_data/') and Path(name).stem == video)}


def _files_digest(files):
    return bytes_record(json.dumps(files, sort_keys=True).encode())['sha256']


def video_digest(files, video):
    return _files_digest(_video_files(files, video))


_NO_FILES_DIGEST = _files_digest({})


def _video_digests(files):
    """video_digest() for every video of a version, in one pass over its files."""
    groups = {}
    for name, record in files.items():
        video = _annotation_video(name)
        if video is None:
            if name.startswith('frames/'):
                parts = name.split('/')
                video = parts[1] if len(parts) > 2 else None
            elif name.startswith('input_data/'):
                video = Path(name).stem
        if video is not None:
            groups.setdefault(video, {})[name] = record
    return {video: _files_digest(group) for video, group in groups.items()}


# A published version never changes, and review status needs very little of it. Keeping
# that little for the life of the process means a status check reads a multi-megabyte
# manifest only for a version it has not seen, instead of every version on every check.
_VERSION_FACTS = OrderedDict()
_VERSION_FACTS_LIMIT = 256
_VERSION_FACTS_LOCK = threading.Lock()


def _version_facts(view, reference):
    """The parts of one published version that assignment status depends on."""
    reference = tuple(reference)
    key = (view.configuration['root_id'], view.project_id) + reference
    with _VERSION_FACTS_LOCK:
        facts = _VERSION_FACTS.get(key)
        if facts is not None:
            _VERSION_FACTS.move_to_end(key)
            return facts
    already_loaded = (reference, False) in view.cache
    snapshot = view.snapshot(reference)  # Fully validated the first time it is seen.
    manifest = snapshot['manifest']
    facts = {'reference': reference, 'parents': dict(snapshot['parents']),
             'assigned_work': deepcopy(manifest.get('assigned_work', {})),
             'submission_reviews': deepcopy(manifest.get('submission_reviews', {})),
             'video_digests': _video_digests(manifest['files'])}
    if not already_loaded:
        view.cache.pop((reference, False), None)  # Do not hold whole histories in memory.
    with _VERSION_FACTS_LOCK:
        _VERSION_FACTS[key] = facts
        while len(_VERSION_FACTS) > _VERSION_FACTS_LIMIT:
            _VERSION_FACTS.popitem(last=False)
    return facts


def _current_reference(view, heads):
    """The published head that includes every other head (the rule _base_snapshot uses)."""
    candidates = []
    for reference in heads.items():
        covered = dict(_version_facts(view, reference)['parents'])
        covered[reference[0]] = reference[1]
        if covered == heads:
            candidates.append(reference)
    if len(candidates) != 1:
        raise ValueError('The starting snapshot is ambiguous. Use a verified local copy; automatic updating is unsafe.')
    return candidates[0]


def _review_receipt_matches(receipt, entry, revision, submitted_digest, reviewed_digest):
    return bool(receipt and receipt.get('assignment_id') == entry['id'] and
                receipt.get('submission') == [entry['contributor']['id'], revision] and
                receipt.get('submitted_digest') == submitted_digest and
                receipt.get('reviewed_digest') == reviewed_digest)


def reviewed_submission(manifest, entry, revision, original_files):
    """Approval and corrected geometry are published in the same immutable version."""
    return _review_receipt_matches(
        manifest.get('submission_reviews', {}).get(entry['video'], {}), entry, revision,
        video_digest(original_files, entry['video']), video_digest(manifest['files'], entry['video']))


def _global_files(files):
    return {name: record for name, record in files.items()
            if name.startswith('annotations/') and _annotation_video(name) is None}


# Project-wide files that describe videos, or hold the coordinator's own queues, rather than
# how to annotate: which imaging setup each video came from and each setup's scale
# calibration, and the bee training review queue. The coordinator changes them in the
# ordinary course of work (adding videos, reviewing training candidates), contributors
# cannot edit them, and no assigned annotation depends on them, so contributor copies take
# the latest version instead of stopping. The training review queue was missing here until
# 2026-12-15: the first full publish that contained it (2026-12-08) stopped the uploads and
# downloads of every assigned copy made before it.
SHARED_METADATA = frozenset({'annotations/imaging_setups.json', 'annotations/training_review.json'})
PROJECT_SETTINGS = 'annotations/project.json'
# What a working copy with no local changes to them takes from the latest version.
REFRESHED_SETTINGS = SHARED_METADATA | {PROJECT_SETTINGS}


def _policy_files(files):
    """Project-wide files whose change means outstanding assigned work needs review."""
    return {name: record for name, record in _global_files(files).items() if name not in SHARED_METADATA}


def _policy_changed(base, current):
    """Must outstanding assigned work be reviewed before it syncs with `current`?

    Saved annotations are read through the annotation policy (each category's scope and
    meaning), so a change to it, or to any other project-wide file, stops assigned work
    for coordinator review. Other project settings, such as keypoints, do not change what
    existing annotations mean: a working copy takes them with its next download.
    """
    before, incoming = base['manifest']['files'], current['manifest']['files']
    strict = lambda files: {n: r for n, r in _policy_files(files).items() if n != PROJECT_SETTINGS}
    if strict(before) != strict(incoming):
        return True
    if before.get(PROJECT_SETTINGS) == incoming.get(PROJECT_SETTINGS):
        return False
    if PROJECT_SETTINGS not in before or PROJECT_SETTINGS not in incoming:
        return True
    from core.annotation_policy import policy_signature
    try:
        return (policy_signature(_verified_json(base, PROJECT_SETTINGS)) !=
                policy_signature(_verified_json(current, PROJECT_SETTINGS)))
    except (ValueError, KeyError, TypeError, AttributeError):
        return True  # A policy this app cannot read is not known to be unchanged.


def _verified_json(snapshot, name):
    path = snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name)
    if file_record(path) != snapshot['manifest']['files'][name]:
        raise ValueError('Published metadata is missing or damaged: ' + name)
    return _read_json(path)


def latest_snapshot(view):
    heads = view.heads()
    return _base_snapshot(view, {'heads': heads}), heads


def catalog(snapshot, *, include_work=False, progress=lambda message: None, cancelled=lambda: False):
    """List published videos without scanning annotation payloads.

    Optional mask status uses only fingerprint-validated, already published summaries.
    Missing or stale summaries require an explicit annotation scan.
    """
    from core.annotation_work import published_index
    from core.video_browsing import experiment_assignments
    files = snapshot['manifest']['files']
    if any(name.startswith(('annotations/pkl/', 'annotations/frames/')) for name in files):
        raise ValueError('Assigned work requires current PNG/JSON annotations, not legacy pickle files.')
    result = {}
    input_splits = {}
    setups_file = 'annotations/imaging_setups.json'
    experiments = experiment_assignments(_verified_json(snapshot, setups_file)) if setups_file in files else {}
    for name, record in files.items():
        parts = Path(name).parts
        if len(parts) >= 3 and parts[0] == 'input_data':
            input_splits.setdefault(Path(name).stem, set()).add(parts[1])
        if len(parts) == 3 and parts[0] == 'frames' and re.fullmatch(r'frame_\d+\.jpg', parts[2]):
            video = _video(parts[1])
            entry = result.setdefault(video, {'frames': [], 'bytes': 0})
            entry['frames'].append(_frame(name))
            entry['bytes'] += record['size']
    for position, (video, entry) in enumerate(result.items(), 1):
        if cancelled():
            raise InterruptedError('Assignment check cancelled')
        if position == 1 or position % 25 == 0:
            progress(f'Reading published video metadata: {position}/{len(result)}')
        entry['frames'].sort()
        meta_name = f'frames/{video}/video_metadata.json'
        meta = _verified_json(snapshot, meta_name) if meta_name in files else {}
        splits = input_splits.get(video, set())
        split = next(iter(splits)) if len(splits) == 1 else meta.get('split')
        if len(splits) > 1 or split not in ('train', 'val', 'test', 'inference'):
            raise ValueError('Publish valid split metadata for video ' + video + ' before assigning it.')
        entry['split'] = split
        entry['metadata'] = meta
        entry['experiment'] = experiments.get(video)
    if include_work:
        progress('Checking saved mask-status summaries...')
        index = published_index(snapshot, cached_only=True, cancelled=cancelled)
        for video, entry in result.items():
            entry['annotation_work'] = index['videos'].get(video)
    return result


def parse_frames(text, available):
    if text.strip().lower() in ('all', ''):
        return sorted(available)
    result = set()
    for part in text.split(','):
        match = re.fullmatch(r'\s*(\d+)(?:\s*-\s*(\d+))?\s*', part)
        if not match:
            raise ValueError('Use All, frame numbers, or ranges such as 0,5-10.')
        start, end = int(match[1]), int(match[2] or match[1])
        if start > end or end - start > 1000000:
            raise ValueError('Invalid frame range.')
        result.update(range(start, end + 1))
    if not result or not result <= set(available):
        raise ValueError('Some requested frames are not in the published project.')
    return sorted(result)


TITLE_LIMIT = 120


def assignment_title(value):
    """An assignment's title, such as 'Nest maps to finish (2021 colonies)', tidied; None for no title.

    A title names a batch of work for people. It is not part of what makes an assignment: setting or changing
    it keeps the assignment's id, so a contributor's copy and unpublished edits are not disturbed."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('An assignment title must be text.')
    title = ' '.join(value.split())
    if len(title) > TITLE_LIMIT:
        raise ValueError(f'Keep assignment titles to {TITLE_LIMIT} characters.')
    return title or None


def read_assignments(view):
    path = _safe_child(view.home, ASSIGNMENTS)
    if not path.exists():
        return {'format': 1, 'project_id': view.project_id, 'revision': None, 'coordinator': None, 'videos': {}}
    data = _read_json(path)
    if data.get('format') != 1 or data.get('project_id') != view.project_id:
        raise ValueError('Assignment metadata does not match the project.')
    for video, entry in data['videos'].items():
        from core.annotation_work import task_categories
        task_categories(entry.get('task'))
        _video(video)
        _uuid(entry['id'])
        _uuid(entry['contributor']['id'])
        if not entry['frames'] or any(type(i) is not int or i < 0 for i in entry['frames']):
            raise ValueError('Invalid assignment frame list.')
        if entry.get('title') is not None and not isinstance(entry['title'], str):
            raise ValueError('Invalid assignment title.')
    project_members(data)
    return data


def project_members(data):
    """Read an additive roster, including directors/assignees from older versions."""
    members = {}
    stored = data.get('members', {})
    if not isinstance(stored, dict):
        raise ValueError('Invalid project contributor roster.')
    candidates = list(stored.values()) + [entry['contributor'] for entry in data['videos'].values()]
    if data.get('coordinator'):
        candidates.append(data['coordinator'])
    for value in candidates:
        profile = contributor_profile(dict(value, format=1, kind='bumblebox-contributor'))
        person = {key: profile[key] for key in ('id', 'name')}
        if person['id'] in members and members[person['id']] != person:
            raise ValueError('A contributor ID has conflicting names in the project roster.')
        members[person['id']] = person
    if any(identity != value['id'] for identity, value in stored.items()):
        raise ValueError('Project roster keys must match contributor IDs.')
    return members


def add_project_member(project, configuration, contributor, member, expected_revision):
    """Only the director may enroll a person; this does not assign videos or switch identity."""
    require_full_project(project)
    profile = contributor_profile(dict(member, format=1, kind='bumblebox-contributor'))
    with _sync_location(Path(project).resolve(), configuration, contributor):
        view = PublishedProject(project, configuration)
        current = read_assignments(view)
        if not current['coordinator'] or current['coordinator']['id'] != contributor['id']:
            raise ValueError('Only the project director can add contributors.')
        if current['revision'] != expected_revision:
            raise ValueError('Project people or assignments changed. Refresh before adding a contributor.')
        members = project_members(current)
        person = {key: profile[key] for key in ('id', 'name')}
        if person['id'] in members:
            if members[person['id']] != person:
                raise ValueError('This contributor ID already has a different name in this project.')
            return current
        members[person['id']] = person
        updated = dict(current, revision=str(uuid4()), members=members)
        _write_json(view.home / ASSIGNMENTS, updated)
        return updated


def assignment_status(view, entry, *, heads=None, current=None, cancelled=lambda: False):
    """Published state of one assignment. `current` is the latest snapshot or its reference."""
    contributor, video = entry['contributor']['id'], entry['video']
    if heads is None:
        heads = view.heads()
    digest = lambda facts: facts['video_digests'].get(video, _NO_FILES_DIGEST)
    revision = heads.get(contributor)
    visited = set()
    while revision:
        if cancelled():
            raise InterruptedError('Assignment check cancelled')
        if revision in visited or len(visited) >= 1000:
            raise ValueError('Assignment publication history needs coordinator review.')
        visited.add(revision)
        submitted = _version_facts(view, (contributor, revision))
        submission = submitted['assigned_work']
        if submission.get('assignments', {}).get(video) == entry['id']:
            if current is None:
                current = _current_reference(view, heads)
            latest = _version_facts(view, current['reference'] if isinstance(current, dict) else current)
            same_video = digest(submitted) == digest(latest)
            if video in submission.get('ready', []):
                original = submission.get('ready_revisions', {}).get(video, revision)
                prior = submitted if original == revision else _version_facts(view, (contributor, original))
                reviewed = _review_receipt_matches(latest['submission_reviews'].get(video, {}), entry, original,
                                                   digest(prior), digest(latest))
                if original != revision:
                    prior_work = prior['assigned_work']
                    if (prior_work.get('assignments', {}).get(video) != entry['id'] or
                            video not in prior_work.get('ready', []) or
                            (digest(prior) != digest(submitted) and not (reviewed and same_video))):
                        raise ValueError('Review receipt no longer matches the submitted video.')
                if reviewed:
                    return 'Accepted', original
                if not same_video:
                    return 'Changed Since Submission', revision
                return ('Accepted' if entry.get('accepted_revision') == original else 'Ready for Review'), original
            if not same_video:
                return 'Changed Since Submission', revision
            return 'In Progress', revision
        revision = submitted['parents'].get(contributor)
    return ('In Progress' if entry.get('started_at') else 'Assigned'), None


def assigned_review_statuses(project, configuration, contributor, assignments, cancelled=lambda: False,
                             *, manifests=None):
    """Check published review states, without scanning local or remote mask payloads.

    manifests: a ManifestCache holding file lists this session has already read or written. This
    check runs after every upload; without it, it fetched and parsed the same multi-megabyte lists
    the upload had just handled.
    """
    if cancelled():
        raise InterruptedError('Assignment check cancelled')
    if not configuration.get('root_id'):
        raise ValueError('Connect the shared folder to check review status.')
    state = require_contributor(project, contributor)
    if state and state['root_id'] != configuration['root_id']:
        raise ValueError('Choose the shared folder used for this assignment.')
    view = PublishedProject(project, configuration, manifests=manifests)
    # This runs every minute beside the annotator's drawing, so it must stay light: only the
    # small pointer files are read unless someone has published a version not seen before.
    data = read_assignments(view)
    heads = view.heads(validate_snapshots=False)
    return _review_statuses(view, contributor, assignments, data, heads, None, cancelled)


def _review_statuses(view, contributor, assignments, data, heads, current, cancelled):
    statuses = {}
    for video, expected in assignments.items():
        if cancelled():
            raise InterruptedError('Assignment check cancelled')
        entry = data['videos'].get(video)
        if (not entry or entry['contributor']['id'] != contributor['id'] or
                any(entry.get(key) != expected.get(key) for key in ('id', 'frames', 'task'))):
            statuses[video] = 'Assignment changed'
            continue
        statuses[video], _ = assignment_status(view, entry, heads=heads, current=current, cancelled=cancelled)
    if (view.heads(validate_snapshots=False) != heads or
            read_assignments(view)['revision'] != data['revision']):
        raise ValueError('Shared work changed during the check. Refresh review status.')
    return statuses


def assignment_review_snapshot(view, contributor, assignments, cancelled=lambda: False):
    """Read a coherent publication and review states for the expected assignments."""
    if cancelled():
        raise InterruptedError('Assignment check cancelled')
    data = read_assignments(view)
    current, heads = latest_snapshot(view)
    statuses = _review_statuses(view, contributor, assignments, data, heads, current, cancelled)
    return {'statuses': statuses, 'snapshot': current, 'heads': heads,
            'assignment_revision': data['revision']}


def shared_assignment_progress(configuration, project_id, contributor, assignments, cancelled=lambda: False,
                               *, manifests=None):
    """Read published progress without a local copy or any mask/image scans.

    manifests: as for assigned_review_statuses. Nothing here changes a file list it is given.
    """
    from core.annotation_work import published_index, summarize
    if cancelled():
        raise InterruptedError('Shared progress check cancelled')
    if not configuration.get('root_id'):
        raise ValueError('Connect the shared drive to check progress.')
    view = PublishedProject.from_archive(configuration, project_id, manifests=manifests)
    review = assignment_review_snapshot(view, contributor, assignments, cancelled)
    index = published_index(review['snapshot'], cached_only=True, cancelled=cancelled)
    videos = {}
    for video, assignment in assignments.items():
        if cancelled():
            raise InterruptedError('Shared progress check cancelled')
        status = review['statuses'][video]
        # Reassigned frames/tasks must not inherit completion from the previous assignment.
        summary = (summarize(index['videos'].get(video), assignment.get('task'), assignment['frames'])
                   if status != 'Assignment changed' else None)
        videos[video] = {'status': status, 'completion': summary}
    data = read_assignments(view)
    review_ready = []
    if (data.get('coordinator') or {}).get('id') == contributor['id']:
        for video, entry in data['videos'].items():
            status, revision = assignment_status(view, entry, heads=review['heads'],
                current=review['snapshot'], cancelled=cancelled)
            if status == 'Ready for Review':
                review_ready.append({'video': video, 'assignment_id': entry['id'],
                                     'revision': revision, 'contributor': entry['contributor']})
    from core.work_session import read_reports
    activity = read_reports(view, None if (data.get('coordinator') or {}).get('id') == contributor['id']
                            else contributor['id'], cancelled)
    if (view.heads(validate_snapshots=False) != review['heads'] or
            read_assignments(view)['revision'] != review['assignment_revision']):
        raise ValueError('Shared work changed during the check. Refresh progress.')
    return {'videos': videos, 'checked_at': utc_now(), 'activity': activity, 'review_ready': review_ready}


def establish_director(project, configuration, contributor, expected_revision):
    """Explicit first-time setup; existing directors must use the transfer workflow."""
    require_full_project(project)
    actor = contributor_profile(dict(contributor, format=1, kind='bumblebox-contributor'))
    with _sync_location(Path(project).resolve(), configuration, contributor):
        view = PublishedProject(project, configuration)
        current = read_assignments(view)
        if current['coordinator']:
            raise ValueError('A project director is already set. Use Transfer Director Role instead.')
        if current['revision'] != expected_revision:
            raise ValueError('Assignments changed. Refresh before setting the project director.')
        latest_snapshot(view)
        data = dict(current, revision=str(uuid4()),
                    coordinator={key: actor[key] for key in ('id', 'name')})
        _write_json(view.home / ASSIGNMENTS, data)
        return data


def assignment_requirements(snapshot, *, available=None):
    """Requirements describe the published data, not unsaved local settings."""
    from core.annotation_policy import policy_needs_confirmation
    requirements = []
    if snapshot['manifest'].get('format') != 3:
        requirements.append('compact_backup')
    if policy_needs_confirmation(_verified_json(snapshot, 'annotations/project.json')):
        requirements.append('policy')
    if not (catalog(snapshot) if available is None else available):
        requirements.append('frames')
    return requirements


def assignment_management(project, configuration, contributor, *, progress=lambda message: None,
                          cancelled=lambda: False):
    """Read-only workspace state, including actionable first-time setup requirements."""
    require_full_project(project)
    if cancelled():
        raise InterruptedError('Assignment check cancelled')
    if not configuration.get('root_id'):
        return {'needs': ['connection'], 'director': None}
    from core.project_sync import check_destination
    progress('Connecting to the shared project...')
    check_destination(configuration['root'], configuration['root_id'])
    if not (Path(project) / 'annotations' / PROJECT_MARKER).exists():
        return {'needs': ['backup'], 'director': None}
    view = PublishedProject(project, configuration)
    data = read_assignments(view)
    director = data['coordinator']
    if director and director['id'] != contributor['id']:
        return {'needs': [], 'director': director, 'restricted': True}
    progress('Reading the published project version...')
    snapshot, _ = latest_snapshot(view)
    available = catalog(snapshot, include_work=True, progress=progress, cancelled=cancelled)
    needs = assignment_requirements(snapshot, available=available)
    if not director:
        needs.insert(0, 'director')
    statuses = {}
    for position, (video, entry) in enumerate(data['videos'].items(), 1):
        if cancelled():
            raise InterruptedError('Assignment check cancelled')
        progress(f'Checking submissions: {position}/{len(data["videos"])}')
        statuses[video] = assignment_status(view, entry)
    return {'needs': needs, 'director': director, 'data': data, 'available': available,
            'statuses': statuses, 'snapshot': snapshot}


def save_assignments(project, configuration, contributor, videos, expected_revision):
    require_full_project(project)
    with _sync_location(Path(project).resolve(), configuration, contributor):
        view = PublishedProject(project, configuration)
        current = read_assignments(view)
        if not current['coordinator']:
            raise ValueError('Set the project director explicitly before assigning work.')
        if current['coordinator']['id'] != contributor['id']:
            raise ValueError('Only the coordinator profile can change assignments.')
        if current['revision'] != expected_revision:
            raise ValueError('Assignments changed. Refresh before saving.')
        snapshot, _ = latest_snapshot(view)
        available = catalog(snapshot)
        if assignment_requirements(snapshot, available=available):
            raise ValueError('Complete and publish the annotation policy and frame images in a deduplicated backup before assigning work.')
        from core.annotation_work import keypoint_policy, task_uses_keypoints
        keypoints_published = keypoint_policy(_verified_json(snapshot, PROJECT_SETTINGS)) is not None
        updated = {}
        for video, choice in videos.items():
            if video not in available:
                raise ValueError('Publish this video before assigning it: ' + video)
            actor = contributor_profile(dict(choice['contributor'], format=1, kind='bumblebox-contributor'))
            actor = {key: actor[key] for key in ('id', 'name')}
            if any(type(i) is not int or i < 0 for i in choice['frames']):
                raise ValueError('Invalid assigned frames for ' + video)
            frames = sorted(set(choice['frames']))
            if not frames or not set(frames) <= set(available[video]['frames']):
                raise ValueError('Invalid assigned frames for ' + video)
            old = current['videos'].get(video)
            from core.annotation_work import task_categories
            task = choice.get('task', (old or {}).get('task'))
            task_categories(task)
            if task_uses_keypoints(task) and (not old or old.get('task') != task) and not keypoints_published:
                raise ValueError('Turn on keypoints (Project > Keypoints...) and publish the project '
                                 'before assigning keypoint work.')
            # A choice without 'title' keeps the title it had; a title alone never retires an assignment.
            title = assignment_title(choice['title']) if 'title' in choice else (old or {}).get('title')
            if old and old['contributor']['id'] == actor['id'] and old['frames'] == frames and old.get('task') == task:
                updated[video] = dict(old, contributor=actor)
            else:
                updated[video] = {'id': str(uuid4()), 'video': video, 'contributor': actor,
                                  'frames': frames, 'assigned_at': utc_now()}
                if task is not None:
                    updated[video]['task'] = task
            updated[video].pop('title', None)
            if title:
                updated[video]['title'] = title
        data = dict(current, revision=str(uuid4()), videos=updated,
                    coordinator={key: contributor[key] for key in ('id', 'name')})
        # An explicit assignment by a director is also enrollment, including
        # assignments saved by older clients that did not have a People panel.
        members = project_members(current)
        members.update({entry['contributor']['id']: entry['contributor'] for entry in updated.values()})
        members[contributor['id']] = data['coordinator']
        data['members'] = project_members(dict(data, members=members))
        _write_json(view.home / ASSIGNMENTS, data)
        return data


def transfer_director(project, configuration, contributor, successor, expected_revision):
    """Transfer the single coordinator identity without changing video ownership."""
    require_full_project(project)
    profile = contributor_profile(dict(successor, format=1, kind='bumblebox-contributor'))
    with _sync_location(Path(project).resolve(), configuration, contributor):
        view = PublishedProject(project, configuration)
        current = read_assignments(view)
        if not current['coordinator'] or current['coordinator']['id'] != contributor['id']:
            raise ValueError('Only the current project director can transfer this role.')
        if current['revision'] != expected_revision:
            raise ValueError('Assignments changed. Refresh before transferring the director role.')
        if profile['id'] == contributor['id']:
            raise ValueError('Choose a different contributor profile.')
        updated = dict(current, revision=str(uuid4()),
                       coordinator={key: profile[key] for key in ('id', 'name')})
        updated['members'] = project_members(dict(updated, members=project_members(current)))
        _write_json(view.home / ASSIGNMENTS, updated)
        return updated


def accept_submission(project, configuration, contributor, video, expected_revision):
    require_full_project(project)
    with _sync_location(Path(project).resolve(), configuration, contributor):
        view = PublishedProject(project, configuration)
        data = read_assignments(view)
        if not data['coordinator'] or data['coordinator']['id'] != contributor['id']:
            raise ValueError('Only the coordinator can accept work.')
        entry = data['videos'][video]
        status, revision = assignment_status(view, entry)
        if status != 'Ready for Review' or revision != expected_revision:
            raise ValueError('The submission changed or is not ready for review. Refresh first.')
        submitted = view.snapshot((entry['contributor']['id'], revision))['manifest']['files']
        expected = {name: record for name, record in submitted.items() if _annotation_video(name) == video}
        actual = {name: file_record(Path(project) / name) for name in _inventory(Path(project), False)
                  if _annotation_video(name) == video}
        if actual != expected:
            raise ValueError('Use Review Shared Updates and review this video before accepting its submission.')
        entry['accepted_revision'] = revision
        data['revision'] = str(uuid4())
        _write_json(view.home / ASSIGNMENTS, data)


def _shared_assignments(configuration, cancelled=lambda: False):
    from core.project_sync import check_destination
    root = check_destination(configuration['root'], configuration['root_id'])
    for folder in sorted(root.iterdir()):
        if cancelled():
            raise InterruptedError('Assignment check cancelled')
        if folder.is_symlink() or not folder.is_dir():
            continue
        marker = _safe_child(folder, LOCATION_MARKERS['project'])
        if not marker.is_file():
            continue
        identity = _read_json(marker)
        view = PublishedProject.from_archive(configuration, identity['id'])
        data = read_assignments(view)
        yield {'id': view.project_id, 'name': identity['name'], 'data': data}


def my_projects(configuration, contributor):
    projects = []
    for project in _shared_assignments(configuration):
        data = project['data']
        owned = {video: entry for video, entry in data['videos'].items()
                 if entry['contributor']['id'] == contributor['id']}
        if owned:
            projects.append({'id': project['id'], 'name': project['name'], 'videos': owned})
    return projects


def assignment_presence(configuration, contributor, project=None, cancelled=lambda: False):
    """Missing/unreadable storage raises; only verified empty assignments return 'empty'."""
    if not configuration.get('root_id'):
        return {'status': 'unconfigured', 'count': 0}
    if project:
        from core.project_sync import check_destination
        check_destination(configuration['root'], configuration['root_id'])
        state = workspace(project)
        if state and state['root_id'] != configuration['root_id']:
            raise ValueError('Choose the shared folder used for this assignment.')
        if not (Path(project) / 'annotations' / PROJECT_MARKER).exists():
            return {'status': 'unpublished', 'count': 0}
        view = PublishedProject(project, configuration)
        entries = [{'id': view.project_id, 'name': Path(project).name, 'data': read_assignments(view)}]
    else:
        entries = list(_shared_assignments(configuration, cancelled))
    count = sum(1 for entry in entries for assignment in entry['data']['videos'].values()
                if assignment['contributor']['id'] == contributor['id'])
    directors = [entry for entry in entries if entry['data']['coordinator'] and
                 entry['data']['coordinator']['id'] == contributor['id']]
    director = entries[0]['data']['coordinator'] if project else None
    status = ('director' if directors else 'assigned' if count else
              'setup' if project and not director else 'empty')
    return {'status': status, 'count': count, 'director': director,
            'scope': entries[0]['name'] if project else 'the shared folder',
            'projects': [{'id': entry['id'], 'name': entry['name'],
                          'role': 'director' if entry in directors else 'contributor',
                          'videos': {video: {'id': e['id'], 'frames': list(e['frames']),
                                             'task': e.get('task'), 'title': e.get('title')}
                                     for video, e in entry['data']['videos'].items()
                                     if e['contributor']['id'] == contributor['id']},
                          'count': sum(e['contributor']['id'] == contributor['id']
                                       for e in entry['data']['videos'].values())}
                         for entry in entries if contributor['id'] in project_members(entry['data'])]}


def _check_owned(data, selected, contributor):
    for video, entry in selected.items():
        current = data['videos'].get(video)
        if (not current or current['id'] != entry['id'] or current['frames'] != entry['frames'] or
                current.get('task') != entry.get('task') or
                current['contributor']['id'] != contributor['id']):
            raise SyncConflictError('Assignment changed for ' + video +
                                    '. Your local work is preserved; ask the coordinator to review it.')


def download_plan(configuration, project_id, contributor, videos):
    view = PublishedProject.from_archive(configuration, project_id)
    data = read_assignments(view)
    selected = {video: deepcopy(data['videos'][video]) for video in videos if video in data['videos']}
    if not selected or len(selected) != len(set(videos)):
        raise ValueError('Select assigned videos.')
    _check_owned(data, selected, contributor)
    snapshot, heads = latest_snapshot(view)
    if snapshot['manifest'].get('format') != 3:
        raise ValueError('The coordinator must publish a deduplicated backup before assigned work can be downloaded.')
    available = catalog(snapshot)
    from core.annotation_policy import policy_needs_confirmation
    if policy_needs_confirmation(_verified_json(snapshot, 'annotations/project.json')):
        raise ValueError('The coordinator must finish and publish the annotation policy before assigning work.')
    names = set()
    files = snapshot['manifest']['files']
    globals_ = _global_files(files)
    for name in files:
        parts = Path(name).parts
        if name in globals_:
            names.add(name)
        elif _annotation_video(name) in selected:
            names.add(name)
        elif len(parts) == 3 and parts[0] == 'frames' and parts[1] in selected:
            # The whole video comes along, so the assigned frames can be judged in
            # context. Only the assigned frames can be edited or uploaded.
            if parts[2] == 'video_metadata.json' or _frame(name) is not None:
                names.add(name)
    for video, entry in selected.items():
        if video not in available or not set(entry['frames']) <= set(available[video]['frames']):
            raise ValueError('Assigned frames are no longer published: ' + video)
    return {'view': view, 'snapshot': snapshot, 'heads': heads, 'assignments': selected,
            'names': names, 'catalog': available,
            'bytes': sum(files[name]['size'] for name in names)}


def download_work(configuration, project_id, contributor, videos, destination, progress=None, cancelled=None,
                  *, plan=None):
    progress, cancelled = progress or (lambda text: None), cancelled or (lambda: False)
    plan = plan or download_plan(configuration, project_id, contributor, videos)
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink() or not destination.parent.is_dir():
        raise ValueError('Choose a new local folder with an existing parent.')
    require_working_project(destination)
    require_no_update(destination)
    root = plan['view'].root.resolve()
    resolved_destination = destination.resolve()
    if (resolved_destination == root or root in resolved_destination.parents or
            resolved_destination in root.parents):
        raise ValueError('Download into a local working folder outside the shared backup root.')
    if shutil.disk_usage(destination.parent).free < plan['bytes'] + 1024**2:
        raise OSError('Insufficient local storage for these assignments.')
    stage = Path(tempfile.mkdtemp(prefix='.assigned-download-', dir=destination.parent))
    reserved = False
    try:
        snapshot = plan['snapshot']
        for index, name in enumerate(sorted(plan['names']), 1):
            if cancelled():
                raise InterruptedError('Download cancelled; no working copy was created.')
            progress(f'Downloading {index}/{len(plan["names"])}: {name}')
            source = snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name)
            target = _safe_child(stage, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            _clone_or_copy(source, target)
            if file_record(target) != snapshot['manifest']['files'][name]:
                raise ValueError('Downloaded file failed verification: ' + name)
        for video, entry in plan['assignments'].items():
            meta = dict(plan['catalog'][video]['metadata'], project_import=True,
                        split=plan['catalog'][video]['split'], selected_frames=entry['frames'])
            _write_json(stage / 'frames' / video / 'video_metadata.json', meta)
        state = {'format': 1, 'kind': 'assigned-work', 'project_id': project_id,
                 'workspace_id': str(uuid4()), 'root_id': configuration['root_id'],
                 'contributor': {key: contributor[key] for key in ('id', 'name')},
                 'assignments': plan['assignments'], 'base_reference': list(snapshot['reference']),
                 'local_files': {name: file_record(stage / name) for name in _inventory(stage, False)},
                 'metadata': {video: _read_json(stage / 'frames' / video / 'video_metadata.json')
                              for video in plan['assignments']}}
        if _read_json(stage / 'annotations' / PROJECT_MARKER)['project_id'] != project_id:
            raise ValueError('Downloaded project identity does not match the assignment.')
        _write_json(stage / 'annotations' / WORK_STATE, state)
        with _sync_location(stage, configuration, contributor):
            view = PublishedProject.from_archive(configuration, project_id)
            data = read_assignments(view)
            _check_owned(data, plan['assignments'], contributor)
            if view.heads() != plan['heads'] or _digest(snapshot['manifest_path']) != snapshot['manifest_hash']:
                raise ValueError('The shared project changed during download. Download again.')
            if cancelled():
                raise InterruptedError('Download cancelled; no working copy was created.')
            destination.mkdir()
            reserved = True
            stage.replace(destination)
            reserved = False
            try:
                for video in plan['assignments']:
                    data['videos'][video]['started_at'] = utc_now()
                data['revision'] = str(uuid4())
                _write_json(view.home / ASSIGNMENTS, data)
            except OSError:
                pass  # The verified local copy is usable even if progress cannot be recorded.
        return {'path': str(destination), 'bytes': plan['bytes']}
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if reserved:
            destination.rmdir()


def _recover_receipt(project, state, view):
    pending = state.pop('pending_publication', None)
    if pending is None:
        return state
    actor, expected = pending['base_reference']
    if actor != state['contributor']['id']:
        raise ValueError('Invalid pending publication receipt.')
    revision = view.heads().get(actor)
    visited = set()
    while revision:
        if revision in visited or len(visited) >= 1000:
            raise ValueError('Publication receipt needs coordinator review.')
        visited.add(revision)
        snapshot = view.snapshot((actor, revision), metadata_only=True)
        if revision == expected:
            if (snapshot['manifest_hash'] != pending['manifest_hash'] or
                    snapshot['manifest'].get('assigned_work', {}).get('workspace_id') != state['workspace_id']):
                raise ValueError('Published receipt verification failed.')
            state.update({key: pending[key] for key in ('base_reference', 'local_files', 'metadata')})
            break
        revision = snapshot['parents'].get(actor)
    _write_json(project / 'annotations' / WORK_STATE, state)
    return state


class LocalFilesChanged(ValueError):
    """The working copy's files changed while an upload was reading them. Nothing was published.

    Expected when an upload runs while annotation continues: a save landed in between. The next
    attempt takes the newer files. Still a ValueError, as it was before it had its own type.
    """


class AssignedUploadCache:
    """Session-only checksums for one working copy, never a saved sync baseline.

    Also keeps the published file lists the uploads have read (`manifests`), so that the second and
    later uploads of a session do not read and check the same multi-megabyte lists again.
    """

    def __init__(self):
        self.scope = None
        self.inventory = {}
        self.records = {}
        self.manifests = ManifestCache()

    def read(self, project, state, inventory, progress, cancelled):
        scope = (str(project), state['workspace_id'], state['contributor']['id'])
        same_copy = scope == self.scope
        local = {name: dict(self.records[name]) for name, signature in inventory.items()
                 if same_copy and self.inventory.get(name) == signature and name in self.records}
        pending = sorted(inventory.keys() - local.keys())
        progress(f'Local check: {len(pending):,} files to read; '
                 f'{len(local):,} unchanged checksums reused')
        for index, name in enumerate(pending, 1):
            if cancelled():
                raise InterruptedError('Publishing cancelled; local work remains saved.')
            progress(f'Reading local file contents {index}/{len(pending)}: {name}')
            record = file_record(_safe_child(project, name))
            if record is None:
                raise LocalFilesChanged('Local files changed while checking. Save and retry.')
            local[name] = record
        if cancelled():
            raise InterruptedError('Publishing cancelled; local work remains saved.')
        if inventory != _inventory(project, True, with_identity=True):
            raise LocalFilesChanged('Local files changed while checking. Save and retry.')
        # Only remember a stable read. Size/mtime alone miss same-size replacements
        # or edits whose mtime was restored; inventory also contains ctime/dev/inode.
        self.scope, self.inventory = scope, dict(inventory)
        self.records = {name: dict(record) for name, record in local.items()}
        return local


def publish_work(project, configuration, contributor, ready=(), progress=None, cancelled=None,
                 *, checksum_cache=None, auto_ready=False, local_lock=None):
    """Publish an assigned copy's changed annotations as a new shared version.

    The working copy may be saved to while this runs. Its files are listed at the start, and listed
    again several times up to just before the new version is written; any difference stops the upload
    with LocalFilesChanged and nothing is published. What is published is therefore exactly the files
    as first listed.

    local_lock: a lock (context manager) held while the first and the last of those listings are taken.
    A caller that lets saving carry on passes the lock each save holds (AnnotationManager.save_lock). A
    save writes several files, and a listing taken part-way through one would describe a frame that
    never existed (new mask image, old metadata); with the lock both listings fall between saves.
    """
    local_lock = local_lock if local_lock is not None else nullcontext()
    project = Path(project).resolve()
    state = require_contributor(project, contributor)
    if not state or state['root_id'] != configuration['root_id']:
        raise ValueError('Use the shared destination from which this work was downloaded.')
    progress, cancelled = progress or (lambda text: None), cancelled or (lambda: False)
    assignments = state['assignments']
    if not set(ready) <= assignments.keys():
        raise ValueError('Only assigned videos can be submitted for review.')
    with _sync_location(project, configuration, contributor) as home:
        view = PublishedProject(project, configuration, manifests=getattr(checksum_cache, 'manifests', None))
        state = _recover_receipt(project, state, view)
        data = read_assignments(view)
        _check_owned(data, assignments, contributor)
        current, heads = latest_snapshot(view)
        base = view.snapshot(tuple(state['base_reference']))
        before, incoming = base['manifest']['files'], current['manifest']['files']
        if _policy_changed(base, current):
            raise SyncConflictError('Project policy or shared metadata changed. Keep this work for coordinator review.')
        for video in assignments:
            if _video_files(before, video) != _video_files(incoming, video):
                raise SyncConflictError('Published work changed in video ' + video +
                                        '. No annotations were overwritten; ask the coordinator to reconcile both copies.')
        progress('Checking local file metadata for changes...')
        with local_lock:
            inventory = _inventory(project, True, with_identity=True)

        def local_unchanged():
            """Whether the working copy is still as first listed, looked at between saves."""
            with local_lock:
                return inventory == _inventory(project, True, with_identity=True)

        cache = checksum_cache if checksum_cache is not None else AssignedUploadCache()
        local = cache.read(project, state, inventory, progress, cancelled)
        files = dict(incoming)
        sources = {}
        for name in state['local_files'].keys() | local.keys():
            if local.get(name) == state['local_files'].get(name):
                continue
            if any(name in _video_files({name: None}, video)
                   for video in state.get('retained_assignments', {})):
                continue  # Revoked work stays locally; it is never uploaded as an active assignment.
            if _editable(name, assignments):
                if name in local:
                    files[name], sources[name] = local[name], project / name
                else:
                    files.pop(name, None)
                continue
            parts = Path(name).parts
            if len(parts) == 3 and parts[0] == 'frames' and parts[1] in assignments and parts[2] == 'video_metadata.json':
                video = parts[1]
                meta = _read_json(_safe_child(project, name))
                original = state['metadata'][video]
                clean = lambda value: {k: v for k, v in value.items() if k != 'max_mask_id'}
                if clean(meta) != clean(original) or type(meta.get('max_mask_id', 0)) is not int or meta.get('max_mask_id', 0) < 0:
                    raise ValueError('Assigned work cannot change video scope, calibration, frames, or splits.')
                remote_meta = _verified_json(current, name) if name in incoming else {}
                remote_meta['max_mask_id'] = meta.get('max_mask_id', 0)
                payload = json.dumps(remote_meta, indent=2).encode()
                if bytes_record(payload) != incoming.get(name):
                    files[name], sources[name] = bytes_record(payload), payload
                continue
            raise ValueError('A protected file changed outside the assigned annotations: ' + name)
        previous_ready = set()
        previous_revisions = {}
        for video, entry in assignments.items():
            status, previous_revision = assignment_status(view, entry)
            if (status in ('Ready for Review', 'Accepted') and
                    _video_files(files, video) == _video_files(incoming, video)):
                previous_ready.add(video)
                previous_revisions[video] = previous_revision
        ready = sorted(previous_ready | set(ready))
        from core.backup_integrity import require_healthy_references
        require_healthy_references(view.home, configuration, view.project_id, files)
        # Compact versions inherit immutable object references. Checking every
        # unchanged remote object belongs to the explicit backup-integrity check.
        progress(f'Keeping {len(files) - len(sources):,} unchanged published file references '
                 '(stored contents not rechecked)')
        if cancelled():
            raise InterruptedError('Publishing cancelled; local work remains saved.')
        if not auto_ready and files == incoming and set(ready) == previous_ready:
            statuses = [assignment_status(view, entry)[1] for entry in assignments.values()]
            if all(statuses):
                if not local_unchanged():
                    raise LocalFilesChanged('Local files changed while publishing. Save and retry.')
                return {'path': str(current['manifest_path'].parent), 'copied_files': 0, 'ready': ready,
                        'unchanged': True, 'uploaded_videos': [], 'changed_videos': []}
        missing = {}
        for name, source in sources.items():
            digest = files[name]['sha256']
            target = object_path(view.home, digest)
            if target.exists():
                if file_record(target) != files[name]:
                    raise ValueError('A shared backup object is damaged. Publishing stopped.')
            else:
                missing[digest] = (name, source)
        # Legacy bases must be populated into the shared store before publishing a compact snapshot.
        if current['manifest'].get('format') != 3:
            raise ValueError('The coordinator must publish a deduplicated backup before students can publish work.')
        required = sum(files[name]['size'] for name, _ in missing.values()) + 65536 + len(files) * 512
        if shutil.disk_usage(view.root).free < required:
            raise OSError('Insufficient shared storage for the changed annotations.')
        for digest, (name, source) in missing.items():
            if cancelled():
                raise InterruptedError('Publishing cancelled; local work remains saved.')
            progress('Uploading changed annotation: ' + name)
            target = object_path(view.home, digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name('.pending-' + uuid4().hex)
            try:
                if isinstance(source, bytes):
                    temporary.write_bytes(source)
                else:
                    shutil.copy2(source, temporary)
                if file_record(temporary) != files[name]:
                    if inventory != _inventory(project, True, with_identity=True):
                        # Saved again between being read and being copied: not a damaged copy.
                        raise LocalFilesChanged('Local files changed while publishing. Save and retry.')
                    raise ValueError('Changed annotation failed verification: ' + name)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        if inventory != _inventory(project, True, with_identity=True):
            raise LocalFilesChanged('Local files changed while publishing. Save and retry.')
        _check_owned(read_assignments(view), assignments, contributor)
        # The stored manifests this version is built on must still be what was read, whether that was
        # just now or earlier in the session (ManifestCache). Usually both are the same file.
        for manifest_path, expected in {current['manifest_path']: current['manifest_hash'],
                                        base['manifest_path']: base['manifest_hash']}.items():
            if _digest(manifest_path) != expected:
                raise ValueError('A published manifest changed during upload. No latest pointer was changed.')
        if view.heads() != heads or cancelled():
            raise InterruptedError('Publishing stopped before completion. Local work remains saved.')
        revision = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8]
        revisions = _safe_child(home, 'revisions', mkdir=True)
        stage = _safe_child(revisions, '.pending-' + revision, mkdir=True)
        try:
            from core.annotation_work import build_index
            from core.annotation_work import task_uses_keypoints
            annotation_work = build_index(files, lambda name: object_path(view.home, files[name]['sha256']),
                previous=current['manifest'].get('annotation_work'), cancelled=cancelled,
                keypoint_videos={v for v, a in assignments.items() if task_uses_keypoints(a.get('task'))})
            if auto_ready:
                from core.annotation_work import summarize
                # Evaluate the exact outgoing, verified masks, not a checkbox or
                # an earlier GUI scan. Unknown tasks and import reviews block submission.
                newly_ready = {video for video, entry in assignments.items()
                               if entry.get('task') and summarize(
                                   annotation_work['videos'].get(video), entry['task'],
                                   entry['frames'])['state'] == 'finished'}
                # Keep unchanged submissions from the older manual workflow;
                # adopting automation must not undo a director's prior acceptance.
                ready = sorted(previous_ready | newly_ready)
            # The last look at the working copy before the version is written.
            if not local_unchanged():
                raise LocalFilesChanged('Local or shared files changed during the annotation summary. Save and retry.')
            if view.heads() != heads or cancelled():
                raise ValueError('Local or shared files changed during the annotation summary. Save and retry.')
            if auto_ready and files == incoming and set(ready) == previous_ready:
                return {'path': str(current['manifest_path'].parent), 'copied_files': 0, 'ready': ready,
                        'unchanged': True, 'uploaded_videos': [], 'changed_videos': []}
            manifest = dict(current['manifest'], files=files, base_heads=heads,
                            annotation_work=annotation_work,
                            contributor={key: contributor[key] for key in ('id', 'name')},
                            created_at=utc_now(), device=contributor.get('device'), publication='latest',
                            assigned_work={'workspace_id': state['workspace_id'],
                                           'assignments': {v: a['id'] for v, a in assignments.items()}, 'ready': ready,
                                           'ready_revisions': {v: previous_revisions.get(v, revision) for v in ready}})
            _write_json(stage / 'manifest.json', manifest, compact=True)
            # Persist a recovery receipt before advancing the shared latest pointer.
            # A disconnect after publication must not turn a safe retry into a conflict.
            receipt = {'base_reference': [contributor['id'], revision], 'local_files': local,
                       'metadata': {v: _read_json(project / 'frames' / v / 'video_metadata.json')
                                    for v in assignments}, 'manifest_hash': _digest(stage / 'manifest.json')}
            _write_json(project / 'annotations' / WORK_STATE, dict(state, pending_publication=receipt))
            stage.rename(revisions / revision)
            _write_json(home / 'latest.json', {'revision': revision})
            try:
                # The next upload starts from this version. What it would read back from the file
                # is this list: its small parts pass through JSON here, as they did on the way to
                # the file; the file list itself is plain names, sizes and checksums already.
                written = json.loads(json.dumps({key: value for key, value in manifest.items() if key != 'files'}))
                written['files'] = files
                view.remember((contributor['id'], revision), written, receipt['manifest_hash'])
            except (OSError, ValueError, TypeError):
                pass  # nothing kept: the next upload reads the file, as before
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        state.update({key: receipt[key] for key in ('base_reference', 'local_files', 'metadata')})
        # One stored object may serve files in multiple videos. Count all its
        # outgoing references, not just the representative name in `missing`.
        uploaded_videos = {_annotation_video(name) or Path(name).parts[1]
                           for name in sources if files[name]['sha256'] in missing}
        changed_videos = {_annotation_video(name) or Path(name).parts[1]
                          for name in incoming.keys() | files.keys()
                          if incoming.get(name) != files.get(name)}
        result = {'path': str(revisions / revision), 'copied_files': len(missing), 'ready': ready,
                  'uploaded_videos': sorted(uploaded_videos), 'changed_videos': sorted(changed_videos)}
        try:
            _write_json(project / 'annotations' / WORK_STATE, state)
        except OSError as exc:
            result['warning'] = 'Work was published. Its local receipt will be recovered on the next Upload Assigned Annotations: ' + str(exc)
        return result
