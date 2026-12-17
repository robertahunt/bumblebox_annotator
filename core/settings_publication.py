"""Publish only the project's keypoint settings, without a full publish.

A full publish (``sync_project`` in core/project_sync.py) lists and checks every project file
before it publishes, which is slow for a large project, and it publishes every other local change
too. Keypoint settings are one block of ``annotations/project.json``. An assigned copy takes that
file from the latest published version with its next download (``REFRESHED_SETTINGS`` in
core/assigned_work.py), so all it needs is a new version that differs in that block.

``publish_keypoint_settings`` writes that version: the files of the current published version,
with the published ``project.json`` carrying this project's keypoint block. Nothing else is
published. The annotation policy and every other setting stay as they were published, so
outstanding assigned work keeps uploading. Like an assigned-work upload, the new version
references the stored files it inherits without rechecking them, and uploads one small file.
"""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from uuid import uuid4

from core import keypoints as kp
from core.annotation_policy import policy_signature
from core.assigned_work import PROJECT_SETTINGS, _verified_json, require_full_project
from core.contributors import utc_now
from core.project_delta import bytes_record, file_record
from core.project_sync import (LOCAL_STATE, _digest, _read_local_state, _safe_child, _save_local_heads,
                               _sync_location, _uuid, _write_json, object_path)
from core.project_update import PublishedProject, _base_snapshot

# Where a project records the settings file it published on its own, when it could not also
# move its recorded starting point (see ``_record_locally`` and core/sync_ancestry.py).
NOTE = 'published_settings'


def _body(info):
    """The part of project.json that holds the settings (older files nest it)."""
    inner = info.get('project_info') if isinstance(info, dict) else None
    return inner if isinstance(inner, dict) else info


def _block(info):
    body = _body(info)
    block = body.get(kp.PROJECT_KEY) if isinstance(body, dict) else None
    return block if isinstance(block, dict) else None


def _summary(block):
    """{'enabled', 'names'} of a stored keypoint block, or None when there is none."""
    if block is None:
        return None
    config = kp.KeypointConfig.from_dict(block)
    return {'enabled': bool(config.enabled), 'names': list(config.names)}


def _current(view):
    heads = view.heads()
    if not heads:
        raise ValueError('This project has not been published yet. Publish it once with Back Up Local '
                         'Project; after that, keypoint settings can be published on their own.')
    current = _base_snapshot(view, {'heads': heads})
    if current['manifest'].get('format') != 3:
        raise ValueError('The shared project is stored as full project folders. Publish a deduplicated '
                         'backup first; keypoint settings can then be published on their own.')
    return current, heads


def _outgoing(project, current):
    """(published settings, this project's settings and file bytes, bytes to publish or None).

    The outgoing file is the published one with this project's keypoint block. When that is
    exactly this project's file, its own bytes are published, so the two stay identical.
    """
    local_bytes = _safe_child(project, PROJECT_SETTINGS).read_bytes()
    local = json.loads(local_bytes)
    published = _verified_json(current, PROJECT_SETTINGS)
    block = _block(local)
    if block is None:
        raise ValueError('This project has no keypoint settings to publish. Set them in Project > Keypoints first.')
    try:
        kp.KeypointConfig.from_dict(block)
    except (TypeError, ValueError) as exc:
        raise ValueError('The keypoint settings in this project cannot be read, so they were not published: '
                         + str(exc))
    if _block(published) == block:
        return published, local, local_bytes, None
    merged = deepcopy(published)
    _body(merged)[kp.PROJECT_KEY] = deepcopy(block)
    if policy_signature(merged) != policy_signature(published):
        raise ValueError('Publishing keypoint settings would change the annotation policy. Nothing was published.')
    return published, local, local_bytes, local_bytes if merged == local else json.dumps(merged, indent=2).encode()


def keypoint_settings_status(project, configuration):
    """Read-only: keypoint settings in the current published version and in this project."""
    project = Path(project).resolve()
    require_full_project(project)
    view = PublishedProject(project, configuration)
    current, _ = _current(view)
    published, local, _, payload = _outgoing(project, current)
    try:
        shared = _summary(_block(published))
    except (TypeError, ValueError):
        shared = None  # published settings this app cannot read are replaced, not interpreted
    manifest = current['manifest']
    return {'changed': payload is not None, 'published': shared, 'local': _summary(_block(local)),
            'version': current['reference'][1], 'published_by': manifest['contributor'].get('name'),
            'published_at': manifest.get('created_at')}


def describe_change(status):
    """Plain-text summary of ``keypoint_settings_status`` for a confirmation dialog."""
    def line(label, summary):
        if summary is None:
            return f'{label}: no keypoint settings'
        state = '' if summary['enabled'] else ' (turned off)'
        return f"{label}: {len(summary['names'])} keypoints{state}"

    published, local = status['published'], status['local']
    lines = [line('Shared project now', published), line('This project', local)]
    if published and local:
        added = [name for name in local['names'] if name not in published['names']]
        removed = [name for name in published['names'] if name not in local['names']]
        if added:
            lines.append('Added: ' + ', '.join(added))
        if removed:
            lines.append('No longer in the list: ' + ', '.join(removed))
        if not added and not removed and published['names'] != local['names']:
            lines.append('Same keypoints, in a different order.')
    return '\n'.join(lines)


def _record_locally(project, project_id, root_id, heads, new_heads, record):
    """Keep this project's sync record in step with the version it just published.

    A project that was up to date with everything published simply moves its recorded starting
    point to the new version. One that was not (others have published since its last full
    publish) keeps its starting point, so that work is still checked at the next full publish,
    and notes the settings file it published: that check must not mistake the project's own
    settings for someone else's change (core/sync_ancestry.py). A full publish clears the note.
    """
    state = _read_local_state(project, project_id)
    known = state['destinations'].get(root_id)
    if known is None:
        return
    if known.get('heads') == heads:
        _save_local_heads(project, project_id, root_id, new_heads)
        return
    known[NOTE] = {PROJECT_SETTINGS: record}
    _write_json(project / 'annotations' / LOCAL_STATE, state)


def own_published_settings(project, project_id, root_id):
    """{file name: record} of settings this project published on its own since its last full publish."""
    try:
        known = _read_local_state(Path(project), project_id)['destinations'].get(root_id) or {}
    except (OSError, ValueError):
        return {}
    note = known.get(NOTE)
    return note if isinstance(note, dict) else {}


def publish_keypoint_settings(project, configuration, contributor, progress=None, cancelled=None):
    """Publish a version that differs from the current published one only in keypoint settings."""
    project = Path(project).resolve()
    require_full_project(project)
    progress, cancelled = progress or (lambda text: None), cancelled or (lambda: False)
    with _sync_location(project, configuration, contributor) as home:
        view = PublishedProject(project, configuration)
        progress('Reading the current shared version...')
        current, heads = _current(view)
        incoming = current['manifest']['files']
        _, local, local_bytes, payload = _outgoing(project, current)
        if payload is None:
            return {'path': str(current['manifest_path'].parent), 'revision': current['reference'][1],
                    'copied_files': 0, 'unchanged': True, 'keypoints': _summary(_block(local))}
        record = bytes_record(payload)
        files = dict(incoming)
        files[PROJECT_SETTINGS] = record
        from core.backup_integrity import require_healthy_references
        require_healthy_references(view.home, configuration, view.project_id, files)
        if cancelled():
            raise InterruptedError('Publishing cancelled. Nothing was published.')
        if shutil.disk_usage(view.root).free < record['size'] + 65536 + len(files) * 512:
            raise OSError('Insufficient shared storage for the new version.')
        target = object_path(view.home, record['sha256'])
        copied = 0
        if target.exists():
            if file_record(target) != record:
                raise ValueError('A shared backup object is damaged. Publishing stopped.')
        else:
            progress('Uploading keypoint settings: ' + PROJECT_SETTINGS)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name('.pending-' + uuid4().hex)
            try:
                temporary.write_bytes(payload)
                if file_record(temporary) != record:
                    raise ValueError('The uploaded settings failed verification. Nothing was published.')
                temporary.replace(target)
                copied = 1
            finally:
                temporary.unlink(missing_ok=True)
        revision = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8]
        revisions = _safe_child(home, 'revisions', mkdir=True)
        stage = _safe_child(revisions, '.pending-' + revision, mkdir=True)
        try:
            # Keypoint work is summarized against the keypoint list, so videos that had a summary
            # are read again. Mask summaries are reused: nothing they depend on has changed.
            from core.annotation_work import build_index
            annotation_work = build_index(files, lambda name: object_path(view.home, files[name]['sha256']),
                                          previous=current['manifest'].get('annotation_work'),
                                          cancelled=cancelled, progress=progress)
            if _safe_child(project, PROJECT_SETTINGS).read_bytes() != local_bytes:
                raise ValueError('Project settings changed while publishing. Nothing was published; try again.')
            if _digest(current['manifest_path']) != current['manifest_hash']:
                raise ValueError('A published manifest changed during publishing. No latest pointer was changed.')
            if view.heads() != heads or cancelled():
                raise InterruptedError('Someone else published meanwhile, or publishing was cancelled. '
                                       'Nothing was published; try again.')
            manifest = dict(current['manifest'], files=files, base_heads=heads, annotation_work=annotation_work,
                            contributor={key: contributor[key] for key in ('id', 'name')},
                            created_at=utc_now(), device=contributor.get('device'), publication='latest')
            manifest.pop('assigned_work', None)  # the current version may be someone's assigned upload
            _write_json(stage / 'manifest.json', manifest)
            stage.rename(revisions / revision)
            _write_json(home / 'latest.json', {'revision': revision})
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        result = {'path': str(revisions / revision), 'revision': revision, 'copied_files': copied,
                  'unchanged': False, 'keypoints': _summary(_block(local))}
        contributor_id = _uuid(contributor['id'])
        try:
            _record_locally(project, view.project_id, configuration['root_id'], heads,
                            dict(heads, **{contributor_id: revision}), record)
        except (OSError, ValueError) as exc:
            result['warning'] = ('Keypoint settings were published, but this project\'s sync record could not '
                                 'be updated: ' + str(exc))
        return result
