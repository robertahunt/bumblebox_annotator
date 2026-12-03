"""What the last COCO export was made from, so training can say when that export is out of date.

Training reads the COCO files under annotations/coco, not the annotations. With Export COCO Annotations
unticked, it trains on whatever the last export wrote, including nothing that changed since. Each export
leaves a record of what it read (RECORD). Before training on an old export, the app compares the project
with that record and lists what the export is missing.

Files are compared by content (SHA-256), never by modification time: Dropbox, restores and copies change
times without changing files. A project's annotations are small (69 MB in 4,485 files for 2026_CV4E in
December 2026), so reading them all takes about a second.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

RECORD = 'annotations/coco/export_record.json'
FORMAT = 1
SPLITS = ('train', 'val', 'test')  # the splits an export covers; inference videos are never exported
ANNOTATION_FOLDERS = ('png', 'json', 'bbox')
# annotations/project.json fields the export does not use, which change whenever the project is saved.
BOOKKEEPING_FIELDS = ('modified',)
SHOWN_VIDEOS = 3

NO_RECORD = ('There is no record of what the last export contained (it was made before the app kept one, '
             'or it did not finish), so the app cannot tell whether it is up to date.')


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _export_code_digest():
    """The export's own code: an update that changes it can change what an export contains."""
    import core.annotation_policy
    import core.annotation_scope
    import core.categories
    import core.coco_masks
    import core.import_review
    import core.intake
    import core.keypoints
    import training.coco_video_export

    digest = hashlib.sha256()
    for module in (training.coco_video_export, core.annotation_policy, core.annotation_scope, core.categories,
                   core.coco_masks, core.import_review, core.intake, core.keypoints):
        digest.update(module.__name__.encode() + b'\0')
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def _annotation_digest(project, video):
    """Every annotation file of the video. Hidden files (.DS_Store, the app's .tmp_ files) are skipped."""
    digest = hashlib.sha256()
    for folder in ANNOTATION_FOLDERS:
        root = project / 'annotations' / folder / video
        if not root.is_dir():
            continue
        files = sorted(path for path in root.rglob('*')
                       if path.is_file() and not any(part.startswith('.') for part in path.relative_to(root).parts))
        for path in files:
            digest.update(f'{folder}/{path.relative_to(root).as_posix()}\0{_file_digest(path)}\n'.encode())
    return digest.hexdigest()


def _frames_digest(project, video):
    """The video's selected frames, and each frame image's size (the export reads the images' dimensions)."""
    folder = project / 'frames' / video
    metadata = folder / 'video_metadata.json'
    selected = []
    if metadata.exists():
        with open(metadata) as stream:
            selected = sorted(int(index) for index in json.load(stream).get('selected_frames', []))
    images = []
    for index in selected:
        image = folder / f'frame_{index:06d}.jpg'
        images.append(image.stat().st_size if image.exists() else None)
    return _value_digest([selected, images])


def _project_settings_digest(project):
    path = project / 'annotations' / 'project.json'
    if not path.exists():
        return None
    with open(path) as stream:
        settings = json.load(stream)
    for level in (settings, settings.get('project_info')):
        if isinstance(level, dict):
            for field in BOOKKEEPING_FIELDS:
                level.pop(field, None)
    return _value_digest(settings)


def export_inputs(project, videos_by_split, class_names):
    """A record of everything an export of these videos reads, before the export runs.

    videos_by_split: {'train': [...], 'val': [...], 'test': [...]}, as the export is given them;
    class_names: the class list the export is given.
    """
    from core.import_review import read_reviews
    from core.intake import held_work

    project = Path(project)
    held = held_work(project)
    reviews = read_reviews(project)
    videos = {}
    for split in SPLITS:
        for video in videos_by_split.get(split, []):
            videos[video] = {
                'split': split,
                'annotations': _annotation_digest(project, video),
                'frames': _frames_digest(project, video),
                'contributor_work': _value_digest(held.get(video)),
                'import_review': _value_digest([reviews['frames'].get(video), reviews['shared'].get(video)]),
            }
    return {
        'format': FORMAT,
        'classes': list(class_names) if class_names is not None else None,
        'project_settings': _project_settings_digest(project),
        'export_code': _export_code_digest(),
        'videos': videos,
    }


def _coco_files(project):
    """The COCO files training would read, by name, with each one's digest."""
    root = project / 'annotations' / 'coco'
    return {path.relative_to(root).as_posix(): _file_digest(path)
            for split in SPLITS for path in sorted((root / split).glob('*.json'))}


def forget_export(project):
    """Remove the record, before an export starts: one that stops part-way leaves no record behind."""
    (Path(project) / RECORD).unlink(missing_ok=True)


def record_export(project, inputs):
    """Keep the record of a finished export: what it read (export_inputs) and the COCO files it wrote."""
    project = Path(project)
    record = dict(inputs, coco_files=_coco_files(project))
    path = project / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix='.export_record_', suffix='.json')
    try:
        with os.fdopen(handle, 'w') as stream:
            json.dump(record, stream, indent=1, sort_keys=True)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_record(project):
    path = Path(project) / RECORD
    if not path.exists():
        return None
    with open(path) as stream:
        record = json.load(stream)
    return record if isinstance(record, dict) and record.get('format') == FORMAT else None


def _videos(names, sentence):
    names = sorted(names)
    shown = ', '.join(names[:SHOWN_VIDEOS])
    if len(names) > SHOWN_VIDEOS:
        shown += f' and {len(names) - SHOWN_VIDEOS} more'
    count = f"{len(names)} video{'s' if len(names) != 1 else ''}"
    return sentence.format(count=count, videos=shown)


def changes_since_export(project, videos_by_split, class_names):
    """What the last export does not include, as sentences for the person about to train on it.

    An empty list means the export is up to date: it was made from exactly what the project holds now.
    """
    project = Path(project)
    record = read_record(project)
    if record is None:
        return [NO_RECORD]
    now = export_inputs(project, videos_by_split, class_names)
    then_videos, now_videos = record.get('videos', {}), now['videos']
    both = set(then_videos) & set(now_videos)
    changes = []
    sentences = (
        ('annotations', 'Annotations changed in {count} since the export: {videos}.'),
        ('frames', 'The selected frames changed in {count} since the export: {videos}.'),
        ('contributor_work', 'Contributor work was taken in or accepted for {count} since the export: {videos}.'),
        ('import_review', 'Import reviews changed for {count} since the export: {videos}.'),
    )
    for key, sentence in sentences:
        changed = [video for video in both if then_videos[video].get(key) != now_videos[video][key]]
        if changed:
            changes.append(_videos(changed, sentence))
    moved = [video for video in both if then_videos[video].get('split') != now_videos[video]['split']]
    if moved:
        changes.append(_videos(moved, 'Moved to a different split since the export: {count}, {videos}.'))
    added = set(now_videos) - set(then_videos)
    if added:
        changes.append(_videos(added, 'Added to train, val or test since the export: {count}, {videos}.'))
    removed = set(then_videos) - set(now_videos)
    if removed:
        changes.append(_videos(removed, 'In the export but no longer in train, val or test: {count}, {videos}.'))
    if record.get('classes') != now['classes']:
        changes.append('The class list changed since the export.')
    if record.get('project_settings') != now['project_settings']:
        changes.append("The project's annotation settings (annotations/project.json) changed since the export.")
    if record.get('export_code') != now['export_code']:
        changes.append("The app's export code changed since the export (the app was updated).")
    if record.get('coco_files') != _coco_files(project):
        changes.append('The COCO files are not the ones the last export wrote: something has changed or '
                       'replaced them since, for example a sync from another computer.')
    return changes
