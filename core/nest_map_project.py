"""Nest map projects: a folder holding copies of a set of composite nest images, their labels and the
ramp tables, edited by the Nest Map Labeler while the originals stay as they were.

    <project>/
        nest_map_project.json        what this is, where it was copied from, where the recordings are
        README.md                    the same, for people
        copy_manifest.csv            every copied file with its size and SHA-256, checked after copying
        Composite Nest Images/       the copied composites, labels (.json), CSVs, annotated images, labelmerc
        analysis/outputs/data/       ramp_metadata.csv and temperature_minutes.csv.gz, where the labeler
                                     looks for them beside the composites

Recordings and composite frames are far too large to copy; the project names their folders, and the
labeler also finds them on a connected drive by folder name.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_FILE = 'nest_map_project.json'
IMAGES_FOLDER = 'Composite Nest Images'
RAMP_FOLDER = Path('analysis') / 'outputs' / 'data'
RAMP_FILES = ('ramp_metadata.csv', 'temperature_minutes.csv.gz')
MANIFEST = 'copy_manifest.csv'
README = 'README.md'
KIND = 'bumblebox nest map project'
# Not copied: macOS and Windows file-system leftovers, and the labeler's own history of earlier versions.
SKIPPED_NAMES = ('.DS_Store', 'Thumbs.db', 'desktop.ini')
SKIPPED_PREFIXES = ('._',)
SKIPPED_FOLDERS = ('.nest_map_history',)
CHUNK = 4 * 1024 * 1024


def is_nest_map_project(path):
    return (Path(path) / PROJECT_FILE).is_file()


def find_nest_map_project(folders):
    """The most recently made nest map project directly inside any of `folders`, or None."""
    found = []
    for folder in folders:
        try:
            found += [p for p in Path(folder).iterdir() if p.is_dir() and is_nest_map_project(p)]
        except OSError:
            continue
    return max(found, key=lambda p: (p / PROJECT_FILE).stat().st_mtime, default=None)


def _skipped(relative):
    parts = relative.parts
    return (any(part in SKIPPED_FOLDERS for part in parts[:-1]) or parts[-1] in SKIPPED_NAMES
            or parts[-1].startswith(SKIPPED_PREFIXES))


def _copy_and_hash(source, target):
    """Copy a file (with its times), returning the SHA-256 of what was read."""
    digest = hashlib.sha256()
    with open(source, 'rb') as reading, open(target, 'wb') as writing:
        while True:
            block = reading.read(CHUNK)
            if not block:
                break
            digest.update(block)
            writing.write(block)
        writing.flush()
        os.fsync(writing.fileno())
    shutil.copystat(source, target)
    return digest.hexdigest()


def _hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, data):
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


class CopyCancelled(Exception):
    pass


def plan_copy(images_source, ramp_source=None):
    """[(source file, path inside the project)] for a new project, and the files left out."""
    images_source = Path(images_source)
    files, skipped = [], []
    for source in sorted(p for p in images_source.rglob('*') if p.is_file()):
        relative = source.relative_to(images_source)
        (skipped if _skipped(relative) else files).append((source, Path(IMAGES_FOLDER) / relative))
    if ramp_source is not None:
        for name in RAMP_FILES:
            source = Path(ramp_source) / name
            if not source.is_file():
                raise FileNotFoundError(f'{source} is missing')
            files.append((source, RAMP_FOLDER / name))
    return files, [source for source, _ in skipped]


def create_project(destination, images_source, ramp_source=None, recordings=None, frames=None, progress=None):
    """Copy composites, labels and ramp tables into a new project folder, checking every copy.

    The copy is made in a hidden folder beside `destination` and renamed into place only when every
    file has been copied and checked, so an interrupted copy never looks like a project. `progress`,
    if given, is called as progress(done_bytes, total_bytes, relative_path) and may raise CopyCancelled.
    """
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'{destination} already exists')
    images_source = Path(images_source)
    files, skipped = plan_copy(images_source, ramp_source)
    total = sum(source.stat().st_size for source, _ in files)
    partial = destination.with_name(f'.{destination.name}.partial')
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    done = 0
    rows = []
    try:
        for source, relative in files:
            if progress is not None:
                progress(done, total, relative)
            target = partial / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copied = _copy_and_hash(source, target)
            if _hash(target) != copied or target.stat().st_size != source.stat().st_size:
                raise OSError(f'The copy of {source} does not match it')
            rows.append((relative.as_posix(), source.stat().st_size, copied, str(source)))
            done += source.stat().st_size
        created = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        with open(partial / MANIFEST, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('path', 'bytes', 'sha256', 'copied_from'))
            writer.writerows(rows)
        data = {
            'kind': KIND, 'version': 1, 'name': destination.name, 'created': created,
            'images': IMAGES_FOLDER, 'ramp_tables': RAMP_FOLDER.as_posix() if ramp_source else None,
            'copied_from': {'images': str(images_source), 'ramp_tables': str(ramp_source) if ramp_source else None},
            'files_copied': len(rows), 'bytes_copied': done,
            'not_copied': [str(path.relative_to(images_source)) for path in skipped],
            'recordings': str(recordings) if recordings else None,
            'frames': str(frames) if frames else None,
        }
        _write_json(partial / PROJECT_FILE, data)
        (partial / README).write_text(_readme(data), encoding='utf-8')
        if progress is not None:
            progress(done, total, Path(PROJECT_FILE))
        os.rename(partial, destination)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return NestMapProject(destination)


def _readme(data):
    lines = [
        f'# {data["name"]}',
        '',
        f'A Bumblebox Annotator nest map project, made {data["created"]} (UTC). Open it with',
        '**File > Open Project...** in the annotator, or in the Nest Map Labeler.',
        '',
        f'`{data["images"]}` is a copy of `{data["copied_from"]["images"]}`: the composite nest',
        'images with their LabelMe labels (`.json`), CSVs and annotated images. Labels are edited here;',
        'the folder it was copied from is left as it was.',
    ]
    if data['ramp_tables']:
        lines += ['', f'`{data["ramp_tables"]}` holds copies of the 2021 analysis ramp tables from',
                  f'`{data["copied_from"]["ramp_tables"]}`.']
    lines += ['', f'`{MANIFEST}` lists all {data["files_copied"]} copied files with their SHA-256, each '
              'checked against its original after copying.']
    if data['not_copied']:
        lines += [f'{len(data["not_copied"])} file-system leftovers (such as macOS `._` files) were not copied.']
    lines += ['', 'Recordings and composite frames were not copied; they are read from',
              f'`{data["recordings"]}` and `{data["frames"]}`, or found on a connected drive by folder name.', '']
    return '\n'.join(lines)


class NestMapProject:
    def __init__(self, root):
        self.root = Path(root)
        with open(self.root / PROJECT_FILE, encoding='utf-8') as handle:
            self.data = json.load(handle)
        if self.data.get('kind') != KIND:
            raise ValueError(f'{self.root / PROJECT_FILE} is not a nest map project file')

    @property
    def name(self):
        return self.data.get('name') or self.root.name

    @property
    def images_folder(self):
        return self.root / self.data.get('images', IMAGES_FOLDER)

    @property
    def ramp_folder(self):
        folder = self.data.get('ramp_tables')
        return self.root / folder if folder else None

    def folder(self, key):
        """A recordings or frames folder named by the project, if it is there now."""
        value = self.data.get(key)
        return Path(value) if value and Path(value).is_dir() else None

    def set_folder(self, key, path):
        """Remember where this project's recordings or frames are (changed through the labeler)."""
        self.data[key] = str(path) if path else None
        _write_json(self.root / PROJECT_FILE, self.data)


def verify_project(project):
    """Recheck every file in the manifest: [(path, problem)] for any missing or changed since copying.

    Labels, CSVs and annotated images change when they are edited, so those are reported as edited,
    not as problems.
    """
    project = NestMapProject(project) if not isinstance(project, NestMapProject) else project
    problems = []
    with open(project.root / MANIFEST, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            path = project.root / row['path']
            if not path.is_file():
                problems.append((row['path'], 'missing'))
            elif path.stat().st_size != int(row['bytes']) or _hash(path) != row['sha256']:
                problems.append((row['path'], 'edited' if path.suffix.lower() in ('.json', '.csv') or
                                 path.stem.endswith('_annotated') else 'changed'))
    return problems
