"""Incremental assigned uploads using disposable local/shared projects only."""

from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from core.annotation import AnnotationManager
from core.assigned_work import (AssignedUploadCache, LocalFilesChanged, latest_snapshot, publish_work,
                               read_assignments, save_assignments)
from core.backup_integrity import check_backup_integrity
from core.project_delta import file_record
from core.project_sync import _digest, _inventory, _read_json, _write_json, snapshot_file
from core.project_update import ManifestCache, PublishedProject
from scripts import test_assigned_work as fixtures


class AssignedUploadTests(unittest.TestCase):
    view = fixtures.AssignedWorkTests.view
    download = fixtures.AssignedWorkTests.download
    change = fixtures.AssignedWorkTests.change

    def setUp(self):
        fixtures.AssignedWorkTests.setUp(self)
        self.cache = AssignedUploadCache()

    def publish(self, local, **kwargs):
        return publish_work(local, self.configuration, self.alex,
                            checksum_cache=self.cache, **kwargs)

    def local_reads(self, mocked, local):
        return {Path(c.args[0]).relative_to(local).as_posix()
                for c in mocked.call_args_list if local in Path(c.args[0]).parents}

    def change_hive(self, local):
        manager = AnnotationManager()
        manager.contributor_session = self.alex
        annotations, _ = manager.load_video_annotations(local, 'alpha')
        annotations[0]['mask'][0, 0] = 255
        manager.save_video_annotations(local, 'alpha', annotations)

    def test_second_upload_hashes_only_changed_hive_files(self):
        local = self.download()
        with patch('core.assigned_work.file_record', wraps=file_record) as checked:
            self.publish(local)
        inventory = _inventory(local, True, with_identity=True)
        self.assertEqual(self.local_reads(checked, local), set(inventory))
        self.change_hive(local)
        changed = {n for n, value in _inventory(local, True, with_identity=True).items()
                   if inventory.get(n) != value}
        messages = []
        with patch('core.assigned_work.file_record', wraps=file_record) as checked:
            result = self.publish(local, progress=messages.append)
        self.assertEqual(self.local_reads(checked, local), changed)
        self.assertIn('annotations/png/alpha/video_annotations_hive.png', changed)
        self.assertGreater(result['copied_files'], 0)
        self.assertEqual(result['uploaded_videos'], ['alpha'])
        self.assertEqual(result['changed_videos'], ['alpha'])
        self.assertFalse(any('Checking stored file information' in m for m in messages))
        self.assertTrue(any('unchanged checksums reused' in m for m in messages))
        with patch('core.assigned_work.file_record', wraps=file_record) as checked:
            result = self.publish(local)
            self.assertTrue(result['unchanged'])
            self.assertEqual(result['uploaded_videos'], [])
            self.assertEqual(result['changed_videos'], [])
        self.assertEqual(self.local_reads(checked, local), set())

    def test_cache_is_session_only_and_bound_to_one_working_copy(self):
        first, second = self.download(), self.download(name='second')
        self.publish(first)
        for local in (second, first):
            with patch('core.assigned_work.file_record', wraps=file_record) as checked:
                self.publish(local)
            self.assertEqual(self.local_reads(checked, local), set(_inventory(local, True)))
        self.cache = AssignedUploadCache()  # Restarting the app has no trusted disk cache.
        with patch('core.assigned_work.file_record', wraps=file_record) as checked:
            self.publish(first)
        self.assertEqual(self.local_reads(checked, first), set(_inventory(first, True)))

    def test_same_size_edit_with_restored_mtime_cannot_hide_protected_change(self):
        local = self.download()
        self.publish(local)
        path = local / 'frames/alpha/frame_000000.jpg'
        original, info = path.read_bytes(), path.stat()
        path.write_bytes(b'x' * len(original))
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(path.stat().st_mtime_ns, info.st_mtime_ns)
        self.assertNotEqual(path.stat().st_ctime_ns, info.st_ctime_ns)
        heads = self.view().heads()
        with self.assertRaisesRegex(ValueError, 'protected file'):
            self.publish(local)
        self.assertEqual(self.view().heads(), heads)

    def test_atomic_replacement_and_new_protected_file_are_detected(self):
        local = self.download()
        self.publish(local)
        path = local / 'frames/alpha/frame_000000.jpg'
        info = path.stat()
        replacement = self.base / 'replacement.jpg'
        replacement.write_bytes(b'x' * info.st_size)
        os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(replacement, path)
        with self.assertRaisesRegex(ValueError, 'protected file'):
            self.publish(local)
        # Use a separate valid copy to test newly introduced unassigned files.
        second = self.download(name='second')
        self.publish(second)
        path = second / 'frames/alpha/unassigned.jpg'
        path.write_bytes(b'not assigned')
        with self.assertRaisesRegex(ValueError, 'protected file'):
            self.publish(second)

    def test_cached_annotation_deletion_is_still_published(self):
        local = self.download()
        self.publish(local)
        name = 'annotations/json/alpha/frame_000000.json'
        (local / name).unlink()
        result = self.publish(local)
        files = _read_json(Path(result['path']) / 'manifest.json')['files']
        self.assertNotIn(name, files)
        self.assertNotIn(name, self.cache.records)
        self.assertIn('annotations/json/alpha/frame_000001.json', files)
        self.assertEqual(result['copied_files'], 0)
        self.assertEqual(result['uploaded_videos'], [])
        self.assertEqual(result['changed_videos'], ['alpha'])

    def test_upload_counts_changed_videos_not_all_downloaded_assignments(self):
        choices = deepcopy(self.choices)
        choices['beta']['contributor'] = self.alex
        data = read_assignments(self.view())
        save_assignments(self.source, self.configuration, self.coordinator, choices, data['revision'])
        local = self.download(videos=['alpha', 'beta'])
        self.change_hive(local)
        result = self.publish(local)
        self.assertEqual(result['uploaded_videos'], ['alpha'])
        self.assertEqual(result['changed_videos'], ['alpha'])
        # Identical new files are transferred once, but belong to both videos.
        payload = b'[]\n'
        (local / 'annotations/json/alpha/frame_000000.json').write_bytes(payload)
        (local / 'annotations/json/beta/frame_000001.json').write_bytes(payload)
        result = self.publish(local)
        self.assertEqual(result['copied_files'], 1)
        self.assertEqual(result['uploaded_videos'], ['alpha', 'beta'])
        self.assertEqual(result['changed_videos'], ['alpha', 'beta'])

    def test_metadata_only_change_counts_its_video(self):
        local = self.download()
        path = local / 'frames/alpha/video_metadata.json'
        metadata = _read_json(path)
        metadata['max_mask_id'] += 1
        _write_json(path, metadata)
        result = self.publish(local)
        self.assertEqual(result['copied_files'], 1)
        self.assertEqual(result['uploaded_videos'], ['alpha'])
        self.assertEqual(result['changed_videos'], ['alpha'])

    def test_reusing_stored_content_reports_changes_without_uploads(self):
        local = self.download()
        (local / 'annotations/json/alpha/frame_000000.json').write_bytes(
            (local / 'annotations/json/alpha/frame_000001.json').read_bytes())
        result = self.publish(local)
        self.assertEqual(result['copied_files'], 0)
        self.assertEqual(result['uploaded_videos'], [])
        self.assertEqual(result['changed_videos'], ['alpha'])

    def test_edits_during_hashing_do_not_seed_cache_or_publish(self):
        local = self.download()
        name = 'frames/alpha/frame_000000.jpg'
        path = local / name
        heads = self.view().heads()

        def changed_after_read(candidate):
            result = file_record(candidate)
            if candidate == path:
                path.write_bytes(b'x' * path.stat().st_size)
            return result

        with patch('core.assigned_work.file_record', side_effect=changed_after_read):
            with self.assertRaisesRegex(ValueError, 'Local files changed'):
                self.publish(local)
        self.assertEqual(self.cache.records, {})
        self.assertEqual(self.view().heads(), heads)

    def test_edits_after_cached_check_and_cancellation_do_not_publish(self):
        local = self.download()
        self.publish(local)
        heads = self.view().heads()
        with self.assertRaises(InterruptedError):
            self.publish(local, cancelled=lambda: True)
        self.change_hive(local)
        path = local / 'frames/alpha/frame_000000.jpg'

        def edit(message):
            if message.startswith('Keeping '):
                info = path.stat()
                path.write_bytes(b'x' * info.st_size)
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

        with self.assertRaisesRegex(ValueError, 'Local files changed'):
            self.publish(local, progress=edit)
        self.assertEqual(self.view().heads(), heads)

    def test_28000_references_do_not_probe_remote_media_or_virtual_project_paths(self):
        snapshot, _ = latest_snapshot(self.view())
        manifest = deepcopy(snapshot['manifest'])
        record = manifest['files']['input_data/train/beta.mp4']
        manifest['files'].update({f'input_data/train/synthetic_{i}.mp4': dict(record)
                                  for i in range(28000)})
        _write_json(snapshot['manifest_path'], manifest)
        local = self.download()
        self.change_hive(local)
        media = {snapshot_file(snapshot['manifest_path'], manifest, n)
                 for n in snapshot['manifest']['files']
                 if n.startswith(('frames/', 'input_data/')) and not n.endswith('.json')}
        lstat = Path.lstat

        def guarded_lstat(path, *args, **kwargs):
            self.assertNotIn(path, media, 'Unchanged remote media must not be stat-checked')
            if self.remote in path.parents:
                self.assertNotIn('project', path.relative_to(self.remote).parts,
                                 'Compact manifests must not probe a virtual project tree')
            return lstat(path, *args, **kwargs)

        with patch.object(Path, 'lstat', guarded_lstat), \
                patch('core.backup_integrity.check_stored_file',
                      side_effect=AssertionError('Do not scan unchanged remote files')):
            result = self.publish(local)
        files = _read_json(Path(result['path']) / 'manifest.json')['files']
        self.assertEqual(files['input_data/train/synthetic_27999.mp4'], record)
        self.assertGreater(len(files), 28000)

    def test_unknown_remote_damage_is_deferred_to_integrity_check_and_download(self):
        local = self.download()
        self.change_hive(local)
        snapshot, _ = latest_snapshot(self.view())
        name = 'frames/beta/frame_000002.jpg'
        snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name).unlink()
        result = self.publish(local)
        latest, _ = latest_snapshot(self.view())
        checked = check_backup_integrity(self.source, self.configuration,
                                        latest['reference'], latest['manifest_hash'])
        self.assertEqual(checked['status'], 'problems')
        self.assertTrue(any(name in issue['paths'] for issue in checked['issues']))
        with self.assertRaises((OSError, ValueError)):
            self.download(self.sam, ['beta'], 'damaged-download')
        self.assertFalse((self.base / 'damaged-download').exists())
        with self.assertRaisesRegex(ValueError, 'Known backup damage'):
            self.publish(local)
        self.assertEqual(Path(result['path']), latest['manifest_path'].parent)

    def test_changed_content_is_verified_even_if_object_already_exists(self):
        local = self.download()
        self.publish(local)
        name = 'annotations/json/alpha/frame_000001.json'
        (local / 'annotations/json/alpha/frame_000000.json').write_bytes((local / name).read_bytes())
        snapshot, _ = latest_snapshot(self.view())
        existing = snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name)
        existing.write_bytes(b'x' * existing.stat().st_size)
        heads = self.view().heads()
        with self.assertRaisesRegex(ValueError, 'damaged'):
            self.publish(local)
        self.assertEqual(self.view().heads(), heads)

    def test_new_upload_is_verified_before_publishing_latest_pointer(self):
        local = self.download()
        self.change_hive(local)
        heads = self.view().heads()
        from core.assigned_work import shutil
        copy = shutil.copy2

        def corrupt_copy(source, destination, *args, **kwargs):
            result = copy(source, destination, *args, **kwargs)
            if self.remote in Path(destination).parents:
                Path(destination).write_bytes(b'x' * Path(destination).stat().st_size)
            return result

        with patch('core.assigned_work.shutil.copy2', side_effect=corrupt_copy):
            with self.assertRaisesRegex(ValueError, 'failed verification'):
                self.publish(local)
        self.assertEqual(self.view().heads(), heads)

    def test_invalid_compact_manifest_paths_and_records_are_still_rejected(self):
        snapshot, _ = latest_snapshot(self.view())
        for name, record in (
            ('/frames/outside.jpg', {'size': 1, 'sha256': 'a' * 64}),
            ('frames/../outside.jpg', {'size': 1, 'sha256': 'a' * 64}),
            ('frames/bad.jpg', {'size': 1, 'sha256': 'z' * 64}),
            ('frames/bad.jpg', {'size': -1, 'sha256': 'a' * 64}),
        ):
            with self.subTest(name=name, record=record):
                manifest = deepcopy(snapshot['manifest'])
                manifest['files'][name] = record
                _write_json(snapshot['manifest_path'], manifest)
                with self.assertRaisesRegex(ValueError, 'Unsupported file'):
                    self.view().snapshot(snapshot['reference'])

    # ----- published file lists are read once per session, and written in one piece (2026-12-17) -----
    def edit(self, local, pixel):
        manager = AnnotationManager()
        manager.contributor_session = self.alex
        annotations = manager.load_frame_annotations(local, 'alpha', 0)
        annotations[0]['mask'][pixel] = 255
        manager.save_frame_annotations(local, 'alpha', 0, annotations)

    def test_no_published_file_list_is_read_and_checked_twice_in_a_session(self):
        local = self.download()
        checked, real = [], PublishedProject._check_manifest

        def check(view, manifest, contributor, path):
            checked.append(Path(path).name)
            return real(view, manifest, contributor, path)

        with patch.object(PublishedProject, '_check_manifest', check):
            for pixel in ((0, 1), (0, 2), (0, 3)):
                self.edit(local, pixel)
                published = self.publish(local)
                self.assertGreater(published['copied_files'], 0)
        # The director's version only. Each of this copy's own versions is kept from the upload that
        # wrote it, so the next upload, which builds on it, does not fetch and parse it again.
        self.assertEqual(len(checked), 1)

        # What was kept is what reading the stored file gives, in every part.
        stored = Path(published['path']) / 'manifest.json'
        stat = stored.stat()
        fingerprint, kept, parents = self.cache.manifests.get((str(stored), stat.st_size, stat.st_mtime_ns))
        self.assertEqual(kept, _read_json(stored))
        self.assertEqual(json.dumps(kept, sort_keys=True), json.dumps(_read_json(stored), sort_keys=True))
        self.assertEqual(fingerprint, _digest(stored))
        fresh = PublishedProject(self.source, self.configuration, ManifestCache())
        reference = (self.alex['id'], stored.parent.name)
        read = fresh.snapshot(reference)
        self.assertEqual((read['manifest_hash'], read['manifest'], read['parents']), (fingerprint, kept, parents))
        # And a reader with the cache gets it without parsing anything.
        with patch.object(PublishedProject, '_check_manifest', side_effect=AssertionError('read again')):
            again = PublishedProject(self.source, self.configuration, self.cache.manifests).snapshot(reference)
        self.assertEqual(again['manifest'], read['manifest'])

    def test_a_large_value_written_in_pieces_is_the_same_text(self):
        from core import project_sync
        rng_names = [f'frames/video_{n % 7}/frame_{n:06d}.jpg' for n in range(53)]
        files = {name: {'size': n * 37, 'sha256': f'{n:064x}'} for n, name in enumerate(rng_names)}
        values = [
            {'format': 3, 'files': files, 'empty': {}, 'list': list(range(41)), 'nested': {'a': [1, {'b': None}], 'c': 'd"e'},
             'unicode': 'naïve ☃', 'number': 1.5, 'flag': True, 7: 'a number as a key'},
            files, list(files.items()), {'only': 'small'}, [], {}, [files, files],
            {'big list': [{'n': n, 'text': 'x' * (n % 5)} for n in range(60)], 'after': 1},
        ]
        for piece in (1, 2, 5, 16, 52, 53, 54, 10 ** 6):
            with patch.object(project_sync, 'PIECE', piece):
                for value in values:
                    self.assertEqual(project_sync._dumps_in_pieces(value), json.dumps(value), piece)
        with patch.object(project_sync, 'PIECE', 5):
            target = self.base / 'pieces.json'
            _write_json(target, values[0], compact=True)
            self.assertEqual(target.read_text(), json.dumps(values[0]))

    def test_a_stored_file_list_changed_after_it_was_read_still_stops_the_upload(self):
        local = self.download()
        self.edit(local, (0, 1))
        first = self.publish(local)
        self.edit(local, (0, 2))
        # An upload reads the first version's list, then is stopped by a save: the list stays in memory.
        with patch('core.annotation_work.build_index', side_effect=LocalFilesChanged('saved meanwhile')):
            with self.assertRaises(LocalFilesChanged):
                self.publish(local)
        stored = Path(first['path']) / 'manifest.json'
        stat, data = stored.stat(), stored.read_bytes()
        digest = _read_json(stored)['files']['annotations/project.json']['sha256']
        other = ('0' if digest[0] != '0' else '1') + digest[1:]
        stored.chmod(0o644)
        stored.write_bytes(data.replace(digest.encode(), other.encode(), 1))  # same size
        os.utime(stored, ns=(stat.st_atime_ns, stat.st_mtime_ns))            # same modification time
        self.assertEqual(stored.stat().st_size, stat.st_size)
        heads = latest_snapshot(self.view())[1]
        with self.assertRaisesRegex(ValueError, 'published manifest changed'):
            self.publish(local)
        self.assertEqual(latest_snapshot(PublishedProject(self.source, self.configuration, ManifestCache()))[1], heads)

    def test_a_kept_file_list_is_whole_however_it_was_first_asked_for(self):
        kept = ManifestCache()
        view = PublishedProject(self.source, self.configuration, manifests=kept)
        reference = next(iter(view.heads().items()))  # reads it for its summary only
        summary = view.snapshot(reference, metadata_only=True)
        self.assertNotIn('files', summary['manifest'])
        again = PublishedProject(self.source, self.configuration, manifests=kept)
        with patch.object(PublishedProject, '_check_manifest', side_effect=AssertionError('read again')):
            whole = again.snapshot(reference)
        plain = PublishedProject(self.source, self.configuration).snapshot(reference)
        for key in ('manifest', 'manifest_hash', 'parents'):
            self.assertEqual(whole[key], plain[key])
        self.assertIn('annotations/project.json', whole['manifest']['files'])

    def test_only_the_few_most_recently_used_file_lists_are_kept(self):
        kept = ManifestCache(limit=2)
        for name in 'abc':
            kept.put(name, name.upper())
        self.assertIsNone(kept.get('a'))
        self.assertEqual(kept.get('b'), 'B')
        kept.put('d', 'D')  # 'b' was used more recently than 'c'
        self.assertIsNone(kept.get('c'))
        self.assertEqual((kept.get('b'), kept.get('d')), ('B', 'D'))

    def test_the_new_version_s_file_list_is_written_on_one_line_and_reads_back(self):
        local = self.download()
        self.edit(local, (0, 1))
        result = self.publish(local)
        stored = Path(result['path']) / 'manifest.json'
        self.assertNotIn(b'\n', stored.read_bytes())
        snapshot, _ = latest_snapshot(self.view())
        self.assertEqual(snapshot['manifest_path'], stored)
        self.assertEqual(snapshot['manifest'], _read_json(stored))


if __name__ == '__main__':
    unittest.main()
