"""A director publishes after taking contributors' work in by intake or review, and while Dropbox tags files.

Disposable projects and a disposable shared folder only.
"""

import os
import stat
import unittest
from unittest.mock import patch

from core.assigned_work import latest_snapshot
from core.intake import CHANGED_HERE
from core.project_sync import (SyncConflictError, _read_json, _read_local_state, publication_estimate,
                               snapshot_file, sync_project)
from core.sync_ancestry import settled_heads
from scripts import test_intake as intake_tests

FRAME = 'annotations/png/alpha/frame_000000.png'


def touch_ctime(path):
    """What Dropbox does to a file it has uploaded: an extended attribute, which changes only the ctime."""
    before = os.stat(path)
    os.chmod(path, stat.S_IMODE(before.st_mode))  # any metadata change moves the ctime
    after = os.stat(path)
    assert (after.st_size, after.st_mtime_ns, after.st_ino) == (before.st_size, before.st_mtime_ns, before.st_ino)


class PublishAfterIntakeTests(unittest.TestCase):
    setUp = intake_tests.IntakeTests.setUp
    view = intake_tests.IntakeTests.view
    download = intake_tests.IntakeTests.download
    status = intake_tests.IntakeTests.status
    edit = intake_tests.IntakeTests.edit
    publish = intake_tests.IntakeTests.publish
    plan = intake_tests.IntakeTests.plan
    intake = intake_tests.IntakeTests.intake
    files = intake_tests.IntakeTests.files
    approve = intake_tests.IntakeTests.approve

    def director_publish(self, **options):
        return sync_project(self.source, self.configuration, self.coordinator, **options)

    def published(self, name):
        snapshot, _ = latest_snapshot(self.view())
        return snapshot_file(snapshot['manifest_path'], snapshot['manifest'], name).read_bytes()

    def recorded(self):
        known = _read_local_state(self.source, self.project_id)['destinations'][self.configuration['root_id']]
        return known['heads']

    def test_the_director_publishes_after_taking_an_upload_in(self):
        self.publish()  # Alex uploads unfinished work on alpha
        self.intake()
        self.edit(self.source, 'beta', 1, self.coordinator)  # the director's own work elsewhere
        self.director_publish()
        self.assertEqual(self.published(FRAME), (self.source / FRAME).read_bytes())  # Alex's work went out
        self.assertEqual(self.recorded(), self.view().heads())

    def test_edits_made_here_after_an_intake_are_published(self):
        self.publish()
        self.intake()
        self.edit(self.source, 'alpha', 0, self.coordinator, pixel=(2, 2))  # corrects what came in
        self.director_publish()
        self.assertEqual(self.published(FRAME), (self.source / FRAME).read_bytes())

    def test_an_upload_not_taken_in_blocks_the_publish_and_is_named(self):
        self.publish()
        before = self.view().heads()
        with self.assertRaises(SyncConflictError) as raised:
            self.director_publish()
        self.assertIn(FRAME, str(raised.exception))
        self.assertIn('alpha', str(raised.exception))
        self.assertIn('Nothing was published', str(raised.exception))
        self.assertEqual(self.view().heads(), before)

    def test_an_upload_intake_skipped_still_blocks_the_publish(self):
        self.publish()
        self.intake()
        self.edit(self.source, 'alpha', 0, self.coordinator, pixel=(2, 2))
        self.publish(pixel=(1, 1))  # their next version, on the frame changed here
        self.assertEqual(self.intake()['skipped'], {'alpha': CHANGED_HERE})
        with self.assertRaisesRegex(SyncConflictError, 'alpha'):
            self.director_publish()

    def test_the_director_publishes_after_approving_a_review_with_corrections(self):
        self.publish(ready=True)
        self.approve(correct=True)  # publishes the corrected video as a director revision
        self.assertEqual(self.status()[0], 'Accepted')
        self.edit(self.source, 'alpha', 0, self.coordinator, pixel=(3, 3))  # and keeps working on it
        self.edit(self.source, 'beta', 1, self.coordinator)
        self.director_publish()
        self.assertEqual(self.published(FRAME), (self.source / FRAME).read_bytes())

    def test_an_unknown_starting_point_still_gets_the_general_refusal(self):
        self.publish()
        with self.assertRaisesRegex(SyncConflictError, "recorded starting point"):
            settled_heads(self.source, self.configuration, self.view().heads(), {})

    def test_a_file_tagged_by_dropbox_during_the_publish_does_not_stop_it(self):
        self.edit(self.source, 'beta', 1, self.coordinator)
        target = self.source / 'annotations/png/beta/frame_000001.png'

        def progress(text):
            if text.startswith('Summarizing annotation work'):
                touch_ctime(target)

        self.director_publish(progress=progress)
        self.assertEqual(self.published('annotations/png/beta/frame_000001.png'), target.read_bytes())

    def test_a_file_rewritten_during_the_publish_still_stops_it(self):
        self.edit(self.source, 'beta', 1, self.coordinator)
        target = self.source / 'annotations/png/beta/frame_000001.png'
        before = self.view().heads()

        def progress(text):
            if text.startswith('Summarizing annotation work'):
                kept = os.stat(target)
                data = bytearray(target.read_bytes())
                data[-1] ^= 1  # same size; the modification time is put back
                target.write_bytes(bytes(data))
                os.utime(target, ns=(kept.st_atime_ns, kept.st_mtime_ns))

        with self.assertRaisesRegex(ValueError, 'changed during sync'):
            self.director_publish(progress=progress)
        self.assertEqual(self.view().heads(), before)

    def test_a_preview_survives_dropbox_tagging_files_before_the_publish(self):
        self.edit(self.source, 'beta', 1, self.coordinator)
        estimate = publication_estimate(self.source, self.configuration, self.coordinator)
        touch_ctime(self.source / 'annotations/png/beta/frame_000001.png')
        self.director_publish(estimate=estimate)


class RevisionOrderTests(unittest.TestCase):
    def test_revisions_published_in_the_same_second_are_ordered_by_their_history(self):
        from core.sync_ancestry import _moved_forward
        parents = {'20261206T195515-7d5730b8': '20261206T195515-e541bc8d',  # published second, sorts first
                   '20261206T195515-e541bc8d': '20261206T195514-00000000'}

        class View:
            def snapshot(self, reference, metadata_only=False):
                parent = parents.get(reference[1])
                return {'parents': {'me': parent} if parent else {}}

        view = View()
        self.assertTrue(_moved_forward(view, 'me', '20261206T195515-e541bc8d', '20261206T195515-7d5730b8'))
        self.assertFalse(_moved_forward(view, 'me', '20261206T195515-7d5730b8', '20261206T195515-e541bc8d'))
        self.assertTrue(_moved_forward(view, 'me', '20261206T195514-00000000', '20261206T195515-7d5730b8'))
        self.assertFalse(_moved_forward(view, 'me', '20261206T195515-e541bc8d', '20261206T195514-00000000'))
        self.assertFalse(_moved_forward(view, 'me', '20261206T195515-e541bc8d', None))


if __name__ == '__main__':
    unittest.main()
