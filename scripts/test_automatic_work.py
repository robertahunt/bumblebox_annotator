"""Automatic completion/publication and advisory device presence in temporary projects."""

from unittest.mock import patch
from uuid import uuid4
import time
import unittest

from core.annotation_work import mark_finished
from core.assigned_work import (LocalFilesChanged, accept_submission, latest_snapshot, publish_work,
                               read_assignments, save_assignments, shared_assignment_progress)
from core.project_sync import SyncConflictError, _inventory, _read_json, _write_json
from core.project_update import PreparedUpdate
from core.work_session import WorkSession, publish_report, read_reports
from scripts import test_assigned_work as fixtures
from scripts import test_shared_progress as progress_tests


class AutomaticWorkTests(unittest.TestCase):
    setUp = fixtures.AssignedWorkTests.setUp
    view = fixtures.AssignedWorkTests.view
    download = fixtures.AssignedWorkTests.download
    change = fixtures.AssignedWorkTests.change
    status = fixtures.AssignedWorkTests.status
    assign = progress_tests.SharedProgressTests.assign

    def device(self, name='Computer A'):
        return dict(self.alex, device={'id': str(uuid4()), 'name': name})

    def test_partial_completion_then_ready_and_unchanged_retry(self):
        self.assign()
        local = self.download()
        mark_finished(local, 'alpha', 0, 'bee', self.alex)
        self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], [])
        self.assertEqual(self.status()[0], 'In Progress')
        mark_finished(local, 'alpha', 1, 'bee', self.alex)
        first = publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertEqual(first['ready'], ['alpha'])
        self.assertEqual(self.status()[0], 'Ready for Review')
        again = publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertTrue(again['unchanged'])
        self.assertEqual(again['path'], first['path'])

    def test_edit_invalidates_completion_and_withdraws_ready(self):
        self.assign('hive')
        local = self.download()
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        mark_finished(local, 'alpha', 0, 'hive', self.alex, complete=False)
        self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], [])
        self.assertEqual(self.status()[0], 'In Progress')

    def test_changed_geometry_requires_new_completion(self):
        self.assign()
        local = self.download()
        for frame in (0, 1):
            mark_finished(local, 'alpha', frame, 'bee', self.alex)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.change(local)
        self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], [])

    def test_shared_hive_needs_one_finish_not_bee_completion(self):
        self.assign('hive')
        local = self.download()
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], ['alpha'])

    def test_unspecified_task_is_not_guessed_from_last_button(self):
        local = self.download()
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], [])

    def test_unchanged_legacy_manual_submission_survives_adopting_automation(self):
        local = self.download()
        publish_work(local, self.configuration, self.alex, ready=['alpha'])
        prior = self.status()
        result = publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertTrue(result['unchanged'])
        self.assertEqual(self.status(), prior)

    def test_pending_import_review_blocks_submission(self):
        self.assign('hive')
        local = self.download()
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        from core.annotation_work import summarize as real_summary
        def pending(*args, **kwargs):
            return dict(real_summary(*args, **kwargs), state='needs_review')
        with patch('core.annotation_work.summarize', side_effect=pending):
            self.assertEqual(publish_work(local, self.configuration, self.alex, auto_ready=True)['ready'], [])

    def test_same_profile_two_computers_never_overwrite(self):
        self.assign('hive')
        first, second = self.download(), self.download(name='other-computer')
        mark_finished(first, 'alpha', 0, 'hive', self.alex)
        publish_work(first, self.configuration, self.alex, auto_ready=True)
        self.change(second)
        before = _inventory(second, True, with_identity=True)
        with self.assertRaises(SyncConflictError):
            publish_work(second, self.configuration, self.alex, auto_ready=True)
        self.assertEqual(before, _inventory(second, True, with_identity=True))

    def test_review_badge_persists_and_accepted_video_is_not_resubmitted_with_other_edits(self):
        self.choices = {v: {'contributor': self.alex, 'frames': [0], 'task': 'hive'} for v in ('alpha', 'beta')}
        save_assignments(self.source, self.configuration, self.coordinator, self.choices,
                         read_assignments(self.view())['revision'])
        local = self.download(videos=['alpha', 'beta'])
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        result = shared_assignment_progress(self.configuration, self.project_id, self.coordinator, {})
        self.assertEqual([r['video'] for r in result['review_ready']], ['alpha'])
        _, revision = self.status()
        PreparedUpdate(self.source, self.configuration, (self.alex['id'], revision)).apply()
        accept_submission(self.source, self.configuration, self.coordinator, 'alpha', revision)
        self.change(local, 'beta', 0)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertEqual(self.status(), ('Accepted', revision))
        self.assertEqual(shared_assignment_progress(self.configuration, self.project_id,
                         self.coordinator, {})['review_ready'], [])

    def test_metadata_only_change_does_not_reuse_a_mismatched_review_receipt(self):
        self.assign('hive')
        local = self.download()
        mark_finished(local, 'alpha', 0, 'hive', self.alex)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        previous = self.status()[1]
        path = local / 'frames/alpha/video_metadata.json'
        value = _read_json(path)
        value['max_mask_id'] += 1
        _write_json(path, value)
        publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertEqual(self.status()[0], 'Ready for Review')
        self.assertNotEqual(self.status()[1], previous)

    def test_outbox_survives_restart_and_never_enters_annotation_backups(self):
        local = self.download()
        before = _inventory(local, True)
        actor = self.device()
        session = WorkSession(local, actor)
        session.start()
        session.changed('alpha', queue=True, completed=True)
        session.failed('Offline')
        session.end()
        restarted = WorkSession(local, actor)
        self.assertTrue(restarted.data['pending'])
        self.assertEqual(restarted.data['state'], 'closed')
        self.assertEqual(before, _inventory(local, True))
        restarted.published({'ready': ['alpha']})
        self.assertFalse(WorkSession(local, actor).data['pending'])

    def test_the_time_of_the_last_edit_alone_is_not_written_on_every_save(self):
        local = self.download()
        actor = self.device()
        session = WorkSession(local, actor)
        session.start()
        on_disk = lambda: WorkSession(local, actor).data
        with patch('core.work_session._write_json', wraps=_write_json) as written:
            session.changed('alpha', queue=True)            # queues an upload: written at once
            self.assertEqual(written.call_count, 1)
            self.assertTrue(on_disk()['pending'])
            for _ in range(5):                               # five more saves: only the time moves
                session.changed('alpha', queue=True)
            self.assertEqual(written.call_count, 1)
            self.assertNotEqual(session.data['last_edited_at'], on_disk()['last_edited_at'])
            session.changed('beta', queue=True)              # another video: at once
            self.assertEqual((written.call_count, on_disk()['last_video']), (2, 'beta'))
            session.changed('beta', queue=True, completed=True)  # a completed frame: at once
            self.assertEqual(written.call_count, 3)
            self.assertEqual(on_disk()['last_completion_at'], session.data['last_completion_at'])
            session.published({'ready': []})                 # the upload clears the queue
            session.changed('beta', queue=True)              # so the next save queues one again
            self.assertEqual(written.call_count, 5)
            self.assertTrue(on_disk()['pending'])
            session._written_at -= WorkSession.EDIT_TIME_WRITTEN_EVERY  # long enough ago
            session.changed('beta', queue=True)
            self.assertEqual(written.call_count, 6)
            self.assertEqual(on_disk()['last_edited_at'], session.data['last_edited_at'])
        # Whatever was not written yet goes out with the next write of the record.
        session.changed('beta', queue=True)
        session.end()
        self.assertEqual(on_disk()['last_edited_at'], session.data['last_edited_at'])
        self.assertEqual(session.report()['last_edited_at'], session.data['last_edited_at'])

    def test_heartbeat_bounded_separate_devices_and_not_a_false_online_claim(self):
        local = self.download()
        a = WorkSession(local, self.device())
        b = WorkSession(local, self.device('Computer B'))
        for session in (a, b):
            session.start()
            session.changed('alpha', queue=True)
            publish_report(self.configuration, session.report())
        a.end()
        for _ in range(3):
            publish_report(self.configuration, a.report())
        records = read_reports(self.view(), self.alex['id'])
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r['pending'] for r in records))
        self.assertEqual({r['state'] for r in records}, {'open', 'closed'})
        self.assertTrue(all('reported_at' in r and 'online' not in r for r in records))
        self.assertTrue(all('upload_error' not in r for r in records))
        offline = dict(self.configuration, root=str(self.base / 'absent'))
        with self.assertRaises((ValueError, OSError)):
            publish_report(offline, a.report())
        self.assertEqual(read_reports(self.view(), self.alex['id']), records)
        self.assertTrue(WorkSession(local, a.actor).data['pending'])

    # ----- uploading while annotation and saving carry on (2026-12-17) -----
    def test_a_save_that_lands_during_an_upload_stops_it_before_anything_is_published(self):
        local = self.download()
        self.change(local)
        before = latest_snapshot(self.view())[1]
        from core import annotation_work
        real = annotation_work.build_index

        def edit_then_summarize(*args, **kwargs):
            # The app saves a further edit to the frame, late in the upload.
            manager = self.manager_for(local)
            annotations = manager.load_frame_annotations(local, 'alpha', 0)
            annotations[0]['mask'][2, 2] = 255
            manager.save_frame_annotations(local, 'alpha', 0, annotations)
            return real(*args, **kwargs)

        with patch('core.annotation_work.build_index', side_effect=edit_then_summarize):
            with self.assertRaises(LocalFilesChanged):
                publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertEqual(latest_snapshot(self.view())[1], before)  # no new shared version
        # Still an ordinary upload afterwards, with both saves in it.
        result = publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertNotIn('unchanged', result)
        self.assertNotEqual(latest_snapshot(self.view())[1], before)

    def test_saving_again_without_changes_during_an_upload_does_not_stop_it(self):
        """A save that has nothing new leaves its files alone, so the upload's files are still the same."""
        local = self.download()
        self.change(local)
        before = latest_snapshot(self.view())[1]
        from core import annotation_work
        real = annotation_work.build_index

        def save_again_then_summarize(*args, **kwargs):
            manager = self.manager_for(local)
            manager.save_frame_annotations(local, 'alpha', 0, manager.load_frame_annotations(local, 'alpha', 0))
            shared, _ = manager.load_video_annotations(local, 'alpha')
            manager.save_video_annotations(local, 'alpha', shared)
            return real(*args, **kwargs)

        with patch('core.annotation_work.build_index', side_effect=save_again_then_summarize):
            result = publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertGreater(result['copied_files'], 0)
        self.assertNotEqual(latest_snapshot(self.view())[1], before)

    def test_a_file_saved_again_between_reading_and_copying_is_a_local_change_not_a_damaged_copy(self):
        import shutil
        local = self.download()
        self.change(local)
        real, saved_again = shutil.copy2, []

        def copy(source, target, **kwargs):
            # Just as this frame's metadata is about to be copied, the app saves the frame again.
            if not saved_again and str(source).endswith('annotations/json/alpha/frame_000000.json'):
                saved_again.append(True)
                anns = self.manager_for(local).load_frame_annotations(local, 'alpha', 0)
                anns[0]['mask'][1, 1] = 255
                self.manager_for(local).save_frame_annotations(local, 'alpha', 0, anns)
            return real(source, target, **kwargs)

        with patch('core.assigned_work.shutil.copy2', side_effect=copy):
            with self.assertRaises(LocalFilesChanged):
                publish_work(local, self.configuration, self.alex, auto_ready=True)
        self.assertTrue(saved_again)

    def manager_for(self, local):
        from core.annotation import AnnotationManager
        manager = AnnotationManager()
        manager.contributor_session = self.alex
        return manager

    def test_the_first_and_last_looks_at_the_files_wait_for_a_save_in_progress(self):
        """A save writes several files; the upload must never list them part-way through one."""
        from threading import Event, RLock, Thread
        local = self.download()
        self.change(local)
        lock, messages, done = RLock(), [], Event()
        outcome = {}

        def upload():
            try:
                outcome['result'] = publish_work(local, self.configuration, self.alex, auto_ready=True,
                                                 progress=messages.append, local_lock=lock)
            except Exception as exc:
                outcome['error'] = exc
            done.set()

        with lock:  # a save is being written
            thread = Thread(target=upload)
            thread.start()
            deadline = time.monotonic() + 10
            while not any('Checking local file metadata' in m for m in messages):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
            time.sleep(0.3)
            self.assertFalse(done.is_set())
            self.assertFalse(any(m.startswith('Local check') for m in messages))  # not listed yet
        self.assertTrue(done.wait(20))
        thread.join()
        self.assertNotIn('error', outcome)
        self.assertEqual(outcome['result']['copied_files'] > 0, True)

        class Counting:
            entered = 0

            def __enter__(self):
                Counting.entered += 1

            def __exit__(self, *exc):
                return False

        self.change(local)
        publish_work(local, self.configuration, self.alex, auto_ready=True, local_lock=Counting())
        self.assertGreaterEqual(Counting.entered, 2)  # the first listing and the last


class AutomaticWorkGuiTests(unittest.TestCase):
    from scripts import test_project_home as gui_fixtures
    setUpClass = gui_fixtures.ProjectHomeTests.__dict__['setUpClass']
    setUp = gui_fixtures.ProjectHomeTests.setUp
    tearDown = gui_fixtures.ProjectHomeTests.tearDown
    view = gui_fixtures.ProjectHomeTests.view
    download = gui_fixtures.ProjectHomeTests.download
    load = gui_fixtures.ProjectHomeTests.load

    def prepare(self):
        from gui.lab_startup import set_working_locally
        set_working_locally(False)
        self.addCleanup(set_working_locally, False)
        self.alex['device'] = {'id': str(uuid4()), 'name': 'Test computer'}
        self.choices['alpha']['task'] = 'hive'
        save_assignments(self.source, self.configuration, self.coordinator, self.choices,
                         read_assignments(self.view())['revision'])
        flow = self.load(assigned=True)
        auto = flow.automatic_work
        auto.timer.stop()
        return flow, auto

    def wait_worker(self, auto):
        from PyQt6.QtTest import QTest
        deadline = time.monotonic() + 10
        while auto.worker:
            QTest.qWait(10)
            self.assertLess(time.monotonic(), deadline)

    def test_offline_finish_stays_queued_then_automatic_verified_submission(self):
        from gui.lab_startup import set_working_locally
        flow, auto = self.prepare()
        mark_finished(self.window.project_path, 'alpha', 0, 'hive', self.alex)
        flow.saved()
        auto.saved(completed=True)
        set_working_locally(True)
        auto.retry()
        self.assertIsNone(auto.worker)
        self.assertTrue(auto.pending())
        self.assertIn('waiting for connection', auto.description())
        set_working_locally(False)
        auto.retry()
        self.wait_worker(auto)
        self.assertFalse(auto.pending())
        self.assertFalse(self.window._sync_in_progress)
        self.assertEqual(auto.session.data['ready'], ['alpha'])
        self.assertTrue(read_reports(self.view()))

    def test_heartbeat_runs_during_unsaved_stroke_without_publishing_masks(self):
        flow, auto = self.prepare()
        auto.saved()
        self.window.current_frame_modified = True
        self.window.canvas.is_drawing = True
        with patch('gui.automatic_work.publish_work', side_effect=AssertionError('Do not publish during a stroke')):
            auto.retry()
            self.wait_worker(auto)
        self.window.canvas.is_drawing = False
        self.window.current_frame_modified = False
        self.assertTrue(auto.pending())
        self.assertEqual(len(read_reports(self.view())), 1)
        with patch('gui.automatic_work.publish_report') as write:
            auto.tick()
            write.assert_not_called()

    def test_heartbeat_interval_is_thirty_minutes_and_updates_one_record(self):
        flow, auto = self.prepare()
        with patch('gui.automatic_work.publish_report', wraps=publish_report) as report:
            auto.tick()
            self.wait_worker(auto)
            initial = auto.last_report
            self.assertEqual(report.call_count, 1)
            with patch('gui.automatic_work.monotonic', return_value=initial + 1799):
                auto.tick()
                self.assertIsNone(auto.worker)
            with patch('gui.automatic_work.monotonic', return_value=initial + 1801):
                auto.tick()
                self.wait_worker(auto)
            self.assertEqual(report.call_count, 2)
        self.assertEqual(len(read_reports(self.view())), 1)

    def test_conflict_retains_queue_and_requires_explicit_retry(self):
        flow, auto = self.prepare()
        auto.saved()
        with patch('gui.automatic_work.publish_work', side_effect=SyncConflictError('Other computer changed alpha')):
            auto.retry()
            self.wait_worker(auto)
        self.assertTrue(auto.pending())
        self.assertTrue(auto.blocked)
        self.assertIn('needs attention', auto.description())
        self.assertFalse(self.window._sync_in_progress)

    def test_close_offline_retains_queue_and_end_report_without_network(self):
        from gui.lab_startup import set_working_locally
        flow, auto = self.prepare()
        auto.saved(completed=True)
        set_working_locally(True)
        with patch('gui.automatic_work.publish_work') as upload, patch('gui.automatic_work.publish_report') as report:
            self.assertTrue(auto.finish_session())
            upload.assert_not_called()
            report.assert_not_called()
        journal = WorkSession(auto.session.project, auto.session.actor)
        self.assertTrue(journal.data['pending'])
        self.assertEqual(journal.data['state'], 'closed')
        journal.start()
        self.assertTrue(journal.data['previous_session_ended_at'])

    def test_activity_failure_cannot_erase_verified_upload(self):
        flow, auto = self.prepare()
        mark_finished(self.window.project_path, 'alpha', 0, 'hive', self.alex)
        auto.saved(completed=True)
        with patch('gui.automatic_work.publish_report', side_effect=OSError('activity folder read-only')):
            auto.retry()
            self.wait_worker(auto)
        self.assertFalse(auto.pending())
        self.assertEqual(auto.session.data['ready'], ['alpha'])

    def test_ready_badge_and_device_reports_render_without_claiming_online(self):
        from PyQt6.QtTest import QTest
        from scripts.test_shared_progress import SharedProgressGuiTests
        flow, auto = self.prepare()
        mark_finished(self.window.project_path, 'alpha', 0, 'hive', self.alex)
        auto.saved(completed=True)
        auto.retry()
        self.wait_worker(auto)
        inbox = flow.home.inbox
        inbox.request_progress(force=True)
        SharedProgressGuiTests.wait_progress(self, inbox)
        # Use the director view, which does not require downloading their own assignments.
        inbox.progress_result = shared_assignment_progress(
            self.configuration, self.project_id, self.coordinator, {})
        inbox.update_progress_rows()
        self.assertFalse(flow.review_notification.isHidden())
        self.assertIn('1 ready', flow.review_notification.text())
        self.assertIn('Test computer', inbox.activity_note.text())
        self.assertIn('last heard from', inbox.activity_note.text())
        # Render an actual director session after the contributor's verified upload.
        self.window._discard_annotation_view()
        self.window.project_path = None
        self.window.set_contributor(self.coordinator)
        self.window.load_project(self.source)
        flow.show_home()
        self.window.show()
        self.window.resize(1200, 850)
        deadline = time.monotonic() + 10
        while not (inbox.progress_result or {}).get('review_ready'):
            QTest.qWait(10)
            self.assertLess(time.monotonic(), deadline,
                (inbox.summary.text(), inbox.progress_error, inbox.progress_context))
        SharedProgressGuiTests.wait_progress(self, inbox)
        self.assertFalse(flow.review_notification.isHidden())
        self.assertFalse(inbox.activity_note.isHidden())
        self.window.grab().save('/tmp/bumblebox-automatic-work.png')

    # ----- uploads run in the background: no dialog, annotation and saving carry on (2026-12-17) -----
    @staticmethod
    def uploaded(**extra):
        return dict({'ready': [], 'path': 'shared', 'copied_files': 1, 'uploaded_videos': ['alpha'],
                     'changed_videos': ['alpha']}, **extra)

    def test_an_upload_shows_no_dialog_and_does_not_hold_back_saving_or_closing(self):
        from threading import Event
        from PyQt6.QtWidgets import QApplication
        flow, auto = self.prepare()
        auto.saved()
        started, release = Event(), Event()

        def slow_upload(*args, **kwargs):
            started.set()
            release.wait(10)
            return self.uploaded()

        with patch('gui.automatic_work.publish_work', side_effect=slow_upload) as upload, \
                patch('gui.automatic_work.publish_report'):
            auto.retry()
            self.assertTrue(started.wait(10))
            try:
                self.assertTrue(auto.uploading())
                self.assertIsNone(QApplication.activeModalWidget())
                self.assertIs(upload.call_args.kwargs['local_lock'], self.window.annotation_manager.save_lock)
                # Other shared-folder actions wait for the upload; the window itself is not held.
                self.assertTrue(self.window._sync_in_progress)
                self.assertFalse(self.window._sync_operation)
                self.assertFalse(self.window.sync_project_action.isEnabled())
                self.assertIn('uploading', auto.description())
                # Autosave is not held back.
                self.window.current_frame_modified = True
                with patch.object(self.window, '_save_annotation_sources') as save:
                    flow.autosave()
                    save.assert_called_once_with(use_background=True)
                self.window.current_frame_modified = False
            finally:
                release.set()
            self.wait_worker(auto)
        self.assertFalse(self.window._sync_in_progress)
        self.assertFalse(auto.pending())
        self.assertTrue(self.window.sync_project_action.isEnabled())

    def test_a_save_during_an_upload_keeps_the_work_queued_and_the_next_quiet_moment_uploads_it(self):
        flow, auto = self.prepare()
        auto.saved()
        with patch('gui.automatic_work.publish_work',
                   side_effect=LocalFilesChanged('Local files changed while publishing. Save and retry.')):
            auto.retry()
            self.wait_worker(auto)
        self.assertTrue(auto.pending())
        self.assertFalse(auto.blocked)
        self.assertIn('queued', auto.description())
        self.assertFalse(auto.session.data.get('upload_error'))  # nothing went wrong, nothing to report
        self.assertEqual(auto.last_attempt, 0.0)  # not a failed attempt: no one-minute wait
        self.assertGreater(auto.due, time.monotonic())  # but not at once either
        auto.tick()
        self.assertIsNone(auto.worker)
        with patch('gui.automatic_work.monotonic', return_value=time.monotonic() + 60):
            auto.tick()
            self.assertTrue(auto.uploading())
            self.wait_worker(auto)
        self.assertFalse(auto.pending())
        self.assertFalse(auto.blocked)

    def test_closing_during_an_upload_stops_it_and_the_session_end_uploads_what_is_left(self):
        from threading import Event
        flow, auto = self.prepare()
        auto.saved()
        started, calls = Event(), []

        def upload(*args, cancelled, **kwargs):
            calls.append(1)
            if len(calls) == 1:  # the background upload, stopped by closing
                started.set()
                deadline = time.monotonic() + 10
                while not cancelled() and time.monotonic() < deadline:
                    time.sleep(0.01)
                raise InterruptedError('Publishing cancelled; local work remains saved.')
            return self.uploaded()

        with patch('gui.automatic_work.publish_work', side_effect=upload), \
                patch('gui.automatic_work.publish_report'):
            auto.retry()
            self.assertTrue(started.wait(10))
            self.assertTrue(auto.finish_session())
        self.assertEqual(len(calls), 2)
        self.assertFalse(auto.blocked)
        self.assertFalse(auto.pending())


if __name__ == '__main__':
    unittest.main()
