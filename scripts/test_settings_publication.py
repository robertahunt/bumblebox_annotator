"""Publishing keypoint settings on their own, using disposable projects only."""

import json
from pathlib import Path
import shutil
import unittest

from core import keypoints as kp
from core.assigned_work import PROJECT_SETTINGS, latest_snapshot, publish_work, workspace
from core.assigned_workspace import PreparedAssignedDownload
from core.project_sync import LOCAL_STATE, SyncConflictError, _read_json, _write_json, snapshot_file, sync_project
from core.settings_publication import (NOTE, describe_change, keypoint_settings_status,
                                       publish_keypoint_settings)
from scripts import test_assigned_work as backend

BODY = kp.KeypointConfig(names=('head', 'thorax', 'abdomen_tip'))


class KeypointSettingsPublicationTests(unittest.TestCase):
    setUp = backend.AssignedWorkTests.setUp
    view = backend.AssignedWorkTests.view
    download = backend.AssignedWorkTests.download
    change = backend.AssignedWorkTests.change

    def publish_body_keypoints(self):
        """A full publish of the project with a three-point keypoint list."""
        kp.save_project_config(self.source, BODY)
        sync_project(self.source, self.configuration, self.coordinator)

    def published(self):
        snapshot, heads = latest_snapshot(self.view())
        return snapshot, heads

    def published_settings(self):
        snapshot, _ = self.published()
        return snapshot_file(snapshot['manifest_path'], snapshot['manifest'], PROJECT_SETTINGS).read_bytes()

    def recorded(self):
        return _read_json(self.source / 'annotations' / LOCAL_STATE)['destinations'][self.configuration['root_id']]

    def settings_publish(self):
        return publish_keypoint_settings(self.source, self.configuration, self.coordinator)

    def take_in(self, local, video='alpha', frame='frame_000000'):
        """Give the full project the contributor's version of one frame, as intake would."""
        for path in (local / 'annotations').glob(f'*/{video}/{frame}*'):
            target = self.source / path.relative_to(local)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    def test_publishes_only_keypoint_settings_and_assigned_copies_take_them(self):
        self.publish_body_keypoints()
        local = self.download()
        self.assertEqual(kp.read_project_config(local).names, BODY.names)
        before, heads = self.published()

        kp.save_project_config(self.source, kp.default_config())
        self.change(self.source, 'beta', 1, self.coordinator)  # an unpublished edit in the full project
        status = keypoint_settings_status(self.source, self.configuration)
        self.assertTrue(status['changed'])
        self.assertEqual(status['published']['names'], list(BODY.names))
        self.assertEqual(len(status['local']['names']), 24)
        self.assertIn('Added: thorax_abdomen_joint', describe_change(status))

        result = self.settings_publish()
        self.assertFalse(result['unchanged'])
        self.assertEqual(result['copied_files'], 1)
        after, new_heads = self.published()
        self.assertEqual(Path(result['path']), after['manifest_path'].parent)
        old, new = before['manifest']['files'], after['manifest']['files']
        self.assertEqual({name for name in old.keys() | new.keys() if old.get(name) != new.get(name)},
                         {PROJECT_SETTINGS})  # the beta edit stayed local
        self.assertEqual(self.published_settings(), (self.source / PROJECT_SETTINGS).read_bytes())
        manifest = after['manifest']
        self.assertEqual(manifest['contributor']['id'], self.coordinator['id'])
        self.assertEqual(manifest['base_heads'], heads)
        self.assertEqual(manifest['publication'], 'latest')
        self.assertNotIn('assigned_work', manifest)
        self.assertEqual(manifest['annotation_work']['version'], before['manifest']['annotation_work']['version'])
        masks = lambda index: {video: {c: v for c, v in entry['categories'].items() if c != 'keypoints'}
                               for video, entry in index['videos'].items()}
        self.assertEqual(masks(manifest['annotation_work']), masks(before['manifest']['annotation_work']))

        # The project was up to date, so it now starts from the new version: a full publish still works.
        self.assertEqual(self.recorded(), {'heads': new_heads})
        self.assertNotEqual(new_heads, heads)

        # The assigned copy takes the settings with its next download and keeps working.
        PreparedAssignedDownload(self.configuration, self.project_id, self.alex, ['alpha'], local).apply()
        self.assertEqual(kp.read_project_config(local).names, kp.DEFAULT_KEYPOINT_NAMES)
        self.change(local)
        publish_work(local, self.configuration, self.alex)

    def test_unchanged_settings_publish_nothing(self):
        self.publish_body_keypoints()
        _, heads = self.published()
        status = keypoint_settings_status(self.source, self.configuration)
        self.assertFalse(status['changed'])
        result = self.settings_publish()
        self.assertTrue(result['unchanged'])
        self.assertEqual(result['copied_files'], 0)
        self.assertEqual(self.published()[1], heads)

    def test_other_local_settings_stay_unpublished(self):
        self.publish_body_keypoints()
        published_before = _read_json(self.source / PROJECT_SETTINGS)
        kp.save_project_config(self.source, kp.default_config())
        info = _read_json(self.source / PROJECT_SETTINGS)
        info['frames_per_video'] = 99  # a setting that is neither keypoints nor annotation policy
        _write_json(self.source / PROJECT_SETTINGS, info)
        local_bytes = (self.source / PROJECT_SETTINGS).read_bytes()

        self.settings_publish()
        shared = json.loads(self.published_settings())
        self.assertEqual(shared['keypoints']['names'], list(kp.DEFAULT_KEYPOINT_NAMES))
        self.assertNotIn('frames_per_video', shared)
        self.assertEqual({k: v for k, v in shared.items() if k != 'keypoints'},
                         {k: v for k, v in published_before.items() if k != 'keypoints'})
        self.assertEqual((self.source / PROJECT_SETTINGS).read_bytes(), local_bytes)  # the project is untouched
        # A full publish then sends the project's own file, other settings included.
        sync_project(self.source, self.configuration, self.coordinator)
        self.assertEqual(self.published_settings(), local_bytes)

    def test_needs_a_published_full_project_with_keypoint_settings(self):
        with self.assertRaisesRegex(ValueError, 'no keypoint settings'):
            self.settings_publish()  # keypoints were never set in this project
        self.publish_body_keypoints()
        local = self.download()
        with self.assertRaisesRegex(ValueError, 'full project'):
            publish_keypoint_settings(local, self.configuration, self.alex)
        with self.assertRaisesRegex(ValueError, 'full project'):
            keypoint_settings_status(local, self.configuration)
        unpublished = self.base / 'unpublished'
        (unpublished / 'annotations').mkdir(parents=True)
        shutil.copy2(self.source / PROJECT_SETTINGS, unpublished / PROJECT_SETTINGS)
        with self.assertRaisesRegex(ValueError, 'Publish it first|not been published'):
            publish_keypoint_settings(unpublished, self.configuration, self.coordinator)
        # Settings this app cannot read are not published.
        info = _read_json(self.source / PROJECT_SETTINGS)
        info['keypoints']['names'] = ['head', 'head']
        _write_json(self.source / PROJECT_SETTINGS, info)
        with self.assertRaisesRegex(ValueError, 'cannot be read'):
            self.settings_publish()

    def test_work_published_by_others_is_still_checked_at_the_next_full_publish(self):
        self.publish_body_keypoints()
        local = self.download()
        self.change(local)
        publish_work(local, self.configuration, self.alex)  # not yet taken into the full project
        started_from = self.recorded()['heads']
        _, heads = self.published()
        self.assertNotEqual(started_from, heads)

        kp.save_project_config(self.source, kp.default_config())
        self.settings_publish()
        shared = self.published_settings()
        self.assertEqual(shared, (self.source / PROJECT_SETTINGS).read_bytes())
        # The starting point is kept, and the project notes the settings file it published itself.
        recorded = self.recorded()
        self.assertEqual(recorded['heads'], started_from)
        self.assertEqual(set(recorded[NOTE]), {PROJECT_SETTINGS})

        # Later edits of the settings here must not look like someone else's change...
        info = _read_json(self.source / PROJECT_SETTINGS)
        info['frames_per_video'] = 99
        _write_json(self.source / PROJECT_SETTINGS, info)
        # ...while Alex's work, which this project lacks, still stops a full publish.
        with self.assertRaises(SyncConflictError) as refused:
            sync_project(self.source, self.configuration, self.coordinator)
        self.assertIn('annotations/json/alpha/frame_000000.json', str(refused.exception))
        self.assertNotIn(PROJECT_SETTINGS, str(refused.exception))
        self.assertEqual(self.published_settings(), shared)  # nothing was published

        # Once the project holds that work, it publishes, and the note is no longer needed.
        self.take_in(local)
        sync_project(self.source, self.configuration, self.coordinator)
        self.assertEqual(self.published_settings(), (self.source / PROJECT_SETTINGS).read_bytes())
        self.assertNotIn(NOTE, self.recorded())

    def test_a_second_full_copy_publishing_other_settings_is_not_mistaken_for_this_one(self):
        """The note only excuses the exact file this project published."""
        self.publish_body_keypoints()
        local = self.download()
        self.change(local)
        publish_work(local, self.configuration, self.alex)
        kp.save_project_config(self.source, kp.default_config())
        self.settings_publish()
        note = self.recorded()[NOTE]
        self.assertEqual(note[PROJECT_SETTINGS]['size'], len((self.source / PROJECT_SETTINGS).read_bytes()))
        state = _read_json(self.source / 'annotations' / LOCAL_STATE)
        state['destinations'][self.configuration['root_id']][NOTE] = {
            PROJECT_SETTINGS: dict(note[PROJECT_SETTINGS], sha256='0' * 64)}  # as if another copy had published
        _write_json(self.source / 'annotations' / LOCAL_STATE, state)
        info = _read_json(self.source / PROJECT_SETTINGS)
        info['frames_per_video'] = 99
        _write_json(self.source / PROJECT_SETTINGS, info)
        self.take_in(local)
        with self.assertRaises(SyncConflictError) as refused:
            sync_project(self.source, self.configuration, self.coordinator)
        self.assertIn(PROJECT_SETTINGS, str(refused.exception))


class KeypointSettingsPublicationGuiTests(unittest.TestCase):
    """Project > Publish Keypoint Settings... in the coordinator's full project (offscreen Qt)."""

    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from scripts import test_assigned_work_gui as gui
        gui.AssignedWorkGuiTests.setUp(self)

    def tearDown(self):
        from scripts import test_assigned_work_gui as gui
        gui.AssignedWorkGuiTests.tearDown(self)

    def published_names(self):
        snapshot, _ = latest_snapshot(backend.AssignedWorkTests.view(self))
        path = snapshot_file(snapshot['manifest_path'], snapshot['manifest'], PROJECT_SETTINGS)
        return tuple(json.loads(path.read_bytes())['keypoints']['names'])

    def test_menu_action_publishes_after_confirmation(self):
        from unittest.mock import patch
        from PyQt6.QtWidgets import QMenu, QMessageBox
        from gui.main_window import MainWindow
        from gui.project_sync_dialog import save_setting
        kp.save_project_config(self.source, BODY)
        sync_project(self.source, self.configuration, self.coordinator)
        kp.save_project_config(self.source, kp.default_config())
        save_setting('project_sync/projects', {str(self.source.resolve()): {'enabled': True}})
        with patch.object(MainWindow, 'load_settings'):
            self.window = window = MainWindow()
        window.set_contributor(self.coordinator)
        window.load_project(self.source)
        if getattr(window, '_policy_dialog', None):
            window._policy_dialog.close()
        actions = [a.text() for menu in window.menuBar().findChildren(QMenu) for a in menu.actions()]
        self.assertIn('Publish Keypoint Settings...', actions)

        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as asked:
            window.publish_keypoint_settings()
        self.assertIn('Added: thorax_abdomen_joint', asked.call_args.args[2])
        self.assertEqual(self.published_names(), BODY.names)  # declined: nothing published

        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
            window.publish_keypoint_settings()
        self.warnings.assert_not_called()
        self.assertEqual(self.published_names(), kp.DEFAULT_KEYPOINT_NAMES)
        self.assertFalse(window._sync_in_progress)

        with patch.object(QMessageBox, 'question') as asked:  # nothing left to publish: no question
            window.publish_keypoint_settings()
        asked.assert_not_called()
        self.assertIn('already has', QMessageBox.information.call_args.args[2])


if __name__ == '__main__':
    unittest.main()
