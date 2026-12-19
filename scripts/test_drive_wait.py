"""Waiting for the drive after sign-in, with made-up mount lists and no credentials."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import mock_open, patch

from PyQt6.QtWidgets import QApplication, QWidget

from core.drive_login import (DRIVE_WAIT_SECONDS, WAIT_EXIT, drive_state, mounted_filesystems,
                              start_drive_wait, wait_for_drive)
from gui.drive_login import STUCK_AFTER_SECONDS, DriveLoginButton


class DriveStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name).resolve()
        self.drive = self.base / 'drive'
        self.drive.mkdir()
        # The automounter owns `drive`; each folder inside is a share it connects on demand.
        self.mounts = [('/', 'ext4'), (str(self.drive), 'autofs')]

    def tearDown(self):
        self.temp.cleanup()

    def test_a_folder_that_is_there_is_ready(self):
        self.assertEqual(drive_state(self.drive, self.mounts), 'ready')
        self.assertEqual(drive_state(self.base), 'ready')

    def test_a_share_the_automounter_has_not_connected_is_waited_for(self):
        self.assertEqual(drive_state(self.drive / 'share', self.mounts), 'waiting')
        self.assertEqual(drive_state(self.drive / 'share/lab/projects', self.mounts), 'waiting')

    def test_a_folder_missing_from_an_ordinary_disk_is_not_waited_for(self):
        self.assertEqual(drive_state(self.base / 'nowhere/projects', [('/', 'ext4')]), 'missing')
        # The computer's real mount list: a temporary folder is not the automounter's.
        self.assertEqual(drive_state(self.base / 'nowhere'), 'missing')
        self.assertEqual(drive_state(''), 'missing')
        self.assertEqual(drive_state(self.base / 'nowhere', []), 'missing')

    def test_a_folder_missing_from_a_connected_share_is_not_waited_for(self):
        (self.drive / 'share').mkdir()
        mounts = self.mounts + [(str(self.drive / 'share'), 'cifs')]
        self.assertEqual(drive_state(self.drive / 'share/typo', mounts), 'missing')
        self.assertEqual(drive_state(self.drive / 'share', mounts), 'ready')
        # A second share on the same drive still has to be connected.
        self.assertEqual(drive_state(self.drive / 'other/lab', mounts), 'waiting')

    def test_a_folder_beside_the_automounted_one_is_not_mistaken_for_it(self):
        (self.base / 'drive2').mkdir()
        self.assertEqual(drive_state(self.base / 'drive2/share', self.mounts), 'missing')

    def test_a_link_into_the_drive_is_followed(self):
        link = self.base / 'shortcut'
        link.symlink_to(self.drive / 'share')
        self.assertEqual(drive_state(link / 'lab', self.mounts), 'waiting')

    def test_the_mount_list_is_read_with_spaces_in_folder_names(self):
        listing = ('/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n'
                   '/etc/auto.research /mnt/research\\040drive autofs rw,relatime,indirect 0 0\n'
                   'short line\n')
        with patch('builtins.open', mock_open(read_data=listing)):
            self.assertEqual(mounted_filesystems(), [('/', 'ext4'), ('/mnt/research drive', 'autofs')])
        with patch('builtins.open', side_effect=FileNotFoundError()):
            self.assertEqual(mounted_filesystems(), [])


class Clock:
    """Time that passes only while the wait sleeps."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class WaitTests(unittest.TestCase):
    def wait(self, states, **options):
        clock = Clock()
        seen = iter(states)
        result = wait_for_drive('/drive/share', state=lambda folder: next(seen),
                                clock=clock, sleep=clock.sleep, **options)
        return result, clock.slept

    def test_the_wait_ends_as_soon_as_the_drive_is_there(self):
        self.assertEqual(self.wait(['waiting', 'waiting', 'ready', 'waiting']), ('ready', [2.0, 2.0]))

    def test_no_wait_for_a_folder_that_cannot_come_or_is_already_there(self):
        self.assertEqual(self.wait(['missing']), ('missing', []))
        self.assertEqual(self.wait(['ready']), ('ready', []))

    def test_the_wait_gives_up_when_time_is_up_after_one_last_look(self):
        result, slept = self.wait(['waiting'] * 100, seconds=7, step=2.0)
        self.assertEqual(result, 'waiting')
        self.assertEqual(slept, [2.0, 2.0, 2.0, 1.0])
        # The default outlasts the automounter's minute of answering "not there".
        self.assertGreater(DRIVE_WAIT_SECONDS, 60 + 2 * 2.0)

    def test_a_drive_that_connects_at_the_last_look_counts(self):
        self.assertEqual(self.wait(['waiting', 'waiting', 'ready'], seconds=3, step=2.0), ('ready', [2.0, 1.0]))

    def test_the_helper_process_reports_what_it_found(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(start_drive_wait(folder).wait(timeout=30), WAIT_EXIT['ready'])
            self.assertEqual(start_drive_wait(Path(folder) / 'nowhere').wait(timeout=30), WAIT_EXIT['missing'])


class Helper:
    """Stands in for the sign-in terminal or the waiting helper."""

    def __init__(self):
        self.returncode = None
        self.killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True


class ButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = QWidget()
        self.terminal = Helper()
        self.helper = Helper()
        self.patches = [
            patch('gui.drive_login.QInputDialog.getText', return_value=('august', True)),
            patch('gui.project_sync_dialog.setting_json', return_value=''),
            patch('gui.project_sync_dialog.save_setting'),
            patch('gui.drive_login.start_login', return_value=self.terminal),
            patch('gui.drive_login.start_drive_wait', return_value=self.helper),
            patch('gui.drive_login.QMessageBox.warning'),
        ]
        started = [each.start() for each in self.patches]
        self.wait_started, self.warned = started[4], started[5]

    def tearDown(self):
        for each in self.patches:
            each.stop()
        self.panel.deleteLater()
        self.app.processEvents()

    def button(self, folder='/drive/share/lab', shown=True):
        button = DriveLoginButton(self.panel, (lambda: folder) if folder is not None else None)
        self.events = []
        button.waiting.connect(lambda: self.events.append('waiting'))
        button.completed.connect(lambda: self.events.append('completed'))
        if shown:
            self.panel.show()
        button.sign_in()
        button.timer.stop()  # each test polls by hand
        return button

    def test_the_recheck_waits_until_the_drive_connects(self):
        button = self.button()
        button.poll()
        self.assertEqual(self.events, [])
        self.terminal.returncode = 0
        button.poll()
        self.wait_started.assert_called_once_with('/drive/share/lab')
        self.assertEqual(self.events, [])
        button.poll()
        button.poll()
        self.assertEqual(self.events, ['waiting'])
        self.assertEqual(button.text(), 'Signed In. Connecting to the Drive...')
        self.assertFalse(button.isEnabled())
        self.helper.returncode = 0
        button.poll()
        self.assertEqual(self.events, ['waiting', 'completed'])
        self.assertEqual(button.text(), 'Sign In to Drive...')
        self.assertTrue(button.isEnabled())
        self.assertFalse(self.helper.killed)
        self.warned.assert_not_called()
        button.poll()
        self.assertEqual(self.events, ['waiting', 'completed'])

    def test_a_wait_that_ran_out_still_rechecks_so_the_reason_is_shown(self):
        button = self.button()
        self.terminal.returncode = 0
        button.poll()
        self.helper.returncode = WAIT_EXIT['waiting']
        button.poll()
        self.assertEqual(self.events, ['completed'])
        self.warned.assert_not_called()

    def test_a_drive_that_is_already_there_shows_no_wait(self):
        button = self.button()
        self.terminal.returncode = 0
        button.poll()
        self.helper.returncode = 0
        button.poll()
        self.assertEqual(self.events, ['completed'])

    def test_a_failed_sign_in_is_reported_and_not_waited_for(self):
        button = self.button()
        self.terminal.returncode = 1
        button.poll()
        self.wait_started.assert_not_called()
        self.warned.assert_called_once()
        self.assertEqual(self.events, ['completed'])
        self.assertTrue(button.isEnabled())

    def test_without_a_folder_or_off_screen_the_recheck_follows_at_once(self):
        for options in ({'folder': None}, {'folder': ''}, {'shown': False}):
            with self.subTest(**options):
                self.panel.hide()
                button = self.button(**options)
                self.terminal.returncode = 0
                button.poll()
                self.assertEqual(self.events, ['completed'])
                self.wait_started.assert_not_called()
                self.terminal.returncode = None

    def test_a_helper_that_cannot_start_does_not_hold_the_recheck(self):
        self.wait_started.side_effect = OSError('no more processes')
        button = self.button()
        self.terminal.returncode = 0
        button.poll()
        self.assertEqual(self.events, ['completed'])
        self.assertTrue(button.isEnabled())

    def test_a_helper_stuck_on_a_silent_drive_is_stopped(self):
        button = self.button()
        self.terminal.returncode = 0
        with patch('gui.drive_login.time.monotonic', return_value=500.0):
            button.poll()
        with patch('gui.drive_login.time.monotonic', return_value=500.0 + DRIVE_WAIT_SECONDS + STUCK_AFTER_SECONDS - 1):
            button.poll()
        self.assertFalse(self.helper.killed)
        self.assertEqual(self.events, ['waiting'])
        with patch('gui.drive_login.time.monotonic', return_value=500.0 + DRIVE_WAIT_SECONDS + STUCK_AFTER_SECONDS + 1):
            button.poll()
        self.assertTrue(self.helper.killed)
        self.assertEqual(self.events, ['waiting', 'completed'])

    def test_stopping_ends_the_wait_without_a_recheck_and_leaves_a_terminal_alone(self):
        button = self.button()
        button.stop_waiting()
        self.assertIs(button.process, self.terminal)
        self.assertFalse(self.terminal.killed)
        self.assertFalse(button.isEnabled())
        self.terminal.returncode = 0
        button.poll()
        button.stop_waiting(0)  # as a dialog's `finished` signal calls it
        self.assertTrue(self.helper.killed)
        self.assertIsNone(button.process)
        self.assertTrue(button.isEnabled())
        self.assertEqual(button.text(), 'Sign In to Drive...')
        button.poll()
        self.assertEqual(self.events, [])
        # The next sign-in starts from the beginning.
        button.sign_in()
        self.assertIs(button.process, self.terminal)
        button.timer.stop()


if __name__ == '__main__':
    unittest.main()
