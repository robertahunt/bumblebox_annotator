"""Explicit, nonblocking drive sign-in with an independent terminal window."""

import time

from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QPushButton, QStyle

from core.drive_login import DRIVE_WAIT_SECONDS, start_drive_wait, start_login

# How long past its own limit the waiting helper may run before it counts as
# stuck on a drive that does not answer.
STUCK_AFTER_SECONDS = 10


class DriveLoginButton(QPushButton):
    completed = pyqtSignal()
    # Signed in, and the drive has not connected yet. `completed` follows when
    # it has, or when waiting longer would not help.
    waiting = pyqtSignal()

    def __init__(self, parent=None, drive_folder=None):
        super().__init__('Sign In to Drive...', parent)
        self.setAutoDefault(False)
        self.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon))
        self.setToolTip('Open a terminal for Kerberos (kinit). Your password stays in that terminal.')
        # Called after sign-in for the folder the drive should show. Without
        # it the recheck follows sign-in at once.
        self.drive_folder = drive_folder
        self.process = None
        self.wait_started = None
        self.wait_announced = False
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.poll)
        self.clicked.connect(self.sign_in)

    def sign_in(self):
        from gui.project_sync_dialog import setting_json, save_setting
        if self.process is not None:
            return
        principal, accepted = QInputDialog.getText(self, 'Research Drive Sign-In',
            'Kerberos username (not your contributor display name):',
            text=setting_json('lab/kerberos_principal', ''))
        if not accepted:
            return
        try:
            self.process = start_login(principal)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, 'Terminal Sign-In Unavailable', str(exc))
            return
        save_setting('lab/kerberos_principal', principal.strip())
        self.setEnabled(False)
        self.setText('Complete Sign-In, Then Press Enter in Terminal')
        self.timer.start()

    def poll(self):
        if self.process is None:
            return
        signing_in = self.wait_started is None
        if self.process.poll() is None:
            if signing_in:
                return
            if time.monotonic() - self.wait_started > DRIVE_WAIT_SECONDS + STUCK_AFTER_SECONDS:
                self.process.kill()
                self.finish()
            elif not self.wait_announced:
                # A drive that is already there answers before the first poll,
                # so only a real wait is ever shown.
                self.wait_announced = True
                self.setText('Signed In. Connecting to the Drive...')
                self.waiting.emit()
            return
        code = self.process.returncode
        if not signing_in:
            self.finish()
        elif code or not self.start_wait():
            self.finish(code)

    def start_wait(self):
        # A dialog closed during sign-in has nobody left to wait for.
        folder = self.drive_folder() if self.drive_folder and self.isVisible() else ''
        if not folder:
            return False
        try:
            self.process = start_drive_wait(folder)
        except OSError:
            return False
        self.wait_started = time.monotonic()
        return True

    def stop_waiting(self, *_):
        """Give up the wait for the drive without rechecking; a sign-in terminal is left alone."""
        if self.wait_started is None:
            return
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
        self.reset()

    def reset(self):
        self.process = None
        self.wait_started = None
        self.wait_announced = False
        self.timer.stop()
        self.setEnabled(True)
        self.setText('Sign In to Drive...')

    def finish(self, code=0):
        self.reset()
        if code:
            QMessageBox.warning(self, 'Sign-In Did Not Complete',
                'The terminal sign-in did not report success, or its window was closed early. '
                'Read the Kerberos error in that terminal when retrying, or run kinit in your '
                'own terminal. The app will now recheck the drive; no project data was transferred.')
        # Even exit code zero does not prove the drive is mounted or writable.
        self.completed.emit()
