"""Launch Kerberos in an external terminal; never handle credentials in the app."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

# After a connection fails, the Linux automounter answers "not there" for a
# while without asking the server again (60 seconds unless the computer is set
# up otherwise). A check made straight after signing in therefore fails however
# good the sign-in was, so sign-in waits for the drive before it is rechecked.
DRIVE_WAIT_SECONDS = 75
DRIVE_WAIT_STEP = 2.0
WAIT_EXIT = {'ready': 0, 'missing': 3, 'waiting': 4}


def find_kinit():
    """Desktop launchers may omit both system bins and the parent Conda install."""
    executable = shutil.which('kinit')
    if executable:
        return executable
    candidates = [Path('/usr/bin/kinit'), Path('/usr/local/bin/kinit'), Path('/bin/kinit')]
    prefixes = [Path(sys.prefix), Path(sys.base_prefix)]
    conda = os.environ.get('CONDA_EXE')
    if conda and Path(conda).is_absolute():
        prefixes.append(Path(conda).parent.parent)
    for prefix in prefixes:
        candidates.append(prefix / 'bin/kinit')
        if prefix.parent.name == 'envs':
            candidates.append(prefix.parent.parent / 'bin/kinit')
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise ValueError('kinit was not found on PATH, in standard system locations, or in this '
                     'Python/Conda installation. You can run your working kinit command in a '
                     'separate terminal, then use Test Connection. No reinstall is needed if '
                     'that command already works.')


def login_command(principal):
    principal = principal.strip()
    if (not principal or principal.startswith('-') or len(principal) > 254 or
            any(character.isspace() or ord(character) < 32 for character in principal)):
        raise ValueError('Enter your Kerberos username, optionally including @REALM, not a command.')
    if not sys.platform.startswith('linux'):
        raise ValueError('Terminal sign-in is available on Linux. Sign in using your system tools, then retry.')
    kinit = find_kinit()
    command = [sys.executable, str(Path(__file__).resolve()), '--terminal-login', kinit, principal]
    terminal = shutil.which('gnome-terminal')
    if terminal:
        return [terminal, '--wait', '--', *command]
    terminal = shutil.which('xterm')
    if terminal:
        return [terminal, '-e', *command]
    raise ValueError('No supported terminal found (GNOME Terminal or xterm). Run kinit in your own terminal, then retry.')


def start_login(principal):
    # The terminal creates its own TTY. No password, ticket, or terminal output
    # passes through our process, and the username is never interpreted by a shell.
    return subprocess.Popen(login_command(principal), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def mounted_filesystems():
    """(folder, kind) of each mounted filesystem in mount order; none where the system keeps no list."""
    try:
        with open('/proc/self/mounts', encoding='utf-8', errors='surrogateescape') as listing:
            lines = listing.read().splitlines()
    except OSError:
        return []
    mounted = []
    for line in lines:
        fields = line.split(' ')
        if len(fields) >= 3:
            # Spaces and the like in a folder name are written as \040.
            folder = re.sub(r'\\([0-7]{3})', lambda code: chr(int(code.group(1), 8)), fields[1])
            mounted.append((folder, fields[2]))
    return mounted


def drive_state(folder, mounts=None):
    """'ready': the folder is there. 'waiting': the automounter has yet to connect it. Else 'missing'."""
    if not folder:
        return 'missing'
    path = os.path.realpath(folder)
    if os.path.isdir(path):
        return 'ready'
    there = os.path.dirname(path)
    while not os.path.isdir(there) and os.path.dirname(there) != there:
        there = os.path.dirname(there)
    # The deepest folder that is there lies on the automounter's own filesystem
    # exactly when the next folder down is one it has to connect.
    kind, longest = '', -1
    for point, mounted in (mounted_filesystems() if mounts is None else mounts):
        inside = there == point or there.startswith(point.rstrip('/') + '/')
        if inside and len(point) >= longest:
            kind, longest = mounted, len(point)
    return 'waiting' if kind == 'autofs' else 'missing'


def wait_for_drive(folder, seconds=DRIVE_WAIT_SECONDS, step=DRIVE_WAIT_STEP, *,
                   state=drive_state, clock=time.monotonic, sleep=time.sleep):
    """Look until the folder is there, cannot come, or time is up; returns the last state seen."""
    deadline = clock() + seconds
    while True:
        seen = state(folder)
        remaining = deadline - clock()
        if seen != 'waiting' or remaining <= 0:
            return seen
        sleep(min(step, remaining))


def start_drive_wait(folder):
    # A separate process: looking at a network folder can hang, and the window must not.
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--wait-for-drive', str(folder)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)


def terminal_login(executable, principal):
    """Runs inside the new terminal, inheriting its TTY, never piping credentials."""
    print('BeeWhere research drive sign-in', flush=True)
    print('Kerberos program: ' + executable, flush=True)
    try:
        code = subprocess.run([executable, principal]).returncode
    except KeyboardInterrupt:
        code = 130
        print('\nSign-in cancelled.', flush=True)
    except OSError as exc:
        code = 127
        print('Could not start Kerberos: ' + str(exc), flush=True)
    if code == 0:
        print('\nKerberos sign-in completed. The drive can take up to a minute to connect; '
              'BeeWhere waits for it and then checks access.', flush=True)
    else:
        print(f'\nKerberos did not complete (exit {code}). Read the error above before closing.', flush=True)
    try:
        input('Press Enter to close this terminal and recheck the drive in BeeWhere... ')
    except (EOFError, KeyboardInterrupt):
        pass
    return code


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--wait-for-drive':
        raise SystemExit(WAIT_EXIT[wait_for_drive(sys.argv[2])])
    if len(sys.argv) != 4 or sys.argv[1] != '--terminal-login':
        raise SystemExit('Use Sign In to Drive in BeeWhere to open this helper.')
    raise SystemExit(terminal_login(sys.argv[2], sys.argv[3]))
