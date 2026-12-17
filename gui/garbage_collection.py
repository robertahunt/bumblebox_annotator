"""Python's cyclic garbage collector, run in the GUI thread only.

Left to itself the collector runs in whichever thread allocates the object that crosses its
threshold. A dialog, window or scene item kept alive only by a reference cycle is then destroyed in
that thread, and Qt objects must be destroyed in the thread they live in. When a worker thread
(saving, uploading, publishing) ran the collector while the GUI thread's event loop was running,
the app crashed with a segmentation fault: in scripts.test_contributor_sync_gui 5 runs in 40 with
automatic collection and 0 in 40 without (2026-12-17). Until then a forced gc.collect() on every
frame change, in the GUI thread, had kept such garbage from building up, at about 65 ms a call.

MainThreadCollector turns automatic collection off for the whole process and collects once a
second from the GUI thread instead. To keep that quick it sets aside (gc.freeze) everything alive
after a full collection, so later collections look only at what has been made since: 0.03 to 0.2 ms
against 55 ms for all 416,000 objects of the running app.
"""

import gc
from time import perf_counter

from PyQt6.QtCore import QObject, QTimer, Qt
from PyQt6.QtWidgets import QApplication


class MainThreadCollector(QObject):
    INTERVAL_MS = 1000
    # A collection slower than this has many long-lived objects to walk (a model was loaded, say):
    # having just survived a full collection, they are set aside too.
    SET_ASIDE_OVER_SECONDS = 0.010

    def __init__(self, app):
        super().__init__(app)
        gc.disable()
        self.timer = QTimer(self)
        self.timer.setInterval(self.INTERVAL_MS)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.settle()

    def settle(self):
        """Collect everything, including what was set aside, and set aside all that is left.

        Takes as long as a collection of the whole program (tens of milliseconds), so it is for
        moments that are slow anyway, such as opening a project. Objects set aside are never
        collected until this runs again.
        """
        gc.unfreeze()
        gc.collect()
        gc.freeze()

    def collect(self):
        """Once a second: collect what has been made since the last settling. Never during a stroke or a drag."""
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return
        started = perf_counter()
        gc.collect()
        if perf_counter() - started > self.SET_ASIDE_OVER_SECONDS:
            gc.freeze()


_collector = None


def collect_in_gui_thread_only():
    """Start the collector, once per application. The first main window does."""
    global _collector
    app = QApplication.instance()
    if app is None:
        return None
    try:
        alive = _collector is not None and _collector.parent() is app
    except RuntimeError:  # its application object is gone
        alive = False
    if not alive:
        _collector = MainThreadCollector(app)
    return _collector
