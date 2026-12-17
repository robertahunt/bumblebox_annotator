"""The cyclic garbage collector runs in the GUI thread only (gui/garbage_collection.py)."""

import gc
import os
import threading
import unittest
import weakref
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt6.QtCore import QObject, Qt
from PyQt6.QtWidgets import QApplication

from gui import garbage_collection
from gui.garbage_collection import MainThreadCollector, collect_in_gui_thread_only


class Node(QObject):
    """A Qt object that can be put in a reference cycle."""


def cyclic_garbage():
    first, second = Node(), Node()
    first.other, second.other = second, first
    return weakref.ref(first)


class MainThreadCollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.collector = collect_in_gui_thread_only()

    def test_one_collector_per_application_and_automatic_collection_is_off(self):
        self.assertIsInstance(self.collector, MainThreadCollector)
        self.assertIs(collect_in_gui_thread_only(), self.collector)
        self.assertIs(self.collector.parent(), self.app)
        self.assertFalse(gc.isenabled())
        self.assertTrue(self.collector.timer.isActive())
        self.assertEqual(self.collector.timer.interval(), 1000)

    def test_a_busy_worker_thread_does_not_collect_and_the_gui_thread_does(self):
        garbage = cyclic_garbage()
        self.assertIsNotNone(garbage())  # only the cycle keeps it alive

        def churn():
            # Far more container objects than the collector's thresholds: enough to set off an automatic
            # collection in this thread, were it on.
            for _ in range(200):
                [[index] for index in range(2000)]

        worker = threading.Thread(target=churn)
        worker.start()
        worker.join()
        self.assertIsNotNone(garbage(), 'collected in the worker thread')
        self.collector.collect()
        self.assertIsNone(garbage())

    def test_nothing_is_collected_while_a_mouse_button_is_down(self):
        garbage = cyclic_garbage()
        with patch.object(QApplication, 'mouseButtons', return_value=Qt.MouseButton.LeftButton):
            self.collector.collect()
        self.assertIsNotNone(garbage())
        with patch.object(QApplication, 'mouseButtons', return_value=Qt.MouseButton.NoButton):
            self.collector.collect()
        self.assertIsNone(garbage())

    def test_settling_collects_what_was_set_aside_and_sets_aside_what_is_left(self):
        garbage = cyclic_garbage()
        gc.freeze()  # set aside while still garbage: ordinary collections no longer see it
        self.collector.collect()
        self.assertIsNotNone(garbage())
        self.collector.settle()
        self.assertIsNone(garbage())
        self.assertGreater(gc.get_freeze_count(), 1000)
        self.assertLess(len(gc.get_objects()), 5000)  # what a collection has left to walk

    def test_a_slow_collection_sets_its_survivors_aside(self):
        self.collector.settle()
        kept = [[index] for index in range(3000)]  # long-lived from now on
        self.assertGreater(len(gc.get_objects()), 3000)
        times = iter([0.0, 0.5])  # the collection "took" half a second
        with patch.object(garbage_collection, 'perf_counter', side_effect=lambda: next(times)):
            self.collector.collect()
        self.assertLess(len(gc.get_objects()), 3000)
        self.assertEqual(len(kept), 3000)

    def test_the_main_window_starts_it(self):
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import QMessageBox
        from gui.main_window import MainWindow
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            settings = QSettings(os.path.join(folder, 'settings.ini'), QSettings.Format.IniFormat)
            with patch('gui.main_window.QSettings', lambda *a, **k: settings), \
                    patch('gui.project_sync_dialog.QSettings', lambda *a, **k: settings), \
                    patch.dict(os.environ, {'XDG_DATA_HOME': os.path.join(folder, 'appdata')}), \
                    patch.object(MainWindow, 'load_settings'):
                window = MainWindow()
                try:
                    self.assertIs(window.garbage_collector, self.collector)
                finally:
                    with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Discard):
                        window.close()
                    self.app.processEvents()


if __name__ == '__main__':
    unittest.main()
