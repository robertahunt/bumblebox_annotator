"""Titles on assignments: they name a batch of work and never retire an assignment. Disposable projects only."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from core.assigned_work import (TITLE_LIMIT, assignment_presence, assignment_title, download_plan, my_projects,
                                publish_work, read_assignments, save_assignments)
from core.project_sync import _read_json, _write_json
from gui.video_browsing import VideoBrowserControls
from scripts import test_assigned_work as backend
from scripts import test_assigned_work_gui as gui

TITLE = 'Nest maps to finish (2021 colonies)'


def save(test, choices):
    data = read_assignments(test.view())
    return save_assignments(test.source, test.configuration, test.coordinator, choices, data['revision'])


class AssignmentTitleTests(unittest.TestCase):
    setUp = backend.AssignedWorkTests.setUp
    view = backend.AssignedWorkTests.view
    download = backend.AssignedWorkTests.download
    change = backend.AssignedWorkTests.change

    def test_a_title_is_tidied_and_checked(self):
        self.assertEqual(assignment_title('  Nest maps\n to   finish '), 'Nest maps to finish')
        self.assertIsNone(assignment_title('   '))
        self.assertIsNone(assignment_title(None))
        with self.assertRaisesRegex(ValueError, 'characters'):
            assignment_title('x' * (TITLE_LIMIT + 1))
        with self.assertRaisesRegex(ValueError, 'text'):
            assignment_title(3)

    def test_titling_keeps_the_assignment_so_unpublished_work_still_uploads(self):
        local = self.download()
        self.change(local)  # Alex's unpublished edit on alpha
        before = deepcopy(read_assignments(self.view())['videos'])
        choices = deepcopy(self.choices)
        choices['alpha']['title'] = TITLE
        after = save(self, choices)['videos']
        self.assertEqual(after['alpha'], dict(before['alpha'], title=TITLE))  # same id, frames, owner, date
        self.assertEqual(after['beta'], before['beta'])
        download_plan(self.configuration, self.project_id, self.alex, ['alpha'])  # not "Assignment changed"
        publish_work(local, self.configuration, self.alex)

    def test_a_choice_without_a_title_keeps_it_and_an_empty_title_removes_it(self):
        choices = deepcopy(self.choices)
        choices['alpha']['title'] = TITLE
        save(self, choices)
        save(self, self.choices)  # Save Table Edits sends no titles
        self.assertEqual(read_assignments(self.view())['videos']['alpha']['title'], TITLE)
        moved = deepcopy(self.choices)
        moved['alpha']['contributor'] = self.sam  # reassigning retires the assignment but keeps its title
        entry = save(self, moved)['videos']['alpha']
        self.assertEqual((entry['contributor']['id'], entry['title']), (self.sam['id'], TITLE))
        moved['alpha']['title'] = ''
        self.assertNotIn('title', save(self, moved)['videos']['alpha'])

    def test_contributors_see_their_titles(self):
        choices = deepcopy(self.choices)
        choices['alpha']['title'] = TITLE
        save(self, choices)
        presence = assignment_presence(self.configuration, self.alex)
        self.assertEqual(presence['projects'][0]['videos']['alpha']['title'], TITLE)
        self.assertEqual(my_projects(self.configuration, self.alex)[0]['videos']['alpha']['title'], TITLE)

    def test_a_title_that_is_not_text_is_refused_when_read(self):
        path = self.view().home / 'assignments.json'
        data = _read_json(path)
        data['videos']['alpha']['title'] = ['not', 'text']
        _write_json(path, data)
        with self.assertRaisesRegex(ValueError, 'title'):
            read_assignments(self.view())


class AssignmentTitleGuiTests(unittest.TestCase):
    setUpClass = gui.AssignedWorkGuiTests.setUpClass
    setUp = gui.AssignedWorkGuiTests.setUp
    view = gui.AssignedWorkGuiTests.view

    def tearDown(self):
        teardown = getattr(gui.AssignedWorkGuiTests, 'tearDown', None)
        if teardown:
            teardown(self)

    def test_set_title_names_the_checked_assignments_whoever_has_them(self):
        from gui.assigned_work_dialog import AssignmentManagerDialog
        before = deepcopy(read_assignments(self.view())['videos'])
        dialog = AssignmentManagerDialog(self.source, self.configuration, self.coordinator)
        try:
            self.assertEqual(dialog.table.horizontalHeaderItem(9).text(), 'Title')
            dialog.check_visible()
            self.assertEqual(dialog.title_selected.text(), 'Set Title (2)...')
            with patch.object(QInputDialog, 'getText', return_value=(f'  {TITLE} ', True)), \
                    patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
                dialog.set_title()
            self.warnings.assert_not_called()
            after = read_assignments(self.view())['videos']
            for video in ('alpha', 'beta'):  # Alex's and Sam's, kept by them
                self.assertEqual(after[video], dict(before[video], title=TITLE))
            row = dialog.videos.index('alpha')
            self.assertEqual(dialog.table.item(row, 9).text(), TITLE)
            dialog.search.setText('nest maps')
            self.assertEqual(sum(not dialog.table.isRowHidden(r) for r in range(dialog.table.rowCount())), 2)
            dialog.search.setText('alex nest')  # contributor names and titles both search
            self.assertEqual([v for r, v in enumerate(dialog.videos) if not dialog.table.isRowHidden(r)], ['alpha'])
            dialog.search.setText('')
        finally:
            dialog.close()

    def test_my_work_can_show_one_titled_batch(self):
        controls = VideoBrowserControls()
        try:
            controls.set_my_work('/project', {'alpha': {'title': TITLE}, 'beta': {'title': TITLE},
                                              'gamma': {}}, enabled=True)
            labels = [controls.assignment_title.itemText(i) for i in range(controls.assignment_title.count())]
            self.assertEqual(labels, ['All my assigned videos', f'{TITLE} (2)', 'Untitled'])
            self.assertFalse(controls.title_row.isHidden())
            controls.assignment_title.setCurrentIndex(1)
            self.assertEqual([v for v in ('alpha', 'beta', 'gamma') if controls.accepts(v)], ['alpha', 'beta'])
            self.assertIn(f'Assignment: {TITLE} (2)', controls.active_filters())
            controls.assignment_title.setCurrentIndex(2)
            self.assertEqual([v for v in ('alpha', 'beta', 'gamma') if controls.accepts(v)], ['gamma'])
            controls.search.setText('nest')
            self.assertTrue(controls.matches_search('alpha'))
            self.assertFalse(controls.matches_search('gamma'))
            controls.only_mine.setChecked(False)  # the batch choice applies only to my assigned videos
            self.assertTrue(controls.title_row.isHidden())
            self.assertTrue(all(controls.accepts(v) for v in ('alpha', 'beta', 'gamma')))
            controls.set_my_work('/project', {'gamma': {}}, enabled=True)
            self.assertTrue(controls.title_row.isHidden())  # nothing titled, nothing to choose
        finally:
            controls.stop()


if __name__ == '__main__':
    unittest.main()
