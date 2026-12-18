"""Project home and task workspaces around the existing annotation editor."""

import hashlib
import math
from pathlib import Path

from PyQt6.QtCore import QObject, QPointF, QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPalette, QTransform
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDockWidget, QHBoxLayout,
                            QLabel, QMenu, QMessageBox,
                            QPushButton, QScrollArea, QStackedWidget, QStyle,
                            QTabBar, QToolBar, QToolButton, QVBoxLayout, QWidget,
                            QSizePolicy, QStyleFactory)

from core.assigned_work import workspace
from core.project_activity import project_activity
from gui.project_sync_dialog import OperationWorker, setting_json
from gui.workflow_help import (ASSIGNED_LABEL, BACKUP_LABEL, RESTORE_LABEL, UPDATE_LABEL,
                               add_help_row, help_button)
from gui.assignment_workspace import AssignmentInbox, AssignmentWorkspace


def label(text, *, heading=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    if heading:
        font = widget.font()
        font.setPointSize(18)
        font.setBold(True)
        widget.setFont(font)
    return widget


class ElidedLabel(QLabel):
    """One-line label that shortens with "..." instead of wrapping when space runs out.

    Wrapped status labels side by side ended up on different lines and heights.
    The full text stays in text() and, unless a tooltip is set, in the tooltip.
    """

    def __init__(self, text=''):
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(False)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self):
        return QSize(min(60, super().sizeHint().width()), super().minimumSizeHint().height())

    def paintEvent(self, event):
        painter = QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), int(self.alignment()), text)

    def event(self, event):
        if event.type() == event.Type.ToolTip and not self.toolTip():
            from PyQt6.QtWidgets import QToolTip
            if self.fontMetrics().horizontalAdvance(self.text()) > self.width():
                QToolTip.showText(event.globalPos(), self.text(), self)
            return True
        return super().event(event)


def shared_status_text(result):
    """Plain-language summary of a project_activity() result; the full message goes in a tooltip."""
    status, changed, message = result.get('status'), result.get('changed'), result.get('message', '')
    if status == 'local':
        return 'Local project (no shared copy)'
    if status == 'unpublished':
        return 'Shared copy: not backed up yet'
    if status == 'current':
        return 'Shared copy: up to date'
    if status == 'update':
        return 'Shared copy is newer; review before updating' if changed else 'Shared copy is newer'
    if message == 'Shared history differs; review before updating':
        return 'Shared copy changed differently from yours; review before updating'
    return message


def command(layout, text, callback, icon=None):
    button = QPushButton(text)
    button.setMinimumHeight(32)
    if icon is not None:
        button.setIcon(button.style().standardIcon(icon))
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button


class ProjectHome(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.setObjectName('projectHome')
        font = self.font()
        font.setPointSize(max(11, font.pointSize()))
        self.setFont(font)
        # Keep the landing page legible under a dark system theme without changing the editor.
        palette = self.palette()
        for role, color in ((QPalette.ColorRole.Window, '#f4f6f8'),
                            (QPalette.ColorRole.WindowText, '#202b32'),
                            (QPalette.ColorRole.Base, '#ffffff'),
                            (QPalette.ColorRole.AlternateBase, '#edf2f4'),
                            (QPalette.ColorRole.Text, '#202b32'),
                            (QPalette.ColorRole.Button, '#ffffff'),
                            (QPalette.ColorRole.ButtonText, '#202b32'),
                            (QPalette.ColorRole.Highlight, '#dceee9'),
                            (QPalette.ColorRole.HighlightedText, '#163e35')):
            palette.setColor(role, QColor(color))
        self.setPalette(palette)
        self.setAutoFillBackground(True)
        self.setStyleSheet('''
            QWidget#projectHome, QWidget#projectHomePage { background: #f4f6f8; }
            QWidget#projectHome QLabel, QWidget#projectHome QPushButton,
            QWidget#projectHome QToolButton, QWidget#projectHome QListWidget,
            QWidget#projectHome QTreeWidget, QWidget#projectHome QHeaderView,
            QWidget#projectHome QCheckBox { font-size: 11pt; }
            QWidget#projectHome QLabel { color: #202b32; background: transparent; }
            QWidget#projectHome QLabel#homeTitle { font-size: 18pt; font-weight: bold; }
            QWidget#projectHome QLabel#selectedProjectTitle { font-size: 15pt; font-weight: bold; }
            QWidget#projectHome QLabel#homeIdentity { color: #53636d; }
            QWidget#projectHome QPushButton, QWidget#projectHome QToolButton {
                color: #202b32; background: #ffffff; border: 1px solid #aebdc5;
                border-radius: 4px; padding: 8px 12px;
            }
            QWidget#projectHome QPushButton:hover, QWidget#projectHome QToolButton:hover {
                background: #e9f0f3; border-color: #718b98;
            }
            QWidget#projectHome QPushButton:focus, QWidget#projectHome QToolButton:focus {
                border: 2px solid #247b69;
            }
            QWidget#projectHome QPushButton#openSelectedProject {
                background: #246f60; color: #ffffff; border-color: #246f60;
            }
            QWidget#projectHome QPushButton#openSelectedProject:hover { background: #195b4e; }
            QWidget#projectHome QPushButton:disabled {
                background: #e4e9ec; color: #687780; border-color: #c8d1d7;
            }
            QWidget#projectHome QToolButton#contextHelp { padding: 0; border-radius: 14px; }
            QWidget#projectHome QListWidget, QWidget#projectHome QTreeWidget {
                background: #ffffff; color: #202b32; border: 1px solid #aebdc5; border-radius: 4px;
            }
            QWidget#projectHome QTreeWidget { alternate-background-color: #edf2f4; }
            QWidget#projectHome QTreeWidget::item { padding: 7px 4px; }
            QWidget#projectHome QHeaderView::section {
                background: #e8edef; color: #394b56; padding: 7px; border: none;
            }
            QWidget#projectHome QListWidget::item { padding: 8px; }
            QWidget#projectHome QListWidget::item:selected { background: #dceee9; color: #163e35; }
            QWidget#projectHome QListWidget::item:hover:!selected { background: #eef3f6; }
            QWidget#projectHome QCheckBox { color: #394b56; spacing: 8px; }
        ''')
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName('projectHomePage')
        page.setPalette(palette)
        page.setAutoFillBackground(True)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(24, 24, 24, 24)
        content = QWidget()
        content.setMaximumWidth(1160)
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        title_row = QHBoxLayout()
        title = label('My Work', heading=True)
        title.setObjectName('homeTitle')
        title_row.addWidget(title, 1)
        self.project_options = QToolButton()
        self.project_options.setText('Project Options')
        self.project_options.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.project_options.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.project_options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        options = QMenu(self.project_options)
        options.addAction('Open Local Project...', controller.window.open_project)
        options.addAction('Create New Project...', controller.window.new_project)
        options.addSeparator()
        restore = options.addAction(RESTORE_LABEL, controller.window.restore_project_backup)
        restore.setToolTip('Recover a full project backup; not needed to download assigned work')
        options.setToolTipsVisible(True)
        self.project_options.setMenu(options)
        title_row.addWidget(self.project_options)
        layout.addLayout(title_row)
        self.identity = label('')
        self.identity.setObjectName('homeIdentity')
        layout.addWidget(self.identity)
        self.inbox = AssignmentInbox(controller)
        layout.addWidget(self.inbox)
        layout.addSpacing(18)
        self.auto_resume = QCheckBox('Reopen my last project on startup')
        # Native dark-theme indicators can remain pale on this light Home page.
        checkbox_style = QStyleFactory.create('Fusion')
        checkbox_style.setParent(self.auto_resume)
        self.auto_resume.setStyle(checkbox_style)
        checkbox_palette = checkbox_style.standardPalette()
        checkbox_palette.setColor(QPalette.ColorRole.Window, palette.color(QPalette.ColorRole.Window))
        checkbox_palette.setColor(QPalette.ColorRole.Text, QColor('#202b32'))
        checkbox_palette.setColor(QPalette.ColorRole.Highlight, QColor('#246f60'))
        checkbox_palette.setColor(QPalette.ColorRole.HighlightedText, QColor('#ffffff'))
        self.auto_resume.setPalette(checkbox_palette)
        self.auto_resume.setStyleSheet('QCheckBox::indicator { width: 20px; height: 20px; }')
        self.auto_resume.setToolTip('Skip Home / My Work and return to your last project. Uncheck to start on Home.')
        self.auto_resume.setChecked(controller.settings.value('workflow/auto_resume', False, type=bool))
        self.auto_resume.toggled.connect(lambda value: controller.settings.setValue('workflow/auto_resume', value))
        layout.addWidget(self.auto_resume)
        center = QHBoxLayout()
        center.addStretch()
        center.addWidget(content, 1)
        center.addStretch()
        page_layout.addLayout(center)
        page_layout.addStretch()
        scroll.setWidget(page)
        outer.addWidget(scroll)
        self.controller = controller

    def refresh(self):
        window = self.controller.window
        session = window.contributor_session
        self.identity.setText('Working as ' + session['name'] if session else 'Contributor not selected')
        self.inbox.rebuild_projects()


class WorkspaceController(QObject):
    names = ('Annotate', 'Review', 'Train', 'Assignments', 'Manage')

    FLAGS_WRITTEN_AFTER_MS = 1500  # see _note_unpublished

    def __init__(self, window, settings):
        super().__init__(window)
        self.window, self.settings = window, settings
        self.current = 'Home'
        self.worker = None
        self.generation = 0
        self.status = None
        self.assignment_role = None
        self.dock_visibility = {}
        self.editor = window.takeCentralWidget()
        self.shell = QWidget()
        layout = QVBoxLayout(self.shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        header_widget = QWidget()
        header_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(8, 6, 8, 6)
        home = self.home_button = QToolButton()
        home.setIcon(QIcon(str(Path(__file__).with_name('icons') / 'house.svg')))
        home.setIconSize(QSize(28, 28))
        home.setText('Home')
        home.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        home.setToolTip('Home / My Work')
        home.setAccessibleName('Home / My Work')
        home.setMinimumWidth(108)
        home.setFixedHeight(44)
        home.setStyleSheet('''
            QToolButton {
                background: #246f60; color: #ffffff; border: 2px solid #1c5148;
                border-radius: 4px; padding: 4px 10px; font-size: 11pt; font-weight: 600;
            }
            QToolButton:hover { background: #195b4e; }
            QToolButton:pressed { background: #124b40; }
            QToolButton:focus { border-color: #ffffff; }
        ''')
        home.clicked.connect(self.show_home)
        header.addWidget(home)
        self.project_label = label('No project')
        self.project_label.setWordWrap(False)
        self.project_label.setMinimumWidth(140)
        self.project_label.setMaximumWidth(240)
        header.addWidget(self.project_label)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        for name in self.names:
            self.tabs.addTab(name)
        self.tabs.setMinimumWidth(self.tabs.sizeHint().width())
        self.tabs.currentChanged.connect(lambda i: self.activate(self.names[i]))
        header.addWidget(self.tabs)
        header.addStretch()
        self.review_notification = QToolButton()
        self.review_notification.setIcon(window.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView))
        self.review_notification.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.review_notification.clicked.connect(lambda: self.home.inbox.review_selected())
        self.review_notification.hide()
        header.addWidget(self.review_notification)
        self.person = QToolButton()
        self.person.setToolTip('Change contributor or import/export your profile')
        self.person.setMaximumWidth(200)
        self.person.clicked.connect(window.change_contributor)
        header.addWidget(self.person)
        self.navigation = QToolBar('Workspace', window)
        self.navigation.setMovable(False)
        self.navigation.setFloatable(False)
        self.navigation.addWidget(header_widget)
        window.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.navigation)

        self.status_bar = QWidget()
        status_layout = QHBoxLayout(self.status_bar)
        status_layout.setContentsMargins(8, 0, 8, 0)
        self.status_layout = status_layout  # editor controls are inserted at the left
        status_layout.addStretch(1)
        # "This computer" status, then the shared-folder status, each on one line.
        self.local_status = ElidedLabel('Saved on this computer')
        self.status_separator = QLabel('\u00b7')
        self.shared_status = ElidedLabel('Local project (no shared copy)')
        status_layout.addWidget(self.local_status)
        status_layout.addWidget(self.status_separator)
        status_layout.addWidget(self.shared_status)
        self.check_button = QToolButton()
        self.check_button.setIcon(window.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self.check_button.setToolTip('Check shared project for updates')
        self.check_button.setAccessibleName('Check shared project for updates')
        self.check_button.clicked.connect(lambda: self.home.inbox.retry_connection())
        status_layout.addWidget(self.check_button)
        self.update_button = command(status_layout, UPDATE_LABEL, window.update_current_project)
        self.update_help = help_button(self.status_bar, 'update')
        status_layout.addWidget(self.update_help)
        self.upload_button = command(status_layout, BACKUP_LABEL, self.upload,
                                     QStyle.StandardPixmap.SP_ArrowUp)
        self.upload_help = help_button(self.status_bar,
                                      lambda: 'assigned' if workspace(window.project_path) else 'backup')
        status_layout.addWidget(self.upload_help)
        layout.addWidget(self.status_bar)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.home = ProjectHome(self)
        self.stack.addWidget(self.home)
        self.stack.addWidget(self.editor)
        self.train_page = self.command_page('Train and Evaluate', [
            ('Review Bee Training Candidates', window.show_training_review),
            ('Train Segmentation Model', window.train_yolo_model),
            ('Train Instance-Focused Model', window.train_yolo_model_instance_focused),
            ('Train Bounding-Box Model', window.train_yolo_bbox_model),
            ('Evaluate Validation Frames', window.analyze_frame_level_validation),
            ('Batch Image Inference', window.batch_image_inference),
            ('Batch Video Inference', window.batch_video_inference),
        ])
        self.backup_summary = label('Transfer size not estimated')
        self.manage_page = self.command_page('Manage Project', [
            ('Video Assignments and Submissions', window.manage_assignments),
            ('Annotation Policy', window.show_annotation_policy),
            ('Add Video', window.show_add_video_dialog),
            ('Import From Project', window.import_project_data),
            ('Shared Folder Settings', window.configure_project_sync),
            ('Estimate Transfer Size', window.estimate_backup_action),
            ('', self.backup_summary),
            ('Review Changes', window.review_backup_action),
            (BACKUP_LABEL, window.sync_project_action),
            (UPDATE_LABEL, window.update_current_project),
            ('Local Rollback History', lambda: window.update_current_project(history=True)),
            ('Project Overview', window.show_project_overview),
        ])
        self.assignments_page = AssignmentWorkspace(window)
        self.stack.addWidget(self.assignments_page)
        window.setCentralWidget(self.shell)
        self._setup_assistance()
        self._setup_details()
        self.docks = window.findChildren(QDockWidget)
        for dock in self.docks:
            self.dock_visibility[dock] = dock is not window.tracking_sequences_dock
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(2500)
        self.save_timer.timeout.connect(self.autosave)
        # See _note_unpublished.
        self._unwritten_flags = {}
        self._flags_timer = QTimer(self)
        self._flags_timer.setSingleShot(True)
        self._flags_timer.timeout.connect(self.write_noted_flags)
        QApplication.instance().aboutToQuit.connect(self._write_flags_at_quit)
        from gui.automatic_work import AutomaticWork
        self.automatic_work = AutomaticWork(self)
        from gui.automatic_intake import AutomaticIntake
        self.automatic_intake = AutomaticIntake(self)  # the director's side: take uploaded work in
        self.update_button.hide()
        self.update_help.hide()
        self.show_home()

    def command_page(self, title, commands):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        layout.addWidget(label(title, heading=True))
        for text, callback in commands:
            if isinstance(callback, QWidget):
                layout.addWidget(callback)
                continue
            if isinstance(callback, QAction):
                button = QToolButton()
                button.setDefaultAction(callback)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setMinimumHeight(32)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            else:
                button = QPushButton(text)
                button.setMinimumHeight(32)
                button.clicked.connect(callback)
            topic = {BACKUP_LABEL: 'backup', UPDATE_LABEL: 'update',
                     'Estimate Transfer Size': 'estimate', 'Review Changes': 'review'}.get(text)
            if topic:
                row = QWidget()
                row.setMaximumWidth(560)
                row_layout = QVBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                add_help_row(row_layout, button, topic)
                layout.addWidget(row)
            else:
                button.setMaximumWidth(520)
                layout.addWidget(button)
        layout.addStretch()
        scroll.setWidget(content)
        self.stack.addWidget(scroll)
        return scroll

    def _setup_assistance(self):
        window = self.window
        layout = self.editor.layout()
        self.assist = QWidget()
        assist_layout = QVBoxLayout(self.assist)
        assist_layout.setContentsMargins(0, 0, 0, 0)
        self.assist_choice = QComboBox()
        for title, toolbar, action in window._optional_top_toolbar_entries():
            layout.removeWidget(toolbar)
            assist_layout.addWidget(toolbar)
            self.assist_choice.addItem(title)
            action.setChecked(False)
            action.triggered.connect(lambda checked, widget=toolbar: self.select_assistance(widget, checked))
        self.assist_choice.currentIndexChanged.connect(self.refresh_assistance)
        layout.insertWidget(0, self.assist)
        self.editor_controls = QWidget()
        controls = QHBoxLayout(self.editor_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.assist_toggle = QCheckBox('Model assistance')
        self.assist_toggle.toggled.connect(self.refresh_assistance)
        controls.addWidget(self.assist_toggle)
        controls.addWidget(self.assist_choice)
        controls.addSpacing(16)
        # The policy summary sits beside its button instead of on a row of its own.
        layout.removeWidget(window.policy_label)
        window.policy_label.setWordWrap(False)
        controls.addWidget(window.policy_label)
        policy = QPushButton('Annotation Policy')
        policy.clicked.connect(window.show_annotation_policy)
        controls.addWidget(policy)
        # One header row: editor controls on the left, save/shared status on the right.
        self.status_layout.insertWidget(0, self.editor_controls)
        self.editor_controls.hide()
        self.refresh_assistance()

    def select_assistance(self, toolbar, checked):
        entries = self.window._optional_top_toolbar_entries()
        index = next(i for i, entry in enumerate(entries) if entry[1] is toolbar)
        if checked:
            self.assist_choice.setCurrentIndex(index)
            self.assist_toggle.setChecked(True)
            self.activate('Annotate')
        elif self.assist_choice.currentIndex() == index:
            self.assist_toggle.setChecked(False)
        self.refresh_assistance()

    def refresh_assistance(self, *_):
        enabled = self.assist_toggle.isChecked()
        self.assist.setVisible(enabled)
        self.assist_choice.setVisible(enabled)
        for i, (_, widget, action) in enumerate(self.window._optional_top_toolbar_entries()):
            selected = enabled and self.assist_choice.currentIndex() == i
            widget.setVisible(selected)
            action.setChecked(selected)
        if self.window.project_path:
            self.settings.setValue(self.key('assistance'), enabled)
            self.settings.setValue(self.key('assistance_model'), self.assist_choice.currentIndex())

    def _setup_details(self):
        toolbar = self.window.toolbar
        toolbar.layout().removeWidget(toolbar.visibility_panel)
        self.window.instance_dock.widget().layout().insertWidget(0, toolbar.visibility_panel)
        # Undo/redo lead the tool row. ArUco, scale calibration and bulk deletion live in
        # the toolbar's More menu; tool-specific options appear with their tool.
        for index, (text, callback, icon) in enumerate((
            ('Undo (Ctrl+Z)', self.window.undo, QStyle.StandardPixmap.SP_ArrowBack),
            ('Redo (Ctrl+Shift+Z)', self.window.redo, QStyle.StandardPixmap.SP_ArrowForward),
        )):
            button = QToolButton()
            button.setIcon(self.window.style().standardIcon(icon))
            button.setToolTip(text)
            button.setAccessibleName(text.split(' (')[0])
            button.setMinimumSize(30, 30)
            button.clicked.connect(callback)
            toolbar.tools_row.insertWidget(index, button)
        toolbar.tools_row.insertWidget(2, toolbar.create_separator())
        self.refresh_details()

    def refresh_details(self, *_):
        """Scale calibration is a coordinator setting: hidden in assigned workspaces."""
        self.window.toolbar.set_calibration_allowed(not self.assigned())

    def assigned(self):
        return bool(workspace(self.window.project_path))

    def key(self, suffix):
        identity = (self.window.contributor_session or {}).get('id', '')
        path = str(Path(self.window.project_path).resolve()) if self.window.project_path else ''
        digest = hashlib.sha256((identity + '\n' + path).encode()).hexdigest()
        return 'workflow/projects/' + digest + '/' + suffix

    def last_project(self):
        identity = (self.window.contributor_session or {}).get('id', '')
        return self.settings.value('workflow/last_project/' + identity, '', type=str)

    def identity_changed(self):
        review = getattr(self.window, 'submission_review_dock', None)
        if review:
            review.context_changed()
        self.window.invalidate_backup_estimate()
        self.window.video_browser.set_my_work(None, {})
        self.window.annotation_work.apply()
        session = self.window.contributor_session
        name = session['name'] if session else 'Choose Contributor'
        self.person.setText(self.person.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 180))
        self.person.setToolTip(name + '\nChange contributor or import/export your profile')
        self.upload_button.setText('Retry Upload' if self.assigned() else BACKUP_LABEL)
        self.home.refresh()
        self.assignment_role = None
        self.home.inbox.reset()
        self.automatic_work.context_changed()

    def project_loaded(self):
        self.generation += 1
        self.status = None
        self.assignments_page.clear()
        self.identity_changed()
        project = self.window.project_path
        self.project_label.setText(project.name)
        self.project_label.setToolTip('Local working copy:\n' + str(project))
        identity = (self.window.contributor_session or {}).get('id', '')
        self.settings.setValue('workflow/last_project/' + identity, str(project))
        recent_key = 'workflow/recent_projects/' + identity
        recent = self.settings.value(recent_key, [], type=list)
        self.settings.setValue(recent_key, list(dict.fromkeys([str(project), *recent]))[:10])
        from core.project_sync import PROJECT_MARKER, _read_json
        marker = project / 'annotations' / PROJECT_MARKER
        try:
            if marker.is_file():
                metadata = _read_json(marker)
                root = setting_json('project_sync/destination', {}).get('root_id', '')
                state = workspace(project)
                if root and (not state or state['root_id'] == root):
                    self.settings.setValue(f'workflow/shared_projects/{identity}/{root}/{metadata["project_id"]}', str(project))
        except (OSError, ValueError, KeyError):
            # This shortcut is optional; loading the local project does not require a shared identity.
            pass
        self.home.refresh()
        for i, name in enumerate(self.names):
            self.tabs.setTabEnabled(i, not self.assigned() or name == 'Annotate')
            self.tabs.setTabVisible(i, not self.assigned() or name == 'Annotate')
        enabled = self.settings.value(self.key('assistance'), False, type=bool)
        model = self.settings.value(self.key('assistance_model'), 0, type=int)
        self.assist_toggle.blockSignals(True)
        self.assist_choice.blockSignals(True)
        self.assist_choice.setCurrentIndex(max(0, min(model, self.assist_choice.count() - 1)))
        self.assist_toggle.setChecked(enabled)
        self.assist_toggle.blockSignals(False)
        self.assist_choice.blockSignals(False)
        self.refresh_assistance()
        self.refresh_details()
        target = self.settings.value(self.key('workspace'), 'Annotate', type=str)
        self.activate(target)
        self.update_save_status()
        self.update_button.hide()
        self.update_help.hide()
        self.shared_status.setText('Shared copy: not checked yet' if self.linked()
                                   else 'Local project (no shared copy)')
        self.check_button.setVisible(self.linked())
        self.upload_button.setVisible(self.linked())
        self.upload_help.setVisible(self.linked())
        if self.linked():
            QTimer.singleShot(0, self.check_shared)
        QTimer.singleShot(0, self.restore_view)

    def assignment_role_changed(self, result):
        self.assignment_role = result.get('director')
        index = self.names.index('Assignments')
        actor = self.window.contributor_session or {}
        allowed = not self.assigned() and (not self.assignment_role or
                                          self.assignment_role['id'] == actor.get('id'))
        self.tabs.blockSignals(True)
        self.tabs.setTabVisible(index, allowed)
        self.tabs.setTabEnabled(index, allowed)
        self.tabs.blockSignals(False)
        if not allowed and self.current == 'Assignments':
            self.activate('Home')

    def restore_position(self):
        video = self.settings.value(self.key('video'), '', type=str)
        if video:
            self.window.last_project_path = str(self.window.project_path)
            self.window.last_video_id = video
            self.window.last_frame_index_in_video = self.settings.value(self.key('frame'), 0, type=int)

    def remember_position(self):
        window = self.window
        if window.project_path and window.current_video_id and window.frames:
            self.settings.setValue(self.key('video'), window.current_video_id)
            self.settings.setValue(self.key('frame'), window._get_frame_idx_in_video(window.current_frame_idx))

    def remember_view(self):
        if not self.window.project_path or not self.window.canvas.image_item:
            return
        self.remember_position()
        state = self.window.canvas.get_view_state()
        transform, center = state['transform'], state['center']
        self.settings.setValue(self.key('view'), [transform.m11(), transform.m12(), transform.m21(),
            transform.m22(), transform.dx(), transform.dy(), center.x(), center.y(), state['zoom_factor']])

    def restore_view(self):
        review = getattr(self.window, 'submission_review_dock', None)
        if review and review.is_focused():
            return
        values = self.settings.value(self.key('view'))
        if not isinstance(values, list) or len(values) != 9:
            return
        try:
            values = [float(value) for value in values]
            if not all(math.isfinite(value) for value in values) or values[0] <= 0 or values[3] <= 0:
                return
            self.window.canvas.restore_view_state({'transform': QTransform(*values[:6]),
                'center': QPointF(*values[6:8]), 'zoom_factor': values[8]})
        except (ValueError, TypeError):
            return

    def resume(self):
        if self.window.project_path:
            self.activate(self.settings.value(self.key('workspace'), 'Annotate', type=str))
        elif self.last_project():
            self.window.open_recent_project(self.last_project())

    def join_shared(self):
        if not setting_json('project_sync/destination', {}).get('root_id'):
            self.home.inbox.connect_folder()
        if setting_json('project_sync/destination', {}).get('root_id'):
            self.window.open_assigned_work()

    def show_home(self):
        self.activate('Home')
        self.home.refresh()
        if self.window.contributor_session:
            QTimer.singleShot(0, self.home.inbox.refresh)

    def activate(self, name):
        if name not in (*self.names, 'Home'):
            name = 'Annotate'
        if not self.window.project_path:
            name = 'Home'
        elif self.assigned() and name not in ('Home', 'Annotate'):
            name = 'Annotate'
        elif name == 'Assignments' and self.assignment_role and self.assignment_role['id'] != (
                self.window.contributor_session or {}).get('id'):
            name = 'Home'
        leaving_editor = self.current in ('Annotate', 'Review')
        entering_editor = name in ('Annotate', 'Review')
        if self.window.is_playing and not entering_editor:
            self.window.toggle_play()
        if leaving_editor and not entering_editor:
            self.remember_view()
            for dock in self.docks:
                self.dock_visibility[dock] = not dock.isHidden()
        self.current = name
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.names.index(name) if name in self.names else -1)
        self.tabs.blockSignals(False)
        self.tabs.setEnabled(bool(self.window.project_path))
        self.tabs.setVisible(name != 'Home')
        self.stack.setCurrentWidget(self.editor if entering_editor else
                                    self.train_page if name == 'Train' else
                                    self.assignments_page if name == 'Assignments' else
                                    self.manage_page if name == 'Manage' else self.home)
        for dock in self.docks:
            show = entering_editor and self.dock_visibility.get(dock, False)
            if dock is self.window.tracking_sequences_dock:
                show = name == 'Review' and not self.assigned()
            dock.setVisible(show)
        self.window.import_review_controls.setVisible(name == 'Review' and not self.assigned())
        self.window.video_batch_help.hide()
        self.window.tracking_filter_checkbox.setVisible(name == 'Review' and not self.assigned())
        self.status_bar.setVisible(bool(self.window.project_path))
        if hasattr(self, 'editor_controls'):
            self.editor_controls.setVisible(entering_editor)
        if name != 'Home':
            self.settings.setValue(self.key('workspace'), name)
        if name == 'Assignments':
            self.assignments_page.activate()
        if entering_editor:
            self.window.canvas.setFocus()
            if not leaving_editor:
                QTimer.singleShot(0, self.restore_view)

    def linked(self):
        if not self.window.project_path:
            return False
        if self.assigned():
            return True
        record = setting_json('project_sync/projects', {}).get(str(self.window.project_path.resolve()), {})
        return bool(record.get('enabled'))

    def pending(self):
        key = self.key('unpublished')
        if key in self._unwritten_flags:
            return self._unwritten_flags[key]
        return self.settings.value(key, False, type=bool)

    def edited(self):
        self.window.invalidate_backup_estimate()
        self.generation += 1
        self.update_save_status()
        self.save_timer.start()

    def _note_unpublished(self, unpublished):
        """Record whether there are saves the shared copy does not have.

        pending() knows at once. The settings file gets it a moment later, when no mouse button is
        down, and only if it differs from what the file has: writing that file takes 10 to 25 ms
        with the window standing still, and it used to be written after every save and, in the
        middle of whatever was being drawn, after every upload. If the app dies in that moment, the
        next start works the answer out again from the shared folder (checked()).
        """
        self._unwritten_flags[self.key('unpublished')] = bool(unpublished)
        self._flags_timer.start(self.FLAGS_WRITTEN_AFTER_MS)

    def _write_flags_at_quit(self):
        self.write_noted_flags(now=True)

    def write_noted_flags(self, now=False):
        """Put what _note_unpublished noted into the settings file; now=True even during a stroke."""
        if not self._unwritten_flags:
            return
        if not now and QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            self._flags_timer.start(250)
            return
        self._flags_timer.stop()
        changed = False
        for key, value in self._unwritten_flags.items():
            if not self.settings.contains(key) or self.settings.value(key, False, type=bool) != value:
                self.settings.setValue(key, value)
                changed = True
        self._unwritten_flags.clear()
        if changed:
            self.settings.sync()

    def saved(self, refresh=True):
        self.window.invalidate_backup_estimate()
        self.generation += 1
        self._note_unpublished(True)
        self.automatic_work.saved()
        self.update_save_status()
        if refresh and hasattr(self.window, 'annotation_work'):
            self.window.annotation_work.schedule()
        if refresh and hasattr(self.window, 'video_browser'):
            self.window.video_browser.schedule()

    def uploaded(self):
        self.generation += 1
        self._note_unpublished(False)
        self.update_save_status()
        self.shared_status.setText('Shared copy: upload verified')
        self.update_button.hide()
        self.update_help.hide()
        self.window.annotation_work.review.schedule()

    def update_save_status(self):
        window = self.window
        if window.save_worker.failed_tasks:
            text = 'Save failed on this computer'
        elif window.save_worker.save_queue.unfinished_tasks:
            text = 'Saving...'
        elif window.current_frame_modified:
            text = 'Unsaved changes'
        else:
            text = 'Saved on this computer'
        if self.linked() and self.pending() and not self.assigned():
            text = 'Saved here; not uploaded yet' if text == 'Saved on this computer' else (
                text + '; not uploaded yet')
        self.local_status.setToolTip(
            'Annotations save automatically on this computer. "Not uploaded yet" means the shared '
            'folder does not have your latest edits; the upload button on the right sends them.')
        automatic = self.automatic_work.description()
        if automatic:
            text += ' \u00b7 ' + automatic
        self.local_status.setText(text)

    def autosave(self):
        window = self.window
        # Saving carries on during an automatic background upload; only an operation with its own
        # dialog holds it back.
        if not window.project_path or window._sync_operation or not window.current_frame_modified:
            return
        if window.save_worker.save_queue.unfinished_tasks or getattr(window.canvas, 'is_drawing', False):
            self.save_timer.start()
            return
        try:
            # Snapshot the active mask without committing it or clearing brush undo.
            window._save_annotation_sources(use_background=True)
            self.update_save_status()
        except Exception as exc:
            self.local_status.setText('Save failed on this computer')
            self.local_status.setToolTip(str(exc))

    def upload(self):
        if self.assigned():
            self.automatic_work.retry()
        else:
            self.window.sync_current_project()

    def check_shared(self):
        from gui.lab_startup import working_locally
        if working_locally():
            self.shared_status.setText('Working locally; shared copy not checked')
            self.update_button.hide()
            self.update_help.hide()
            return
        if not self.linked() or (self.worker and self.worker.isRunning()) or self.window._sync_in_progress:
            return
        project = str(self.window.project_path)
        generation = self.generation
        configuration = setting_json('project_sync/destination', {})
        self.shared_status.setText('Shared copy: checking...')
        self.check_button.setEnabled(False)
        self.worker = OperationWorker(lambda progress, cancelled:
                                      project_activity(project, configuration, cancelled), self)
        worker = self.worker
        worker.finished.connect(lambda: self.checked(worker, project, generation))
        worker.start()

    def checked(self, worker, project, generation):
        if worker is not self.worker:
            return
        self.check_button.setEnabled(True)
        self.worker = None
        worker.deleteLater()
        if str(self.window.project_path) != project:
            if self.linked():
                QTimer.singleShot(0, self.check_shared)
            return
        if generation != self.generation:
            self.shared_status.setText('Shared copy: you edited during the check; check again')
            self.update_button.hide()
            self.update_help.hide()
            return
        if worker.error:
            self.shared_status.setText('Shared folder unavailable; your work is saved on this computer')
            self.shared_status.setToolTip(str(worker.error))
            self.update_button.hide()
            self.update_help.hide()
            return
        result = worker.result
        self.status = result
        self.shared_status.setText(shared_status_text(result))
        self.shared_status.setToolTip(result['message'])
        self.update_button.setVisible(result['status'] in ('update', 'attention') and not self.assigned())
        self.update_help.setVisible(not self.update_button.isHidden())
        if generation == self.generation and result['changed'] is not None:
            self._unwritten_flags.pop(self.key('unpublished'), None)
            self.settings.setValue(self.key('unpublished'), result['changed'])
            if result['changed']:
                self.automatic_work.queue_existing()
        director = result.get('director')
        if director:
            actor = self.window.contributor_session or {}
            role = 'Project director' if director['id'] == actor.get('id') else 'Contributor'
            self.person.setText(self.person.fontMetrics().elidedText(
                actor.get('name', '') + ' | ' + role, Qt.TextElideMode.ElideRight, 180))
            self.person.setToolTip(actor.get('name', '') + ' | ' + role + '\nProject director: ' + director['name']
                                   + '\nChange contributor or import/export your profile')
        self.update_save_status()

    def stop_check(self):
        self.save_timer.stop()
        stopped = self.automatic_work.stop()
        stopped = self.automatic_intake.stop() and stopped
        stopped = self.home.inbox.stop() and stopped
        stopped = self.assignments_page.stop() and stopped
        stopped = self.window.video_browser.stop() and stopped
        stopped = self.window.annotation_work.review.stop() and stopped
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            stopped = self.worker.wait(2000) and stopped
        return stopped

    def confirm_upload_on_close(self):
        if self.assigned():
            return self.automatic_work.finish_session()
        if not self.linked() or not self.pending():
            return True
        box = QMessageBox(self.window)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setWindowTitle('Upload Saved Progress?')
        box.setText('Your work is saved on this computer. Upload it to the shared project before closing?')
        upload = box.addButton('Upload and Close', QMessageBox.ButtonRole.AcceptRole)
        local = box.addButton('Close with Work Saved Locally', QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(upload)
        box.exec()
        if box.clickedButton() is local:
            return True
        if box.clickedButton() is upload:
            return bool(self.window.sync_current_project())
        return False

    def prepare_close(self):
        if not self.assignments_page.confirm_discard():
            return False
        self.save_timer.stop()
        self.remember_view()
        window = self.window
        try:
            if window.project_path and window.current_frame_modified:
                window._save_annotation_sources(annotations=window.canvas.get_annotations())
            window.save_worker.wait_until_idle()
        except Exception as exc:
            QMessageBox.warning(window, 'Local Work Not Saved',
                                str(exc) + '\nThe application will stay open.')
            return False
        if not self.confirm_upload_on_close():
            return False
        if not self.assigned() and not self.automatic_work.finish_session():
            return False
        if not self.stop_check():
            window.status_label.setText('Shared-folder check is stopping; please close again in a moment')
            return False
        self.write_noted_flags(now=True)
        return True
