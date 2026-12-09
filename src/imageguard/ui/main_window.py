"""MainWindow — tabs Analyze / Enhance / History / Settings."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from imageguard.services.analysis_service import AnalysisService
from imageguard.services.history_service import HistoryService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.screens.analyze import AnalyzeScreen
from imageguard.ui.screens.enhance import EnhanceScreen
from imageguard.ui.screens.history import HistoryScreen
from imageguard.ui.screens.settings import SettingsScreen
from imageguard.ui.screens.stats import StatsScreen


class MainWindow(QMainWindow):
    def __init__(self, analysis: AnalysisService, history: HistoryService) -> None:
        super().__init__()
        self.setWindowTitle(strings.APP_TITLE)
        self.resize(1200, 800)
        self.setAcceptDrops(True)
        self._closing = False
        self._close_timer = QTimer(self)
        self._close_timer.setInterval(50)
        self._close_timer.timeout.connect(self._finish_close_when_idle)
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.analyze = AnalyzeScreen(analysis)
        self.enhance = EnhanceScreen()
        self.history = HistoryScreen(history)
        self.stats = StatsScreen(history)
        self.settings = SettingsScreen(analysis.cfg)
        self.tabs.addTab(self.analyze, strings.TAB_ANALYZE)
        self.tabs.addTab(self.enhance, strings.TAB_ENHANCE)
        self.tabs.addTab(self.history, strings.TAB_HISTORY)
        self.tabs.addTab(self.stats, strings.TAB_STATS)
        self.tabs.addTab(self.settings, strings.TAB_SETTINGS)
        apply_a11y(self.tabs, strings.A11Y_MAIN_TABS)
        self.analyze.send_to_enhance.connect(self._open_in_enhance)

        def _refresh(i):
            cur = self.tabs.currentWidget()
            if cur is self.history:
                self.history.refresh()
            elif cur is self.stats:
                self.stats.refresh()

        self.tabs.currentChanged.connect(_refresh)
        lay.addWidget(self.tabs, 1)
        credits_divider = QFrame(central)
        credits_divider.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(credits_divider)
        credits = QWidget(central)
        credits_layout = QVBoxLayout(credits)
        credits_layout.setContentsMargins(12, 4, 12, 8)
        credits_layout.setSpacing(2)
        self.project_topic = QLabel(strings.PROJECT_TOPIC, credits)
        self.project_topic.setWordWrap(True)
        topic_font = self.project_topic.font()
        topic_font.setBold(True)
        self.project_topic.setFont(topic_font)
        credits_layout.addWidget(self.project_topic)
        self.project_team = QLabel(strings.PROJECT_TEAM, credits)
        self.project_team.setWordWrap(True)
        credits_layout.addWidget(self.project_team)
        lay.addWidget(credits)

    def _jobs_running(self) -> bool:
        # A result can already be queued while QRunnable.run is still returning.
        # Wait for the actual pools, not just the screen's _worker reference.
        return any(screen._pool.activeThreadCount() > 0 for screen in (self.analyze, self.enhance))

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._jobs_running():
            self._close_timer.stop()
            self._closing = False
            self.tabs.setEnabled(True)
            self.statusBar().clearMessage()
            super().closeEvent(event)
            return
        event.ignore()
        if not self._closing:
            self._closing = True
            self.tabs.setEnabled(False)
            self.analyze._cancel()
            self.enhance._cancel()
            self.statusBar().showMessage(strings.STATUS_CLOSING_JOBS)
        # Cancellation is cooperative. Keep processing queued signals and paint
        # events while a native operation reaches its next safe checkpoint.
        self._close_timer.start()

    def _finish_close_when_idle(self) -> None:
        if not self._jobs_running():
            self.close()

    def _open_in_enhance(self, path: Path) -> None:
        if self._closing:
            return
        self.tabs.setCurrentWidget(self.enhance)
        self.enhance.load_path(path)
        idx = self.enhance.combo_op.findData("super_res")
        if idx >= 0:
            self.enhance.combo_op.setCurrentIndex(idx)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if not self._closing and event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if self._closing:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                path = Path(urls[0].toLocalFile())
                if path.is_file():
                    event.acceptProposedAction()
                    self.tabs.setCurrentWidget(self.analyze)
                    self.analyze.load_path(path)
                    return
        super().dropEvent(event)
