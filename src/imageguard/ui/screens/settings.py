"""Lựa chọn phương pháp mặc định cho tab Phân tích."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.method_presets import (
    ALL_ANALYZE_METHODS,
    ANALYZE_METHOD_SPECS,
    DEFAULT_ANALYZE_METHODS,
    AnalyzeDefaults,
)


def _check_option(name: str, description: str) -> QCheckBox:
    check = QCheckBox(name)
    check.setToolTip(description)
    apply_a11y(check, name, description)
    return check


def _option_group(title: str, entries: Iterable[tuple[QCheckBox, str]]) -> QGroupBox:
    group = QGroupBox(title)
    form = QFormLayout(group)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(20)
    form.setVerticalSpacing(6)
    for check, description in entries:
        text_label = QLabel(description)
        text_label.setWordWrap(True)
        form.addRow(check, text_label)
    return group


class SettingsScreen(QWidget):
    defaults_changed = Signal(object)

    def __init__(self, parent=None, *, preferences_path: Path | None = None) -> None:
        super().__init__(parent)
        self._preferences_path = preferences_path
        self.saved_defaults = self._load_defaults()
        self.method_checks: dict[str, QCheckBox] = {}
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        apply_a11y(scroll, strings.A11Y_SETTINGS_GUIDE)

        content = QWidget()
        guide = QVBoxLayout(content)
        guide.setContentsMargins(0, 0, 8, 0)
        guide.setSpacing(12)
        for title, methods in strings.METHOD_HELP_GROUPS.items():
            entries = []
            for method, description in methods.items():
                check = _check_option(strings.METHOD_LABEL[method], description)
                self.method_checks[ANALYZE_METHOD_SPECS[method]] = check
                entries.append((check, description))
            guide.addWidget(_option_group(title, entries))
        self.chk_auto_face = _check_option(
            strings.SETTINGS_AUTO_FACE, strings.SETTINGS_AUTO_FACE_HELP,
        )
        self.chk_corroborated = _check_option(
            strings.CHK_CORROBORATED_FUSION, strings.HELP_CORROBORATED_FUSION,
        )
        guide.addWidget(_option_group(strings.SETTINGS_ANALYSIS_OPTIONS, (
            (self.chk_auto_face, strings.SETTINGS_AUTO_FACE_HELP),
            (self.chk_corroborated, strings.HELP_CORROBORATED_FUSION),
        )))
        guide.addStretch()

        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        intro = QLabel(strings.SETTINGS_DEFAULTS_INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        layout.addWidget(scroll, 1)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        for check in (*self.method_checks.values(), self.chk_auto_face, self.chk_corroborated):
            check.toggled.connect(self.lbl_status.clear)
        actions = QHBoxLayout()
        self.btn_reset = QPushButton(strings.SETTINGS_RESET)
        self.btn_reset.clicked.connect(self._reset)
        actions.addWidget(self.btn_reset)
        actions.addStretch()
        self.btn_save = QPushButton(strings.SETTINGS_SAVE)
        self.btn_save.clicked.connect(self._save)
        actions.addWidget(self.btn_save)
        layout.addLayout(actions)
        self._show_defaults(self.saved_defaults)

    def _open_preferences(self) -> QSettings | None:
        if self._preferences_path is None:
            return None
        return QSettings(str(self._preferences_path), QSettings.Format.IniFormat)

    def _load_defaults(self) -> AnalyzeDefaults:
        preferences = self._open_preferences()
        if preferences is None:
            return AnalyzeDefaults()
        saved = preferences.value("analysis/methods", "", type=str) or ""
        enabled = set(saved.split(","))
        methods = tuple(spec for spec in ALL_ANALYZE_METHODS if spec in enabled)
        return AnalyzeDefaults(
            methods=methods or DEFAULT_ANALYZE_METHODS,
            corroborated=preferences.value("analysis/corroborated", False, type=bool),
            auto_face_methods=preferences.value("analysis/auto_face_methods", True, type=bool),
        )

    def _show_defaults(self, defaults: AnalyzeDefaults) -> None:
        for spec, check in self.method_checks.items():
            check.setChecked(spec in defaults.methods)
        self.chk_corroborated.setChecked(defaults.corroborated)
        self.chk_auto_face.setChecked(defaults.auto_face_methods)

    def _reset(self) -> None:
        self._show_defaults(AnalyzeDefaults())
        self.lbl_status.setText(strings.SETTINGS_RESET_READY)

    def _save(self) -> None:
        methods = tuple(spec for spec, check in self.method_checks.items() if check.isChecked())
        if not methods:
            self.lbl_status.setText(strings.SETTINGS_NO_METHODS)
            return
        defaults = AnalyzeDefaults(
            methods=methods,
            corroborated=self.chk_corroborated.isChecked(),
            auto_face_methods=self.chk_auto_face.isChecked(),
        )
        preferences = self._open_preferences()
        if preferences is not None:
            preferences.setValue("analysis/methods", ",".join(defaults.methods))
            preferences.setValue("analysis/corroborated", defaults.corroborated)
            preferences.setValue("analysis/auto_face_methods", defaults.auto_face_methods)
            preferences.sync()
            if preferences.status() != QSettings.Status.NoError:
                self.lbl_status.setText(strings.SETTINGS_SAVE_FAILED)
                return
        self.saved_defaults = defaults
        self.defaults_changed.emit(defaults)
        self.lbl_status.setText(strings.SETTINGS_SAVED)
