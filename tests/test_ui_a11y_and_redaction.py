"""Accessible names cho checkbox phương pháp và redact đường dẫn trong lỗi enhance."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from imageguard.ui import strings


@pytest.fixture()
def services(tmp_path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "t.db",
                          artifacts_root=tmp_path / "art")


_METHOD_CHECKBOXES = (
    ("chk_kp", "copy_move_keypoint"),
    ("chk_bl", "copy_move_block"),
    ("chk_ela", "ela"),
    ("chk_noise", "noise_inconsistency"),
    ("chk_nloc", "noise_local"),
    ("chk_freq", "frequency_analysis"),
    ("chk_spl", "splicing_cues"),
    ("chk_trufor", "splicing_trufor"),
    ("chk_df", "deepfake_cues"),
    ("chk_dfphys", "deepfake_physics"),
    ("chk_dfml", "deepfake_ml"),
    ("chk_dfscreen", "deepfake_screen_coc"),
    ("chk_dfmc", "deepfake_multicam"),
    ("chk_dfens", "deepfake_ensemble"),
    ("chk_dfsbi", "deepfake_sbi"),
    ("chk_dfeffort", "deepfake_effort"),
    ("chk_aigen", "aigen_cues"),
)


def test_analyze_method_checkboxes_distinct_accessible_names(qtbot, services):
    from imageguard.ui.main_window import MainWindow

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    a = w.analyze
    seen: set[str] = set()
    assert set(strings.METHOD_HELP) == {key for _, key in _METHOD_CHECKBOXES}
    for attr, method_key in _METHOD_CHECKBOXES:
        chk = getattr(a, attr)
        label = strings.METHOD_LABEL[method_key]
        description = strings.METHOD_HELP[method_key]
        expected = strings.FMT_A11Y_ANALYZE_METHOD.format(
            group=strings.A11Y_ANALYZE_METHODS,
            label=label,
        )
        assert chk.text() == label
        assert "(" not in label and ")" not in label
        assert description and chk.toolTip() == description
        assert chk.accessibleDescription() == description
        assert chk.accessibleName() == expected
        assert chk.accessibleName() != strings.A11Y_ANALYZE_METHODS
        seen.add(chk.accessibleName())
    assert len(seen) == len(_METHOD_CHECKBOXES)
    assert "(" not in a.chk_corroborated_fusion.text()
    assert a.chk_corroborated_fusion.toolTip() == strings.HELP_CORROBORATED_FUSION


class _Exc(Exception):
    pass


@pytest.mark.parametrize(
    ("message", "expected_tail"),
    [
        (
            r"C:\Users\Jane Doe\Project Dir\file.png",
            "file.png",
        ),
        (
            'Permission denied: "C:\\Users\\Jane Doe\\secret.png"',
            'Permission denied: secret.png',
        ),
        (
            "cannot read '/home/jane/My Documents/scan.tiff'",
            "cannot read scan.tiff",
        ),
        (
            r"Open \\server\share\Team Dir\image.jpeg failed",
            "Open image.jpeg failed",
        ),
        (
            "Kernel size must be odd",
            "Kernel size must be odd",
        ),
        (
            "Division by zero",
            "Division by zero",
        ),
    ],
)
def test_sanitize_exception_text_paths(message, expected_tail):
    from imageguard.ui.screens.enhance import _sanitize_exception_text

    out = _sanitize_exception_text(_Exc(message))
    assert out == f"_Exc: {expected_tail}"
    assert "Jane Doe" not in out
    assert "Project Dir" not in out
    assert "\\\\server" not in out


def test_redact_paths_in_message_rejects_none():
    from imageguard.ui.error_redaction import redact_paths_in_message

    with pytest.raises(ValueError, match="message must be a string"):
        redact_paths_in_message(None)  # type: ignore[arg-type]


def test_sanitize_exception_empty_uses_generic():
    from imageguard.ui.screens.enhance import _sanitize_exception_text

    class _EmptyStrExc(Exception):
        def __str__(self) -> str:
            return "   "

    out = _sanitize_exception_text(_EmptyStrExc())
    assert out.endswith(strings.MSG_EXCEPTION_PATH_REDACTED)


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\Jane Doe\Project Dir\file.png",
        "/home/jane/My Documents/nested/file.png",
    ],
)
def test_redact_paths_basename_only(path):
    from imageguard.ui.error_redaction import redact_paths_in_message

    redacted = redact_paths_in_message(f"failed opening {path}")
    assert redacted == "failed opening file.png"
    assert "Jane" not in redacted
    assert "Documents" not in redacted


def test_sanitize_exception_text_redacts_url_credentials_and_host():
    from imageguard.ui.screens.enhance import _sanitize_exception_text

    out = _sanitize_exception_text(
        _Exc("cannot reach http://user:pass@192.168.1.20/private/shot.jpg")
    )
    assert out == "_Exc: cannot reach <url>"
    assert "user:pass" not in out
    assert "192.168.1.20" not in out


def test_redact_mixed_separator_windows_path():
    from imageguard.ui.error_redaction import redact_paths_in_message

    out = redact_paths_in_message(r"cannot open C:/Users/Jane Doe\secret.png")
    assert out == "cannot open secret.png"
    assert "Jane Doe" not in out


def test_redact_preserves_slash_prose_while_redacting_posix_paths():
    from imageguard.ui.error_redaction import redact_paths_in_message

    out = redact_paths_in_message("open/read/write failed on /home/alice/secret/frame.png")
    assert out == "open/read/write failed on frame.png"


def test_history_screen_and_detail_sanitize_exceptions(qtbot, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from imageguard.ui.screens.history import AnalysisDetailDialog, HistoryScreen

    secret_err = RuntimeError(
        r"failed at C:\Users\Jane Doe\secret\db.sqlite via http://alice:pw@10.0.0.5/api"
    )
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg))
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a: (str(tmp_path / "out.md"), "Markdown"),
    )

    class _BadSvc:
        store = SimpleNamespace(read=lambda _rel: (_ for _ in ()).throw(secret_err))

        def list(self, *_args, **_filters):
            raise secret_err

        def delete(self, _aid):
            raise secret_err

        def get(self, _aid):
            raise secret_err

    h = HistoryScreen(_BadSvc())  # type: ignore[arg-type]
    qtbot.addWidget(h)
    assert len(warnings) == 1
    assert "Jane Doe" not in warnings[0] and "alice:pw" not in warnings[0]

    monkeypatch.setattr(h, "_need_selection", lambda: True)
    monkeypatch.setattr(h, "_selected_id", lambda: "id-12345678")
    h._delete()
    h._reopen()

    monkeypatch.setattr(
        "imageguard.services.report_service.ReportService.export_markdown",
        lambda *_a: (_ for _ in ()).throw(secret_err),
    )
    h._export()

    detail = {
        "id": "id-12345678",
        "image_name": "a.png",
        "created_at": "2026-12-07T08:00:00",
        "verdict": "inconclusive",
        "duration_ms": 10,
        "config_hash": "cfg",
        "methods": [],
        "artifacts": [{"kind": "mask", "method": "ela", "rel_path": "mask.png"}],
    }
    dlg = AnalysisDetailDialog(detail, _BadSvc())  # type: ignore[arg-type]
    qtbot.addWidget(dlg)
    dlg.combo.setCurrentIndex(1)
    assert "Jane Doe" not in dlg.lbl_art_err.text()
    assert "alice:pw" not in dlg.lbl_art_err.text()
    dlg._export()

    assert len(warnings) == 5
    for msg in warnings:
        assert "Jane Doe" not in msg
        assert "alice:pw" not in msg
        assert "10.0.0.5" not in msg
