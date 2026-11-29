"""Environment checks must not regenerate docs unless requested."""

import sys

from scripts import verify_env


def test_check_prints_diagnostics_without_rewriting_docs(tmp_path, monkeypatch, capsys):
    document = tmp_path / "environment.md"
    document.write_text("Reference environment\n", encoding="utf-8")
    monkeypatch.setattr(verify_env, "OUT", document)
    monkeypatch.setattr(sys, "argv", ["verify_env.py", "--check"])

    verify_env.main()

    assert "Haar Cascade:" in capsys.readouterr().out
    assert document.read_text(encoding="utf-8") == "Reference environment\n"


def test_environment_document_generation_still_works(tmp_path, monkeypatch, capsys):
    document = tmp_path / "environment.md"
    monkeypatch.setattr(verify_env, "OUT", document)
    monkeypatch.setattr(sys, "argv", ["verify_env.py"])

    verify_env.main()

    assert document.read_text(encoding="utf-8") == capsys.readouterr().out
