"""Launcher cho PyInstaller — entry point của .exe build.

Giữ ở repo root: PyInstaller cần file script thật (không phải -m)."""

if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()

    from imageguard.ui.app import main

    raise SystemExit(main())
