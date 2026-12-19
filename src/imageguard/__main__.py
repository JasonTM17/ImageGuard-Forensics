"""Entry point: `python -m imageguard`."""

if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()

    from imageguard.cli import main

    main()
