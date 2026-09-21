"""Launch the desktop application with logging for windowed executables."""
import os
from pathlib import Path
import sys


def main():
    if sys.stdout is None or sys.stderr is None:
        log_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "PhotoNumberSorterAI"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = (log_dir / "runtime.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    from number_photo_sorter import main as run_app
    run_app()


if __name__ == "__main__":
    main()
