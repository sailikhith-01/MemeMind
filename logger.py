"""CSV distraction logger."""

from __future__ import annotations

import csv
import threading
from datetime import datetime
from pathlib import Path


class DistractionLogger:
    HEADER = ["timestamp", "state", "meme_filename", "duration_sec"]

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create the folder and write the CSV header if the file is missing or empty."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.HEADER)

    def log(self, state: str, meme_filename: str, duration_sec: float) -> None:
        """Append one event row. Recreates the file/header if it was deleted mid-run."""
        row = [
            datetime.now().isoformat(timespec="seconds"),
            state,
            meme_filename,
            f"{duration_sec:.2f}",
        ]
        with self._lock:
            self._ensure_file()
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)