"""Project a local M5 report.json or explicitly dispatch reviewed aggregates."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_input
import publish_nightly

if __name__ == "__main__":
    publish_nightly.main(m5_input)
