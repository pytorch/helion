"""Project a local RTX 5090 run directory or explicitly dispatch reviewed aggregates."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_nightly
import rtx5090_input

if __name__ == "__main__":
    publish_nightly.main(rtx5090_input)
