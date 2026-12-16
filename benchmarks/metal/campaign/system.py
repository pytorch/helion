"""Machine state the campaign reads without touching the GPU."""

from __future__ import annotations

import subprocess


def memory_free_pct() -> float | None:
    """The system's free memory percentage (``memory_pressure -Q``), or None."""
    try:
        out = subprocess.run(
            ["memory_pressure", "-Q"], capture_output=True, text=True, timeout=10
        ).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return float(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        return None
    return None
