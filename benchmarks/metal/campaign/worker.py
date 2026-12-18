"""One campaign worker process: ``python -m benchmarks.metal.campaign.worker
TRACK PHASE CELL OUT``, started by ``supervisor.py``.

It loads the command-buffer timer before anything imports torch or MLX, so
the timer's hooks are in place before either runtime first touches Metal,
then runs ``PHASE`` (tune or time) of ``CELL`` with the track's module, which
writes its record to ``OUT``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

from . import trace
from .supervisor import TRACKS  # the registry imports only the standard library


def main(argv: list[str]) -> None:
    track, phase, cell, out = argv
    trace.load()
    # The track's module (torch, MLX, Helion) is imported only now that the
    # timer is loaded.
    module = importlib.import_module(TRACKS[track].module)
    module.run(phase, cell, Path(out))


if __name__ == "__main__":
    main(sys.argv[1:])
