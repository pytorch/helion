"""Track 4 of the Metal campaign: Transformers + Helion against llama.cpp (on GGUF files) and
mlx-lm (on mlx 4-bit checkpoints), each on the other engine's own checkpoint.

  python -m benchmarks.metal.campaign.track4 run OUT/t4 --expected-head SHA [--checkpoints A,B] [--rounds 3]
  python -m benchmarks.metal.campaign.track4 reduce OUT/t4 --to OUT/report

``pins`` holds what is measured, ``engines`` one engine run, ``campaign`` the resumable
driver, ``reduction`` the report's summary.
"""

from __future__ import annotations

from . import pins
from .campaign import provenance_problem
from .campaign import quick_problems
from .campaign import run
from .reduction import reduce

__all__ = ["pins", "provenance_problem", "quick_problems", "reduce", "run"]
