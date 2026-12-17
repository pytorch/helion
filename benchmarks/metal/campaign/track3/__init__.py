"""Track 3: memory-bound TorchInductor graphs, Helion inside torch.compile
against stock torch.compile, on MPS.

The 51 points of ``benchmarks/cute/better_benchmark`` (the graphs its
``inductor_pretuned`` holds, at their pinned shapes): better-benchmark's
fused regions from real models, each compiled by stock Inductor (Metal
kernels) and by helion.inductor (Helion kernels, Metal backend) with the
graph's own policy and ``emulate_precision_casts``, gated against eager MPS
(float64-anchored on a disagreement, streamed references for the five that
do not fit, a Philox oracle for the three that draw random numbers) and
timed against each other: wall time per call over batches of back-to-back
calls, every order of the arms equally often, in a fresh process per graph.

    python -m benchmarks.metal.campaign.track3 run OUT --expected-head SHA
    python -m benchmarks.metal.campaign.track3 summarize OUT
    python -m benchmarks.metal.campaign.track3 reduce OUT [--roof-gbps G] --to DIR

Run from the root of a clean checkout at ``SHA``, with better-benchmark at
``common.BETTER_BENCHMARK_COMMIT`` in ``BETTER_BENCHMARK_ROOT`` (default: a
``better-benchmark`` directory next to the repository).
"""

from __future__ import annotations

from .campaign import better_benchmark_problem
from .campaign import provenance_problem
from .campaign import run
from .reduction import reduce
from .summary import write_summary as summarize

__all__ = [
    "better_benchmark_problem",
    "provenance_problem",
    "reduce",
    "run",
    "summarize",
]
