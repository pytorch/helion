"""How the suite calls torch.compile: TritonBench's compile variants use
max-autotune without CUDA graphs, on the whole graph. The providers time
it this way, and the report names it from here (it imports no torch)."""

from __future__ import annotations

TORCH_COMPILE_MODE = "max-autotune-no-cudagraphs"
TORCH_COMPILE_FULLGRAPH = True
