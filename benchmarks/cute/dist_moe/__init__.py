"""Dist-MoE benchmarks and their historical checkout imports."""

from __future__ import annotations

from pathlib import Path

# Earlier generated sources import benchmarks.cute.dist_moe.kernels and formats.
__path__.append(str(Path(__file__).resolve().parents[3] / "pretuned_kernels/dist_moe"))
