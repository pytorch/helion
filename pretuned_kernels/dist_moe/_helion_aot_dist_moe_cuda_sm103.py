"""
Pretuned configs for ``dist_moe``: the Helion kernels of Dist-MoE's
expert-parallel MoE layer (``benchmarks/cute/dist_moe/kernels``) on the Helion
CuTe backend.
Backend: explicit per-binding tables (``bindings/<module>.json``)

The 362 bindings were captured on an NVIDIA GB300 (sm103) in two-rank
BF16, MXFP8 and NVFP4 inference and training runs. Searches selected the configs
for 282 bindings in their benchmark cells' cache regimes. Of these, 281
bindings still use their original selections. The BF16 decode W2 weight-gradient binding now uses two
A/B stages following a later comparison of balanced and concentrated
two-rank training. The other 80 bindings still use their original
unsearched configs, 52 declared by the kernel and 28 selected by
Helion's default. ``_dist_moe_bindings.py`` describes the tables.

A call that the tables do not hold (another shape, dtype, layout or alignment
of an argument, another scalar) has no config here: ``autotune_dist_moe``
returns None.

Provides, for the entry dist_moe:
- TABLE: the bindings this file serves (all of the tables')
- binding_dist_moe(kernel, *args): the stored binding of a call of ``kernel``
  (``<module>.<kernel>``) with its complete positional arguments, or None
- autotune_dist_moe(kernel, *args): its config dict, or None
"""

from __future__ import annotations

from pathlib import Path

from helion._testing import import_path

_bindings = import_path(Path(__file__).with_name("_dist_moe_bindings.py"))

TABLE = _bindings.Table()
binding_dist_moe = TABLE.find
autotune_dist_moe = TABLE.config
