"""
Pretuned configs for ``dist_moe``: the Helion kernels of Dist-MoE's
expert-parallel MoE layer (``benchmarks/cute/dist_moe/kernels``) on the Helion
CuTe backend.
Backend: explicit per-binding tables (``bindings/<module>.json``)

Tuned on an NVIDIA GB300 (sm103).  Each config is the one that Dist-MoE's
benchmark cells (two ranks; BF16, MXFP8 and NVFP4; inference and training)
ran one binding of a kernel with.  For 282 of the 362 bindings that is the
config a search selected, timed in the cache regime of the cell.  The cells
ran the other 80 without a search: 52 with the kernel's declared config and
28 with Helion's default config for the binding.  ``_dist_moe_bindings.py``
says what a binding is and what the tables hold.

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
