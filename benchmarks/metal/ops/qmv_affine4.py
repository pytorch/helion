"""qmv_affine4: qmm_affine4's weights and matrix sizes at one and four rows,
each provider on the kernel its library dispatches for the shape.

``mx.quantized_matmul`` runs its matrix-vector kernel at one row
(``affine_qmv_fast``) and its neural-accelerator kernel from 4 rows
(``affine_qmv_nax`` on an M5), which rounds the dequantized weight to x's
dtype.  Helion runs qmm_affine4's kernel, ``affine_qmm_rounded``, which
takes the same forms at the same rows: at one row the LLM study's
``affine_qmv`` loop, without matrix units (each thread accumulates over its
share of K for every row, a weight code is unpacked once for all the rows,
the threads sharing a tile of N finish with one reduction over K, and the
codes decode with MLX's qdot trick: each nibble masked in place, the
activations pre-scaled by the matching power of two, the group's bias
applied once through sum(x)); from 4 rows its product form with the weight
rounded once to x's dtype.  On an M5 both providers compute MLX 0.32.5's
numerics, each through its own library's dispatch (on an M4, MLX's 4-row
kernel, ``affine_qmv_mma``, keeps the weight in float).  The inputs,
reference and baselines are qmm_affine4's (torch's, PyTorch's own int4
matmul on its int4pack format).
"""

from __future__ import annotations

from .qmm_affine4 import HELION_KERNELS  # noqa: F401
from .qmm_affine4 import eager  # noqa: F401
from .qmm_affine4 import helion  # noqa: F401
from .qmm_affine4 import inputs  # noqa: F401
from .qmm_affine4 import mlx  # noqa: F401
from .qmm_affine4 import reference  # noqa: F401
from .qmm_affine4 import to_mps  # noqa: F401

MODE = "fwd"
