"""qmv_affine4: qmm_affine4's weights and matrix sizes at one and four rows,
on a matrix-vector Helion kernel.

``affine_qmv`` reads the same MLX affine 4-bit weights as ``affine_qmm``
but uses no matrix units: each thread accumulates over its share of K for
every row, a weight code is unpacked once for all the rows, and the threads
sharing a tile of N finish with one reduction over K.  It decodes with MLX's
qdot trick (each nibble masked in place, the activations pre-scaled by the
matching power of two, the group's bias applied once through sum(x)), as
``mx.quantized_matmul``'s matrix-vector kernel does.  The inputs, reference
and baselines are qmm_affine4's.
"""

from __future__ import annotations

import torch

from ._llm_kernels import affine_qmv
from .qmm_affine4 import eager  # noqa: F401
from .qmm_affine4 import inputs  # noqa: F401
from .qmm_affine4 import mlx  # noqa: F401
from .qmm_affine4 import reference  # noqa: F401

MODE = "fwd"
HELION_KERNELS = (affine_qmv,)


def helion(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    return affine_qmv(x, w.view(torch.int16), scales, biases)
