"""grouped_gemm: ``cat([A_g @ B for g in range(4)])`` with one shared B.

The reference runs in float32 on the GPU: a float64 host GEMM of the largest
row (4.4 TFLOP) would take minutes, and float32 is exact far below bf16 ulp.

Helion's side is a kernel of this module, not examples/grouped_gemm.py's,
the one other benchmarks run.  The example's persistent kernel hand-rolls its
schedule: ``hl.grid(get_num_sm(device))`` workers, each taking every
num_workers-th tile of every group, so the config can't choose the launch.
Here the same tiles are one ``hl.grid`` of (group, M tile, N tile) work
items, which the config's ``pid_type`` runs flat or as persistent workers and
``num_sm_multiplier`` sizes.  The tile body is the example's.  It is ordinary
Helion with nothing backend-specific, and the example itself is unchanged.

The kernel reads where each group's rows start in their concatenation, the
int32 ``offsets`` [G + 1].  They depend only on the groups' sizes, so they are
an input built outside timing: MLX's formulation (one concatenation, one GEMM)
needs no such table, and building it in every call would time a host-to-device
copy that only Helion's side makes.  The other providers ignore it.  Helion's
call still concatenates the groups, as MLX's does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ._grouped_gemm_grid import grouped_gemm_jagged_grid
from helion._testing import import_example

_reference_grouped_gemm = import_example("grouped_gemm")._reference_grouped_gemm

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case


MODE = "fwd"
HELION_KERNELS = (grouped_gemm_jagged_grid,)


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    g, n = case.params["G"], case.params["N"]
    host = {
        f"a{i}": torch.rand(n, n, generator=gen, dtype=torch.bfloat16) for i in range(g)
    }
    host["b"] = torch.rand(n, n, generator=gen, dtype=torch.bfloat16)
    # Each group's first row in the concatenation, and the rows' end.
    starts = [0]
    for i in range(g):
        starts.append(starts[-1] + host[f"a{i}"].size(0))
    host["offsets"] = torch.tensor(starts, dtype=torch.int32)
    return host


def reference(*args: torch.Tensor) -> torch.Tensor:
    *groups, b, _offsets = args
    b = b.to("mps", torch.float32)
    return torch.cat([a.to("mps", torch.float32) @ b for a in groups]).cpu()


def eager(*args: torch.Tensor) -> torch.Tensor:
    *groups, b, _offsets = args
    return _reference_grouped_gemm(list(groups), [b] * len(groups))


def helion(*args: torch.Tensor) -> torch.Tensor:
    *groups, b, offsets = args
    return grouped_gemm_jagged_grid(torch.cat(groups), b, offsets)


def mlx(*args: mx.array) -> mx.array:
    import mlx.core as mx

    *groups, b, _offsets = args
    return mx.concatenate(groups) @ b
