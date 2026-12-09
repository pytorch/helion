"""Shared synthetic test helpers for tcgen05 shared epilogue fanout tests."""

from __future__ import annotations

import ast
from itertools import count
from typing import TYPE_CHECKING
from typing import cast

import torch

import helion
from helion._compiler.cute.epilogue_fanout import FanoutIteration
from helion._compiler.cute.epilogue_fanout import FanoutStore
from helion._compiler.cute.epilogue_fanout import PairedFanoutPlan
from helion._compiler.cute.epilogue_fanout import render_chain
import helion.language as hl

if TYPE_CHECKING:
    from helion._compiler.cute.cute_epilogue import _AuxiliaryTensorLoadExpr
    from helion._compiler.cute.cute_epilogue import _RuntimeScalarExpr


@helion.kernel(backend="cute", static_shapes=True)
def _paired_fanout_fixture(
    x: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        g = torch.sigmoid(acc).to(x.dtype)
        s[tile_m, tile_n] = g
        out[tile_m, tile_n] = (2.0 * x[tile_m, tile_n] * g).to(x.dtype)
    return out, s


def fanout_store_records() -> tuple[FanoutStore, FanoutStore]:
    """Build a synthetic 2-output ``FanoutStore`` pair for ``combine_stores`` tests."""
    args = (
        torch.empty((256, 256), dtype=torch.float16),
        torch.empty((256, 256), dtype=torch.float16),
    )
    bound = _paired_fanout_fixture._bind_isolated(args)
    plans = bound.config_spec._cute_tcgen05_config.epilogue_fanout_plans
    assert len(plans) == 1
    plan: PairedFanoutPlan = plans[0]
    leaves = plan.chains[1].auxiliary_tensor_loads
    assert len(leaves) == 1

    aux: dict[_AuxiliaryTensorLoadExpr | _RuntimeScalarExpr, str] = {leaves[0]: "aux"}
    names = count()
    records = []
    for index, chain in enumerate(plan.chains):
        rendered = render_chain(
            chain,
            f"acc{index}",
            lambda name: f"{name}_{next(names)}",
            "        ",
            {} if index == 0 else aux,
        )
        main = cast("ast.If", ast.parse("if True:\n    pass").body[0])
        iteration = FanoutIteration(
            tmem_read=f"        read{index}()\n",
            auxiliary_loads="",
            arithmetic=rendered.source,
            assignment=f"        value{index} = {rendered.result}\n",
            value_name=f"value{index}",
            target_dtype="cutlass.Float16",
            release="        release()\n" if index else "",
            register_store=f"        store{index}()\n",
            chain=rendered,
            auxiliary_names={} if index == 0 else aux,
        )
        records.append(
            FanoutStore(
                plan=plan,
                site=plan.stores[index],
                main=main,
                setup=(),
                setup_without_acquire=(),
                iteration=iteration,
                subtile_count=f"count{index}",
                acquire="        acquire()\n",
                wait="        wait()\n" if not index else "",
                barrier=f"barrier{index}",
                buffer=f"buffer{index}",
                buffer_expr="tile * 4 + _tcgen05_subtile",
                c_stages=4,
                r2s=f"        r2s{index}()\n",
                tma=("        if warp0:\n" if not index else "")
                + f"            tma{index}()\n",
                commit="            commit()\n",
                advance="advance()\n" if index else "",
                leader_acquire="        if warp0:\n            acquire()\n",
                tma_commit_block=(
                    f"        if warp0:\n            tma{index}()\n            commit()\n"
                ),
            )
        )
    return records[0], records[1]
