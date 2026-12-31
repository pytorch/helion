"""Kernels and hand-written lane bodies shared by the tests of
``fold_lane_reductions`` (``test_cute_lane_fold_reductions.py``, with its GPU
checks, and ``test_cute_lane_fold_stores.py`` on the CPU)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

import helion
from helion._compiler.cute.fold_lane_reductions import fold_site_key
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


def online_softmax_rows_copy(
    x: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``online_softmax_rows`` over ``x + bias`` that also stores the sums it
    reduces: a per-element store behind the tile's reductions."""
    m, n = x.size()
    lse = torch.empty([m], dtype=torch.float32, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        running_max = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        running_sum = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n].to(torch.float32) + bias[tile_n].to(
                torch.float32
            )
            new_max = torch.maximum(running_max, torch.amax(values, dim=-1))
            alpha = torch.exp(running_max - new_max)
            running_sum = running_sum * alpha + torch.sum(
                torch.exp(values - new_max[:, None]), dim=-1
            )
            running_max = new_max
            out[tile_m, tile_n] = values.to(out.dtype)
        lse[tile_m] = running_max + torch.log(running_sum)
    return lse, out


def online_softmax_rows_two_copies(
    x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, negated: torch.Tensor
) -> torch.Tensor:
    """``online_softmax_rows_copy`` storing the sums into ``out`` and their
    negation into ``negated``: two per-element stores behind the tile's
    reductions, through two arguments that a caller may bind to one
    buffer."""
    m, n = x.size()
    lse = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        running_max = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        running_sum = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n].to(torch.float32) + bias[tile_n].to(
                torch.float32
            )
            new_max = torch.maximum(running_max, torch.amax(values, dim=-1))
            alpha = torch.exp(running_max - new_max)
            running_sum = running_sum * alpha + torch.sum(
                torch.exp(values - new_max[:, None]), dim=-1
            )
            running_max = new_max
            out[tile_m, tile_n] = values.to(out.dtype)
            negated[tile_m, tile_n] = (-values).to(negated.dtype)
        lse[tile_m] = running_max + torch.log(running_sum)
    return lse


def centered_rows(x: torch.Tensor) -> torch.Tensor:
    """``v - sum(v)`` over a register tile: every element reads the tile's
    reduction."""
    m, n = x.shape
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            v = x[tile_m, tile_n]
            out[tile_m, tile_n] = v - v.sum(-1, keepdim=True)
    return out


def device_loop_body(code: str) -> str:
    """The text of the ``hl.tile(n)`` device loop."""
    tree = ast.parse(code)
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    loops = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("tile_offset_")
    ]
    assert len(loops) == 1, [ast.unparse(loop.target) for loop in loops]
    return ast.unparse(loops[0])


def copy_config(vec: int, **extra: object) -> helion.Config:
    """Eight rows a CTA, a warp a row, 512 columns a trip: ``512 / (32 *
    vec)`` packets of ``vec`` consecutive columns a thread, the packets of a
    thread ``32 * vec`` columns apart."""
    return helion.Config.from_dict(
        {
            "block_sizes": [8, 512],
            "num_threads": [0, 32],
            "cute_vector_widths": [1, vec],
            "cute_lane_layouts": ["blocked", "strided"],
            **extra,
        }
    )


def copy_inputs(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of 4090 bf16 in a padded ``[16, 4096]`` input: the loads' rows
    start on 16-byte boundaries, the output's rows (8180 bytes apart) on
    4-byte ones, and a row ends inside a packet."""
    padded = torch.randn(16, 4096, device=device, dtype=torch.bfloat16)
    return padded[:, :4090], torch.randn(4090, device=device, dtype=torch.bfloat16)


def lane_body(extra: str = "", consumer: str = "m = v_2") -> list[ast.stmt]:
    source = f"""
for tile_offset_1 in range(0, 16384, 4096):
    _lane_unroll_loads_0 = []
    for lane_1 in cutlass.range_constexpr(2):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16
        vec = cute.arch.load(ptr + lane_base_1, ir.VectorType.get([16], cutlass.Uint16.mlir_type))
        _lane_unroll_loads_0.append(vec)
    for lane_1 in cutlass.range_constexpr(2):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 128 + tid) * 16
        vec = _lane_unroll_loads_0[lane_1]
        strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(16):
            v_0 = cutlass.Float32(cutlass.Uint16(vec[vec_lane_1]).bitcast(cutlass.BFloat16))
            acc = cute.arch.fmax(acc, v_0, nan=True)
        red = _cute_grouped_reduce_shared_two_stage(acc, 'max', cutlass.Float32(float('-inf')), strided_lane, strided_lane % 128, 0, pre=1, group_span=128, group_count=1)
        amax = cutlass.Float32(red)
        v_2 = cute.math.max(cutlass.Float32(m), cutlass.Float32(amax), propagate_nan=True)
        {extra}
        {consumer}
"""
    return ast.parse(source).body


def fold_sites(body: list[ast.stmt], lane: str = "lane_1") -> dict[str, set[str]]:
    return {
        lane: {
            fold_site_key(node)
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func)
            in ("_cute_grouped_reduce_shared_two_stage", "_cute_grouped_reduce_warp")
        }
    }


def new_var_factory() -> Callable[[str], str]:
    counter = [0]

    def new_var(name: str) -> str:
        counter[0] += 1
        return f"{name}{counter[0]}"

    return new_var
