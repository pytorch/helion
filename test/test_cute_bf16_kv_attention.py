"""BF16-KV pool prefill attention (``bf16_kv_attention``): the structural proof, the whole-root plan and
the CuTe-DSL runtime.

The source, ``helion._testing.bf16_kv_attention.bf16_kv_prefill_attention``, attends a packed step of sequences over
a ``[rows, columns, H_kv, D]`` BF16 pool and reads its segments at run time from the rows ``(q_start, q_len, col,
kv_end)`` of the int32 ``seq_info`` table; its earlier spelling, ``bf16_kv_prefill_attention_one_segment``, reads the
first row only, a step of one sequence from query row 0, and takes the plan too (as the unsegmented launch).  The
CPU tests bind them for a modelled RTX 5090 (capability 12.0): both layer kinds
over several pool, ring, column and window sizes take the plan with the constants of their shapes, and kernels that
differ from the source in one captured scalar, the positions or the segment they read, the pool addressing, the
softmax base, the masks, the root grid or the head tile are not proved; the knobs of the lowering the plan displaces
collapse to their defaults.  A modelled RTX 4090 (capability 8.9) takes the plan too, as its runtime's cp.async,
bf16 ``mma.sync`` and ``cvt.rn.bf16x2`` are sm_80 instructions.  Native SM100 and SM103 bindings are covered in
``test_cute_kv_pool_capabilities``.  The CPU tests here also compile the GPU tests' kernels for sm_120a without a device.
The GPU tests (SM120, SM89, and SM100, where the kernels bind as for SM120 and the plan's runtime, which has no
SM120-only instruction, compiles for the device) compare the plan with an fp32 reference of ``triton::sdpa_varlen``'s semantics
and with eager Helion, at the model's shapes too (Lq 4096, a 6143-slot ring for window 2048, a flat history of
16384), and run one compiled kernel at several positions, columns and segment lengths, and over packed steps of several
segments; the two spellings give the same bits on a step of one segment; the pool rows that hold no
key of the sequence (the other columns among them), and the memory past each storage tensor, are NaN, so a read
outside the visible keys shows in the output.  With ``static_shapes=False`` the plan takes the query's length at
launch: the CPU tests check that the source's specializations are what admits it and the launch it renders, the GPU
tests run one kernel per layer kind at lengths that are not multiples of a position group, against the reference and
the static plan.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from pathlib import Path
import random
import re
import tempfile
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.bf16_kv_attention import BF16_KV_ATTENTION_KIND
from helion._compiler.cute.bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_BF16
from helion._compiler.cute.bf16_kv_attention_config import bf16_kv_attention_knobs
from helion._compiler.cute.bf16_kv_attention_config import (
    normalize_bf16_kv_attention_config,
)
from helion._compiler.cute.target_facts import RTX5090
from helion._compiler.cute.target_facts import SM12X_MAX_SMEM_PER_BLOCK
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing.bf16_kv_attention import bf16_kv_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_attention_reference
from helion._testing.bf16_kv_attention import bf16_kv_live_rows
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention_module_source
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention_one_segment
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm89_sm100_or_sm120
from helion._testing.cute_sm120 import sm89_render_target
from helion._testing.cute_sm120 import sm100_as_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion.autotuner.config_generation import ConfigGeneration
from helion.runtime.cute.host_wrappers.bf16_kv_attention import (
    bf16_kv_attention_host_call,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only
_KNOBS = tuple(BF16_KV_ATTENTION_CHOICES)


def _kernel(
    fn: Callable[..., torch.Tensor] = bf16_kv_prefill_attention,
    **settings: object,
) -> Kernel[torch.Tensor]:
    return helion.kernel(fn, backend="cute", **{"static_shapes": True, **settings})  # pyrefly: ignore[bad-argument-type]


def _dynamic_kernel(
    fn: Callable[..., torch.Tensor] = bf16_kv_prefill_attention,
    **settings: object,
) -> Kernel[torch.Tensor]:
    """``fn`` as a cute kernel with ``static_shapes=False``: the plan takes the query's length at launch."""
    return _kernel(fn, static_shapes=False, **settings)


def _plans(source: str) -> list[dict[str, object]]:
    return [
        plan for plan in wrapper_plans(source) if plan["kind"] == BF16_KV_ATTENTION_KIND
    ]


# (lq, kv_end, window, rows, columns): both layer kinds, ring lengths and windows that are and are not powers of two,
# a window of one, more queries than ring slots, a pool of eight rows, one column and five, and the model's prefill
# chunk over its sliding ring and its global history.
_VARIANTS = {
    "global": (256, 1000, 0, 1024, 2),
    "global_tiny": (8, 8, 0, 8, 1),
    "sliding": (256, 600, 256, 1024, 2),
    "sliding_ring_wraps": (384, 900, 128, 511, 5),
    "sliding_lq_gt_lk": (1024, 2000, 128, 511, 2),
    "sliding_window1": (256, 600, 1, 1024, 2),
    "model_sliding": (4096, 8192, 2048, 6143, 2),
    "model_global": (4096, 8192, 0, 16384, 2),
}


@pytest.mark.parametrize("shape", _VARIANTS.values(), ids=_VARIANTS.keys())
def test_source_kernel_takes_the_plan(shape: tuple[int, int, int, int, int]) -> None:
    lq, kv_end, window, rows, columns = shape
    with sm120_render_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(
            bf16_kv_attention_args(lq, kv_end, window, rows, columns=columns)
        )
        assert bound.config_spec.cute_bf16_kv_attention_available
        assert not bound.config_spec.cute_nvfp4_attention_available
        config = bound.config_spec.default_config()
        source = bound.to_code(config)
    knobs = {
        k: v for k, v in config.config.items() if k.startswith("cute_bf16_kv_attn_")
    }
    assert knobs == {
        "cute_bf16_kv_attn_bn": 32,
        "cute_bf16_kv_attn_rev": True,
        "cute_bf16_kv_attn_warps": 4,
        "cute_bf16_kv_attn_ctas": 3,
        "cute_bf16_kv_attn_tail": 16,
    }
    (plan,) = _plans(source)
    assert {k: plan[k] for k in ("window", "lk", "columns", "hkv", "lq")} == {
        "window": window,
        "lk": rows,
        "columns": columns,
        "hkv": 2,
        "lq": lq,
    }
    # the segment is a tensor argument of the launch, not constants of the plan
    assert "kv_end" not in plan and "attn_info_idx" in plan
    assert (plan["bn"], plan["rev"], plan["warps"], plan["ctas"], plan["tail"]) == (
        32,
        True,
        4,
        3,
        16,
    )
    # exp2 keeps results below the normal fp32 range unless Settings.fast_math says otherwise
    assert plan["fast_math"] is False
    # the launch passes the source's score scale, log2(e) included, as the scale argument
    assert "scale * 1.4426950408889634" in source


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "runtime_length"])
def test_both_spellings_take_the_plan(dynamic: bool) -> None:
    # The segmented source serves every row of seq_info (32 here, a program of 16 sequences); the earlier spelling,
    # the first row from query row 0, takes the plan too, as an unsegmented launch.
    args = bf16_kv_attention_args(
        256,
        1000,
        256,
        1024,
        segments=32,
        packing=[(0, 100, 0, 600), (100, 156, 1, 900)],
    )
    for fn, segmented in (
        (bf16_kv_prefill_attention, True),
        (bf16_kv_prefill_attention_one_segment, False),
    ):
        with sm120_render_target():
            kernel = (_dynamic_kernel if dynamic else _kernel)(
                fn, autotune_effort="none"
            )
            bound = kernel._bind_isolated(args)
            assert bound.config_spec.cute_bf16_kv_attention_available
            (plan,) = _plans(bound.to_code(bound.config_spec.default_config()))
        assert (plan["segments"], plan["segmented"]) == (32, segmented)
        assert plan["lq"] == (None if dynamic else 256)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "runtime_length"])
def test_sm89_takes_the_plan(dynamic: bool) -> None:
    args = bf16_kv_attention_args(256, 1000, 256, 1024, segments=4)
    with sm89_render_target():
        kernel = (_dynamic_kernel if dynamic else _kernel)(autotune_effort="none")
        bound = kernel._bind_isolated(args)
        assert bound.config_spec.cute_bf16_kv_attention_available
        (plan,) = _plans(bound.to_code(bound.config_spec.default_config()))
    assert (plan["kv_format"], plan["window"], plan["segments"]) == (
        KV_FORMAT_BF16,
        256,
        4,
    )
    assert plan["lq"] == (None if dynamic else 256)


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (9, 0)])
def test_other_capabilities_are_not_proved(capability: tuple[int, int]) -> None:
    args = bf16_kv_attention_args(256, 1000, 0, 1024)
    with cpu_render_target(
        RTX5090, capability=capability, smem_budget_bytes=SM12X_MAX_SMEM_PER_BLOCK
    ):
        bound = _kernel(autotune_effort="none")._bind_isolated(args)
        assert not bound.config_spec.cute_bf16_kv_attention_available


def _tensor_only(
    directory: Path, window: int, scale: float, **settings: object
) -> Kernel[torch.Tensor]:
    """The tensor-only form of the source (``bf16_kv_prefill_attention_module_source``): the window and the score
    scale written in as literals, as a cute kernel."""
    path = directory / f"bf16_kv_attention_w{window}.py"
    path.write_text(bf16_kv_prefill_attention_module_source(window, scale))
    return _kernel(load_generated_module(path).bf16_kv_prefill_attention, **settings)


@pytest.mark.parametrize("shape", [(256, 1000, 0, 1024), (384, 900, 128, 511)])
def test_tensor_only_form_takes_the_plan(
    tmp_path: Path, shape: tuple[int, int, int, int]
) -> None:
    # A caller that passes tensors only (a program export that compiles each call with its config) writes the window
    # and the score scale into the source: the plan takes the scale as a constant, and the launch has tensor
    # arguments only.
    lq, kv_end, window, rows = shape
    args = bf16_kv_attention_args(lq, kv_end, window, rows, scale=0.125)
    with sm120_render_target():
        bound = _tensor_only(
            tmp_path, window, 0.125, autotune_effort="none"
        )._bind_isolated(args[:4])
        assert bound.config_spec.cute_bf16_kv_attention_available
        source = bound.to_code(bound.config_spec.default_config())
    (plan,) = _plans(source)
    assert plan["scale"] == 0.125 * 1.4426950408889634
    assert "attn_scale_idx" not in plan and (plan["window"], plan["lk"]) == (
        window,
        rows,
    )
    launch = re.search(r"_launcher\((.*)\)", source)
    assert launch is not None and "block=" in launch.group(1)
    assert launch.group(1).split(", block=")[0].split(", ")[2:] == [
        "q4",
        "kf",
        "vf",
        "seq_info",
        "o4",
    ]
    # The plan holds only for the exact input metadata, so the launch bakes the tensor layouts into its schema (a
    # program export compiles such a static launch ahead of time).
    assert "_helion_cute_disable_bake_tensor_shapes" not in source


def _variant(
    tmp_path: Path,
    *replacements: tuple[str, str],
    fn: Callable[..., torch.Tensor] = bf16_kv_prefill_attention,
    **settings: object,
) -> Kernel[torch.Tensor]:
    """``fn`` (``bf16_kv_prefill_attention`` or its one-segment spelling) with its source edited, as a cute
    kernel."""
    source = inspect.getsource(fn)
    for old, new in replacements:
        assert old in source
        source = source.replace(old, new)
    path = tmp_path / "bf16_kv_attention_variant.py"
    path.write_text("import torch\n\nimport helion.language as hl\n\n\n" + source)
    return _kernel(getattr(load_generated_module(path), fn.__name__), **settings)


_SIGNATURE = (
    "    scale: float,\n) -> torch.Tensor:",
    "    scale: float,\n    limit: int,\n) -> torch.Tensor:",
)
# One single-op change of the source per case (each a different value the proof follows: the key bound, the query
# positions, the segment row and its slots, the pool addressing, the softmax base, the rescale, the masks, the keys,
# the grid and the head tile, and side effects the plan would drop).
_NOT_PROVED = {
    # the key bound read from an argument instead of the tile's end: the plan would drop it
    "mask_bound_argument": ((_SIGNATURE, ("(key[None, :] < end)", "(key[None, :] < limit)")), True),
    # the queries placed at the end of the keys, ignoring q_len: the plan reads q_len from seq_info
    "offset_ignores_q_len": ((("q_offset = kv_len - q_len", "q_offset = kv_len - lq"),), False),
    # the column and kv_end read from each other's slot
    "swapped_slots": ((("col = seq_info[seg, 2]\n        kv_len = seq_info[seg, 3]", "col = seq_info[seg, 3]\n        kv_len = seq_info[seg, 2]"),), False),
    # the first segment's length for every program's segment
    "first_segment_length": ((("q_len = seq_info[seg, 1]", "q_len = seq_info[0, 1]"),), False),
    # the segment's rows read from row 0 of the step, ignoring q_start
    "rows_ignore_q_start": ((("qrow = q_start + tile_m.index", "qrow = tile_m.index"),), False),
    # the first row of a segment read from the kv_end slot
    "q_start_slot": ((("q_start = seq_info[seg, 0]", "q_start = seq_info[seg, 3]"),), False),
    # the output store not masked to the segment's rows: it would write the rows of the next segment
    "unmasked_store": ((("(acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d),\n            extra_mask=live[None, :, None],", "(acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d),"),), False),
    # column-major pool addressing
    "column_major_rows": ((("row = slot * columns + col", "row = col * rows + slot"),), False),
    # a natural-exp softmax over the log2(e)-scaled scores is another function
    "exp_softmax": ((("torch.exp2(", "torch.exp("),), False),
    # the accumulator not rescaled by the running maximum's change
    "no_alpha_rescale": ((("acc=acc * alpha[:, None]", "acc=acc"),), False),
    # a strict causal mask
    "strict_causal_mask": ((("(key[None, :] <= qpos[:, None])", "(key[None, :] < qpos[:, None])"),), False),
    # the window's first key one position later
    "window_start": ((("tile_m.begin - window + 1", "tile_m.begin - window + 2"),), False),
    # the rows past the segment not masked: the plan gives them zeros
    "rows_past_the_segment": ((("& (key[None, :] < end) & live[:, None]", "& (key[None, :] < end)"),), False),
    # the root covers fewer query positions than the output has
    "root_grid": ((("[hkv, segments, lq], block_size=[1, 1, None]", "[hkv, segments, lq - 8], block_size=[1, 1, None]"),), False),
    # the root covers fewer segments than seq_info has
    "root_segments": ((("[hkv, segments, lq], block_size=[1, 1, None]", "[hkv, segments - 1, lq], block_size=[1, 1, None]"),), False),
    # two kv heads per program, of which the source reads only the first
    "head_tile": ((("block_size=[1, 1, None]", "block_size=[2, 1, None]"),), False),
    # two segments per program, of which the source reads only the first
    "segment_tile": ((("block_size=[1, 1, None]", "block_size=[1, 2, None]"),), False),
    # a non-finite score scale written into the source: the host call could not pass its value
    "non_finite_constant_scale": ((("(scale * 1.4426950408889634)", '(float("inf") * 1.4426950408889634)'),), False),
    # a side effect that no output depends on: the plan, which replaces the root, would drop it
    "device_print_in_loop": ((("            m_i = m_ij\n", '            hl.device_print("m", m_ij)\n            m_i = m_ij\n'),), False),
}  # fmt: skip


@pytest.mark.parametrize("variant", _NOT_PROVED.values(), ids=_NOT_PROVED.keys())
def test_other_kernels_are_not_proved(
    tmp_path: Path, variant: tuple[tuple[tuple[str, str], ...], bool]
) -> None:
    replacements, takes_limit = variant
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    with sm120_render_target():
        bound = _variant(tmp_path, *replacements)._bind_isolated(
            (*args, 512) if takes_limit else args
        )
        assert not bound.config_spec.cute_bf16_kv_attention_available


# The one-segment spelling's own cases: its first-row reads, its two-axis root grid and its head tile.
_NOT_PROVED_ONE_SEGMENT = {
    # the second segment's row: the one-segment launch serves the first
    "second_segment": ("q_len = seq_info[0, 1]", "q_len = seq_info[1, 1]"),
    # the root covers fewer query positions than the output has
    "root_grid": ("hl.tile([hkv, lq], block_size=[1, None])", "hl.tile([hkv, lq - 8], block_size=[1, None])"),
    # two kv heads per program, of which the source reads only the first
    "head_tile": ("block_size=[1, None]", "block_size=[2, None]"),
}  # fmt: skip


@pytest.mark.parametrize(
    "replacement", _NOT_PROVED_ONE_SEGMENT.values(), ids=_NOT_PROVED_ONE_SEGMENT.keys()
)
def test_other_one_segment_kernels_are_not_proved(
    tmp_path: Path, replacement: tuple[str, str]
) -> None:
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    with sm120_render_target():
        bound = _variant(
            tmp_path, fn=bf16_kv_prefill_attention_one_segment
        )._bind_isolated(args)
        assert bound.config_spec.cute_bf16_kv_attention_available
        bound = _variant(
            tmp_path, replacement, fn=bf16_kv_prefill_attention_one_segment
        )._bind_isolated(args)
        assert not bound.config_spec.cute_bf16_kv_attention_available


def _meta_args(hkv: int, rows: int = 8, columns: int = 2) -> tuple[object, ...]:
    """``bf16_kv_attention_args``' shapes and dtypes for ``hkv`` kv heads and a ``rows`` x ``columns`` pool, on the
    meta device."""
    meta = torch.device("meta")
    q = torch.empty(16 * hkv, 8, 128, dtype=torch.bfloat16, device=meta)
    k, v = (
        torch.empty(rows, columns, hkv, 128, dtype=torch.bfloat16, device=meta)
        for _ in range(2)
    )
    seq_info = torch.empty(2, 4, dtype=torch.int32, device=meta)
    return (q, k, v, seq_info, 0, 1.0 / 128**0.5)


def test_runtime_limits() -> None:
    # The runtime launches a one-dimensional grid of (U + 3 * min(tail, U)) * H_kv CTAs over U = Lq / warps + S - 1
    # position groups (Lq / warps for the one-segment spelling; CUDA caps grid X at 2^31 - 1; the matcher bounds it
    # for 4 warps and the largest tail, 64), and the source's int32 pool row slot * columns + col must not overflow.
    # _meta_args has Lq = 8 and S = 2: at most 12 CTAs per kv head (8 for the one-segment spelling).
    for fn, ctas in (
        (bf16_kv_prefill_attention, 12),
        (bf16_kv_prefill_attention_one_segment, 8),
    ):
        most_kv_heads = ((1 << 31) - 1) // ctas
        for meta_args, proved in (
            (_meta_args(most_kv_heads), True),
            (_meta_args(most_kv_heads + 1), False),
            (_meta_args(2, rows=(1 << 30) - 1), True),
            (_meta_args(2, rows=1 << 30), False),
        ):
            with sm120_render_target():
                bound = _kernel(fn, autotune_effort="none")._bind_isolated(meta_args)
                assert bound.config_spec.cute_bf16_kv_attention_available is proved


def test_output_sharing_an_input_storage_is_not_proved(tmp_path: Path) -> None:
    # The runtime's warps store their output rows while other warps still read the inputs: an output in the
    # storage of an input (here the first 32 x 8 x 128 elements of the V pool) is not proved.  The source's fresh
    # ``torch.empty_like(q)`` is.
    args = bf16_kv_attention_args(8, 71, 0, 8192)
    for kernel, proved in (
        (_kernel(autotune_effort="none"), True),
        (
            _variant(
                tmp_path,
                (
                    "out = torch.zeros_like(q)",
                    "out = v_cache.view(-1)[: hq * lq * d].view(hq, lq, d)",
                ),
            ),
            False,
        ),
    ):
        with sm120_render_target():
            bound = kernel._bind_isolated(args)
            assert bound.config_spec.cute_bf16_kv_attention_available is proved


@pytest.mark.parametrize(
    "shape",
    [(256, 1000, 0, 1024), (384, 900, 128, 511), (4096, 8192, 2048, 6143)],
    ids=["global", "sliding_ring_wraps", "model_sliding"],
)
def test_runtime_length_takes_the_plan(shape: tuple[int, int, int, int]) -> None:
    # With static_shapes=False the source's hl.specialize calls key every size but the query's length and every
    # stride the launch bakes in: the plan takes the length at launch (no lq constant), and the host call passes it
    # with the query's and the output's head and row strides.
    lq, kv_end, window, rows = shape
    with sm120_render_target():
        bound = _dynamic_kernel(autotune_effort="none")._bind_isolated(
            bf16_kv_attention_args(lq, kv_end, window, rows)
        )
        assert bound.config_spec.cute_bf16_kv_attention_available
        source = bound.to_code(bound.config_spec.default_config())
    (plan,) = _plans(source)
    assert plan["lq"] is None
    assert (plan["window"], plan["lk"], plan["columns"], plan["hkv"]) == (
        window,
        rows,
        2,
        2,
    )
    q, out = plan["attn_q_idx"], plan["attn_out_idx"]
    body: list[str] = []
    bf16_kv_attention_host_call(body, plan)
    expected = [
        f"cutlass.Int32(arg{q}_shape2)",
        f"cutlass.Int64(arg{q}_stride1)",
        f"cutlass.Int64(arg{q}_stride2)",
        f"cutlass.Int64(arg{out}_stride1)",
        f"cutlass.Int64(arg{out}_stride2)",
        "stream",
    ]
    assert body[-1].endswith(", ".join(expected) + ")")


def test_runtime_length_renders_without_dispatch_guards() -> None:
    # A program export binds the kernel and renders its runtime-length launch without the binding's dispatch guards
    # (checking each call's sizes and strides itself): the plan's layouts are the source's specializations, which
    # hold without them.  An input whose strides the rendering declares symbolic is refused: the launch bakes them.
    args = bf16_kv_attention_args(300, 5000, 2048, 6143)
    with sm120_render_target():
        bound = _dynamic_kernel(config=_config())._bind_isolated(args)
        with bound.env.without_dispatch_guards():
            (plan,) = _plans(bound.to_code(_config()))
        assert plan["lq"] is None
        for index in (0, 1):  # the query, the K pool
            bound = _dynamic_kernel(config=_config())._bind_isolated(args)
            source = bound.env.input_sources[bound.fake_args[index]]
            with (
                bound.env.without_dispatch_guards(symbolic_strides=[source]),
                pytest.raises(helion.exc.BackendUnsupported),
            ):
                bound.to_code(_config())


# A specialization the source makes, removed (each case keys one more thing the runtime-length launch bakes in): the
# plan is not taken with static_shapes=False and still is with static_shapes=True, where every size is a constant.
_NOT_KEYED = {
    # the pool's strides: the launch addresses rows by a constant row pitch
    "pool_strides": ("    hl.specialize(k_cache.stride())\n", ""),
    # the query's head dim stride: the launch reads rows of 128 contiguous elements
    "query_head_dim_stride": ("    hl.specialize(q.stride(2))\n", ""),
    # the q heads: the proof's root grid follows them
    "q_heads": ("    hq = hl.specialize(hq)\n", ""),
}  # fmt: skip


@pytest.mark.parametrize("replacement", _NOT_KEYED.values(), ids=_NOT_KEYED.keys())
def test_runtime_length_needs_the_source_specializations(
    tmp_path: Path, replacement: tuple[str, str]
) -> None:
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    for static_shapes in (False, True):
        with sm120_render_target():
            bound = _variant(
                tmp_path, replacement, static_shapes=static_shapes
            )._bind_isolated(args)
            assert bound.config_spec.cute_bf16_kv_attention_available is static_shapes


def test_runtime_length_serves_a_fixed_length() -> None:
    # A length the binding fixes (size 1 binds as a constant) also takes the runtime-length launch: it need not be a
    # multiple of 8.
    with sm120_render_target():
        bound = _dynamic_kernel(autotune_effort="none")._bind_isolated(
            bf16_kv_attention_args(1, 4097, 2048, 6143)
        )
        assert bound.config_spec.cute_bf16_kv_attention_available
        (plan,) = _plans(bound.to_code(bound.config_spec.default_config()))
    assert plan["lq"] is None


def test_runtime_length_needs_the_heads_where_it_addresses_them(tmp_path: Path) -> None:
    # The launch addresses q head 16 * kvh + g at the view's q-head stride: a source whose [H_kv, 16, Lq, D] view
    # of the query interleaves the kv heads (kv-head stride = the q-head stride / H_kv) is not proved.
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    with sm120_render_target():
        bound = _variant(
            tmp_path,
            (
                "q4 = q.view(hkv, groups, lq, d)",
                "q4 = q.view(groups, hkv, lq, d).transpose(0, 1)",
            ),
            static_shapes=False,
        )._bind_isolated(args)
        assert not bound.config_spec.cute_bf16_kv_attention_available


def test_runtime_length_needs_a_fresh_output(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A caller's [H_kv, 16, Lq, D] output tensor could come with other strides at another length, which no key
    # fixes: the runtime-length launch takes only the source's fresh output.  The dynamic variant keys the output's
    # other dims and gives it the query's length, so the freshness check is what refuses it.  With
    # static_shapes=True the binding keys the output's exact layout, and the plan takes such an output.
    caplog.set_level(logging.DEBUG, logger="helion._compiler.cute.bf16_kv_attention")
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    out = torch.empty(2, 16, 256, 128, dtype=torch.bfloat16)
    argument_output = (
        (
            "    scale: float,\n) -> torch.Tensor:",
            "    scale: float,\n    o: torch.Tensor,\n) -> torch.Tensor:",
        ),
        ("out = torch.zeros_like(q)", "out = o"),
        ("o4 = out.view(hkv, groups, lq, d)", "o4 = o"),
    )
    keyed = (
        "    hq, lq, d = q.size()\n",
        (
            "    hq, lq, d = q.size()\n"
            "    hl.specialize(o.size(0))\n"
            "    hl.specialize(o.size(1))\n"
            "    hl.specialize(o.size(3))\n"
            "    torch._check(o.size(2) == lq)\n"
        ),
    )
    with sm120_render_target():
        bound = _variant(
            tmp_path, *argument_output, keyed, static_shapes=False
        )._bind_isolated((*args, out))
        assert not bound.config_spec.cute_bf16_kv_attention_available
        assert "a runtime-length launch needs a fresh output" in caplog.text
        bound = _variant(tmp_path, *argument_output)._bind_isolated((*args, out))
        assert bound.config_spec.cute_bf16_kv_attention_available


def test_runtime_length_falls_back_for_a_fixed_length(tmp_path: Path) -> None:
    # A fixed length falls back to the static plan with int64 indexing, including when automatic indexing
    # selects it for a wide pool. The static plan works even when an AOT cache releases per-call facts.
    small = bf16_kv_attention_args(256, 1000, 256, 1024)
    for index_dtype, args, lq in (
        (torch.int32, small, None),
        (torch.int64, small, 256),
        (None, _meta_args(2, rows=1 << 22), 8),
    ):
        with sm120_render_target():
            bound = _variant(
                tmp_path,
                (
                    "    hq, lq, d = q.size()\n",
                    "    hq, lq, d = q.size()\n    lq = hl.specialize(lq)\n",
                ),
                static_shapes=False,
                index_dtype=index_dtype,
            )._bind_isolated(args)
            assert bound.config_spec.cute_bf16_kv_attention_available
            with bound.env.without_per_call_facts():
                (plan,) = _plans(bound.to_code(bound.config_spec.default_config()))
        assert plan["lq"] == lq


def test_runtime_length_rejects_forced_int64_indexing() -> None:
    # Forced int64, unlike automatic indexing, does not key the query's width.
    args = bf16_kv_attention_args(256, 1000, 256, 1024)
    for index_dtype, proved in ((torch.int32, True), (torch.int64, False)):
        with sm120_render_target():
            bound = _dynamic_kernel(index_dtype=index_dtype)._bind_isolated(args)
            assert bound.config_spec.cute_bf16_kv_attention_available is proved


def test_runtime_length_compiles_for_sm120a() -> None:
    # The runtime-length launch reads the query and writes the output in 16-bit units, rows at or past the length
    # masked, and stages K and V through shared memory as the static launch does.
    module = compile_sm120_offline(
        _dynamic_kernel(config=_config()), bf16_kv_attention_args(300, 5000, 2048, 6143)
    )
    (plan,) = _plans(module.source)
    assert plan["lq"] is None
    assert ".target sm_120a" in module.ptx
    assert {
        "ld.global.nc.u16",
        "st.global.b16",
        "cp.async.cg.shared.global",
    } <= module.instructions("")
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }


# Compiled kernels of the GPU tests, (lq, kv_end, window, rows, BN, newest keys first, warps, fast_math): every key
# block, both sweep directions and warp counts, both layer kinds (a ring that wraps, a pool of eight rows),
# Settings.fast_math, and the model's prefill chunk over its sliding ring.
_COMPILED = {
    "global_bn48_forward": (256, 1000, 0, 1024, 48, False, 4, False),
    "global_bn16_newest_first": (256, 256, 0, 1024, 16, True, 4, False),
    "global_tiny": (8, 8, 0, 8, 32, False, 4, False),
    "sliding_ring_wraps_bn48": (384, 900, 128, 511, 48, True, 4, False),
    "sliding_bn32_warps8": (128, 128, 64, 191, 32, False, 8, False),
    "sliding_fast_math": (256, 600, 256, 1024, 32, True, 4, True),
    "model_sliding": (4096, 8192, 2048, 6143, 32, True, 4, False),
}


@pytest.mark.parametrize("compiled", _COMPILED.values(), ids=_COMPILED.keys())
def test_plan_compiles_for_sm120a(compiled: tuple[object, ...]) -> None:
    # Each kernel the GPU tests run, compiled offline for sm_120a as its launch on an RTX 5090 compiles it: the
    # runtime's bf16 MMAs over the pool's rows, and exp2 flushing subnormals under fast_math only.
    lq, kv_end, window, rows, bn, rev, warps, fast_math = compiled
    kernel = _kernel(config=_config(bn, rev, warps), fast_math=fast_math)
    module = compile_sm120_offline(
        kernel, bf16_kv_attention_args(lq, kv_end, window, rows)
    )
    (plan,) = _plans(module.source)
    assert (plan["bn"], plan["rev"], plan["warps"], plan["window"]) == (
        bn,
        rev,
        warps,
        window,
    )
    assert ".target sm_120a" in module.ptx
    # the most CTAs per SM the warps and shared memory allow, declared to ptxas when more than one; the default tail
    # split with 4 warps
    assert plan["tail"] == (16 if warps == 4 else 0)
    assert plan["ctas"] == _most_ctas(bn, warps, plan["tail"])
    assert (f".minnctapersm {plan['ctas']}" in module.ptx) == (plan["ctas"] > 1)
    # K and V blocks staged through shared memory: cp.async copies, ldmatrix (K) and ldmatrix.trans (V) reads
    assert {
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
    } <= module.instructions("")
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }
    assert ("ex2.approx.ftz.f32" in module.instructions("ex2")) == fast_math


def test_tensor_only_form_compiles_for_sm120a(tmp_path: Path) -> None:
    # The host call passes the constant score scale's value; the launch compiles for sm_120a as the argument form's.
    kernel = _tensor_only(tmp_path, 128, 0.125, config=_config())
    module = compile_sm120_offline(
        kernel, bf16_kv_attention_args(384, 900, 128, 511, scale=0.125)[:4]
    )
    (plan,) = _plans(module.source)
    assert plan["scale"] == 0.125 * 1.4426950408889634
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }


def test_config_normalization() -> None:
    config: dict[str, object] = {"cute_bf16_kv_attn_bn": 32}
    normalize_bf16_kv_attention_config(config, available=True, fix_invalid=False)
    assert config == {
        "cute_bf16_kv_attn_bn": 32,
        "cute_bf16_kv_attn_rev": True,
        "cute_bf16_kv_attn_warps": 4,
        "cute_bf16_kv_attn_ctas": 3,
        "cute_bf16_kv_attn_tail": 16,
    }
    # the tail split needs 4 warps per CTA (one per part of a position's keys): a config of 8 warps that omits the
    # tail gets none; one that sets it is refused, or fixed
    split8: dict[str, object] = {
        "cute_bf16_kv_attn_warps": 8,
        "cute_bf16_kv_attn_ctas": 1,
        "cute_bf16_kv_attn_tail": 16,
    }
    with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_tail"):
        normalize_bf16_kv_attention_config(
            dict(split8), available=True, fix_invalid=False
        )
    normalize_bf16_kv_attention_config(split8, available=True, fix_invalid=True)
    assert split8["cute_bf16_kv_attn_tail"] == 0
    # with the tail split's 32 KiB, 16 keys per block still fit three CTAs per SM
    small: dict[str, object] = {"cute_bf16_kv_attn_bn": 16}
    normalize_bf16_kv_attention_config(small, available=True, fix_invalid=False)
    assert (small["cute_bf16_kv_attn_ctas"], small["cute_bf16_kv_attn_tail"]) == (3, 16)
    # 8 warps per CTA declare one CTA per SM: three would cap the registers far below the runtime's needs. A config
    # of 8 warps that omits the CTAs and the tail gets the most CTAs the warps allow and no tail; one that sets three
    # CTAs is refused, or fixed
    wide: dict[str, object] = {"cute_bf16_kv_attn_warps": 8}
    normalize_bf16_kv_attention_config(wide, available=True, fix_invalid=False)
    assert (wide["cute_bf16_kv_attn_ctas"], wide["cute_bf16_kv_attn_tail"]) == (1, 0)
    wide3: dict[str, object] = {
        "cute_bf16_kv_attn_warps": 8,
        "cute_bf16_kv_attn_ctas": 3,
        "cute_bf16_kv_attn_tail": 0,
    }
    with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_ctas"):
        normalize_bf16_kv_attention_config(
            dict(wide3), available=True, fix_invalid=False
        )
    normalize_bf16_kv_attention_config(wide3, available=True, fix_invalid=True)
    assert wide3["cute_bf16_kv_attn_ctas"] == 1
    # 48 keys per block stage 48 KiB per CTA: two CTAs fit in an SM's shared memory, three do not
    deep: dict[str, object] = {"cute_bf16_kv_attn_bn": 48, "cute_bf16_kv_attn_ctas": 3}
    with pytest.raises(helion.exc.InvalidConfig, match="KiB of shared memory"):
        normalize_bf16_kv_attention_config(
            dict(deep), available=True, fix_invalid=False
        )
    normalize_bf16_kv_attention_config(deep, available=True, fix_invalid=True)
    assert deep["cute_bf16_kv_attn_ctas"] == 2
    with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_warps"):
        normalize_bf16_kv_attention_config(
            {"cute_bf16_kv_attn_warps": 2}, available=True, fix_invalid=False
        )
    fixed: dict[str, object] = {"cute_bf16_kv_attn_rev": 1}
    normalize_bf16_kv_attention_config(fixed, available=True, fix_invalid=True)
    assert fixed["cute_bf16_kv_attn_rev"] is True
    with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_bn"):
        normalize_bf16_kv_attention_config(
            {"cute_bf16_kv_attn_bn": 32}, available=False, fix_invalid=False
        )
    # 64 keys per block would stage 64 KiB per CTA: the DSL's CUDA 12 assembler allows 48 KiB of static shared memory
    with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_bn"):
        normalize_bf16_kv_attention_config(
            {"cute_bf16_kv_attn_bn": 64}, available=True, fix_invalid=False
        )
    dropped: dict[str, object] = {"cute_bf16_kv_attn_bn": 32, "num_warps": 4}
    normalize_bf16_kv_attention_config(dropped, available=False, fix_invalid=True)
    assert dropped == {"num_warps": 4}


def test_normalized_configs_keep_their_knobs() -> None:
    # ConfigSpec.normalize drops the cute_bf16_kv_attn_* knobs a config did not set, also those it filled with a value
    # other than the default (8 warps: 1 CTA per SM and no tail split): the plan fills them as normalization does, so
    # the config means the same kernel before and after, and normalizing it again changes nothing.
    with sm120_render_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(
            bf16_kv_attention_args(256, 1000, 256, 1024)
        )
        config = helion.Config(block_sizes=[64, 8], cute_bf16_kv_attn_warps=8)
        bound.config_spec.normalize(config, _fix_invalid=False)
        assert bf16_kv_attention_knobs(config)["cute_bf16_kv_attn_ctas"] == 1
        again = helion.Config(**config.config)
        bound.config_spec.normalize(again, _fix_invalid=False)
        assert again.config == config.config
        assert bf16_kv_attention_knobs(config)["cute_bf16_kv_attn_tail"] == 0
        (plan,) = _plans(bound.to_code(config))
        assert (plan["warps"], plan["ctas"], plan["tail"]) == (8, 1, 0)
        with pytest.raises(helion.exc.InvalidConfig, match="cute_bf16_kv_attn_ctas"):
            bound.config_spec.normalize(
                helion.Config(
                    block_sizes=[64, 8],
                    cute_bf16_kv_attn_warps=8,
                    cute_bf16_kv_attn_ctas=3,
                ),
                _fix_invalid=False,
            )


def test_displaced_lowering_knobs_collapse() -> None:
    # The plan replaces the whole root, so only the cute_bf16_kv_attn_* knobs and the compile options change its
    # kernel: the displaced lowering's choices collapse to their defaults, and random configs render exactly one
    # source per kernel.
    random.seed(0)
    with sm120_render_target():
        bound = _kernel(autotune_effort="none")._bind_isolated(
            bf16_kv_attention_args(256, 1000, 256, 1024)
        )
        generation = ConfigGeneration(bound.config_spec)
        default = bound.config_spec.default_config().config
        sources: dict[str, tuple[object, ...]] = {}
        for _ in range(12):
            config = generation.random_config().config
            for key, value in config.items():
                if key not in (*_KNOBS, "cute_compiler_pipeline"):
                    assert value == default.get(key, value), key
            kernel = tuple(
                config.get(key) for key in (*_KNOBS, "cute_compiler_pipeline")
            )
            source = bound.to_code(helion.Config(**config))
            assert sources.setdefault(source, kernel) == kernel
    assert len(set(sources.values())) == len(sources)


def _poisoned_pool(args: list[object]) -> None:
    """Move the K / V pools of ``args`` to the start of buffers whose elements past each tensor's end, and every pool
    row that holds no key of a segment's sequence (the other columns, and the rows no key was written to), are
    NaN."""
    _, k, _, seq_info, window, _ = args
    assert isinstance(k, torch.Tensor) and isinstance(seq_info, torch.Tensor)
    segments = [
        (col, kv_end) for _, q_len, col, kv_end in seq_info.tolist() if q_len > 0
    ] or [(int(seq_info[0, 2]), int(seq_info[0, 3]))]
    for index in (1, 2):
        tensor = args[index]
        assert isinstance(tensor, torch.Tensor)
        buffer = torch.full(
            (tensor.numel() + 64 * 128,),
            float("nan"),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        view = buffer[: tensor.numel()].view(tensor.shape)
        for col, kv_end in segments:
            live = bf16_kv_live_rows(kv_end, cast("int", window), k.shape[0]).to(
                k.device
            )
            view[live, col] = tensor[live, col]
        args[index] = view


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).norm() / ref.norm()).item()


def _config(
    bn: int = 32,
    rev: bool = True,
    warps: int = 4,
    ctas: int | None = None,
    tail: int | None = None,
) -> helion.Config:
    # the default tail split with 4 warps (it needs 4), none with 8
    tail = tail if tail is not None else (16 if warps == 4 else 0)
    return helion.Config(
        block_sizes=[64, 8],
        cute_bf16_kv_attn_bn=bn,
        cute_bf16_kv_attn_rev=rev,
        cute_bf16_kv_attn_warps=warps,
        # the most CTAs per SM the warps and the shared memory allow
        cute_bf16_kv_attn_ctas=ctas
        if ctas is not None
        else _most_ctas(bn, warps, tail),
        cute_bf16_kv_attn_tail=tail,
    )


def _most_ctas(bn: int, warps: int, tail: int) -> int:
    """The most CTAs per SM a launch may declare: 12 warps, 96 KiB of shared memory (``bn`` KiB of tiles per CTA,
    32 KiB with the tail split's slots)."""
    most = min(12 // warps, 96 // max(bn, 32 if tail else 0))
    return max(c for c in (3, 2, 1) if c <= most)


# (shape, BN, newest keys first, warps, fast_math, col, q_len): a case of ``_check_reference``
_Case = tuple[tuple[int, int, int, int], int, bool, int, bool, int, int | None]


@pytest.mark.cuda
@skipIfFn(not_sm89_sm100_or_sm120, reason="needs SM120, SM100 or SM89 hardware")
@onlyBackends(["cute"])
class TestBf16KvAttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        # On an SM100 GPU (CI's B200) the kernels bind as for SM120, so the plan is taken, and the runtime compiles for
        # the device: it has no SM120-only instruction (``test_plan_compiles_for_sm120a`` covers the sm_120a build).
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def _args(
        self,
        shape: tuple[int, int, int, int],
        col: int = 0,
        q_len: int | None = None,
        poison: bool = True,
    ) -> list[object]:
        """The arguments of ``shape = (lq, kv_end, window, rows)``, their pools poisoned (``_poisoned_pool``)."""
        lq, kv_end, window, rows = shape
        args = list(
            bf16_kv_attention_args(
                lq,
                kv_end,
                window,
                rows,
                col=col,
                q_len=q_len,
                device=DEVICE,
                seed=lq + kv_end + col,
            )
        )
        if poison:
            _poisoned_pool(args)
        return args

    def _run(
        self,
        args: list[object],
        bn: int,
        rev: bool,
        warps: int,
        fast_math: bool = False,
        tail: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = _config(bn, rev, warps, tail=tail)
        bound = _kernel(config=config, fast_math=fast_math).bind(tuple(args))
        assert BF16_KV_ATTENTION_KIND in bound.to_code(config)
        out = bound(*args)
        return out, bf16_kv_attention_reference(*args)

    def _check_reference(self, cases: list[_Case]) -> None:
        for shape, bn, rev, warps, fast_math, col, q_len in cases:
            args = self._args(shape, col, q_len)
            out, ref = self._run(args, bn, rev, warps, fast_math)
            what = (shape, bn, rev, col, q_len)
            self.assertTrue(out.isfinite().all(), what)
            self.assertLess(_relative_error(out, ref), 5e-3, what)
            # the rows past the segment are zeros
            self.assertTrue((out[:, shape[0] if q_len is None else q_len :] == 0).all())

    # (shape, BN, newest keys first, warps, fast_math, col, q_len) cases, in two tests (one CuTe-DSL compile per
    # case).
    def test_matches_reference_tiles(self) -> None:
        # every BN (48 and 16 in both sweep directions, with the next test; 32 forward and newest-first), warps 8,
        # the ring wrap, the second column, kv_end not a multiple of the key block (the forward sweep's last
        # block past the query: global, BN 48), and a chunk of 8 rows, whose two position groups both run as
        # tail-split CTAs
        self._check_reference(
            [
                ((256, 1000, 0, 1024), 48, False, 4, False, 1, None),
                ((8, 8, 0, 8), 32, False, 4, False, 0, None),
                ((256, 256, 0, 1024), 16, True, 4, False, 0, None),
                ((384, 900, 128, 511), 48, True, 4, False, 1, None),
                ((128, 128, 64, 191), 32, False, 8, False, 0, None),
                ((256, 600, 256, 1024), 48, True, 8, False, 1, None),
            ]
        )

    def test_matches_reference_positions(self) -> None:
        # a full ring, a window of one, segments shorter than the chunk (global and sliding: their padding rows give
        # zeros, also in a CTA that holds rows on both sides of q_len), and the flushing exp2 of Settings.fast_math
        self._check_reference(
            [
                ((256, 1024, 256, 1024), 32, True, 4, False, 0, None),
                ((256, 600, 1, 1024), 16, False, 4, False, 1, None),
                ((256, 1000, 0, 1024), 32, False, 4, False, 1, 200),
                ((256, 900, 128, 511), 48, True, 4, False, 0, 77),
                ((256, 600, 256, 1024), 32, True, 4, True, 1, None),
                # a CTA partly past the segment, whose sweep has unmasked middle blocks for its other rows: its rows
                # past q_len stay zeros
                ((128, 256, 0, 256), 32, True, 4, False, 0, 65),
                ((256, 1000, 0, 1024), 32, False, 4, False, 1, 201),
                ((256, 900, 128, 511), 16, True, 4, False, 0, 78),
            ]
        )

    def test_model_prefill_chunks(self) -> None:
        # The model's prefill: chunks of 4096 query rows (32 q / 2 kv heads, D 128, one sequence beside the scratch
        # column) over a sliding layer's 6143-slot ring (window 2048) and a global layer's flat history of 16384, at
        # three chunk starts each; one compiled kernel per layer kind.
        for window, rows in ((2048, 6143), (0, 16384)):
            kernel = _kernel(config=_config())
            for start in (0, 4096, 12288):
                args = self._args((4096, start + 4096, window, rows), col=start % 2)
                out = kernel(*args)
                ref = bf16_kv_attention_reference(*args)
                self.assertTrue(out.isfinite().all(), (window, start))
                self.assertLess(_relative_error(out, ref), 5e-3, (window, start))

    def test_one_compiled_kernel_serves_every_position(self) -> None:
        # A chunked prefill calls one compiled kernel per layer kind at every chunk: only seq_info changes (the
        # position, the column and the segment's length).
        config = _config()
        kernel = _kernel(config=config)
        for window, rows, steps in (
            (0, 1024, ((256, 0, 256), (600, 1, 256), (1000, 0, 100), (1024, 1, 256))),
            (128, 511, ((256, 1, 256), (300, 0, 256), (700, 1, 200), (1501, 0, 256))),
        ):
            args = bf16_kv_attention_args(256, 256, window, rows, device=DEVICE)
            seq_info = args[3]
            assert isinstance(seq_info, torch.Tensor)
            bound = kernel.bind(args)
            compiled = bound.compile_config(config)
            for kv_end, col, q_len in steps:
                seq_info[0] = torch.tensor([0, q_len, col, kv_end])
                self.assertIs(kernel.bind(args), bound)
                out = compiled(*args)
                ref = bf16_kv_attention_reference(*args)
                self.assertLess(_relative_error(out, ref), 5e-3, (window, kv_end))
                self.assertTrue((out[:, q_len:] == 0).all())

    def test_queries_that_see_no_key_give_zeros(self) -> None:
        # (shape, query rows that see no key): a sliding layer with more queries than ring slots (the first rows
        # are older than the oldest key the ring holds), and queries before position 0 (kv_end < lq).
        for shape, empty in (((1024, 2000, 128, 511), 513), ((256, 100, 0, 1024), 156)):
            for bn, rev, warps in ((48, True, 4), (16, False, 8)):
                args = self._args(shape, col=1, q_len=shape[0])
                out, ref = self._run(args, bn, rev, warps)
                self.assertTrue(out.isfinite().all())
                self.assertTrue((out[:, :empty] == 0).all())
                self.assertLess(_relative_error(out, ref), 5e-3)

    def test_overflowing_scores(self) -> None:
        # Keys 0-63 hold -3e38: with q = 1 their scores overflow to -inf, so the forward sweep's first blocks hold
        # -inf scores only (the source's safe max keeps them at p = 0).
        shape = (64, 128, 0, 128)
        # the oldest keys, then every key (the output is zeros)
        for overflowing in (64, 128):
            args = self._args(shape)
            q, k = args[:2]
            assert isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
            q.fill_(1.0)
            k[:overflowing, 0] = -3e38
            # whole CTAs (no tail split) and, with the default split, tail-split ones (all 16 groups of this chunk)
            for bn, rev, tail in ((16, False, 0), (48, True, 0), (16, False, None)):
                out, ref = self._run(list(args), bn, rev, 4, tail=tail)
                self.assertTrue(out.isfinite().all(), (overflowing, bn, rev, tail))
                if overflowing == shape[1]:
                    self.assertTrue((out == 0).all())
                else:
                    self.assertLess(_relative_error(out, ref), 5e-3)

    def test_clamped_keys_add_nothing(self) -> None:
        # A whole CTA stages the union of its warps' key ranges (rows 4-7 of this chunk share key 127, which only row
        # 7 sees) and zero-fills the keys outside it (key 0's block, newest-first, reaches below every row's range);
        # each warp zeroes the V halves of the staged keys outside its own range, so an inf in such a key's V adds no
        # 0 * inf = NaN. A tail-split CTA's warps stage and keep only their own part's keys. Either way each row sums
        # exactly its visible keys, so the rows that see the key give inf in that dim, the others 1 (V is 1
        # elsewhere, the scores 0). The fp32 reference, like the source (whose PV dot spans its query tile's keys),
        # multiplies the keys a row does not see by p = 0, so it gives NaN in that dim for the rows that do not see
        # the key: the plan differs from it there, and only there.
        shape = (8, 128, 0, 128)
        # (inf key, bn, rev, tail, the rows that see it): key 0 is every row's oldest key, key 127 only row 7's
        # newest; whole CTAs (tail 0) and tail-split ones (the default: both groups of this chunk)
        for key, bn, rev, tail, rows in (
            (0, 32, True, 0, range(8)),
            (127, 48, False, 0, range(7, 8)),
            (0, 32, True, None, range(8)),
            (127, 32, False, None, range(7, 8)),
        ):
            args = self._args(shape)
            q, k, v = args[:3]
            assert isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
            assert isinstance(v, torch.Tensor)
            q.zero_()
            k.zero_()
            v.fill_(1.0)
            v[key, 0, 0, 0] = float("inf")  # column 0, kv head 0, dim 0
            out, ref = self._run(list(args), bn, rev, 4, tail=tail)
            expected = torch.ones_like(out)
            expected[:16, list(rows), 0] = float("inf")
            self.assertTrue(torch.equal(out, expected), (key, bn, rev, tail))
            hidden = [r for r in range(8) if r not in rows]
            self.assertTrue(ref[:16, list(rows), 0].isinf().all())
            self.assertTrue(ref[:16, hidden, 0].isnan().all())
            self.assertLess((ref[:, :, 1:] - 1).abs().max().item(), 1e-6)

    def test_register_cap_changes_nothing(self) -> None:
        # Declaring 3, 2 or 1 CTAs per SM only caps the registers ptxas may use: the outputs are bit-identical.
        for shape in ((256, 1000, 0, 1024), (384, 900, 128, 511)):
            args = self._args(shape, col=1)
            outs = []
            for ctas in (3, 2, 1):
                config = _config(16, True, 4, ctas)
                bound = _kernel(config=config).bind(tuple(args))
                assert f"'ctas': {ctas}" in bound.to_code(config)
                outs.append(bound(*args))
            self.assertTrue(torch.equal(outs[0], outs[1]), shape)
            self.assertTrue(torch.equal(outs[0], outs[2]), shape)

    def test_tail_split_matches_whole_sweeps(self) -> None:
        # The last position groups of each kv head run as one-position CTAs whose 4 warps sweep a part of the keys
        # each and merge their softmax states: each such row is the same softmax summed in another order (its own
        # rounding, within the reference's tolerance), and every other row is the whole sweeps' row bit for bit.
        # Every row of the model's sliding chunk sees a full window (all CTAs alike); the global layer's tail rows see
        # kv_end - lq + 1 or more keys; with 32 groups, half of the 256-row chunk is tail-split.
        for shape in ((4096, 8192, 2048, 6143), (256, 1000, 0, 1024)):
            args = self._args(shape, col=1)
            for tail, rev in ((16, True), (32, False)):
                whole, ref = self._run(args, 32, rev, 4, tail=0)
                split, _ = self._run(args, 32, rev, 4, tail=tail)
                what = (shape, tail, rev)
                rows = 4 * tail
                self.assertTrue(split.isfinite().all(), what)
                self.assertLess(
                    _relative_error(split[:, :rows], ref[:, :rows]), 5e-3, what
                )
                self.assertTrue(torch.equal(split[:, rows:], whole[:, rows:]), what)

    def test_negative_views_are_refused(self) -> None:
        # The runtime takes every tensor by data pointer, and the binding key does not tell a lazily negated view
        # from its storage: the launcher refuses one on every launch, also after plain calls built the fast
        # relaunch.
        args = list(bf16_kv_attention_args(256, 600, 256, 1024, device=DEVICE))
        kernel = _kernel(config=_config())
        kernel(*args)
        kernel(*args)
        for index in (0, 1):  # q, the K pool
            negated = list(args)
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            negated[index] = torch._neg_view(tensor)
            with self.assertRaisesRegex(helion.exc.BackendUnsupported, "negative view"):
                kernel(*negated)

    def test_under_aligned_operands_are_staged(self) -> None:
        shape = (256, 600, 256, 1024)
        args = self._args(shape, col=1)
        # q and the K / V pools (staged) start 8 bytes past a 16-byte boundary
        for index in (0, 1, 2):
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            buffer = torch.empty(
                tensor.numel() + 4, dtype=tensor.dtype, device=tensor.device
            )
            view = buffer[4:].view(tensor.shape).copy_(tensor)
            assert view.data_ptr() % 16 == 8
            args[index] = view
        out, ref = self._run(args, 32, True, 4)
        self.assertTrue(out.isfinite().all())
        self.assertLess(_relative_error(out, ref), 5e-3)

    def test_tensor_only_form_matches_the_argument_form(self) -> None:
        # The tensor-only form (the window and the score scale written into the source) computes what the source
        # does with them as arguments, bit for bit: the launch passes the same fp32 scale.
        scale = 43.7840518911 / 128
        with tempfile.TemporaryDirectory() as directory:
            for shape in ((256, 1000, 0, 1024), (384, 900, 128, 511)):
                args = list(
                    bf16_kv_attention_args(*shape, col=1, scale=scale, device=DEVICE)
                )
                _poisoned_pool(args)
                out = _kernel(config=_config())(*args)
                tensor_only = _tensor_only(
                    Path(directory), shape[2], scale, config=_config()
                )
                self.assertTrue(torch.equal(tensor_only(*args[:4]), out), shape)
                self.assertLess(
                    _relative_error(out, bf16_kv_attention_reference(*args)), 5e-3
                )

    def test_runtime_length_matches_reference(self) -> None:
        # One kernel per layer kind with static_shapes=False serves every query length: lengths that are not
        # multiples of the 4-row position groups (the last group's rows at or past the length are neither read nor
        # written), segments shorter than the chunk (their padding rows give zeros), the model's sliding ring and
        # global history, a small ring that wraps, and both columns.
        for window, rows, cases in (
            (2048, 6143, ((1, 4100, None, 0), (5, 4100, None, 0), (37, 6000, None, 1), (1023, 9000, None, 0),
                          (4096, 12288, 4000, 1))),
            (0, 16384, ((1, 1, None, 0), (5, 5, None, 1), (100, 900, 77, 0), (256, 256, None, 1),
                        (1023, 9000, None, 0), (4096, 12288, 4000, 1))),
            (128, 511, ((37, 900, None, 1), (300, 1500, 299, 0))),
        ):  # fmt: skip
            kernel = _dynamic_kernel(config=_config())
            for lq, kv_end, q_len, col in cases:
                args = self._args((lq, kv_end, window, rows), col=col, q_len=q_len)
                out = kernel(*args)
                ref = bf16_kv_attention_reference(*args)
                what = (window, lq, kv_end, q_len)
                self.assertEqual(tuple(out.shape), (32, lq, 128), what)
                self.assertTrue(out.isfinite().all(), what)
                self.assertLess(_relative_error(out, ref), 5e-3, what)
                self.assertTrue(
                    (out[:, lq if q_len is None else q_len :] == 0).all(), what
                )

    def test_runtime_length_matches_the_static_plan(self) -> None:
        # At the length the static plan compiles in, the runtime-length launch computes the same thing bit for bit.
        for window, rows in ((2048, 6143), (0, 16384)):
            args = self._args((4096, 12288, window, rows), col=1)
            static = _kernel(config=_config())(*args)
            dynamic = _dynamic_kernel(config=_config())(*args)
            self.assertTrue(torch.equal(static, dynamic), window)

    def test_one_launch_serves_lengths_of_an_alignment_class(self) -> None:
        # Lengths of one alignment class (here multiples of 256) share the binding and its one compiled launch (the
        # launch's schema bakes no layout), so a chunked prefill compiles once per layer kind.
        config = _config()
        kernel = _dynamic_kernel(config=config)
        compiled = None
        for lq in (256, 512, 4096):
            args = bf16_kv_attention_args(lq, lq + 1000, 2048, 6143, device=DEVICE)
            bound = kernel.bind(args)
            if compiled is None:
                compiled = bound.compile_config(config)
            self.assertIs(bound.compile_config(config), compiled, lq)
            out = compiled(*args)
            self.assertLess(
                _relative_error(out, bf16_kv_attention_reference(*args)), 5e-3, lq
            )
        launchers = [
            value._helion_cute_compiled_launchers
            for value in compiled.__globals__.values()
            if hasattr(value, "_helion_cute_compiled_launchers")
        ]
        self.assertEqual(sum(len(cache) for cache in launchers), 1)

    # (lq, segments, window, rows, packing): steps of several sequences, each segment (q_start, q_len, col, kv_end)
    # its own column and positions, both layer kinds.  Packings that cover every row; that leave rows no segment
    # covers (a gap and a tail, zeros); with unused rows of seq_info between used ones; segments of one row and of
    # fewer rows than a position group; a segment whose rows start mid-group; a sliding segment past the ring's wrap;
    # and a segment longer than its history (queries before position 0 see no key).
    _PACKINGS = (
        (256, 32, 0, 2048, [(0, 100, 0, 600), (100, 1, 1, 37), (101, 3, 2, 900), (104, 152, 3, 2000)]),
        (256, 32, 128, 511, [(0, 100, 0, 600), (100, 1, 1, 37), (101, 3, 2, 900), (104, 152, 3, 2000)]),
        (256, 8, 0, 2048, [(5, 40, 4, 1000), (0, 0, 0, 0), (50, 77, 1, 77), (200, 30, 2, 30)]),
        (256, 8, 128, 511, [(5, 40, 4, 1000), (0, 0, 0, 0), (50, 77, 1, 77), (200, 30, 2, 30)]),
        (384, 32, 2048, 6143, [(0, 255, 0, 8000), (255, 1, 1, 5), (256, 128, 2, 300)]),
        (64, 32, 0, 1024, [(c, 1, c, 10 * c + 1) for c in range(5)] + [(5, 59, 3, 400)]),
    )  # fmt: skip

    def _packed_args(
        self,
        lq: int,
        segments: int,
        window: int,
        rows: int,
        packing: list[tuple[int, int, int, int]],
    ) -> list[object]:
        args = list(
            bf16_kv_attention_args(
                lq,
                1,
                window,
                rows,
                columns=5,
                segments=segments,
                packing=packing,
                device=DEVICE,
                seed=lq + len(packing),
            )
        )
        _poisoned_pool(args)
        return args

    def _check_packed(
        self, out: torch.Tensor, args: list[object], what: object
    ) -> None:
        ref = bf16_kv_attention_reference(*args)
        self.assertTrue(out.isfinite().all(), what)
        self.assertLess(_relative_error(out, ref), 5e-3, what)
        seq_info = args[3]
        assert isinstance(seq_info, torch.Tensor)
        covered = torch.zeros(out.shape[1], dtype=torch.bool)
        for q_start, q_len, _, _ in seq_info.tolist():
            covered[q_start : q_start + q_len] = True
        # the rows no segment covers are zeros
        self.assertTrue((out[:, ~covered] == 0).all(), what)

    def test_packed_steps_match_reference(self) -> None:
        # Static and runtime-length launches, whole CTAs and tail-split ones, 4 and 8 warps.
        for lq, segments, window, rows, packing in self._PACKINGS:
            args = self._packed_args(lq, segments, window, rows, packing)
            for dynamic, bn, rev, warps, tail in (
                (False, 32, True, 4, None),
                (True, 48, False, 4, 0),
                (True, 16, True, 8, 0),
            ):
                config = _config(bn, rev, warps, tail=tail)
                kernel = (_dynamic_kernel if dynamic else _kernel)(config=config)
                out = kernel(*args)
                self._check_packed(
                    out, args, (lq, window, packing[:2], dynamic, bn, warps)
                )

    def test_one_compiled_kernel_serves_every_packing(self) -> None:
        # One compiled launch serves every packing of a step: only seq_info changes.
        config = _config()
        for window, rows in ((0, 2048), (128, 511)):
            args = self._packed_args(256, 32, window, rows, self._PACKINGS[0][4])
            kernel = _dynamic_kernel(config=config)
            compiled = kernel.bind(tuple(args)).compile_config(config)
            for packing in (
                self._PACKINGS[0][4],
                self._PACKINGS[2][4],
                [(0, 256, 4, 1500)],
                [(10, 20, 0, 20)],
            ):
                packed = self._packed_args(256, 32, window, rows, packing)
                out = compiled(*packed)
                self._check_packed(out, packed, (window, packing))

    def test_one_segment_spelling_matches_the_segmented_source(self) -> None:
        # The earlier spelling (the first row of seq_info from query row 0, its rows past q_len written with zeros)
        # takes the unsegmented launch; on a step of one sequence the segmented source gives the same bits.  q_len 65
        # leaves a position group partly past the segment, whose zeros the unsegmented launch writes itself.
        for shape, q_len in (
            ((256, 1000, 0, 1024), 200),
            ((384, 900, 128, 511), None),
            ((128, 256, 0, 256), 65),
        ):
            args = self._args(shape, col=1, q_len=q_len)
            for dynamic in (False, True):
                make = _dynamic_kernel if dynamic else _kernel
                one = make(bf16_kv_prefill_attention_one_segment, config=_config())(
                    *args
                )
                segmented = make(config=_config())(*args)
                self.assertTrue(torch.equal(one, segmented), (shape, dynamic))

    def test_matches_eager_helion(self) -> None:
        # Eager Helion runs the source as written; its tiles must be full (the source reshapes by block size).
        args = self._args((256, 512, 0, 1024), col=1, poison=False)
        out, _ = self._run(args, 32, False, 4)
        eager = _kernel(
            ref_mode=helion.RefMode.EAGER, config=helion.Config(block_sizes=[128, 128])
        )
        self.assertLess(_relative_error(out, eager(*args).float()), 2e-3)
