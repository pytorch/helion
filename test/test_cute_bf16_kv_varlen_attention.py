"""Tests of the BF16-KV attention plan's layout-agnostic spelling (``bf16_kv_varlen_prefill_attention``).

The spelling reads each sequence's positions from int32 vectors of their own (``q_start``, ``q_len``, ``kv_len``,
``kv_base``, any stride below 2^31: the columns of a runtime's wider table among them) and the pool's row stride from a
one-element int32 tensor at run time, over a K/V storage seen as flat ``[slots, H_kv, D]`` rows: key ``p`` of a
sequence is at row ``kv_base + (p % ring) * stride``, with the window and the ring static per call (ring 0: none).
The ``seq_info`` table's spelling is its special case of ``kv_base = col``, ``stride = columns`` and the table's
columns as the vectors.

The CPU tests bind both spellings for a modelled RTX 5090: the varlen forms (segmented and one-segment, a window and
a ring each on its own or together, the q4_gs32_zpf16 and NVFP4 pools' forms and their tensor-only sources) take the
plan with the vectors and the row stride as launch operands and their element strides baked (none where only element
0 is read), also as columns of one table (arguments that share a storage) with a runtime length; strides, rings and
pools of 2^31 are not; kernels that differ from the spelling in one value are not proved; the launch compiles for
sm_120a.  The GPU tests check that on a runtime's layout (row stride == declared columns) the varlen
spelling gives the seq_info spelling's bits at the same config, that a storage laid out at a physical pitch P narrower
than its declared 17 columns gives the bits of the same values declared at P columns (the rows past ``rows * P``
poisoned), that one compiled kernel serves every row stride, and that a window or a ring alone matches an fp32
reference.  (A wider sweep of T ranges, histories and configs belongs in a script: each case compiles kernels.)
"""

from __future__ import annotations

import contextlib
import inspect
import itertools
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.bf16_kv_attention import BF16_KV_ATTENTION_KIND
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import pairwise
from helion._testing import skipIfFn
from helion._testing.bf16_kv_attention import at_physical_pitch
from helion._testing.bf16_kv_attention import bf16_kv_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_attention_reference
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention_one_segment
from helion._testing.bf16_kv_attention import bf16_kv_varlen_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_varlen_attention_reference
from helion._testing.bf16_kv_attention import bf16_kv_varlen_prefill_attention
from helion._testing.bf16_kv_attention import (
    bf16_kv_varlen_prefill_attention_one_segment,
)
from helion._testing.bf16_kv_attention import varlen_arguments
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_sm120_offline
from helion._testing.cute_sm120 import not_sm89_sm100_or_sm120
from helion._testing.cute_sm120 import not_sm100_or_sm120
from helion._testing.cute_sm120 import sm100_as_sm120
from helion._testing.cute_sm120 import sm120_render_target
from helion._testing.nvfp4_pool_attention import nvfp4_pool_attention_args
from helion._testing.nvfp4_pool_attention import (
    nvfp4_pool_prefill_attention_module_source,
)
from helion._testing.nvfp4_pool_attention import nvfp4_pool_varlen_prefill_attention
from helion._testing.nvfp4_pool_attention import quantize_nvfp4_pool_rows
from helion._testing.q4_kv_attention import q4_kv_attention_args
from helion._testing.q4_kv_attention import q4_kv_prefill_attention
from helion._testing.q4_kv_attention import q4_kv_prefill_attention_module_source
from helion._testing.q4_kv_attention import q4_kv_varlen_prefill_attention
from helion._testing.q4_kv_attention import quantize_q4_gs32_zpf16_rows
from helion.runtime.cute.host_wrappers.bf16_kv_attention import (
    bf16_kv_attention_host_call,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_SEG = bf16_kv_varlen_prefill_attention
_ONE = bf16_kv_varlen_prefill_attention_one_segment
# The table's spelling of each varlen form.
_TABLE = {_SEG: bf16_kv_prefill_attention, _ONE: bf16_kv_prefill_attention_one_segment}


def _kernel(
    fn: Callable[..., torch.Tensor] = _SEG, **settings: object
) -> Kernel[torch.Tensor]:
    return helion.kernel(  # pyrefly: ignore[no-matching-overload]
        fn,
        backend="cute",
        **{  # pyrefly: ignore[bad-argument-type]
            "static_shapes": True,
            "ignore_warnings": [helion.exc.FastMathUnused],
            **settings,
        },
    )


def _plans(source: str) -> list[dict[str, object]]:
    return [
        plan for plan in wrapper_plans(source) if plan["kind"] == BF16_KV_ATTENTION_KIND
    ]


def _config(
    bn: int = 32, rev: bool = True, warps: int = 4, ctas: int = 1, tail: int = 0
) -> helion.Config:
    return helion.Config(
        block_sizes=[64, 8],
        cute_bf16_kv_attn_bn=bn,
        cute_bf16_kv_attn_rev=rev,
        cute_bf16_kv_attn_warps=warps,
        cute_bf16_kv_attn_ctas=ctas,
        cute_bf16_kv_attn_tail=tail,
    )


def _bind_plan(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...], dynamic: bool
) -> dict[str, object] | None:
    """The plan of ``fn`` bound to ``args`` for a modelled RTX 5090 (None when not proved)."""
    with sm120_render_target():
        bound = _kernel(
            fn, static_shapes=not dynamic, autotune_effort="none"
        )._bind_isolated(args)
        if not bound.config_spec.cute_bf16_kv_attention_available:
            return None
        (plan,) = _plans(bound.to_code(bound.config_spec.default_config()))
    return plan


# (window, ring): both layer kinds of a runtime (a sliding layer's window over a ring, a global layer's flat
# history), and a window or a ring alone.
_LAYERS = {
    "global": (0, 0),
    "sliding": (64, 319),
    "window_only": (64, 0),
    "ring_only": (0, 319),
}


# Every pair of form, layer kind and static or runtime length (the three choose different proof paths: the root
# grid, the key range, the dispatch of the length), not their full product.
@pytest.mark.parametrize(
    ("fn", "layer", "dynamic"),
    pairwise(fn=[_SEG, _ONE], layer=list(_LAYERS.values()), dynamic=[False, True]),
)
def test_varlen_spelling_takes_the_plan(
    fn: Callable[..., torch.Tensor], layer: tuple[int, int], dynamic: bool
) -> None:
    window, ring = layer
    args = bf16_kv_varlen_attention_args(256, 1000, window, 1024, ring=ring, segments=4)
    plan = _bind_plan(fn, args, dynamic)
    assert plan is not None
    # the window and the ring (lk; 0 for none) are constants of the plan, the row stride a launch operand
    assert {k: plan[k] for k in ("varlen", "window", "lk", "columns", "rows", "hkv", "segments")} == {
        "varlen": True, "window": window, "lk": ring, "columns": 0, "rows": 2048, "hkv": 2, "segments": 4,
    }  # fmt: skip
    assert plan["segmented"] is (fn is _SEG) and plan["lq"] == (
        None if dynamic else 256
    )
    # the [S, 5] table's columns: each vector 5 elements a segment, baked; the one-segment form reads element 0 of
    # each vector only (and no q_start), so it bakes no stride
    assert plan["field_strides"] == ([5, 5, 5, 5] if fn is _SEG else [0, 0, 0, 0])
    assert "attn_info_idx" not in plan
    assert ("attn_q_start_idx" in plan) is (fn is _SEG)
    assert all(
        f"attn_{r}_idx" in plan for r in ("q_len", "kv_len", "kv_base", "kv_stride")
    )


def _meta_varlen_args(
    slots: int = 8,
    segments: int = 2,
    stride: int = 1,
    window: int = 0,
    ring: int = 0,
) -> tuple[object, ...]:
    """The varlen spelling's shapes and dtypes on the meta device: 2 kv heads, 8 query rows, a pool of ``slots`` flat
    rows, and position vectors of ``segments`` elements ``stride`` apart."""
    meta = torch.device("meta")
    q = torch.empty(32, 8, 128, dtype=torch.bfloat16, device=meta)
    k, v = (
        torch.empty(slots, 2, 128, dtype=torch.bfloat16, device=meta) for _ in range(2)
    )
    vectors = tuple(
        torch.empty_strided((segments,), (stride,), dtype=torch.int32, device=meta)
        for _ in range(4)
    )
    kv_stride = torch.empty(1, dtype=torch.int32, device=meta)
    return (q, k, v, *vectors, kv_stride, window, ring, 0.125)


def test_field_strides_follow_the_vectors() -> None:
    # The launch bakes each vector's element stride: the columns of today's [S, 4] table, and separate contiguous
    # vectors (FlashAttention's), alike; strides below 2^31.  A launch that reads only element 0 (one segment, or
    # the one-segment form) bakes none, whatever the vector's stride.
    args = list(bf16_kv_varlen_attention_args(256, 1000, 0, 1024, segments=3))
    q, k, v, _, _, _, _, _, window, ring, scale = args
    seq_info = cast(
        "torch.Tensor", bf16_kv_attention_args(256, 1000, 0, 1024, segments=3)[3]
    )
    stride = torch.tensor([2], dtype=torch.int32)
    for vectors, strides in (
        (
            (seq_info[:, 0], seq_info[:, 1], seq_info[:, 3], seq_info[:, 2]),
            [4, 4, 4, 4],
        ),
        (tuple(seq_info[:, i].clone() for i in (0, 1, 3, 2)), [1, 1, 1, 1]),
    ):
        plan = _bind_plan(_SEG, (q, k, v, *vectors, stride, window, ring, scale), False)
        assert plan is not None and plan["field_strides"] == strides
    for fn, segments, vector_stride, strides in (
        (_SEG, 2, (1 << 31) - 1, [(1 << 31) - 1] * 4),
        (_SEG, 2, 1 << 31, None),
        (_SEG, 1, 1 << 31, [0, 0, 0, 0]),
        (_ONE, 2, 1 << 31, [0, 0, 0, 0]),
    ):
        plan = _bind_plan(
            fn, _meta_varlen_args(segments=segments, stride=vector_stride), False
        )
        assert (plan and plan["field_strides"]) == strides, (
            fn.__name__,
            segments,
            vector_stride,
        )


def test_varlen_ring_limit() -> None:
    # The runtime's ring slots are int32: a ring below 2^31 slots is proved, one of 2^31 is not.
    for ring, proved in (((1 << 31) - 1, True), (1 << 31, False)):
        plan = _bind_plan(_SEG, _meta_varlen_args(window=0, ring=ring), False)
        assert (plan is not None) is proved, ring


def test_varlen_spelling_with_columns_of_one_table_takes_the_runtime_length_plan() -> (
    None
):
    # A runtime passes the columns of one int32 table (five arguments sharing a storage) with the query's length a
    # runtime size: the plan still takes the length at launch (each vector is an argument, its layout keyed).
    seq_info = torch.zeros(4, 5, dtype=torch.int32)
    seq_info[0] = torch.tensor([0, 256, 1, 1000, 2])
    args = bf16_kv_varlen_attention_args(256, 1000, 64, 1024, ring=319, segments=4)
    vectors = (
        seq_info[:, 0],
        seq_info[:, 1],
        seq_info[:, 3],
        seq_info[:, 2],
        seq_info[0, 4:5],
    )
    plan = _bind_plan(_SEG, (*args[:3], *vectors, *args[8:]), True)
    assert (
        plan is not None
        and plan["lq"] is None
        and plan["field_strides"] == [5, 5, 5, 5]
    )


def test_host_call_passes_the_positions() -> None:
    # The launch takes the segments' fields as five addresses: the varlen spelling's vectors and row stride (the
    # one-segment form passes q_len where it reads no q_start), the table's spelling its table's for each.
    for fn in (_SEG, _ONE):
        plan = _bind_plan(fn, bf16_kv_varlen_attention_args(256, 1000, 0, 1024), False)
        assert plan is not None
        body: list[str] = []
        bf16_kv_attention_host_call(body, plan)
        roles = (
            "q",
            "k",
            "v",
            "out",
            "q_start" if fn is _SEG else "q_len",
            "q_len",
            "kv_base",
            "kv_len",
            "kv_stride",
        )
        pointers = [
            f"cutlass.Int64(arg{plan[f'attn_{r}_idx']}.iterator.toint())" for r in roles
        ]
        assert body[-1].split("(", 1)[1].startswith(", ".join(pointers) + ", ")
    plan = _bind_plan(
        bf16_kv_prefill_attention, bf16_kv_attention_args(256, 1000, 0, 1024), False
    )
    assert plan is not None and "varlen" not in plan
    body = []
    bf16_kv_attention_host_call(body, plan)
    info = f"cutlass.Int64(arg{plan['attn_info_idx']}.iterator.toint())"
    assert body[-1].count(info) == 5


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "runtime_length"])
@pytest.mark.parametrize("fmt", ["q4", "nvfp4"])
def test_packed_varlen_spellings_take_the_plan(fmt: str, dynamic: bool) -> None:
    fn, table_args, kv_format = (
        (q4_kv_varlen_prefill_attention, q4_kv_attention_args, KV_FORMAT_Q4_GS32_ZPF16)
        if fmt == "q4"
        else (
            nvfp4_pool_varlen_prefill_attention,
            nvfp4_pool_attention_args,
            KV_FORMAT_NVFP4,
        )
    )
    q, k, v, seq_info, scale = table_args(256, 1000, 1024, segments=4)
    assert (
        isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(seq_info, torch.Tensor)
    )
    args = (
        q,
        k.view(2048, 2, -1),
        v.view(2048, 2, -1),
        *varlen_arguments(seq_info, 2),
        scale,
    )
    plan = _bind_plan(fn, args, dynamic)
    assert plan is not None
    assert (
        plan["kv_format"],
        plan["varlen"],
        plan["lk"],
        plan["window"],
        plan["rows"],
    ) == (kv_format, True, 0, 0, 2048)
    assert plan["lq"] == (None if dynamic else 256)


@pytest.mark.parametrize("fmt", ["q4", "nvfp4"])
def test_packed_varlen_tensor_only_forms_take_the_plan(
    tmp_path: Path, fmt: str
) -> None:
    # The packed pools' tensor-only module sources of the varlen form (the score scale written in): the plan takes
    # the scale as a constant, and the launch has tensor arguments only.
    if fmt == "q4":
        source = q4_kv_prefill_attention_module_source(
            0.125, q4_kv_varlen_prefill_attention
        )
        name, table_args = "q4_kv_varlen_prefill_attention", q4_kv_attention_args
    else:
        source = nvfp4_pool_prefill_attention_module_source(
            0.125, nvfp4_pool_varlen_prefill_attention
        )
        name, table_args = (
            "nvfp4_pool_varlen_prefill_attention",
            nvfp4_pool_attention_args,
        )
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    fn = getattr(load_generated_module(path), name)
    q, k, v, seq_info, _ = table_args(256, 1000, 1024, segments=4)
    assert isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
    assert isinstance(seq_info, torch.Tensor)
    plan = _bind_plan(
        fn,
        (q, k.view(2048, 2, -1), v.view(2048, 2, -1), *varlen_arguments(seq_info, 2)),
        False,
    )
    assert plan is not None and plan["varlen"] is True
    assert plan["scale"] == 0.125 * 1.4426950408889634 and "attn_scale_idx" not in plan


def _variant(
    tmp_path: Path,
    *replacements: tuple[str, str],
    fn: Callable[..., torch.Tensor] = _SEG,
) -> Kernel[torch.Tensor]:
    """``fn`` with its source edited, as a cute kernel."""
    source = inspect.getsource(fn)
    for old, new in replacements:
        assert old in source, old
        source = source.replace(old, new)
    path = tmp_path / "bf16_kv_varlen_variant.py"
    path.write_text("import torch\n\nimport helion.language as hl\n\n\n" + source)
    return _kernel(
        getattr(load_generated_module(path), fn.__name__), autotune_effort="none"
    )


# One single-op change of the varlen spelling per case: each a value the proof follows.
_NOT_PROVED = {
    # a constant row stride in place of the run-time one: the launch reads the stride
    "constant_stride": ("row = base + slot * stride", "row = base + slot * 2"),
    # the stride and the base swapped in the row
    "base_times_stride": ("row = base + slot * stride", "row = base * stride + slot"),
    # the stride's second element
    "stride_element": ("stride = kv_stride[0]", "stride = kv_stride[1]"),
    # one vector for two fields: the base read from the query lengths
    "one_vector_two_fields": ("base = kv_base[seg]", "base = q_len[seg]"),
    # the first sequence's length for every program's segment
    "first_segment_length": ("rows_q = q_len[seg]", "rows_q = q_len[0]"),
    # the ring's slot modulo another length than its start's
    "ring_length": ("slot = key % ring if ring > 0 else key", "slot = key % (ring + 1) if ring > 0 else key"),
    # the window's first key one position later
    "window_start": ("tile_m.begin - window + 1, kv_end - ring", "tile_m.begin - window + 2, kv_end - ring"),
    # kv_len clamped to a constant: the varlen spelling's keys end at kv_len
    "clamped_kv_len": ("        q_offset = kv_end - rows_q\n", "        q_offset = kv_end - rows_q\n        kv_end = torch.clamp(kv_end, max=1000)\n"),
    # the window mask without the ring's start
    "window_without_ring_start": ("torch.maximum(q_offset + tile_m.begin - window + 1, kv_end - ring)", "q_offset + tile_m.begin - window + 1"),
}  # fmt: skip


@pytest.mark.parametrize("replacement", _NOT_PROVED.values(), ids=_NOT_PROVED.keys())
def test_other_varlen_kernels_are_not_proved(
    tmp_path: Path, replacement: tuple[str, str]
) -> None:
    # (the unedited source is proved: test_an_unedited_variant_is_proved)
    args = bf16_kv_varlen_attention_args(256, 1000, 64, 1024, ring=319, segments=4)
    with sm120_render_target():
        bound = _variant(tmp_path, replacement)._bind_isolated(args)
        assert not bound.config_spec.cute_bf16_kv_attention_available


def test_an_unedited_variant_is_proved(tmp_path: Path) -> None:
    # The control of test_other_varlen_kernels_are_not_proved: the source written out as _variant writes it.
    args = bf16_kv_varlen_attention_args(256, 1000, 64, 1024, ring=319, segments=4)
    with sm120_render_target():
        bound = _variant(tmp_path)._bind_isolated(args)
        assert bound.config_spec.cute_bf16_kv_attention_available


def test_runtime_length_with_wide_nvfp4_pool(tmp_path: Path) -> None:
    # A large pool selects int64 even for a short query. The same pool with a query of 2^31 elements must
    # neither reuse that plan nor run through its exported host function. Use meta to avoid multi-GiB allocations.
    rows = 17 * (1 << 20)
    meta = torch.device("meta")
    k, v = (torch.empty(rows, 2, 72, dtype=torch.uint8, device=meta) for _ in range(2))
    info = torch.empty(32, 4, dtype=torch.int32, device=meta)
    args = (k, v, *varlen_arguments(info, 17), 0.125)
    q = torch.empty(32, 512, 128, dtype=torch.bfloat16, device=meta)
    wide = q.new_empty((32, 1 << 19, 128))
    kernel = _kernel(nvfp4_pool_varlen_prefill_attention, static_shapes=False)
    with sm120_render_target():
        bound = kernel.bind((q, *args))
        assert bound.env.index_dtype == torch.int64
        with bound.env.without_dispatch_guards():
            source = bound.to_code(_config())
        (plan,) = _plans(source)
        assert plan["rows"] == rows and plan["lq"] is None
        assert plan["kv_format"] == KV_FORMAT_NVFP4
        assert not kernel.bind(
            (wide, *args)
        ).config_spec.cute_bf16_kv_attention_available
        path = tmp_path / "wide_pool.py"
        path.write_text(source)
        entry = load_generated_module(path).nvfp4_pool_varlen_prefill_attention
        with pytest.raises(
            RuntimeError, match="attention query exceeds int32 indexing"
        ):
            entry(wide, *args)
        with (
            bound.env.without_per_call_facts(),
            pytest.raises(helion.exc.BackendUnsupported),
        ):
            bound.to_code(_config())


def test_varlen_pool_rows_limit() -> None:
    # The source computes the pool row kv_base + slot * stride in int32: the flat view's rows stay below 2^31.
    for slots, proved in (((1 << 31) - 1, True), (1 << 31, False)):
        for dynamic in (False, True):
            plan = _bind_plan(_SEG, _meta_varlen_args(slots=slots), dynamic)
            assert (plan is not None) is proved


def test_varlen_spelling_compiles_for_sm120a() -> None:
    # The runtime-length launch reads the row stride from global memory and stages K and V as the table's does.
    module = compile_sm120_offline(
        _kernel(static_shapes=False, config=_config(tail=16, ctas=3)),
        bf16_kv_varlen_attention_args(300, 5000, 2048, 6143),
    )
    (plan,) = _plans(module.source)
    assert plan["lq"] is None and plan["varlen"] is True
    assert ".target sm_120a" in module.ptx
    assert {
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
    } <= module.instructions("")
    assert module.instructions("mma.sync") == {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    }


def _table_and_varlen(
    fn: Callable[..., torch.Tensor],
    lq: int,
    packing: list[tuple[int, int, int, int]],
    window: int,
    rows: int,
    columns: int,
    seed: int,
) -> tuple[tuple[object, ...], tuple[object, ...]]:
    """The table spelling's arguments of a step (``packing``'s rows of seq_info over a ``rows`` x ``columns`` pool)
    and the varlen spelling's of the same step at a row stride of ``columns``."""
    segments = max(2, 2 * len(packing)) if fn is _SEG else 2
    table = bf16_kv_attention_args(lq, 1, window, rows, columns=columns, segments=segments, packing=packing,
                                   device=DEVICE, seed=seed)  # fmt: skip
    q, k, v, seq_info, _, scale = table
    assert (
        isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(seq_info, torch.Tensor)
    )
    flat = (k.view(rows * columns, 2, 128), v.view(rows * columns, 2, 128))
    varlen = (
        q,
        *flat,
        *varlen_arguments(seq_info, columns),
        window,
        rows if window else 0,
        scale,
    )
    return table, varlen


def _sequences(
    lq: int, count: int, history: int, columns: int
) -> list[tuple[int, int, int, int]]:
    """(q_start, q_len, col, kv_end) rows: ``count`` sequences sharing ``lq`` rows (one of ``lq - count + 1`` rows, the
    others one each), each in its own column, histories around ``history``."""
    if count == 1:
        return [(0, lq, columns - 1, history + lq)]
    lens = [lq - count + 1] + [1] * (count - 1)
    starts = list(itertools.accumulate([0, *lens[:-1]]))
    return [
        (s, n, c, max(history - 37 * c, 0) + n)
        for c, (s, n) in enumerate(zip(starts, lens, strict=True))
    ]


@pytest.mark.cuda
@skipIfFn(not_sm89_sm100_or_sm120, reason="needs SM120, SM100 or SM89 hardware")
@onlyBackends(["cute"])
class TestBf16KvVarlenAttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        # an SM100 GPU binds the kernels as for SM120 (``test_cute_bf16_kv_attention``)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def test_matches_the_table_spelling_bitwise(self) -> None:
        # On a runtime's layout (row stride == declared columns) the varlen spelling computes the table's attention
        # in the same order: the same bits at the same config.  The segmented form at runtime length over a 319-slot
        # ring that wraps, 16 sequences per step at two lengths of one binding; the one-segment form static over a
        # 131072-row history at 100k.
        for fn, (window, rows, columns), dynamic, config, cases in (
            (_SEG, (64, 319, 16), True, _config(48, True, 4, 2, 16), ((512, 16, 600), (256, 16, 2000))),
            (_ONE, (0, 131072, 1), False, _config(16, False, 8, 1, 0), ((1024, 1, 100000),)),
        ):  # fmt: skip
            table_kernel = _kernel(_TABLE[fn], static_shapes=not dynamic, config=config)
            varlen_kernel = _kernel(fn, static_shapes=not dynamic, config=config)
            for lq, count, history in cases:
                packing = _sequences(lq, count, history, columns)
                table, varlen = _table_and_varlen(
                    fn, lq, packing, window, rows, columns, lq + history
                )
                a, b = table_kernel(*table), varlen_kernel(*varlen)
                self.assertTrue(
                    torch.equal(a, b), (fn.__name__, window, lq, count, history)
                )

    def test_narrower_physical_pitch(self) -> None:
        # A storage declared with 17 columns but laid out at a physical pitch P (row r, column c at flat row r * P +
        # c; the rows past rows * P poison) gives, through a row stride of P, the bits of the same values in a
        # storage declared with exactly P columns (which are the table spelling's: the test above): 16 sequences at
        # pitch 16 over a ring, and one sequence at pitch 2 over a flat history.
        declared = 17
        config = _config(48, True, 4, 2, 16)
        for fn, window, rows, pitch, count in (
            (_SEG, 64, 319, 16, 16),
            (_ONE, 0, 2048, 2, 1),
        ):
            kernel = _kernel(fn, static_shapes=False, config=config)
            packing = _sequences(256, count, rows + 200 if window else 1000, pitch)
            table, exact = _table_and_varlen(
                fn, 256, packing, window, rows, pitch, pitch + count
            )
            k, v = cast("tuple[torch.Tensor, torch.Tensor]", table[1:3])
            wide = tuple(
                at_physical_pitch(x, declared).view(rows * declared, 2, 128)
                for x in (k, v)
            )
            physical = (exact[0], *wide, *exact[3:])
            what = (fn.__name__, window, pitch, count)
            a, b = kernel(*physical), kernel(*exact)
            self.assertTrue(a.isfinite().all(), what)
            self.assertTrue(torch.equal(a, b), what)

    def test_one_compiled_kernel_serves_every_row_stride(self) -> None:
        # The row stride is read at run time: one compiled launch serves pitches 2, 1 and 16 of one storage.
        config = _config(32, True, 4, 3, 16)
        rows, declared = 2048, 17
        k, v = (
            torch.randn(rows, declared, 2, 128, device=DEVICE).to(torch.bfloat16)
            for _ in range(2)
        )
        q = torch.randn(32, 256, 128, device=DEVICE).to(torch.bfloat16)
        compiled = None
        for pitch in (2, 1, 16):
            seq_info = torch.tensor(
                [[0, 256, pitch - 1, 900], [0, 0, 0, 0]],
                dtype=torch.int32,
                device=DEVICE,
            )
            args = (
                q,
                k.view(-1, 2, 128),
                v.view(-1, 2, 128),
                *varlen_arguments(seq_info, pitch),
                0,
                0,
                0.125,
            )
            if compiled is None:
                compiled = (
                    _kernel(static_shapes=False, config=config)
                    .bind(args)
                    .compile_config(config)
                )
            out = compiled(*args)
            # the values at pitch P: flat row r * P + c is row r, column c of a [rows, P] storage
            narrow = (
                x.view(-1, 2, 128)[: rows * pitch].view(rows, pitch, 2, 128)
                for x in (k, v)
            )
            ref = bf16_kv_attention_reference(q, *narrow, seq_info, 0, 0.125)
            self.assertLess(
                ((out.float() - ref).norm() / ref.norm()).item(), 5e-3, pitch
            )

    def test_window_and_ring_alone_match_reference(self) -> None:
        # The layer kinds only the varlen spelling expresses: a window over a flat history, and a ring with no window
        # (its queries see the ring's newest keys), against the fp32 reference, at a row stride of 3.
        for fn, (window, ring), (lq, kv_end, q_len) in (
            (_SEG, (64, 0), (256, 1000, None)),
            (_SEG, (0, 319), (384, 1500, 300)),
            (_ONE, (300, 0), (256, 700, None)),
            (_ONE, (0, 511), (256, 2000, 200)),
        ):
            rows = max(ring, kv_end)
            args = bf16_kv_varlen_attention_args(lq, kv_end, window, rows, ring=ring, columns=3, col=1,
                                                 q_len=q_len, device=DEVICE, seed=lq)  # fmt: skip
            config = (
                _config(32, True, 4, 3, 16)
                if fn is _SEG
                else _config(16, False, 8, 1, 0)
            )
            out = _kernel(fn, static_shapes=False, config=config)(*args)
            ref = bf16_kv_varlen_attention_reference(*args, one_segment=fn is _ONE)
            what = (fn.__name__, window, ring)
            self.assertTrue(out.isfinite().all(), what)
            self.assertLess(
                ((out.float() - ref).norm() / ref.norm()).item(), 5e-3, what
            )
            self.assertTrue((out[:, lq if q_len is None else q_len :] == 0).all(), what)


@pytest.mark.cuda
@skipIfFn(not_sm100_or_sm120, reason="needs SM120 or SM100 hardware")
@onlyBackends(["cute"])
class TestPackedVarlenAttentionSm120(TestCase):
    def setUp(self) -> None:
        super().setUp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(sm100_as_sm120())

    def test_packed_pools_match_the_table_spelling_and_any_pitch(self) -> None:
        # The q4_gs32_zpf16 pool's varlen form gives the table spelling's bits on a runtime's layout, and a storage laid
        # out at a narrower physical pitch than declared (rows past it 0xFF) the bits of its exact one (16 sequences at
        # pitch 16); the NVFP4 pool's form the same at pitch 1 over a 65536-row history.
        for fmt, quantize, table_fn, varlen_fn, (pitch, count, history) in (
            ("q4", quantize_q4_gs32_zpf16_rows, q4_kv_prefill_attention, q4_kv_varlen_prefill_attention, (16, 16, 3000)),
            ("nvfp4", quantize_nvfp4_pool_rows, None, nvfp4_pool_varlen_prefill_attention, (1, 1, 60000)),
        ):  # fmt: skip
            config = _config(32, True, 4, 2, 16)
            varlen_kernel = _kernel(varlen_fn, static_shapes=False, config=config)
            rows = 65536 if count == 1 else 4096
            gen = torch.Generator(device=DEVICE).manual_seed(pitch)
            k, v = (quantize(torch.randn(rows, pitch, 2, 128, device=DEVICE, generator=gen).to(torch.bfloat16))
                    for _ in range(2))  # fmt: skip
            q = torch.randn(32, 512, 128, device=DEVICE, generator=gen).to(
                torch.bfloat16
            )
            seq_info = torch.zeros(2 * count, 4, dtype=torch.int32, device=DEVICE)
            for i, row in enumerate(_sequences(512, count, history, pitch)):
                seq_info[i] = torch.tensor(row)
            vectors = varlen_arguments(seq_info, pitch)
            b = varlen_kernel(
                q,
                k.view(rows * pitch, 2, -1),
                v.view(rows * pitch, 2, -1),
                *vectors,
                0.125,
            )
            wide = tuple(
                at_physical_pitch(x, 17).view(rows * 17, 2, -1) for x in (k, v)
            )
            c = varlen_kernel(q, *wide, *vectors, 0.125)
            what = (fmt, pitch, count)
            self.assertTrue(b.isfinite().all(), what)
            self.assertTrue(torch.equal(b, c), what)
            if table_fn is not None:
                table_kernel = _kernel(table_fn, static_shapes=False, config=config)
                self.assertTrue(
                    torch.equal(table_kernel(q, k, v, seq_info, 0.125), b), what
                )
