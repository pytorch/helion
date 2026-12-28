"""CPU tests of the collapsed flex envelope
(``helion._compiler.cute.collapsed_flex_match``): a collapsed attention
kernel (``[B*H, S, D]`` views, one static KV loop) whose stage the attention
matcher does not classify lowers to the fused flash bodies with its stage
captured as the flex regions and its KV walk derived from its mask.

The kernels are bound on the CPU; nothing here compiles or launches CuTe.
The tests hold the plan the matcher produces, what it declines, the host
function the mask region is rendered as and the tables the runtime derives
from it (``flex_derived_tables``).  The GPU twins are in
``test_cute_collapsed_flex_gpu.py``.
"""

from __future__ import annotations

import gc
import math
import re
from typing import TYPE_CHECKING

import pytest
import torch

pytest.importorskip("cutlass")

import helion
from helion._compiler.cute.flash_score_mod import _Analyzer
from helion._compiler.cute.flex_host_mask import flex_host_mask_source
from helion._compiler.cute.flex_match import match_flex_envelope
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import flash_env
from helion._testing.cute_collapsed_flex import LOG2E
from helion._testing.cute_collapsed_flex import SENTINEL
from helion._testing.cute_collapsed_flex import collapsed_attention
from helion._testing.cute_collapsed_flex import collapsed_attention_natural
from helion._testing.cute_collapsed_flex import stage_batch_window
from helion._testing.cute_collapsed_flex import stage_dilated_window
from helion._testing.cute_collapsed_flex import stage_document
from helion._testing.cute_collapsed_flex import stage_entries_above
from helion._testing.cute_collapsed_flex import stage_global_row
from helion._testing.cute_collapsed_flex import stage_global_window
from helion._testing.cute_collapsed_flex import stage_key_interval
from helion._testing.cute_collapsed_flex import stage_log_sigmoid
from helion._testing.cute_collapsed_flex import stage_magnified_tanh
from helion._testing.cute_collapsed_flex import stage_narrow_index
from helion._testing.cute_collapsed_flex import stage_odd_entries
from helion._testing.cute_collapsed_flex import stage_row_mean
from helion._testing.cute_collapsed_flex import stage_rows_ahead
from helion._testing.cute_collapsed_flex import stage_scalar_table_window
from helion._testing.cute_collapsed_flex import stage_scaled_after_the_mask
from helion._testing.cute_collapsed_flex import stage_select_window
from helion._testing.cute_collapsed_flex import stage_selected_bound
from helion._testing.cute_collapsed_flex import stage_sunk_rows
from helion._testing.cute_collapsed_flex import stage_table_bias
from helion._testing.cute_collapsed_flex import stage_wrapped_flags
import helion.language as hl
from helion.runtime.cute import flash_flex
from helion.runtime.cute.flash_flex import flex_derived_tables

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.cute.flex_match import FlexMatch
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_CONFIG = helion.Config(block_sizes=[1, 128, 128])


def _stage_causal(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A stage the attention matcher classifies (the causal mask)."""
    return torch.where(q_idx >= kv_idx, qk, float("-inf"))


def _stage_identity(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    return qk


def _stage_score_only(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform without a mask."""
    return torch.log(torch.sigmoid(qk) + 1.0)


def _attention_with_effects(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    t0: torch.Tensor,
    kv_effect: Callable[..., None],
    root_effect: Callable[..., None],
    rows: int,
    qk_scale: float,
) -> torch.Tensor:
    """``collapsed_attention`` under ``stage_document`` from the sentinel
    start, over the first ``rows`` query rows, with a statement of its own
    in the KV body (``kv_effect``) and in the root (``root_effect``) and
    ``qk_scale`` on Q."""
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.zeros_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), rows]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(n_dim):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            q_idx = tile_m.index[None, :, None]
            kv_idx = tile_n.index[None, None, :]
            keep = (hl.load(t0, [q_idx]) == hl.load(t0, [kv_idx])) & (q_idx >= kv_idx)
            qk = torch.where(keep, qk, float("-inf"))
            kv_effect(t0, tile_n)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc * alpha[:, :, None], p.to(vt.dtype), vt)
            m_i = m_ij
        root_effect(t0, tile_m)
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


_effects_kernel = helion.kernel(backend="cute", static_shapes=True)(
    _attention_with_effects
)
_int64_index_kernel = helion.kernel(
    backend="cute", static_shapes=True, index_dtype=torch.int64
)(_attention_with_effects)


def _no_effect(t0: torch.Tensor, tile: hl.Tile) -> None:
    return None


def _count_tile(t0: torch.Tensor, tile: hl.Tile) -> None:
    """An atomic on the table the mask reads."""
    hl.atomic_add(t0, [tile], 1)


def _stage_floor_divided(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform with an op whose lowering is Helion's own (a float
    floor division is eager's CUDA kernel, ``inductor_lowering_extra``), on
    whole numbers 0.0 to 6.0."""
    steps = ((q_idx - kv_idx) % 7).to(torch.float32) // 0.1
    return torch.where(q_idx >= kv_idx, qk + steps * 0.25, float("-inf"))


def _stage_float_as_byte(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A float entry converted to uint8: eager converts it through int64
    and keeps the low byte (-1.0 is 255)."""
    return torch.where(hl.load(t0, [kv_idx]).to(torch.uint8) > 100, qk, float("-inf"))


def _stage_distance_as_uint64(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A signed index converted to uint64: eager sign-extends it (-5 is
    2**64 - 5)."""
    return torch.where((q_idx - kv_idx).to(torch.uint64) > 2**40, qk, float("-inf"))


def _stage_int8_as_uint32(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """An int8 entry converted to uint32: eager sign-extends it (-5 is
    2**32 - 5)."""
    return torch.where(hl.load(t0, [kv_idx]).to(torch.uint32) > 1000, qk, float("-inf"))


def _operands(
    m_dim: int = 256,
    n_dim: int = 256,
    *,
    heads: int = 2,
    kv_heads: int | None = None,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kv_heads = heads if kv_heads is None else kv_heads
    return (
        torch.randn(1, heads, m_dim, 64, dtype=dtype),
        torch.randn(1, kv_heads, n_dim, 64, dtype=dtype),
        torch.randn(1, kv_heads, n_dim, 64, dtype=dtype),
    )


def _bind(
    stage: Callable[..., torch.Tensor],
    qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    t0: torch.Tensor | None = None,
    t1: torch.Tensor | None = None,
    *,
    m_start: object = None,
    l_start: object = None,
) -> BoundKernel[object]:
    """The two-table template bound on the CPU (call inside ``cpu_codegen``)."""
    unused = torch.zeros(1, dtype=torch.int32)
    collapsed_attention.reset()
    return collapsed_attention.bind(
        (
            *qkv,
            unused if t0 is None else t0,
            unused if t1 is None else t1,
            stage,
            hl.constexpr(SENTINEL) if m_start is None else m_start,
            hl.constexpr(1.0) if l_start is None else l_start,
        )
    )


def _match(bound: BoundKernel[object]) -> tuple[FlexMatch | None, list[str]]:
    device_ir = bound.host_function.device_ir
    reasons: list[str] = []
    with bound.env, bound.host_function:
        match = match_flex_envelope(
            device_ir.graphs,
            device_ir.grid_block_ids[0],
            env=bound.env,
            reasons=reasons,
        )
    return match, reasons


def _lowering(bound: BoundKernel[object]) -> tuple[bool, str]:
    """Whether the bind opened the flash search surface, and the code the
    fused body's block sizes render."""
    return bound.config_spec.cute_flash_search_enabled, bound.to_code(_CONFIG)


def test_mask_stage_is_a_flex_plan_with_a_derived_walk() -> None:
    """A mask of the coordinates: the scale stays peeled (raw QK units on
    every tile), the mask is the mask region, the walk's tables are derived
    and not kernel arguments, and the ``-1e30`` start is the plan's."""
    with flash_env(), cpu_codegen():
        bound = _bind(stage_dilated_window, _operands())
        match, reasons = _match(bound)
        assert match is not None, reasons
        plan = match.plan
        walk = plan.kv_walk
        assert walk is not None
        assert match.collapsed and match.h_block_id is None
        assert (match.batch, match.heads, match.q_seq, match.kv_seq) == (2, 1, 256, 256)
        assert plan.is_flex and plan.flex_envelope and plan.has_list_walk
        assert plan.score_region is None and plan.mask_region is not None
        assert plan.scale_peeled
        assert math.isclose(plan.qk_scale_log2, LOG2E / 8, rel_tol=1e-6)
        assert walk.derived and not walk.trivial
        assert (walk.q_block, walk.kv_block) == (128, 128)
        assert (walk.table_batch, walk.table_heads) == (1, 1)
        assert plan.aux_buffers == ()
        assert plan.sentinel_start is not None
        assert plan.sentinel_start == (float(torch.tensor(SENTINEL)), 1.0)
        assert match.loop_block_ids == (match.kv_block_id,)
        searched, code = _lowering(bound)
    assert searched
    assert "'kind': 'helion_flash'" in code
    assert "_flash_flex_derived = _helion_flash_flex_derived_tables(q_view, " in code
    assert "q_seq=256, kv_seq=256, batch=1)" in code
    assert "sentinel_row_sum(" in code


@pytest.mark.parametrize(
    ("stage", "tables", "classes", "table_batch"),
    [
        pytest.param(
            stage_document, (torch.zeros(256, dtype=torch.int32),), ["general"], 1
        ),
        pytest.param(
            stage_key_interval,
            (torch.zeros(256, dtype=torch.int32),) * 2,
            ["column_affine", "column_affine"],
            1,
        ),
        pytest.param(
            stage_batch_window, (torch.zeros(2, dtype=torch.int32),), ["head"], 2
        ),
    ],
    ids=["row-and-column-gathers", "column-gathers", "batch-head-gather"],
)
def test_mask_tables_are_the_regions_aux_buffers(
    stage: Callable[..., torch.Tensor],
    tables: tuple[torch.Tensor, ...],
    classes: list[str],
    table_batch: int,
) -> None:
    """``hl.load`` inside the stage lifts its table as an aux buffer of the
    plan; a mask that reads the batch-head index gets one table row set per
    batch head."""
    if len(tables) == 2:
        tables = (tables[0], tables[1].clone())
    with flash_env(), cpu_codegen():
        bound = _bind(stage, _operands(), *tables)
        match, reasons = _match(bound)
        assert match is not None, reasons
        plan = match.plan
        assert sorted(buffer.index_class for buffer in plan.aux_buffers) == classes
        assert plan.kv_walk is not None
        assert plan.kv_walk.table_batch == table_batch
        searched, code = _lowering(bound)
    assert searched
    assert "'kind': 'helion_flash'" in code


def test_score_stage_owns_the_scale() -> None:
    """A score transform reads the kernel's scaled scores: the score region
    starts with the multiply by the Q scale (the bodies hand the hook the
    raw ``Q @ K^T``) and the plan's log2 scale is 1."""
    bias = torch.randn(1023)
    scale = torch.ones(4)
    with flash_env(), cpu_codegen():
        bound = _bind(stage_table_bias, _operands(), bias, scale)
        match, reasons = _match(bound)
        assert match is not None, reasons
        plan = match.plan
        assert not plan.scale_peeled and plan.qk_scale_log2 == 1.0
        assert plan.score_region is not None and plan.mask_region is not None
        nodes = [n for n in plan.score_region.graph.nodes if n.op == "call_function"]
        first = nodes[0]
        assert first.target is torch.ops.aten.mul.Tensor
        assert first.args[0].target == "score"
        assert math.isclose(first.args[1], LOG2E / 8, rel_tol=1e-6)
        # The mask does not read the score: the host evaluates it.
        assert not next(iter(plan.mask_region.graph.nodes)).users
        searched, code = _lowering(bound)
    assert searched
    assert "'kind': 'helion_flash'" in code
    assert "_helion_flash_flex_derived_tables(q_view, _helion_flash_flex_mask_" in code


def test_the_hook_computes_a_stage_op_as_the_kernels_statement_does() -> None:
    """The matcher adds the scale's multiply to the score region and gives
    that node its lowering, so the hook renders the stage's own nodes from
    the lowerings the bind prepared (Helion's, under
    ``patch_inductor_lowerings``) and does not prepare the region a second
    time outside that patch. A float ``//`` is eager's CUDA kernel in the
    hook, as in the generic lowering of the same stage (a start of -inf),
    where a second preparation made it ``floor(x / y)``: 1.0 // 0.1 is 9
    in the first and 10 in the second.  (The stage divides whole numbers:
    a floor division of the score itself is a jump of the score, which is
    not captured.)"""
    with flash_env(), cpu_codegen():
        bound = _bind(_stage_floor_divided, _operands())
        match, reasons = _match(bound)
        assert match is not None, reasons
        region = match.plan.score_region
        assert region is not None
        calls = [n for n in region.graph.nodes if n.op == "call_function"]
        assert calls[0].target is torch.ops.aten.mul.Tensor
        assert all("lowering" in node.meta for node in calls)
        searched, code = _lowering(bound)
        generic = _bind(
            _stage_floor_divided, _operands(), m_start=hl.constexpr(float("-inf"))
        )
        generic_searched, generic_code = _lowering(generic)
    assert searched and "'kind': 'helion_flash'" in code
    hook = [
        line.strip()
        for line in code.splitlines()
        if re.match(r"\s*flash_flex0s_div\w* = ", line)
    ]
    assert hook
    # (eager's kernel takes the remainder first; ``floor(x / y)`` has none)
    assert any(" % " in line for line in hook), hook
    assert not generic_searched
    assert re.search(r"v_\d+ = v_\d+ % v_\d+", generic_code)


@pytest.mark.parametrize(
    ("stage", "table", "conversion"),
    [
        pytest.param(
            _stage_float_as_byte,
            torch.full((256,), -1.0),
            r"cutlass\.Uint8\(cutlass\.Int32\(cutlass\.Float32\(\w+\)\)\) if "
            r"cute\.math\.abs\(cutlass\.Float32\(\w+\)\) < 2147483648\.0 else "
            r"cutlass\.Uint8\(255\) if cutlass\.Float32\(\w+\) >= "
            r"9\.223372036854776e\+18 else cutlass\.Uint8\(0\)",
            id="float-to-uint8",
        ),
        pytest.param(
            _stage_distance_as_uint64,
            None,
            r"cutlass\.Uint64\(cutlass\.Int64\(\w+\)\)",
            id="int32-to-uint64",
        ),
        pytest.param(
            _stage_int8_as_uint32,
            torch.full((256,), -5, dtype=torch.int8),
            r"cutlass\.Uint32\(cutlass\.Int32\(\w+\)\)",
            id="int8-to-uint32",
        ),
    ],
)
def test_the_hook_converts_as_the_kernels_statement_does(
    stage: Callable[..., torch.Tensor], table: torch.Tensor | None, conversion: str
) -> None:
    """A conversion in a stage is the hook's as it is the generic
    lowering's of the same stage (a start of -inf): through the type that
    makes it eager's (``dtypes.cute_cast_text``), where the DSL's direct
    conversion saturates a float on its way to uint8 and zero-extends a
    signed integer that it widens to an unsigned type. The predicate is
    all-partial on the host, so the hook decides every element."""
    with flash_env(), cpu_codegen():
        bound = _bind(stage, _operands(), table)
        searched, code = _lowering(bound)
        generic = _bind(stage, _operands(), table, m_start=hl.constexpr(float("-inf")))
        generic_searched, generic_code = _lowering(generic)
    assert searched and "'kind': 'helion_flash'" in code
    hook = re.findall(r"flash_flex\dm_convert_element_type\w* = (.+)", code)
    assert hook
    assert all(re.fullmatch(conversion, text) for text in hook), hook
    assert not generic_searched
    assert re.search(rf"v_\d+ = {conversion}", generic_code)


def test_natural_units_stage_keeps_the_trailing_factor_in_its_region() -> None:
    """``stage(q @ k / sqrt(d)) * log2(e)`` without a mask: the score
    region ends with the multiply into base-2 units (rounded per element,
    as in the kernel; folded into the exponent, the rounding of ``max *
    log2(e)`` would offset every probability once the stage's values are
    large), the plan's multiplier is 1, the walk is the dense one and no
    table is derived."""
    q, k, v = (torch.randn(1, 2, 256, 128, dtype=torch.bfloat16) for _ in range(3))
    with flash_env(), cpu_codegen():
        collapsed_attention_natural.reset()
        bound = collapsed_attention_natural.bind((q, k, v, stage_log_sigmoid))
        match, reasons = _match(bound)
        assert match is not None, reasons
        plan = match.plan
        walk = plan.kv_walk
        assert walk is not None and walk.derived and walk.trivial
        assert not plan.has_list_walk and plan.flex_envelope
        assert plan.score_region is not None and plan.mask_region is None
        assert plan.qk_scale_log2 == 1.0
        last = plan.score_region.output
        assert last.target is torch.ops.aten.mul.Tensor
        assert math.isclose(last.args[1], LOG2E, rel_tol=1e-6)
        searched, code = _lowering(bound)
    assert searched
    assert "'kind': 'helion_flash'" in code
    assert "flex_derived_tables" not in code


def test_queries_and_keys_of_different_lengths_and_grouped_queries() -> None:
    with flash_env(), cpu_codegen():
        tables = (
            torch.zeros(256, dtype=torch.int32),
            torch.ones(256, dtype=torch.int32),
        )
        bound = _bind(stage_key_interval, _operands(384, 256), *tables)
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert (match.q_seq, match.kv_seq) == (384, 256)
        assert "q_seq=384, kv_seq=256" in bound.to_code(_CONFIG)

        bound = _bind(stage_dilated_window, _operands(heads=4, kv_heads=2))
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert match.plan.kv_group == 2 and match.batch == 4


def test_mask_host_scalar_is_passed_to_the_host_predicate() -> None:
    """A module global the mask reads is a host scalar of the region: the
    device hook takes it as a kernel scalar and the derived tables' host
    predicate as an argument (so another value derives other tables)."""
    with flash_env(), cpu_codegen():
        bound = _bind(stage_global_window, _operands())
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert len(match.plan.host_scalars) == 1
        code = bound.to_code(_CONFIG)
    assert re.search(
        r"_helion_flash_flex_derived_tables\(q_view, _helion_flash_flex_mask_\w+, "
        r"\(\), \(\w+\.GLOBAL_WINDOW,\), key=",
        code,
    )
    assert re.search(
        r"def _helion_flash_flex_mask_\w+\(b_idx, h_idx, q_idx, kv_idx, host_scalar_0\):",
        code,
    )


@pytest.mark.parametrize(
    ("stage", "kwargs", "reason"),
    [
        pytest.param(
            _stage_causal, {}, "the attention matcher classifies", id="classified"
        ),
        pytest.param(_stage_identity, {}, "the attention matcher", id="dense"),
        pytest.param(stage_row_mean, {}, "non-pointwise op", id="reduction"),
        pytest.param(
            stage_dilated_window,
            {"m_start": hl.constexpr(0.0)},
            "start from values no fused body reproduces",
            id="finite-start-above-the-sentinel-bound",
        ),
        pytest.param(
            stage_dilated_window,
            {"m_start": SENTINEL},
            "start from values no fused body reproduces",
            id="runtime-start",
        ),
        pytest.param(
            _stage_score_only,
            {"m_start": hl.constexpr(-math.inf), "l_start": hl.constexpr(0.0)},
            "the running max starts at -inf",
            id="start-of-minus-infinity",
        ),
        pytest.param(
            stage_dilated_window,
            {"l_start": hl.constexpr(-1.0)},
            "the row sum starts at a value that is not positive",
            id="negative-start-sum",
        ),
        pytest.param(
            stage_table_bias,
            {"dtype": torch.bfloat16},
            "bf16 scores are not bounded above the sentinel",
            id="bf16-scores-without-a-bound",
        ),
    ],
)
def test_declined_stages_keep_their_lowering(
    stage: Callable[..., torch.Tensor], kwargs: dict[str, object], reason: str
) -> None:
    """A stage the attention matcher classifies keeps its dedicated plan;
    a stage that is not pointwise, and a start no fused body reproduces,
    keep the general path (the surface and the codegen detector decline
    together).  So does a start of ``-inf`` (on a row whose first KV tile
    holds no finite score the kernel's statements give NaN where the fused
    bodies give a softmax), and bf16 operands under a stage whose scores
    can lie below the sentinel (the bodies' accumulator could overflow
    there; the bounded ``log(sigmoid(s) + 1)`` on bf16 operands is fused,
    ``test_natural_units_stage_keeps_the_trailing_factor_in_its_region``)."""
    kwargs = dict(kwargs)
    operands = _operands(dtype=kwargs.pop("dtype", torch.float16))  # type: ignore[arg-type]
    tables = (torch.randn(1023), torch.ones(4)) if stage is stage_table_bias else ()
    with flash_env(), cpu_codegen():
        bound = _bind(stage, operands, *tables, **kwargs)  # type: ignore[arg-type]
        match, reasons = _match(bound)
        assert match is None
        assert reasons and reason in reasons[0]
        searched, code = _lowering(bound)
    classified = stage in (_stage_causal, _stage_identity)
    assert searched is classified
    assert ("'kind': 'helion_flash'" in code) is classified
    assert "flex_derived_tables" not in code


_STANDARD_SCALE = hl.constexpr(LOG2E / 8)


@pytest.mark.parametrize(
    ("kernel", "kv_effect", "root_effect", "rows", "qk_scale", "reason"),
    [
        pytest.param(
            _effects_kernel,
            _no_effect,
            _no_effect,
            hl.constexpr(256),
            _STANDARD_SCALE,
            None,
            id="plain",
        ),
        pytest.param(
            _effects_kernel,
            _count_tile,
            _no_effect,
            hl.constexpr(256),
            _STANDARD_SCALE,
            "the KV body has atomic_add",
            id="atomic-in-the-kv-body",
        ),
        pytest.param(
            _effects_kernel,
            _no_effect,
            _count_tile,
            hl.constexpr(256),
            _STANDARD_SCALE,
            "the root is not the Q tile",
            id="atomic-in-the-root",
        ),
        pytest.param(
            _effects_kernel,
            _no_effect,
            _no_effect,
            hl.constexpr(128),
            _STANDARD_SCALE,
            "the root is not the Q tile",
            id="root-over-half-the-rows",
        ),
        pytest.param(
            _effects_kernel,
            _no_effect,
            _no_effect,
            256,
            _STANDARD_SCALE,
            "the root is not the Q tile",
            id="runtime-scalar-root-extent",
        ),
        pytest.param(
            _int64_index_kernel,
            _no_effect,
            _no_effect,
            hl.constexpr(256),
            _STANDARD_SCALE,
            "index type is not int32",
            id="int64-index-type",
        ),
        pytest.param(
            _effects_kernel,
            _no_effect,
            _no_effect,
            hl.constexpr(256),
            hl.constexpr(float(2**30 + 384)),
            "the softmax scale is not 1 / sqrt(head_dim)",
            id="scale-that-is-not-the-softmax's",
        ),
    ],
)
def test_the_fused_body_is_the_whole_kernel(
    kernel: helion.Kernel[torch.Tensor],
    kv_effect: Callable[..., None],
    root_effect: Callable[..., None],
    rows: object,
    qk_scale: object,
    reason: str | None,
) -> None:
    """The fused body computes the softmax over every row of the operands
    and stores the output, nothing else: a kernel with an effect of its
    own in the KV body or the root, a root over part of the rows (or over
    a runtime scalar's worth of them, which nothing says is all), or an
    index type other than the int32 the regions evaluate keeps the general
    path.  So does a mask-only stage under a Q scale that is not the
    softmax's: the bodies fold the scale into the exponent, where the
    kernel rounds the scaled scores first."""
    ids = torch.zeros(256, dtype=torch.int32)
    kernel.reset()
    with flash_env(), cpu_codegen():
        bound = kernel.bind((*_operands(), ids, kv_effect, root_effect, rows, qk_scale))
        match, reasons = _match(bound)
        assert bound.config_spec.cute_flash_search_enabled is (reason is None)
    if reason is None:
        assert match is not None, reasons
    else:
        assert match is None
        assert reasons and reason in reasons[0]


@helion.kernel(backend="cute", static_shapes=True)
def _attention_base_e(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    stage: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """The collapsed template in natural units throughout: ``torch.exp`` of
    the centred scores, the sentinel start."""
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    sm_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), q_view.size(1)]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(n_dim):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * sm_scale, kt.transpose(1, 2), torch.float32)
            qk = stage(
                qk,
                tile_b.index[:, None, None],
                tile_m.index[None, :, None],
                tile_n.index[None, None, :],
                q_in,
                q_in,
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc * alpha[:, :, None], p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


def test_a_score_transform_under_torch_exp_is_declined() -> None:
    """``exp(score - max)`` converts to base 2 after the centring.  A
    mask-only stage carries that as the plan's multiplier, like the
    dedicated plans; a score transform is declined: as the multiplier the
    conversion is off by the rounding of ``max * log2(e)`` once the stage
    makes the scores large, and as a multiply of the region it would round
    each score where the kernel rounds none."""
    with flash_env(), cpu_codegen():
        _attention_base_e.reset()
        bound = _attention_base_e.bind((*_operands(), stage_dilated_window))
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert match.plan.scale_peeled
        assert math.isclose(match.plan.qk_scale_log2, LOG2E / 8, rel_tol=1e-6)
        _attention_base_e.reset()
        bound = _attention_base_e.bind((*_operands(), _stage_score_only))
        match, reasons = _match(bound)
        assert match is None
        assert "a score transform under torch.exp" in reasons[0]


@helion.kernel(backend="cute", static_shapes=True)
def _attention_unscaled(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    stage: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """The collapsed template over raw ``q @ k^T`` scores: no scale on Q,
    the sentinel start."""
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), q_view.size(1)]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(n_dim):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), torch.float32)
            qk = stage(
                qk,
                tile_b.index[:, None, None],
                tile_m.index[None, :, None],
                tile_n.index[None, None, :],
                q_in,
                q_in,
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc * alpha[:, :, None], p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


@pytest.mark.parametrize("stage", [stage_dilated_window, _stage_score_only])
def test_unscaled_scores_under_a_stage_keep_their_lowering(
    stage: Callable[..., torch.Tensor],
) -> None:
    """Raw ``q @ k^T`` scores are the attention matcher's unscaled form (an
    implicit scale of 1.0, with the ``bmm`` as the score root, as for a
    scale on Q).  The collapsed envelope takes a scale on Q: under a stage
    the attention matcher does not classify, a mask or a score transform,
    the unscaled kernel keeps the generic lowering."""
    with flash_env(), cpu_codegen():
        _attention_unscaled.reset()
        bound = _attention_unscaled.bind((*_operands(), stage))
        match, reasons = _match(bound)
        assert match is None
        assert "not the bmm form with the scale on Q" in reasons[0]
        assert not bound.config_spec.cute_flash_search_enabled


def _stage_fp16_scores(
    qk: torch.Tensor, b_idx: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
) -> torch.Tensor:
    """Scores the stage narrows to fp16 (the template's ``* log2(e)``
    keeps them there)."""
    return qk.to(torch.float16)


def test_a_stage_whose_scores_are_not_fp32_is_declined() -> None:
    """The kernel's trailing ``* log2(e)`` becomes the score region's last
    multiply, in the fp32 the bodies compute scores in; a stage that hands
    it another dtype keeps the general path."""
    q, k, v = (torch.randn(1, 2, 256, 128, dtype=torch.float16) for _ in range(3))
    with flash_env(), cpu_codegen():
        collapsed_attention_natural.reset()
        bound = collapsed_attention_natural.bind((q, k, v, _stage_fp16_scores))
        match, reasons = _match(bound)
    assert match is None
    assert "the stage's scores are not fp32" in reasons[0]


def _stage_first_tile_hidden(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    return torch.where((kv_idx >= 128) & (q_idx % 2 == 0), qk, float("-inf"))


def _stage_int64_threshold(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    keep = (kv_idx.to(torch.int64) < 2**32 + 128) & (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


def _stage_threshold_at_the_int32_edge(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    keep = (kv_idx >= -2147483520) & (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


def _stage_negated_key_at_the_int32_edge(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    keep = (-kv_idx <= 2147483520) & (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


@pytest.mark.parametrize(
    ("stage", "hoisted"),
    [
        (_stage_first_tile_hidden, True),
        (_stage_int64_threshold, False),
        (_stage_threshold_at_the_int32_edge, False),
        (_stage_negated_key_at_the_int32_edge, False),
    ],
    ids=[
        "tile-aligned-threshold",
        "int64-comparison",
        "offset-that-wraps-with-the-base",
        "negated-key-offset-that-wraps-with-the-base",
    ],
)
def test_hook_hoists_a_key_comparison_only_within_int32(
    stage: Callable[..., torch.Tensor], hoisted: bool
) -> None:
    """The hook evaluates ``kv_idx + c <op> 0`` once per tile where the
    threshold is tile-aligned, as ``Int32(base + c)``.  That is the
    kernel's comparison only for int32 operands whose ``base + c`` cannot
    wrap; an int64 comparison, or an offset that reaches the int32 limit
    once the last tile's base is added (whichever side the key is on), is
    not hoisted."""
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage, _operands(256, 512)))
        assert match is not None, reasons
        plan = match.plan
        assert plan.mask_region is not None
        info = _Analyzer(plan, 32, (1, 1, 256, 512)).analyze(plan.mask_region, "m")
    roles = [meta.role for meta in info.nodes.values()]
    assert ("kvcmp" in roles) is hoisted


def _stage_sum_that_wraps(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """``kv_idx + c`` wraps from key 128 on (``c = 2**31 - 128``), so odd
    rows see the first 128 keys alone; with the ``c`` cancelled the
    comparison would be ``kv_idx >= 0``."""
    keep = ((kv_idx + 2147483520) >= 2147483520) | (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


def _stage_sum_inside_int32(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    keep = ((kv_idx + 1024) >= 1280) | (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


@pytest.mark.parametrize(
    ("stage", "affine"),
    [(_stage_sum_inside_int32, True), (_stage_sum_that_wraps, False)],
    ids=["sum-inside-int32", "sum-that-wraps"],
)
def test_an_affine_form_stands_only_where_the_kernels_sum_cannot_wrap(
    stage: Callable[..., torch.Tensor], affine: bool
) -> None:
    """The hook's analysis carries ``kv_idx + c`` as an affine form of the
    coordinates, which is exact integer algebra; the kernel's int32 sum
    wraps.  The form stands while its interval over the coordinate bounds
    fits the node's dtype: then the comparison is hoisted per tile.  A sum
    that can wrap keeps its element-wise value (which wraps as the
    kernel's does), and no keep word is built from it."""
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage, _operands(256, 512)))
        assert match is not None, reasons
        plan = match.plan
        assert plan.mask_region is not None
        info = _Analyzer(plan, 32, (1, 1, 256, 512)).analyze(plan.mask_region, "m")
    (total,) = [
        meta
        for node, meta in info.nodes.items()
        if node.op == "call_function" and node.target is torch.ops.aten.add.Tensor
    ]
    assert (total.affine is not None) is affine
    assert total.irange == ((1024, 1535) if affine else (-(2**31), 2**31 - 1))
    roles = [meta.role for meta in info.nodes.values()]
    assert ("kvcmp" in roles) is affine


def test_a_mask_only_stage_centres_its_rows_before_it_scales() -> None:
    """A mask-only stage has the softmax's multiplier peeled into the plan.
    Its exp2 pass subtracts the row max first and scales the difference
    (``centre_first``), so the largest score of a row sits at exactly 0 at
    any magnitude, as in the kernel's ``qk - m``: the pair body's chunked
    softmax and the pair-hosted walk both render the unscaled max.  A
    score region's multiplier is 1 and keeps the single FMA."""
    with flash_env(), cpu_codegen():
        bound = _bind(stage_dilated_window, _operands(256, 512))
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert match.plan.centre_before_scale and match.plan.scale_peeled
        fa4 = bound.to_code(_CONFIG)
        pair = bound.to_code(
            helion.Config(
                block_sizes=[1, 128, 128], cute_flash_pipeline_family="ws_2cta"
            )
        )
        resident = bound.to_code(
            helion.Config(block_sizes=[1, 128, 128], cute_flash_s_resident=True)
        )
        scored = _bind(stage_table_bias, _operands(), torch.randn(1023), torch.ones(4))
        scored_match, reasons = _match(scored)
        assert scored_match is not None, reasons
        assert not scored_match.plan.centre_before_scale
        scored_code = scored.to_code(_CONFIG)
    for code in (fa4, pair, resident):
        assert "flash_minus_max_scale = 0.0 - flash_row_max_safe\n" in code
        assert "flash_row_max_safe) * _flash_scale_log2" not in code
        assert "centre_first=True" in code
    assert "fa4_disc_exp_convert_store" in fa4 and "exp2_split_inplace" in pair
    assert "fa4_disc_resident_" in resident
    assert "centre_first" not in scored_code
    assert (
        "flash_minus_max_scale = (0.0 - flash_row_max_safe) * _flash_scale_log2"
        in scored_code
    )


def test_a_guarded_walk_hands_the_device_guarded_tables() -> None:
    """A mask that loads a table: the launch passes the guard of the
    derived tables to the item words the device reads (and to the host
    flags, which then never promise full lists); where the device builds
    its bitmasks from the four tables themselves, those go through the
    guard.  A mask of the coordinates has nothing to guard, and a table of
    the score region alone is no input of the walk."""
    ids = torch.zeros(256, dtype=torch.int32)
    persistent = helion.Config(block_sizes=[1, 128, 128], cute_flash_persistent=True)
    registers = helion.Config(
        block_sizes=[1, 128, 128], cute_flash_flex_item_words=False
    )
    with flash_env(), cpu_codegen():
        bound = _bind(stage_document, _operands(), ids)
        words = bound.to_code(persistent)
        raw = bound.to_code(registers)
        plain = _bind(stage_dilated_window, _operands()).to_code(persistent)
        scored = _bind(
            stage_table_bias, _operands(), torch.randn(1023), torch.ones(4)
        ).to_code(_CONFIG)
    guard = "guard=_flash_flex_derived[4])"
    assert words.count(guard) == 2
    for helper in ("item_words", "item_flags"):
        assert re.search(
            rf"_helion_flash_flex_{helper}\([^()]*{re.escape(guard)}", words
        )
    # (The item order is an order: no guard.)
    assert re.search(r"_helion_flash_flex_item_table\([^()]*num_kv=2\)", words)
    assert "flex_guarded_table" not in words
    # The register bitmasks: no item words, the four tables guarded.
    assert "_helion_flash_flex_item_words(" not in raw
    for index in range(4):
        assert f"_helion_flash_flex_guarded_table(_flash_flex_derived, {index})" in raw
    assert "guard=" not in plain and "flex_guarded_table" not in plain
    # The score region's two tables are not passed to the walk.
    assert re.search(
        r"_helion_flash_flex_derived_tables\(q_view, _helion_flash_flex_mask_\w+, "
        r"\(\), \(\), key=",
        scored,
    )
    assert "guard=" not in scored


def test_a_trailing_factor_of_its_own_stays_in_the_stage() -> None:
    """Only ``log2(e)`` is peeled into the softmax multiplier (the bodies
    fold that into the exponent); any other trailing multiply is part of
    the score region, which rounds it per element as the kernel does."""
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage_scaled_after_the_mask, _operands()))
        assert match is not None, reasons
        plan = match.plan
        assert plan.qk_scale_log2 == 1.0 and not plan.scale_peeled
        assert plan.score_region is not None and plan.mask_region is None
        targets = [
            node.target
            for node in plan.score_region.graph.nodes
            if node.op == "call_function"
        ]
        assert targets.count(torch.ops.aten.mul.Tensor) == 2


def _stage_cancelling(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Bounded in exact arithmetic (by 0), not in fp32: ``x + 2**26`` drops
    ``x``, so every score is ``-2**101``."""
    x = torch.sigmoid(qk) + 1.0
    return (((x + 2.0**26) - 2.0**26) - 1.0) * 2.0**101


def _stage_cancelling_in_bf16(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """The same loss at bf16's precision: ``x + 1024`` drops ``x`` in bf16,
    not in fp32."""
    x = torch.sigmoid(qk.to(torch.bfloat16)) + 1.0
    return (((x + 1024.0) - 1024.0) - 1.0) * 2.0**101 + qk * 0.0


def test_bf16_scores_need_a_bound_that_holds_in_fp32() -> None:
    """bf16 operands are fused only when no score can lie below the
    sentinel (the bodies' accumulator could overflow there).  The bound is
    interval arithmetic in fp32 over the fp32 nodes of the region:
    ``log(sigmoid(s) + 1)`` has one, a transform whose bound a cancellation
    loses in fp32, or in a narrower dtype it computes in, has none."""
    operands = _operands(dtype=torch.bfloat16)
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(_stage_score_only, operands))
        assert match is not None, reasons
        match, reasons = _match(_bind(_stage_cancelling, operands))
        assert match is None
        assert "bf16 scores are not bounded above the sentinel" in reasons[0]
        match, reasons = _match(_bind(_stage_cancelling_in_bf16, operands))
        assert match is None
        assert "bf16 scores are not bounded above the sentinel" in reasons[0]
        # fp16 values cannot overflow the accumulator.  The stage amplifies
        # its scores to the sentinel's size all the same.
        match, reasons = _match(_bind(_stage_cancelling, _operands()))
        assert match is None
        assert "the scores can reach the sentinel" in reasons[0]
        # A bounded activation of bf16 scores is taken where the stage only
        # makes them smaller on the way (the first case above).  One that
        # amplifies them and adds a table first can pass the fp32 maximum
        # for the kernel's score and not for the bodies', or the reverse
        # (-1 for one and 1 for the other).
        match, reasons = _match(
            _bind(_stage_capped_after_an_overflow, operands, torch.zeros(256))
        )
        assert match is None
        assert "the scores can reach the sentinel" in reasons[0]


def test_splits_render_unsplit_from_a_sentinel_start() -> None:
    """The split renders merge partial statistics that each started from
    ``-inf``; the sentinel is reproduced by the unsplit normalizer, so a
    config that asks for a split KV walk renders the unsplit one."""
    split = helion.Config(
        block_sizes=[1, 128, 128],
        cute_flash_pipeline_family="fa4",
        cute_flash_kv_split=2,
    )
    with flash_env(), cpu_codegen():
        code = _bind(stage_dilated_window, _operands(512, 512)).to_code(split)
        assert "sentinel_row_sum(" in code
        assert "flex_split_workspace" not in code


def _host_mask(
    stage: Callable[..., torch.Tensor], *tables: torch.Tensor, n_dim: int = 256
) -> tuple[Callable[..., torch.Tensor], str]:
    """The stage's mask region as the host function the generated module
    holds, and its key."""
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage, _operands(256, n_dim), *tables))
        assert match is not None, reasons
        rendered = flex_host_mask_source(match.plan, "host_mask")
    assert rendered is not None
    namespace: dict[str, object] = {"torch": torch}
    exec(rendered.source, namespace)
    return namespace[rendered.name], rendered.key  # type: ignore[return-value]


def _coordinates(
    batch: int, m_dim: int, n_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.arange(batch, dtype=torch.int32).view(-1, 1, 1),
        torch.zeros((1, 1, 1), dtype=torch.int32),
        torch.arange(m_dim, dtype=torch.int32).view(1, -1, 1),
        torch.arange(n_dim, dtype=torch.int32).view(1, 1, -1),
    )


def test_host_mask_is_the_stages_predicate() -> None:
    """The rendered function evaluates the kernel's own ATen statements over
    broadcast coordinates; its key is the same for every render."""
    mask, key = _host_mask(stage_dilated_window)
    b, h, q, kv = _coordinates(1, 300, 200)
    diff = (q - kv).abs()
    assert torch.equal(mask(b, h, q, kv), (diff <= 96) & (diff % 2 == 0))
    assert _host_mask(stage_dilated_window)[1] == key

    ids = torch.randint(0, 5, (256,), dtype=torch.int32).sort().values
    mask, document_key = _host_mask(stage_document, ids)
    b, h, q, kv = _coordinates(1, 256, 256)
    expected = (ids[q.long()] == ids[kv.long()]) & (q >= kv)
    assert torch.equal(mask(b, h, q, kv, ids), expected)
    assert document_key != key
    # An index past the table reads its nearest entry instead of faulting.
    b, h, q, kv = _coordinates(1, 300, 256)
    assert mask(b, h, q, kv, ids).shape == (1, 300, 256)

    # A host scalar that indexes a table is a Python number on the host.
    # A negative one counts from the end of its dimension, as the kernel's
    # statement does; outside the table it reads 0 (here: a bound of 0),
    # like the hook.
    bounds = torch.stack([torch.zeros(256), torch.arange(256)]).to(torch.int32)
    mask, _ = _host_mask(stage_global_row, bounds)
    b, h, q, kv = _coordinates(1, 256, 256)
    assert torch.equal(mask(b, h, q, kv, bounds, 1), q >= kv)
    assert mask(b, h, q, kv, bounds, 0).all()
    assert mask(b, h, q, kv, bounds, 7).all()
    assert torch.equal(mask(b, h, q, kv, bounds, -1), q >= kv)
    assert mask(b, h, q, kv, bounds, -2).all()
    assert mask(b, h, q, kv, bounds, -3).all()
    # The hook takes the scalar as an int32: 2**32 + 1 is row 1 there.
    assert torch.equal(mask(b, h, q, kv, bounds, 2**32 + 1), q >= kv)

    # Constants of the predicate are fills beside the coordinates.
    mask, _ = _host_mask(stage_select_window)
    b, h, q, kv = _coordinates(1, 256, 256)
    width = torch.where(q < 128, 16, 200)
    assert torch.equal(mask(b, h, q, kv), (q - kv).abs() <= width)


def test_host_mask_reads_a_table_like_the_device_hook() -> None:
    """A tile the host finds full or empty never runs the hook, so the host
    function gives the hook's values where the kernel leaves them open: an
    index the hook does not prove inside its table reads 0 outside it."""
    b, h, q, kv = _coordinates(1, 256, 256)
    marks = torch.ones(256, dtype=torch.bool)
    marks[40:60] = False
    mask, _ = _host_mask(stage_rows_ahead, marks)
    visible = torch.cat([marks[64:], torch.zeros(64, dtype=torch.bool)])
    assert torch.equal(mask(b, h, q, kv, marks), visible.view(1, -1, 1) & (kv >= 0))

    # The hook reads a table at the index as an int32, and so does the host
    # (torch gathers with int32 / int64 tensors alone).
    ids = torch.randint(0, 5, (256,), dtype=torch.int32).sort().values
    mask, _ = _host_mask(stage_narrow_index, ids)
    expected = (ids[q.long()] == ids[kv.long()]) & (q >= kv)
    assert torch.equal(mask(b, h, q, kv, ids), expected)

    # A conversion that wraps is no affine form of the coordinate: key
    # ``k`` reads entry ``k % 256``, on the host and (as a gather the hook
    # guards, not a run of the table at ``kv_idx``) on the device.
    flags = torch.zeros(512, dtype=torch.bool)
    flags[0:256:2] = True
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage_wrapped_flags, _operands(256, 512), flags))
        assert match is not None, reasons
        (buffer,) = match.plan.aux_buffers
        assert buffer.index_class == "general"
    mask, _ = _host_mask(stage_wrapped_flags, flags, n_dim=512)
    b, h, q, kv = _coordinates(1, 256, 512)
    expected = flags[(kv % 256).long()] & (q >= 0)
    assert torch.equal(mask(b, h, q, kv, flags), expected)

    # A rank-0 table is its one element.
    width = torch.tensor(40, dtype=torch.int32)
    mask, _ = _host_mask(stage_scalar_table_window, width)
    assert torch.equal(mask(b, h, q, kv, width), (q - kv).abs() <= 40)


def _stage_last_row(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A gather whose leading index is a negative literal: the last row of
    a ``[rows, N]`` table of per-key bounds."""
    return torch.where(q_idx >= hl.load(t0, [-1, kv_idx]), qk, float("-inf"))


def test_a_negative_scalar_index_counts_from_the_end() -> None:
    """The kernel's statement counts a negative literal or host scalar from
    the end of its dimension, as eager does, and so do the region (a
    literal), the hook and the host predicate (a host scalar); they read 0
    there before."""
    bounds = torch.stack([torch.zeros(256), torch.arange(256)]).to(torch.int32)
    b, h, q, kv = _coordinates(1, 256, 256)
    mask, _ = _host_mask(_stage_last_row, bounds)
    assert torch.equal(mask(b, h, q, kv, bounds), q >= kv)
    with flash_env(), cpu_codegen():
        literal = _bind(_stage_last_row, _operands(), bounds).to_code(_CONFIG)
        scalar = _bind(stage_global_row, _operands(), bounds).to_code(_CONFIG)
    assert re.search(r"m_load\w*_i0 = cutlass\.Int32\(1\)\n", literal)
    assert re.search(
        r"(\w+_i0) = cutlass\.Int32\(cutlass\.select_\(\1_s < cutlass\.Int32\(0\), "
        r"\1_s \+ cutlass\.Int32\(2\), \1_s\)\)",
        scalar,
    )


def _stage_filled(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Constants written as ``hl.full``, in the mask and in the transform."""
    ahead = q_idx + hl.full([], 5, dtype=torch.int32)
    return torch.where(
        ahead >= kv_idx, qk + hl.full([], 0.5, dtype=torch.float32), float("-inf")
    )


def test_a_fill_in_a_stage_is_a_literal_of_the_hook() -> None:
    """The region builder takes ``hl.full`` as it takes ``aten.full``; the
    hook had a literal for the second alone and refused the kernel after
    the fused body was chosen."""
    with flash_env(), cpu_codegen():
        bound = _bind(_stage_filled, _operands())
        match, reasons = _match(bound)
        assert match is not None, reasons
        code = bound.to_code(_CONFIG)
    assert "'kind': 'helion_flash'" in code
    assert "= cutlass.Float32(0.5)\n" in code


_FILL_WINDOW = 40


def _stage_filled_by_a_host_scalar(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A fill whose value is a module global, a host scalar."""
    width = hl.full([], _FILL_WINDOW, dtype=torch.int32)
    return torch.where(torch.abs(q_idx - kv_idx) <= width, qk, float("-inf"))


def test_a_fill_of_a_host_scalar_is_not_captured() -> None:
    """The region builder does not collect a fill's value, so a host scalar
    there is no input of the region: the bind raised ``KeyError`` for it.
    Such a stage keeps the generic lowering."""
    with flash_env(), cpu_codegen():
        bound = _bind(_stage_filled_by_a_host_scalar, _operands())
        match, reasons = _match(bound)
        assert match is None
        assert "a fill whose value is not a literal" in reasons[0]
        searched, code = _lowering(bound)
    assert not searched and "'kind': 'helion_flash'" not in code


_ELSE_VALUE = float("-inf")
_BIAS_VALUE = 0.5


def _stage_selecting_a_host_scalar(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """``torch.where`` wraps its scalar operand, a module global here, in
    ``scalar_tensor``."""
    return torch.where(q_idx + 3 >= kv_idx, qk, _ELSE_VALUE)


def _stage_filling_with_a_host_scalar(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """``masked_fill`` wraps its value in ``scalar_tensor`` too."""
    kept = torch.where(q_idx + 3 >= kv_idx, qk, float("-inf"))
    return kept.masked_fill(q_idx > kv_idx, _BIAS_VALUE)


@pytest.mark.parametrize(
    "stage", [_stage_selecting_a_host_scalar, _stage_filling_with_a_host_scalar]
)
def test_a_scalar_tensor_of_a_host_scalar_is_not_captured(
    stage: Callable[..., torch.Tensor],
) -> None:
    """The hook renders a ``scalar_tensor`` as a typed literal, so one that
    wraps a host scalar was refused after the fused body was chosen
    (``non-constant fill value host_scalar_0``) and the kernel did not
    compile.  Such a stage keeps the generic lowering."""
    with flash_env(), cpu_codegen():
        bound = _bind(stage, _operands())
        match, reasons = _match(bound)
        assert match is None
        assert "a scalar_tensor whose value is not a literal" in reasons[0]
        searched, code = _lowering(bound)
    assert not searched and "'kind': 'helion_flash'" not in code


def _stage_below_a_bf16_fill(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """257 in bf16 is 256: no key is below it."""
    bound = hl.full([], 257, dtype=torch.bfloat16)
    return torch.where(kv_idx + 256 < bound, qk, float("-inf"))


def _stage_below_an_int8_fill(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """300 in int8 is 44."""
    return torch.where(kv_idx < hl.full([], 300, dtype=torch.int8), qk, float("-inf"))


def test_a_fill_is_its_value_in_its_dtype() -> None:
    """The hook's index analysis read the integer a fill was written with,
    whatever its dtype: 257 for a bf16 fill, which holds 256, and 300 for
    an int8 fill, which holds 44.  A float fill is no integer constant (the
    comparison is the element's own, in bf16) and an integer fill wraps."""
    with flash_env(), cpu_codegen():
        rounded = _bind(_stage_below_a_bf16_fill, _operands()).to_code(_CONFIG)
        wrapped = _bind(_stage_below_an_int8_fill, _operands()).to_code(_CONFIG)
    assert "'kind': 'helion_flash'" in rounded and "'kind': 'helion_flash'" in wrapped
    assert re.search(
        r"(\w+_lt)_t1 = cutlass\.BFloat16\(257\)\n\s*\1 = operator\.lt\(", rounded
    )
    assert "cutlass.Int32(44)" in wrapped and "Int32(300)" not in wrapped
    # The host predicate reads the same 44 (``torch.full`` raises for 300).
    mask, _ = _host_mask(_stage_below_an_int8_fill)
    b, h, q, kv = _coordinates(1, 256, 256)
    assert torch.equal(mask(b, h, q, kv), kv < 44)


def _stage_wide_quotient(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """An int64 quotient by a divisor past int32: 0 for every key."""
    bias = (kv_idx.to(torch.int64) // (2**32 + 128)).to(torch.float32)
    return torch.where(q_idx >= kv_idx, qk + bias, float("-inf"))


def _stage_wide_remainder(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """An int64 remainder by a modulus past int32: the key itself."""
    keep = (kv_idx.to(torch.int64) % (2**32 + 128)) < 200
    return torch.where(keep, qk, float("-inf"))


@pytest.mark.parametrize("stage", [_stage_wide_quotient, _stage_wide_remainder])
def test_a_divisor_past_int32_is_no_int32_literal(
    stage: Callable[..., torch.Tensor],
) -> None:
    """The tile-uniform forms of ``kv_idx // c`` and ``kv_idx % c`` write
    ``c`` as an ``Int32`` literal, which the DSL wraps: ``2**32 + 128``
    would divide by 128.  Such a divisor keeps the element's own int64
    operation."""
    with flash_env(), cpu_codegen():
        code = _bind(stage, _operands()).to_code(_CONFIG)
    assert "'kind': 'helion_flash'" in code
    assert "4294967424" in code
    assert "cutlass.Int32(4294967424)" not in code


def _stage_residue_under_a_tile_bound(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A residue of the key against a bound of the key's tile."""
    return torch.where((kv_idx % 8) < (kv_idx // 128 + 1), qk, float("-inf"))


def test_a_residue_word_is_placed_with_its_bound() -> None:
    """The residue ``kv_idx % 8`` is the same for every tile, its bound
    ``kv_idx // 128 + 1`` is the tile's: the word built from the bound is
    computed after the bound, inside the KV loop, where it was read in the
    item's prelude ahead of its definition."""
    with flash_env(), cpu_codegen():
        code = _bind(_stage_residue_under_a_tile_bound, _operands()).to_code(_CONFIG)
    defined = re.search(r"\n\s*(flash_flex0m_add\w*) = flash_flex0m_div", code)
    assert defined is not None
    read = code.index(f"_cute_flex_lane_below(cutlass.Int32({defined.group(1)})")
    assert defined.start() < read


def _stage_shifted_difference(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Two loads of one table at two key offsets."""
    return qk + (hl.load(t0, [kv_idx + 4]) - hl.load(t0, [kv_idx]))


def test_loads_at_two_key_offsets_read_two_runs() -> None:
    """Loads of one table share a fetched run when they read the same
    entries.  The run starts at the key index's offset, which the key of a
    run left out: ``t[kv_idx + 4] - t[kv_idx]`` read one run twice and the
    bias cancelled."""
    table = torch.zeros(260, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        code = _bind(_stage_shifted_difference, _operands(), table).to_code(_CONFIG)
    values = dict(
        re.findall(r"(flash_flex0s_load\w*) = cutlass\.Float32\(.*?(\w+_vec)\[", code)
    )
    assert len(values) == 2 and len(set(values.values())) == 2, values


def test_a_predicate_the_host_cannot_evaluate_lists_every_tile() -> None:
    """A gather indexed by a loaded value that no coordinate varies is a
    0-d device tensor on the host, which torch would read back to index
    with: the region is not rendered and every tile is partial (the hook
    decides every element)."""
    selector = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    bounds = torch.stack([torch.zeros(256), torch.arange(256)]).to(torch.int32)
    with flash_env(), cpu_codegen():
        bound = _bind(stage_selected_bound, _operands(), selector, bounds)
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert flex_host_mask_source(match.plan, "host_mask") is None
        code = bound.to_code(_CONFIG)
    # The lists hold every tile whatever the tables hold: the call passes
    # none, so one cache entry per geometry serves every such kernel and no
    # launch replaces it.
    assert (
        "_helion_flash_flex_derived_tables(q_view, None, (), (), key='all-partial'"
        in code
    )


def _brute_force(
    keep: torch.Tensor, q_seq: int, kv_seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(partial, full)`` tile membership of a ``[B, q_seq, kv_seq]`` mask."""
    rows, cols = -(-q_seq // 128), -(-kv_seq // 128)
    part = torch.zeros((keep.shape[0], rows, cols), dtype=torch.bool)
    full = torch.zeros_like(part)
    for row in range(rows):
        for col in range(cols):
            tile = keep[:, row * 128 : (row + 1) * 128, col * 128 : (col + 1) * 128]
            whole = tile.shape[1:] == (128, 128)
            every = tile.flatten(1).all(dim=1) & whole
            full[:, row, col] = every
            part[:, row, col] = tile.flatten(1).any(dim=1) & ~every
    return part, full


def _membership(count: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``[B, R, num_kv]`` membership of BlockMask-format tables."""
    batch, _, rows, num_kv = index.shape
    dense = torch.zeros((batch, rows, num_kv), dtype=torch.bool)
    for b in range(batch):
        for row in range(rows):
            members = index[b, 0, row, : int(count[b, 0, row])]
            dense[b, row, members.long()] = True
    return dense


@pytest.mark.parametrize(
    ("q_seq", "kv_seq", "batch"),
    [(512, 512, 1), (384, 256, 1), (300, 200, 1), (256, 384, 3)],
    ids=["square", "rectangular", "ragged", "per-batch-head"],
)
def test_derived_tables_are_the_exact_tile_membership(
    q_seq: int, kv_seq: int, batch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty tiles are in neither list, tiles every row sees whole are full
    (a ragged last tile never is), the rest partial; chunked evaluation
    (here two query tiles at a time at most) gives the same tables."""
    monkeypatch.setattr(flash_flex, "_FLEX_DERIVED_CHUNK_ELEMS", 2 * 128 * kv_seq)
    like = torch.zeros(1)
    widths = torch.tensor([40, 130, 300], dtype=torch.int32)[:batch]

    def mask_fn(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        # Whole tiles below the block diagonal, a band around the diagonal.
        return (kv // 128 < q // 128) | ((q - kv).abs() <= widths[b.long()])

    part_cnt, part_idx, full_cnt, full_idx, guard = flex_derived_tables(
        like,
        mask_fn,
        key=f"exact-{q_seq}-{kv_seq}",
        q_seq=q_seq,
        kv_seq=kv_seq,
        batch=batch,
    )
    # (No tensor to compare: a predicate of the coordinates has no guard.)
    assert guard is None
    rows, num_kv = -(-q_seq // 128), -(-kv_seq // 128)
    assert part_cnt.shape == full_cnt.shape == (batch, 1, rows)
    assert part_idx.shape == full_idx.shape == (batch, 1, rows, num_kv)
    assert part_cnt.dtype == part_idx.dtype == torch.int32
    b, h, q, kv = _coordinates(batch, q_seq, kv_seq)
    part, full = _brute_force(mask_fn(b, h, q, kv), q_seq, kv_seq)
    assert torch.equal(_membership(part_cnt, part_idx), part)
    assert torch.equal(_membership(full_cnt, full_idx), full)
    assert full.any() and part.any()
    assert (q_seq, kv_seq) != (512, 512) or not (full | part).all()


def test_a_predicate_that_computes_a_float_is_not_captured() -> None:
    """A predicate decides what a row attends, so its value at a threshold
    has to be the kernel's, and a float the hook computes is the kernel's
    only up to the last bits another expression of the same operations can
    differ in.  A mask that computes a float (here the remainder of an
    fp64 table entry) keeps the generic lowering."""
    table = torch.zeros(256, dtype=torch.float64)
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage_odd_entries, _operands(), table))
    assert match is None
    assert any("the mask predicate computes a float" in reason for reason in reasons)


def _stage_computed_float_mask_then_scaled(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A mask on a computed float under a trailing factor of its own: the
    whole ``where`` is the score region."""
    keep = torch.tanh(hl.load(t0, [kv_idx])) > 0
    return torch.where(keep, qk, float("-inf")) * 1.5


def _stage_computed_float_branch(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform that branches on a computed float."""
    return torch.where(torch.tanh(hl.load(t0, [kv_idx])) > 0, qk + 1.0, qk)


def _stage_computed_float_rounded(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform that rounds a computed float."""
    return qk + torch.floor(hl.load(t0, [kv_idx]) * 3.0)


def _stage_computed_float_truth(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform that adds whether a computed float is zero."""
    return qk + torch.logical_not(torch.tanh(hl.load(t0, [kv_idx]))).float()


def _stage_branch_on_the_score(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform that branches on the score itself."""
    return torch.where(qk > 0.0, qk, 0.5 * qk)


def _stage_score_floor_divided(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Steps of the score: ``(qk // 0.1) * 0.125``."""
    return torch.where(q_idx >= kv_idx, (qk // 0.1) * 0.125, float("-inf"))


def _stage_threshold_on_the_score(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A mask that reads the score, beside a score transform."""
    return torch.where(qk > 0.18032, qk + 1.0, float("-inf"))


def _stage_branch_on_a_loaded_float(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform that branches on a loaded float and computes
    floats only in its branches."""
    raised = torch.maximum(qk, 0.5 * qk)
    return torch.where(hl.load(t0, [kv_idx]) > 0.25, raised + 1.0, raised)


@pytest.mark.parametrize(
    "stage",
    [
        _stage_computed_float_mask_then_scaled,
        _stage_computed_float_branch,
        _stage_computed_float_rounded,
        _stage_computed_float_truth,
    ],
    ids=["mask-under-a-factor", "branch", "rounding", "logical-not"],
)
def test_a_score_stage_that_jumps_on_a_computed_float_is_not_captured(
    stage: Callable[..., torch.Tensor],
) -> None:
    """A score region's float math is the stage's value where the stage is
    continuous.  A jump (a comparison, a logical op, a ``where`` condition,
    a rounding) of a float the stage computed turns its last ulp into
    another branch, so such a stage keeps the generic lowering, in the
    score region as in the mask region."""
    table = torch.zeros(256, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        match, reasons = _match(_bind(stage, _operands(), table))
    assert match is None
    assert any("a jump of a computed float" in reason for reason in reasons)


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        (_stage_branch_on_the_score, "a jump of a computed float"),
        (_stage_score_floor_divided, "a jump of a computed float"),
        (_stage_threshold_on_the_score, "the mask predicate reads the score"),
    ],
    ids=["branch", "floor-division", "mask-beside-a-transform"],
)
def test_a_stage_that_jumps_on_the_score_is_not_captured(
    stage: Callable[..., torch.Tensor], reason: str
) -> None:
    """The fused bodies scale the fp32 product of the unscaled operands
    where the kernel rounds ``q * scale`` to fp16 first, so their score is
    not the kernel's bits: with D = 64 and one component of Q and K at 1,
    the kernel's score is 0.18029785 and the bodies' 0.18033688, on the two
    sides of the threshold of the third stage.  A comparison, a ``where``
    condition, a floor division or a mask that reads the score keeps the
    generic lowering."""
    table = torch.zeros(256, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        bound = _bind(stage, _operands(), table)
        match, reasons = _match(bound)
        assert match is None
        assert any(reason in item for item in reasons), reasons
        assert not bound.config_spec.cute_flash_search_enabled


def test_a_score_stage_may_jump_on_loaded_floats() -> None:
    """A float the hook has exactly, a table entry, may feed a comparison;
    the branches may compute, and a continuous function of the score (a
    maximum) is no jump."""
    table = torch.zeros(256, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        match, reasons = _match(
            _bind(_stage_branch_on_a_loaded_float, _operands(), table)
        )
    assert match is not None, reasons
    assert match.plan.score_region is not None and match.plan.mask_region is None


def _stage_amplified(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Scores of fp16 operands amplified past ``-1e30``."""
    return torch.where(q_idx >= kv_idx, qk * 2.0**100, float("-inf"))


def _stage_two_biases(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A second table added after the first: ``(qk + t0) + t1``."""
    return qk + hl.load(t0, [q_idx]) + hl.load(t1, [q_idx])


def _stage_summed_biases(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """The two tables added first: ``qk + (t0 + t1)``."""
    return qk + (hl.load(t0, [q_idx]) + hl.load(t1, [q_idx]))


def _stage_scaled_around_a_bias(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A bias added to scores that were amplified and are scaled back:
    ``qk * 2**90 + t`` can pass the fp32 maximum."""
    return (qk * 2.0**90 + hl.load(t0, [q_idx])) * 2.0**-90


def _stage_capped_after_an_overflow(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A bounded activation of a value that can pass the fp32 maximum on
    the way: -inf for one score, a finite value for the other."""
    x = qk * 2.0**90 + hl.load(t0, [kv_idx])
    return torch.tanh(x * 2.0**-100 + 2.0**28)


_FP32_MIN = torch.finfo(torch.float32).min


# The sentinel of the two cases that are not taken at ``-1e30``: fp16
# scores reach 65504**2 * 64 * log2(e) / 8, about 5e10.
_SENTINEL_IN_REACH = -2954.5 * 24576 * 64


@pytest.mark.parametrize(
    ("stage", "m_start", "taken"),
    [
        (stage_dilated_window, SENTINEL, True),
        (stage_table_bias, SENTINEL, True),
        (stage_sunk_rows, SENTINEL, True),
        (_stage_summed_biases, SENTINEL, True),
        (stage_dilated_window, _SENTINEL_IN_REACH, False),
        (stage_table_bias, _SENTINEL_IN_REACH, False),
        (_stage_amplified, SENTINEL, False),
        (_stage_two_biases, SENTINEL, False),
        (_stage_two_biases, -(2.0**64), False),
        (_stage_scaled_around_a_bias, SENTINEL, False),
        (_stage_capped_after_an_overflow, SENTINEL, False),
        (stage_dilated_window, _FP32_MIN, True),
        (_stage_two_biases, _FP32_MIN, False),
    ],
    ids=[
        "mask",
        "bias",
        "bias-below-the-sentinel",
        "two-biases-added-first",
        "mask-sentinel-in-reach",
        "bias-sentinel-in-reach",
        "amplified-to-the-sentinel",
        "second-bias-after-the-first",
        "second-bias-at-2**64",
        "bias-on-amplified-scores",
        "bounded-after-an-overflow",
        "mask-at-the-fp32-minimum",
        "second-bias-at-the-fp32-minimum",
    ],
)
def test_a_sentinel_is_taken_only_out_of_the_scores_reach(
    stage: Callable[..., torch.Tensor], m_start: float, taken: bool
) -> None:
    """The kernel's ``max(m0, score)`` decides whether a row keeps its
    start, and the bodies' scores are the kernel's only up to its rounding
    of ``q * scale``: with ``m0 = -2954.5 * 24576 * 64`` and fp16 operands
    of 16384 and -24576 the kernel's scores are above the sentinel (an
    output of 1) and the bodies' below it (0).  A sentinel is taken where
    the scores cannot move a value of its size: ``-1e30`` under a mask or
    beside one bias (whose entries may lie at or below it), not a sentinel
    the scores reach or a stage that amplifies them to it.  Nor a stage
    that adds a second table after the first: ``qk + t0`` rounds at the
    size of ``t0``, where the two scores can round apart, and ``t1`` can
    put that difference on a rounding boundary at the sentinel (with
    ``m0 = t1 = -2**64`` and ``t0 = -2**40 + 2954.5 * 24576 * 64`` the
    kernel's rows sit at the sentinel, an output of 256 / 257, and the
    bodies' below it, 0).  Nor one whose scores come near the fp32 limit
    on the way (``(qk * 2**90 + t) * 2**-90`` overflows for one score and
    not for the other), whatever follows: ``tanh(x * 2**-100 + 2**28)`` of
    such a sum is bounded, and is -1 for the score that overflowed and 1
    for the other.  The fp32 minimum is a sentinel like another: the
    spacing of the fp32 values there is finite."""
    tables = {
        stage_table_bias: (torch.randn(1023), torch.ones(4)),
        stage_sunk_rows: (torch.ones(256, dtype=torch.bool), torch.zeros(256)),
        _stage_two_biases: (torch.zeros(256), torch.zeros(256)),
        _stage_summed_biases: (torch.zeros(256), torch.zeros(256)),
        _stage_scaled_around_a_bias: (torch.zeros(256),),
        _stage_capped_after_an_overflow: (torch.zeros(256),),
    }.get(stage, ())
    with flash_env(), cpu_codegen():
        bound = _bind(stage, _operands(), *tables, m_start=hl.constexpr(m_start))
        match, reasons = _match(bound)
        assert (match is not None) is taken, reasons
        assert taken or "the scores can reach the sentinel" in reasons[0]
        assert bound.config_spec.cute_flash_search_enabled is taken


def test_a_collapsed_stage_computes_tanh_as_the_kernel_does() -> None:
    """The flex hook has an exp2 identity for fp32 ``tanh``, accurate to an
    ulp of 1: 0 for an argument of ``2**-30``, which this stage magnifies
    to a bias of 4.  A collapsed kernel's stage had the backend's own
    ``tanh`` before it was captured and keeps it
    (``AttentionScorePlan.kernel_math``)."""
    table = torch.zeros(256, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        bound = _bind(stage_magnified_tanh, _operands(), table)
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert match.plan.kernel_math
        code = bound.to_code(_CONFIG)
    assert "'kind': 'helion_flash'" in code
    assert "_cute_flex_tanh" not in code
    assert "tanh(" in code


def _attention_scaled(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    m_start: float,
    qk_scale: float,
) -> torch.Tensor:
    """A collapsed kernel with a softcap stage, ``qk_scale`` on Q and a
    running max that starts at ``m_start``."""
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    for tile_b, tile_m in hl.tile([q_view.size(0), q_view.size(1)]):
        m_i = hl.full([tile_b, tile_m], m_start, dtype=torch.float32)
        l_i = hl.full([tile_b, tile_m], 1.0, dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(n_dim):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = torch.tanh(qk / 20.0) * 20.0
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc * alpha[:, :, None], p.to(vt.dtype), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


_scaled_kernel = helion.kernel(backend="cute", static_shapes=True)(_attention_scaled)


@pytest.mark.parametrize("qk_scale", [0.25, 0.5, 1.0, 0.3])
def test_a_sentinel_start_the_dedicated_plan_refuses_is_a_flex_plan(
    qk_scale: float,
) -> None:
    """The attention matcher classifies a softcap stage under a power-of-two
    exp2 scale on Q (not under 0.3), and its dedicated plan takes no finite
    sentinel at a custom literal scale.  The collapsed plan reproduces the
    sentinel at any scale, so such a kernel is its own to take where it
    takes the scale: at most 1 (above it the kernel's ``q * scale`` can
    overflow fp16 where the bodies' product is finite).  From ``-inf`` the
    classified stage keeps the dedicated plan."""
    classified = qk_scale != 0.3
    with flash_env(), cpu_codegen():
        # A scale above 1: the kernel's ``q * scale`` can overflow fp16
        # where the bodies' product is finite.
        _scaled_kernel.reset()
        bound = _scaled_kernel.bind(
            (*_operands(), hl.constexpr(SENTINEL), hl.constexpr(4.0 * qk_scale))
        )
        match, reasons = _match(bound)
        assert (match is None) == (qk_scale > 0.25), reasons
        assert match is not None or "a Q scale above 1" in reasons[-1]
        _scaled_kernel.reset()
        bound = _scaled_kernel.bind(
            (*_operands(), hl.constexpr(SENTINEL), hl.constexpr(qk_scale))
        )
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert match.plan.score_region is not None
        searched, code = _lowering(bound)
        assert searched and "'kind': 'helion_flash'" in code
        assert "sentinel_row_sum" in code
        _scaled_kernel.reset()
        bound = _scaled_kernel.bind(
            (*_operands(), hl.constexpr(float("-inf")), hl.constexpr(qk_scale))
        )
        match, reasons = _match(bound)
        assert match is None
        assert (
            "collapsed flex: the attention matcher classifies the stage" in reasons
        ) == classified
        assert bound.config_spec.cute_flash_search_enabled == classified


def test_a_predicate_that_compares_floats_is_left_to_the_hook() -> None:
    """A float that is only loaded and compared is exact in the hook, and
    the kernel is captured.  The host evaluates predicates of integers and
    booleans alone (torch's kernels and the hook's lowerings are not held
    to round floats alike), so this one is not rendered and the walk lists
    every tile as partial."""
    table = torch.zeros(256, dtype=torch.float32)
    with flash_env(), cpu_codegen():
        bound = _bind(stage_entries_above, _operands(), table)
        match, reasons = _match(bound)
        assert match is not None, reasons
        assert flex_host_mask_source(match.plan, "host_mask") is None
        code = bound.to_code(_CONFIG)
    assert (
        "_helion_flash_flex_derived_tables(q_view, None, (), (), key='all-partial'"
        in code
    )
    assert "guard=" not in code


def test_derived_tables_are_cached_behind_their_tensors() -> None:
    """One build per predicate, geometry, tensor identity, tensor version
    and scalar values; a predicate of the coordinates alone is built once."""
    like = torch.zeros(1)
    calls: list[int] = []

    def mask_fn(
        b: torch.Tensor,
        h: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        ids: torch.Tensor,
        offset: int,
    ) -> torch.Tensor:
        calls.append(offset)
        return ids[q.long()] == ids[kv.long()] + offset

    def tables(ids: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, ...]:
        return flex_derived_tables(
            like,
            mask_fn,
            (ids,),
            (offset,),
            key="cache",
            q_seq=256,
            kv_seq=256,
            batch=1,
        )[:4]

    ids = torch.repeat_interleave(torch.arange(2, dtype=torch.int32), 128)
    first = tables(ids)
    assert tables(ids)[0] is first[0] and len(calls) == 1
    assert first[2].flatten().tolist() == [1, 1] and first[0].sum() == 0
    # An in-place change bumps the version.
    ids[:128] = 1
    changed = tables(ids)
    assert len(calls) == 2 and changed[2].flatten().tolist() == [2, 2]
    # Equal contents in another tensor are another table.
    other = ids.clone()
    assert tables(other)[0] is not changed[0] and len(calls) == 3
    # Another scalar value.
    assert tables(other, 1)[2].sum() == 0 and len(calls) == 4
    assert tables(other, 1)[0] is tables(other, 1)[0] and len(calls) == 4
    # Float scalars are told apart by their bits: 0.0 and -0.0 are equal
    # and can give other masks (a division by the scalar).
    tables(other, 0.0)  # type: ignore[arg-type]
    tables(other, -0.0)  # type: ignore[arg-type]
    assert len(calls) == 6
    tables(other, -0.0)  # type: ignore[arg-type]
    assert len(calls) == 6

    # No predicate (it reads the scores): every tile is partial.
    part_cnt, _, full_cnt, _, guard = flex_derived_tables(
        like, None, key="all-partial", q_seq=384, kv_seq=256, batch=1
    )
    assert part_cnt.flatten().tolist() == [2, 2, 2] and full_cnt.sum() == 0
    assert guard is None


def _write_behind_the_version_counter(
    table: torch.Tensor, values: torch.Tensor
) -> None:
    """Store ``values`` into ``table`` the way a raw-pointer writer does (a
    Helion kernel's store, a replayed CUDA graph): the version counter
    stays where it was."""
    version = table._version
    table.numpy()[...] = values.numpy()
    assert table._version == version


def test_cached_derived_tables_are_read_through_a_guard() -> None:
    """A launch that takes cached tables compares the tensors its predicate
    loads with the contents the tables were derived from: unchanged, the
    device reads the cached item tables; changed by a write that skipped
    the version counter, the all-partial ones (every tile visited, the hook
    decides each element from the tensor as it is).  A write through torch
    builds the tables again."""
    like = torch.zeros(1)
    geometry = {"q_block": 128, "batch": 2, "heads": 1, "num_pairs": 1, "num_kv": 2}

    def mask_fn(
        b: torch.Tensor,
        h: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        return ids[q.long()] == ids[kv.long()]

    def derive(ids: torch.Tensor) -> tuple:
        return flex_derived_tables(
            like, mask_fn, (ids,), key="guard", q_seq=256, kv_seq=256, batch=1
        )

    ids = torch.repeat_interleave(torch.arange(2, dtype=torch.int32), 128)
    *built, guard = derive(ids)
    # The call that builds the tables hands them out as they are.
    assert guard is None
    exact_words = flash_flex.flex_item_words(*built, **geometry)
    exact_order = flash_flex.flex_item_table(*built, **geometry)

    *cached, guard = derive(ids)
    assert cached[0] is built[0] and guard is not None
    assert not bool(guard.stale)
    words = flash_flex.flex_item_words(*cached, **geometry, guard=guard)
    assert torch.equal(words, exact_words)
    assert torch.equal(flash_flex.flex_guarded_table((*cached, guard), 2), cached[2])

    # One document now: every key is visible to every row, and the cached
    # lists (two full diagonal tiles) would hide half of them.
    _write_behind_the_version_counter(ids, torch.zeros(256, dtype=torch.int32))
    *cached, guard = derive(ids)
    assert cached[0] is built[0] and guard is not None
    assert bool(guard.stale)
    words = flash_flex.flex_item_words(*cached, **geometry, guard=guard)
    assert not torch.equal(words, exact_words)
    # Every tile of both stages in the partial list, none in the full one.
    assert words.view(2, 4).tolist() == [[3, 0, 3, 0]] * 2
    # (The item order is an order: the guard leaves it alone.)
    assert torch.equal(flash_flex.flex_item_table(*cached, **geometry), exact_order)
    part_cnt = flash_flex.flex_guarded_table((*cached, guard), 0)
    full_cnt = flash_flex.flex_guarded_table((*cached, guard), 2)
    assert part_cnt.flatten().tolist() == [2, 2] and full_cnt.sum() == 0
    # The host flags never promise full lists under a guard.
    full_flags = flash_flex.flex_item_flags(*cached, **geometry)
    guarded_flags = flash_flex.flex_item_flags(*cached, **geometry, guard=guard)
    assert guarded_flags == full_flags & flash_flex.FLEX_FLAG_IDENTITY_ORDER

    # A write through torch (or increment_version) builds the tables again.
    torch.autograd.graph.increment_version(ids)
    *rebuilt, guard = derive(ids)
    assert guard is None and rebuilt[0] is not built[0]
    assert rebuilt[2].flatten().tolist() == [2, 2] and rebuilt[0].sum() == 0
    *cached, guard = derive(ids)
    assert guard is not None and not bool(guard.stale)

    # A strided table and an expanded one: their elements are compared (a
    # dtype view of their storage would not be them).
    strided = torch.repeat_interleave(torch.arange(2, dtype=torch.int32), 256)[::2]
    assert not strided.is_contiguous()
    assert derive(strided)[4] is None
    guard = derive(strided)[4]
    assert guard is not None and not bool(guard.stale)
    _write_behind_the_version_counter(strided, torch.zeros(256, dtype=torch.int32))
    assert bool(derive(strided)[4].stale)
    expanded = torch.zeros(1, dtype=torch.int32).expand(256)
    assert derive(expanded)[4] is None
    assert not bool(derive(expanded)[4].stale)
    # One element behind a stride: contiguous to torch, and no unit stride.
    single = torch.arange(2, dtype=torch.int32)[::2]
    assert single.is_contiguous() and single.stride() == (2,)

    def derive_one(table: torch.Tensor) -> tuple:
        return flex_derived_tables(
            like,
            lambda b, h, q, kv, bound: kv >= bound,
            (table,),
            key="single",
            q_seq=128,
            kv_seq=128,
            batch=1,
        )

    assert derive_one(single)[4] is None
    assert not bool(derive_one(single)[4].stale)
    _write_behind_the_version_counter(single, torch.ones(1, dtype=torch.int32))
    assert bool(derive_one(single)[4].stale)

    # An entry goes with its tensors: its tables, its copy and its
    # all-partial tables are device memory.
    keys = [key for key in flash_flex._FLEX_DERIVED_CACHE if key[0] == "guard"]
    assert len(keys) == 1
    del ids, strided, expanded, single, built, cached, rebuilt, guard
    gc.collect()
    assert keys[0] not in flash_flex._FLEX_DERIVED_CACHE


def test_the_guard_compares_its_tables_by_bytes() -> None:
    """Tables of several dtypes are one comparison of bytes.  A NaN entry
    is not a change (it equals itself by bits), 0.0 turned into -0.0 is one
    (a predicate can tell them apart), and so is a change of any table."""
    like = torch.zeros(1)

    def mask_fn(
        b: torch.Tensor,
        h: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        bias: torch.Tensor,
        flags: torch.Tensor,
    ) -> torch.Tensor:
        return (bias[q.long()] >= 0) | flags[kv.long()]

    def stale(bias: torch.Tensor, flags: torch.Tensor) -> bool | None:
        guard = flex_derived_tables(
            like, mask_fn, (bias, flags), key="bytes", q_seq=128, kv_seq=128, batch=1
        )[4]
        return None if guard is None else bool(guard.stale)

    bias = torch.zeros(128)
    bias[3] = float("nan")
    flags = torch.zeros(128, dtype=torch.bool)
    assert stale(bias, flags) is None
    assert stale(bias, flags) is False
    _write_behind_the_version_counter(bias, torch.where(bias == 0, -0.0, bias))
    assert stale(bias, flags) is True
    torch.autograd.graph.increment_version(bias)
    assert stale(bias, flags) is None
    assert stale(bias, flags) is False
    changed = flags.clone()
    changed[127] = True
    _write_behind_the_version_counter(flags, changed)
    assert stale(bias, flags) is True
