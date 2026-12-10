"""GPU-free coverage of ``cute_early_sweep_loads``: the pre-pass that copies a
later sweep's load of an operand no reduction reads into the first sweep,
where ``fuse_two_pass_loads`` caches it
(``helion/_compiler/cute/early_sweep_loads.py``), the knob's offer and its
coverage witnesses."""

from __future__ import annotations

import ast
import textwrap

import pytest
import torch

import helion
from helion._compiler.cute.early_sweep_loads import copy_early_sweep_loads
from helion._compiler.cute.early_sweep_loads import drop_unused_early_loads
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.late_read_kernels import channel_residual
from helion._testing.late_read_kernels import residual_first_rows
from helion._testing.late_read_kernels import residual_rows
from helion._testing.late_read_kernels import weighted_rows
from helion.autotuner.compiler_coverage import append_compiler_coverage
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_KNOB = "cute_early_sweep_loads"
# A persistent row of 64 threads with its lanes unrolled and a register
# cache: the sweeps the knob's witnesses ride on.
_ROW = {
    "block_sizes": [1],
    "num_threads": [0, 64],
    "reduction_loops": [None],
    "cute_reduction_reloads": ["register"],
    "cute_lane_unroll": 16,
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_planes(x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor) -> None:
    """``where(mask, x - sum(x), 0)`` over the last dim of [B, M, N], tiled over
    B and M: ``mask[tile_m, :]`` is read after the reduction, but every tile
    along B shares it."""
    for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_b, tile_m, :].to(torch.float32)
        centered = row - torch.sum(row, -1, keepdim=True)
        out[tile_b, tile_m, :] = torch.where(mask[tile_m, :], centered, 0.0).to(
            out.dtype
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_planes(x: torch.Tensor, res: torch.Tensor, out: torch.Tensor) -> None:
    """``x - sum(x) + res`` over the last dim of [B, M, N], tiled over B and M:
    the residual is read after the reduction at every element."""
    for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_b, tile_m, :].to(torch.float32)
        centered = row - torch.sum(row, -1, keepdim=True)
        out[tile_b, tile_m, :] = (
            centered + res[tile_b, tile_m, :].to(torch.float32)
        ).to(out.dtype)


def _rows(
    m: int = 6, n: int = 200, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, ...]:
    x = torch.randn(m, n, dtype=dtype)
    return x, torch.randn(m, n, dtype=dtype), torch.empty(m, n, dtype=dtype)


def _render(kernel: object, args: tuple[object, ...], **config: object) -> str:
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    return bound.to_triton_code(helion.Config(**(_ROW | config)))


def _kernel_body(code: str) -> str:
    """The source of the ``@cute.kernel`` function."""
    tree = ast.parse(code)
    return next(
        ast.unparse(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    )


def _reduce_position(body: str) -> int:
    return min(
        body.index(call)
        for call in ("_cute_grouped_reduce", "warp_reduction_sum")
        if call in body
    )


def test_late_read_operand_is_loaded_in_the_first_sweep() -> None:
    """The residual's load moves ahead of the first reduction and the last
    sweep reads the register cache; without the knob it stays behind the
    reductions."""
    args = _rows()
    plain = _kernel_body(_render(residual_rows, args))
    early = _kernel_body(_render(residual_rows, args, **{_KNOB: True}))
    assert plain.index("res.iterator") > _reduce_position(plain)
    assert early.index("res.iterator") < _reduce_position(early)
    assert early.count("res.iterator") == 1
    assert early.count("_fuse_cache_") > plain.count("_fuse_cache_")


@pytest.mark.parametrize(
    "layout",
    [
        # A transposed view of the rows, an fp32 copy and an fp16 one: the
        # copy follows the load wherever its index goes.
        "transposed",
        "float32",
        "float16",
    ],
)
def test_layouts_and_dtypes_take_the_copy(layout: str) -> None:
    dtype = {"float32": torch.float32, "float16": torch.float16}.get(
        layout, torch.bfloat16
    )
    x, res, out = _rows(dtype=dtype)
    if layout == "transposed":
        res = torch.randn(200, 6, dtype=dtype).t()
    early = _kernel_body(_render(residual_rows, (x, res, out), **{_KNOB: True}))
    assert early.index("res.iterator") < _reduce_position(early)
    assert early.count("res.iterator") == 1


def test_gathered_row_takes_the_copy_with_its_index_arithmetic() -> None:
    """A BatchNorm's channel row through ``//`` and ``%`` of the reduction
    index, a size no block divides: the residual's gather and its index
    arithmetic go in the first sweep under the row's mask."""
    x = torch.randn(2 * 5 * 49, dtype=torch.bfloat16)
    args = (x, torch.randn_like(x), torch.empty_like(x))
    bound = cpu_bind(channel_residual, args)
    code = _kernel_body(
        bound.to_triton_code(
            helion.Config(
                block_sizes=[1],
                num_threads=[0, 32],
                reduction_loops=[None],
                cute_reduction_reloads=["register"],
                cute_lane_unroll=16,
                **{_KNOB: True},
            )
        )
    )
    first = _reduce_position(code)
    assert code.index("res.iterator") < first
    assert code.count("res.iterator") == 1
    copy = code[: code.index("res.iterator")]
    assert "_early_load_" in copy and "_cute_python_mod" in copy


def test_copy_the_cache_does_not_take_is_removed() -> None:
    """Under ``"gmem"`` reloads the fuser caches nothing, so the copy goes
    again and the code is the knob-off code."""
    args = _rows()
    gmem = {"cute_reduction_reloads": ["gmem"]}
    plain = _render(residual_rows, args, **gmem)
    early = _render(residual_rows, args, **gmem, **{_KNOB: True})
    assert _kernel_body(early) == _kernel_body(plain)


@pytest.mark.parametrize(
    ("kernel", "offered"),
    [
        (residual_rows, True),
        # Every row shares a LayerNorm's weight; a residual added before the
        # statistics feeds the reductions.
        (weighted_rows, False),
        (residual_first_rows, False),
    ],
)
def test_knob_is_offered_for_operands_no_reduction_reads(
    kernel: object, offered: bool
) -> None:
    x, res, out = _rows()
    args = (x, res[0], out) if kernel is weighted_rows else (x, res, out)
    bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
    assert (_KNOB in bound.config_spec._flat_fields()) is offered
    assert bound.config_spec.cute_late_read_sites is offered


@pytest.mark.parametrize(
    ("kernel", "offered"), [(_residual_planes, True), (_masked_planes, False)]
)
def test_knob_needs_a_late_read_over_every_tiled_dim(
    kernel: object, offered: bool
) -> None:
    """Over a grid of B x M tiles, a residual read at every element is
    offered the knob; a mask indexed by M alone, which every tile along B
    shares and reads from cache, is not.  The rows of 200 roll, so ``x`` is
    loaded again in the later sweep's graph, where it reaches no reduction:
    the mask's case is declined only because that reload is of a tensor the
    reductions read."""
    x = torch.randn(4, 6, 200, dtype=torch.bfloat16)
    other = (
        torch.rand(6, 200) > 0.5 if kernel is _masked_planes else torch.randn_like(x)
    )
    bound = cpu_bind(kernel, (x, other, torch.empty_like(x)))  # pyrefly: ignore[bad-argument-type]
    assert (_KNOB in bound.config_spec._flat_fields()) is offered
    assert bound.config_spec.cute_late_read_sites is offered


@pytest.mark.parametrize("gathered", [False, True])
def test_witnesses_ride_on_register_rows_with_unrolled_lanes(gathered: bool) -> None:
    """The knob's witnesses carry the persistent register-row seeds with
    their lanes unrolled first, predicated where the predicated loads are
    offered (a gathered residual, whose group the carriers then declare as a
    dependency), and the initial population admits every one of them."""
    if gathered:
        flat = torch.empty(98 * 4, dtype=torch.bfloat16)
        bound = cpu_bind(channel_residual, (flat, flat.clone(), flat.clone()))
    else:
        bound = cpu_bind(residual_rows, _rows())
    spec = bound.config_spec
    group = next(group for group in spec.compiler_coverage_groups if group.key == _KNOB)
    assert group.witnesses
    carrier = helion.Config.from_json(group.witnesses[0]._carrier_json).config
    assert carrier.get("reduction_loops") in (None, [None])
    assert carrier.get("cute_lane_unroll") == 16
    if gathered:
        assert carrier.get("cute_predicated_element_loads") is True
    _population, outcomes = append_compiler_coverage(
        [],
        spec.create_config_generation(),
        cached_configs=list,
        pin=lambda config: None,
    )
    admitted = [o.outcome for o in outcomes if o.mechanism == "cute.early_sweep_loads"]
    assert admitted
    assert set(admitted) == {"added"}


def _pass(source: str) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    copied = copy_early_sweep_loads(body, ["x", "r", "o"])
    return ast.unparse(ast.Module(body=copied, type_ignores=[]))


def test_pass_copies_the_load_and_its_index_chain() -> None:
    out = _pass(
        """
        acc = 0
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                m = i < 50
                a = (x.iterator + i).load() if m else 0
                acc = acc + a
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                m = i < 50
                j = i // 7 + base
                b = (r.iterator + j).load() if m else 0
                (o.iterator + i).store(b + acc)
        """
    )
    first = out[: out.index("for off", out.index("for off") + 1)]
    assert "_early_load_0_j = i // 7 + base" in first
    assert "_early_load_0_b = (r.iterator + _early_load_0_j).load()" in first


@pytest.mark.parametrize(
    ("first", "between", "index"),
    [
        # The index reads a name bound between the sweeps.
        ("x", "base = acc", ["j = i + base"]),
        # The later sweep binds a name of the index twice.
        ("x", "", ["j = i + 1", "j = j + 1"]),
        # The first sweep loads the tensor already.
        ("r", "", ["j = i + 1"]),
    ],
)
def test_pass_leaves_loads_it_cannot_copy(
    first: str, between: str, index: list[str]
) -> None:
    lines = "\n".join(f"                {line}" for line in index)
    source = f"""
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                a = ({first}.iterator + i).load()
        {between}
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
{lines}
                b = (r.iterator + j).load()
                (o.iterator + i).store(b)
        """
    out = _pass(source)
    assert "_early_load_" not in out


@pytest.mark.parametrize("index", [["j = i + base"], ["j = i + 1"]])
def test_pass_copies_where_nothing_declines(index: list[str]) -> None:
    # The cases above without what declines them: an index of a name no
    # sweep binds (a kernel argument), of names bound once, of a tensor the
    # first sweep does not load.
    lines = "\n".join(f"                {line}" for line in index)
    source = f"""
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                a = (x.iterator + i).load()
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
{lines}
                b = (r.iterator + j).load()
                (o.iterator + i).store(b)
        """
    out = _pass(source)
    assert "_early_load_" in out


def test_unread_copies_are_dropped() -> None:
    body = ast.parse(
        textwrap.dedent(
            """
            for off in range(4):
                _early_load_0_j = off + 1
                _early_load_0_b = (r.iterator + _early_load_0_j).load()
                a = (x.iterator + off).load()
            """
        )
    ).body
    out = ast.unparse(ast.Module(body=drop_unused_early_loads(body), type_ignores=[]))
    assert "_early_load_" not in out
    assert "a = (x.iterator + off).load()" in out


def test_first_sweep_that_stores_takes_no_copy() -> None:
    out = _pass(
        """
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                a = (x.iterator + i).load()
                (o.iterator + i).store(a)
        for off in range(0, 64, 32):
            for lane in range(2):
                i = off + lane
                b = (r.iterator + i).load()
                (o.iterator + i).store(b)
        """
    )
    assert "_early_load_" not in out
