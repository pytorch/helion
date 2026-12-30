"""A grouped tcgen05 worklist that stores a program of its accumulator.

A device-offset worklist stores ``out[offsets[g] + m, n] = acc[m, n]`` through
a shared-memory ring and a TMA store.  When the stored value is a pure,
row-local program of the accumulator (the gate of paired columns, an
activation), the epilogue's lanes compute it on the registers their TMEM load
gave them and store the result themselves, in either orientation
(``tcgen05/worklist_program.py``).  Most tests here read the generated source;
the ``cuda`` ones compare the device's results with the same program run as
kernels of its own.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import dataclasses
import functools
import gc
import inspect
import itertools
import logging
import operator
import re
import types
from typing import TYPE_CHECKING
from typing import Annotated
from typing import Any
from typing import TypeVar
from typing import cast
import weakref

import pytest
import torch
from torch._dynamo.source import LocalSource

import helion
from helion import _hardware
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.ast_extension import unparse
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute import cute_mma
from helion._compiler.cute import fragment_epilogue
from helion._compiler.cute import target_facts
from helion._compiler.cute import thread_budget
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_physical_k_seeds,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_program_seeds,
)
from helion._compiler.cute.cute_mma import _is_register_arithmetic
from helion._compiler.cute.fragment_epilogue import Tcgen05WorklistProgram
from helion._compiler.cute.fragment_epilogue import Tcgen05WorklistWindow
from helion._compiler.cute.fragment_epilogue import _Index
from helion._compiler.cute.fragment_epilogue import _SourceSubtileProgram
from helion._compiler.cute.fragment_epilogue import _UnsupportedFragment
from helion._compiler.cute.grouped_panel_raster import grouped_mixed_row_tile
from helion._compiler.cute.target_facts import GB300
from helion._compiler.cute.tcgen05 import search_plan
from helion._compiler.cute.tcgen05 import worklist_program as planner
from helion._compiler.cute.tcgen05.worklist_program_store import _chunk_moves
from helion._compiler.cute.tcgen05.worklist_program_store import _chunks as lane_chunks
from helion._compiler.cute.tcgen05.worklist_program_store import _destination_column
from helion._compiler.cute.tcgen05.worklist_program_store import _element_offsets_fit
from helion._compiler.cute.tcgen05.worklist_program_store import _LaneStore
from helion._compiler.cute.tcgen05.worklist_program_store import _loops
from helion._compiler.cute.tcgen05.worklist_program_store import _Rows
from helion._compiler.cute.tcgen05.worklist_program_store import _runs
from helion._compiler.cute.tcgen05.worklist_program_store import _SourceRows
from helion._compiler.cute.tcgen05.worklist_program_store import _window_position
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_OUTPUT_REGISTERS
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_OUTPUT_RING
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE,
)
from helion._compiler.cute.tcgen05_constants import (
    resolve_tcgen05_grouped_worklist_mma_profile,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_mn_tile_unseeded
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_nm_seed_smem_bytes
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_nm_tile_unseeded
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._compiler.cute.tcgen05_constants import tcgen05_worklist_program_tile
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import cute_epilogue
from helion._testing import cute_worklist_program as wp
from helion._testing import default_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import held_proof_given
from helion._testing.cute_codegen import marshal_grouped_raw_launch
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import priced_smem_allocations
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import smem_allocations
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_device_layout import device_layout_statements
from helion._testing.cute_launcher import marshalled_launch
from helion._testing.far_tensors import apart
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard
from helion.runtime.cute.host_wrappers.mma_dag import tensor_byte_span
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_T = TypeVar("_T")

ORIENTATIONS = ("nm", "mn")
_SUBTILES = "tcgen05_worklist_program_subtiles"
# (the row indices are stated: the texts pinned here are those of 32-bit
# indices, whatever ``HELION_INDEX_DTYPE`` says)
_SETTINGS = {
    "backend": "cute",
    "static_shapes": True,
    "fast_math": False,
    "autotune_effort": "none",
    "index_dtype": torch.int32,
}


def _once(function: Callable[..., _T]) -> Callable[..., _T]:
    """``functools.cache`` keyed by the arguments as ``function`` binds them:
    an argument left to its default, given by position or given by keyword
    is one entry.  (``functools.cache`` keys by the call as written, and a
    kernel reached through two spellings was bound, or compiled, twice.)"""
    signature = inspect.signature(function)
    cached = functools.cache(function)

    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> _T:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return cached(*bound.args)

    return call


@_once
def _bound(kernel_name: str, activation: str = "", n: int = 512, width: int = 0):
    kernel = getattr(wp, kernel_name)
    extra = (activation,) if activation else ()
    with cute_epilogue.gb300_render_target():
        return kernel._bind_isolated((*wp.operands(n=n, width=width), *extra))


@_once
def _code(
    kernel_name: str,
    orientation: str,
    activation: str = "",
    n: int = 512,
    width: int = 0,
    mma_n: int = 0,
    groups: int = 1,
    form: str = "",
) -> str:
    require_cute_codegen()
    overrides: dict[str, object] = (
        {"tcgen05_grouped_worklist_mma_n": mma_n} if mma_n else {}
    )
    if groups != 1:
        overrides["tcgen05_epi_warp_groups"] = groups
    if form:
        overrides["tcgen05_worklist_program_subtiles"] = form
    with cute_epilogue.gb300_render_target():
        return _bound(kernel_name, activation, n, width).to_code(
            wp.worklist_config(orientation, **overrides), output_origin_lines=False
        )


def _gated(
    orientation: str,
    activation: str = "swiglu",
    *,
    n: int = 512,
    mma_n: int = 0,
    groups: int = 1,
    form: str = "",
) -> str:
    return _code("gated", orientation, activation, n, n // 2, mma_n, groups, form)


_ROW = r"tcgen05_program_row \+ cutlass\.Int32\((\d+)\)"
_GUARD = re.compile(rf"( *)if {_ROW} < tcgen05_grouped_problem_m")
_MOVE = re.compile(r"\.store\(tcgen05_program_rD|cute\.nvgpu\.CopyR2GOp\(\)")


def _guards(code: str) -> list[tuple[int, list[int]]]:
    """The predicates of a lane's chunks: the row of each chunk's own and
    the rows of those inside it.  Every store is under the predicate of its
    own row."""
    stack: list[tuple[int, int]] = []
    chunks: list[tuple[int, list[int]]] = []
    moves = 0
    for line in code.splitlines():
        indent = len(line) - len(line.lstrip())
        while stack and stack[-1][0] >= indent:
            stack.pop()
        guard = _GUARD.match(line)
        if guard is not None:
            row = int(guard.group(2))
            if stack:
                chunks[-1][1].append(row)
            else:
                chunks.append((row, []))
            stack.append((indent, row))
        elif _MOVE.search(line):
            (own,) = set(re.findall(_ROW, line))
            assert stack and stack[-1][1] == int(own), line
            moves += 1
    assert moves
    return chunks


def _chunks(code: str, orientation: str, packets: int) -> list[list[str]]:
    """The position loops of a lane's chunks, eight outputs each: ``packets``
    packets of the row an M,N lane holds 32 columns of, or outputs of the
    eight rows an N,M lane holds four columns of."""
    loops = cute_epilogue.position_loops(code)
    assert len(loops) == packets
    position = "tcgen05_epi_position"
    headers = [line.strip() for line in code.splitlines() if f"for {position}" in line]
    assert [header.split(" in ")[1] for header in headers] == [
        f"range({first}, {first + 8}):" for first in range(0, 8 * packets, 8)
    ]
    # One predicate per chunk, of its first row: what a lane reads, computes
    # and stores past the group's last row costs nothing.  The stores of a
    # chunk's later rows are under those rows' predicates.
    chunks = _guards(code)
    assert len(chunks) == packets
    for first, later in chunks:
        if orientation == "mn":
            assert first == 0 and not later
            continue
        rows = sorted(set(later))
        assert (
            rows and first < rows[0] and {first, *rows} <= {0, 1, 8, 9, 16, 17, 24, 25}
        )
        assert later == rows
    return loops


def _lane_offsets(code: str) -> tuple[tuple[int, int], ...]:
    """The register offsets the rendered kernel asserts of its TMEM load."""
    (line,) = [line for line in code.splitlines() if wp.WORKLIST_PROGRAM in line]
    call = ast.parse(line.strip()).body[0]
    assert isinstance(call, ast.Assert) and isinstance(call.test, ast.Call)
    return ast.literal_eval(call.test.args[-1])


def test_kernels_of_this_module_are_made_once_however_a_call_names_them() -> None:
    """The module binds and compiles each kernel once (``_once``): a default
    left out, written out or given by keyword is the same kernel, on the CPU
    and on a device."""
    assert _bound("plain") is _bound("plain", "", 512, 0)
    assert _bound("plain") is _bound("plain", n=512)
    assert _training("gated_saved") is _training("gated_saved", form="idiom")
    for orientation in ORIENTATIONS:
        plain = _device_kernels(orientation)[0]
        assert plain is _device_kernels(orientation, 0, 1, "")[0]
        assert plain is _device_kernels(orientation, ring=8)[0]
        assert plain is _device_kernels(orientation, groups=2, form="looped")[0]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_lanes_compute_and_store_the_gate(orientation: str) -> None:
    """The gate of paired columns runs on the registers of the lane that
    loaded them and is stored from there: no output ring, no TMA store, no
    output TensorMap, and no barrier between the lanes."""
    code = _gated(orientation)
    plain = _code("plain", orientation)
    for staged in (
        "tcgen05_tma_store_atom",
        "PipelineTmaStore",
        "tcgen05_epilog_sync_barrier",
        "tcgen05_grouped_d_tensormap_manager",
    ):
        assert staged in plain and staged not in code
    assert "tcgen05_grouped_mode" not in code or "worklist" in code
    # A lane's sixteen outputs: two packets of its row (M,N), or two columns
    # of each of eight rows.
    loops = _chunks(code, orientation, 2)
    reads = cute_epilogue.accumulator_reads(loops[0])
    # Both operands of an output are registers of one lane: 32 consecutive
    # columns of a row (M,N), or four columns eight apart over eight rows.
    position = "tcgen05_epi_position"
    if orientation == "mn":
        first = (
            f"tcgen05_tTR_rAcc[cutlass.Int32(16) * ({position} // 8) + "
            f"cutlass.Int32(1) * ({position} % 8)"
        )
        assert reads == [f"{first}]", f"{first} + cutlass.Int32(8)]"]
    else:
        first = (
            f"tcgen05_tTR_rAcc[cutlass.Int32(4) * ({position} // 2) + "
            f"cutlass.Int32(1) * ({position} % 2)"
        )
        assert reads == [f"{first}]", f"{first} + cutlass.Int32(2)]"]
    stores = [line for line in code.splitlines() if "tcgen05_program_rD" in line]
    packets = [line for line in stores if "cute.nvgpu.CopyR2GOp()" in line]
    elements = [line for line in stores if ".store(tcgen05_program_rD[" in line]
    if orientation == "mn":
        assert len(packets) == 2 and not elements
        assert all("min(tcgen05_program_align * 8, 128)" in line for line in packets)
    else:
        assert len(elements) == 16 and not packets


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_canonical_lane_is_the_lane_of_the_kernels_tmem_load(orientation: str) -> None:
    """Before a configuration exists the compiler decides on a table of what
    a lane holds; the kernel asserts what its own load gives, which the plan
    of every configuration reads.  The two agree for the two-CTA worklists."""
    assert _lane_offsets(_gated(orientation)) == planner.canonical_lane_registers(
        orientation == "nm"
    )


def test_program_is_the_same_statements_in_both_orientations() -> None:
    """One scalar program per output, whatever the lane holds: the operators
    of the source in its order, on the rounded accumulator."""
    programs = []
    for orientation in ORIENTATIONS:
        loops = _chunks(_gated(orientation), orientation, 2)
        statements = [cute_epilogue.pointwise_statements(loop) for loop in loops]
        assert all(len(chunk) == len(statements[0]) for chunk in statements)
        programs.append(statements[0])
    assert programs[0] == programs[1]
    operations = [statement.split(" = ", 1)[1] for statement in programs[0]]
    assert operations[:2] == ["cutlass.BFloat16(_)", "cutlass.Float32(_)"]
    assert "cute.math.exp(cutlass.Float32(_))" in operations
    assert operations[-1] == "cutlass.BFloat16(_)"


@pytest.mark.parametrize("activation", ["clamped", "situ", "tanh_log1p"])
def test_other_activations_are_programs_too(activation: str) -> None:
    for orientation in ORIENTATIONS:
        code = _gated(orientation, activation)
        assert wp.WORKLIST_PROGRAM in code
        _chunks(code, orientation, 2)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_instruction_over_single_lanes_is_an_operator(orientation: str) -> None:
    """A pure PTX instruction (``hl.inline_asm_elementwise`` without packing)
    and its filled constant are arithmetic of a lane's registers like any
    other operator: once per output, through the helper of the generic
    lowering.  (A source writes one to fix the rounding of an operation: a
    division by a constant, here.)"""
    code = _gated(orientation, "quartered")
    assert wp.WORKLIST_PROGRAM in code
    loop = _chunks(code, orientation, 2)[0]
    calls = [line for line in loop if "_cute_inline_asm_elementwise(" in line]
    assert len(calls) == 1 and "asm='div.rn.f32 $0, $1, $2;'" in calls[0]
    assert any(line.endswith("= cutlass.Float32(4.0)") for line in loop)
    # The rest of the program is the gate's own.
    plain = _chunks(_gated(orientation), orientation, 2)[0]
    assert len(loop) == len(plain) + 2


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_partial_last_column_tile_stores_its_own_columns(orientation: str) -> None:
    """640 columns leave a partial last tile in both orientations: every
    store then checks that its lane is inside the contraction's columns."""
    partial = _gated(orientation, n=640)
    guards = [line for line in partial.splitlines() if _GUARD.match(line)]
    outer = min(len(line) - len(line.lstrip()) for line in guards)
    chunks = [line for line in guards if len(line) - len(line.lstrip()) == outer]
    axis = 0 if orientation == "nm" else 1
    inside = f"tcgen05_program_first[{axis}]) + cutlass.Int32(0) < cutlass.Int32(640)"
    assert chunks and all(inside in line for line in chunks)
    whole = _gated(orientation, n=512, mma_n=256 if orientation == "mn" else 0)
    assert "< cutlass.Int32(512)" not in whole


# The generic exchange's capacity and lane-iteration coverage constrain
# independent tile layouts. The default 16x16 tile fits both requirements.
_GENERIC_BLOCK_SIZES = (
    ([256, 128, 64], "bytes of shared memory"),
    ([16, 16, 16], None),
    ([1024, 512, 128], "bytes of shared memory"),
    ([64, 64, 64], "different iteration"),
    ([32, 256, 128], "bytes of shared memory"),
    ([128, 32, 16], "different iteration"),
)


def test_program_runtime_cannot_replace_the_device_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        bound = wp.gated._bind_isolated((*wp.operands(n=512, width=256), "swiglu"))
        assert bound.host_function is not None
        monkeypatch.setattr(bound.host_function.definition, "name", "tc_prog")
        monkeypatch.setattr(bound.kernel, "name", "tc_prog")
        code = bound.to_code(bound.config_spec.default_config())
    tree = ast.parse(code)
    (helper,) = [
        alias.asname
        for stmt in tree.body
        if isinstance(stmt, ast.Import)
        for alias in stmt.names
        if alias.name.endswith("._tcgen05_worklist_program_runtime")
    ]
    assert helper != "_helion_tc_prog"
    assert f"{helper}.lanes_hold(" in code
    assert "def _helion_tc_prog(" in code
    assert "_launcher(_helion_tc_prog," in code


def test_worklist_admission_and_generic_split_exchange_have_separate_layouts() -> None:
    """The worklist gate keeps its native plan; ordinary configs use a proved exchange."""
    require_cute_codegen()
    gated = _bound("gated", "swiglu", 512, 256)
    assert gated.config_spec.tcgen05.grouped_worklist_program
    with cute_epilogue.gb300_render_target():
        for block_sizes, refusal in _GENERIC_BLOCK_SIZES:
            config = helion.Config(block_sizes=block_sizes)
            if refusal is None:
                source = gated.to_code(config)
                assert "split_smem" in source and "compressed tile split" in source
            else:
                with pytest.raises(exc.BackendUnsupported, match=refusal):
                    gated.to_code(config)

    kept = _bound("pointwise")
    spec = kept.config_spec
    assert not spec.tcgen05.grouped_worklist_program
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-LIMIT"
    assert "requires hl.split of a view" in decline.message
    default = spec.default_config()
    assert not any(key.startswith("tcgen05") for key in default.config)
    assert not any(
        seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
    )
    with cute_epilogue.gb300_render_target():
        for config in (default, helion.Config(block_sizes=[64, 64, 64])):
            code = kept.to_code(config, output_origin_lines=False)
            assert "tcgen05" not in code and "tanh" in code


def _without_program(
    monkeypatch: pytest.MonkeyPatch, kernel: helion.Kernel, args: tuple[object, ...]
) -> ConfigSpec:
    """The config spec of ``kernel`` bound without asking for a worklist's
    program: the kernel as it is without the planner."""
    monkeypatch.setattr(
        cute_mma, "_rank3_rhs_program_store_info", lambda *args, **kwargs: None
    )
    with cute_epilogue.gb300_render_target():
        return kernel._bind_isolated(args).config_spec


# 8 cases: one statement of each kind dead-code elimination keeps that a
# kernel can write beside the gate (a store, a print, a prefetch, an atomic,
# an instruction that is not declared pure, an assertion: six node targets,
# each with its own entry in ``fx_side_effects.is_impure_node``), and two
# that leave no node behind: the instruction declared pure, and random
# numbers nothing reads.
@pytest.mark.parametrize(
    "beside",
    [
        "store",
        "print",
        "prefetch",
        "atomic",
        "assembly",
        "assert",
        "pure_assembly",
        "random",
    ],
)
def test_statement_with_an_effect_beside_the_program_leaves_the_kernel_what_it_was(
    beside: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lanes of a worklist run the program; the rest of the tile's body
    runs once a thread, where the collective path refuses a store of
    per-element tile coordinates and renders a print of them with a constant
    in the element's place.  A statement with an effect beside the gate that
    the program does not own (one dead-code elimination keeps) therefore
    leaves the kernel what it is without the planner: no tcgen05 candidate
    and no program, the default config and the seed list of a bind that never
    asks for a program, and that default's refusal: of the split, or, before
    it, of an assertion in a root of this shape.

    An instruction declared pure whose result nothing reads is no statement
    of the graph, and neither are random numbers nothing reads (the draw is
    a function of its seed and position, with no state to advance): the
    graph is the gate's alone, and the kernel keeps its program."""
    require_cute_codegen()
    vectors = [torch.empty([512], dtype=torch.int32) for _ in range(2)]
    args = (*wp.operands(n=512, width=256), *vectors, beside)
    with cute_epilogue.gb300_render_target():
        bound = wp.gated_beside._bind_isolated(args)
    spec = bound.config_spec
    default = spec.default_config()
    if beside in ("pure_assembly", "random"):
        assert spec.tcgen05.grouped_worklist_program
        assert spec.tcgen05.epilogue_decline is None
        assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
        return
    assert not spec.tcgen05.search_enabled
    assert not spec.tcgen05.grouped_worklist_program
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-REGION"
    assert "an effect of its own beside the contraction's store" in decline.message
    assert (
        decline.location is not None and "cute_worklist_program.py" in decline.location
    )
    assert not any(key.startswith("tcgen05") for key in default.config)

    unasked = _without_program(monkeypatch, wp.gated_beside, args)
    assert unasked.tcgen05.epilogue_decline is None
    assert default.config == unasked.default_config().config
    seeds = list(spec.compiler_seed_configs)
    assert seeds == list(unasked.compiler_seed_configs)
    assert not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
    refusal = (
        "requires a supported complete fragment root"
        if beside == "assert"
        else "consumed by split"
    )
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.BackendUnsupported, match=refusal),
    ):
        bound.to_code(default, output_origin_lines=False)


def _bind_operands(case: str) -> tuple[torch.Tensor, ...]:
    """The operands of the gate over 512 columns (``whole``), or with one
    fact changed that the worklist heuristic asks before it seeds."""
    if case == "rows":
        # not whole 256-row tiles
        return wp.operands(rows=896, width=256)
    if case == "columns":
        # no 128-column tile
        return wp.operands(n=64, width=32)
    if case == "reduction":
        # not whole tiles of 64 of K
        return wp.operands(k=96, width=256)
    a, weight, *rest = wp.operands(width=256)
    if case == "n_major":
        # weights stored [G, K, N]
        weight = weight.transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "row_stride":
        # the rows of A lie 8 elements apart
        a = torch.empty((1024, 136), dtype=a.dtype)[:, :128]
    elif case == "base":
        # A starts 2 bytes into its storage: no TensorMap addresses it
        a = torch.empty(a.numel() + 1, dtype=a.dtype)[1:].view(a.shape)
    elif case == "weight_stride":
        # the rows of a group's matrix lie 8 elements apart (16 bytes: a
        # TensorMap addresses them)
        weight = torch.empty((4, 512, 136), dtype=weight.dtype)[:, :, :128]
    elif case == "weight_base":
        # the weights start 2 bytes into their storage
        weight = torch.empty(weight.numel() + 1, dtype=weight.dtype)[1:].view(
            weight.shape
        )
    return (a, weight, *rest)


# One axis, 9 cases: the binds the heuristic seeds (whole tiles; weights
# stored N-major), then one bind for each fact the proof asks, each declined
# by its own line of it: the three extents, the layout of A, the layout of
# the weights, and a TensorMap of either.
@pytest.mark.parametrize(
    ("case", "seeded"),
    [
        ("whole", True),
        ("n_major", True),
        ("rows", False),
        ("columns", False),
        ("reduction", False),
        ("row_stride", False),
        ("base", False),
        ("weight_stride", False),
        ("weight_base", False),
    ],
)
def test_program_is_planned_exactly_where_a_worklist_is_the_default(
    case: str, seeded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kernel with a program is a tcgen05 candidate: the search surface
    narrows its block sizes to tcgen05 tiles and the seeds it had go.  The
    worklist heuristic then seeds worklists on whole tiles of 256 rows, 128
    columns and 64 of K, over compact operands that a TensorMap addresses.
    A bind without one of these facts would have neither a worklist nor the
    default and the seeds it had, so the proof declines it and says which
    fact: the kernel is then what it is without the planner, with that
    bind's default config and seed list.  The search is enabled, and the
    program planned, exactly where a worklist is the default; every seed of
    such a bind is a worklist, the only lowering that compiles the kernel."""
    args = (*_bind_operands(case), "swiglu")
    with cute_epilogue.gb300_render_target():
        spec = wp.gated._bind_isolated(args).config_spec
    default = spec.default_config()
    planned = default.config.get("tcgen05_grouped_mode") == "worklist_nm"
    assert planned == seeded
    assert spec.tcgen05.search_enabled == planned
    assert spec.tcgen05.grouped_worklist_program == planned
    seeds = list(spec.compiler_seed_configs)
    if seeded:
        assert spec.tcgen05.epilogue_decline is None
        assert seeds and all(
            seed.get("tcgen05_grouped_mode") == "worklist_nm" for seed in seeds
        )
        return
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-LIMIT"
    assert "a bind the worklist's heuristic seeds" in decline.message
    fact = "whole tiles" if case in ("rows", "columns", "reduction") else "compact"
    assert fact in decline.message
    unasked = _without_program(monkeypatch, wp.gated, args)
    assert default.config == unasked.default_config().config
    assert seeds == list(unasked.compiler_seed_configs)
    assert not any(key.startswith("tcgen05") for key in default.config)


# 5 cases: the kernel's index type over the layout's.  A worklist's schedule
# reads a layout of the row indices' type, and a 64-bit layout under 32-bit
# indices; 64-bit indices over a 32-bit layout and unsigned indices are
# pairings whose worklist does not render.
@pytest.mark.parametrize(
    ("index_dtype", "layout_dtype", "planned"),
    [
        (torch.int32, torch.int32, True),
        (torch.int32, torch.int64, True),
        (torch.int64, torch.int64, True),
        (torch.int64, torch.int32, False),
        (torch.uint32, torch.int64, False),
    ],
)
def test_program_needs_row_indices_the_schedule_reads_the_layout_in(
    index_dtype: torch.dtype,
    layout_dtype: torch.dtype,
    planned: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel has 64-bit indices by its ``index_dtype``, or, chosen for
    it, with an operand of more than ``2**31 - 1`` elements.  Over a layout
    of 32-bit offsets no worklist config of such a kernel renders, and none
    under unsigned indices (``cute_mma.worklist_schedule_reads_layout``), so
    a program is not planned for it: the kernel is what it is without the
    planner, with that bind's default config and seed list, and the decline
    says why.  The other pairings keep the program, and its default
    renders."""
    require_cute_codegen()
    kernel = helion.kernel(wp.gated.fn, **{**_SETTINGS, "index_dtype": index_dtype})
    a, weight, offsets, out = wp.operands(width=256)
    args = (a, weight, offsets.to(layout_dtype), out, "swiglu")
    with cute_epilogue.gb300_render_target():
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        default = spec.default_config()
        assert spec.tcgen05.grouped_worklist_program == planned
        if planned:
            assert default.config["tcgen05_grouped_mode"] == "worklist_nm"
            assert wp.WORKLIST_PROGRAM in bound.to_code(
                default, output_origin_lines=False
            )
            return
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-LIMIT"
    assert "row indices the worklist's schedule reads its layout in" in decline.message
    unasked = _without_program(monkeypatch, kernel, args)
    assert default.config == unasked.default_config().config
    assert list(spec.compiler_seed_configs) == list(unasked.compiler_seed_configs)
    assert "tcgen05_grouped_mode" not in default.config


def test_program_without_the_heuristics_takes_a_worklist_config() -> None:
    """Disabling heuristic seeds keeps the generic default and the explicit worklist."""
    require_cute_codegen()
    kernel = helion.kernel(
        wp.gated.fn, **{**_SETTINGS, "disable_autotuner_heuristics": True}
    )
    with cute_epilogue.gb300_render_target():
        bound = kernel._bind_isolated((*wp.operands(width=256), "swiglu"))
        spec = bound.config_spec
        default = spec.default_config()
        assert spec.tcgen05.grouped_worklist_program
        assert "tcgen05_grouped_mode" not in default.config
        assert not list(spec.compiler_seed_configs)
        ordinary = bound.to_code(default, output_origin_lines=False)
        assert "split_smem" in ordinary and "compressed tile split" in ordinary
        assert wp.WORKLIST_PROGRAM not in ordinary
        code = bound.to_code(wp.worklist_config("nm"), output_origin_lines=False)
    assert wp.WORKLIST_PROGRAM in code


# 3 cases: the one subscript written with the tile's index tensor.  The
# columns of a program's store are the planner's to match; the two operands
# of the contraction are the worklist's.
@pytest.mark.parametrize("spelling", ["saved", "load", "weight"])
def test_subscript_written_as_the_tile_or_its_index_is_one_kernel(
    spelling: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``x[rows, tile]`` and ``x[rows[:, None], tile.index]`` name the same
    elements, and where a program's stores are matched the graph still holds
    the index tensor as a node of its own.  The columns of a program's store
    are read alike in both spellings (``_worklist_columns``): the kernel is
    the same candidate, with the same default config, seed list and code.

    An operand of the contraction written with the index tensor is matched
    below the planner, where the worklist itself is not recognised (the
    plain worklist written so has the generic lowering): no program is
    planned, and the kernel is what it is without the planner."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(width=256)
    saved = torch.empty((a.shape[0], 512), dtype=a.dtype)
    args = (a, weight, offsets, out, saved)
    with cute_epilogue.gb300_render_target():
        tiles = wp.gated_product._bind_isolated((*args, "tile"))
        bound = wp.gated_product._bind_isolated((*args, spelling))
    spec, reference = bound.config_spec, tiles.config_spec
    assert reference.tcgen05.grouped_worklist_program
    default = spec.default_config()
    seeds = list(spec.compiler_seed_configs)
    if spelling == "saved":
        assert spec.tcgen05.search_enabled
        assert spec.tcgen05.grouped_worklist_program
        assert default.config == reference.default_config().config
        assert seeds == list(reference.compiler_seed_configs)
        with cute_epilogue.gb300_render_target():
            code, other = (
                kernel.to_code(default, output_origin_lines=False)
                for kernel in (bound, tiles)
            )
        assert wp.WORKLIST_PROGRAM in code and code == other
        return
    assert not spec.tcgen05.search_enabled
    assert not spec.tcgen05.grouped_worklist_program
    unasked = _without_program(monkeypatch, wp.gated_product, (*args, spelling))
    assert default.config == unasked.default_config().config
    assert seeds == list(unasked.compiler_seed_configs)
    assert not any(key.startswith("tcgen05") for key in default.config)
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.BackendUnsupported, match="consumed by split"),
    ):
        bound.to_code(default, output_origin_lines=False)


def _needs_exclusive_root(seed: helion.Config) -> bool:
    """A worklist seed whose render asks that the contraction be its root's
    one effect: a one-CTA worklist, or immutable weights."""
    return (
        seed.get("tcgen05_cluster_m", 1) == 1
        or seed.get("tcgen05_grouped_full_allocation_a") is True
    )


def _first_guarded(seeds: Sequence[helion.Config], kind: str) -> helion.Config:
    """The first of the gate's ``seeds`` of a worklist that asks for an
    exclusive root (``_needs_exclusive_root``) and so stores into the
    caller's output behind the launch guard: the first one-CTA worklist
    (``one_cta``), or the first two-CTA worklist of immutable weights
    (``immutable``)."""
    asking = [seed for seed in seeds if _needs_exclusive_root(seed)]
    if kind == "one_cta":
        return next(seed for seed in asking if seed.get("tcgen05_cluster_m", 1) == 1)
    return next(seed for seed in asking if seed.get("tcgen05_cluster_m") == 2)


def _guarded_seed(kind: str) -> helion.Config:
    """``_first_guarded`` of the gate's seeds over 512 columns."""
    seeds = _bound("gated", "swiglu", 512, 256).config_spec.compiler_seed_configs
    return _first_guarded(seeds, kind)


@functools.cache
def _guarded_gate(kind: str) -> str:
    """The render of ``_guarded_seed(kind)``."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        return _bound("gated", "swiglu", 512, 256).to_code(
            _guarded_seed(kind), output_origin_lines=False
        )


def test_program_of_several_stores_is_seeded_what_it_renders() -> None:
    """A worklist's seeds are listed by sizes and prices.  A one-CTA worklist
    and immutable weights also need, when they are rendered, a contraction that
    is its root's one effect: a store into an output that is fresh or behind
    the launch guard.  The gate is one, and a program of several stores is
    not, so its seeds are the gate's without those worklists, which its
    render refuses for that reason.  A program that stores into rows of a
    flat buffer has neither worklist for a reason of its own, whatever
    else it stores: its rows need the row map of each group
    (``test_window_of_a_buffer_the_kernel_allocates_keeps_its_row_maps``)."""
    require_cute_codegen()
    gate = _bound("gated", "swiglu", 512, 256)
    seeds = list(gate.config_spec.compiler_seed_configs)
    one_cta, immutable = _guarded_seed("one_cta"), _guarded_seed("immutable")
    assert immutable.get("tcgen05_grouped_full_allocation_a") is True
    for kind in ("one_cta", "immutable"):
        assert wp.WORKLIST_PROGRAM in _guarded_gate(kind)
    row_maps = "reads each group's rows through the group's own row map"
    for several, reasons in (
        (
            _training("gated_saved"),
            ("one-CTA device worklists require", "full-allocation physical A requires"),
        ),
        (_window("gated_saved_window"), (row_maps, row_maps)),
    ):
        kept = list(several.config_spec.compiler_seed_configs)
        assert kept == [seed for seed in seeds if not _needs_exclusive_root(seed)]
        assert kept[0] == seeds[0]
        for seed, reason in zip((one_cta, immutable), reasons, strict=True):
            with (
                cute_epilogue.gb300_render_target(),
                pytest.raises(exc.BackendUnsupported, match=reason),
            ):
                several.to_code(seed, output_origin_lines=False)


def test_window_of_a_buffer_the_kernel_allocates_keeps_its_row_maps() -> None:
    """A program with one store, into a tensor the kernel allocates, is its
    root's one effect: the gate into an output of its own is seeded the
    one-CTA worklists and the immutable inputs.  Where that store goes to
    rows of a flat buffer, the worklist keeps the rows of a group that lie
    ahead of the packed operand, behind the rows the operand has of the
    group: behind the end of the group's own row map, where the boxes load
    zeros.  An immutable map over the whole operand has other groups' rows
    there.  So such a program is seeded the worklists of the mutable
    descriptors alone, in both orientations, its rows are read through the
    map of each group, and a config that names a worklist of the other kind
    is refused by name."""
    require_cute_codegen()
    a, weight, offsets, _out = wp.operands()
    field = torch.empty([2], dtype=torch.int64)
    with cute_epilogue.gb300_render_target():
        gate = wp.gated_fresh._bind_isolated((a, weight, offsets, "swiglu"))
        window = wp.gated_fresh_window._bind_isolated(
            (a, weight, offsets, field, "swiglu")
        )
    assert window.config_spec.tcgen05.grouped_worklist_program
    seeds = list(gate.config_spec.compiler_seed_configs)
    asking = [seed for seed in seeds if _needs_exclusive_root(seed)]
    one_cta = next(seed for seed in asking if seed.get("tcgen05_cluster_m", 1) == 1)
    immutable = next(
        seed
        for seed in asking
        if seed.get("tcgen05_cluster_m") == 2
        and seed.get("tcgen05_grouped_worklist_orientation") == "mn"
    )
    assert immutable.get("tcgen05_grouped_full_allocation_a") is True
    kept = list(window.config_spec.compiler_seed_configs)
    assert not any(_needs_exclusive_root(seed) for seed in kept)
    assert {
        seed.get("tcgen05_grouped_worklist_orientation", "nm") for seed in kept
    } == {
        "nm",
        "mn",
    }
    with cute_epilogue.gb300_render_target():
        code = window.to_code(kept[0], output_origin_lines=False)
        assert wp.WORKLIST_PROGRAM in code
        assert "tcgen05_grouped_tensormap_map_rows = " in code
        for seed in (one_cta, immutable):
            with pytest.raises(
                exc.BackendUnsupported,
                match="reads each group's rows through the group's own row map",
            ):
                window.to_code(seed, output_origin_lines=False)


# 4 binds: every tensor alive, the packed operand dead, the weights dead (the
# two a TensorMap addresses), and every tensor dead.
def test_program_renders_whichever_tensors_of_its_bind_have_died() -> None:
    """A render has no call arguments: it reads the bind's tensors through
    weak references, those still alive.  What the bind's operands say of a
    program (``_worklist_program_bind_decline``: a TensorMap proof on the
    alignment facts the runtime recorded at the bind) is the binding's,
    found once and kept with the tiles whose lanes run the program.  What
    the planner proves of the layout, the destinations and a window's field
    (no store of the kernel writes the first or the last, no two stores one
    destination) it asks in every render, of the facts the bind recorded of
    its tensors' memory, which outlive them.  So the default of a program is
    the worklist that stores it, with the same code, whichever tensors have
    died since the bind."""
    require_cute_codegen()
    codes = []
    for dead in ((), (0,), (1,), (0, 1, 2, 3, 4, 5)):
        a, weight, offsets, out = wp.operands(n=512, width=256)
        buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
        field = torch.empty([2], dtype=torch.int64)
        operands = (a, weight, offsets, out, buffer, field)
        arguments = [
            value.clone() if index in dead else value
            for index, value in enumerate(operands)
        ]
        with cute_epilogue.gb300_render_target():
            bound = wp.gated_saved_window._bind_isolated((*arguments, "swiglu"))
            del arguments
            gc.collect()
            default = bound.config_spec.default_config()
            codes.append(bound.to_code(default, output_origin_lines=False))
    assert wp.WORKLIST_PROGRAM in codes[0]
    assert all(code == codes[0] for code in codes[1:])


# The program kernels of this module whose seed lists differ, bound for the
# GB300 model as ``_bound`` binds: the gate into a caller's output; a long
# gate (SiTU), whose list also holds two epilogue warp groups and the forms
# of the lanes' subtile loop; the gate into an output of its own (M,N
# worklists on immutable inputs, K tiles of 128); and the gate with stores of
# the product it gates, in a tensor and in a window.
_SEEDED = ("gated", "long", "gated_fresh", "gated_saved", "gated_saved_window")


@functools.cache
def _seeded(name: str) -> BoundKernel[object]:
    """A kernel of ``_SEEDED``, bound once a module."""
    if name == "gated_saved":
        return _training(name)
    if name == "gated_saved_window":
        return _window(name)
    if name == "gated_fresh":
        with cute_epilogue.gb300_render_target():
            return wp.gated_fresh._bind_isolated((*wp.operands()[:3], "swiglu"))
    return _bound("gated", "situ" if name == "long" else "swiglu", 512, 256)


# 5 cases: the kernels of ``_SEEDED``.
@pytest.mark.parametrize("name", _SEEDED)
def test_every_seed_of_a_program_is_a_worklist_of_its_kernel(name: str) -> None:
    """A seed is a config the compiler offers a search to start from.  The
    lists are read as lists here, not rendered seed by seed.  Every seed of a
    program takes a worklist for its registered tiles and a
    config of its kernel as it is written: normalizing it changes no value.
    The gate into one output is seeded the worklists that ask for an
    exclusive root, with one CTA and with two, and a program of several
    stores none of them (their lists are the gate's without those:
    ``test_program_of_several_stores_is_seeded_what_it_renders``).  What a
    seed renders and whether it launches is asked of one seed of each kind
    (``test_one_seed_of_each_path_renders_and_launches``), and every seed is
    of those kinds (``test_no_seed_makes_a_choice_that_no_path_renders``)."""
    spec = _seeded(name).config_spec
    seeds = list(spec.compiler_seed_configs)
    assert len(seeds) > 30
    with cute_epilogue.gb300_render_target():
        for seed in seeds:
            assert seed["tcgen05_grouped_mode"] == "worklist_nm"
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config
    asking = [seed for seed in seeds if _needs_exclusive_root(seed)]
    if name in ("gated_saved", "gated_saved_window"):
        assert not asking
    else:
        assert {seed.get("tcgen05_cluster_m", 1) for seed in asking} == {1, 2}


def _mn(seed: helion.Config) -> bool:
    """Whether a worklist seed is of the M,N orientation."""
    return seed.get("tcgen05_grouped_worklist_orientation") == "mn"


# What the sizes of a worklist seed are in: its two tiles, the depth of its
# operand ring and the registers of its consumer warps.  Whatever else a seed
# names is a choice between kinds of worklist (``_choices``).
_SIZES = frozenset(
    {
        "tcgen05_grouped_worklist_source_m_tile",
        "tcgen05_grouped_worklist_mma_n",
        "tcgen05_ab_stages",
        "tcgen05_consumer_regs",
    }
)
_RESERVED_SMS = "tcgen05_grouped_static_reserved_sms"


def _choices(seed: helion.Config) -> set[tuple[str, str]]:
    """What ``seed`` names beyond its sizes (``_SIZES``), value by value."""
    return {
        (key, repr(value)) for key, value in seed.config.items() if key not in _SIZES
    }


# The paths the seeds of a program take: kinds of worklist that render other
# code or launch through other checks, each named by the choice its seed
# makes, and the operand ring only a program has room for, which is a size.
# Between them the paths' seeds name every choice that a seed of the lists
# names (``test_no_seed_makes_a_choice_that_no_path_renders``).  path -> the
# kernel of ``_SEEDED`` whose list its seed is taken from.
_PATHS = {
    "N,M": "gated",
    "M,N": "gated",
    "one CTA": "gated",
    "four CTAs": "gated",
    "immutable weights": "gated",
    "two CTAs an SM": "gated",
    "reserved SMs": "gated",
    "deep ring": "gated",
    "two warp groups": "long",
    "looped subtiles": "long",
    "unrolled subtiles": "long",
    "M,N on immutable inputs": "gated_fresh",
    "K tiles of 128": "gated_fresh",
}


def _path_seed(path: str) -> helion.Config:
    """The seed of ``path``: the first one of its kernel's list (``_PATHS``)
    that makes the path's choice."""
    if path == "one CTA":
        return _guarded_seed("one_cta")
    if path == "immutable weights":
        return _guarded_seed("immutable")
    seeds = list(_seeded(_PATHS[path]).config_spec.compiler_seed_configs)
    if path == "deep ring":
        # The deeper of the two rings of 256 rows by 192 columns, which a
        # worklist with an output ring has no room for
        # (``test_program_takes_the_operand_ring_its_footprint_admits``).
        return max(
            (seed for seed in seeds if _mn(seed) and _mn_tile(seed) == (256, 192)),
            key=operator.itemgetter("tcgen05_ab_stages"),
        )
    wanted: Callable[[helion.Config], bool] = {
        "N,M": lambda seed: not _mn(seed) and not _needs_exclusive_root(seed),
        "M,N": _mn,
        "four CTAs": lambda seed: seed.get("tcgen05_cluster_n") == 2,
        "two CTAs an SM": lambda seed: seed.get("num_sm_multiplier") == 2,
        "reserved SMs": lambda seed: seed.get(_RESERVED_SMS) is not None,
        "two warp groups": lambda seed: (
            seed.get("tcgen05_epi_warp_groups", 1) == 2 and seed.get(_SUBTILES) is None
        ),
        "looped subtiles": lambda seed: seed.get(_SUBTILES) == "looped",
        "unrolled subtiles": lambda seed: seed.get(_SUBTILES) == "unrolled",
        "M,N on immutable inputs": lambda seed: (
            _mn(seed) and seed.get("tcgen05_grouped_full_allocation_a") is True
        ),
        "K tiles of 128": lambda seed: seed.get("tcgen05_grouped_ab_tile_k") == 128,
    }[path]
    return next(seed for seed in seeds if wanted(seed))


@functools.cache
def _path_code(path: str) -> str:
    """The render of ``_path_seed(path)``, once a module."""
    if path == "one CTA":
        return _guarded_gate("one_cta")
    if path == "immutable weights":
        return _guarded_gate("immutable")
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        return _seeded(_PATHS[path]).to_code(
            _path_seed(path), output_origin_lines=False
        )


# 13 cases, one axis: the paths of ``_PATHS``.  Each is a kind of worklist
# that renders other code than the others or launches through other checks,
# so each takes a render of its own; the seeds that make one choice differ in
# their sizes and in their other choices, and the first of them stands for
# it.
@pytest.mark.parametrize("path", _PATHS)
def test_one_seed_of_each_path_renders_and_launches(path: str) -> None:
    """A seed has to render a worklist that runs the program, and that
    worklist has to launch on the tensors the kernel was bound with: a seed
    the launcher refuses is no start for a search, however well it renders.
    One seed of each path is rendered and marshalled as a raw launch on the
    CPU: the two orientations; clusters of one CTA and of four; immutable
    weights; two CTAs an SM and SMs kept free; the operand ring only a
    program has room for; two epilogue warp groups and both forms of the
    subtile loop; and the two families only an output of the kernel's own is
    seeded.  A seed that asks for an exclusive root launches into a caller's
    output behind the guard: the one-CTA worklist, immutable weights, and
    the first seeds of the two scheduler choices, which are one-CTA
    worklists.

    A path is one choice.  The lists also hold combinations of them (K tiles
    of 128 on immutable inputs, the looped form on two warp groups), which
    are not rendered one by one; every seed is held to the choices rendered
    here (``test_no_seed_makes_a_choice_that_no_path_renders``).  The kernels
    with several stores have no path of their own: their lists are the
    gate's without the worklists that ask for an exclusive root, and their
    worklists are rendered and launched from explicit configs
    (``test_launch_keeps_the_tensors_the_lanes_address``)."""
    seed = _path_seed(path)
    code = _path_code(path)
    assert wp.WORKLIST_PROGRAM in code
    plans: list[dict[str, Any]] = wrapper_plans(code)
    (group,) = [
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    ]
    (operands,) = [plan for plan in plans if plan["kind"] == "tcgen05_ab_tma"]
    # The render is the seed's: its orientation (a plan names N,M and leaves
    # M,N unnamed), its cluster, its operand ring and K tile, its immutable
    # inputs, its SM multiplier and reserved SMs (a plan names them where the
    # seed does), its warp groups (the lanes walk rounds with several groups
    # alone) and the form it names.
    assert group.get("orientation", "mn") == ("mn" if _mn(seed) else "nm")
    cluster = (seed["tcgen05_cluster_m"], seed["tcgen05_cluster_n"])
    assert (operands["cluster_m"], operands["cluster_n"]) == cluster
    assert operands["ab_stage_count"] == seed["tcgen05_ab_stages"]
    assert operands["bk"] == (seed.get("tcgen05_grouped_ab_tile_k") or 64)
    immutable = seed.get("tcgen05_grouped_full_allocation_a") is True
    assert (operands.get("full_allocation_a") is True) == immutable
    assert group.get("num_sm_multiplier") == seed.get("num_sm_multiplier")
    assert group.get(_RESERVED_SMS) == seed.get(_RESERVED_SMS)
    groups = seed.get("tcgen05_epi_warp_groups", 1)
    assert ("tcgen05_program_round" in code) == (groups != 1)
    if (form := seed.get(_SUBTILES)) is not None:
        # (the first seed that names the looped form is on one group, the
        # first that names the unrolled one on two:
        # ``test_long_program_seeds_both_forms_of_the_subtile_loop``)
        assert groups == {"looped": 1, "unrolled": 2}[form]
        unrolled = "for tcgen05_program_round in cutlass.range_constexpr("
        assert {"looped": _LOOPED, "unrolled": unrolled}[form] in code
    # The guard is the launch's where the seed asks for an exclusive root
    # and the output is the caller's (``gated_fresh`` stores into its own).
    guarded = _needs_exclusive_root(seed) and _PATHS[path] != "gated_fresh"
    assert (group.get("borrowed_d_dtype") is not None) == guarded
    a, weight, offsets, out = wp.operands(n=512, width=256)
    bound = {"offsets": offsets, "a": a, "weight": weight, "out": out}
    _relaunch(code, **bound)
    with pytest.raises(exc.BackendUnsupported, match="'out' is not one"):
        _relaunch(code, **{**bound, "out": out[:512]})


def test_no_seed_makes_a_choice_that_no_path_renders() -> None:
    """One seed can stand for a path because the other seeds of the lists
    differ from the paths' seeds in sizes alone, or in which of the paths'
    choices they combine: beyond its sizes (``_SIZES``) every seed of every
    list names only what the seed of some path names, value by value, and
    each of those is rendered and launched
    (``test_one_seed_of_each_path_renders_and_launches``).  A seed of a new
    kind fails here until a path renders it."""
    rendered: set[tuple[str, str]] = set()
    for path in _PATHS:
        rendered |= _choices(_path_seed(path))
    for name in _SEEDED:
        for seed in _seeded(name).config_spec.compiler_seed_configs:
            assert _choices(seed) <= rendered, (name, _choices(seed) - rendered)


def test_plan_of_a_program_costs_the_same_however_wide_the_contraction_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan makes the program global: every destination column with the
    source columns it reads, and the period of that relation.  How a
    store's columns move from one column tile to the next is read off its
    index, two periods of column tiles are evaluated, and every later one
    repeats them.  The gate's columns repeat after one tile, so its relation
    is not written out for the column axis.  (A store whose period is a
    share of the axis, columns rotated by a quarter of it, is written out
    for two such periods: its plan's work grows with the axis.)

    Counted here, at 512 columns and at 8,192: the evaluations of an index
    (the work that was once done for every column) and the plans.  A bind
    makes one plan for each physical tile a worklist has, whoever asks (the
    proof that a worklist runs the program, the heuristic, the seeds); a
    render makes one more, its configuration's own on its own copy of the
    graphs, and the next render of the same config as many."""
    require_cute_codegen()
    counts: collections.Counter[str] = collections.Counter()
    compile_index = _Index.compile
    plan = planner._plan

    def counting_compile(index: _Index) -> Callable[[dict[str, int]], int]:
        evaluate = compile_index(index)

        def counted(values: dict[str, int]) -> int:
            counts["evaluations"] += 1
            return evaluate(values)

        return counted

    def counting_plan(*args: Any, **kwargs: Any) -> Any:
        counts["plans"] += 1
        return plan(*args, **kwargs)

    monkeypatch.setattr(_Index, "compile", counting_compile)
    monkeypatch.setattr(planner, "_plan", counting_plan)
    seen = []
    for columns in (512, 8192):
        counts.clear()
        steps = []
        with cute_epilogue.gb300_render_target():
            bound = wp.gated._bind_isolated(
                (*wp.operands(n=columns, width=columns // 2), "swiglu")
            )
            steps.append(dict(counts))
            default = bound.config_spec.default_config()
            for _render in range(2):
                counts.clear()
                assert wp.WORKLIST_PROGRAM in bound.to_code(default)
                steps.append(dict(counts))
        seen.append(steps)
    narrow, wide = seen
    assert narrow == wide
    bind, render, again = narrow
    tiles = len(planner._NM_COLUMN_TILES) + len(
        TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
    )
    assert bind["plans"] == tiles
    assert render == again and render["plans"] == 1
    assert 0 < render["evaluations"] < bind["evaluations"]


def test_render_leaves_none_of_its_graphs_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan names the nodes of the graphs it was made on, and every render
    has graphs of its own: copies of the binding's, of the same config too.
    No plan is kept (the binding keeps what its proof found by the
    program's text, ``CuteEnvState.worklist_program_tiles``): a render plans
    the tile of its configuration once, and no copy of the graphs outlives
    it, however often the config is rendered."""
    require_cute_codegen()
    bound = _bound("gated", "swiglu", 512, 256)
    # The graphs of every plan that is made, held weakly.
    planned_on: list[list[weakref.ReferenceType[torch.fx.Graph]]] = []
    plan_stores = planner._plan_stores

    def recording_plan(*args: Any, **kwargs: Any) -> Any:
        planned_on.append([weakref.ref(info.graph) for info in args[0]])
        return plan_stores(*args, **kwargs)

    monkeypatch.setattr(planner, "_plan_stores", recording_plan)
    default = bound.config_spec.default_config()
    with cute_epilogue.gb300_render_target():
        for _render in range(2):
            code = bound.to_code(default, output_origin_lines=False)
            assert wp.WORKLIST_PROGRAM in code
    # Each render planned once, on copies that are gone with its pass.
    gc.collect()
    assert len(planned_on) == 2 and all(planned_on)
    assert not any(graph() is not None for graphs in planned_on for graph in graphs)


def test_instruction_that_is_not_declared_pure_is_no_program() -> None:
    """The instruction of a gate is the program's own where the call
    declares it pure (the fifth argument of ``hl.inline_asm_elementwise``)
    and it is scalar arithmetic on registers.  One that is not declared pure
    is an effect no lane owns: the planner has no operator for it, and the
    kernel is what it was."""
    spec = _bound("gated", "quartered_undeclared", 512, 256).config_spec
    assert _bound("gated", "quartered", 512, 256).config_spec.tcgen05.search_enabled
    assert not spec.tcgen05.search_enabled
    assert not spec.tcgen05.grouped_worklist_program
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-NODE"
    assert decline.node == "inline_asm_elementwise"
    assert not any(key.startswith("tcgen05") for key in spec.default_config().config)
    assert not any(
        seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
    )


# The print's own load of the element and the print of that value, in the
# generic lowering.
_PRINTED_ELEMENT = re.compile(
    r"(load_\d+) = \(kept\.iterator \+ cutlass\.Int32\(indices_\d+\) \* "
    r"cutlass\.Int32\(kept\.layout\.stride\[0\]\)\)\.load\(\)\n"
    r"\s*cute\.printf\('column \{\}', \1\)"
)


def test_pointwise_keeps_its_lowering_beside_a_print_and_on_padded_operands() -> None:
    """A kernel without the split is no program, so it keeps its lowering in
    full whatever stands beside its store and however its operands are
    stored: with a print of a column's element, which the generic code loads
    before it prints it (the lanes of a worklist would print a constant), and
    on weights or an ``A`` whose rows lie apart in their storage (a
    worklist's contiguity check would refuse them).  It is no tcgen05
    candidate, and its default config and its seeds are the collective
    heuristic's."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands()
    cases = (
        (wp.pointwise_beside, (a, weight, offsets, out, torch.empty([512]).int())),
        (
            wp.pointwise,
            (a, torch.empty((4, 512, 136)).bfloat16()[:, :, :128], offsets, out),
        ),
        (
            wp.pointwise,
            (torch.empty((1024, 136)).bfloat16()[:, :128], weight, offsets, out),
        ),
    )
    for kernel, args in cases:
        with cute_epilogue.gb300_render_target():
            bound = kernel._bind_isolated(args)
            spec = bound.config_spec
            default = spec.default_config()
            code = bound.to_code(default, output_origin_lines=False)
        assert not spec.tcgen05.search_enabled
        assert not spec.tcgen05.grouped_worklist_program
        assert spec.autotuner_heuristics == ["cute_collective_matmul"]
        assert default.config["block_sizes"] == [16, 16, 16]
        assert not any(key.startswith("tcgen05") for key in default.config)
        seeds = list(spec.compiler_seed_configs)
        assert seeds and not any(seed.get("tcgen05_grouped_mode") for seed in seeds)
        assert "tcgen05" not in code and "tanh" in code
        assert len(_PRINTED_ELEMENT.findall(code)) == (kernel is wp.pointwise_beside)


def test_one_cta_worklist_runs_a_program_into_an_output_of_its_own() -> None:
    """The one-CTA schedule takes a pure contraction into an output of its
    own.  The nodes of a program read the contraction's value and nothing
    else, so the gate into an output of its own keeps the schedule.  An
    instruction that is declared pure and is scalar arithmetic on registers
    alone has no effect to order, so a program with one keeps the schedule
    too; any other assembly stays an effect of unknown order."""
    require_cute_codegen()
    config = wp.worklist_config(
        tcgen05_cluster_m=1, tcgen05_grouped_worklist_source_m_tile=32
    )
    for activation in ("swiglu", "quartered"):
        with cute_epilogue.gb300_render_target():
            bound = wp.gated_fresh._bind_isolated((*wp.operands()[:3], activation))
            code = bound.to_code(config, output_origin_lines=False)
        assert wp.WORKLIST_PROGRAM in code and "tcgen05_tma_store_atom" not in code
        assert "cute.math.exp(" in code
        assert ("asm='div.rn.f32 $0, $1, $2;'" in code) == (activation == "quartered")

    graph = torch.fx.Graph()
    value = graph.placeholder("value")

    def call(asm: str, pure: bool) -> torch.fx.Node:
        return graph.call_function(
            hl.inline_asm_elementwise,
            (asm, "=f,f", [value], torch.float32, pure, 1),
        )

    assert _is_register_arithmetic(call("fma.rn.f32 $0, $1, $1, $1;", True))
    assert not _is_register_arithmetic(call("fma.rn.f32 $0, $1, $1, $1;", False))
    assert not _is_register_arithmetic(call("ld.global.f32 $0, [$1];", True))
    assert not _is_register_arithmetic(value)


def test_operands_no_lane_holds_together_are_no_program() -> None:
    """Operands 64 columns apart are in no lane's registers in either
    orientation: the kernel is no worklist, and a worklist config says why.
    The guarded scalar exchange can still lower its split."""
    bound = _bound("far_pairs", width=256)
    spec = bound.config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert "two lanes hold" in str(spec.tcgen05.epilogue_decline)
    assert _bound(
        "gated", "swiglu", 512, 256
    ).config_spec.tcgen05.grouped_worklist_program
    assert not _bound("plain").config_spec.tcgen05.grouped_worklist_program
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.InvalidConfig, match="two lanes hold"),
    ):
        bound.to_code(wp.worklist_config("nm"))


def test_program_that_only_an_mn_lane_holds_is_the_mn_worklist() -> None:
    """Operands four columns apart are in one M,N lane's registers and in no
    N,M lane's, whose registers hold columns eight apart.  The kernel is the
    program of an M,N worklist and of no other: its default and every seed
    are M,N worklists, and the default renders the program.  So it is on
    weights stored along N, which the M,N worklist takes where a program is
    bound: in the MMA's MN major mode, through the descriptors the worklist
    rewrites for every group, and on the column tiles such weights are
    seeded (whole swizzle units: no seed of 224 columns).  A sample of the
    search that names the N,M worklist there crosses over to one of those
    tiles, as it does on stored weights
    (``test_sample_of_a_program_only_an_mn_lane_holds_crosses_over``)."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        for case in ("whole", "n_major"):
            bound = wp.near_pairs._bind_isolated(_bind_operands(case))
            spec = bound.config_spec
            assert spec.tcgen05.grouped_worklist_program, case
            assert spec.tcgen05.epilogue_decline is None, case
            default = spec.default_config()
            seeds = list(spec.compiler_seed_configs)
            assert seeds and all(
                config.get("tcgen05_grouped_worklist_orientation") == "mn"
                for config in (default, *seeds)
            ), case
            widths = {seed["tcgen05_grouped_worklist_mma_n"] for seed in seeds}
            assert (224 in widths) == (case == "whole"), case
            code = bound.to_code(default, output_origin_lines=False)
            assert wp.WORKLIST_PROGRAM in code, case
            assert ("cute.nvgpu.OperandMajorMode.MN" in code) == (case == "n_major")
            if case == "n_major":
                generation = spec.create_config_generation()
                sample = generation.unflatten(
                    generation.flatten(wp.worklist_config("nm"))
                )
                assert sample["tcgen05_grouped_worklist_orientation"] == "mn"
                assert sample["tcgen05_grouped_worklist_mma_n"] in widths
                code = bound.to_code(sample, output_origin_lines=False)
                assert wp.WORKLIST_PROGRAM in code
                assert "cute.nvgpu.OperandMajorMode.MN" in code


def test_program_only_an_mn_lane_holds_needs_a_seeded_mn_tile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A program is planned where a tile that holds it gets a seed.  The
    seeds are priced against a CTA's shared memory, which the layout of the
    groups shares with the operand stages (``tcgen05_grouped_mn_tile_unseeded``,
    the heuristic's own condition).  A program that only an M,N lane holds
    is a program at 8,192 groups, where every seed is an M,N worklist and
    the default renders it, although the layout leaves the heuristic's N,M
    families no ring there: a program's own seeds are its ranking, and the
    first of them is its default.  At 12,288 groups no M,N tile gets a seed:
    the bind is declined, and has the default and the seeds it has without
    the planner.  (So has the gate, which an N,M lane holds as well: the
    N,M seeds are priced too, and the last of them goes at 9,493 groups,
    ``test_planner_and_nm_seeds_turn_at_the_same_group_count``.)"""
    require_cute_codegen()
    orientation = "tcgen05_grouped_worklist_orientation"
    with cute_epilogue.gb300_render_target():
        seeded = wp.near_pairs._bind_isolated(wp.operands(experts=8192, width=256))
        spec = seeded.config_spec
        assert spec.tcgen05.grouped_worklist_program
        default = spec.default_config()
        seeds = list(spec.compiler_seed_configs)
        assert seeds and all(
            config.get(orientation) == "mn" for config in (default, *seeds)
        )
        assert wp.WORKLIST_PROGRAM in seeded.to_code(default, output_origin_lines=False)

        args = wp.operands(experts=12288, width=256)
        spec = wp.near_pairs._bind_isolated(args).config_spec
        assert not spec.tcgen05.grouped_worklist_program
        decline = spec.tcgen05.epilogue_decline
        assert decline is not None and decline.code == "E-LIMIT"
        assert "the layout of 12288 groups" in decline.message

        gate = wp.gated._bind_isolated((*args, "swiglu")).config_spec
        assert not gate.tcgen05.grouped_worklist_program
        gate_decline = gate.tcgen05.epilogue_decline
        assert gate_decline is not None and gate_decline.code == "E-LIMIT"
        assert (
            "in tiles without a seed: the N,M orientation has no seed where one "
            "operand stage of a tile and the layout of 12288 groups"
        ) in gate_decline.message
    unasked = _without_program(monkeypatch, wp.near_pairs, args)
    assert spec.default_config().config == unasked.default_config().config
    assert list(spec.compiler_seed_configs) == list(unasked.compiler_seed_configs)


def test_mn_tile_is_seeded_by_the_seed_functions_conditions() -> None:
    """The conditions of an M,N seed on numbers alone
    (``tcgen05_grouped_mn_tile_unseeded``), which the heuristic's seeds and
    the proofs ahead of them share.  On the GB300's shared memory a tile of
    128 rows by 128 columns has two operand stages beside an output ring up
    to 9,133 groups, and beside the table of a program that stores into rows
    of a flat buffer up to 7,113: the first seed of a tile takes the
    shallower of the two rings, so both are asked.  Groups whose columns
    together pass what 32 bits count have no M,N seed, and weights stored
    along N have none at any count but at a bind that is offered the M,N
    worklist on them: there the same bounds hold, on the column tiles that
    are whole swizzle units.  (A bind of 2**31 columns is 256 GiB of
    weights: the numbers alone.)"""
    table = TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS

    def unseeded(
        groups: int,
        *,
        n: int = 512,
        k: int = 128,
        b_major: str = "k",
        column_tile: int = 128,
        output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
        offered: bool = False,
    ) -> str | None:
        return tcgen05_grouped_mn_tile_unseeded(
            groups=groups,
            n=n,
            k=k,
            b_major=b_major,
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            column_tile=column_tile,
            output_staging=output_staging,
            mn_major_b_offered=offered,
        )

    assert unseeded(9133) is None and unseeded(9134) is not None
    assert unseeded(7113, output_staging=table) is None
    assert unseeded(7114, output_staging=table) is not None
    # (staged subtiles and registers take less than the ring: the ring binds)
    for staging in (
        TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE,
        TCGEN05_GROUPED_OUTPUT_REGISTERS,
    ):
        assert unseeded(9133, output_staging=staging) is None
        assert unseeded(9134, output_staging=staging) is not None
    # The widest tile has its two stages up to fewer groups.
    assert unseeded(8314, column_tile=256) is None
    assert unseeded(8315, column_tile=256) is not None
    assert unseeded(2048, n=2**20 - 32, k=64) is None
    assert "pass 2**31 - 1" in str(unseeded(2048, n=2**20, k=64))
    assert "weights stored along N" in str(unseeded(4, b_major="n"))
    # Offered the M,N worklist, such weights are seeded on whole swizzle
    # units, 128, 192 and 256 columns of 2-byte elements, under the bounds of
    # weights stored along K.
    for column_tile in (128, 192, 256):
        assert unseeded(4, b_major="n", offered=True, column_tile=column_tile) is None
    unit = "no whole 128-byte swizzle unit of weights stored along N"
    assert unit in str(unseeded(4, b_major="n", offered=True, column_tile=224))
    assert unseeded(4, column_tile=224) is None
    assert unseeded(9133, b_major="n", offered=True) is None
    assert unseeded(9134, b_major="n", offered=True) is not None
    assert "pass 2**31 - 1" in str(
        unseeded(2048, n=2**20, k=64, b_major="n", offered=True)
    )


def test_nm_tile_is_seeded_by_the_seed_functions_conditions() -> None:
    """The condition of an N,M seed on numbers alone
    (``tcgen05_grouped_nm_tile_unseeded``), which the heuristic's device
    tiles and the proofs ahead of them share.  On the GB300's shared memory,
    less the seeds' headroom, the smallest device tile (the 128-row source
    tile on a K tile of 64) has one operand stage beside an output ring up
    to 9,492 groups on a row cluster of two CTAs, and up to 9,082 on one
    CTA, whose tile takes 8,192 bytes more; beside the table of a program
    that stores into rows of a flat buffer, up to 7,369 and 7,076.  A seed
    takes the ring that fits beside both, so both are asked.  K in whole
    128s alone changes nothing: the K tile of 64 is the smaller.  Columns
    that are no whole 32s have no worklist."""
    table = TCGEN05_GROUPED_OUTPUT_SOURCE_ROWS

    def unseeded(
        groups: int,
        *,
        cluster_m: int = 2,
        n: int = 512,
        k: int = 128,
        output_staging: str = TCGEN05_GROUPED_OUTPUT_RING,
    ) -> str | None:
        return tcgen05_grouped_nm_tile_unseeded(
            groups=groups,
            n=n,
            k=k,
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            cluster_m=cluster_m,
            output_staging=output_staging,
        )

    assert unseeded(9492) is None
    assert "the layout of 9493 groups" in str(unseeded(9493))
    assert unseeded(9082, cluster_m=1) is None
    assert unseeded(9083, cluster_m=1) is not None
    assert unseeded(7369, output_staging=table) is None
    assert unseeded(7370, output_staging=table) is not None
    assert unseeded(7076, cluster_m=1, output_staging=table) is None
    assert unseeded(7077, cluster_m=1, output_staging=table) is not None
    # (staged subtiles and registers take less than the ring: the ring binds)
    for staging in (
        TCGEN05_GROUPED_OUTPUT_STAGED_SUBTILE,
        TCGEN05_GROUPED_OUTPUT_REGISTERS,
    ):
        assert unseeded(9492, output_staging=staging) is None
        assert unseeded(9493, output_staging=staging) is not None
    assert unseeded(9492, k=192) is None and unseeded(9493, k=192) is not None
    assert "whole 32s" in str(unseeded(4, n=500))
    price = functools.partial(
        tcgen05_grouped_nm_seed_smem_bytes,
        source_m_tile=128,
        block_k=64,
        dtype_bytes=2,
        output_dtype_bytes=2,
    )
    assert price(groups=9492, cluster_m=2) == 232448 - 1024 - 12
    assert price(groups=9082, cluster_m=1) == 232448 - 1024 - 12
    assert price(groups=4, cluster_m=1) - price(groups=4, cluster_m=2) == 8192
    # With four groups the table is 32 bytes and the ring is the larger; the
    # table takes more from 2,065 groups on.
    assert price(groups=4, cluster_m=2, output_staging=table) == 41652
    assert price(groups=2064, cluster_m=2, output_staging=table) == price(
        groups=2064, cluster_m=2
    )
    assert price(groups=2065, cluster_m=2, output_staging=table) == 16 + price(
        groups=2065, cluster_m=2
    )
    # The other source tiles and the K tile of 128 take more.
    assert price(groups=4, cluster_m=2) == 41652
    for source_m_tile, block_k in ((224, 64), (256, 64), (128, 128)):
        assert (
            tcgen05_grouped_nm_seed_smem_bytes(
                groups=4,
                source_m_tile=source_m_tile,
                block_k=block_k,
                cluster_m=2,
                dtype_bytes=2,
                output_dtype_bytes=2,
            )
            > 41652
        )


def _window_pairs_operands(experts: int) -> tuple[torch.Tensor, ...]:
    """(a, weight [experts, 512, 128], offsets, field [2]) of
    ``near_pairs_window``."""
    a, weight, offsets, _out = wp.operands(experts=experts, width=256)
    return a, weight, offsets, torch.empty([2], dtype=torch.int64)


def test_window_only_an_mn_lane_holds_is_priced_beside_its_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A program that stores into rows of a flat buffer keeps the source's
    first row of every group in shared memory, eight bytes a group, where
    the program of ``near_pairs`` keeps nothing there.  The heuristic prices
    a tile's seeds beside that table, and the tiles that hold a program are
    asked the same.  At 7,000 groups one tile has two operand stages beside
    the table, 128 rows by 128 columns: every seed is that M,N worklist on
    two stages, and the default renders the program.  The program's tiles
    stay those its lanes hold: a config that names another width is held to
    its footprint, and refused for it when it is rendered.  At 8,192 groups,
    where ``near_pairs`` has its seeds, the table leaves no tile two stages:
    the bind is declined, and has the default and the seeds it has without
    the planner."""
    require_cute_codegen()
    orientation = "tcgen05_grouped_worklist_orientation"
    rows = "tcgen05_grouped_worklist_source_m_tile"
    columns = "tcgen05_grouped_worklist_mma_n"
    with cute_epilogue.gb300_render_target():
        seeded = wp.near_pairs_window._bind_isolated(_window_pairs_operands(7000))
        spec = seeded.config_spec
        assert spec.tcgen05.grouped_worklist_program
        assert spec.tcgen05.grouped_worklist_program_tiles == {
            (False, width) for width in TCGEN05_GROUPED_MN_WORKLIST_MMA_N_CHOICES
        }
        default = spec.default_config()
        seeds = list(spec.compiler_seed_configs)
        assert seeds and all(
            (config.get(orientation), config[rows], config[columns]) == ("mn", 128, 128)
            and config["tcgen05_ab_stages"] == 2
            for config in (default, *seeds)
        )
        assert wp.WORKLIST_PROGRAM in seeded.to_code(default, output_origin_lines=False)
        wider = spec.normalized_config(
            helion.Config(**{**seeds[0].config, columns: 192})
        )
        with pytest.raises(
            exc.BackendUnsupported, match="237444 bytes of per-CTA SMEM"
        ):
            seeded.to_code(wider, output_origin_lines=False)

        args = _window_pairs_operands(8192)
        spec = wp.near_pairs_window._bind_isolated(args).config_spec
        assert not spec.tcgen05.grouped_worklist_program
        decline = spec.tcgen05.epilogue_decline
        assert decline is not None and decline.code == "E-LIMIT"
        assert "the layout of 8192 groups" in decline.message
    unasked = _without_program(monkeypatch, wp.near_pairs_window, args)
    assert spec.default_config().config == unasked.default_config().config
    assert list(spec.compiler_seed_configs) == list(unasked.compiler_seed_configs)


# 2 kernels, two binds each: the program without a table in shared memory and
# the one with it turn at different group counts.
@pytest.mark.parametrize(
    ("kernel_name", "groups"), [("near_pairs", 9133), ("near_pairs_window", 7113)]
)
def test_planner_and_seeds_turn_at_the_same_group_count(
    kernel_name: str, groups: int
) -> None:
    """The planner asks the seed function's own conditions, so the two turn
    together: at the last group count that leaves a tile two operand stages
    (``test_mn_tile_is_seeded_by_the_seed_functions_conditions`` has the
    numbers) the bind is a program, every seed is an M,N worklist of the
    128-column tile and normalizes to itself; with one group more the
    heuristic has no M,N seed and the bind is declined."""
    require_cute_codegen()

    def bind(experts: int) -> ConfigSpec:
        args = (
            _window_pairs_operands(experts)
            if kernel_name == "near_pairs_window"
            else wp.operands(experts=experts, width=256)
        )
        return getattr(wp, kernel_name)._bind_isolated(args).config_spec

    with cute_epilogue.gb300_render_target():
        spec = bind(groups)
        assert spec.tcgen05.grouped_worklist_program
        seeds = list(spec.compiler_seed_configs)
        assert seeds
        for seed in seeds:
            assert _mn(seed) and seed["tcgen05_grouped_worklist_mma_n"] == 128
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config
        spec = bind(groups + 1)
        assert not spec.tcgen05.grouped_worklist_program
        assert f"the layout of {groups + 1} groups" in str(
            spec.tcgen05.epilogue_decline
        )
        assert not any(_mn(seed) for seed in spec.compiler_seed_configs)


# 3 kernels, four binds each: a program of one store, whose seeds may take
# the one-CTA worklist; one of two stores, whose seeds may not; and one that
# stores into rows of a flat buffer, priced beside its table.
@pytest.mark.parametrize(
    ("kernel_name", "one_cta", "groups"),
    [
        ("gated", 9082, 9492),
        ("gated_saved", 9082, 9492),
        ("gated_saved_window", 7076, 7369),
    ],
)
def test_planner_and_nm_seeds_turn_at_the_same_group_count(
    kernel_name: str, one_cta: int, groups: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The N,M seeds are priced as the M,N ones are, and the planner asks
    their condition too (``tcgen05_grouped_nm_tile_unseeded``,
    ``test_nm_tile_is_seeded_by_the_seed_functions_conditions`` has the
    numbers).  The gate's lanes hold its program in every tile.  At 9,082
    groups the one-CTA worklist still has a seed, for a program that is its
    root's one effect; from 9,083 on the N,M seeds are two-CTA worklists.
    At 9,492 groups, past the last M,N seed, the bind is a program on N,M
    seeds of one operand stage that normalize to themselves, and its
    default, the first of them, renders the program.  With one group more
    the heuristic has no worklist seed of any tile: the bind is declined,
    and has the default and the seeds it has without the planner.  A
    program that stores into rows of a flat buffer turns at 7,369 groups,
    where the table of its groups' first rows leaves the last stage."""
    require_cute_codegen()

    def arguments(experts: int) -> tuple[object, ...]:
        a, weight, offsets, out = wp.operands(experts=experts, n=512, width=256)
        if kernel_name == "gated":
            return a, weight, offsets, out, "swiglu"
        if kernel_name == "gated_saved_window":
            buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
            field = torch.empty([2], dtype=torch.int64)
            return a, weight, offsets, out, buffer, field, "swiglu", "idiom"
        saved = torch.empty((a.shape[0], 512), dtype=a.dtype)
        return a, weight, offsets, out, saved, "swiglu", "idiom"

    def worklists(spec: ConfigSpec) -> dict[tuple[bool, object], list[helion.Config]]:
        by_tile: dict[tuple[bool, object], list[helion.Config]] = {}
        for seed in spec.compiler_seed_configs:
            if seed.get("tcgen05_grouped_mode") is not None:
                by_tile.setdefault(tcgen05_worklist_program_tile(seed), []).append(seed)
        return by_tile

    kernel = getattr(wp, kernel_name)
    with cute_epilogue.gb300_render_target():
        seeded = worklists(kernel._bind_isolated(arguments(one_cta)).config_spec)
        assert ((True, 128) in seeded) == (kernel_name == "gated")
        assert (True, 256) in seeded
        seeded = worklists(kernel._bind_isolated(arguments(one_cta + 1)).config_spec)
        assert (True, 128) not in seeded and (True, 256) in seeded

        bound = kernel._bind_isolated(arguments(groups))
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        seeds = list(spec.compiler_seed_configs)
        assert seeds and set(worklists(spec)) == {(True, 256)}
        for seed in seeds:
            assert seed["tcgen05_ab_stages"] == 1
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config
        default = spec.default_config()
        assert {key: default.config[key] for key in seeds[0].config} == seeds[0].config
        assert wp.WORKLIST_PROGRAM in bound.to_code(default, output_origin_lines=False)

        args = arguments(groups + 1)
        spec = kernel._bind_isolated(args).config_spec
        assert not spec.tcgen05.grouped_worklist_program
        decline = spec.tcgen05.epilogue_decline
        assert decline is not None and decline.code == "E-LIMIT"
        assert (
            "in tiles without a seed: the N,M orientation has no seed where one "
            f"operand stage of a tile and the layout of {groups + 1} groups pass "
            "the shared memory of a CTA, and the M,N orientation has no seed where "
            f"two operand stages of a tile and the layout of {groups + 1} groups pass"
        ) in decline.message
    unasked = _without_program(monkeypatch, kernel, args)
    assert spec.default_config().config == unasked.default_config().config
    assert list(spec.compiler_seed_configs) == list(unasked.compiler_seed_configs)


def test_program_past_the_reach_is_asked_the_nm_seeds_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bind one of whose tensors is not proven to lie within the reach of
    its row indices keeps the worklist plan it had: the heuristic lists the
    candidates of its N,M families without judging their rings, and prices
    its device tiles as at any bind, so the planner asks an N,M tile the
    same condition there.  At 9,492 groups the gate into an output whose
    rows lie 2**22 elements apart is a program on N,M seeds alone: its
    device tiles on one operand stage normalize to themselves and render the
    program, normalization refuses the rings of the families' candidates,
    and the seeds within the footprint are listed first: the default is a
    device tile and renders the program.  With one group
    more no seed of the bind would render, and it is declined as the gate
    into an output of its own is, with the default and the seeds it has
    without the planner."""
    require_cute_codegen()
    out = apart(torch.empty([1024, 256], dtype=torch.bfloat16), 1 << 22, 2)

    def arguments(experts: int) -> tuple[object, ...]:
        a, weight, offsets, _ = wp.operands(experts=experts, width=256)
        return a, weight, offsets, out, "swiglu"

    with cute_epilogue.gb300_render_target():
        bound = wp.gated._bind_isolated(arguments(9492))
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        seeds = list(spec.compiler_seed_configs)
        assert seeds and not any(_mn(seed) for seed in seeds)
        stages = [seed["tcgen05_ab_stages"] for seed in seeds]
        assert 1 in stages and all(depth == 1 or depth >= 4 for depth in stages)
        for seed in seeds:
            if seed["tcgen05_ab_stages"] == 1:
                normalized = spec.normalized_config(seed)
                assert {
                    key: normalized.config[key] for key in seed.config
                } == seed.config
                code = bound.to_code(normalized, output_origin_lines=False)
                assert wp.WORKLIST_PROGRAM in code
            else:
                with pytest.raises(exc.InvalidConfig, match="per-CTA SMEM footprint"):
                    spec.normalized_config(seed)
        # The seeds within the footprint go first, so the default, which
        # the first seed becomes, is a device tile and renders the program.
        refused = [seed["tcgen05_ab_stages"] != 1 for seed in seeds]
        assert refused == sorted(refused) and not refused[0] and refused[-1]
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") is not None and not _mn(default)
        assert default["tcgen05_ab_stages"] == 1
        code = bound.to_code(default, output_origin_lines=False)
        assert wp.WORKLIST_PROGRAM in code

        args = arguments(9493)
        spec = wp.gated._bind_isolated(args).config_spec
        assert not spec.tcgen05.grouped_worklist_program
        decline = spec.tcgen05.epilogue_decline
        assert decline is not None and decline.code == "E-LIMIT"
        assert (
            "in tiles without a seed: the N,M orientation has no seed where one "
            "operand stage of a tile and the layout of 9493 groups pass the shared "
            "memory of a CTA, and the M,N orientation has no seed where a tensor of "
            "the kernel is not proven to lie within the reach of its row indices"
        ) in decline.message
    unasked = _without_program(monkeypatch, wp.gated, args)
    assert spec.default_config().config == unasked.default_config().config
    assert list(spec.compiler_seed_configs) == list(unasked.compiler_seed_configs)


def test_sample_of_a_program_only_an_mn_lane_holds_crosses_over() -> None:
    """A search offers both orientations wherever a bind has an M,N seed, and
    either row cluster of the N,M one.  A sampled N,M worklist of a program
    that only an M,N lane holds crosses over: the config that names the N,M
    worklist comes back from the search's generation (flattened and
    unflattened, as every sample is) as an M,N worklist of a tile that a
    seed has, and renders the program.  Given explicitly, the same config
    keeps its refusal."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        bound = wp.near_pairs._bind_isolated(_bind_operands("whole"))
        spec = bound.config_spec
        tiles = spec.tcgen05.grouped_worklist_program_tiles
        assert tiles and not any(transposed for transposed, _columns in tiles)
        seeded = {
            tcgen05_worklist_program_tile(seed) for seed in spec.compiler_seed_configs
        }
        assert seeded <= tiles
        generation = spec.create_config_generation()
        for cluster_m in (1, 2):
            named = wp.worklist_config("nm", tcgen05_cluster_m=cluster_m)
            assert tcgen05_worklist_program_tile(named) == (True, 128 * cluster_m)
            sample = generation.unflatten(generation.flatten(named))
            assert tcgen05_worklist_program_tile(sample) in seeded
            assert wp.WORKLIST_PROGRAM in bound.to_code(
                sample, output_origin_lines=False
            )
        with pytest.raises(exc.BackendUnsupported, match="has no register plan"):
            bound.to_code(wp.worklist_config("nm"), output_origin_lines=False)


def test_sample_of_a_program_keeps_its_orientation_where_a_seed_has_a_tile_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tiles in which a lane holds a program decide where its samples
    go.  The gate's lanes hold it in every tile, so its samples stay where
    they are: the one-CTA seed comes back from the generation on its tile.
    With the 128-column tile of one CTA taken out of the tiles the bind
    records (a program whose lanes do not hold it there), that sample takes
    the row cluster and the row tile of the first N,M seed of a tile that is
    left, the CTA pair's, and renders the program there.  With no N,M tile
    left it crosses over to M,N."""
    require_cute_codegen()
    bound = _bound("gated", "swiglu", 512, 256)
    spec = bound.config_spec
    state = spec.tcgen05
    tiles = state.grouped_worklist_program_tiles
    assert {(True, 128), (True, 256)} < tiles
    one_cta = _guarded_seed("one_cta")
    row_tile = "tcgen05_grouped_worklist_source_m_tile"
    with cute_epilogue.gb300_render_target():
        generation = spec.create_config_generation()
        flat = generation.flatten(one_cta)
        assert tcgen05_worklist_program_tile(one_cta) == (True, 128)
        assert tcgen05_worklist_program_tile(generation.unflatten(flat)) == (True, 128)

        monkeypatch.setattr(
            state, "grouped_worklist_program_tiles", tiles - {(True, 128)}
        )
        moved = generation.unflatten(flat)
        pair = next(
            seed
            for seed in spec.compiler_seed_configs
            if tcgen05_worklist_program_tile(seed) == (True, 256)
        )
        assert tcgen05_worklist_program_tile(moved) == (True, 256)
        assert moved.get(row_tile) == pair.get(row_tile)
        assert wp.WORKLIST_PROGRAM in bound.to_code(moved, output_origin_lines=False)

        monkeypatch.setattr(
            state,
            "grouped_worklist_program_tiles",
            frozenset(tile for tile in tiles if not tile[0]),
        )
        crossed = generation.unflatten(flat)
        assert tcgen05_worklist_program_tile(crossed) in {
            tile for tile in tiles if not tile[0]
        }
        assert wp.WORKLIST_PROGRAM in bound.to_code(crossed, output_origin_lines=False)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "experts,columns",
    [(4, 32), pytest.param(9492, 16, marks=pytest.mark.slow)],
)
def test_generic_grouped_split_uses_the_compressed_output_coordinates(
    experts: int, columns: int
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a Blackwell datacenter GPU")
    rows, width, reduction = 32, 512, 64
    wide = experts == 9492
    a = torch.randint(-2, 3, (rows + 1, reduction), device=DEVICE).bfloat16()[1:]
    weight = torch.zeros(
        (experts, width, reduction), device=DEVICE, dtype=torch.bfloat16
    )
    if wide:
        # A small logical tensor spans more than 2**31 elements. Only its
        # 32x256 addressed values are initialized and inspected.
        out = torch.empty_strided(
            (rows, width // 2), (1 << 27, 2), device=DEVICE, dtype=torch.bfloat16
        )
    else:
        backing = a.new_full((rows + 1, width // 2), -113)
        out = backing[1:]
    out.fill_(-111)
    first = 12 if wide else 0
    offsets = torch.full((experts + 1,), first + 7, device=DEVICE, dtype=torch.int64)
    offsets[0] = first
    offsets[experts // 2 + 1 :] = first + 13
    offsets[-1] = first + 18
    expected = out.clone()
    for group, start, end in (
        (0, first, first + 7),
        (experts // 2, first + 7, first + 13),
        (experts - 1, first + 13, first + 18),
    ):
        weight[group] = torch.randint(
            -2, 3, (width, reduction), device=DEVICE
        ).bfloat16()
        acc = (a[start:end].float() @ weight[group].float().T).bfloat16()
        x, y = acc.reshape(end - start, width // 16, 2, 8).unbind(2)
        expected[start:end] = cute_epilogue.gate(x.float(), y.float(), "situ").reshape(
            end - start, width // 2
        )
    args = (a, weight, offsets, out, "situ")
    if columns == 32:
        config = helion.Config(block_sizes=[16, columns, 16], num_threads=[8, 32, 0])
    else:
        config = helion.Config(block_sizes=[16, columns, 16])
    bound = wp.gated._bind_isolated(args)
    source = bound.to_code(config, output_origin_lines=False)
    assert "split_smem" in source and "cutlass.Int64(out.layout.stride[0])" in source
    assert wp.WORKLIST_PROGRAM not in source
    run = bound.compile_config(config)
    run(*args)
    torch.testing.assert_close(out, expected, atol=0.016, rtol=0.008)
    if not wide:
        aliased = weight[0].view(-1)[: out.numel()].view_as(out)
        before = aliased.clone()
        with pytest.raises(
            exc.BackendUnsupported, match="compressed tile split.*storage overlaps"
        ):
            run(a, weight, offsets, aliased, "situ")
        torch.testing.assert_close(aliased, before, atol=0, rtol=0)
        # Group 0 addresses row -1. Both tensor views have backed padding in
        # front; a lowering that misses the lower bound changes the sentinel.
        # Group 3 still contracts a valid row in the same launch.
        backing.fill_(-113)
        offsets.copy_(torch.tensor([-1, 0, 0, 0, 1], device=DEVICE))
        run(*args)
        row = (a[:1].float() @ weight[3].float().T).bfloat16()
        low, high = row.reshape(1, width // 16, 2, 8).unbind(2)
        expected_row = cute_epilogue.gate(low.float(), high.float(), "situ")
        torch.testing.assert_close(
            out[0], expected_row.flatten().bfloat16(), atol=0.016, rtol=0.008
        )
        assert torch.all(backing[0] == -113) and torch.all(out[1:] == -113)
        before = out.clone()
        with pytest.raises(exc.BackendUnsupported, match="offsets.*element type"):
            run(a, weight, offsets.int(), out, "situ")
        torch.testing.assert_close(out, before, rtol=0, atol=0)

        # A singleton output dimension still bounds its logical row
        # before folding an in-range coordinate to zero.
        offsets[-1] = 0
        backing.fill_(-113)
        singleton_args = (a, weight, offsets, out[:1], "situ")
        single = wp.gated._bind_isolated(singleton_args).compile_config(config)
        single(*singleton_args)
        assert torch.all(backing == -113)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _compressed_indexed_gate(
    a: torch.Tensor,
    w: torch.Tensor,
    position: torch.Tensor,
    row_ids: torch.Tensor,
    out: torch.Tensor,
    form: Annotated[str, hl.constexpr],
    scale: torch.Tensor,
) -> torch.Tensor:
    if form == "read_output":
        previous = out.unsqueeze(0)
    elif form == "scaled_dot":
        plane = a[0, :, :]
    for m, n in hl.tile([out.size(0), w.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        if form == "scalar_coordinates":
            rows = row_ids[m.id] + row_ids[m.begin] + hl.zeros([m], dtype=torch.int32)
        elif form == "shifted_tile":
            shifted = m.index - 1
            rows = row_ids[shifted] + hl.load(
                row_ids, [shifted], extra_mask=m.index < 3
            )
        else:
            rows = row_ids[m]
        for k in hl.tile(w.size(0)):
            x = a[position, rows, k]
            weights = w[k, n]
            acc = torch.addmm(acc, x, weights)
            if form == "second_dot":
                extra = torch.bmm(
                    x[None, :, :], weights[None, :, :], out_dtype=torch.float32
                )
                acc = acc + extra.reshape(m.block_size, n.block_size)
        if form == "scaled_dot":
            acc = acc + hl.dot_scaled(
                plane[m, :],
                scale[m, :],
                "bf16",
                w[:, n],
                scale[n, :],
                "bf16",
            )
        panels = acc.reshape(m.block_size, n.block_size // 16, 2, 8)
        low, high = hl.split(panels.permute(0, 1, 3, 2))
        columns = n.begin // 2 + hl.arange(n.block_size // 2)
        result = (low + high).reshape(m.block_size, n.block_size // 2)
        if form == "read_output":
            result = result + previous[0, m, columns]
        elif form == "broadcast_sum":
            result = result + row_ids[m].sum()
        out[m, columns] = result.to(out.dtype)
    return out


def test_compressed_split_guards_implicit_scalar_indices() -> None:
    require_cute_codegen()
    a = torch.empty((2, 32, 16), dtype=torch.bfloat16)
    w = torch.empty((16, 32), dtype=torch.bfloat16)
    out = torch.empty((32, 16), dtype=torch.bfloat16)
    position = torch.tensor(0, dtype=torch.int32)
    row_ids = torch.arange(32, dtype=torch.int32)
    args = (a, w, position, row_ids, out)
    scales = torch.full((32, 1), 127, dtype=torch.uint8)
    config = helion.Config(block_sizes=[16, 16, 16])
    with cute_epilogue.gb300_render_target():
        bound = _compressed_indexed_gate._bind_isolated((*args, "direct", scales))
        code = bound.to_code(config, output_origin_lines=False)
        for form in ("read_output", "second_dot", "scaled_dot"):
            unsafe = _compressed_indexed_gate._bind_isolated((*args, form, scales))
            if form in ("second_dot", "scaled_dot"):
                targets = {
                    node.target
                    for graph in unsafe.host_function.device_ir.graphs
                    for node in graph.graph.nodes
                }
                second = (
                    torch.ops.aten.bmm.dtype if form == "second_dot" else hl.dot_scaled
                )
                assert second in targets
                assert torch.ops.aten.addmm.default in targets
            with pytest.raises(exc.BackendUnsupported, match="consumed by split"):
                unsafe.to_code(config, output_origin_lines=False)
    (plan,) = (
        plan
        for plan in _alias_guards(code)
        if plan.get("family") == "compressed tile split"
    )
    assert "position" in plan["tensor_names"] and plan["exact_dtypes"]
    call_args = {
        "a": a,
        "w": w,
        "out": out,
        "row_ids": row_ids,
        "position": out.view(torch.int32).flatten()[0],
    }
    ordered: list[object] = [None] * (1 + max(plan["tensor_idx"]))
    for index, name in zip(plan["tensor_idx"], plan["tensor_names"], strict=True):
        ordered[index] = call_args[name]
    with pytest.raises(
        exc.BackendUnsupported, match="compressed tile split.*storage overlaps"
    ):
        MmaDagAliasGuard(plan, tuple(ordered)).check(tuple(ordered))


@pytest.mark.cuda
def test_negative_source_row_of_a_compressed_gate_zero_fills_a_live_output() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a Blackwell datacenter GPU")
    # The row before a is backed and deliberately nonzero. Row zero of
    # the output must receive the product of zero input elements.
    a = torch.full((2, 33, 16), 4, dtype=torch.bfloat16, device=DEVICE)[:, 1:]
    a[1, 1:].fill_(2)
    w = torch.ones((16, 32), device=DEVICE, dtype=a.dtype)
    out = a.new_full((32, 16), -17)
    position = torch.tensor(1, device=DEVICE, dtype=torch.int32)
    rows = torch.arange(32, device=DEVICE, dtype=torch.int32)
    rows[0] = -1
    scales = torch.full((32, 1), 127, device=DEVICE, dtype=torch.uint8)
    args = (a, w, position, rows, out, "direct", scales)
    compiled = _compressed_indexed_gate._bind_isolated(args).compile_config(
        helion.Config(block_sizes=[16, 16, 16])
    )
    compiled(*args)
    expected = torch.full_like(out, 64)
    expected[0] = 0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # Tile-indexed loads broadcast a one-element row table to every lane.
    # Select row 1 (value 2); row 0 of a is deliberately 4.
    # Nonzero backed positions on both sides make a missing bound
    # visible without an access outside the test allocation.
    singleton = rows.new_ones(34)[1:2]
    broadcast_args = (a, w, position, singleton[:1], out, "direct", scales)
    broadcast = _compressed_indexed_gate._bind_isolated(broadcast_args).compile_config(
        helion.Config(block_sizes=[16, 16, 16])
    )
    out.fill_(-17)
    broadcast(*broadcast_args)
    expected.fill_(64)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # A tile attribute is an explicit scalar coordinate. The first M
    # tile reads two ones, and tile 1 reads two out-of-range zeros.
    # A shifted tile broadcasts the singleton unless the explicit mask
    # suppresses that lane, matching the reference implementation.
    a[1, 2].fill_(3)
    for form in ("scalar_coordinates", "shifted_tile"):
        coords = (a, w, position, singleton[:1], out, form, scales)
        run = _compressed_indexed_gate._bind_isolated(coords).compile_config(
            helion.Config(block_sizes=[16, 16, 16])
        )
        out.fill_(-17)
        run(*coords)
        if form == "scalar_coordinates":
            expected[:16].fill_(96)
            expected[16:].fill_(128)
        else:
            expected.fill_(64)
            expected[1].fill_(96)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    aliased_index = out.view(torch.int32).flatten()[0]
    with pytest.raises(
        exc.BackendUnsupported, match="compressed tile split.*storage overlaps"
    ):
        compiled(a, w, aliased_index, rows, out, "direct", scales)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # A broadcast contributes one per *active* row to a reduction.
    # The final M tile has a single live lane.
    out.fill_(-17)
    partial = (
        torch.zeros_like(a),
        w,
        position,
        singleton,
        out[:17],
        "broadcast_sum",
        scales,
    )
    reduced = _compressed_indexed_gate._bind_isolated(partial).compile_config(
        helion.Config(block_sizes=[16, 16, 16])
    )
    reduced(*partial)
    expected.fill_(-17)
    expected[:16].fill_(16)
    expected[16].fill_(1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# 4 cases, one per kind of value the lanes of a worklist do not compute: the
# two coordinates they have no name for (a tile's origin, also behind an
# instruction, and an output's own
# column), and an element of a tensor.
@pytest.mark.parametrize(
    ("form", "width", "reason"),
    [
        ("tile_begin", 256, "E-LIMIT: a tile coordinate in the value"),
        # (the same coordinate behind an instruction over single lanes)
        ("instruction_of_columns", 256, "E-LIMIT: a tile coordinate in the value"),
        (
            "joined",
            512,
            "E-LIMIT: a join whose side depends on the output's row or column",
        ),
        (
            "loaded",
            256,
            "E-NODE: the program of a grouped worklist reads the accumulator alone",
        ),
    ],
)
def test_values_the_lanes_do_not_compute_are_no_program_of_a_worklist(
    form: str, width: int, reason: str
) -> None:
    """The lanes of a worklist walk the contraction's tiles, whose origins
    the kernel's ``tile.begin`` does not name, they render no output
    coordinate, and they compute on the registers of their TMEM load alone.
    A value that adds a tile's origin (an integer operand of integer
    arithmetic: no node of the value reads it), that joins two values side
    by side, which of them an output is depending on its column, or that
    reads an element of a tensor is therefore no program of a worklist.  The
    kernel keeps the generic default and has no worklist seeds. A valid
    compressed split can use the checked shared-memory exchange."""
    bound = _bound("departing", form, 512, width)
    spec = bound.config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert reason in str(spec.tcgen05.epilogue_decline)
    default = spec.default_config()
    assert not any(key.startswith("tcgen05") for key in default.config)
    assert not any(
        seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
    )
    if form == "tile_begin":
        require_cute_codegen()
        with cute_epilogue.gb300_render_target():
            ordinary = bound.to_code(default, output_origin_lines=False)
        assert (
            "compressed tile split" in ordinary and wp.WORKLIST_PROGRAM not in ordinary
        )


# 2 cases, one per rule of a program's destination.
@pytest.mark.parametrize(
    ("dtype", "rows", "reason"),
    [
        (
            torch.float16,
            1024,
            (
                "E-STORE: a store of the program writes torch.float16, not the "
                "torch.bfloat16 of the contraction's operands"
            ),
        ),
        (
            torch.bfloat16,
            2048,
            (
                "E-STORE: a destination of the program does not have the rows of "
                "the worklist"
            ),
        ),
    ],
)
def test_destination_the_lanes_do_not_store_into_is_declined_with_its_reason(
    dtype: torch.dtype, rows: int, reason: str
) -> None:
    """The lanes of a worklist store values of the type of its operands into
    a tensor of its rows.  Any other destination leaves the kernel what it
    was, and the binding says why: it is no worklist program, and the
    decline is recorded."""
    a, weight, offsets, _out = wp.operands(n=512, width=256)
    out = torch.empty((rows, 256), dtype=dtype)
    with cute_epilogue.gb300_render_target():
        spec = wp.gated._bind_isolated((a, weight, offsets, out, "swiglu")).config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert reason in str(spec.tcgen05.epilogue_decline)
    assert not any(key.startswith("tcgen05") for key in spec.default_config().config)


def test_tmem_load_without_one_lane_layout_refuses_the_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan of a configuration asks the kernel's TMEM load what a lane
    holds.  A load whose lanes hold no one layout has no plan: the
    configuration is refused for that reason, like any other the planner
    cannot own."""

    def no_layout(*_arguments: object) -> object:
        raise _UnsupportedFragment("C-RESIDENCY", "no register layout of its own")

    monkeypatch.setattr(planner, "query_lane_registers", no_layout)
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.BackendUnsupported, match="no register layout of its own"),
    ):
        _bound("gated", "swiglu", 512, 256).to_code(wp.worklist_config("mn"))


def test_seeds_are_worklists_of_one_ring_depth_in_both_orientations() -> None:
    """The program has no output ring: its worklist seeds take one ring
    depth, cover both orientations, and the default is one of them."""
    spec = _bound("gated", "swiglu", 512, 256).config_spec
    worklists = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_mode") == "worklist_nm"
    ]
    assert worklists
    assert {seed.get("tcgen05_c_stages", 2) for seed in worklists} == {2}
    assert {
        seed.get("tcgen05_grouped_worklist_orientation", "nm") for seed in worklists
    } == {"nm", "mn"}
    plain = _bound("plain").config_spec.compiler_seed_configs
    assert {seed.get("tcgen05_c_stages", 2) for seed in plain} > {2}
    assert spec.default_config().config["tcgen05_grouped_mode"] == "worklist_nm"
    # A sampled ring depth is projected onto the one a program has.
    sample = helion.Config(**{**worklists[0].config, "tcgen05_c_stages": 4})
    spec.normalize(sample, _fix_invalid=True)
    assert sample.config["tcgen05_c_stages"] == 2
    # The search does not leave the worklist: the generic lowering cannot
    # render the tiles a sample gives it. An explicit config may name it.
    mode = spec._flat_fields()["tcgen05_grouped_mode"]
    assert isinstance(mode, EnumFragment)
    assert mode.choices == (None, "worklist_nm")
    assert mode.search_choices == ("worklist_nm",)
    plain_mode = _bound("plain").config_spec._flat_fields()["tcgen05_grouped_mode"]
    assert isinstance(plain_mode, EnumFragment)
    assert None in (plain_mode.search_choices or plain_mode.choices)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_footprint_bound_prices_what_the_kernel_allocates(orientation: str) -> None:
    """A worklist's operand ring is as deep as its per-CTA shared memory
    admits (``tcgen05_grouped_worklist_smem_bytes``). The bound lays out the
    allocations of the rendered kernel, one for one and in order: up to the
    output TensorMap and ring of a plain worklist's TMA store, and without
    them for a program, whose lanes store from their registers.  A program
    that stores into rows of a flat buffer keeps one table more, behind the
    schedule's two: the source's first row of every group, eight bytes a
    group."""
    config = wp.worklist_config(orientation)
    profile = resolve_tcgen05_grouped_worklist_mma_profile(config.config, block_k=64)
    assert profile is not None
    for code, staging, last in (
        (
            _code("plain", orientation),
            "ring",
            ["tcgen05_grouped_d_tensormap_smem_ptr", "tcgen05_sD_ptr"],
        ),
        (_gated(orientation), "registers", ["tcgen05_ab_pipeline_mbars"]),
        (
            _window_code("gated_saved_window", orientation),
            "source_rows",
            ["tcgen05_ab_pipeline_mbars"],
        ),
    ):
        allocations = smem_allocations(code)
        # (four groups, eight bytes each)
        table = ("tcgen05_grouped_source_starts_smem_ptr", 32, 16)
        assert (table in allocations) == (staging == "source_rows")
        priced, _ = priced_smem_allocations(
            functools.partial(
                tcgen05_grouped_worklist_smem_bytes,
                group_count=4,
                device_split_sizes=True,
                sched_stage_count=1,
                bm=profile.mma_m,
                bn=profile.mma_n,
                bk=64,
                dtype_bytes=2,
                ab_stages=4,
                acc_stages=2,
                c_stages=2,
                cluster_m=profile.cluster_m,
                orientation=orientation,
                output_staging=staging,
            )
        )
        assert [name for name, _, _ in allocations][-len(last) :] == last
        assert [alignment for *_, alignment in allocations] == [
            alignment for _, alignment in priced
        ]
        # (the operand and output rings are sized by their layouts)
        assert all(
            size in (None, expected)
            for (_, size, _), (expected, _) in zip(allocations, priced, strict=True)
        )


def test_program_takes_the_operand_ring_its_footprint_admits() -> None:
    """Without an output ring a program runs a deeper operand ring than the
    plain worklist of the same tile: 256 rows by 192 columns take eight
    stages against six. Its M,N seeds carry both depths, the deeper one
    renders, and a stage more is refused."""
    require_cute_codegen()
    program = _bound("gated", "swiglu", 512, 256)
    footprint = "per-CTA SMEM footprint"

    def tile(stages: int) -> helion.Config:
        return wp.worklist_config(
            "mn", tcgen05_grouped_worklist_mma_n=192, tcgen05_ab_stages=stages
        )

    with cute_epilogue.gb300_render_target():
        assert "(256, 192, 64), cutlass.BFloat16, 8)" in program.to_code(tile(8))
        with pytest.raises(exc.InvalidConfig, match=footprint):
            program.config_spec.normalized_config(tile(9))
        with pytest.raises(exc.InvalidConfig, match=footprint):
            _bound("plain").config_spec.normalized_config(tile(7))
    depths = {
        seed["tcgen05_ab_stages"]
        for seed in program.config_spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        and seed.get("tcgen05_grouped_worklist_source_m_tile") == 256
        and seed.get("tcgen05_grouped_worklist_mma_n") == 192
    }
    assert depths == {6, 8}


def test_window_of_many_groups_is_seeded_the_rings_beside_its_table() -> None:
    """A program that stores into rows of a flat buffer keeps the source's
    first row of every group in shared memory, eight bytes a group, where a
    plain worklist keeps its output ring.  From a few thousand groups on the
    table is the larger of the two.  At 4,096 groups, eight operand stages
    of a 128x128 tile are 229,988 bytes beside the ring and 246,244 beside
    the table, and a CTA of a GB300 holds 232,448: the tile's seed is priced
    with the bind's own staging as well and takes seven.  Every M,N seed of
    the bind is a config its footprint admits, the seven stages render, and
    an eighth is refused by the footprint.  The N,M seeds are priced beside
    the table as well: at 5,200 groups a ring of three stages, which fits
    beside an output ring, does not fit beside the table, and the bind's
    seeds and its default take two."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(experts=4096, n=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    field = torch.empty([2], dtype=torch.int64)
    price = functools.partial(
        tcgen05_grouped_worklist_smem_bytes,
        group_count=4096,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=128,
        bn=128,
        bk=64,
        dtype_bytes=2,
        acc_stages=2,
        c_stages=2,
        cluster_m=2,
        orientation="mn",
    )
    assert price(ab_stages=8) == 229988
    assert price(ab_stages=8, output_staging="source_rows") == 246244
    assert price(ab_stages=7, output_staging="source_rows") == 229860
    stages, tile = "tcgen05_ab_stages", "tcgen05_grouped_worklist_source_m_tile"
    with cute_epilogue.gb300_render_target():
        bound = wp.gated_saved_window._bind_isolated(
            (a, weight, offsets, out, buffer, field, "swiglu", "idiom")
        )
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        seeds = [seed for seed in spec.compiler_seed_configs if _mn(seed)]
        for seed in seeds:
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config
        small = [
            seed
            for seed in seeds
            if (seed[tile], seed["tcgen05_grouped_worklist_mma_n"]) == (128, 128)
        ]
        assert {seed[stages] for seed in small} == {7}
        code = bound.to_code(small[0], output_origin_lines=False)
        assert wp.WORKLIST_PROGRAM in code
        assert "(128, 128, 64), cutlass.BFloat16, 7)" in code
        deeper = helion.Config(**{**small[0].config, stages: 8})
        with pytest.raises(exc.InvalidConfig, match="per-CTA SMEM footprint"):
            spec.normalized_config(deeper)
    # Every tile keeps a seed: the shallowest of their first seeds has three
    # stages.
    first: dict[tuple[int, int], int] = {}
    for seed in seeds:
        key = (seed[tile], seed["tcgen05_grouped_worklist_mma_n"])
        first.setdefault(key, seed[stages])
    assert len(first) == 8 and min(first.values()) == 3
    # The N,M seeds are priced beside the table too, and the default config
    # is the first of them.  With the table of 5,200 groups three operand
    # stages of the 224-row source tile ask 238,244 bytes, more than a CTA
    # holds, where they fit beside an output ring: every N,M seed of the
    # bind has two stages, the default renders the program, and the M,N
    # seeds of the bind fit.
    more = wp.operands(experts=5200, n=512, width=256)
    with cute_epilogue.gb300_render_target():
        bound = wp.gated_saved_window._bind_isolated(
            (*more, buffer, field, "swiglu", "idiom")
        )
        spec = bound.config_spec
        default = spec.default_config()
        assert spec.tcgen05.grouped_worklist_program and not _mn(default)
        assert (default[tile], default[stages]) == (224, 2)
        assert wp.WORKLIST_PROGRAM in bound.to_code(default, output_origin_lines=False)
        deeper = helion.Config(**{**default.config, stages: 3})
        with pytest.raises(
            exc.BackendUnsupported,
            match="require 238244 bytes of per-CTA SMEM, exceeding the 232448-byte",
        ):
            bound.to_code(deeper, output_origin_lines=False)
        worklists = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") is not None
        ]
        assert {seed[stages] for seed in worklists if not _mn(seed)} == {2}
        fitting = [seed for seed in worklists if _mn(seed)]
        assert fitting
        for seed in fitting:
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config


def test_window_over_a_long_reduction_is_seeded_no_ring_past_its_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heuristic's deepest-ring witnesses, one more N,M seed for a device
    profile at the deepest ring the reduction fills, are priced beside the
    table of a window as well.  Over a reduction of 512, eight K tiles of
    64, the table of 4,096 groups leaves a ring one operand stage less than
    an output ring would: four stages of the 128-row source tile and three
    of the 224-row and the 256-row one, where five and four fit beside an
    output ring.  No seed holds the deeper ring, and every N,M seed of the
    bind is a config its footprint admits.  So are the device tiles on a
    fused K tile of 128, which no kernel of this module is offered: their
    seed function, asked on this bind's numbers, lists the 224-row source
    tile on two stages beside an output ring and on one beside the table."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(experts=4096, n=512, k=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    field = torch.empty([2], dtype=torch.int64)
    stages, tile = "tcgen05_ab_stages", "tcgen05_grouped_worklist_source_m_tile"
    with cute_epilogue.gb300_render_target():
        bound = wp.gated_saved_window._bind_isolated(
            (a, weight, offsets, out, buffer, field, "swiglu", "idiom")
        )
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        deepest: dict[int, int] = {}
        for seed in spec.compiler_seed_configs:
            if seed.get("tcgen05_grouped_mode") is None or _mn(seed):
                continue
            normalized = spec.normalized_config(seed).config
            assert {key: normalized[key] for key in seed.config} == seed.config
            deepest[seed[tile]] = max(deepest.get(seed[tile], 0), seed[stages])
    assert deepest == {128: 4, 224: 3, 256: 3}
    for source_m_tile, depth in deepest.items():
        price = functools.partial(
            tcgen05_grouped_nm_seed_smem_bytes,
            groups=4096,
            source_m_tile=source_m_tile,
            block_k=64,
            cluster_m=2,
            dtype_bytes=2,
            output_dtype_bytes=2,
            ab_stages=depth + 1,
        )
        assert price() <= 232448 - 1024 < price(output_staging="source_rows")
    assert not spec._cute_tcgen05_config.grouped_ab_k_fusion_supported
    monkeypatch.setattr(
        spec._cute_tcgen05_config, "grouped_ab_k_fusion_supported", True
    )
    fused = functools.partial(
        _tcgen05_grouped_physical_k_seeds,
        spec,
        groups=4096,
        n=512,
        k=512,
        b_major="k",
        dtype_bytes=2,
        output_dtype_bytes=2,
        capacity_bytes=232448,
    )

    def rings(seeds: list[helion.Config]) -> set[int]:
        return {
            seed[stages]
            for seed in seeds
            if (seed[tile], seed["tcgen05_cluster_m"]) == (224, 2)
            and seed.get("num_sm_multiplier", 1) == 1
        }

    assert rings(fused()) == {2}
    assert rings(fused(output_staging="source_rows")) == {1}


def _program(
    row_offsets: tuple[int, ...],
    column_offsets: tuple[int, ...],
    base: tuple[tuple[int, int], ...],
    periods: tuple[int, int] = (16, 8),
) -> Tcgen05WorklistProgram:
    return Tcgen05WorklistProgram(
        transposed=False,
        register_offsets=(),
        program=_SourceSubtileProgram(0, (), ()),
        row_offsets=row_offsets,
        column_offsets=column_offsets,
        source_offsets=column_offsets,
        source_period=periods[0],
        destination_period=periods[1],
        destination_base=base,
        destination_alignment=1,
        source_columns=640,
        source_block=32,
        columns=(0, 319),
    )


def test_cells_are_the_smallest_self_contained_ones() -> None:
    def cells(
        columns: list[tuple[int, ...] | None], source_columns: int
    ) -> tuple[int, int, tuple[int, ...]]:
        """``_cells`` of a destination's columns, each with its sources (None
        for a column the store does not write)."""
        relation = {
            column: sources
            for column, sources in enumerate(columns)
            if sources is not None
        }
        return planner._cells(relation, source_columns, len(columns))

    gate = [(16 * (d // 8) + d % 8, 16 * (d // 8) + d % 8 + 8) for d in range(64)]
    assert cells(gate, 128) == (16, 8, tuple(range(8)))
    identity = [(d,) for d in range(96)]
    assert cells(identity, 96) == (1, 1, (0,))
    halves = [(d, d + 32) for d in range(32)]
    assert cells(halves, 64) == (64, 32, tuple(range(32)))
    # A store of every other packet of the destination (one half of a value,
    # interleaved with the other): the cell's 8 columns are 16 apart.
    written = [(d // 16 * 8 + d % 16,) if d % 16 < 8 else None for d in range(64)]
    packet = tuple(range(8))
    assert cells(written, 32) == (8, 16, packet)
    # The upper half of a tensor: the cell is one column, 32 columns on.
    upper = [None] * 32 + [(d,) for d in range(32)]
    assert cells(upper, 32) == (1, 1, (32,))
    # The gate and the up columns of a pair, each in its half: a cell of 16
    # source columns goes to 8 columns of the lower half and 8 of the upper.
    saved = [(16 * (d // 8) + d % 8,) for d in range(32)]
    saved += [(16 * (d // 8) + d % 8 + 8,) for d in range(32)]
    assert cells(saved, 64) == (16, 8, (*packet, *range(32, 40)))


def test_lanes_cover_the_tile_once() -> None:
    owners, bases = planner._tile_owners(
        planner.canonical_lane_registers(False), (2, 64)
    )
    assert bases == ((0, 0), (0, 32), (1, 0), (1, 32))
    assert owners[(1, 40)] == (3, 8)
    owners, bases = planner._tile_owners(
        planner.canonical_lane_registers(True), (32, 32)
    )
    assert len(bases) == 32 and len(owners) == 32 * 32
    # Columns 16 j + i and 16 j + 8 + i of the kernel (the tile's rows here)
    # are registers of one lane in both orientations.
    for row in range(32):
        for column in (0, 3, 16, 23):
            assert owners[(column, row)][0] == owners[(column + 8, row)][0]
    with pytest.raises(_UnsupportedFragment, match="do not cover"):
        planner._tile_owners(planner.canonical_lane_registers(False), (1, 48))


def test_destination_column_follows_the_lane() -> None:
    source = "s"
    constant = _program((0,), (0,), ((0, 0),))
    assert _destination_column(constant, source) == (
        "(s) // cutlass.Int32(16) * cutlass.Int32(8) + cutlass.Int32(0)"
    )
    affine = _program((0,), (0,), tuple((r, r) for r in range(8)))
    assert "(cutlass.Int32(1) * ((s) % cutlass.Int32(16)) + cutlass.Int32(0))" in (
        _destination_column(affine, source)
    )
    table = _program((0,), (0,), ((0, 0), (1, 5), (2, 3)))
    chosen = _destination_column(table, source)
    assert "cutlass.Int32(5) if" in chosen and chosen.endswith("cutlass.Int32(3)))")


def test_runs_are_consecutive_columns_of_one_row() -> None:
    assert _runs((0, 0, 0, 1, 1, 0), (0, 1, 2, 0, 1, 3)) == [(0, 3), (3, 2), (5, 1)]
    assert _runs((0,) * 16, tuple(range(16))) == [(0, 16)]
    # The two halves of a tensor: two runs of one row.
    assert _runs((0,) * 16, (*range(8), *range(256, 264))) == [(0, 8), (8, 8)]


def test_chunks_hold_whole_pieces() -> None:
    """A lane finishes its outputs a chunk at a time: whole pieces of every
    store, eight outputs unless a piece is longer."""
    packets = [(first, 8) for first in range(0, 32, 8)]
    singles = [(output, 1) for output in range(32)]
    assert lane_chunks(32, [packets, packets], 8) == packets
    assert lane_chunks(32, [packets, singles], 8) == packets
    assert lane_chunks(32, [singles], 8) == packets
    assert lane_chunks(32, [singles], 1) == singles
    assert lane_chunks(16, [[(0, 16)]], 8) == [(0, 16)]
    # Pieces of two moves that end at different outputs stay together.
    assert lane_chunks(12, [[(0, 8), (8, 4)], [(0, 4), (4, 8)]], 8) == [(0, 12)]


def test_packets_need_whole_lanes_in_a_partial_column_tile() -> None:
    """A run of a lane's outputs is stored in whole packets when the lane's
    columns and the tensor's rows start one.  In a
    partial last column tile that needs every lane inside the contraction's
    columns or outside them, whole: a lane cut in two checks each output and
    moves single elements."""
    row = _program((0,) * 32, tuple(range(32)), ((0, 0),), (1, 1))
    lane = _LaneStore(
        program=row,
        place=_Rows("out"),
        dtype="cutlass.BFloat16",
        element_bytes=2,
        values="values",
        column="column",
        align="align",
        row="row",
        source="source",
        first_row="first",
        rows="rows",
        index="cutlass.Int32",
        edge=False,
        whole_lanes=True,
    )
    tensor = torch.empty((4, 640), dtype=torch.bfloat16)
    packets = lane.whole_packets
    assert packets(tensor, 32)
    assert lane.exists(8, 8) == "row + cutlass.Int32(0) < rows"
    # Lanes or rows that do not start a packet take elements, and so do
    # columns that are not consecutive elements: 16 bytes of such a tensor
    # hold elements it does not name.
    assert not packets(tensor, 4)
    assert not packets(torch.empty((4, 636), dtype=torch.bfloat16), 32)
    apart = torch.empty((4, 1280), dtype=torch.bfloat16)[:, ::2]
    assert apart.shape == tensor.shape and not packets(apart, 32)
    whole = dataclasses.replace(lane, edge=True)
    assert whole.whole_packets(tensor, 32)
    assert whole.exists(8, 8) == (
        "row + cutlass.Int32(0) < rows and source + cutlass.Int32(0) < "
        "cutlass.Int32(640)"
    )
    cut = dataclasses.replace(lane, edge=True, whole_lanes=False)
    assert not cut.whole_packets(tensor, 32)
    assert cut.exists(9, 1).endswith("source + cutlass.Int32(9) < cutlass.Int32(640)")
    # A chunk over several rows is under the predicate of its first one, and
    # what it stores of a later row under that row's.
    rows = _program((16, 17, 16, 17, 24, 25, 24, 25), (0,) * 8, ((0, 0),), (1, 1))
    several = dataclasses.replace(lane, program=rows)
    assert several.exists(0, 8) == "row + cutlass.Int32(16) < rows"
    moves = [[(output, 1, f"move{output}") for output in range(8)]]
    assert _chunk_moves(several, moves, range(8)) == [
        "move0",
        "move2",
        "if row + cutlass.Int32(17) < rows:\n    move1\n    move3",
        "if row + cutlass.Int32(24) < rows:\n    move4\n    move6",
        "if row + cutlass.Int32(25) < rows:\n    move5\n    move7",
    ]
    assert _chunk_moves(lane, moves, range(4, 8)) == [f"move{n}" for n in range(4, 8)]
    assert _chunk_moves(several, [], range(8)) == []


def test_stores_share_a_loop_when_their_outputs_are_the_same_elements() -> None:
    """Stores whose outputs are the same elements of their values (of one
    shape, in the same rows) compute them in one loop; a store whose
    elements do not step with the tiles keeps its own."""

    def store(*elements: int, base: int = 0) -> Tcgen05WorklistProgram:
        outputs = tuple(range(len(elements)))
        return dataclasses.replace(
            _program((0,) * len(elements), outputs, ((0, 0),)),
            elements=(elements, ((0, base),), 8),
        )

    tile, half = (1, 256, 64), (1, 256, 32)
    gate = store(0, 1, 2, 3)
    assert _loops([gate, gate, gate], [tile] * 3) == [[0, 1, 2]]
    assert _loops([gate, store(1, 0, 3, 2), gate], [tile] * 3) == [[0, 2], [1]]
    assert _loops([gate, store(0, 1, 2, 3, base=8)], [tile] * 2) == [[0], [1]]
    assert _loops([gate, gate], [tile, half]) == [[0], [1]]
    rows = dataclasses.replace(gate, row_offsets=(0, 0, 1, 1))
    assert _loops([gate, rows], [tile] * 2) == [[0], [1]]
    irregular = dataclasses.replace(gate, elements=None)
    assert _loops([irregular, irregular], [tile] * 2) == [[0], [1]]


def test_capability_marker_keeps_its_module_name_and_value() -> None:
    """Kernels outside the repository probe the marker by module and name
    and write a worklist that computes what it stores only where it reads 1;
    the second marker says the same of that worklist's epilogue warp groups."""
    assert vars(planner)["GROUPED_WORKLIST_PROGRAM_ABI"] == 1
    assert vars(planner)["GROUPED_WORKLIST_WINDOW_ABI"] == 1
    assert vars(planner)["GROUPED_WORKLIST_PROGRAM_WARP_GROUPS"] == 1
    assert vars(planner)["GROUPED_WORKLIST_PROGRAM_SUBTILES"] == 1
    assert vars(planner)["GROUPED_WORKLIST_GUARDED_PROGRAM"] == 1


def test_program_needs_the_device_worklist_with_static_columns() -> None:
    """A dynamic column count leaves the kernel what it was."""
    with cute_epilogue.gb300_render_target():
        dynamic = helion.kernel(
            wp.gated.fn, backend="cute", static_shapes=False, fast_math=False
        )._bind_isolated((*wp.operands(width=256), "swiglu"))
    assert not dynamic.config_spec.tcgen05.grouped_worklist_program
    assert torch.bfloat16 == wp.operands()[0].dtype


# Forms of the operands a training kernel is bound with, not of its source:
# a saved tensor of half the worklist's rows, tensors whose columns are every
# other element of their storage, and two destinations that are separate
# wrappers of one allocation.
_OPERAND_FORMS = ("short", "apart", "overlapping")


def _training_args(form: str = "idiom") -> tuple[object, ...]:
    """The arguments of ``gated_saved`` at 512 product columns, in a form of
    the source or of the operands (``_OPERAND_FORMS``)."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    saved = torch.empty((a.shape[0], 512), dtype=a.dtype)
    if form == "apart":
        saved = torch.empty((a.shape[0], 1024), dtype=a.dtype)[:, ::2]
    elif form == "overlapping":
        out = torch.from_dlpack(saved)[:, :256]
        assert out.untyped_storage() != saved.untyped_storage()
        assert out.data_ptr() == saved.data_ptr()
    source = "idiom" if form in _OPERAND_FORMS else form
    return (a, weight, offsets, out, saved, "swiglu", source)


@_once
def _training(kernel_name: str, form: str = "idiom"):
    """``gated_saved`` bound with ``_training_args``."""
    assert kernel_name == "gated_saved"
    with cute_epilogue.gb300_render_target():
        return wp.gated_saved._bind_isolated(_training_args(form))


@functools.cache
def _training_code(kernel_name: str, orientation: str) -> str:
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        return _training(kernel_name).to_code(
            wp.worklist_config(orientation), output_origin_lines=False
        )


def _lane_bases(code: str, name: str) -> list[int]:
    """The constant of the first two lane columns ``name`` that the kernel
    computes: where a lane's columns of each tensor start."""
    found = [
        re.search(r"cutlass\.Int32\((\d+)\)\)*$", line)
        for line in code.splitlines()
        if re.match(rf"\s*{name}(_1)? = ", line)
    ]
    return [int(match.group(1)) for match in found if match is not None]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_more_stores_save_the_product_the_gate_reads(orientation: str) -> None:
    """Three stores of one accumulator: the gate of its pairs in one tensor,
    and its rounded gate columns and up columns in the two halves of
    another.  Their outputs are the same elements of three values, so one
    loop computes them, rounding each operand once, and a lane's columns of
    either half are 256 columns apart."""
    code = _training_code("gated_saved", orientation)
    assert wp.WORKLIST_PROGRAM in code and "tcgen05_tma_store_atom" not in code
    loop = _chunks(code, orientation, 2)[0]
    assert sum(line.startswith("tcgen05_program_rD") for line in loop) == 3
    assert sum("= cutlass.BFloat16(tcgen05_epi_acc" in line for line in loop) == 2
    assert _lane_bases(code, "tcgen05_program_column") == [0, 256]
    stores = [line for line in code.splitlines() if "tcgen05_program_rD" in line]
    for tensor, packets, elements in (("saved", 4, 32), ("out", 2, 16)):
        mine = [line for line in stores if f"{tensor}.iterator" in line]
        if orientation == "mn":
            assert len(mine) == packets
            assert all("cute.nvgpu.CopyR2GOp()" in line for line in mine)
        else:
            assert len(mine) == elements
            assert all(".store(tcgen05_program_rD" in line for line in mine)


def test_destinations_of_a_program_are_proved_disjoint() -> None:
    """Stores into two tensors have no order between them, lane by lane, so
    a program needs the proof that the two share no element: the storage
    facts of the binding.  Storages that differ are no such proof.  Two
    wrappers of one allocation have a storage each and the same memory: the
    program is declined, where two allocations are one.

    Two stores into one tensor write columns of their own, for the same
    reason: the lanes issue a tile's stores in the order of the plans."""
    spec = _training("gated_saved", "overlapping").config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert (
        "E-ALIAS: two stores of the program write tensors that are not proved "
        "disjoint" in str(spec.tcgen05.epilogue_decline)
    )
    assert _training("gated_saved").config_spec.tcgen05.grouped_worklist_program
    spec = _training("gated_saved", "same_columns").config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert "E-STORE: two stores of the program write the same columns" in str(
        spec.tcgen05.epilogue_decline
    )


def test_tensors_whose_columns_lie_apart_take_elements() -> None:
    """A packet is 16 bytes of memory.  Where a tensor's columns are not
    consecutive elements (``backing[:, ::2]``, as the tensor of the saved
    product) those bytes hold elements the kernel does not name, so the M,N
    lanes, which store packets of contiguous rows, store single elements of
    it, each at the tensor's own strides."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        bound = _training("gated_saved", "apart")
        assert bound.config_spec.tcgen05.grouped_worklist_program
        code = bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)
    assert wp.WORKLIST_PROGRAM in code
    lines = [line.strip() for line in code.splitlines()]
    stores = [line for line in lines if "tcgen05_program_rD" in line]
    saved = [line for line in stores if "saved.iterator" in line]
    # The two halves of the saved product, 16 columns each of a lane's 32.
    assert len(saved) == 32
    assert all(".store(tcgen05_program_rD" in line for line in saved)
    assert all("saved.layout.stride[1]" in line for line in saved)
    # The gate's tensor is contiguous and takes packets, as every tensor of
    # the same kernel does on contiguous operands.
    gate = [line for line in stores if "out.iterator" in line]
    assert len(gate) == 2 and all("CopyR2GOp" in line for line in gate)
    assert _training_code("gated_saved", "mn").count("CopyR2GOp") == 6


def test_element_offsets_are_formed_in_the_index_type_where_it_holds_them() -> None:
    """The lanes form the offset of a single element, ``row * stride[0] +
    column * stride[1]``, in the kernel's index type where that type holds
    the offset of the tensor's last element, and in 64 bits where it does
    not: the test is of the layout the binding has, on numbers."""
    far, near = (1 << 22, 2), (1 << 21, 2)
    # Row 512 of rows 2**22 apart lies 2**31 elements in.
    assert not _element_offsets_fit((1024, 64), far, 32)
    assert _element_offsets_fit((512, 64), far, 32)
    assert not _element_offsets_fit((513, 64), far, 32)
    assert _element_offsets_fit((1024, 64), near, 32)
    assert _element_offsets_fit((1024, 64), far, 64)
    # The last element's offset is the sum of both dimensions' last ones.
    assert _element_offsets_fit((2, 1), (2**31 - 1, 1), 32)
    assert not _element_offsets_fit((2, 1), (2**31, 1), 32)
    assert not _element_offsets_fit((2, 2), (2**31 - 1, 1), 32)
    assert not _element_offsets_fit((1, 2**20 + 1), (1, 2**11), 32)
    # A size or a stride that is no number is not proved to fit.
    assert not _element_offsets_fit((1024, object()), near, 32)
    assert not _element_offsets_fit((1024, 64), (object(), 2), 32)
    element = "(out.iterator + {0}(row) * {0}(out.layout.stride[0]) + "
    element += "{0}(column) * {0}(out.layout.stride[1]))"
    for index in ("cutlass.Int32", "cutlass.Int64"):
        assert _Rows("out").element(index, "row", "column") == element.format(index)
        assert _Rows("out", wide=True).element(
            index, "row", "column"
        ) == element.format("cutlass.Int64")


def test_elements_past_the_index_type_are_addressed_in_64_bits() -> None:
    """With explicit int32 indices, a destination of 1,024 rows that are
    2**22 elements apart has row 512 at element offset 2**31.
    Formed in 32 bits, the offset of an element of that row is
    negative and the store lands ahead of the tensor; the lanes form the
    offsets of such a tensor in 64 bits, as a packet's address always is.
    With the rows 2**21 apart the last element lies below 2**31 and the
    stores are those the index type always gave: the two renders differ in
    the type of the offsets and in nothing else of their stores.

    The far bind is one whose reach is not proven, which the worklist
    heuristic seeds the N,M worklists and no M,N one: the program is seeded
    in its N,M lanes there, and a config that names the M,N orientation
    still renders."""
    require_cute_codegen()
    a, weight, offsets, _ = wp.operands(n=128, width=64)
    row = "tcgen05_grouped_global_m_start + tcgen05_program_row + cutlass.Int32(0)"
    column = "tcgen05_program_column + cutlass.Int32(0)"
    first = (
        "(out.iterator + {0}(" + row + ") * {0}(out.layout.stride[0]) + "
        "{0}(" + column + ") * {0}(out.layout.stride[1]))"
        ".store(tcgen05_program_rD[0])"
    )
    stores: dict[tuple[int, str], list[str]] = {}
    for row_stride in (1 << 22, 1 << 21):
        # (1,024 rows 2**22 elements apart are 8 GiB of BF16, which no test
        # allocates: the tensor reports the strides)
        out = apart(torch.empty([1024, 64], dtype=torch.bfloat16), row_stride, 2)
        with cute_epilogue.gb300_render_target():
            bound = wp.gated._bind_isolated((a, weight, offsets, out, "swiglu"))
            assert bound.env.index_dtype is torch.int32
            assert bound.config_spec.tcgen05.grouped_worklist_program
            seeded = {
                seed.get("tcgen05_grouped_worklist_orientation", "nm")
                for seed in bound.config_spec.compiler_seed_configs
            }
            assert seeded == ({"nm"} if row_stride == 1 << 22 else {"nm", "mn"})
            for orientation in ORIENTATIONS:
                code = bound.to_code(
                    wp.worklist_config(orientation), output_origin_lines=False
                )
                stores[row_stride, orientation] = [
                    line.strip()
                    for line in code.splitlines()
                    if "out.iterator +" in line
                ]
    for orientation in ORIENTATIONS:
        far, near = stores[1 << 22, orientation], stores[1 << 21, orientation]
        # Columns two elements apart: single elements in both orientations.
        assert len(far) == len(near) == 16
        assert far[0] == first.format("cutlass.Int64")
        assert all(
            "cutlass.Int64(out.layout.stride[0])" in line
            and "cutlass.Int64(out.layout.stride[1])" in line
            for line in far
        )
        assert near[0] == first.format("cutlass.Int32")
        assert not any("cutlass.Int64" in line for line in near)
        assert [line.replace("cutlass.Int64", "cutlass.Int32") for line in far] == near


def _window_args(
    form: str = "idiom", elements: int = 4 * 1024 * 512, rows: int = 1024
) -> tuple[object, ...]:
    """The arguments of ``gated_saved_window`` at ``rows`` rows of a
    512-element saved product, in a buffer of ``elements`` (always the size
    of windows of 1,024 rows).  Five forms are of the operands:
    ``apart`` is a buffer whose elements are every other one of its storage,
    ``written_field`` a field that is 16 bytes of the buffer the kernel
    stores into, ``narrow_field`` a field of 32-bit integers,
    ``written_layout`` offsets whose first entry is the last eight bytes of
    that buffer (its last four elements), the other entries behind it, and
    ``rows_behind`` packed rows that are the elements behind that buffer in
    one allocation with it."""
    a, weight, offsets, out = wp.operands(rows=rows, n=512, width=256)
    buffer = torch.empty([elements], dtype=a.dtype)
    if form == "apart":
        buffer = torch.empty([2 * elements], dtype=a.dtype)[::2]
    if form == "written_layout":
        backing = torch.empty([elements + 16], dtype=a.dtype)
        buffer = backing[:elements]
        offsets = backing[elements - 4 :].view(torch.int64)
        assert offsets.shape == (5,) and offsets.data_ptr() == buffer[-4:].data_ptr()
    if form == "rows_behind":
        backing = torch.empty([elements + a.numel()], dtype=a.dtype)
        buffer = backing[:elements]
        a = backing[elements:].view(a.shape)
    operand_forms = (
        "apart",
        "written_field",
        "narrow_field",
        "written_layout",
        "rows_behind",
    )
    source = "idiom" if form in operand_forms else form
    field = torch.empty(
        [2], dtype=torch.int32 if form == "narrow_field" else torch.int64
    )
    if form == "written_field":
        field = buffer.reshape(-1)[:8].view(torch.int64)
    return (a, weight, offsets, out, buffer, field, "swiglu", source)


@_once
def _window(kernel_name: str, form: str = "idiom", elements: int = 4 * 1024 * 512):
    """``gated_saved_window`` bound with ``_window_args``."""
    assert kernel_name == "gated_saved_window"
    with cute_epilogue.gb300_render_target():
        return wp.gated_saved_window._bind_isolated(_window_args(form, elements))


@functools.cache
def _window_code(kernel_name: str, orientation: str) -> str:
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        return _window(kernel_name).to_code(
            wp.worklist_config(orientation), output_origin_lines=False
        )


def _relaunch(code: str, **tensors: torch.Tensor) -> None:
    """A raw launch of a rendered program worklist on ``tensors`` (by the
    kernel's argument names), as a launch that reuses the compiled kernel
    with other tensors makes it: the launcher's checks, on the CPU."""
    plans: list[dict[str, Any]] = wrapper_plans(code)
    (group,) = [
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    ]
    positions = {
        "offsets": group["layout_idx"],
        "a": group["lhs_idx"],
        "weight": group["rhs_idx"],
        **dict(
            zip(group["program_tensor_names"], group["program_tensor_idx"], strict=True)
        ),
    }
    assert sorted(positions.values()) == list(range(len(positions)))
    args = [tensors[name] for name in sorted(positions, key=positions.__getitem__)]
    marshal_grouped_raw_launch(plans, args)


def test_launch_keeps_the_tensors_the_lanes_address() -> None:
    """The lanes store at the sizes their code was compiled with (a
    destination's rows and columns, the elements a window is bounded by, the
    consecutive columns a packet spans), and no descriptor of the launch
    knows their tensors.  The worklist's plan names each one, and a launch
    with another shape, element type or strides is refused by its name: here
    without the launch guard, which the worklist's own order does not have.
    A destination with fewer rows or columns would be stored past its end.

    The contraction's operands are the launch's to keep, as every device
    worklist's: a program's launch is refused a packed operand of fewer rows
    (as small as one row) and weights of fewer groups or columns, which the
    device would read past their end."""
    bf16 = torch.bfloat16
    a, weight, offsets, out = wp.operands(n=512, width=256)
    saved = torch.empty((1024, 512), dtype=bf16)
    buffer = torch.empty([4 * 1024 * 512], dtype=bf16)
    field = torch.empty([2], dtype=torch.int64)
    operands = {
        # (an allocation of its own, as small as one row)
        "a": (torch.empty((1, 128), dtype=bf16), a[:512]),
        "weight": (weight[:2], weight[:, :256]),
    }
    launches = (
        # (code, the bound tensors, what a launch may not replace them by)
        *(
            (
                _gated(orientation),
                {"offsets": offsets, "a": a, "weight": weight, "out": out},
                {
                    "out": (
                        out[:512],
                        out[:, :128],
                        torch.empty((1, 128), dtype=bf16),
                        out.float(),
                        torch.empty((1024, 512), dtype=bf16)[:, ::2],
                    )
                },
                operands,
            )
            for orientation in ORIENTATIONS
        ),
        (
            _window_code("gated_saved_window", "mn"),
            {
                "offsets": offsets,
                "a": a,
                "weight": weight,
                "out": out,
                "buffer": buffer,
                "field": field,
            },
            {
                "out": (out[:512],),
                "buffer": (
                    buffer[:-1],
                    buffer[:64],
                    buffer.float(),
                    torch.empty([2 * buffer.numel()], dtype=bf16)[::2],
                ),
                "field": (field[:1], field.int()),
            },
            operands,
        ),
        (
            _training_code("gated_saved", "nm"),
            {"offsets": offsets, "a": a, "weight": weight, "out": out, "saved": saved},
            {"out": (out[:512],), "saved": (saved[:512], saved[:, :256])},
            operands,
        ),
    )
    for code, bound, refused, short in launches:
        _relaunch(code, **bound)
        for name, others in refused.items():
            for other in others:
                with pytest.raises(exc.BackendUnsupported, match=repr(name)):
                    _relaunch(code, **{**bound, name: other})
        for name, others in short.items():
            for other in others:
                with pytest.raises(
                    exc.BackendUnsupported,
                    match="launches on A and weights of the shapes",
                ):
                    _relaunch(code, **{**bound, name: other})


def test_launch_keeps_the_stored_tensors_apart() -> None:
    """The planner admits a program on proofs about the tensors the kernel
    is bound with: two destinations share no memory (their stores have no
    order), nor does a destination with the field of a window (the lanes
    read it between the stores of other tiles).  A launch that reuses the
    compiled kernel with other tensors has no bind behind it, so the
    launcher keeps the same of their memory: by the bytes each tensor spans,
    whichever allocation they are in."""
    bf16 = torch.bfloat16
    a, weight, offsets, out = wp.operands(n=512, width=256)
    joint = torch.empty((2048, 512), dtype=bf16)
    code = _training_code("gated_saved", "nm")
    bound = {"offsets": offsets, "a": a, "weight": weight}
    saved, flat, end = joint[:1024], joint.view(-1), 1024 * 512

    def gate_at(first: int) -> torch.Tensor:
        """A tensor of the gate from element ``first`` of the allocation."""
        return flat[first : first + out.numel()].view(out.shape)

    # Two parts of one allocation are two tensors of a launch: the gate from
    # the first element behind the saved product on.
    _relaunch(code, **bound, out=gate_at(end), saved=saved)
    # The gate inside the saved product, and over its last row or element.
    for first in (0, end - 256, end - 1):
        with pytest.raises(exc.BackendUnsupported, match="'saved' overlaps 'out'"):
            _relaunch(code, **bound, out=gate_at(first), saved=saved)

    # A field inside the buffer its window stores: one tile's stores would
    # change the position another tile reads.
    buffer = torch.empty([4 * 1024 * 512], dtype=bf16)
    field = torch.empty([2], dtype=torch.int64)
    window = _window_code("gated_saved_window", "mn")
    named = {"offsets": offsets, "a": a, "weight": weight, "out": out}
    _relaunch(window, **named, buffer=buffer, field=field)
    for inside in (buffer[:8], buffer[-8:]):
        with pytest.raises(exc.BackendUnsupported, match="'buffer' overlaps 'field'"):
            _relaunch(window, **named, buffer=buffer, field=inside.view(torch.int64))
    with pytest.raises(exc.BackendUnsupported, match="'out' overlaps 'buffer'"):
        _relaunch(
            window,
            **named | {"out": buffer[: out.numel()].view(out.shape)},
            buffer=buffer,
            field=field,
        )


def test_launch_keeps_the_layout_apart_from_the_stored_tensors() -> None:
    """The prologue of every CTA reads the worklist's layout, and one tile of
    the source may be work items of two CTAs (a row block of two source
    tiles): a store of the first into the layout's memory, ahead of the
    second's prologue, would give the halves of one tile two readings of
    their group, where the source reads the group once, ahead of the tile's
    stores.  The planner admits a program only for a layout the kernel does
    not write (the disqualified table's rows of a layout).  A launch that
    reuses the compiled kernel with other tensors has no bind behind it, so
    the launcher keeps the same of their memory, by the bytes each spans: the
    layout overlaps no tensor the lanes store, whichever allocation it is
    in.  With a tensor the lanes only load it may share memory."""
    bf16 = torch.bfloat16
    a, weight, offsets, out = wp.operands(n=512, width=256)
    elements = 4 * 1024 * 512
    # One allocation: the window's buffer, and 40 bytes behind it.
    backing = torch.empty([elements + 20], dtype=bf16)
    buffer = backing[:elements]
    field = torch.empty([2], dtype=torch.int64)

    def layout_at(first: int) -> torch.Tensor:
        """Offsets of five groups' ends from element ``first`` of the
        allocation on."""
        return backing[first : first + 20].view(torch.int64)

    window = _window_code("gated_saved_window", "mn")
    named = {"a": a, "weight": weight, "out": out, "buffer": buffer, "field": field}
    _relaunch(window, **named, offsets=offsets)
    # Two parts of one allocation are two tensors of a launch: the layout
    # from the first byte behind the buffer on.
    _relaunch(window, **named, offsets=layout_at(elements))
    # Its first entry the buffer's last four elements (the other four behind
    # the buffer), all but its last entry inside the buffer, and all of it.
    for first in (elements - 4, elements - 16, 0):
        with pytest.raises(
            exc.BackendUnsupported, match="'buffer' overlaps the worklist's layout"
        ):
            _relaunch(window, **named, offsets=layout_at(first))
    # The layout inside a tensor of the worklist's rows: the gate's output,
    # under either worklist.
    inside = out.reshape(-1)[-20:].view(torch.int64)
    for code in (_gated("nm"), _gated("mn"), window):
        with pytest.raises(
            exc.BackendUnsupported, match="'out' overlaps the worklist's layout"
        ):
            _relaunch(code, **named, offsets=inside)
    # A field of the layout's own entries: two tensors that are only loaded.
    _relaunch(window, **named | {"field": offsets[:2]}, offsets=offsets)


def test_layout_of_sizes_is_proved_unwritten_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The source of a layout of sizes loads the layout once for a group's
    size and once for every group ahead of it, all loads of one tensor.  The
    proof that the kernel does not write the layout is of that tensor, and
    is asked once for it, as it is asked once of a window's field: asked of
    every load, it would walk the kernel's effects once for every group."""
    asked: list[tuple[int, ...]] = []
    proof = fragment_epilogue.host_load_is_readonly

    def counted(load: torch.fx.Node, *args: object, **kwargs: object) -> bool:
        asked.append(tuple(cast("torch.fx.Node", load.args[0]).meta["val"].shape))
        return proof(load, *args, **kwargs)

    monkeypatch.setattr(fragment_epilogue, "host_load_is_readonly", counted)
    a, weight, _offsets, _out = wp.operands(n=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    layout = torch.empty([4], dtype=torch.int64)
    field = torch.empty([2], dtype=torch.int64)
    with cute_epilogue.gb300_render_target():
        bound = wp.window_layouts._bind_isolated(
            (a, weight, layout, buffer, field, "split_sizes")
        )
    assert bound.config_spec.tcgen05.grouped_worklist_program
    # Every time the planner looks at the program: one question of the
    # layout's four entries, and one of the field's two for each of the
    # program's two stores.
    assert set(asked) == {(4,), (2,)}
    assert asked.count((2,)) == 2 * asked.count((4,)) > 0


def test_launch_keeps_the_operands_apart_from_the_stored_tensors() -> None:
    """A tile of the source reads its operands ahead of its stores.  The
    worklist may run that tile as several work items (a row block of two
    source tiles, a column tile of its own), and the loads of one can come
    behind the stores of another: a destination inside the memory of the
    packed rows or of the weights would have a work item contract what
    another has stored.  The planner admits a program only for destinations
    proved apart from both operands (the disqualified table's rows of a
    destination in an operand's memory).  A launch that reuses the compiled
    kernel with other tensors has no bind behind it, so the launcher keeps
    the same of their memory, by the bytes each spans: no tensor the lanes
    store overlaps an operand, whichever allocation it is in, under either
    worklist and with the launch guard or without it."""
    bf16 = torch.bfloat16
    a, weight, offsets, out = wp.operands(n=512, width=256)
    named = {"offsets": offsets, "a": a, "weight": weight}
    for operand, inside in (("weight", weight), ("a", a)):
        text = "weights" if operand == "weight" else "packed rows"
        # One allocation: the operand, and behind it room for an output.
        backing = torch.empty([inside.numel() + out.numel()], dtype=bf16)
        end = inside.numel()
        held = backing[:end].view(inside.shape)

        def gate_at(first: int, backing: torch.Tensor = backing) -> torch.Tensor:
            """An output from element ``first`` of the allocation on."""
            return backing[first : first + out.numel()].view(out.shape)

        for code in (_gated("nm"), _gated("mn")):
            # Two parts of one allocation are two tensors of a launch: the
            # output from the first element behind the operand on.
            _relaunch(code, **named | {operand: held}, out=gate_at(end))
            # The output from the operand's first element on (in the weights:
            # ``weight.reshape(-1)[:out.numel()]`` as an output), and over
            # its last element alone.
            for first in (0, end - 1):
                with pytest.raises(
                    exc.BackendUnsupported,
                    match=f"'out' overlaps the contraction's {text}",
                ):
                    _relaunch(code, **named | {operand: held}, out=gate_at(first))
    # The buffer of a window with the packed rows inside it.
    buffer = torch.empty([4 * 1024 * 512], dtype=bf16)
    field = torch.empty([2], dtype=torch.int64)
    window = _window_code("gated_saved_window", "mn")
    _relaunch(window, **named, out=out, buffer=buffer, field=field)
    with pytest.raises(
        exc.BackendUnsupported, match="'buffer' overlaps the contraction's packed rows"
    ):
        _relaunch(
            window,
            **named | {"a": buffer[: a.numel()].view(a.shape)},
            out=out,
            buffer=buffer,
            field=field,
        )
    # A plan that names no operand is refused as it stands, and so is one
    # whose index counts from the end of the arguments: an operand's, or
    # that of a tensor the lanes address.
    plans: list[dict[str, Any]] = wrapper_plans(_gated("nm"))
    (group,) = [
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    ]
    launch = [offsets, a, weight, out]

    def changed(**keys: object) -> list[dict[str, Any]]:
        new = {key: value for key, value in (group | keys).items() if value is not None}
        return [new if plan is group else plan for plan in plans]

    for plan in (
        changed(rhs_idx=None),
        changed(rhs_idx=group["rhs_idx"] - len(launch)),
        changed(lhs_idx=group["lhs_idx"] - len(launch)),
    ):
        with pytest.raises(
            exc.BackendUnsupported, match="invalid worklist program plan"
        ):
            marshal_grouped_raw_launch(plan, launch)
    from_the_end = [index - len(launch) for index in group["program_tensor_idx"]]
    with pytest.raises(exc.BackendUnsupported, match="'out' is not one"):
        marshal_grouped_raw_launch(changed(program_tensor_idx=from_the_end), launch)


def test_span_of_a_launchs_tensor_is_its_bytes_where_it_is_compact() -> None:
    """The check of a program's tensors runs on every launch and asks each
    tensor's bytes from its first element to one past its last.  Of a
    compact tensor those are its own bytes, which it knows; of any other,
    the walk of its dimensions (``tensor_byte_span``)."""
    bf16 = torch.bfloat16
    rows = torch.empty([16, 8], dtype=bf16)
    for tensor in (
        rows,
        torch.empty([4, 512, 128], dtype=bf16),
        torch.empty([5], dtype=torch.int64),
        torch.empty([0, 8], dtype=bf16),
        torch.empty([], dtype=bf16),
        rows[:, ::2],
        rows[::2],
        rows[3:, 2:],
        rows.T,
        rows[:1].expand(16, 8),
    ):
        span = launcher._tcgen05_grouped_program_tensor_span(tensor)
        assert span == tensor_byte_span(tensor), tuple(tensor.shape)
    # Every other column of 16 rows: 127 elements from the first to the
    # last, 64 of them the tensor's.
    assert tensor_byte_span(rows[:, ::2]) == 2 * 127
    assert rows[:, ::2].nbytes == 2 * 64


def test_launch_behind_the_guard_keeps_the_output_a_program_records() -> None:
    """A one-CTA worklist and immutable weights store into a caller's output
    behind the launch guard, and their launch compares its tensors with the
    bound ones itself.  Of a worklist that stores through a descriptor it
    asks the contraction's [M, N] in rows of N elements on 16-byte
    boundaries.  The output of a program is no such tensor: the gate's has
    half the contraction's columns and the lanes store it, so its layout is
    the one the plan records for the lanes (``program_tensor_layouts``),
    which every launch keeps, with the guard or without it.

    A guarded seed of the gate therefore launches on the tensors it was
    bound with.  It is refused an output of another layout, by the lanes'
    record, the contraction's [M, N] among them, and what the guard asks
    stays: operands of the bound shapes and strides.  An output that
    overlaps an operand is refused ahead of the guard, by the check every
    launch of a program passes
    (``test_launch_keeps_the_operands_apart_from_the_stored_tensors``)."""
    bf16 = torch.bfloat16
    a, weight, offsets, out = wp.operands(n=512, width=256)
    bound = {"offsets": offsets, "a": a, "weight": weight, "out": out}
    # An output and, inside its bytes, a packed operand: one allocation.
    joint = torch.empty([out.numel()], dtype=bf16)
    overlapping = {
        "out": joint.view(out.shape),
        "a": joint[a.numel() : 2 * a.numel()].view(a.shape),
    }
    for kind in ("one_cta", "immutable"):
        code = _guarded_gate(kind)
        plans: list[dict[str, Any]] = wrapper_plans(code)
        (group,) = [
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        ]
        assert any(plan["kind"] == "helion_mma_dag_alias" for plan in plans)
        assert group["borrowed_d_dtype"] == "torch.bfloat16"
        assert (group["m_size"], group["n_size"]) == (1024, 512)
        assert group["program_tensor_layouts"] == [
            ("torch.bfloat16", (1024, 256), (256, 1))
        ]
        _relaunch(code, **bound)
        for other in (
            out[:512],
            out[:, :128],
            torch.empty((1024, 512), dtype=bf16),
            out.float(),
            torch.empty((1024, 512), dtype=bf16)[:, ::2],
        ):
            with pytest.raises(exc.BackendUnsupported, match="'out' is not one"):
                _relaunch(code, **{**bound, "out": other})
        for name, other in (
            ("a", a[:512]),
            ("a", torch.empty((1024, 256), dtype=bf16)[:, ::2]),
            ("weight", weight[:2]),
        ):
            with pytest.raises(
                exc.BackendUnsupported,
                match="grouped borrowed A/B/layout/D must match their bound",
            ):
                _relaunch(code, **{**bound, name: other})
        with pytest.raises(
            exc.BackendUnsupported,
            match="'out' overlaps the contraction's packed rows",
        ):
            _relaunch(code, **{**bound, **overlapping})
        # The guard leaves the output's layout to that record alone: a plan
        # in which the output is no tensor the lanes store names none.
        assert [
            group[key] for key in ("layout_idx", "lhs_idx", "rhs_idx", "d_idx")
        ] == [0, 1, 2, 3]
        unrecorded = [
            {**plan, "program_tensor_roles": ["load"]} if plan is group else plan
            for plan in plans
        ]
        with pytest.raises(
            exc.BackendUnsupported, match="invalid worklist program plan"
        ):
            marshal_grouped_raw_launch(unrecorded, [offsets, a, weight, out])


# The position of a window of rows of 512 elements in a buffer of 4 * 1,024
# such rows: the field's value in whole 16-byte units of eight elements, as
# the source computes it, narrowed to the 32 bits of the rows the source adds
# it to.  The test of a tile comes behind it: the 512 columns of every row of
# the tile's group lie inside the buffer.
_POSITION = (
    "tcgen05_program_position = cutlass.Int64(cutlass.Int32(cutlass.Int64("
    "(field.iterator + cutlass.Int64(0) * cutlass.Int64(field.layout.stride[0]))"
    ".load()) // cutlass.Int64(16) * cutlass.Int64(8)))"
)
_INSIDE = (
    "tcgen05_program_position >= cutlass.Int64(0) - "
    "cutlass.Int64(tcgen05_grouped_global_m_start) * cutlass.Int64(512) and "
    "tcgen05_program_position <= cutlass.Int64(2096640) - "
    "(cutlass.Int64(cutlass.Int64(tcgen05_grouped_global_m_start) + "
    "cutlass.Int64(tcgen05_grouped_problem_m)) - cutlass.Int64(1)) * "
    "cutlass.Int64(512)"
)
# The test of a tile of a program that stores into the window has a second
# part: such a worklist keeps every row of the source's row loop, and the
# walk without a test of an index is that of a group whose every row the
# packed operand has.  The group's first row there is the source's, which
# the prologue keeps beside the schedule's own: any number of 64 bits, so
# the test compares it with the operand's rows less the group's and adds
# nothing to it.
_GROUP_INSIDE = (
    "tcgen05_program_source_start >= cutlass.Int64(0) and "
    "tcgen05_program_source_start <= cutlass.Int64(1024) - "
    "cutlass.Int64(tcgen05_grouped_problem_m)"
)
_STORED = f"if ({_INSIDE}) and ({_GROUP_INSIDE}):"
# The source's first row of the tile's group, which a lane reads from the
# prologue's table once a tile, and what the walk that checks makes of it,
# once a tile as well: where the group's rows turn back to its rows ahead of
# the operand, the source's row of the group's first row and the rows to
# take off behind the turn.
_SOURCE_START = (
    "tcgen05_program_source_start = cutlass.Int64(("
    "tcgen05_grouped_source_starts.iterator + tcgen05_grouped_group_idx * "
    "cutlass.Int32(tcgen05_grouped_source_starts.layout.stride[0])).load())"
)
_ACROSS = (
    "tcgen05_program_source_start < cutlass.Int64(0) and "
    "tcgen05_program_source_turn > cutlass.Int64(0)"
)
_SOURCE_SETUP = [
    (
        "tcgen05_program_source_turn = tcgen05_program_source_start + "
        "cutlass.Int64(tcgen05_grouped_problem_m)"
    ),
    (
        f"tcgen05_program_source_first = cutlass.Int64(0) if {_ACROSS} else "
        "tcgen05_program_source_start"
    ),
    (
        "tcgen05_program_source_back = cutlass.Int64(tcgen05_grouped_problem_m) "
        f"if {_ACROSS} else cutlass.Int64(0)"
    ),
]


def _source_row(name: str, offset: int) -> str:
    """The statement of the walk that checks that gives ``name`` the source's
    row of the row ``offset`` past a lane's first."""
    position = "cutlass.Int64(tcgen05_program_row)"
    if offset:
        position = f"{position} + cutlass.Int64({offset})"
    return (
        f"{name} = tcgen05_program_source_first + {position} - "
        f"(tcgen05_program_source_back if {position} >= "
        "tcgen05_program_source_turn else cutlass.Int64(0))"
    )


_SOURCE_ROW = _source_row("tcgen05_program_source_row", 0)


def _source_rows(orientation: str) -> dict[int, str]:
    """The kernel's names for the source's rows of a lane's outputs, by
    their row past the lane's first: one row of an M,N lane, eight of an N,M
    lane."""
    rows = (0,) if orientation == "mn" else (0, 1, 8, 9, 16, 17, 24, 25)
    return {
        offset: "tcgen05_program_source_row" + (f"_{index}" if index else "")
        for index, offset in enumerate(rows)
    }


_WINDOW_ROW = "(tcgen05_program_position + cutlass.Int64("
# An access of the walk that checks: its index as the source computes it,
# wrapped to 32 bits where the source's two sums wrap, and the test that the
# index lies inside the buffer.
_INDEX = re.compile(
    r"tcgen05_program_index = cutlass\.Int64\(cutlass\.Int32\(cutlass\.Int64\("
    r"cutlass\.Int32\(tcgen05_program_position \+ cutlass\.Int64\((?P<row>.+)\) \* "
    r"cutlass\.Int64\(512\)\)\) \+ cutlass\.Int64\(.+\)\)\)$"
)


_CHECK = (
    "if tcgen05_program_index >= cutlass.Int64(0) and "
    "tcgen05_program_index < cutlass.Int64(2097152):"
)


def _walks(
    code: str, position: str = _POSITION, inside: str = _STORED
) -> tuple[str, str]:
    """The two walks of a kernel whose program names one window place: the
    walk of a tile whose window lies inside its buffer, and the walk that
    checks every access of a window.  The kernel computes the position once,
    ahead of the test that chooses between them."""
    lines = code.splitlines()
    stripped = [line.strip() for line in lines]
    assert stripped.count(position) == 1
    (test,) = [index for index, line in enumerate(stripped) if line == inside]
    assert stripped.index(position) < test
    indent = lines[test][: len(lines[test]) - len(stripped[test])]
    other = lines.index(f"{indent}else:", test)
    end = next(
        index
        for index in range(other + 1, len(lines))
        if lines[index].strip() and not lines[index].startswith(indent + " ")
    )
    return "\n".join(lines[test + 1 : other]), "\n".join(lines[other + 1 : end])


def _checked_accesses(walk: str, access: str) -> list[list[str]]:
    """The accesses of a window in the walk that checks, each the stripped
    lines from the statement of its index to its ``access`` (a store) under
    the test of that index."""
    lines = [line.strip() for line in walk.splitlines()]
    starts = [index for index, line in enumerate(lines) if _INDEX.match(line)]
    found = []
    for start in starts:
        end = next(
            index for index in range(start, len(lines)) if access in lines[index]
        )
        assert lines[end - 1] == _CHECK
        found.append(lines[start : end + 1])
    assert sum("tcgen05_program_index" in line for line in lines) == 3 * len(found)
    return found


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_saved_product_goes_to_rows_of_a_flat_buffer(orientation: str) -> None:
    """The two halves of the saved product stored into a window of a flat
    buffer.  A lane reads the position once a tile, behind the wait of its
    first work item, and tests once whether the rows of the tile's group lie
    inside the buffer and inside the packed operand.  Where they do, it
    addresses each row from the position, rows of 512 elements, with the
    columns and the packets of the saved tensor, and no test of an index.
    Where they do not, a second walk stores every element by itself, where
    the index the source computes for it lies inside the buffer.  Both
    stores name one place, so they share the position and the test; the
    host's own computation of the position is gone."""
    code = _window_code("gated_saved_window", orientation)
    assert wp.WORKLIST_PROGRAM in code and "tcgen05_tma_store_atom" not in code
    assert code.count("field.iterator") == 1 and "buffer.layout" not in code
    lines = [line.strip() for line in code.splitlines()]
    assert lines.index(_POSITION) > next(
        index
        for index, line in enumerate(lines)
        if line.startswith("tcgen05_sched_pipeline.consumer_wait(")
    )
    inside, checked = _walks(code, inside=_STORED)
    for walk in (inside, checked):
        # (the gate's own columns first, then the two halves of the product)
        assert _lane_bases(walk, "tcgen05_program_column") == [0, 0]
        assert _lane_bases(walk, "tcgen05_program_column_2") == [256]
    stores = [line.strip() for line in inside.splitlines() if "_program_rD" in line]
    mine = [line for line in stores if "buffer.iterator" in line]
    assert "tcgen05_program_index" not in inside
    assert all(
        _WINDOW_ROW in line and ") * cutlass.Int64(512) + cutlass.Int64(" in line
        for line in mine
    )
    if orientation == "mn":
        assert len(mine) == 4
        assert all("cute.nvgpu.CopyR2GOp()" in line for line in mine)
    else:
        assert len(mine) == 32
        assert all(".store(tcgen05_program_rD" in line for line in mine)
    # The gate itself goes to the rows of its tensor, in either walk with
    # the statements it has without a window.
    gate = [line for line in stores if "out.iterator" in line]
    assert len(gate) == len(mine) // 2
    assert gate == [
        line.strip()
        for line in checked.splitlines()
        if "_program_rD" in line and "out.iterator" in line
    ]
    # The walk that checks stores the 32 elements a lane holds of the two
    # halves one by one, in either orientation, and is always a loop.
    accesses = _checked_accesses(checked, ".store(tcgen05_program_rD")
    assert len(accesses) == 32
    assert all(
        len(access) == 3
        and access[2].startswith("(buffer.iterator + tcgen05_program_index).store(")
        for access in accesses
    )
    buffered = [line for line in checked.splitlines() if "buffer.iterator" in line]
    assert len(buffered) == 32
    assert all("(buffer.iterator + tcgen05_program_index)" in line for line in buffered)
    assert (
        "for tcgen05_program_subtile_1 in "
        "cutlass.range(tcgen05_subtile_count, unroll=1):"
    ) in checked


def test_walks_of_a_window_are_each_warp_groups_own() -> None:
    """With two epilogue warp groups a group walks its own subtiles of a
    tile in either walk: its rounds written out where the window lies inside
    its buffer, and one round's code in a loop where every access is
    checked.  The wait for the tile's accumulator stage is ahead of the test
    that chooses the walk, and either walk releases the stage behind the
    group's last subtile."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        code = _window("gated_saved_window").to_code(
            wp.worklist_config("mn", tcgen05_epi_warp_groups=2),
            output_origin_lines=False,
        )
    inside, checked = _walks(code, inside=_STORED)
    lines = [line.strip() for line in code.splitlines()]
    wait = "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    assert lines[lines.index(_STORED) - 1] == wait and lines.count(wait) == 1
    release = "tcgen05_acc_pipeline.consumer_release(tcgen05_acc_consumer_state)"
    for walk, loop, subtile in (
        (
            inside,
            "for tcgen05_program_round in cutlass.range_constexpr(4):",
            "tcgen05_program_subtile = cutlass.Int32(2 * tcgen05_program_round) + tcgen05_epi_group",
        ),
        (
            checked,
            "for tcgen05_program_round_1 in cutlass.range(4, unroll=1):",
            (
                "tcgen05_program_subtile_1 = "
                "cutlass.Int32(2) * tcgen05_program_round_1 + tcgen05_epi_group"
            ),
        ),
    ):
        steps = [line.strip() for line in walk.splitlines()]
        # (the walk that checks first works out the source's rows of the
        # tile's group)
        if walk is checked:
            assert steps[:3] == _SOURCE_SETUP
            steps = steps[3:]
        assert steps[:2] == [loop, subtile]
        assert steps.count(release) == 1
    assert len(_checked_accesses(checked, ".store(tcgen05_program_rD")) == 32


# The prologue's statements for the rows of a group, where the worklist
# keeps every row of the source's row loop: the group's rows of the loop,
# the source's first row (the layout's entry as the 32-bit row indices read
# it), the row the group's tiles start at, and the table's entry.
_KEPT_EXTENT = (
    "tcgen05_grouped_visible_extent = min(tcgen05_grouped_raw_extent, "
    "cutlass.Int64(1024))"
)
_KEPT_FIRST = "tcgen05_grouped_kept_start = tcgen05_grouped_raw_start"
_KEPT_START = (
    "tcgen05_grouped_visible_start = min(tcgen05_grouped_kept_start, "
    "cutlass.Int64(1024)) if tcgen05_grouped_kept_start >= cutlass.Int64(0) "
    "else cutlass.Int64(0) if tcgen05_grouped_kept_start + "
    "tcgen05_grouped_visible_extent > cutlass.Int64(0) else cutlass.Int64(1024)"
)
_KEPT_TABLE = (
    "tcgen05_grouped_source_starts[cutlass.Int32(tcgen05_grouped_metadata_group)]"
    " = cutlass.Int64(tcgen05_grouped_kept_start)"
)
# The rows of a group's row map: those the operand has of it.
_MAP_START = (
    "tcgen05_grouped_tensormap_source_start = cutlass.Int64(("
    "tcgen05_grouped_source_starts.iterator + tcgen05_grouped_metadata_idx * "
    "cutlass.Int32(tcgen05_grouped_source_starts.layout.stride[0])).load())"
)
_MAP_ROWS = (
    "tcgen05_grouped_tensormap_map_rows = cutlass.Int32("
    "tcgen05_grouped_tensormap_source_start + "
    "cutlass.Int64(tcgen05_grouped_problem_m)) if "
    "tcgen05_grouped_tensormap_source_start < cutlass.Int64(0) and "
    "tcgen05_grouped_tensormap_source_start + "
    "cutlass.Int64(tcgen05_grouped_problem_m) > cutlass.Int64(0) else "
    "min(tcgen05_grouped_problem_m, cutlass.Int32(1024) - "
    "tcgen05_grouped_global_m_start)"
)
_MAP_SHIFT = (
    "tcgen05_grouped_tensormap_row_shift = min(max(cutlass.Int32(512) - "
    "tcgen05_grouped_tensormap_map_rows, cutlass.Int32(0)), "
    "cutlass.Int32(tcgen05_grouped_global_m_start))"
)


def _tensor_row(name: str) -> str:
    """The test of a tensor's row in the walk that checks, for the source's
    row that the kernel calls ``name``."""
    return f"{name} >= cutlass.Int64(0) and {name} < cutlass.Int64(1024)"


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_store_into_a_window_keeps_every_row_of_the_sources_loop(
    orientation: str,
) -> None:
    """A group may start ahead of the packed operand or run past it.  The
    source's masked gather reads a row the operand does not have as zeros,
    and its store into a window writes the program of them wherever the
    row's index lies inside the buffer.  The worklist of such a program
    keeps every row of the source's row loop: the prologue schedules all of
    a group's rows and writes the source's first row of each group to a
    table of its own, the group's row map holds the rows the operand has of
    it (the boxes behind it load zeros), and a tile of a group that has any
    other row is walked by the loop that checks.  A lane has the source's
    row of each of its outputs there, the index of a window is made of it,
    and a store into a tensor of the worklist's rows is under the test of
    its row.  The prologue's rows of a group and the operand's row map are
    one code for both orientations, and so are these statements.  The
    layout is read in the prologue alone.

    A program without a window stores no such row: its groups are clipped
    to the operand, as every other worklist's."""
    stored = _window_code("gated_saved_window", orientation)
    plain = _training_code("gated_saved", orientation)
    clipped = "tcgen05_grouped_visible_end = "
    lines = [line.strip() for line in stored.splitlines()]
    prologue = [
        line
        for line in lines
        if line.startswith(
            (
                "tcgen05_grouped_visible_",
                "tcgen05_grouped_kept_start = ",
                "tcgen05_grouped_source_starts[",
            )
        )
    ]
    assert prologue == [_KEPT_EXTENT, _KEPT_FIRST, _KEPT_START, _KEPT_TABLE]
    start = lines.index(_MAP_START)
    assert lines[start + 1 : start + 3] == [_MAP_ROWS, _MAP_SHIFT]
    assert clipped not in stored and clipped in plain
    for name in ("tensormap_map_rows", "source_start", "kept_start"):
        assert name not in plain
    # (the layout's two entries of a group, in the prologue)
    assert stored.count("offsets.iterator") == plain.count("offsets.iterator") == 2
    assert stored.count("tcgen05_grouped_source_starts.iterator") == 2

    inside, checked = _walks(stored)
    assert lines.count(_SOURCE_START) == 1
    assert lines.index(_SOURCE_START) < lines.index(_STORED)
    assert "program_source_" not in inside
    steps = [line.strip() for line in checked.splitlines()]
    # The turn of the group's rows is worked out once, ahead of the loop;
    # the source's row of each of a lane's rows once a subtile, behind the
    # lane's row in its group.
    assert steps[:3] == _SOURCE_SETUP
    assert all(steps.count(statement) == 1 for statement in _SOURCE_SETUP)
    names = _source_rows(orientation)
    statements = [_source_row(name, offset) for offset, name in names.items()]
    first = steps.index(statements[0])
    assert steps[first : first + len(statements)] == statements
    assert sum(line.startswith("tcgen05_program_source_row") for line in steps) == len(
        statements
    )
    row = next(
        index
        for index, line in enumerate(steps)
        if line.startswith("tcgen05_program_row = ")
    )
    assert row < first
    accesses = _checked_accesses(checked, ".store(tcgen05_program_rD")
    assert len(accesses) == 32
    assert {
        cast("re.Match[str]", _INDEX.match(index)).group("row")
        for index, _test, _store in accesses
    } == set(names.values())
    # The gate's stores of a lane (two packets, or 16 elements) go to a
    # tensor of the operand's rows: each under the test of its own row.
    gate = [
        index
        for index, line in enumerate(steps)
        if "_program_rD" in line and "out.iterator" in line
    ]
    assert len(gate) == (2 if orientation == "mn" else 16)
    assert {steps[index - 1] for index in gate} == {
        f"if {_tensor_row(name)}:" for name in names.values()
    }


def _wrap32(value: int) -> int:
    """``value`` as 32 bits hold it."""
    return (value + 2**31) % 2**32 - 2**31


def _group_rows(start: int, size: int, loop: int = 1024) -> list[int]:
    """The rows the source names for a group whose entries of an int64
    layout are ``start`` and ``start + size``, under 32-bit row indices and
    a row loop of ``loop`` rows: its start and its size are the low 32 bits
    of the layout's values, and row ``m`` of the group is ``start + m`` in
    32 bits for ``m`` below ``min(size, loop)``."""
    return [
        _wrap32(_wrap32(start) + m) for m in range(min(max(_wrap32(size), 0), loop))
    ]


class _Table:
    """A table of the prologue in shared memory, on the host: the entries a
    statement stores by index, and the iterator a later one loads them
    through."""

    def __init__(self) -> None:
        self.entries: dict[tuple[int, ...], _Int] = {}
        self.layout = types.SimpleNamespace(stride=(1,))

    def __setitem__(self, index: object, value: _Int) -> None:
        key = index if isinstance(index, tuple) else (index,)
        self.entries[tuple(part.value for part in key)] = value

    @property
    def iterator(self) -> _Table:
        return self

    def __add__(self, index: _Int) -> types.SimpleNamespace:
        return types.SimpleNamespace(load=lambda: self.entries[(index.value,)])


# The layout's two entries of a group: starts ahead of the operand, inside
# it, at its last rows and behind it, at the ends of the 32 bits the row
# indices read them in and beyond those bits (2**32 + 3 names row 3).
_LAYOUT_STARTS = (
    -(2**33) + 4,
    -(2**31),
    -2000,
    -1030,
    -1024,
    -1023,
    -300,
    -5,
    -1,
    0,
    17,
    1020,
    1023,
    1024,
    1025,
    1030,
    5000,
    2**31 - 5,
    2**31 + 9,
    2**32,
    2**32 + 3,
    2**40 - 7,
)
# Sizes of a group: none, some, the operand's rows and more, below zero, and
# beyond 32 bits (2**32 is none of the source's rows; 2**32 + 9 is nine).
_LAYOUT_SIZES = (0, 1, 8, 300, 1024, 3000, -3, 2**32, 2**32 + 9)


def test_source_row_of_a_lane_is_the_sources_for_a_group_anywhere() -> None:
    """The kernel's own statements for a group's rows, run on host integers
    that wrap as the device's do, against the source's rows: the prologue's
    (the layout's two entries, the schedule's start and rows, the table's
    entry), the row map's (the rows the operand has of the group, and the
    rows its map starts ahead of it) and the lanes' (the test of a tile, the
    source's row of a lane's row, the test of a tensor's row).

    The source has 32-bit row indices over a layout of 64-bit integers: its
    start and its size are the low 32 bits of the layout's values, row ``m``
    of a group is ``start + m`` in 32 bits for ``m`` below ``min(size,
    1024)``, and its gather reads the operand's row where that is one of the
    operand's 1,024 and zeros anywhere else.

    The worklist has every one of those rows once.  Row ``r`` of its tiles
    reads the operand's row ``start' + r`` below the map's rows and zeros
    from there on, and a lane's number for it is the source's: the operand's
    own row where the map has it, and a row the operand does not have
    behind the map.  A tensor of the operand's rows has the row exactly
    where the source's has it, and the test of a tile holds exactly for a
    group whose every row the operand has."""
    code = _window_code("gated_saved_window", "mn")
    lines = [line.strip() for line in code.splitlines()]

    def statements(*prefixes: str) -> str:
        found = [line for line in lines if line.startswith(prefixes)]
        assert len(found) == len(prefixes), prefixes
        return "\n".join(found)

    prologue = compile(
        statements(
            "tcgen05_grouped_raw_start = ",
            "tcgen05_grouped_raw_end = ",
            "tcgen05_grouped_raw_extent = ",
            "tcgen05_grouped_visible_extent = ",
            "tcgen05_grouped_kept_start = ",
            "tcgen05_grouped_visible_start = ",
            "tcgen05_grouped_starts[",
            "tcgen05_grouped_problem_sizes[cutlass.Int32(tcgen05_grouped_metadata_group), cutlass.Int32(0)]",
            "tcgen05_grouped_source_starts[",
        ),
        "<prologue>",
        "exec",
    )
    row_map = compile(f"{_MAP_START}\n{_MAP_ROWS}\n{_MAP_SHIFT}", "<map>", "exec")
    assert all(line in lines for line in (_MAP_START, _MAP_ROWS, _MAP_SHIFT))
    assert _STORED in lines and _SOURCE_ROW in lines
    lanes = compile("\n".join([_SOURCE_START, *_SOURCE_SETUP]), "<lanes>", "exec")
    whole = compile(_GROUP_INSIDE, "<inside>", "eval")
    source_row = compile(_SOURCE_ROW, "<row>", "exec")
    has = compile(_tensor_row("tcgen05_program_source_row"), "<has>", "eval")
    i32, i64 = functools.partial(_Int, 32), functools.partial(_Int, 64)
    seen: collections.Counter[str] = collections.Counter()
    for start, size in itertools.product(_LAYOUT_STARTS, _LAYOUT_SIZES):
        case = (start, size)
        starts, sizes, source_starts = _Table(), _Table(), _Table()
        names: dict[str, object] = {
            "cutlass": types.SimpleNamespace(Int32=i32, Int64=i64),
            "min": min,
            "max": max,
            "offsets": types.SimpleNamespace(
                iterator=_Pointer((7, 7, start, start + size)),
                layout=types.SimpleNamespace(stride=(1,)),
            ),
            "tcgen05_grouped_metadata_group": i32(2),
            "tcgen05_grouped_metadata_idx": i32(2),
            "tcgen05_grouped_group_idx": i32(2),
            "tcgen05_grouped_starts": starts,
            "tcgen05_grouped_problem_sizes": sizes,
            "tcgen05_grouped_source_starts": source_starts,
        }
        exec(prologue, names)
        first, extent = starts.entries[(2,)], sizes.entries[(2, 0)]
        assert first.bits == extent.bits == 32
        assert source_starts.entries[(2,)].bits == 64
        # The source's rows, in the 32 bits of its row indices.
        rows = _group_rows(start, size)
        assert extent.value == len(rows), case
        assert 0 <= first.value <= 1024, case
        names["tcgen05_grouped_global_m_start"] = first
        names["tcgen05_grouped_problem_m"] = extent
        exec(row_map, names)
        map_rows = names["tcgen05_grouped_tensormap_map_rows"]
        shift = names["tcgen05_grouped_tensormap_row_shift"]
        assert isinstance(map_rows, _Int) and isinstance(shift, _Int)
        # The map lies inside the operand and holds the fetch window (512
        # rows) or starts at the operand's first row.
        assert 0 <= map_rows.value <= extent.value, case
        assert first.value + map_rows.value <= 1024, case
        assert 0 <= shift.value <= first.value, case
        assert map_rows.value + shift.value >= 512 or shift.value == first.value
        exec(lanes, names)
        inside = all(0 <= row < 1024 for row in rows)
        if rows:
            assert eval(whole, names) == inside, case
        mine = []
        for local in range(extent.value):
            names["tcgen05_program_row"] = i32(local)
            exec(source_row, names)
            row = names["tcgen05_program_source_row"]
            assert isinstance(row, _Int) and row.bits == 64
            # The source's number, but for a sum that 32 bits wrap.
            number = _wrap32(row.value)
            mine.append(number)
            held = 0 <= number < 1024
            assert eval(has, names) == held, (*case, local)
            # The box of the row reads the operand's row, or zeros.
            assert (local < map_rows.value) == held, (*case, local)
            if held:
                assert number == first.value + local == row.value, (*case, local)
            seen["inside" if held else ("ahead" if number < 0 else "behind")] += 1
            if inside:
                assert row.value == first.value + local
        assert sorted(mine) == sorted(rows), case
        if _wrap32(start) < 0 < _wrap32(start) + len(rows):
            # A group across row 0: its rows of the operand first.
            seen["across"] += 1
            assert first.value == 0 and mine[0] == 0 and mine[-1] == -1, case
    assert min(seen[kind] for kind in ("inside", "ahead", "behind")) > 1000
    assert seen["across"] > 10


def test_program_without_a_window_has_the_sources_rows_inside_the_operand() -> None:
    """A program without a window stores no row the operand does not have:
    its groups are clipped to the operand, as every other worklist's.  The
    rows it keeps are the source's all the same, in the 32 bits of the
    source's row indices whatever the layout holds: the prologue's
    statements of a group, one code for both orientations, run on host
    integers that wrap, give the group the rows of ``_group_rows`` that are
    rows of the operand, from the first of them on."""
    prefixes = (
        "tcgen05_grouped_raw_start = ",
        "tcgen05_grouped_raw_end = ",
        "tcgen05_grouped_raw_extent = ",
        "tcgen05_grouped_source_end = ",
        "tcgen05_grouped_visible_start = ",
        "tcgen05_grouped_visible_end = ",
        "tcgen05_grouped_visible_extent = ",
        "tcgen05_grouped_starts[",
    )
    rows_of = "] = cutlass.Int32(tcgen05_grouped_visible_extent)"

    def statements(orientation: str) -> list[str]:
        code = _training_code("gated_saved", orientation)
        lines = [line.strip() for line in code.splitlines()]
        found = [line for line in lines if line.startswith(prefixes)]
        assert len(found) == len(prefixes)
        (extent,) = [line for line in lines if line.endswith(rows_of)]
        assert extent.startswith("tcgen05_grouped_problem_sizes[")
        return [*found, f"rows{rows_of[1:]}"]

    assert statements("mn") == statements("nm")
    prologue = compile("\n".join(statements("mn")), "<prologue>", "exec")
    i32, i64 = functools.partial(_Int, 32), functools.partial(_Int, 64)
    kept = 0
    for start, size in itertools.product(_LAYOUT_STARTS, _LAYOUT_SIZES):
        case = (start, size)
        starts = _Table()
        names: dict[str, object] = {
            "cutlass": types.SimpleNamespace(Int32=i32, Int64=i64),
            "min": min,
            "max": max,
            "offsets": types.SimpleNamespace(
                iterator=_Pointer((7, 7, start, start + size)),
                layout=types.SimpleNamespace(stride=(1,)),
            ),
            "tcgen05_grouped_metadata_group": i32(2),
            "tcgen05_grouped_starts": starts,
        }
        exec(prologue, names)
        first, extent = starts.entries[(2,)], names["rows"]
        assert isinstance(extent, _Int) and first.bits == extent.bits == 32
        rows = [row for row in _group_rows(start, size) if 0 <= row < 1024]
        assert extent.value == len(rows), case
        if rows:
            kept += 1
            assert rows == list(range(first.value, first.value + len(rows))), case
    assert kept > 40


# Layouts of four groups over an operand of 256 rows: entries beyond 32 bits
# that a prologue reading its layout in 64 bits takes for rows (2**32 rows from
# row 0, which are no row in the 32 bits of the source's row indices); values
# beyond 32 bits that name rows -2 to 6; one row ahead of the operand and
# nothing else; a group across the operand's first row; a group that runs
# past its last row; a group of more rows than the row loop; and a group
# that lies wholly ahead of the operand.
_REFERENCE_LAYOUTS = (
    [0, 2**32, 2**32, 2**32, 2**32],
    [2**32 - 2, 2**32 + 3, 2**32 + 3, 2**32 + 7, 2**32 + 7],
    [-1, 0, 0, 0, 0],
    [-6, 2, 2, 5, 5],
    [0, 3, 3, 250, 262],
    [0, 300, 300, 300, 300],
    [-300, -3, -3, 30, 30],
)


def test_rows_of_the_source_are_those_reference_mode_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the tests of this module hold a worklist's rows against is what
    reference mode does with the source (eager PyTorch, on a CPU).  A
    group's rows are ``_group_rows``'s, in the 32 bits of the row indices
    whatever the layout holds.  A row the operand does not have, ahead of
    its first row or behind its last, is gathered as zeros, and the program
    of them is stored in a window wherever the row's index lies inside the
    buffer; a tensor of the operand's rows gets no such row."""
    # Reference mode binds a CuTe kernel: skip where the renders skip.
    require_cute_codegen()
    # Reference mode has no CPU kernel for the contraction's mixed-type
    # matmul (``aten::mm.dtype``): the matmul of the widened operands
    # stands in for it.
    matmul = torch.mm
    monkeypatch.setattr(
        torch, "mm", lambda x, y, out_dtype: matmul(x.to(out_dtype), y.to(out_dtype))
    )
    reference = helion.kernel(
        wp.gated_saved_window.fn, **{**_SETTINGS, "ref_mode": helion.RefMode.EAGER}
    )
    # (one tile a group: reference mode's tiles are whole blocks)
    rows, n, k = 256, 128, 4
    a = torch.ones((rows, k), dtype=torch.bfloat16)
    # Every element of a row's product is its group's number, 1 to 4.
    weight = torch.stack(
        [torch.full((n, k), (group + 1) / k) for group in range(4)]
    ).bfloat16()
    # The buffer holds eight rows ahead of the operand's first row, and
    # eight behind its last.
    beside = 8
    field = torch.tensor([2 * beside * n, 0])
    for layout in _REFERENCE_LAYOUTS:
        out = torch.full((rows, n // 2), _SENTINEL, dtype=torch.bfloat16)
        buffer = out.new_full(((rows + 2 * beside) * n,), _SENTINEL)
        reference(a, weight, torch.tensor(layout), out, buffer, field, "swiglu")
        gates = torch.full_like(out, _SENTINEL)
        saved = torch.full_like(buffer, _SENTINEL).reshape(-1, n)
        for group in range(4):
            size = layout[group + 1] - layout[group]
            for row in _group_rows(layout[group], size, rows):
                held = 0 <= row < rows
                product = torch.full((n // 2,), group + 1.0 if held else 0.0)
                if -beside <= row < rows + beside:
                    saved[row + beside] = product[0]
                if held:
                    gate = cute_epilogue.gate(product, product, "swiglu")
                    gates[row] = gate.to(out.dtype)
        assert torch.equal(
            buffer.view(torch.int16), saved.flatten().view(torch.int16)
        ), layout
        assert torch.equal(out.view(torch.int16), gates.view(torch.int16)), layout


def test_group_that_ends_beyond_32_bits_is_no_group_inside_its_operand() -> None:
    """The test of a tile compares a group's first row with the operand's
    rows less the group's, as 64-bit integers.  A group of 2**30 rows that
    starts at the end of an operand of 2**30 rows ends at 2**31, which a sum
    of 32-bit integers wraps below zero: such a group has no row inside the
    operand, and no walk without a test."""
    rows = 2**30
    source = _SourceRows("start", "rows", "turn", "first", "back")
    i32, i64 = functools.partial(_Int, 32), functools.partial(_Int, 64)
    window = Tcgen05WorklistWindow(
        field=torch.fx.Graph().placeholder("field"),
        index=0,
        divisor=1,
        scale=1,
        pitch=1,
        row=None,
        column=None,
        flat=frozenset(),
        position=frozenset(),
        row_bits=64,
        index_bits=64,
    )
    _position, lies_inside = _window_position(
        window,
        "field",
        name="position",
        start="start32",
        end="cutlass.Int64(start32) + cutlass.Int64(rows)",
        elements=rows,
        columns=(0, 0),
    )
    for start, inside in ((0, True), (1, False), (rows, False), (-1, False)):
        names: dict[str, object] = {
            "cutlass": types.SimpleNamespace(Int32=i32, Int64=i64),
            "start": i64(start),
            "start32": i32(min(max(start, 0), rows)),
            "rows": i32(rows),
            "position": i64(0),
        }
        assert eval(source.inside(rows), names) == inside, start
        # (a window of exactly the operand's rows at the buffer's start)
        assert eval(lies_inside, names) == (start <= 0), start
        for statement in source.setup():
            exec(statement, names)
        for local in (0, 1, rows - 1):
            names["row"] = i32(local)
            exec(source.row("mine", "row", 0), names)
            mine = names["mine"]
            assert isinstance(mine, _Int)
            turn = start + rows
            assert mine.value == (
                start + local
                if start >= 0
                else (local if local < turn else local - rows)
            ), (start, local)


@functools.cache
def _wide_rows_window_code() -> str:
    """``gated_saved_window`` as an M,N worklist under 64-bit row indices,
    which read a 64-bit layout as the numbers it holds."""
    require_cute_codegen()
    kernel = helion.kernel(
        wp.gated_saved_window.fn, **{**_SETTINGS, "index_dtype": torch.int64}
    )
    with cute_epilogue.gb300_render_target():
        return kernel._bind_isolated(_window_args()).to_code(
            wp.worklist_config("mn"), output_origin_lines=False
        )


# The layout's two entries of a group under 64-bit row indices: at the ends
# of 64 bits (``[2**63 - 1, -2**63]`` is one row, at ``2**63 - 1``: the
# difference wraps to one; eight rows across the end; no row; one row at the
# lowest number; a difference that wraps below zero), across the operand's
# first row, and at the operand's ends.
_WIDE_LAYOUTS = (
    (2**63 - 1, -(2**63)),
    (2**63 - 5, -(2**63) + 3),
    (2**63 - 1, 2**63 - 1),
    (-(2**63), -(2**63) + 1),
    (-(2**63), 2**63 - 1),
    (-3, 5),
    (-1, 0),
    (0, 1),
    (0, 1024),
    (17, 300),
    (1023, 1024),
    (1024, 1025),
    (1, 1025),
)


def test_group_at_the_end_of_64_bits_is_no_group_inside_its_operand() -> None:
    """Under 64-bit row indices a group's first row is any number of 64
    bits, and the source's sums of it wrap there: the layout
    ``[2**63 - 1, -2**63]`` names one row, the row ``2**63 - 1``, which no
    operand has.  The prologue schedules that group behind the operand, and
    the test of a tile has to fail for it: a test that added the group's
    rows to its first row would wrap below zero and pass, and the walk
    without a test would store the row behind a tensor's last one.

    The kernel's own statements of a group (the prologue's, the lanes' test
    of a tile and their row of the source), run on host integers that wrap
    as the device's do, against the source's rows in 64 bits: the test holds
    exactly for a group whose every row the operand has, and a lane's number
    of a row is the source's."""
    lines = [line.strip() for line in _wide_rows_window_code().splitlines()]

    def statements(*prefixes: str) -> str:
        found = [line for line in lines if line.startswith(prefixes)]
        assert len(found) == len(prefixes), prefixes
        return "\n".join(found)

    prologue = compile(
        statements(
            "tcgen05_grouped_raw_start = ",
            "tcgen05_grouped_raw_end = ",
            "tcgen05_grouped_raw_extent = ",
            "tcgen05_grouped_visible_extent = ",
            "tcgen05_grouped_kept_start = ",
            "tcgen05_grouped_visible_start = ",
            "tcgen05_grouped_starts[",
            "tcgen05_grouped_problem_sizes[cutlass.Int32(tcgen05_grouped_metadata_group), cutlass.Int32(0)]",
            "tcgen05_grouped_source_starts[",
        ),
        "<prologue>",
        "exec",
    )
    # (64-bit indices narrow nothing: the entries are read as they are)
    assert "cutlass.Int32(tcgen05_grouped_raw" not in "\n".join(lines)
    # The second part of the kernel's test of a tile, as the kernel has it.
    part = ") and (tcgen05_program_source_start >= "
    (tested,) = [line for line in lines if line.startswith("if (") and part in line]
    group_inside = tested[tested.index(part) + len(") and (") : -len("):")]
    assert _SOURCE_START in lines and _SOURCE_ROW in lines
    assert all(statement in lines for statement in _SOURCE_SETUP)
    lanes = compile("\n".join([_SOURCE_START, *_SOURCE_SETUP]), "<lanes>", "exec")
    whole = compile(group_inside, "<inside>", "eval")
    source_row = compile(_SOURCE_ROW, "<row>", "exec")
    i32, i64 = functools.partial(_Int, 32), functools.partial(_Int, 64)
    seen: collections.Counter[bool] = collections.Counter()
    for first, behind in _WIDE_LAYOUTS:
        case = (first, behind)
        starts, sizes, source_starts = _Table(), _Table(), _Table()
        names: dict[str, object] = {
            "cutlass": types.SimpleNamespace(Int32=i32, Int64=i64),
            "min": min,
            "max": max,
            "offsets": types.SimpleNamespace(
                iterator=_Pointer((7, 7, first, behind)),
                layout=types.SimpleNamespace(stride=(1,)),
            ),
            "tcgen05_grouped_metadata_group": i32(2),
            "tcgen05_grouped_group_idx": i32(2),
            "tcgen05_grouped_starts": starts,
            "tcgen05_grouped_problem_sizes": sizes,
            "tcgen05_grouped_source_starts": source_starts,
        }
        exec(prologue, names)
        start, extent = starts.entries[(2,)], sizes.entries[(2, 0)]
        # The source's rows: its size is the difference of the two entries,
        # and row ``m`` of the group ``first + m``, both in 64 bits.
        size = min(max(i64(behind - first).value, 0), 1024)
        rows = [i64(first + m).value for m in range(size)]
        assert extent.value == len(rows), case
        assert 0 <= start.value <= 1024, case
        assert source_starts.entries[(2,)].value == first, case
        names["tcgen05_grouped_global_m_start"] = start
        names["tcgen05_grouped_problem_m"] = extent
        exec(lanes, names)
        inside = all(0 <= row < 1024 for row in rows)
        if rows:
            assert eval(whole, names) == inside, case
            seen[inside] += 1
        mine = []
        for local in range(extent.value):
            names["tcgen05_program_row"] = i32(local)
            exec(source_row, names)
            row = names["tcgen05_program_source_row"]
            assert isinstance(row, _Int) and row.bits == 64
            mine.append(row.value)
            if inside:
                # The walk without a test addresses the schedule's row.
                assert row.value == start.value + local, (*case, local)
        assert sorted(mine) == sorted(rows), case
    assert seen[True] >= 4 and seen[False] >= 6
    # The test is the one every window program has.
    assert group_inside == _GROUP_INSIDE


@functools.cache
def _layout_window_code(form: str, index_dtype: torch.dtype) -> str:
    """``window_layouts`` over a 64-bit layout of ``form`` as an M,N
    worklist, under row indices of ``index_dtype``."""
    require_cute_codegen()
    kernel = helion.kernel(
        wp.window_layouts.fn, **{**_SETTINGS, "index_dtype": index_dtype}
    )
    a, weight, offsets, _out = wp.operands(n=512, width=256)
    layout = torch.empty([4], dtype=torch.int64) if form == "split_sizes" else offsets
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    field = torch.empty([2], dtype=torch.int64)
    with cute_epilogue.gb300_render_target():
        bound = kernel._bind_isolated((a, weight, layout, buffer, field, form))
        assert bound.config_spec.tcgen05.grouped_worklist_program
        return bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)


def _layout_rows(
    form: str, layout: torch.Tensor, group: int, index_dtype: torch.dtype
) -> list[int]:
    """The rows that the source of ``window_layouts`` names for ``group``:
    the kernel's own expressions of the group's start and size, of its rows
    and of their mask, run by torch on what the kernel is bound with (the
    layout's 64-bit entries without dimensions, the indices of the whole row
    loop in the type of the kernel's row indices).  torch promotes and wraps
    here as it does in the source."""
    index = torch.arange(1024, dtype=index_dtype)
    expert = torch.tensor(group)
    if form == "clamped_start":
        first = layout[expert]
        start = torch.clamp_min(first, 0)
        size = torch.clamp_min(
            torch.clamp_min(layout[expert + 1] - first, 0) + torch.clamp_max(first, 0),
            0,
        )
    else:
        start = (
            torch.where(expert > 0, layout[0], 0)
            + torch.where(expert > 1, layout[1], 0)
            + torch.where(expert > 2, layout[2], 0)
        )
        size = layout[expert]
    row = start + index
    active = index < size
    assert row.dtype == index_dtype
    return row[active].tolist()


class _WindowGroups:
    """The statements a rendered window program has for the rows of its
    groups, run on host integers that wrap as the device's do: the prologue
    as one thread of a one-thread block runs it (its whole loop over the
    groups, with the tables it fills), then a group's row map and the lanes'
    number of each of the group's rows."""

    def __init__(self, code: str) -> None:
        lines = [line.strip() for line in code.splitlines()]
        common = (_MAP_START, _MAP_ROWS, _MAP_SHIFT, _SOURCE_START, _SOURCE_ROW)
        assert all(statement in lines for statement in (*common, *_SOURCE_SETUP))
        prologue = ast.Module(body=device_layout_statements(code), type_ignores=[])
        self.text = ast.unparse(prologue)
        self.prologue = compile(
            ast.fix_missing_locations(prologue), "<prologue>", "exec"
        )
        self.row_map = compile("\n".join(common[:3]), "<map>", "exec")
        self.lanes = compile(
            "\n".join([_SOURCE_START, *_SOURCE_SETUP]), "<lanes>", "exec"
        )
        self.source_row = compile(_SOURCE_ROW, "<row>", "exec")

    def __call__(self, layout: Sequence[int]) -> list[tuple[int, int, int, list[int]]]:
        """Of every group of ``layout`` (the kernel's argument ``layout``):
        the row its tiles start at, the rows its map has of the operand, the
        table's entry of the source's first row, and the lanes' numbers of
        its rows."""
        i32, i64 = functools.partial(_Int, 32), functools.partial(_Int, 64)
        starts, sizes, source_starts = _Table(), _Table(), _Table()
        names: dict[str, object] = {
            "cutlass": types.SimpleNamespace(
                Int32=i32, Int64=i64, range=lambda *bounds, unroll: range(*bounds)
            ),
            "cute": types.SimpleNamespace(
                arch=types.SimpleNamespace(
                    thread_idx=lambda: (0, 0, 0), block_dim=lambda: (1, 1, 1)
                )
            ),
            "min": min,
            "max": max,
            "layout": types.SimpleNamespace(
                iterator=_Pointer(tuple(layout)),
                layout=types.SimpleNamespace(stride=(1,)),
            ),
            "tcgen05_grouped_starts": starts,
            "tcgen05_grouped_problem_sizes": sizes,
            "tcgen05_grouped_source_starts": source_starts,
        }
        exec(self.prologue, names)
        groups = []
        for group in range(len(starts.entries)):
            first, extent = starts.entries[(group,)], sizes.entries[(group, 0)]
            kept = source_starts.entries[(group,)]
            assert first.bits == extent.bits == 32 and kept.bits == 64
            names.update(
                tcgen05_grouped_metadata_idx=i32(group),
                tcgen05_grouped_group_idx=i32(group),
                tcgen05_grouped_global_m_start=first,
                tcgen05_grouped_problem_m=extent,
            )
            exec(self.row_map, names)
            exec(self.lanes, names)
            map_rows = cast("_Int", names["tcgen05_grouped_tensormap_map_rows"])
            numbers = []
            for local in range(extent.value):
                names["tcgen05_program_row"] = i32(local)
                exec(self.source_row, names)
                numbers.append(cast("_Int", names["tcgen05_program_source_row"]).value)
            groups.append((first.value, map_rows.value, kept.value, numbers))
        return groups


# Sizes of four groups whose sums leave 32 bits.  Under 32-bit row indices
# they wrap to -10 and 10 (the third group lies across the operand's first
# row, the fourth inside the operand) and to -2 and 0 (the third group is
# the two rows ahead of the operand, the fourth starts at its first row).
_WRAPPING_SIZES = (
    (2**31 - 5, 2**31 - 5, 20, 7),
    (2**31 - 1, 2**31 - 1, 2, 300),
)


# 4 cases: the two forms of a layout that no other window kernel of this
# module has, each under the row indices that narrow a 64-bit layout and
# under those that read it as it is.  The prologue has a branch of its own
# for each of the four.
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("form", ["clamped_start", "split_sizes"])
def test_window_over_another_layout_keeps_the_sources_rows(
    form: str, index_dtype: torch.dtype
) -> None:
    """A window program keeps every row of the source's row loop whatever
    the form of its layout.  The source may clamp a group's start at row 0,
    in the layout's 64 bits, before the start meets the row indices (32-bit
    indices then narrow the clamped start and size, and a narrowed start may
    again lie ahead of the operand or behind it); or it has the groups'
    sizes, a group starting at the sum of the sizes ahead of it, which wraps
    in the type of the row indices.

    The kernel's own statements, run on host integers that wrap as the
    device's do (the whole prologue, a group's row map, the lanes' number of
    each row), against the rows the source's expressions give torch
    (``_layout_rows``), for every group of layouts that start ahead of the
    operand, inside it and behind it, at the ends of 32 bits and beyond
    them: a group has the source's number of rows, the table holds the
    source's first row, the lanes' numbers are the source's rows, each of
    the operand's rows among them is the row its tile reads, and the map
    holds exactly those."""
    code = _layout_window_code(form, index_dtype)
    oracle = _WindowGroups(code)
    narrow = index_dtype is torch.int32
    # Which reading the prologue is rendered for.
    assert ("cutlass.Int64(cutlass.Int32(" in oracle.text) == narrow
    assert ("tcgen05_grouped_running_start" in oracle.text) == (form == "split_sizes")
    assert ("tcgen05_grouped_source_extent" in oracle.text) == (
        narrow and form == "clamped_start"
    )
    wide = [(first, behind - first) for first, behind in _WIDE_LAYOUTS]
    pairs = [
        *itertools.product(_LAYOUT_STARTS, _LAYOUT_SIZES),
        *([] if narrow else wide),
    ]
    if form == "clamped_start":
        # The offsets of four groups: the third is the pair.
        layouts = [(7, 7, start, start + size, start + size) for start, size in pairs]
    else:
        # The sizes of four groups: the second starts at ``start``.
        layouts = [(start, size, 5, 0) for start, size in pairs]
        layouts.extend(_WRAPPING_SIZES)
    seen: collections.Counter[str] = collections.Counter()
    for written in layouts:
        layout = [_Int(64, entry).value for entry in written]
        entries = torch.tensor(layout, dtype=torch.int64)
        for group, (first, map_rows, kept, numbers) in enumerate(oracle(layout)):
            case = (*written, group)
            rows = _layout_rows(form, entries, group, index_dtype)
            assert len(numbers) == len(rows), case
            assert 0 <= first <= 1024 and 0 <= map_rows <= len(rows), case
            # The source's numbers, but for a sum that 32 bits wrap.
            mine = [_wrap32(number) if narrow else number for number in numbers]
            assert sorted(mine) == sorted(rows), case
            if rows:
                assert (_wrap32(kept) if narrow else kept) == rows[0], case
            for local, number in enumerate(mine):
                held = 0 <= number < 1024
                # The box of the row reads the operand's row, or zeros.
                assert (local < map_rows) == held, (*case, local)
                if held:
                    assert number == first + local == numbers[local], (*case, local)
                seen["inside" if held else ("ahead" if number < 0 else "behind")] += 1
            if rows and rows[0] < 0 < rows[0] + len(rows):
                # A group across row 0: its rows of the operand first.
                seen["across"] += 1
                assert first == 0 and mine[0] == 0 and mine[-1] == -1, case
    assert min(seen["inside"], seen["behind"]) > 1000
    if form == "clamped_start" and not narrow:
        # A start clamped in 64 bits lies ahead of no row, but for a sum of
        # it that wraps at the end of 64 bits (three rows of
        # ``_WIDE_LAYOUTS``), and no group lies across row 0.
        assert seen["ahead"] == 3 and seen["across"] == 0
    else:
        # 32-bit indices narrow a clamped start to a number that may again
        # lie ahead of the operand, and a sum of sizes lies there wherever a
        # size is below zero.
        assert seen["ahead"] > 1000 and seen["across"] >= 5


class _Int:
    """``cutlass.Int32`` or ``cutlass.Int64`` on the host: ``bits`` bits that
    wrap, as the device's do, and a division that rounds down.  A value of
    the other width is narrowed to its low bits or extended with its sign,
    as the DSL converts one."""

    __slots__ = ("bits", "value")

    def __init__(self, bits: int, value: object) -> None:
        number = value.value if isinstance(value, _Int) else int(value)  # type: ignore[call-overload]
        half = 1 << (bits - 1)
        self.bits = bits
        self.value = (number + half) % (2 * half) - half

    def _same(self, other: _Int | int) -> int:
        """The value of the other operand: an integer of the same width, or
        a number of the host (the DSL takes it at this integer's width)."""
        if isinstance(other, int):
            return other
        assert other.bits == self.bits
        return other.value

    def __add__(self, other: _Int) -> _Int:
        return _Int(self.bits, self.value + self._same(other))

    def __sub__(self, other: _Int) -> _Int:
        return _Int(self.bits, self.value - self._same(other))

    def __mul__(self, other: _Int) -> _Int:
        return _Int(self.bits, self.value * self._same(other))

    def __floordiv__(self, other: _Int) -> _Int:
        return _Int(self.bits, self.value // self._same(other))

    def __ge__(self, other: _Int) -> bool:
        return self.value >= self._same(other)

    def __le__(self, other: _Int) -> bool:
        return self.value <= self._same(other)

    def __lt__(self, other: _Int) -> bool:
        return self.value < self._same(other)

    def __gt__(self, other: _Int) -> bool:
        return self.value > self._same(other)


@dataclasses.dataclass(frozen=True)
class _Pointer:
    """What the lanes' text does with a tensor's iterator: an element offset
    added to it and a load of ``values`` there, or its byte address (zero)
    for an offset in bytes."""

    values: tuple[int, ...] = ()
    offset: int = 0

    def __add__(self, offset: _Int) -> _Pointer:
        assert offset.bits == 64
        return dataclasses.replace(self, offset=self.offset + offset.value)

    def load(self) -> int:
        return self.values[self.offset]

    def toint(self) -> _Int:
        return _Int(64, self.offset)


class _HostLanes:
    """The statements a kernel's lanes get for one window place, run on host
    integers (``_Int``): rows of ``pitch`` elements, of which the program
    reaches ``columns`` (the first and the last) in the ``rows`` of a group
    (its first, and one past its last), in a buffer of ``elements``, at
    ``(field[1] // divisor) * scale`` of ``unit``, where the source's two
    sums have ``widths`` bits."""

    def __init__(
        self,
        unit: tuple[int, int],
        pitch: int,
        rows: tuple[int, int],
        columns: tuple[int, int],
        elements: int,
        widths: tuple[int, int],
    ) -> None:
        window = Tcgen05WorklistWindow(
            field=torch.fx.Graph().placeholder("field"),
            index=1,
            divisor=unit[0],
            scale=unit[1],
            pitch=pitch,
            row=None,
            column=None,
            flat=frozenset(),
            position=frozenset(),
            row_bits=widths[0],
            index_bits=widths[1],
        )
        position, inside = _window_position(
            window,
            "field",
            name="position",
            start="start",
            end="end",
            elements=elements,
            columns=columns,
        )
        place = _Rows("buffer", "position", pitch, unit[1], elements, *widths, "at")
        index, checked, pointer = place.checked("row", "column")
        self._rows = rows
        self._position = compile(position, "<position>", "exec")
        self._inside = compile(inside, "<inside>", "eval")
        self._element = compile(
            place.element("cutlass.Int32", "row", "column"), "<element>", "eval"
        )
        self._address = compile(place.address("row", "column", 2), "<address>", "eval")
        self._index = compile(index, "<index>", "exec")
        self._checked = compile(checked, "<checked>", "eval")
        self._pointer = compile(pointer, "<pointer>", "eval")
        self._names: dict[str, object] = {}

    def read(self, field: int) -> bool:
        """Compute the position from ``field``, as a lane does once a tile;
        whether the tile's window lies inside the buffer."""
        self._names = {
            "cutlass": types.SimpleNamespace(
                Int32=functools.partial(_Int, 32), Int64=functools.partial(_Int, 64)
            ),
            "field": types.SimpleNamespace(
                iterator=_Pointer((0, field)),
                layout=types.SimpleNamespace(stride=(1,)),
            ),
            "buffer": types.SimpleNamespace(iterator=_Pointer()),
            "start": self._rows[0],
            "end": self._rows[1],
        }
        exec(self._position, self._names)
        return eval(self._inside, self._names)

    def unchecked(self, row: int, column: int) -> tuple[int, int]:
        """The element ``[row, column]`` as the walk of a tile inside the
        buffer addresses it: its index, and its byte offset in a packet's
        address (elements of two bytes)."""
        self._names.update(row=row, column=column)
        element = eval(self._element, self._names)
        return element.offset, eval(self._address, self._names).value

    def checked(self, row: int, column: int) -> tuple[int, bool, int]:
        """The element ``[row, column]`` in the walk that checks: its index,
        whether the lane stores it, and the element it then addresses."""
        self._names.update(row=row, column=column)
        exec(self._index, self._names)
        at = self._names["at"]
        assert isinstance(at, _Int)
        pointer = eval(self._pointer, self._names)
        return at.value, eval(self._checked, self._names), pointer.offset


_BITS = {torch.int32: 32, torch.int64: 64}


def _source_index(
    field: int,
    unit: tuple[int, int],
    pitch: int,
    rows: tuple[int, int],
    columns: tuple[int, int],
    dtypes: tuple[torch.dtype, torch.dtype],
) -> tuple[torch.Tensor, tuple[int, int]]:
    """The index the source of a window computes for every element a program
    reaches, in torch's own integers: ``base + rows[:, None] * pitch +
    columns`` with ``base = (field[1] // divisor) * scale`` and rows and
    columns of ``dtypes``.  Also the widths of its two sums, which the
    planner reads off the same values."""
    values = torch.tensor([0, field], dtype=torch.int64)
    base = (values[1] // unit[0]) * unit[1]
    row = torch.arange(*rows, dtype=dtypes[0])
    column = torch.arange(columns[0], columns[1] + 1, dtype=dtypes[1])
    summed = base + row[:, None] * pitch
    flat = summed + column
    return flat, (_BITS[summed.dtype], _BITS[flat.dtype])


def _window_fields(
    unit: tuple[int, int],
    pitch: int,
    rows: tuple[int, int],
    columns: tuple[int, int],
    elements: int,
) -> list[int]:
    """Fields that put the elements a program reaches at each end of the
    buffer, a unit inside it and a unit outside, a row further out, and
    wholly outside; the same places 2**32 elements on and back, which sums of
    32 bits take for the same; fields that are not whole units, also below
    zero; and the ends of 64 bits, where the product with the unit wraps."""
    divisor, scale = unit
    first = rows[0] * pitch + columns[0]
    last = (rows[1] - 1) * pitch + columns[1]
    ends = (-first, elements - 1 - last)
    places = {0, *ends, -first - pitch, ends[1] + pitch, -(last + 1), elements}
    places |= {place + step for place in ends for step in (-scale, scale)}
    places |= {place + turn for place in tuple(places) for turn in (2**32, -(2**32))}
    fields = {-(2**63), divisor - 2**63, 2**63 - 1, 2**63 - 4, 2**61, 2**33, -70, -1}
    for place in places:
        units = place // scale
        fields |= {units * divisor, units * divisor + divisor - 1}
    return sorted(field for field in fields if -(2**63) <= field < 2**63)


# 3 cases: the integers of a source's rows and columns, which decide the
# widths its two sums wrap in.  (64-bit rows with 32-bit columns sum in 64
# bits, as the third case does.)
@pytest.mark.parametrize(
    ("dtypes", "widths"),
    [
        ((torch.int32, torch.int32), (32, 32)),
        ((torch.int32, torch.int64), (32, 64)),
        ((torch.int64, torch.int64), (64, 64)),
    ],
    ids=["rows32-columns32", "rows32-columns64", "rows64-columns64"],
)
def test_lanes_address_a_window_as_the_source_does(
    dtypes: tuple[torch.dtype, torch.dtype], widths: tuple[int, int]
) -> None:
    """The lanes' statements for a window, run on host integers that wrap as
    the device's do, against the source's own expression in torch.

    For every field, and every element the program reaches in the rows of a
    group: the walk that checks computes the source's index, wrapped where
    the source's sums wrap, and stores the element exactly where that
    index lies inside the buffer; the test of a tile holds exactly
    where every one of those indices does, and the walk it then selects
    addresses each element at the source's index without a test, as an
    element and as the byte address of a packet.

    Rows of six elements for eight rows, in a buffer with ten elements to
    spare and in one of nearly 2**31 (the largest that 32-bit rows address),
    for a group of every row and for one inside them, for a program that
    reaches whole rows and for one that reaches columns 1 to 4, and for
    three units: bytes in 16-byte units of eight elements, no division, and
    a unit of more elements than its divisor takes away, whose product
    leaves 64 bits."""
    pitch, extent = 6, 8
    seen: collections.Counter[tuple[bool, bool]] = collections.Counter()
    for elements, unit, rows, columns in itertools.product(
        (extent * pitch + 10, 2**31 - 16),
        ((16, 8), (1, 1), (4, 8)),
        ((0, extent), (2, 6)),
        ((0, pitch - 1), (1, 4)),
    ):
        lanes = _HostLanes(unit, pitch, rows, columns, elements, widths)
        for field in _window_fields(unit, pitch, rows, columns, elements):
            flat, summed = _source_index(field, unit, pitch, rows, columns, dtypes)
            # A base of no dimension takes the integers of the rows it is
            # added to.
            assert summed == widths
            reached = (flat >= 0) & (flat < elements)
            whole = lanes.read(field)
            case = (elements, unit, rows, columns, field)
            assert whole == bool(reached.all()), case
            seen[whole, bool(reached.any())] += 1
            for row, indices, stored in zip(
                range(*rows), flat.tolist(), reached.tolist(), strict=True
            ):
                for column, index, inside in zip(
                    range(columns[0], columns[1] + 1), indices, stored, strict=True
                ):
                    assert lanes.checked(row, column) == (index, inside, index), case
                    if whole:
                        assert lanes.unchecked(row, column) == (index, 2 * index), case
    # Windows inside their buffers, partly outside them and wholly outside.
    assert all(seen[kind] > 100 for kind in ((True, True), (False, True)))
    assert seen[False, False] > 100 and not seen[True, False]


# 3 cases: the integers of a source's rows and columns, as above.
@pytest.mark.parametrize(
    ("dtypes", "widths"),
    [
        ((torch.int32, torch.int32), (32, 32)),
        ((torch.int32, torch.int64), (32, 64)),
        ((torch.int64, torch.int64), (64, 64)),
    ],
    ids=["rows32-columns32", "rows32-columns64", "rows64-columns64"],
)
def test_row_beyond_32_bits_is_addressed_as_the_sources_sums_wrap_it(
    dtypes: tuple[torch.dtype, torch.dtype], widths: tuple[int, int]
) -> None:
    """A lane's number for a row is the 64-bit sum of the group's first row
    and the lane's row in its group.  Where the source adds the two in 32
    bits, a sum beyond 2**31 wraps: the source's row is then the lane's less
    2**32, and the index that sums of 32 bits make of either is one number.
    The lanes store such a row exactly where the source's index of it lies
    inside the buffer, as they store any other.  Where the source's rows are
    64-bit integers no sum wraps, and the row is the source's own number.

    Rows of eight elements in a buffer of eight rows, for a group of four
    rows whose last two pass 2**31 and for one that starts 2**40 rows on, at
    three positions: the buffer's start, and the two that put the group's
    first row and its third at the buffer's start in sums of 64 bits."""
    pitch, extent = 8, 8
    elements = extent * pitch
    stored: collections.Counter[bool] = collections.Counter()
    for first in (2**31 - 2, 2**40 + 2):
        rows = (first, first + 4)
        lanes = _HostLanes((16, 8), pitch, rows, (0, pitch - 1), elements, widths)
        # The source's rows, in the integers of its row indices: the start
        # as they read it, and a sum that wraps where theirs does.
        start = torch.tensor(first, dtype=torch.int64).to(dtypes[0])
        row = start + torch.arange(4, dtype=dtypes[0])
        column = torch.arange(pitch, dtype=dtypes[1])
        for field in (0, -16 * first, -16 * (first + 2)):
            lanes.read(field)
            base = (torch.tensor([field], dtype=torch.int64)[0] // 16) * 8
            flat = base + row[:, None] * pitch + column
            assert (_BITS[(base + row[:, None] * pitch).dtype], _BITS[flat.dtype]) == (
                widths
            )
            for local in range(4):
                for position in (0, 5, pitch - 1):
                    source = int(flat[local, position])
                    case = (first, field, local, position)
                    assert lanes.checked(first + local, position) == (
                        source,
                        0 <= source < elements,
                        source,
                    ), case
                    stored[0 <= source < elements] += 1
    # Rows of each group lie in the buffer at the positions that mean them.
    assert stored[True] >= 12 and stored[False] >= 12


# 8 cases, one per rule of the window: the position's form, with a divisor and
# a unit that count forward, and its field's type (the lanes compute the
# position in the 64 bits of its field), its place per buffer, the buffer's
# size, a buffer whose elements are not consecutive (the lanes address rows
# from the position alone), and a field that lies in the buffer the kernel
# stores into (the lanes read the field for every tile of the worklist,
# between the stores of the others).
@pytest.mark.parametrize(
    ("kernel_name", "form", "elements", "reason"),
    [
        (
            "gated_saved_window",
            "unscaled",
            4 * 1024 * 512,
            "E-STORE: the destination must be a rank-2 float16 or bfloat16 tensor",
        ),
        (
            "gated_saved_window",
            "negative_divisor",
            4 * 1024 * 512,
            "E-STORE: the destination must be a rank-2 float16 or bfloat16 tensor",
        ),
        (
            "gated_saved_window",
            "no_unit",
            4 * 1024 * 512,
            "E-STORE: the destination must be a rank-2 float16 or bfloat16 tensor",
        ),
        (
            "gated_saved_window",
            "narrow_field",
            4 * 1024 * 512,
            "E-STORE: the destination must be a rank-2 float16 or bfloat16 tensor",
        ),
        (
            "gated_saved_window",
            "elsewhere",
            4 * 1024 * 512,
            "E-ALIAS: two stores of the program write windows of one buffer",
        ),
        (
            "gated_saved_window",
            "idiom",
            1024 * 512 - 1,
            "E-STORE: the buffer of a window does not hold 512 elements",
        ),
        (
            "gated_saved_window",
            "apart",
            4 * 1024 * 512,
            "E-STORE: the buffer of a window does not hold its elements one after",
        ),
        (
            "gated_saved_window",
            "written_field",
            4 * 1024 * 512,
            "E-ALIAS: the field of a window's position is not proved disjoint",
        ),
    ],
)
def test_departures_from_the_window_idiom_are_declined(
    kernel_name: str, form: str, elements: int, reason: str
) -> None:
    spec = _window(kernel_name, form, elements).config_spec
    assert not spec.tcgen05.grouped_worklist_program
    assert reason in str(spec.tcgen05.epilogue_decline)
    assert _window(kernel_name).config_spec.tcgen05.grouped_worklist_program


def test_a_unit_of_more_elements_than_its_divisor_is_a_window() -> None:
    """``(field // 4) * 8`` counts eight elements for four of the field, so
    its product leaves 64 bits for a field a divisor short of their end, and
    the source's wraps to a place in the buffer.  The lanes compute the same
    product in the same 64 bits (``test_lanes_address_a_window_as_the_source_
    does`` runs it): the kernel is the idiom's worklist with that unit."""
    require_cute_codegen()
    bound = _window("gated_saved_window", "wide_unit")
    assert bound.config_spec.tcgen05.grouped_worklist_program
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)
    inside, _checked = _walks(
        code, _POSITION.replace("cutlass.Int64(16)", "cutlass.Int64(4)"), _STORED
    )
    assert inside.count("buffer.iterator") == 4


# 2 cases: the saved product stored ahead of the gate, and alone, in one
# orientation each (the store's place in the program, not the lanes' layout).
@pytest.mark.parametrize(
    ("form", "orientation"), [("window_first", "mn"), ("window_only", "nm")]
)
def test_first_store_of_a_program_may_be_a_window(form: str, orientation: str) -> None:
    """The stores of a program are judged one by one, the first as any
    other: with the saved product stored ahead of the gate, or alone, the
    kernel is the worklist whose lanes store the window, as it is with the
    gate first."""
    require_cute_codegen()
    bound = _window("gated_saved_window", form)
    assert bound.config_spec.tcgen05.grouped_worklist_program
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(wp.worklist_config(orientation), output_origin_lines=False)
    assert wp.WORKLIST_PROGRAM in code and "tcgen05_tma_store_atom" not in code
    inside, checked = _walks(code, inside=_STORED)
    stores = [line for line in inside.splitlines() if "tcgen05_program_rD" in line]
    mine = [line for line in stores if "buffer.iterator" in line]
    assert len(mine) == (4 if orientation == "mn" else 32)
    assert all(_WINDOW_ROW in line for line in mine)
    gate = [line for line in stores if "out.iterator" in line]
    assert len(gate) == (0 if form == "window_only" else len(mine) // 2)
    assert len(_checked_accesses(checked, ".store(tcgen05_program_rD")) == 32


def _worklist_orientations(bound: BoundKernel[object]) -> set[object]:
    """The orientations of the worklists a binding's search starts from."""
    return {
        seed.get("tcgen05_grouped_worklist_orientation", "nm")
        for seed in bound.config_spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_mode")
    }


def test_store_into_a_window_needs_an_operand_that_holds_the_fetch_window() -> None:
    """The rows behind the packed operand are a worklist's in either
    orientation, and its row map gives their zeros only where the operand
    holds the device's fetch window.  A program that stores into a window is
    therefore a worklist in both orientations, as a program without one is,
    and on an operand smaller than the window the kernel is no worklist."""
    stored = _window("gated_saved_window")
    assert _worklist_orientations(stored) == {"nm", "mn"}
    assert _worklist_orientations(_training("gated_saved")) == {"nm", "mn"}

    # 256 rows of 128 elements of two bytes: half the fetch window.
    args = _window_args(rows=256)
    a, weight, offsets, out = args[:4]
    assert a.numel() * a.element_size() == 2**16
    with cute_epilogue.gb300_render_target():
        small = wp.gated_saved_window._bind_isolated(args)
        gated = wp.gated._bind_isolated((a, weight, offsets, out, "swiglu"))
    state = small.config_spec.tcgen05
    assert not state.grouped_worklist_program
    decline = state.epilogue_decline
    assert decline is not None and decline.code == "E-STORE"
    assert "smaller than the device's fetch window" in decline.message
    assert not _worklist_orientations(small)
    # (The same operand is a worklist's whose program stores no window.)
    assert gated.config_spec.tcgen05.grouped_worklist_program


def test_test_of_a_window_is_bounded_by_the_columns_its_stores_write() -> None:
    """``band``: rows of 528 elements of which the two stores write columns
    8 to 519 between them, in a buffer of exactly the worklist's rows.  A
    tile's window lies inside the buffer where the elements the two reach
    do: eight elements ahead of the buffer's first row is such a place, and
    so is one that leaves the eight elements a row has behind the last
    column written past the buffer's end.  (The two stores of the idiom
    write a half of a row each and every column between them: their test
    counts whole rows, ``_INSIDE``.)"""
    require_cute_codegen()
    elements = 1024 * 528
    bound = _window("gated_saved_window", "band", elements)
    assert bound.config_spec.tcgen05.grouped_worklist_program
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)
    group = "tcgen05_grouped_global_m_start"
    _walks(
        code,
        inside=(
            "if (tcgen05_program_position >= cutlass.Int64(0) - "
            f"(cutlass.Int64({group}) * cutlass.Int64(528) + cutlass.Int64(8)) and "
            f"tcgen05_program_position <= cutlass.Int64({elements - 1 - 519}) - "
            f"(cutlass.Int64(cutlass.Int64({group}) + "
            "cutlass.Int64(tcgen05_grouped_problem_m)) - "
            f"cutlass.Int64(1)) * cutlass.Int64(528)) and ({_GROUP_INSIDE}):"
        ),
    )
    # The same statements on host integers, for a group of every row: bytes
    # 16 and -16 are the two places, and a unit further either way is not.
    band = _HostLanes((16, 8), 528, (0, 1024), (8, 519), elements, (32, 32))
    assert [band.read(field) for field in (-32, -16, 0, 16, 32)] == [
        False,
        True,
        True,
        True,
        False,
    ]
    whole = _HostLanes((16, 8), 528, (0, 1024), (0, 527), elements, (32, 32))
    assert [whole.read(field) for field in (-16, 0, 16)] == [False, True, False]


def test_names_of_a_window_are_the_kernels_to_give() -> None:
    """The lanes name the position of a window, the index of an element
    they check, and the subtile and the round of each walk's loop.  A kernel
    whose own tensors have those names keeps them: the lanes' names are
    allocated among the kernel's."""
    require_cute_codegen()
    a, weight, offsets, _out = wp.operands(n=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    field = torch.empty([2], dtype=torch.int64)
    with cute_epilogue.gb300_render_target():
        bound = wp.saved_window_named._bind_isolated(
            (a, weight, offsets, buffer, field)
        )
        assert bound.config_spec.tcgen05.grouped_worklist_program
        code = bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)
        grouped = bound.to_code(
            wp.worklist_config("mn", tcgen05_epi_warp_groups=2),
            output_origin_lines=False,
        )
    # The offsets are ``tcgen05_program_subtile`` and the weights
    # ``tcgen05_program_round``: no walk loops over either name or assigns
    # it, and each of the two walks has a subtile and a round of its own.
    whole = "in cutlass.range(tcgen05_subtile_count, unroll_full=True):"
    looped = "in cutlass.range(tcgen05_subtile_count, unroll=1):"
    owned, group = "tcgen05_program_subtile", "+ tcgen05_epi_group"
    for source, walks in (
        (
            code,
            [
                f"for tcgen05_program_subtile_1 {whole}",
                f"for tcgen05_program_subtile_2 {looped}",
            ],
        ),
        (
            grouped,
            [
                "for tcgen05_program_round_1 in cutlass.range_constexpr(4):",
                f"{owned}_1 = cutlass.Int32(2 * tcgen05_program_round_1) {group}",
                "for tcgen05_program_round_2 in cutlass.range(4, unroll=1):",
                f"{owned}_2 = cutlass.Int32(2) * tcgen05_program_round_2 {group}",
            ],
        ),
    ):
        assert [
            line.strip()
            for line in source.splitlines()
            if re.match(
                r"\s*(for )?tcgen05_program_(subtile|round)(_\d+)? (in|=) ", line
            )
        ] == walks
    lines = [line.strip() for line in code.splitlines()]
    # The buffer is ``tcgen05_program_position`` and the field
    # ``tcgen05_program_index``: neither is assigned.
    for name in ("tcgen05_program_position", "tcgen05_program_index"):
        assert not any(line.startswith(f"{name} = ") for line in lines)
    (position,) = [
        line for line in lines if line.startswith("tcgen05_program_position_1 = ")
    ]
    assert position == _POSITION.replace(
        "tcgen05_program_position = ", "tcgen05_program_position_1 = "
    ).replace("field.", "tcgen05_program_index.")
    indices = [line for line in lines if line.startswith("tcgen05_program_index_1 = ")]
    assert len(indices) == 32
    assert all(
        "(tcgen05_program_position_1 + cutlass.Int64(" in line for line in indices
    )
    stores = [line for line in lines if ".store(tcgen05_program_rD" in line]
    assert len(stores) == 32
    assert all(
        line.startswith("(tcgen05_program_position.iterator + tcgen05_program_index_1)")
        for line in stores
    )


def _lowered_kernel(
    kernel_name: str, **symbolic: tuple[int, ...]
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``plain``, ``gated_saved`` or ``gated_saved_window`` and its
    arguments, as ``lower_helion_kernel`` binds one for a graph of literal
    sizes that keeps some strides symbolic (``symbolic``: the dimensions, by
    tensor): a kernel without static shapes (one with them is not lowered
    into such a graph), every size marked static, and each of those strides
    at the placeholder's 1, the others as they are."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    kernel = getattr(wp, kernel_name)
    if kernel_name == "plain":
        tensors: tuple[torch.Tensor, ...] = wp.operands(n=512)
        forms: tuple[str, ...] = ()
    elif kernel_name == "gated_saved":
        saved = torch.empty((a.shape[0], 512), dtype=a.dtype)
        tensors = (a, weight, offsets, out, saved)
        forms = ("swiglu",)
    else:
        buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
        field = torch.empty([2], dtype=torch.int64)
        tensors = (a, weight, offsets, out, buffer, field)
        forms = ("swiglu", "idiom")
    placed: list[torch.Tensor] = []
    for name, tensor in zip(kernel.signature.parameters, tensors, strict=False):
        if name in symbolic:
            strides = [
                1 if dim in symbolic[name] else stride
                for dim, stride in enumerate(tensor.stride())
            ]
            storage = 1 + sum(
                (size - 1) * stride
                for size, stride in zip(tensor.shape, strides, strict=True)
            )
            tensor = torch.empty([storage], dtype=tensor.dtype).as_strided(
                tuple(tensor.shape), strides
            )
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
        placed.append(tensor)
    settings = _SETTINGS | {"static_shapes": False}
    return helion.kernel(kernel.fn, **settings), (*placed, *forms)


def _lowered(
    kernel_name: str, **symbolic: tuple[int, ...]
) -> tuple[BoundKernel[object], tuple[object, ...]]:
    """The binding of ``_lowered_kernel``, with its arguments."""
    kernel, args = _lowered_kernel(kernel_name, **symbolic)
    with cute_epilogue.gb300_render_target():
        return kernel._bind_isolated(args), args


def _graph_render(
    bound: BoundKernel[object], config: helion.Config, *symbolic: str
) -> str:
    """The code of ``config`` for a graph that keeps strides of the tensors
    ``symbolic`` symbolic (none: a graph of literal sizes and strides)."""
    from helion._compiler._inductor.template_buffer import render_inductor_ast

    with cute_epilogue.gb300_render_target():
        return unparse(
            render_inductor_ast(
                bound,
                config,
                symbolic_input_layouts=bool(symbolic),
                symbolic_strides=[
                    LocalSource(name, is_input=True) for name in symbolic
                ],
            )
        )


# 4 cases, a bind each: the operand whose inner stride alone is symbolic (its
# placeholder is a contiguous tensor), the tensors of the program at symbolic
# strides, no symbolic stride at all, and the window's buffer and field.
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
@pytest.mark.parametrize(
    ("kernel_name", "symbolic"),
    [
        ("gated_saved", {"a": (1,)}),
        ("gated_saved", {"saved": (0, 1), "out": (0, 1)}),
        ("gated_saved", {}),
        ("gated_saved_window", {"buffer": (0,), "field": (0,)}),
    ],
    ids=["operand", "program-tensors", "literal", "window"],
)
def test_program_needs_a_kernel_with_static_shapes(
    kernel_name: str, symbolic: dict[str, tuple[int, ...]]
) -> None:
    """Inductor binds a kernel without static shapes from placeholders that
    give each stride its graph keeps symbolic the value 1, and runs the code
    at any such stride.  The bind reads the placeholder: an operand whose
    inner stride alone is symbolic is a contiguous tensor to it, a flat
    buffer's stride is its own.  A program planned from them is a worklist
    the binding takes as its default config and the graph's render has to
    refuse.

    A kernel without static shapes therefore has no program, whatever its
    graph keeps symbolic: it is what it was in that graph before its value
    was a program of a worklist.  Its default config and its seeds name no
    worklist, the lowering that default names refuses the kernel's split as
    it did, and a config that names the worklist is refused with the
    reason."""
    require_cute_codegen()
    bound, _args = _lowered(kernel_name, **symbolic)
    spec = bound.config_spec
    state = spec.tcgen05
    assert not state.grouped_worklist_program
    decline = state.epilogue_decline
    assert decline is not None and decline.code == "E-LIMIT"
    assert "needs a kernel with static shapes" in decline.message
    assert not any(
        seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
    )
    default = spec.default_config()
    assert not any(key.startswith("tcgen05") for key in default.config)
    with pytest.raises(exc.BackendUnsupported, match="consumed by split"):
        _graph_render(bound, default, *symbolic)
    with (
        cute_epilogue.gb300_render_target(),
        pytest.raises(exc.BackendUnsupported, match="consumed by split"),
    ):
        bound.to_code(default, output_origin_lines=False)
    with pytest.raises(exc.InvalidConfig, match="kernel with static shapes"):
        _graph_render(bound, wp.worklist_config("mn"), *symbolic)


@contextlib.contextmanager
def _raised_seed_heuristics() -> Generator[list[str], None, None]:
    """The compiler-seed heuristics that raise inside the block.  Helion
    logs such a heuristic at DEBUG and goes on without its seeds: the bind
    is left with fewer of them, or with none, and with no error."""
    raised: list[str] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.exc_info:
                raised.append(record.getMessage())

    logger = logging.getLogger("helion._compiler.autotuner_heuristics")
    keep, level = _Keep(), logger.level
    logger.addHandler(keep)
    logger.setLevel(logging.DEBUG)
    try:
        yield raised
    finally:
        logger.removeHandler(keep)
        logger.setLevel(level)


# 2 binds: the plain worklist, whose seeds the worklist heuristic gives, and
# a kernel whose value is a program where its shapes are static.
@pytest.mark.parametrize("kernel_name", ["plain", "gated_saved"])
def test_kernel_without_static_shapes_keeps_the_seeds_it_had(kernel_name: str) -> None:
    """A kernel without static shapes, bound as a graph of literal sizes
    binds it, has the seeds it had before a worklist could store a program,
    and no seed heuristic raises on such a bind (which would cost it seeds
    without an error): the plain worklist has its 20, every one a worklist,
    and the gate with its saved product, which has no program there, has
    seeds of the generic lowering alone."""
    require_cute_codegen()
    with _raised_seed_heuristics() as raised:
        bound, _args = _lowered(kernel_name)
    assert raised == []
    seeds = bound.config_spec.compiler_seed_configs
    worklists = [seed for seed in seeds if seed.get("tcgen05_grouped_mode")]
    if kernel_name == "plain":
        assert len(seeds) == len(worklists) == 20
    else:
        assert seeds and not worklists


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
def test_graph_of_a_kernel_with_static_shapes_keeps_the_program() -> None:
    """A kernel with static shapes is lowered only into a graph of literal
    sizes and strides, which are the binding's: the graph's code is the
    binding's own, packets included, and its plan keeps the strides of the
    tensors the lanes store into."""
    require_cute_codegen()
    static = _graph_render(_training("gated_saved"), wp.worklist_config("mn"))
    assert static.count("CopyR2GOp") == 6
    plans: list[dict[str, Any]] = wrapper_plans(static)
    (plan,) = [plan for plan in plans if "program_tensor_names" in plan]
    layouts = dict(
        zip(plan["program_tensor_names"], plan["program_tensor_layouts"], strict=True)
    )
    assert layouts == {
        "out": ("torch.bfloat16", (1024, 256), (256, 1)),
        "saved": ("torch.bfloat16", (1024, 512), (512, 1)),
    }
    assert plan["program_tensor_roles"] == ["store", "store"]
    assert _window("gated_saved_window").config_spec.tcgen05.grouped_worklist_program


def test_rows_of_a_window_take_packets_where_its_position_does() -> None:
    """The rows of a window start a packet when the position is in whole
    packets and the pitch is: then a lane's runs are stored in 16-byte
    packets at byte addresses from the position, else element by element."""
    row = _program((0,) * 32, tuple(range(32)), ((0, 0),), (1, 1))
    lane = _LaneStore(
        program=row,
        place=_Rows("buffer", "position", 640, 8),
        dtype="cutlass.BFloat16",
        element_bytes=2,
        values="values",
        column="column",
        align="align",
        row="row",
        source="source",
        first_row="first",
        rows="rows",
        index="cutlass.Int32",
        edge=False,
        whole_lanes=True,
    )
    flat = torch.empty([4 * 640], dtype=torch.bfloat16)
    assert lane.whole_packets(flat, 32)
    for place in (
        _Rows("buffer", "position", 640, 4),
        _Rows("buffer", "position", 636, 8),
    ):
        assert not dataclasses.replace(lane, place=place).whole_packets(flat, 32)
    element = (
        "position + cutlass.Int64(first + row + cutlass.Int32(0)) * "
        "cutlass.Int64(640) + cutlass.Int64(column + cutlass.Int32(3))"
    )
    assert lane.store(3, 1) == f"(buffer.iterator + ({element})).store(values[3])"
    assert (
        f"buffer.iterator.toint() + ({element.replace('Int32(3)', 'Int32(8)')}) * "
        "cutlass.Int64(2)" in lane.store(8, 8)
    )


def _line(code: str, text: str) -> int:
    """The position of the one line of ``code`` that holds ``text``."""
    (found,) = [index for index, line in enumerate(code.splitlines()) if text in line]
    return found


# 4 cases: two and three groups over the seven subtiles a CTA has of either
# orientation's tile (a ragged last round: one group, then two, without a
# subtile), and two and four over the four subtiles of 256 columns (whole
# rounds; four groups take one subtile each). A lane of the 256-column tile
# holds 64 columns of its row: four packets of outputs for two.
@pytest.mark.parametrize(
    ("orientation", "mma_n", "groups", "subtiles", "packets"),
    [
        ("mn", 0, 2, 7, 2),
        ("nm", 0, 3, 7, 2),
        ("mn", 256, 2, 4, 4),
        ("mn", 256, 4, 4, 4),
    ],
)
def test_warp_groups_share_the_subtiles_of_a_tile(
    orientation: str, mma_n: int, groups: int, subtiles: int, packets: int
) -> None:
    """``tcgen05_epi_warp_groups`` runs a program on ``groups`` times four
    epilogue warps: group ``g`` computes and stores the subtiles ``g``,
    ``g + groups``, ... from its own registers. The MMA, operand and scheduler
    warps follow the epilogue warps, and every count taken from them follows:
    the launch, the TMEM allocation barrier, the arrivals that free an
    accumulator stage and the consumers of the scheduler's tile."""
    code = _gated(orientation, "situ", mma_n=mma_n, groups=groups, form="unrolled")
    one = _gated(orientation, "situ", mma_n=mma_n, form="unrolled")
    warps = 4 * groups
    group = "cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, "
    # Warps ``w`` and ``w + 4`` hold the same lanes of the accumulator.
    lanes = "tcgen05_lane_idx + tcgen05_warp_idx % cutlass.Int32(4) * cutlass.Int32(32)"
    # The epilogue, MMA and operand warps read the scheduler's tile.
    consumers = f"cutlass.Int32({32 * (warps + 2)})"
    for text in (
        f"tcgen05_epi_active = tcgen05_warp_idx < cutlass.Int32({warps})",
        f"tcgen05_exec_active = tcgen05_warp_idx == cutlass.Int32({warps})",
        f"tcgen05_tma_warp = tcgen05_warp_idx == cutlass.Int32({warps + 1})",
        # (the scheduler's role)
        f"cute.arch.warp_idx()) == cutlass.Int32({warps + 2}):",
        "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)",
        f"tcgen05_epi_tidx = {lanes} if",
        f"NamedBarrier(barrier_id=1, num_threads={32 * (warps + 1)})",
        f"tcgen05_acc_pipeline_consumer_group = {group}cutlass.Int32({2 * warps}))",
        f"tcgen05_sched_pipeline_consumer_group = {group}{consumers})",
        # The role warps round up to whole groups of four.
        f"block=(32, {4 * (groups + 1)}, 1)",
        "_helion_cute_min_blocks_per_mp = 1",
    ):
        assert text in code, text
    assert "block=(32, 8, 1)" in one
    # No ``setmaxnreg`` split between the roles: the launch bound caps what
    # ptxas gives every thread instead.
    assert "setmaxregister" in one and "setmaxregister" not in code
    # The groups meet at no barrier: a lane stores what it computed.
    assert "tcgen05_epilog_sync_barrier" not in code
    assert code.count("NamedBarrier(") == one.count("NamedBarrier(")

    # Every epilogue warp waits for the tile's accumulator ahead of its own
    # subtiles and frees its share of the stage after the last TMEM load of
    # its own group, behind that load's fence.
    assert f"assert tcgen05_subtile_count == {subtiles}" in code
    ragged = subtiles % groups != 0
    wait = _line(code, "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)")
    loop = _line(
        code,
        f"for tcgen05_program_round in cutlass.range_constexpr({-(-subtiles // groups)}):",
    )
    owned = _line(
        code,
        f"tcgen05_program_subtile = cutlass.Int32({groups} * tcgen05_program_round) + "
        "tcgen05_epi_group",
    )
    load = _line(code, "tcgen05_tTR_tAcc[None, None, None, tcgen05_program_subtile]")
    last = _line(
        code,
        f"if tcgen05_program_subtile + cutlass.Int32({groups}) >= cutlass.Int32({subtiles}):",
    )
    assert wait + 1 == loop and loop + 1 == owned
    assert load == owned + 1 + ragged and last == load + 1
    assert (
        f"if tcgen05_program_subtile < cutlass.Int32({subtiles}):" in code
    ) == ragged
    lines = [line.strip() for line in code.splitlines()]
    assert lines[last + 1 : last + 4] == [
        "cute.arch.fence_view_async_tmem_load()",
        "with cute.arch.elect_one():",
        "tcgen05_acc_pipeline.consumer_release(tcgen05_acc_consumer_state)",
    ]
    assert code.count("tcgen05_acc_pipeline.consumer_release(") == 1

    # A subtile's program is the one group's: the same statements an output.
    def programs(source: str) -> list[list[str]]:
        """The statements of every chunk a lane runs on one subtile."""
        return [
            cute_epilogue.pointwise_statements(loop)
            for loop in _chunks(source, orientation, packets)
        ]

    assert programs(code) == programs(one)


def test_warp_groups_need_a_program_and_a_subtile_each() -> None:
    """The groups are legal where the worklist's lanes store a program of
    the accumulator and a CTA's part of the tile has a subtile for each of
    them. A worklist that stores through its output ring keeps one group
    (its warps meet at one ring and its barrier), and the search's samples
    are projected onto it."""
    program = _bound("gated", "situ", 512, 256).config_spec
    plain = _bound("plain").config_spec
    with cute_epilogue.gb300_render_target():
        # 256 rows by 192 columns: three subtiles a CTA.
        narrow = {"tcgen05_grouped_worklist_mma_n": 192}
        assert (
            program.normalized_config(
                wp.worklist_config("mn", tcgen05_epi_warp_groups=3, **narrow)
            ).config["tcgen05_epi_warp_groups"]
            == 3
        )
        with pytest.raises(
            exc.InvalidConfig,
            match="4 epilogue warp groups need a subtile each; a CTA of this "
            "worklist tile has 3",
        ):
            program.normalized_config(
                wp.worklist_config("mn", tcgen05_epi_warp_groups=4, **narrow)
            )
        for orientation in ORIENTATIONS:
            with pytest.raises(
                exc.InvalidConfig, match="store a program of the accumulator"
            ):
                plain.normalized_config(
                    wp.worklist_config(orientation, tcgen05_epi_warp_groups=2)
                )
        for spec, kept in ((plain, 1), (program, 2)):
            sample = wp.worklist_config("mn", tcgen05_epi_warp_groups=2)
            spec.normalize(sample, _fix_invalid=True)
            assert sample.config["tcgen05_epi_warp_groups"] == kept


def _mn_tile(seed: helion.Config) -> tuple[object, object]:
    """The physical tile of an M,N worklist seed: its rows and its columns."""
    return (
        seed.get("tcgen05_grouped_worklist_source_m_tile"),
        seed.get("tcgen05_grouped_worklist_mma_n"),
    )


# 4 cases: the gates on either side of the threshold. One library call an
# output (the ``exp`` of a sigmoid, clamped or not) keeps the seeds of one
# group; two (two ``tanh``, a ``tanh`` and a ``log1p``) add the twins.
@pytest.mark.parametrize(
    ("activation", "calls"),
    [("swiglu", 1), ("clamped", 1), ("situ", 2), ("tanh_log1p", 2)],
)
def test_expensive_program_seeds_two_warp_groups(activation: str, calls: int) -> None:
    """A program whose every output pays two math library calls or more
    keeps four epilogue warps busy for longer than its tile's matmul: the
    first seed of each M,N tile then has a twin on two epilogue warp groups,
    right behind the last of those first seeds, and the search samples the
    groups. A cheaper program keeps its seeds and its search space, and the
    default is the same seed either way, on one group."""
    spec = _bound("gated", activation, 512, 256).config_spec
    # (the twins that name a form of the subtile loop have their own test)
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_worklist_program_subtiles") is None
    ]
    grouped = [seed for seed in seeds if seed.get("tcgen05_epi_warp_groups", 1) != 1]
    field = spec._flat_fields().get("tcgen05_epi_warp_groups")
    cheap = _bound("gated", "swiglu", 512, 256).config_spec
    default = dict(spec.default_config().config)
    assert default.pop("tcgen05_epi_warp_groups", 1) == 1
    # (a searched form of the subtile loop is named too: by no name)
    assert default.pop(_SUBTILES, None) is None
    assert default == cheap.default_config().config
    if calls < 2:
        assert not grouped and field is None
        assert "tcgen05_epi_warp_groups" not in spec.default_config().config
        return
    mn = [
        index
        for index, seed in enumerate(seeds)
        if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        and seed.get("tcgen05_epi_warp_groups", 1) == 1
    ]
    leaders: dict[tuple[object, object], int] = {}
    for index in mn:
        leaders.setdefault(_mn_tile(seeds[index]), index)
    assert len(leaders) == len({_mn_tile(seeds[index]) for index in mn}) > 1
    first = max(leaders.values()) + 1
    assert seeds[first : first + len(leaders)] == grouped
    assert [
        {**seed.config, "tcgen05_epi_warp_groups": 2}
        for seed in (seeds[index] for index in leaders.values())
    ] == [seed.config for seed in grouped]
    # Without the twins the seeds are the cheaper program's.
    assert [seed for seed in seeds if seed not in grouped] == list(
        cheap.compiler_seed_configs
    )
    assert isinstance(field, EnumFragment)
    assert field.choices == (1, 2) and field.search_choices == (1, 2)


# What ``program_instructions`` estimates an output of ``gated`` to pay, by
# its activation.
_GATE_ESTIMATES = {"swiglu": 57, "clamped": 73, "situ": 100, "tanh_log1p": 54}
_UNROLLED = "for tcgen05_program_subtile in cutlass.range(tcgen05_subtile_count, unroll_full=True):"
_LOOPED = (
    "for tcgen05_program_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):"
)


def test_lanes_walk_their_subtiles_unrolled_or_in_a_loop() -> None:
    """``tcgen05_worklist_program_subtiles`` names the form of the lanes'
    subtile loop: the program once for every subtile (the loop unrolled in
    full), or once inside a loop that stays one. Nothing else of the kernel
    differs, and the unrolled form is the source of a config without the
    key wherever the rule keeps it."""
    unrolled = _gated("mn", "swiglu", form="unrolled")
    looped = _gated("mn", "swiglu", form="looped")
    assert unrolled.count(_UNROLLED) == 1 and _LOOPED not in unrolled
    assert looped.count(_LOOPED) == 1 and _UNROLLED not in looped
    assert looped.replace(_LOOPED, _UNROLLED) == unrolled
    # SwiGLU's gate over the seven subtiles of 224 columns is below the
    # threshold: a config that names no form renders what it rendered before.
    assert _gated("mn", "swiglu") == unrolled
    assert _gated("nm", "swiglu") == _gated("nm", "swiglu", form="unrolled")
    # SiTU's two ``tanh`` are above it, in either orientation.
    assert _gated("mn", "situ") == _gated("mn", "situ", form="looped")
    assert _gated("nm", "situ") == _gated("nm", "situ", form="looped")
    assert _gated("mn", "situ") != _gated("mn", "situ", form="unrolled")


# 3 cases: two groups over seven subtiles (a ragged last round), three over
# the N,M tile's seven, and two over the four subtiles of 256 columns.
@pytest.mark.parametrize(
    ("orientation", "mma_n", "groups", "subtiles"),
    [("mn", 0, 2, 7), ("nm", 0, 3, 7), ("mn", 256, 2, 4)],
)
def test_warp_groups_loop_over_their_rounds(
    orientation: str, mma_n: int, groups: int, subtiles: int
) -> None:
    """With several epilogue warp groups the looped form is one round's
    code inside a loop over the rounds, the subtile computed from the round
    and the warp's group; the unrolled form writes every round out. A round
    is the same statements in both."""
    looped = _gated(orientation, "situ", mma_n=mma_n, groups=groups, form="looped")
    unrolled = _gated(orientation, "situ", mma_n=mma_n, groups=groups, form="unrolled")
    rounds = -(-subtiles // groups)
    loop = _line(
        looped, f"for tcgen05_program_round in cutlass.range({rounds}, unroll=1):"
    )
    owned = _line(
        looped,
        f"tcgen05_program_subtile = cutlass.Int32({groups}) * tcgen05_program_round + "
        "tcgen05_epi_group",
    )
    wait = _line(
        looped, "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    )
    assert wait + 1 == loop and loop + 1 == owned
    assert (
        "range_constexpr" not in looped.split("tcgen05_acc_pipeline.consumer_wait")[1]
    )
    assert (
        f"for tcgen05_program_round in cutlass.range_constexpr({rounds}):" in unrolled
    )
    pad = " " * 20
    before = (
        f"for tcgen05_program_round in cutlass.range({rounds}, unroll=1):\n"
        f"{pad}tcgen05_program_subtile = cutlass.Int32({groups}) * tcgen05_program_round + "
    )
    after = (
        f"for tcgen05_program_round in cutlass.range_constexpr({rounds}):\n"
        f"{pad}tcgen05_program_subtile = cutlass.Int32({groups} * tcgen05_program_round) + "
    )
    assert looped.count(before) == 1
    assert looped.replace(before, after) == unrolled
    # Seven subtiles on two groups are four a round: SiTU's gate is then
    # below the threshold and a config without the key keeps the rounds
    # written out, as before the key existed.
    default = _gated(orientation, "situ", mma_n=mma_n, groups=groups)
    assert default == unrolled


def test_subtile_loop_is_named_where_lanes_store_a_program() -> None:
    """The key is legal where the worklist's lanes store a program of the
    accumulator; a worklist that stores through its output ring has no such
    loop, refuses a name and drops a search's sample of it."""
    program = _bound("gated", "situ", 512, 256).config_spec
    plain = _bound("plain").config_spec
    with cute_epilogue.gb300_render_target():
        for form in ("unrolled", "looped"):
            named = program.normalized_config(
                wp.worklist_config("mn", **{_SUBTILES: form})
            )
            assert named.config[_SUBTILES] == form
            with pytest.raises(
                exc.InvalidConfig, match="store a program of the accumulator"
            ):
                plain.normalized_config(wp.worklist_config("mn", **{_SUBTILES: form}))
        with pytest.raises(exc.InvalidConfig, match="must be one of"):
            program.normalized_config(wp.worklist_config("mn", **{_SUBTILES: "twice"}))
        sample = wp.worklist_config("mn", **{_SUBTILES: "looped"})
        plain.normalize(sample, _fix_invalid=True)
        assert _SUBTILES not in sample.config
        # The default leaves the form to the rule.
        assert program.default_config().config.get(_SUBTILES) is None


def _valued(graph: torch.fx.Graph, target: object, value: torch.Tensor, *args: object):
    node = graph.call_function(target, args)  # type: ignore[arg-type]
    node.meta["val"] = value
    return node


def test_estimate_charges_every_node_with_a_floating_point_value() -> None:
    """What ``program_instructions`` counts: a math library call and a
    division at their constants, and every other node with a floating-point
    value at the operator's, whether it emits an instruction (a multiply, a
    cast) or none of its own (a view, an element of a split, a literal).  A
    node with an integer value, the kernel's addressing, is not counted."""
    graph = torch.fx.Graph()
    ops = torch.ops.aten
    real, index = torch.empty(4, 4), torch.empty(4, dtype=torch.int64)
    x = _valued(graph, ops.reshape.default, real, graph.placeholder("x"), [4, 4])
    nodes = [
        x,
        _valued(graph, ops.exp.default, real, x),
        _valued(graph, ops.div.Tensor, real, x, x),
        _valued(graph, ops.mul.Tensor, real, x, x),
        _valued(graph, ops.scalar_tensor.default, torch.empty(()), 1.0),
        _valued(graph, ops.add.Tensor, index, x, 1),
    ]
    library, division, operator = 15, 12, 2
    assert planner.program_instructions(nodes) == library + division + 3 * operator
    assert planner.program_instructions(nodes[:1]) == operator
    assert planner.program_instructions(nodes[-1:]) == 0
    assert planner.program_library_calls(nodes) == 1


def test_gates_of_this_module_are_estimated_as_quoted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The estimates the comments of this module quote, of the programs the
    binding hands to ``program_instructions``."""
    estimates: list[int] = []
    estimate = planner.program_instructions

    def record(nodes: object) -> int:
        estimates.append(estimate(nodes))  # type: ignore[arg-type]
        return estimates[-1]

    monkeypatch.setattr(planner, "program_instructions", record)
    for activation, expected in _GATE_ESTIMATES.items():
        estimates.clear()
        with cute_epilogue.gb300_render_target():
            wp.gated._bind_isolated((*wp.operands(n=512, width=256), activation))
        assert set(estimates) == {expected}, activation


# 4 cases: the gates on either side of the estimate that seeds both forms.
# This module's gates (``cute_epilogue.gate``) are estimated at 57, 73 and 54
# instructions an output against SiTU's 100, with the threshold at 80.
@pytest.mark.parametrize(
    ("activation", "both"),
    [("swiglu", False), ("clamped", False), ("situ", True), ("tanh_log1p", False)],
)
def test_long_program_seeds_both_forms_of_the_subtile_loop(
    activation: str, both: bool
) -> None:
    """A program whose output is estimated above the seeding threshold has
    lanes near the size where the unrolled form stops paying: the first seed
    of each M,N tile then gets a twin that names the looped form, and its
    twin on two warp groups one for each form, behind the twins of the
    groups, and the search samples the forms. One group is no start in the
    unrolled form. A shorter program keeps its seeds."""
    spec = _bound("gated", activation, 512, 256).config_spec
    assert both == (_GATE_ESTIMATES[activation] >= 80)
    seeds = list(spec.compiler_seed_configs)
    named = [seed for seed in seeds if seed.get(_SUBTILES) is not None]
    field = spec._flat_fields().get(_SUBTILES)
    # The default leaves the form to the rule, with the key or without it.
    assert spec.default_config().config.get(_SUBTILES) is None
    if not both:
        assert not named and field is None
        assert _SUBTILES not in spec.default_config().config
        return
    rest = [seed for seed in seeds if seed.get(_SUBTILES) is None]
    leaders: dict[tuple[object, object], helion.Config] = {}
    for seed in rest:
        if (
            seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            and seed.get("tcgen05_epi_warp_groups", 1) == 1
        ):
            leaders.setdefault(_mn_tile(seed), seed)
    grouped = [seed for seed in rest if seed.get("tcgen05_epi_warp_groups", 1) != 1]
    assert [seed.config for seed in named] == [
        {**seed.config, _SUBTILES: form}
        for seed, forms in (
            *((seed, ("looped",)) for seed in leaders.values()),
            *((seed, ("looped", "unrolled")) for seed in grouped),
        )
        for form in forms
    ]
    assert all(
        seed.get("tcgen05_epi_warp_groups", 1) != 1
        for seed in named
        if seed[_SUBTILES] == "unrolled"
    )
    # The twins sit together, right behind the twins of the groups.
    first = seeds.index(named[0])
    assert seeds[first : first + len(named)] == named
    assert seeds[first - len(grouped) : first] == grouped
    assert isinstance(field, EnumFragment)
    assert field.choices == (None, "looped", "unrolled")
    assert field.search_choices == (None, "looped", "unrolled")


# What a worklist's program admits, against the facts of a bind that
# disqualify it.
#
# The planner admits four things: the program's worklist as a bind's default
# and among its seeds, in the N,M and in the M,N orientation, and on such a
# worklist two config keys, the name of the form of the lanes' subtile loop
# and epilogue warp groups.  Each rests on facts of the bind, and a bind
# without one of them gets neither the offer nor the kernel: its default and
# its seeds carry none of the four, and the explicit config of each is
# refused by name where it is normalized.  ``_ADMITTED`` holds the binds that
# have the facts, ``_DISQUALIFIED`` one bind for every fact that takes the
# program away.
_ADMISSIONS = ("N,M", "M,N", "subtile form", "warp groups")


def _admission(name: str) -> helion.Config:
    """The explicit config that carries the admission ``name``."""
    if name == "M,N":
        return wp.worklist_config("mn")
    if name == "subtile form":
        return wp.worklist_config("nm", **{_SUBTILES: "looped"})
    if name == "warp groups":
        return wp.worklist_config("nm", tcgen05_epi_warp_groups=2)
    return wp.worklist_config("nm")


def _carries(admission: str, values: Mapping[str, object]) -> bool:
    """Whether a default or a seed with ``values`` carries ``admission``."""
    if values.get("tcgen05_grouped_mode") != "worklist_nm":
        return False
    m_n = values.get("tcgen05_grouped_worklist_orientation", "nm") == "mn"
    return {
        "N,M": not m_n,
        "M,N": m_n,
        "subtile form": values.get(_SUBTILES) is not None,
        "warp groups": values.get("tcgen05_epi_warp_groups", 1) != 1,
    }[admission]


@contextlib.contextmanager
def _device_model(model: str) -> Generator[None, None, None]:
    """Bind and render on CPU for a device model: its capability, SM count,
    shared-memory capacity and hardware record, the planner's SM count and
    the reduction budget.  The tcgen05 budget is the one the planners derive
    from the capacity, as on the device: neither half sets one.  (The GB300
    half is ``cute_epilogue.gb300_render_target`` without that keyword; the
    B200 half is ``tcgen05_target`` with the two facts it leaves to the
    device.)"""
    if model == "gb300":
        with cpu_render_target(
            GB300,
            matmul_num_sm=152,
            mma_support=default_cute_mma_support(),
            fake_device_sm_count=152,
            reduction_smem_budget_bytes=232448,
        ):
            yield
    else:
        with (
            forbid_cuda_work(),
            tcgen05_target(),
            patch_target_facts(matmul_num_sm=148, reduction_smem_budget_bytes=232448),
            mock_cuda_unavailable(),
        ):
            yield


# What each model is: the capability and SM count a bound kernel records, the
# shared memory an A/B ring may take (derived from the capacity of 232448
# bytes on both), and the hardware record's name and arch.
_MODELS = {
    "gb300": ((10, 3), 152, 203776, ("NVIDIA GB300", "sm103")),
    "b200": ((10, 0), 148, 203776, ("NVIDIA B200", "sm100")),
}


@pytest.mark.parametrize("model", ["gb300", "b200"])
def test_each_half_of_the_tables_is_one_device_model(model: str) -> None:
    """The two halves of the tables below bind for two device models: the
    bound kernel records the model's capability and SM count, and the facts
    the planner reads are that model's at the bind and after a render."""
    require_cute_codegen()
    capability, sms, ab_budget, hardware = _MODELS[model]
    kernel, args = _gate_bind()
    device = torch.device("cuda:0")
    with _device_model(model):
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        assert (spec.target_device_capability, spec.num_sm) == (capability, sms)
        code = bound.to_code(spec.default_config(), output_origin_lines=False)
        assert wp.WORKLIST_PROGRAM in code
        assert search_plan._cuda_num_sms_or_zero(device) == sms
        assert target_facts.per_cta_smem_capacity_bytes(device) == 232448
        assert target_facts.per_cta_smem_budget_bytes(device) == ab_budget
        assert thread_budget.shared_memory_budget_bytes() == 232448
        # (read through the module, where the targets install the record)
        record = _hardware.get_hardware_info()
        assert (record.hardware_name, record.compute_capability) == hardware


def _gate_bind(
    *operands: torch.Tensor, activation: str = "swiglu", **settings: object
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``gated`` and its arguments: at 512 product columns, or on
    ``operands``; under ``settings``, a kernel of its own."""
    kernel = helion.kernel(wp.gated.fn, **settings) if settings else wp.gated
    return kernel, (*(operands or wp.operands(n=512, width=256)), activation)


def _beside_bind(kind: str) -> tuple[helion.Kernel, tuple[object, ...]]:
    vectors = [torch.empty([512], dtype=torch.int32) for _ in range(2)]
    return wp.gated_beside, (*wp.operands(n=512, width=256), *vectors, kind)


def _narrow_layout_bind() -> tuple[helion.Kernel, tuple[object, ...]]:
    """64-bit row indices over offsets of 32-bit integers."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    return _gate_bind(
        a,
        weight,
        offsets.to(torch.int32),
        out,
        **{**_SETTINGS, "index_dtype": torch.int64},
    )


def _destination_bind(
    dtype: torch.dtype, rows: int
) -> tuple[helion.Kernel, tuple[object, ...]]:
    a, weight, offsets, _out = wp.operands(n=512, width=256)
    return _gate_bind(a, weight, offsets, torch.empty((rows, 256), dtype=dtype))


def _written_layout_bind() -> tuple[helion.Kernel, tuple[object, ...]]:
    """The gate with offsets that are the first 40 bytes of its output."""
    a, weight, _offsets, out = wp.operands(n=512, width=256)
    return _gate_bind(a, weight, out.reshape(-1)[:20].view(torch.int64), out)


def _written_layout_window_bind(
    form: str,
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``window_layouts`` with a layout of ``form`` that is the last bytes
    of the buffer it stores into."""
    a, weight, _offsets, _out = wp.operands(n=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    entries = 4 if form == "split_sizes" else 5
    layout = buffer[-4 * entries :].view(torch.int64)
    field = torch.empty([2], dtype=torch.int64)
    return wp.window_layouts, (a, weight, layout, buffer, field, form)


def _operand_destination_bind(
    operand: str,
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """The gate into an output in the memory of an operand: the weights'
    own elements (``weight.reshape(-1)[:out.numel()]``: at this module's
    sizes the output has as many elements as all the weights), or the
    elements behind the packed rows in one allocation with them, which share
    no byte with the rows."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    if operand == "weight":
        out = weight.reshape(-1)[: out.numel()].view(out.shape)
    else:
        backing = torch.empty([a.numel() + out.numel()], dtype=a.dtype)
        a = backing[: a.numel()].view(a.shape)
        out = backing[a.numel() :].view(out.shape)
    return _gate_bind(a, weight, offsets, out)


def _wide_destination_bind(
    columns: int = 2**31,
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """The gate into a destination of ``columns`` columns: ``2**31``, one
    more than the 32-bit integers the lanes compute a column in can count.
    No host holds such a tensor (4 TiB at its 1,024 rows): this one is a
    column of the gate's output, expanded, which a bind takes as it takes
    any tensor.  Its kernel has the 64-bit indices that a tensor of so many
    elements needs."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    wide = out[:, :1].expand(out.shape[0], columns)
    return _gate_bind(
        a, weight, offsets, wide, **{**_SETTINGS, "index_dtype": torch.int64}
    )


def _departing_bind(
    form: str, width: int = 256
) -> tuple[helion.Kernel, tuple[object, ...]]:
    return wp.departing, (*wp.operands(n=512, width=width), form)


def _pairs_in_weights_bind(
    fresh: bool = False,
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``near_pairs`` over 256 packed rows and transposed weights
    [4, 128, 128] (stored along N), into group 0's stored matrix,
    ``weight[0].T.reshape(256, 64)``, or into a ``fresh`` output of that
    shape.  The source reads its one 256-row tile's weights ahead of its
    stores; an M,N worklist of 128-row tiles would store the first while the
    second still contracts those weights."""
    a = torch.empty([256, 128], dtype=torch.bfloat16)
    weight = torch.empty([4, 128, 128], dtype=torch.bfloat16).transpose(1, 2)
    offsets = torch.empty([5], dtype=torch.int64)
    out = torch.empty([256, 64], dtype=torch.bfloat16)
    if not fresh:
        out = weight[0].T.reshape(256, 64)
        assert out.data_ptr() == weight.data_ptr()
    return wp.near_pairs, (a, weight, offsets, out)


def _padded_pairs_bind(weights: str) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``near_pairs_padded`` over 896 product columns, four tiles of the 224
    columns its program repeats in, on ``stored`` weights or on weights
    stored ``along_n``."""
    a, weight, *rest = wp.operands(n=896, width=480)
    if weights == "along_n":
        weight = weight.transpose(1, 2).contiguous().transpose(1, 2)
    return wp.near_pairs_padded, (a, weight, *rest)


def _selected_bind(other: str = "") -> tuple[helion.Kernel, tuple[object, ...]]:
    """``gated_selected`` on two outputs of one layout, or with the second
    one's columns ``apart`` or its rows ``padded``."""
    a, weight, offsets, out = wp.operands(n=512, width=256)
    second = torch.empty_like(out)
    if other == "apart":
        second = torch.empty((1024, 512), dtype=out.dtype)[:, ::2]
    if other == "padded":
        second = torch.empty((1024, 264), dtype=out.dtype)[:, :256]
    return wp.gated_selected, (a, weight, offsets, out, second, True)


def _selected_window_bind(
    other: str = "",
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """``window_selected`` on two buffers and two fields of one layout each,
    or with the second ``buffer`` or ``field`` every other element of its
    storage."""
    a, weight, offsets, _out = wp.operands(n=512, width=256)
    buffers = [torch.empty([2 * 1024 * 256], dtype=a.dtype) for _ in range(2)]
    fields = [torch.empty([2], dtype=torch.int64) for _ in range(2)]
    if other == "buffer":
        buffers[1] = torch.empty([4 * 1024 * 256], dtype=a.dtype)[::2]
    if other == "field":
        fields[1] = torch.empty([4], dtype=torch.int64)[::2]
    return wp.window_selected, (a, weight, offsets, *buffers, *fields, True)


# The refusals of a bind's default config, which names no worklist: what the
# kernel does without the planner.
def _shared_weight_operands(*, transposed: bool) -> tuple[torch.Tensor, ...]:
    """(a [1024, 128], one weight [128, 512] for every group, offsets [5],
    out [1024, 256]): the weight stored as [K, N], or the transposed view
    of a stored [N, K]."""
    bf16 = torch.bfloat16
    weight = (
        torch.empty([512, 128], dtype=bf16).T
        if transposed
        else torch.empty([128, 512], dtype=bf16)
    )
    return (
        torch.empty([1024, 128], dtype=bf16),
        weight,
        torch.empty([5], dtype=torch.int64),
        torch.empty([1024, 256], dtype=bf16),
    )


_SPLIT = "consumed by split"
_COMPRESSED_SPLIT = "compressed tile split"
_ASSERT = "requires a supported complete fragment root"
_NOT_A_CANDIDATE = "is only supported for tcgen05-enabled CuTe matmul kernels"
_BESIDE = "E-REGION: the kernel has an effect of its own beside the contraction's store"
_TILES = (
    "E-LIMIT: a worklist's program is planned for a bind the worklist's "
    "heuristic seeds: whole tiles of 256 rows, 128 columns and 64 of K"
)
_COMPACT = (
    "E-LIMIT: a worklist's program is planned for a bind the worklist's "
    "heuristic seeds: A and the weights of one 16-bit float type, each compact"
)
_STATIC = "E-LIMIT: a worklist's program needs a kernel with static shapes"
_BEGINS = "is not built from tile begins, block sizes and constants"
_IDIOM = (
    "E-STORE: the destination must be a rank-2 float16 or bfloat16 tensor or "
    "rows of a flat one"
)
_SELECTED = (
    "E-STORE: a tensor the lanes of the program address has strides that a "
    "launch chooses"
)
_IN_OPERAND = (
    "E-ALIAS: a destination of the program is not proved disjoint from the "
    "contraction's "
)
# bind -> (its kernel and arguments, the fact every admission's refusal
# names, the refusal of its default config or None where the default
# compiles).  The fact is the planner's decline, which the bind records;
# a kernel without static shapes is no candidate before the planner is asked.
_DISQUALIFIED: dict[
    str,
    tuple[Callable[[], tuple[helion.Kernel, tuple[object, ...]]], str, str | None],
] = {
    # A kernel another lowering compiles keeps that lowering.
    "no split": (
        lambda: (wp.pointwise, wp.operands()),
        "requires hl.split of a view",
        None,
    ),
    # A statement with an effect beside the gate, one of each kind.
    "a store beside": (lambda: _beside_bind("store"), _BESIDE, _SPLIT),
    "a print beside": (lambda: _beside_bind("print"), _BESIDE, _SPLIT),
    "a prefetch beside": (lambda: _beside_bind("prefetch"), _BESIDE, _SPLIT),
    "an atomic beside": (lambda: _beside_bind("atomic"), _BESIDE, _SPLIT),
    "an instruction beside": (lambda: _beside_bind("assembly"), _BESIDE, _SPLIT),
    "an assertion beside": (lambda: _beside_bind("assert"), _BESIDE, _ASSERT),
    # A bind the worklist's heuristic does not seed.
    "rows that are not whole tiles": (
        lambda: _gate_bind(*_bind_operands("rows")),
        _TILES,
        _COMPRESSED_SPLIT,
    ),
    "no 128-column tile": (
        lambda: _gate_bind(*_bind_operands("columns")),
        _TILES,
        _COMPRESSED_SPLIT,
    ),
    "K that is not whole tiles": (
        lambda: _gate_bind(*_bind_operands("reduction")),
        _TILES,
        _COMPRESSED_SPLIT,
    ),
    "rows of A apart": (
        lambda: _gate_bind(*_bind_operands("row_stride")),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    "A off a 16-byte base": (
        lambda: _gate_bind(*_bind_operands("base")),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    "rows of the weights apart": (
        lambda: _gate_bind(*_bind_operands("weight_stride")),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    "weights off a 16-byte base": (
        lambda: _gate_bind(*_bind_operands("weight_base")),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    # The kernel's row indices and its shapes.
    "64-bit row indices over a 32-bit layout": (
        _narrow_layout_bind,
        "E-LIMIT: a worklist's program is planned for a kernel whose row indices",
        _COMPRESSED_SPLIT,
    ),
    "dynamic shapes": (
        lambda: _gate_bind(backend="cute", static_shapes=False, fast_math=False),
        _NOT_A_CANDIDATE,
        _SPLIT,
    ),
    "a graph's bind, an operand's stride symbolic": (
        lambda: _lowered_kernel("gated_saved", a=(1,)),
        _STATIC,
        _SPLIT,
    ),
    "a graph's bind, the stored tensors' strides symbolic": (
        lambda: _lowered_kernel("gated_saved", saved=(0, 1), out=(0, 1)),
        _STATIC,
        _SPLIT,
    ),
    "a graph's bind of literal strides": (
        lambda: _lowered_kernel("gated_saved"),
        _STATIC,
        _SPLIT,
    ),
    "a graph's bind, a window's buffer and field symbolic": (
        lambda: _lowered_kernel("gated_saved_window", buffer=(0,), field=(0,)),
        _STATIC,
        _SPLIT,
    ),
    # A value the lanes do not compute.
    "an instruction not declared pure": (
        lambda: _gate_bind(activation="quartered_undeclared"),
        "E-NODE: inline_asm_elementwise is not an epilogue operator",
        _SPLIT,
    ),
    "operands 64 columns apart": (
        lambda: (wp.far_pairs, wp.operands(n=512, width=256)),
        "reads accumulator elements that two lanes hold",
        _COMPRESSED_SPLIT,
    ),
    # Operands four columns apart are an M,N lane's alone, and this
    # destination's padding leaves that lane the one column tile of 224
    # columns: no whole swizzle unit of 2-byte weights stored along N,
    # which are seeded the M,N worklist on such units alone.  No seed of
    # the bind would render the program.
    "operands only an M,N lane of 224 columns holds, weights stored along N": (
        lambda: _padded_pairs_bind("along_n"),
        "which has no seed on a column tile that is no whole 128-byte swizzle unit",
        _COMPRESSED_SPLIT,
    ),
    # The heuristic prices its M,N seeds against a CTA's shared memory, and
    # the layout of 12,288 groups leaves no M,N tile two operand stages: no
    # tile of the program gets a seed
    # (``test_program_only_an_mn_lane_holds_needs_a_seeded_mn_tile``).
    "operands only an M,N lane holds, the layout of 12,288 groups": (
        lambda: (wp.near_pairs, wp.operands(experts=12288, width=256)),
        "which has no seed where two operand stages of a tile and the layout of",
        _COMPRESSED_SPLIT,
    ),
    # The N,M seeds are priced as well, the device tiles of one operand stage
    # last: at 12,288 groups the gate, which lanes of both orientations hold,
    # has no seed of any tile
    # (``test_planner_and_nm_seeds_turn_at_the_same_group_count``).
    "operands every lane holds, the layout of 12,288 groups": (
        lambda: (wp.gated, (*wp.operands(experts=12288, width=256), "swiglu")),
        (
            "in tiles without a seed: the N,M orientation has no seed where one "
            "operand stage of a tile and the layout of"
        ),
        _COMPRESSED_SPLIT,
    ),
    # The heuristic adds its M,N seeds for a bind whose tensors are all proven
    # to lie within the reach of its row indices, and 1,024 rows that are
    # 2**22 elements apart are not: no tile of the program gets a seed.
    "operands only an M,N lane holds, the output's rows past the index type": (
        lambda: (
            wp.near_pairs,
            (
                *wp.operands(width=256)[:3],
                apart(torch.empty([1024, 256], dtype=torch.bfloat16), 1 << 22, 2),
            ),
        ),
        "which has no seed where a tensor of the kernel is not proven to lie",
        _COMPRESSED_SPLIT,
    ),
    # ... and its device tiles are priced there as at any bind: where none
    # has a stage left, a program that an N,M lane holds has no seed either
    # (``test_program_past_the_reach_is_asked_the_nm_seeds_condition``).
    "operands every lane holds, the output's rows past the index type, 9,493 groups": (
        lambda: (
            wp.gated,
            (
                *wp.operands(experts=9493, width=256)[:3],
                apart(torch.empty([1024, 256], dtype=torch.bfloat16), 1 << 22, 2),
                "swiglu",
            ),
        ),
        (
            "in tiles without a seed: the N,M orientation has no seed where one "
            "operand stage of a tile and the layout of"
        ),
        _COMPRESSED_SPLIT,
    ),
    # A program that stores into rows of a flat buffer keeps a table of the
    # groups' first rows beside the stages, and is priced with it: no seed
    # from fewer groups on
    # (``test_window_only_an_mn_lane_holds_is_priced_beside_its_table``).
    "operands only an M,N lane holds, in rows of a flat buffer, 8,192 groups": (
        lambda: (wp.near_pairs_window, _window_pairs_operands(8192)),
        "which has no seed where two operand stages of a tile and the layout of",
        _COMPRESSED_SPLIT,
    ),
    # ... and so is a program that lanes of both orientations hold: its N,M
    # seeds are priced beside the table too, and the last goes at 7,370.
    "operands every lane holds, in rows of a flat buffer, 8,192 groups": (
        lambda: (
            wp.gated_saved_window,
            (
                *wp.operands(experts=8192, n=512, width=256),
                torch.empty([4 * 1024 * 512], dtype=torch.bfloat16),
                torch.empty([2], dtype=torch.int64),
                "swiglu",
                "idiom",
            ),
        ),
        (
            "in tiles without a seed: the N,M orientation has no seed where one "
            "operand stage of a tile and the layout of"
        ),
        _SPLIT,
    ),
    # One weight [K, N] for every group is no bind the worklist's heuristic
    # seeds (it asks a matrix a group), stored as it is or as the transposed
    # view of [N, K]: the bind is refused before a lane's tiles are looked
    # for.  (The planner once read the third extent of such weights there.)
    "operands only an M,N lane holds, one weight for every group": (
        lambda: (wp.shared_pairs, _shared_weight_operands(transposed=False)),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    "operands only an M,N lane holds, one weight for every group, along N": (
        lambda: (wp.shared_pairs, _shared_weight_operands(transposed=True)),
        _COMPACT,
        _COMPRESSED_SPLIT,
    ),
    "a tile's begin in the value": (
        lambda: _departing_bind("tile_begin"),
        "E-LIMIT: a tile coordinate in the value of a grouped worklist's program",
        _COMPRESSED_SPLIT,
    ),
    "a tile's end in the value": (
        lambda: _departing_bind("tile_end"),
        _BEGINS,
        _COMPRESSED_SPLIT,
    ),
    "a tile's number in the value": (
        lambda: _departing_bind("tile_id"),
        _BEGINS,
        _COMPRESSED_SPLIT,
    ),
    "a join by the output's column": (
        lambda: _departing_bind("joined", 512),
        "E-LIMIT: a join whose side depends on the output's row or column",
        _SPLIT,
    ),
    "an element of a tensor in the value": (
        lambda: _departing_bind("loaded"),
        "E-NODE: the program of a grouped worklist reads the accumulator alone",
        _SPLIT,
    ),
    # Store columns that are not the tile's.
    "columns from a tile's end": (
        lambda: _departing_bind("columns_end"),
        _BEGINS,
        _COMPRESSED_SPLIT,
    ),
    "columns from a tile's number": (
        lambda: _departing_bind("columns_id"),
        _BEGINS,
        _COMPRESSED_SPLIT,
    ),
    "columns in 8-bit integers": (
        lambda: _departing_bind("columns_narrow"),
        "a value in [0, 255], outside its dtype int8",
        _COMPRESSED_SPLIT,
    ),
    # A destination the lanes do not store into.
    "a destination of another type": (
        lambda: _destination_bind(torch.float16, 1024),
        "E-STORE: a store of the program writes torch.float16",
        _COMPRESSED_SPLIT,
    ),
    "a destination of other rows": (
        lambda: _destination_bind(torch.bfloat16, 2048),
        "E-STORE: a destination of the program does not have the rows of the worklist",
        _COMPRESSED_SPLIT,
    ),
    "a destination of more columns than Int32 counts": (
        _wide_destination_bind,
        "E-LIMIT: a store of the program into rows of 2147483648 columns",
        _SPLIT,
    ),
    "two stores into one allocation": (
        lambda: (wp.gated_saved, _training_args("overlapping")),
        "E-ALIAS: two stores of the program write tensors that are not proved disjoint",
        _SPLIT,
    ),
    "two stores of the same columns": (
        lambda: (wp.gated_saved, _training_args("same_columns")),
        "E-STORE: two stores of the program write the same columns",
        _SPLIT,
    ),
    # A window that departs from the idiom, or from its buffer.
    "a window's position unscaled": (
        lambda: (wp.gated_saved_window, _window_args("unscaled")),
        _IDIOM,
        _SPLIT,
    ),
    "a window's position by a negative divisor": (
        lambda: (wp.gated_saved_window, _window_args("negative_divisor")),
        _IDIOM,
        _SPLIT,
    ),
    "a window's position without a unit": (
        lambda: (wp.gated_saved_window, _window_args("no_unit")),
        _IDIOM,
        _SPLIT,
    ),
    "a window's field of 32-bit integers": (
        lambda: (wp.gated_saved_window, _window_args("narrow_field")),
        _IDIOM,
        _SPLIT,
    ),
    "two windows of one buffer": (
        lambda: (wp.gated_saved_window, _window_args("elsewhere")),
        "E-ALIAS: two stores of the program write windows of one buffer",
        _SPLIT,
    ),
    "a window's buffer an element short": (
        lambda: (wp.gated_saved_window, _window_args("idiom", 1024 * 512 - 1)),
        "E-STORE: the buffer of a window does not hold 512 elements",
        _SPLIT,
    ),
    "a window's buffer of elements apart": (
        lambda: (wp.gated_saved_window, _window_args("apart")),
        "E-STORE: the buffer of a window does not hold its elements one after",
        _SPLIT,
    ),
    "a window's field inside its buffer": (
        lambda: (wp.gated_saved_window, _window_args("written_field")),
        "E-ALIAS: the field of a window's position is not proved disjoint",
        _SPLIT,
    ),
    "a window behind an operand below the fetch window": (
        lambda: (wp.gated_saved_window, _window_args(rows=256)),
        "smaller than the device's fetch window",
        _SPLIT,
    ),
    # A layout in the memory the kernel stores into: the prologue of every
    # CTA reads it, between the stores of the others.
    "a layout inside the gate's output": (
        _written_layout_bind,
        "E-ALIAS: the worklist's layout is not proved disjoint",
        _COMPRESSED_SPLIT,
    ),
    "a layout whose first entry ends a window's buffer": (
        lambda: (wp.gated_saved_window, _window_args("written_layout")),
        "E-ALIAS: the worklist's layout is not proved disjoint",
        _SPLIT,
    ),
    # (the layout's other two forms, whose loads the lowering matches apart)
    "a clamped layout inside a window's buffer": (
        lambda: _written_layout_window_bind("clamped_start"),
        "E-ALIAS: the worklist's layout is not proved disjoint",
        _SPLIT,
    ),
    "a layout of sizes inside a window's buffer": (
        lambda: _written_layout_window_bind("split_sizes"),
        "E-ALIAS: the worklist's layout is not proved disjoint",
        _SPLIT,
    ),
    # A destination in the memory of an operand: a tile of the source may be
    # several work items, and one would contract what another has stored.
    # The proof is by storages, as a layout's is: one allocation is declined
    # whether or not the two share a byte.
    "a destination inside the weights": (
        lambda: _operand_destination_bind("weight"),
        _IN_OPERAND + "weights",
        _COMPRESSED_SPLIT,
    ),
    "a destination behind the packed rows in their allocation": (
        lambda: _operand_destination_bind("a"),
        _IN_OPERAND + "packed rows",
        _COMPRESSED_SPLIT,
    ),
    "a window's buffer in one allocation with the packed rows": (
        lambda: (wp.gated_saved_window, _window_args("rows_behind")),
        _IN_OPERAND + "packed rows",
        _SPLIT,
    ),
    # The same proof where the M,N worklist is the only one: operands four
    # columns apart on weights stored along N, into group 0's stored matrix.
    # (Into an output of its own the bind is a program:
    # ``test_pairs_on_weights_stored_along_n_store_into_memory_of_their_own``.)
    "a destination inside weights stored along N, an M,N lane's operands": (
        _pairs_in_weights_bind,
        _IN_OPERAND + "weights",
        _COMPRESSED_SPLIT,
    ),
    # A tensor of the lanes whose strides a launch chooses: the one a host
    # ``if`` selects among tensors of other layouts.  (The planner reads the
    # buffer of a window first: its elements are not known to be
    # consecutive.)
    "a selected destination, columns apart": (
        lambda: _selected_bind("apart"),
        _SELECTED,
        _SPLIT,
    ),
    "a selected destination, rows padded": (
        lambda: _selected_bind("padded"),
        _SELECTED,
        _SPLIT,
    ),
    "a window's selected buffer, elements apart": (
        lambda: _selected_window_bind("buffer"),
        "E-STORE: the buffer of a window does not hold its elements one after",
        _SPLIT,
    ),
    "a window's selected field, elements apart": (
        lambda: _selected_window_bind("field"),
        _SELECTED,
        _SPLIT,
    ),
}


# 2 x 65 cases.  The rows are the table: one bind for each fact that takes
# the program away (the comments in ``_DISQUALIFIED`` group them); the four
# admissions are checked inside a case.  The device model is an axis because
# a bind's candidates and its seeds are the model's: the B200 has families
# the GB300 does not, and a program is planned on either.
@pytest.mark.parametrize("model", ["gb300", "b200"])
@pytest.mark.parametrize("name", _DISQUALIFIED)
def test_disqualified_bind_gets_neither_the_program_nor_its_keys(
    name: str, model: str
) -> None:
    """A bind with a fact that disqualifies a worklist's program is what it
    is without the planner: no tcgen05 candidate, none of the admissions in
    its default or its seeds. An eligible ordinary default exchanges the
    split at its own tile.  The explicit config of every admission is
    refused where it is normalized, and the refusal names the fact."""
    require_cute_codegen()
    make, fact, kept = _DISQUALIFIED[name]
    kernel, args = make()
    with _device_model(model):
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        state = spec.tcgen05
        assert not state.grouped_worklist_program
        assert not state.search_enabled
        if fact is not _NOT_A_CANDIDATE:
            assert fact in str(state.epilogue_decline)
        default = spec.default_config()
        assert not any(key.startswith("tcgen05") for key in default.config)
        for config in (default, *spec.compiler_seed_configs):
            assert not any(
                _carries(admission, config.config) for admission in _ADMISSIONS
            )
        for admission in _ADMISSIONS:
            with pytest.raises(exc.InvalidConfig, match=re.escape(fact)):
                spec.normalized_config(_admission(admission))
        if kept == _COMPRESSED_SPLIT:
            source = bound.to_code(default, output_origin_lines=False)
            assert "split_smem" in source and _COMPRESSED_SPLIT in source
            assert wp.WORKLIST_PROGRAM not in source
            return
        if kept is None:
            assert "tcgen05" not in bound.to_code(default, output_origin_lines=False)
            return
        with pytest.raises(exc.BackendUnsupported, match=kept):
            bound.to_code(default, output_origin_lines=False)


def test_destination_of_the_most_columns_32_bits_count_keeps_the_program() -> None:
    """The lanes compute a destination column in ``cutlass.Int32``, and the
    planner bounds the columns a store writes by its destination's count
    alone.  The control of the table's row ``a destination of more columns
    than Int32 counts``: with one column less, the most those integers
    count, the same bind is a program."""
    kernel, args = _wide_destination_bind(2**31 - 1)
    with cute_epilogue.gb300_render_target():
        state = kernel._bind_isolated(args).config_spec.tcgen05
    assert state.grouped_worklist_program and state.epilogue_decline is None


def test_pairs_on_weights_stored_along_n_store_into_memory_of_their_own() -> None:
    """The control of the table's row ``a destination inside weights stored
    along N, an M,N lane's operands``: into an output of its own the same
    bind is a program, every seed of it an M,N worklist.  The row's bind
    was one too before a program's destinations were proved apart from the
    contraction's operands."""
    kernel, args = _pairs_in_weights_bind(fresh=True)
    with cute_epilogue.gb300_render_target():
        spec = kernel._bind_isolated(args).config_spec
    state = spec.tcgen05
    assert state.grouped_worklist_program and state.epilogue_decline is None
    seeds = [seed.config for seed in spec.compiler_seed_configs]
    assert seeds and all(
        seed["tcgen05_grouped_worklist_orientation"] == "mn" for seed in seeds
    )


def test_pairs_on_weights_stored_along_n_address_far_rows_in_64_bits() -> None:
    """Under 64-bit row indices every tensor lies within their reach, and a
    [256, 64] destination whose rows lie 2**24 elements apart (its row 128
    starts 2**31 elements in) is a bind of the M,N worklist on weights
    stored along N: a program that only an M,N lane holds, each of its seeds
    an M,N worklist.  Its lanes store the single elements (the columns lie
    two apart) at offsets formed in 64 bits, the products of the row and of
    the column with the output's strides, in every one of the 16 stores.
    No bind is held under 64-bit row indices, and the M,N worklist on such
    weights is offered to a bind that is held: the bind is made where the
    held proof answers as the reach proof does (``held_proof_given``)."""
    require_cute_codegen()
    _, (a, weight, offsets, out) = _pairs_in_weights_bind(fresh=True)
    kernel = helion.kernel(
        wp.near_pairs.fn, **{**_SETTINGS, "index_dtype": torch.int64}
    )
    with cute_epilogue.gb300_render_target(), held_proof_given():
        bound = kernel._bind_isolated((a, weight, offsets, apart(out, 1 << 24, 2)))
        assert bound.env.index_dtype is torch.int64
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        seeds = list(spec.compiler_seed_configs)
        assert seeds and all(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn" for seed in seeds
        )
        code = bound.to_code(wp.worklist_config("mn"), output_origin_lines=False)
    assert "cute.nvgpu.OperandMajorMode.MN" in code
    stores = [line for line in code.splitlines() if "out.iterator +" in line]
    assert len(stores) == 16
    for line in stores:
        assert "* cutlass.Int64(out.layout.stride[0])" in line
        assert "* cutlass.Int64(out.layout.stride[1])" in line


def test_pairs_on_weights_stored_along_n_keep_out_of_a_destination_out_of_reach() -> (
    None
):
    """A [256, 64] destination whose rows lie 2**24 elements apart has its
    row 128 2**31 elements in, out of the reach of the kernel's 32-bit
    indices.  The reach of such a bind is not proven, so it has no M,N seed
    and is not offered the M,N worklist on weights stored along N: a program
    that only an M,N lane holds is declined, by the reach, and no lane of
    this worklist forms an offset into such a tensor.  With the rows 2**22
    apart every element lies within 32 bits: the same bind is a program, and
    its lanes form the offsets of its single elements in the index type."""
    require_cute_codegen()
    kernel, (a, weight, offsets, out) = _pairs_in_weights_bind(fresh=True)
    with cute_epilogue.gb300_render_target():
        far = kernel._bind_isolated((a, weight, offsets, apart(out, 1 << 24, 2)))
        assert far.env.index_dtype is torch.int32
        state = far.config_spec.tcgen05
        assert not state.grouped_worklist_program
        assert "within the reach of its row indices" in str(state.epilogue_decline)
        default = far.config_spec.default_config()
        assert not any(key.startswith("tcgen05") for key in default.config)
        near = kernel._bind_isolated((a, weight, offsets, apart(out, 1 << 22, 2)))
        assert near.env.index_dtype is torch.int32
        assert near.config_spec.tcgen05.grouped_worklist_program
        code = near.to_code(wp.worklist_config("mn"), output_origin_lines=False)
    assert "cute.nvgpu.OperandMajorMode.MN" in code
    stores = [line for line in code.splitlines() if "out.iterator +" in line]
    assert len(stores) == 16
    assert not any("cutlass.Int64" in line for line in stores)


@pytest.mark.parametrize("model", ["gb300", "b200"])
def test_program_of_one_mn_column_tile_is_seeded_where_the_weights_are(
    model: str,
) -> None:
    """The control of the table's row ``operands only an M,N lane of 224
    columns holds, weights stored along N``: stored weights are seeded the
    M,N worklist on every column tile, so there the same kernel is a
    program, each of its seeds an M,N worklist of 224 columns, and its
    default renders it."""
    require_cute_codegen()
    kernel, args = _padded_pairs_bind("stored")
    with _device_model(model):
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        assert spec.tcgen05.epilogue_decline is None
        default = spec.default_config()
        seeds = list(spec.compiler_seed_configs)
        assert seeds and all(
            config.get("tcgen05_grouped_worklist_orientation") == "mn"
            and config.get("tcgen05_grouped_worklist_mma_n") == 224
            for config in (default, *seeds)
        )
        assert wp.WORKLIST_PROGRAM in bound.to_code(default, output_origin_lines=False)


_SUBTILES_REFUSED = "the form of the subtile loop is named only where"
_GROUPS_REFUSED = "epilogue warp groups run on a grouped matmul only where"
# bind -> (its kernel and arguments, the cell of each admission).  A cell is
# ``offered`` (the bind's default or a seed carries the admission, and its
# explicit config renders the program), ``program`` (the explicit config
# renders the program and nothing offers it: the two keys are seeded only
# for a program long enough to pay for them), ``worklist`` (the bind is
# offered the worklist it had before there were programs, and the config
# renders it), or the text of the refusal the explicit config meets.
_ADMITTED: dict[
    str,
    tuple[
        Callable[[], tuple[helion.Kernel, tuple[object, ...]]],
        tuple[str, str, str, str],
    ],
] = {
    "the gate": (_gate_bind, ("offered", "offered", "program", "program")),
    # SiTU: two library calls an output and an estimate above the threshold.
    "a long gate": (
        lambda: _gate_bind(activation="situ"),
        ("offered", "offered", "offered", "offered"),
    ),
    "two stores": (
        lambda: (wp.gated_saved, _training_args()),
        ("offered", "offered", "program", "program"),
    ),
    "a window": (
        lambda: (wp.gated_saved_window, _window_args()),
        ("offered", "offered", "program", "program"),
    ),
    # The launcher takes weights stored along N on either route (the M,N
    # device worklist names them as stored): the bind is seeded both.
    "weights stored along N": (
        lambda: _gate_bind(*_bind_operands("n_major")),
        ("offered", "offered", "program", "program"),
    ),
    # A host ``if`` selects among tensors of one layout: the strides the
    # lanes are compiled with are every call's.
    # Such a bind is not held (the tensor is one of several): it keeps the
    # N,M worklists and is offered no M,N one, which a config may still name.
    "a selected destination": (
        _selected_bind,
        ("offered", "program", "program", "program"),
    ),
    "a window's selected buffer and field": (
        _selected_window_bind,
        ("offered", "program", "program", "program"),
    ),
    # No program: the worklist the kernel had, and neither key.
    "the plain worklist": (
        lambda: (wp.plain, wp.operands()),
        ("worklist", "worklist", _SUBTILES_REFUSED, _GROUPS_REFUSED),
    ),
}


# 2 x 8 cases: the binds that have the facts, on both device models; the four
# admissions are checked inside a case.
@pytest.mark.parametrize("model", ["gb300", "b200"])
@pytest.mark.parametrize("name", _ADMITTED)
def test_every_admission_is_offered_where_its_facts_hold(name: str, model: str) -> None:
    """The controls of the table: a bind with the facts is a program in both
    orientations, its default the N,M worklist; a long program is seeded the
    two keys as well, a short one takes them when a config names them;
    weights stored along N are a program in both orientations too; and the
    kernel without a program keeps its worklists and is refused both keys by
    name."""
    require_cute_codegen()
    make, cells = _ADMITTED[name]
    kernel, args = make()
    with _device_model(model):
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        program = "worklist" not in cells
        assert spec.tcgen05.grouped_worklist_program == program
        default = spec.default_config()
        assert _carries("N,M", default.config)
        configs = (default, *spec.compiler_seed_configs)
        for admission, cell in zip(_ADMISSIONS, cells, strict=True):
            offered = any(_carries(admission, config.config) for config in configs)
            config = _admission(admission)
            if cell not in ("offered", "program", "worklist"):
                assert not offered
                with pytest.raises(exc.InvalidConfig, match=cell):
                    spec.normalized_config(config)
                continue
            assert offered == (cell != "program"), admission
            code = bound.to_code(
                spec.normalized_config(config), output_origin_lines=False
            )
            assert (wp.WORKLIST_PROGRAM in code) == program, admission
            assert any(
                plan.get("kind") == "tcgen05_grouped_static_persistent"
                for plan in wrapper_plans(code)
            )


_SENTINEL = -4096.0
# Empty, one-row, tile-straddling and full groups, and rows no group owns.
_OFFSETS = (
    [0, 0, 1, 300, 700],
    [0, 224, 480, 736, 1024],
    [0] * 5,
    [17, 17, 273, 273, 1000],
)


@functools.cache
def _gate_rows() -> helion.Kernel:
    """The kernel a worklist's gate is compared with, over rows that another
    kernel stored.  It has no orientation: one compile per module."""
    return helion.kernel(cute_epilogue.gate_rows.fn, **_SETTINGS)


@_once
def _device_kernels(
    orientation: str, ring: int = 0, groups: int = 1, form: str = ""
) -> tuple[helion.Kernel, ...]:
    """The plain and the gated worklist of one orientation and the gate as a
    kernel: one compile of each per module (the plain worklist is the
    orientation's, the gate as a kernel the module's). With ``ring`` the
    gated worklist runs 192-column tiles on an operand ring of that many
    stages, with ``groups`` its program on that many epilogue warp groups,
    and with ``form`` its lanes walk their subtiles in that form."""
    config = wp.worklist_config(orientation)
    if not ring and groups == 1 and not form:
        return (
            helion.kernel(wp.plain.fn, config=config, **_SETTINGS),
            helion.kernel(wp.gated.fn, config=config, **_SETTINGS),
            _gate_rows(),
        )
    overrides: dict[str, object] = {}
    if ring:
        overrides["tcgen05_grouped_worklist_mma_n"] = 192
        overrides["tcgen05_ab_stages"] = ring
    if groups > 1:
        overrides["tcgen05_epi_warp_groups"] = groups
    if form:
        overrides[_SUBTILES] = form
    plain, _gated, gate_rows = _device_kernels(orientation)
    return (
        plain,
        helion.kernel(
            wp.gated.fn,
            config=wp.worklist_config(orientation, **overrides),
            **_SETTINGS,
        ),
        gate_rows,
    )


# 8 cases: each orientation runs the SwiGLU gate; the clamped and the tanh
# forms take one orientation each (a second program, not a second layout);
# the deepest operand ring a program's footprint admits on 256 rows by
# 192 columns (eight stages, 2,432 bytes under the capacity of a CTA: a
# footprint priced too low does not launch); and the epilogue warp groups,
# two over the M,N tile's seven subtiles, under SiTU and under the clamped
# gate (one kernel for both: each activation then runs on several groups),
# and three over the N,M tile's (the last round of each has a group without
# a subtile; two groups launch twelve warps and three sixteen, a different
# register pool).
# 12 cases with the forms of the subtile loop: SiTU on one group loops by
# the rule (the third case), so the unrolled form is named once; the loop is
# named for the two other activations on one group, and with the ragged
# rounds of two groups, which the rule leaves written out.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("orientation", "activation", "ring", "groups", "form"),
    [
        ("nm", "swiglu", 0, 1, ""),
        ("mn", "swiglu", 0, 1, ""),
        ("nm", "situ", 0, 1, ""),
        ("mn", "clamped", 0, 1, ""),
        ("mn", "swiglu", 8, 1, ""),
        ("mn", "situ", 0, 2, ""),
        ("mn", "clamped", 0, 2, ""),
        ("nm", "swiglu", 0, 3, ""),
        ("mn", "situ", 0, 1, "unrolled"),
        ("mn", "swiglu", 0, 1, "looped"),
        ("mn", "clamped", 0, 1, "looped"),
        ("mn", "situ", 0, 2, "looped"),
    ],
)
def test_gate_in_the_epilogue_is_the_two_kernel_form_on_device(
    orientation: str, activation: str, ring: int, groups: int, form: str
) -> None:
    """The worklist that gates in its epilogue stores, bit for bit, what the
    plain worklist followed by the gate as a kernel of its own stores, on
    every row a group owns, and leaves the other rows alone.  640 columns
    end in a partial tile in both orientations.  With several epilogue warp
    groups each group's warps store the subtiles they own, and a tile's
    accumulator stage is free again only when every group has read its
    last one."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain, gated, gate_rows = _device_kernels(orientation, ring, groups, form)
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    # Magnitudes that overflow and underflow the exponential.
    a[5] *= 64.0
    a[300] *= -512.0
    offsets = torch.tensor(_OFFSETS[0], device=DEVICE)
    value = torch.empty((rows, n), dtype=a.dtype, device=DEVICE)
    expected = torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE)
    actual = torch.empty_like(expected)
    plain(a, weight, offsets, value)
    gate_rows(value, expected, activation)
    gated(a, weight, offsets, actual, activation)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plain(a, weight, offsets, value)
        gate_rows(value, expected, activation)
        gated(a, weight, offsets, actual, activation)
    for table in _OFFSETS:
        offsets.copy_(torch.tensor(table, device=DEVICE))
        a.neg_()
        value.zero_()
        actual.fill_(_SENTINEL)
        graph.replay()
        owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        owned[table[0] : table[-1]] = True
        assert torch.equal(
            actual[owned].view(torch.int16), expected[owned].view(torch.int16)
        )
        assert (actual[~owned] == _SENTINEL).all()
        if table[-1] > table[0]:
            # The same expression in torch, on the stored product: equal up
            # to the last bits of the exponential and the reciprocal.
            panels = value[owned].float().reshape(-1, n // 16, 2, 8)
            x, y = (half.reshape(-1, n // 2) for half in panels.unbind(2))
            reference = cute_epilogue.gate(x, y, activation).to(a.dtype)
            torch.testing.assert_close(
                actual[owned].float(), reference.float(), rtol=2.0**-6, atol=2.0**-12
            )


@functools.cache
def _view_kernels(orientation: str) -> tuple[helion.Kernel, ...]:
    """``plain_view`` and ``gated_view`` of one orientation: one compile of
    each per module."""
    config = wp.worklist_config(orientation)
    return (
        helion.kernel(wp.plain_view.fn, config=config, **_SETTINGS),
        helion.kernel(wp.gated_view.fn, config=config, **_SETTINGS),
    )


@pytest.mark.cuda
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_weight_read_as_stored_is_its_copy_in_the_views_order_on_device(
    orientation: str,
) -> None:
    """A weight read through ``paired_rows`` gives, bit for bit, what a copy
    of it in that order gives: the plain product and the gate the lanes
    store, on every row a group owns, and nothing on the other rows.  The
    descriptor of the view is a box over (K, 8 rows, half, block) of the
    stored weight; 640 rows end in a partial tile in both orientations,
    where the box runs past the view's last block.  The plain product is
    also torch's on the stored weight, column for column."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain, gated, _gate_rows = _device_kernels(orientation)
    plain_view, gated_view = _view_kernels(orientation)
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    copy = wp.paired(weight)
    stored = wp.paired_rows(torch.arange(n, device=DEVICE), n // 2)
    offsets = torch.tensor(_OFFSETS[0], device=DEVICE)
    products = [torch.empty((rows, n), dtype=a.dtype, device=DEVICE) for _ in "ab"]
    gates = [torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE) for _ in "ab"]

    def launch() -> None:
        plain(a, copy, offsets, products[0])
        plain_view(a, weight, offsets, products[1])
        gated(a, copy, offsets, gates[0], "swiglu")
        gated_view(a, weight, offsets, gates[1], "swiglu")

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for table in _OFFSETS:
        offsets.copy_(torch.tensor(table, device=DEVICE))
        a.neg_()
        for tensor in (*products, *gates):
            tensor.fill_(_SENTINEL)
        graph.replay()
        owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        owned[table[0] : table[-1]] = True
        for expected, actual in (products, gates):
            assert torch.equal(
                actual[owned].view(torch.int16), expected[owned].view(torch.int16)
            )
            assert (actual[~owned] == _SENTINEL).all()
        for group in range(4):
            live = slice(table[group], table[group + 1])
            reference = (a[live].float() @ weight[group].float().T)[:, stored]
            torch.testing.assert_close(
                products[1][live].float(),
                reference.to(a.dtype).float(),
                rtol=2.0**-6,
                atol=2.0**-6,
            )


@functools.cache
def _immutable_kernels(orientation: str, mma_n: int) -> tuple[helion.Kernel, ...]:
    """``plain_fresh`` and ``plain_fresh_view`` of one orientation (in M,N
    on ``mma_n`` columns a tile) with the weights behind one descriptor for
    every group: one compile of each per module."""
    overrides = {"tcgen05_grouped_worklist_mma_n": mma_n} if mma_n else {}
    config = wp.worklist_config(
        orientation, tcgen05_grouped_full_allocation_a=True, **overrides
    )
    return (
        helion.kernel(wp.plain_fresh.fn, config=config, **_SETTINGS),
        helion.kernel(wp.plain_fresh_view.fn, config=config, **_SETTINGS),
    )


# 3 cases: the two forms of a descriptor over every group, and the two
# operands the flattened one is laid over (N,M's rows, and M,N's columns on
# the 256-column tile, whose tiles are whole in the weight's 512 rows).
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("orientation", "mma_n"), [("nm", 0), ("mn", 224), ("mn", 256)]
)
def test_view_under_one_descriptor_for_every_group_is_its_copy_on_device(
    orientation: str, mma_n: int
) -> None:
    """A worklist that allocates its output may read its weights through one
    immutable descriptor: all groups' rows in one axis where every tile is
    whole (N,M, and M,N on 256-column tiles), a group axis beside the rows
    where a tile ends inside a group's (M,N on 224).  The view's digits are
    dimensions of it beside the groups, five with the reduction axis, and
    the product of a weight read as stored is bit for bit the product of its
    copy in the view's order."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 512, 128
    plain_fresh, plain_fresh_view = _immutable_kernels(orientation, mma_n)
    generator = torch.Generator(device=DEVICE).manual_seed(13)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    copy = wp.paired(weight)
    stored = wp.paired_rows(torch.arange(n, device=DEVICE), n // 2)
    for table in _OFFSETS:
        offsets = torch.tensor(table, device=DEVICE)
        a.neg_()
        expected = plain_fresh(a, copy, offsets)
        actual = plain_fresh_view(a, weight, offsets)
        owned = slice(table[0], table[-1])
        assert torch.equal(
            actual[owned].view(torch.int16), expected[owned].view(torch.int16)
        )
        for group in range(4):
            live = slice(table[group], table[group + 1])
            reference = (a[live].float() @ weight[group].float().T)[:, stored]
            torch.testing.assert_close(
                actual[live].float(),
                reference.to(a.dtype).float(),
                rtol=2.0**-6,
                atol=2.0**-6,
            )


# 3 cases: the other views of ``wp.VIEW_ROWS``, each in one orientation.
# With the stored order's digits A, B, C from the fastest, the paired rows
# above read A C B; "strands" read B A in two digits, "quads" A C B again
# with a fastest digit of four rows, and "reversed" C B A, every stride
# smaller than the one before.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("form", "orientation"),
    [("strands", "mn"), ("quads", "nm"), ("reversed", "mn")],
)
def test_other_orders_of_a_views_digits_are_their_copies_on_device(
    form: str, orientation: str
) -> None:
    """The strides of a view's digits come in any order.  A weight read
    through each of three other views (two more orders of the digits, and
    the paired rows' order on other extents) gives, bit for bit, what a
    copy of it in the view's order gives, on every row a group owns, and
    nothing on the other rows; the product is also torch's on the stored
    weight, column for column.  640 rows end in a partial tile in both
    orientations."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain, _gated, _gate_rows = _device_kernels(orientation)
    view = helion.kernel(
        wp.plain_rows.fn, config=wp.worklist_config(orientation), **_SETTINGS
    )
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    stored = wp.VIEW_ROWS[form](torch.arange(n, device=DEVICE), n // 2)
    assert stored.sort().values.equal(torch.arange(n, device=DEVICE))
    copy = weight[:, stored].contiguous()
    products = [torch.empty((rows, n), dtype=a.dtype, device=DEVICE) for _ in "ab"]
    for table in _OFFSETS:
        offsets = torch.tensor(table, device=DEVICE)
        a.neg_()
        for tensor in products:
            tensor.fill_(_SENTINEL)
        plain(a, copy, offsets, products[0])
        view(a, weight, offsets, products[1], form)
        owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        owned[table[0] : table[-1]] = True
        expected, actual = products
        assert torch.equal(
            actual[owned].view(torch.int16), expected[owned].view(torch.int16)
        )
        assert (actual[~owned] == _SENTINEL).all()
        for group in range(4):
            live = slice(table[group], table[group + 1])
            reference = (a[live].float() @ weight[group].float().T)[:, stored]
            torch.testing.assert_close(
                actual[live].float(),
                reference.to(a.dtype).float(),
                rtol=2.0**-6,
                atol=2.0**-6,
            )


@pytest.mark.cuda
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_view_stores_the_rows_its_row_loop_names_on_device(orientation: str) -> None:
    """One group whose int64 offsets are ``[0, 2**32 + 1]``: the source's row
    loop compares its 32-bit indices with a size that narrows to 1, and
    names row 0 alone.  A kernel that names its weights' rows ran that loop
    under every config before a view made a worklist of it; its worklist
    stores row 0, torch's product on the stored weight, and no other row."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 512, 128
    (plain_view, _gated_view) = _view_kernels(orientation)
    generator = torch.Generator(device=DEVICE).manual_seed(19)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((1, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    stored = wp.paired_rows(torch.arange(n, device=DEVICE), n // 2)
    offsets = torch.tensor([0, 2**32 + 1], device=DEVICE)
    out = torch.full((rows, n), _SENTINEL, dtype=a.dtype, device=DEVICE)
    plain_view(a, weight, offsets, out)
    assert (out[1:] == _SENTINEL).all()
    reference = (a[:1].float() @ weight[0].float().T)[:, stored]
    torch.testing.assert_close(
        out[:1].float(),
        reference.to(a.dtype).float(),
        rtol=2.0**-6,
        atol=2.0**-6,
    )


@pytest.mark.cuda
def test_instruction_of_the_gate_is_the_two_kernel_form_on_device() -> None:
    """An instruction in the lanes' program stores what the gate as a kernel
    of its own stores of the operand the instruction computes.  The division
    by four is exact, so the plain worklist's product with its gate columns
    divided on the host is that operand, bit for bit."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain, gated, gate_rows = _device_kernels("mn")
    generator = torch.Generator(device=DEVICE).manual_seed(13)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    table = _OFFSETS[3]
    offsets = torch.tensor(table, device=DEVICE)
    value = torch.zeros((rows, n), dtype=a.dtype, device=DEVICE)
    expected = torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE)
    actual = torch.full_like(expected, _SENTINEL)
    plain(a, weight, offsets, value)
    # The gate columns of the product: the first eight of every sixteen.
    quartered = value.view(rows, n // 16, 2, 8)[:, :, 0]
    assert quartered.float().abs().max() > 1.0
    quartered /= 4.0
    gate_rows(value, expected, "swiglu")
    gated(a, weight, offsets, actual, "quartered")
    owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
    owned[table[0] : table[-1]] = True
    assert torch.equal(
        actual[owned].view(torch.int16), expected[owned].view(torch.int16)
    )
    assert (actual[~owned] == _SENTINEL).all()


def _guarded_kernel(kind: str, args: tuple[object, ...]) -> helion.Kernel:
    """The gate with its first guarded seed of ``kind`` (``_first_guarded``)
    among the seeds of the bind of ``args``, which are the device's."""
    bound = helion.kernel(wp.gated.fn, **_SETTINGS).bind(args)
    seed = _first_guarded(bound.config_spec.compiler_seed_configs, kind)
    return helion.kernel(wp.gated.fn, config=seed, **_SETTINGS)


# 2 cases: the gate's first one-CTA seed, whose lanes walk the subtiles of
# a tile of one CTA, and its first seed of immutable weights.  A case
# compiles its kernel; the plain worklist and the gate as a kernel are
# compiled once for the 512 columns of both.
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["one_cta", "immutable"])
def test_guarded_seed_of_the_gate_is_the_two_kernel_form_on_device(kind: str) -> None:
    """A seed that asks for an exclusive root launches into the caller's
    output behind the launch guard, on the layout its plan records for the
    lanes (``test_launch_behind_the_guard_keeps_the_output_a_program_records``).
    The one-CTA worklist and the worklist of immutable weights store, bit
    for bit, what the plain worklist followed by the gate as a kernel of its
    own stores, on every row a group owns, and leave the other rows alone.
    (512 columns: immutable weights are seeded for whole tiles.)"""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 512, 128
    plain = _device_kernels("nm")[0]
    gate_rows = _gate_rows()
    generator = torch.Generator(device=DEVICE).manual_seed(19)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    offsets = torch.tensor(_OFFSETS[0], device=DEVICE)
    value = torch.empty((rows, n), dtype=a.dtype, device=DEVICE)
    expected = torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE)
    actual = torch.empty_like(expected)
    guarded = _guarded_kernel(kind, (a, weight, offsets, actual, "swiglu"))

    def launch() -> None:
        plain(a, weight, offsets, value)
        gate_rows(value, expected, "swiglu")
        guarded(a, weight, offsets, actual, "swiglu")

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for table in _OFFSETS:
        offsets.copy_(torch.tensor(table, device=DEVICE))
        a.neg_()
        value.zero_()
        actual.fill_(_SENTINEL)
        graph.replay()
        owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        owned[table[0] : table[-1]] = True
        assert torch.equal(
            actual[owned].view(torch.int16), expected[owned].view(torch.int16)
        ), table
        assert (actual[~owned] == _SENTINEL).all(), table


@_once
def _fresh_gate(panel: int) -> helion.Kernel:
    """``gated_fresh`` in M,N with a panel of ``panel`` column tiles (1: the
    default order): one compile of each per module."""
    options = {"tcgen05_l2_swizzle_size": panel} if panel > 1 else {}
    return helion.kernel(
        wp.gated_fresh.fn,
        config=wp.worklist_config("mn", **options),
        **_SETTINGS,
    )


# 2 cases: one panel of every column tile, whose row tiles go in order, and
# two panels, whose second walks the row tiles backwards.
@pytest.mark.cuda
@pytest.mark.parametrize("panel", [32, 2])
def test_panel_width_keeps_what_the_lanes_store_on_device(panel: int) -> None:
    """A panel width only reorders a group's tiles: the worklist stores, bit
    for bit, what it stores in the default order.  640 columns are three
    column tiles."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    generator = torch.Generator(device=DEVICE).manual_seed(29)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    for table in _OFFSETS:
        offsets = torch.tensor(table, device=DEVICE)
        # (the gate with its instruction over single lanes)
        expected = _fresh_gate(1)(a, weight, offsets, "quartered")
        actual = _fresh_gate(panel)(a, weight, offsets, "quartered")
        owned = slice(table[0], table[-1])
        assert torch.equal(
            actual[owned].view(torch.int16), expected[owned].view(torch.int16)
        )
    assert expected[owned].float().abs().max() > 1.0e-3


@_once
def _program_kernel(
    kernel_name: str, orientation: str, groups: int = 1
) -> helion.Kernel:
    """A worklist of ``cute_worklist_program`` whose program stores more
    than a gate, in one orientation, its program on ``groups`` epilogue warp
    groups: one compile per module."""
    overrides = {"tcgen05_epi_warp_groups": groups} if groups > 1 else {}
    return helion.kernel(
        getattr(wp, kernel_name).fn,
        config=wp.worklist_config(orientation, **overrides),
        **_SETTINGS,
    )


# 2 cases: the gate with its saved product in both orientations.  A case
# compiles the plain worklist and its form (the gate as a kernel is the
# module's).
@pytest.mark.cuda
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_gate_with_its_saved_product_is_the_two_kernel_form_on_device(
    orientation: str,
) -> None:
    """The gate with its saved product stores bit for bit what the plain
    worklist followed by the gate as a kernel of its own stores, and the
    product itself in the two halves of its tensor, and leaves the rows no
    group owns alone in both destinations."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain = _device_kernels(orientation)[0]
    gate_rows = _gate_rows()
    trained = _program_kernel("gated_saved", orientation)
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    offsets = torch.tensor(_OFFSETS[0], device=DEVICE)
    value = torch.empty((rows, n), dtype=a.dtype, device=DEVICE)
    gate_expected = torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE)
    gate_actual = torch.empty_like(gate_expected)
    saved = torch.empty_like(value)

    def launch() -> None:
        plain(a, weight, offsets, value)
        gate_rows(value, gate_expected, "swiglu")
        trained(a, weight, offsets, gate_actual, saved, "swiglu")

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for table in _OFFSETS:
        offsets.copy_(torch.tensor(table, device=DEVICE))
        a.neg_()
        value.zero_()
        for destination in (gate_actual, saved):
            destination.fill_(_SENTINEL)
        graph.replay()
        owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
        owned[table[0] : table[-1]] = True
        # (the saved product: gate columns in one half, up columns in the other)
        halves = value.reshape(rows, n // 16, 2, 8).permute(0, 2, 1, 3).reshape(rows, n)
        for actual, expected in ((gate_actual, gate_expected), (saved, halves)):
            assert torch.equal(
                actual[owned].view(torch.int16), expected[owned].view(torch.int16)
            )
            assert (actual[~owned] == _SENTINEL).all()


# 4 cases: stored weights and the transposed view of stored ones, each with
# the destinations the kernel allocates and with a caller's.
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("fresh", [True, False])
def test_program_into_fresh_tensors_takes_a_named_panel(
    transposed: bool, fresh: bool
) -> None:
    """A group's tiles are independent when every store of the program goes
    to storage the kernel allocates: no tile's store reaches what another
    reads (its rows, the weights).  A config may then name a panel of
    column tiles for the M,N worklist, on the transposed view of stored
    weights too.  A caller's destination holds that only behind the launch
    guard, whose plan then names it (the next test has a window too), and
    the guard names arguments of the kernel alone: the tensor that a host
    ``if`` selects is none, so the order of ``gated_selected`` stays the
    worklist's own (the end of the next test).  The panel is all the several
    stores add: the seeds are those of the mutable descriptors."""
    rows, n, k = 1024, 512, 128
    a = torch.empty((rows, k), dtype=torch.bfloat16)
    weight = torch.empty((4, k, n) if transposed else (4, n, k), dtype=a.dtype)
    operands: tuple[object, ...] = (
        a,
        weight.transpose(1, 2) if transposed else weight,
        torch.tensor([0, 0, 1, 300, 700]),
    )
    kernel = wp.gated_saved_fresh if fresh else wp.gated_saved
    if not fresh:
        operands = (
            *operands,
            torch.empty((rows, n // 2), dtype=a.dtype),
            torch.empty((rows, n), dtype=a.dtype),
        )
    operands = (*operands, "swiglu")
    with cute_epilogue.gb300_render_target():
        bound = helion.kernel(kernel.fn, **_SETTINGS)._bind_isolated(operands)
        facts = bound.config_spec.tcgen05
        assert facts.grouped_worklist_program
        assert facts.grouped_named_mn_panel_supported
        panel = wp.worklist_config("mn", tcgen05_l2_swizzle_size=8)
        code = bound.to_code(panel, output_origin_lines=False)
        if not fresh:
            # Callers' destinations: no panel policy is searched for them,
            # and the panel a config names rests on the guard, whose plan
            # names both.
            assert not facts.grouped_program_mn_panel_supported
            (guard,) = _alias_guards(code)
            assert guard["tensor_names"] == ["a", "weight", "offsets", "saved", "out"]
            assert guard["stored"] == [False, False, False, True, True]
            assert wp.WORKLIST_PROGRAM in code and "tcgen05_grouped_panel" in code
            assert ("cute.nvgpu.OperandMajorMode.MN" in code) is transposed
            return
        assert _alias_guards(code) == []
        # The immutable inputs and the K tile of two MMA steps stay with the
        # programs of one store: this one's seeds ask for neither, and its
        # M,N seeds render on the descriptors the worklist rewrites.
        assert not facts.grouped_mn_full_allocation_supported
        assert not facts.grouped_ab_k_fusion_supported
        seeds = bound.config_spec.compiler_seed_configs
        mn = [
            seed
            for seed in seeds
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]
        assert mn and not any(
            "tcgen05_grouped_full_allocation_a" in seed.config for seed in mn
        )
        assert not any("tcgen05_grouped_ab_tile_k" in seed.config for seed in seeds)
        assert wp.WORKLIST_PROGRAM in bound.to_code(mn[0], output_origin_lines=False)
        with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
            bound.to_code(
                wp.worklist_config("mn", tcgen05_grouped_full_allocation_a=True)
            )
    assert wp.WORKLIST_PROGRAM in code and "tcgen05_grouped_panel" in code
    assert ("cute.nvgpu.OperandMajorMode.MN" in code) is transposed
    # The panel policies a search walks stay those of stored weights.
    assert facts.grouped_program_mn_panel_supported is not transposed


def _alias_guards(text: str) -> list[dict[str, object]]:
    """The plans of the launch's alias guard in a rendered module."""
    return [
        plan for plan in wrapper_plans(text) if plan["kind"] == "helion_mma_dag_alias"
    ]


def test_program_into_callers_tensors_takes_a_named_panel_behind_the_guard() -> None:
    """A caller's destination and a window of a caller's flat buffer cannot
    be proved fresh, but the launch guard keeps each apart from everything
    the launch loads and from the other: no tile's store reaches what
    another reads, as with fresh stores, and a config may name the panel of
    the M,N worklist.  The guard's plan lists what the launch loads (the
    rows, the weights, the offsets, the field) and the two tensors it
    stores; the worklist's own order needs none.  What the guard cannot
    name stays outside (the tensor that a host ``if`` selects, at the end),
    and so do arguments that overlap
    (``test_arguments_that_overlap_are_a_binding_without_the_guarded_panel``)."""
    require_cute_codegen()
    bound = _window("gated_saved_window")
    facts = bound.config_spec.tcgen05
    assert facts.grouped_worklist_program and facts.grouped_named_mn_panel_supported
    # The panel policies a search walks stay those of fresh stores.
    assert not facts.grouped_program_mn_panel_supported
    code = _guarded_window_code("gb300")
    own = _window_code("gated_saved_window", "mn")
    assert "tcgen05_grouped_panel" in code and "tcgen05_grouped_panel" not in own
    assert wp.WORKLIST_PROGRAM in code

    # The guard holds no layout of a read, so the panel's launch stays held
    # to the type of the bind's layout, as the worklist's own order is.
    for text in (code, own):
        (plan,) = (p for p in wrapper_plans(text) if "layout_idx" in p)
        assert plan["device_layout_dtype"] == "torch.int64"

    (guard,) = _alias_guards(code)
    assert guard["tensor_names"] == ["a", "weight", "offsets", "field", "out", "buffer"]
    assert guard["stored"] == [False, False, False, False, True, True]
    assert _alias_guards(own) == []
    # No seed names a panel on stored weights (transposed ones: below).
    assert not any(
        seed.get("tcgen05_l2_swizzle_size", 1) > 1
        for seed in bound.config_spec.compiler_seed_configs
    )

    # What the launch does with the plan: tensors of the bound shapes at the
    # plan's argument positions pass; a buffer or a destination that shares
    # bytes with anything else is refused by name; two tensors the launch
    # only loads may be one.
    a, weight, offsets, out = wp.operands(n=512, width=256)
    named = {
        "a": a,
        "weight": weight,
        "offsets": offsets,
        "field": torch.empty([2], dtype=torch.int64),
        "out": out,
        "buffer": torch.empty([4 * 1024 * 512], dtype=a.dtype),
    }

    def launch(**replaced: torch.Tensor) -> None:
        args: list[object] = [None] * (max(guard["tensor_idx"]) + 1)
        for index, name in zip(guard["tensor_idx"], guard["tensor_names"], strict=True):
            args[index] = replaced.get(name, named[name])
        MmaDagAliasGuard(guard, tuple(args)).check(tuple(args))

    launch()
    launch(field=offsets)
    joint = torch.empty(a.numel() + named["buffer"].numel(), dtype=a.dtype)
    rows_of = joint[: a.numel()].view_as(a)
    for name, twin, other in (
        ("buffer", joint[a.numel() - 64 :][: named["buffer"].numel()], "a"),
        ("out", joint[a.numel() - 64 :][: out.numel()].view_as(out), "a"),
        ("buffer", named["out"].view(-1), "out"),
    ):
        with pytest.raises(exc.BackendUnsupported, match="alias") as refused:
            launch(a=rows_of, **{name: twin})
        assert repr(name) in str(refused.value) and repr(other) in str(refused.value)

    # Outside the guard: the tensor that a host ``if`` selects is no argument
    # of the kernel, so the guard cannot name the destination of
    # ``gated_selected``, and a config that names a panel for it is refused.
    kernel, args = _selected_bind()
    with cute_epilogue.gb300_render_target():
        selected = kernel._bind_isolated(args).config_spec
        assert selected.tcgen05.grouped_worklist_program
        assert not selected.tcgen05.grouped_named_mn_panel_supported
        with pytest.raises(exc.InvalidConfig, match="tcgen05_l2_swizzle_size"):
            selected.normalized_config(
                wp.worklist_config("mn", tcgen05_l2_swizzle_size=8)
            )


@functools.cache
def _guarded_window_code(model: str) -> str:
    """``gated_saved_window`` in M,N with a panel of eight column tiles, the
    program behind the launch guard: one render of each device model per
    module, the GB300 one on the module's bind (``_window``)."""
    require_cute_codegen()
    panel = wp.worklist_config("mn", tcgen05_l2_swizzle_size=8)
    if model == "gb300":
        with cute_epilogue.gb300_render_target():
            return _window("gated_saved_window").to_code(
                panel, output_origin_lines=False
            )
    with _device_model(model):
        return wp.gated_saved_window._bind_isolated(_window_args()).to_code(
            panel, output_origin_lines=False
        )


@pytest.mark.parametrize("model", ["gb300", "b200"])
def test_guarded_panel_launch_keeps_the_tensors_its_guard_measures(model: str) -> None:
    """The guard measures the tensors a launch passes, and the kernel
    addresses them from sizes it was compiled with: a span says what the
    kernel touches only for a tensor whose layout the launch has compared
    with the bound one.  The launcher does that ahead of the guard for every
    tensor the guard names: for the operands and the layout as for every
    device worklist, and for the destination, the buffer and the field by
    the lanes' record (``test_launch_keeps_the_tensors_the_lanes_address``).
    So a shortened buffer is refused as that, by name, also where its bytes
    are some of the rows', and so are a destination of another element type
    or of other strides and a field of another shape.  A buffer of the bound
    layout over bytes of the rows is refused by the lanes' own check of the
    operands, which stands ahead of the guard and compares every pair the
    guard does (a stored tensor with the operands, the layout, the field and
    the other stored tensor): what the guard says of that launch when it is
    asked alone is in
    ``test_program_into_callers_tensors_takes_a_named_panel_behind_the_guard``.

    The plan holds both the guard's list and the lanes' record, and a launch
    refuses a plan whose guard names a tensor it does not keep: one the
    lanes are not recorded to address, or one the guard takes for stored and
    the record for loaded."""
    code = _guarded_window_code(model)
    plans: list[dict[str, Any]] = wrapper_plans(code)
    (group,) = [
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    ]
    (guard,) = _alias_guards(code)
    assert guard["tensor_names"] == ["a", "weight", "offsets", "field", "out", "buffer"]
    assert group["program_tensor_names"] == ["out", "buffer", "field"]
    # Each tensor of the guard is an operand, the layout, or a tensor of the
    # lanes' record that is stored where the guard stores it.
    lanes = dict(
        zip(group["program_tensor_idx"], group["program_tensor_roles"], strict=True)
    )
    kept = {group[key]: "load" for key in ("lhs_idx", "rhs_idx", "layout_idx")} | lanes
    assert [kept[index] == "store" for index in guard["tensor_idx"]] == guard["stored"]

    a, weight, offsets, out = wp.operands(n=512, width=256)
    buffer = torch.empty([4 * 1024 * 512], dtype=a.dtype)
    field = torch.empty([2], dtype=torch.int64)
    named = {
        "a": a,
        "weight": weight,
        "offsets": offsets,
        "out": out,
        "buffer": buffer,
        "field": field,
    }
    _relaunch(code, **named)
    joint = torch.empty(a.numel() + buffer.numel(), dtype=a.dtype)
    rows_of = joint[: a.numel()].view_as(a)
    shared = joint[a.numel() - 64 :]
    for name, other, rows in (
        ("buffer", buffer[:64], a),
        # (the same 64 elements inside the bytes of the rows)
        ("buffer", shared[:64], rows_of),
        ("out", out.float(), a),
        ("out", torch.empty((1024, 512), dtype=a.dtype)[:, ::2], a),
        ("field", field[:1], a),
    ):
        with pytest.raises(
            exc.BackendUnsupported, match=f"{name!r} is not one"
        ) as refused:
            _relaunch(code, **{**named, "a": rows, name: other})
        assert "alias" not in str(refused.value)
    with pytest.raises(
        exc.BackendUnsupported,
        match="'buffer' overlaps the contraction's packed rows",
    ):
        _relaunch(code, **{**named, "a": rows_of, "buffer": shared[: buffer.numel()]})

    # A record without the field, and one in which the lanes load the buffer.
    record = (
        "program_tensor_names",
        "program_tensor_idx",
        "program_tensor_roles",
        "program_tensor_layouts",
    )
    without_field = {key: group[key][:2] for key in record}
    buffer_loaded = {"program_tensor_roles": ["store", "load", "load"]}
    args = [
        named[name]
        for _index, name in sorted(
            zip(guard["tensor_idx"], guard["tensor_names"], strict=True)
        )
    ]
    for changed in (without_field, buffer_loaded):
        altered = [{**plan, **changed} if plan is group else plan for plan in plans]
        with pytest.raises(
            exc.BackendUnsupported, match="invalid worklist program plan"
        ):
            marshal_grouped_raw_launch(altered, args)


def test_guarded_panel_takes_the_mixed_rows() -> None:
    """The mixed order of a group's row tiles goes wherever the panel it
    reorders goes, so a program into callers' tensors takes it behind the
    same guard.  A config that names it with the panel renders the panel's
    code with the two statements of the mixed order and the guard's plan of
    the panel alone, and launches on the bound tensors; without a panel it
    is refused, as for every worklist.  No default and no seed names it."""
    require_cute_codegen()
    bound = _window("gated_saved_window")
    panel = _guarded_window_code("gb300")
    config = wp.worklist_config(
        "mn", tcgen05_l2_swizzle_size=8, tcgen05_grouped_mixed_rows=True
    )
    with cute_epilogue.gb300_render_target():
        code = bound.to_code(config, output_origin_lines=False)
        with pytest.raises(exc.InvalidConfig, match="names a panel"):
            bound.config_spec.normalized_config(
                wp.worklist_config("mn", tcgen05_grouped_mixed_rows=True)
            )
    added = [line for line in code.splitlines() if line not in panel.splitlines()]
    assert len(added) == 2 and "tcgen05_grouped_mixed_m_clusters" in added[0]
    assert [line for line in panel.splitlines() if line not in code.splitlines()] == []
    assert _alias_guards(code) == _alias_guards(panel) != []
    a, weight, offsets, out = wp.operands(n=512, width=256)
    _relaunch(
        code,
        a=a,
        weight=weight,
        offsets=offsets,
        out=out,
        buffer=torch.empty([4 * 1024 * 512], dtype=a.dtype),
        field=torch.empty([2], dtype=torch.int64),
    )
    spec = bound.config_spec
    assert not any(
        "tcgen05_grouped_mixed_rows" in seed.config
        for seed in (spec.default_config(), *spec.compiler_seed_configs)
    )


def test_guarded_panel_is_named_where_the_reach_is_proven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The panel behind the guard is added to a bind whose tensors are all
    proven to lie within the reach of its row indices, like every panel the
    commit below adds.  With the field's two elements 2**31 apart the bind
    is the one it had: the program stays (an N,M lane holds it) on N,M seeds
    alone, no fact offers a panel, and a config that names one, with or
    without the mixed rows, is refused where it is normalized by the text
    such a config had; handed to the planner as if normalization had passed
    it, it is refused where it is compiled.  The worklist's own order keeps
    its program there, in both orientations."""
    require_cute_codegen()
    panel = wp.worklist_config("mn", tcgen05_l2_swizzle_size=8)
    mixed = wp.worklist_config(
        "mn", tcgen05_l2_swizzle_size=8, tcgen05_grouped_mixed_rows=True
    )
    near = _window("gated_saved_window").config_spec.tcgen05
    assert near.grouped_worklist_index_reach_proven
    assert near.grouped_named_mn_panel_supported
    # The field reports its two elements 2**31 apart: a tensor of the kernel
    # past the reach of 32-bit row indices.
    args = list(_window_args())
    args[5] = apart(torch.empty([2], dtype=torch.int64), 1 << 31)
    with cute_epilogue.gb300_render_target():
        bound = wp.gated_saved_window._bind_isolated(tuple(args))
        spec = bound.config_spec
        facts = spec.tcgen05
        assert facts.grouped_worklist_program
        assert not facts.grouped_worklist_index_reach_proven
        assert not facts.grouped_named_mn_panel_supported
        assert not facts.grouped_program_mn_panel_supported
        assert {
            seed.config.get("tcgen05_grouped_worklist_orientation", "nm")
            for seed in spec.compiler_seed_configs
        } == {"nm"}
        for config in (panel, mixed):
            with pytest.raises(exc.InvalidConfig, match="tcgen05_l2_swizzle_size>1"):
                spec.normalized_config(config)
        for orientation in ("nm", "mn"):
            code = bound.to_code(
                wp.worklist_config(orientation), output_origin_lines=False
            )
            assert wp.WORKLIST_PROGRAM in code
            assert "tcgen05_grouped_panel" not in code and _alias_guards(code) == []
        monkeypatch.setattr(facts, "grouped_worklist_index_reach_proven", True)
        monkeypatch.setattr(facts, "grouped_named_mn_panel_supported", True)
        with pytest.raises(exc.BackendUnsupported, match="device MN panel raster"):
            bound.to_code(spec.normalized_config(panel))
        with pytest.raises(exc.BackendUnsupported, match="reach of its row indices"):
            bound.to_code(spec.normalized_config(mixed))


def test_guarded_program_on_transposed_weights_gains_the_panel_seeds() -> None:
    """On the transposed view of stored weights a worklist with a panel to
    name is seeded one config in panels of eight column tiles for each of
    its M,N tiles (level with the pure worklist there).  A program into
    callers' tensors has that panel behind the guard, so it gains those
    seeds, and such a seed renders with the guard's plan."""
    require_cute_codegen()
    a, _, offsets, out = wp.operands(n=512, width=256)
    weight = torch.empty((4, 128, 512), dtype=a.dtype).transpose(1, 2)
    operands = (
        a,
        weight,
        offsets,
        out,
        torch.empty([4 * 1024 * 512], dtype=a.dtype),
        torch.empty([2], dtype=torch.int64),
        "swiglu",
        "idiom",
    )

    def tile(seed: helion.Config) -> tuple[object, object]:
        return (
            seed.get("tcgen05_grouped_worklist_source_m_tile"),
            seed.get("tcgen05_grouped_worklist_mma_n"),
        )

    with cute_epilogue.gb300_render_target():
        bound = wp.gated_saved_window._bind_isolated(operands)
        seeds = bound.config_spec.compiler_seed_configs
        panelled = [
            seed for seed in seeds if seed.get("tcgen05_l2_swizzle_size", 1) > 1
        ]
        assert {seed["tcgen05_l2_swizzle_size"] for seed in panelled} == {8}
        assert sorted(map(tile, panelled)) == sorted(
            {
                tile(seed)
                for seed in seeds
                if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
            }
        )
        # Where they stand: each directly behind the ``cluster_n=1`` seeds of
        # its tile, ahead of the tile's other variants and of the later
        # tiles.  The seeds without a panel keep their order around them: the
        # first seed of every M,N tile still leads the M,N seeds, in front of
        # every panel, and the default names none.
        mn = [
            seed
            for seed in seeds
            if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        ]
        leaders = mn[: len(panelled)]
        assert sorted(map(tile, leaders)) == sorted(map(tile, panelled))
        assert not any(seed in panelled for seed in leaders)
        for seed in panelled:
            ahead = seeds[seeds.index(seed) - 1]
            assert tile(ahead) == tile(seed)
            assert (ahead["tcgen05_cluster_n"], ahead["tcgen05_c_stages"]) == (1, 2)
        default = bound.config_spec.default_config()
        assert default.get("tcgen05_l2_swizzle_size", 1) == 1
        code = bound.to_code(panelled[0], output_origin_lines=False)
    assert "cute.nvgpu.OperandMajorMode.MN" in code and "tcgen05_grouped_panel" in code
    (guard,) = _alias_guards(code)
    assert guard["tensor_names"] == ["a", "weight", "offsets", "field", "out", "buffer"]
    assert guard["stored"] == [False, False, False, False, True, True]


def test_arguments_that_overlap_are_a_binding_without_the_guarded_panel() -> None:
    """A call's arguments reach the guard's plan only through a binding whose
    disjointness facts they share.  Arguments that overlap, as views of one
    storage or as the same bytes behind another, are a binding of their own,
    in which the buffer is not proved apart from the rows: it has no program
    (the planner declines a destination in an operand's memory), so no named
    panel, and a config that names one is refused where the binding compiles
    it."""
    require_cute_codegen()
    a, weight, offsets, out = wp.operands(n=512, width=256)
    elements = 4 * 1024 * 512
    field = torch.empty([2], dtype=torch.int64)
    joint = torch.empty(a.numel() + elements, dtype=a.dtype)
    rows_of = joint[: a.numel()].view_as(a)
    inside = slice(a.numel() - 64, a.numel() - 64 + elements)
    with cute_epilogue.gb300_render_target():
        apart = wp.gated_saved_window.bind(
            (
                rows_of,
                weight,
                offsets,
                out,
                torch.empty([elements], dtype=a.dtype),
                field,
                "swiglu",
            )
        )
        assert apart.config_spec.tcgen05.grouped_named_mn_panel_supported
        for buffer in (joint[inside], torch.from_dlpack(joint)[inside]):
            meeting = wp.gated_saved_window.bind(
                (rows_of, weight, offsets, out, buffer, field, "swiglu")
            )
            assert meeting is not apart
            assert not meeting.config_spec.tcgen05.grouped_worklist_program
            assert not meeting.config_spec.tcgen05.grouped_named_mn_panel_supported
            with pytest.raises(exc.InvalidConfig, match="tcgen05_l2_swizzle_size"):
                meeting.to_code(
                    wp.worklist_config("mn", tcgen05_l2_swizzle_size=8),
                    output_origin_lines=False,
                )


# Elements the buffers of the device test hold beside 1,024 rows, and the
# fields a kernel reads there, in the source's 16-byte units of eight
# elements:
# - the buffer's first element, a place inside a unit (which the source's
#   division rounds down), and the last place at which every row fits;
# - eight elements further on, where the last eight elements of row 1,023 lie
#   past the buffer's end, and a place that holds 1,000 rows of the stored
#   product and not 1,024;
# - 32 elements ahead of the buffer, and 40 ahead by a field that is not a
#   whole unit (-70 // 16 is -5; a division that rounds toward zero says -4):
#   the first elements of the worklist's first row then lie ahead of the
#   buffer, and those of row 17 do not;
# - 2**32 elements, which is element 0 in the 32 bits of the source's rows,
#   and 32 elements less than 2**39, which is 32 ahead of the buffer there;
# - 2**31 and 2**30 elements: in 32 bits, as far ahead of the buffer as a
#   place can be, and far past its end;
# - 1,030 rows of elements: the place at which a row 1,030 rows ahead of the
#   operand's first row is the buffer's first.
_SLACK = 4096
_FIELDS = (
    0,
    4108,
    2 * _SLACK,
    2 * _SLACK + 16,
    2 * (_SLACK + 24 * 640),
    -64,
    -70,
    1 << 33,
    (1 << 40) - 64,
    1 << 32,
    1 << 31,
    2 * 1030 * 640,
)


def _window_elements(
    field: torch.Tensor, rows: tuple[int, int], pitch: int, elements: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The index the source computes for every element of ``rows`` (the
    first, and one past the last) of a window, and which of them lie inside
    a buffer of ``elements``: the source's expression in torch, on the
    device, with the 32-bit rows and columns of the kernels of this module."""
    base = (field[0] // 16) * 8
    row = torch.arange(*rows, dtype=torch.int32, device=field.device)
    column = torch.arange(pitch, dtype=torch.int32, device=field.device)
    flat = base + row[:, None] * pitch + column
    assert flat.dtype == torch.int32
    return flat.long(), (flat >= 0) & (flat < elements)


# Tables whose groups run past the 1,024 rows of the packed operand: a group
# across its last row (the last four of its eight rows lie behind it), and a
# group that runs six rows past it with one of ten rows wholly behind it.
_BEHIND = ([0, 0, 0, 1020, 1028], [0, 500, 500, 1030, 1040])
# Tables whose groups start ahead of the packed operand: one row ahead of its
# first row and nothing else; a group across its first row (six of its eight
# rows lie ahead of it); and groups wholly ahead of it (four rows, and as many
# as the row loop has) with a group across the first row behind them.
_AHEAD = ([-1, 0, 0, 0, 0], [-6, 2, 2, 300, 300], [-1030, -1026, -1026, -2, 3])
# Tables whose values leave the 32 bits of the source's row indices, which
# hold their low 32 bits: 2**32 rows from row 0 are no row of the source, and
# the second table's groups are rows -2 to 2 and rows 3 to 8.
_NARROWED = (
    [0, 1 << 32, 1 << 32, 1 << 32, 1 << 32],
    [
        (1 << 32) - 2,
        (1 << 32) + 3,
        (1 << 32) + 3,
        (1 << 32) + 9,
        (1 << 32) + 9,
    ],
)


# 3 cases: the store of a window in both orientations, each of which keeps
# the rows ahead of its operand and behind it, and in M,N on two epilogue
# warp groups, each of which walks its own subtiles in either walk (a case
# compiles the plain worklist and its kernel; the gate as a kernel is the
# module's).
@pytest.mark.cuda
@pytest.mark.parametrize(("orientation", "groups"), [("mn", 1), ("nm", 1), ("mn", 2)])
def test_rows_of_a_flat_buffer_are_the_sources_elements_on_device(
    orientation: str, groups: int
) -> None:
    """With the saved product in rows of a flat buffer, at the place a field
    holds when the kernel runs, the kernel stores the elements the source
    does, wherever the field points: an element whose index (the source's
    expression, in the source's integers) lies inside the buffer is stored
    there, any other is not stored, and nothing beside the buffer is
    written.  The gate stores bit for bit what it does with a tensor of
    those elements.

    The store also runs tables whose groups start ahead of the packed
    operand (``_AHEAD``) or run past it (``_BEHIND``): a row ahead of the
    operand's first row or behind its last is stored where its index lies
    inside the buffer, as the program of the zeros the source's masked
    gather reads there, and the tensor of the gate, which has the operand's
    rows, gets none of it.  The rows of a table whose values leave 32 bits
    (``_NARROWED``) are those of the values' low 32 bits, which the
    source's row indices hold."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    plain = _device_kernels(orientation)[0]
    gate_rows = _gate_rows()
    windowed = _program_kernel("gated_saved_window", orientation, groups)
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    offsets = torch.tensor(_OFFSETS[0], device=DEVICE)
    # Both kernels get the same layout: the plain worklist's prologue narrows
    # an entry to the 32 bits of the source's row indices, as the program's
    # does.
    field = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    value = torch.empty((rows, n), dtype=a.dtype, device=DEVICE)
    gate_expected = torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE)
    gate_actual = torch.empty_like(gate_expected)
    # The buffer the gate stores into lies between two guards.
    guarded = torch.empty(3 * _SLACK + rows * n, dtype=a.dtype, device=DEVICE)
    saved = guarded[_SLACK : 2 * _SLACK + rows * n]

    def launch() -> None:
        plain(a, weight, offsets, value)
        gate_rows(value, gate_expected, "swiglu")
        windowed(a, weight, offsets, gate_actual, saved, field, "swiglu")

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    places: collections.Counter[tuple[bool, bool]] = collections.Counter()
    ahead = behind = 0
    for position in _FIELDS:
        for table in (*_OFFSETS, *_BEHIND, *_AHEAD, *_NARROWED):
            # The source's rows: its groups lie end to end, and none has
            # more rows than the row loop.
            entries = [_wrap32(entry) for entry in table]
            assert all(
                0 <= end - start <= rows for start, end in itertools.pairwise(entries)
            )
            offsets.copy_(torch.tensor(table, device=DEVICE))
            field[0] = position
            a.neg_()
            value.zero_()
            for destination in (gate_actual, guarded):
                destination.fill_(_SENTINEL)
            low, high = entries[0], entries[-1]
            flat, inside = _window_elements(field, (low, high), n, saved.numel())
            if high > low:
                places[bool(inside.all()), bool(inside.any())] += 1
            graph.replay()
            case = (position, table)
            owned = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
            owned[max(low, 0) : max(min(high, rows), 0)] = True
            assert torch.equal(
                gate_actual[owned].view(torch.int16),
                gate_expected[owned].view(torch.int16),
            ), case
            assert (gate_actual[~owned] == _SENTINEL).all(), case
            # The saved product: gate columns in one half of a row, up
            # columns in the other, each element where the source's index
            # of it lies inside the buffer; the guards and every other
            # element of the buffer as they were.
            halves = value.reshape(rows, n // 16, 2, 8).permute(0, 2, 1, 3)
            halves = halves.reshape(rows, n)
            # A row the operand does not have, ahead of its first row or
            # behind its last, is the product of the zeros the source's
            # masked gather reads.
            row = torch.arange(low, high, device=DEVICE)
            held = (row >= 0) & (row < rows)
            stored = halves.new_zeros((high - low, n))
            stored[held] = halves[row[held]]
            ahead += int(inside[row < 0].sum())
            behind += int(inside[row >= rows].sum())
            expected = torch.full_like(guarded, _SENTINEL)
            expected[_SLACK + flat[inside]] = stored[inside]
            differing = (guarded.view(torch.int16) != expected.view(torch.int16)).sum()
            assert differing == 0, (*case, int(differing))
    # Windows inside their buffers (the walk without a test of an index,
    # where the tile's group ends inside the operand), partly outside them
    # and wholly outside: of the 108 pairs of a field and a table that has
    # rows; 715,912 elements of rows ahead of the operand are stored, in 20
    # of the 48 pairs with such rows, and 37,480 elements of rows behind it,
    # in 12 of the 24.
    assert places == {(True, True): 33, (False, True): 51, (False, False): 24}
    assert (ahead, behind) == (715912, 37480)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_program_names_the_type_of_its_layout(
    orientation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device worklist loads an entry of its layout by the width of the
    launch's type and converts it to the type of its bind (KNOWN_GAPS.md,
    ``cute-grouped-launch-reads-offsets-of-another-integer-type``). A program
    had no worklist before it had this one, so every worklist of a program
    names the type of its bind's layout, the N,M tile on a shallow ring too,
    and its launch on a layout of another type is refused by name."""
    plans = wrapper_plans(_gated(orientation))
    (group,) = (plan for plan in plans if "layout_idx" in plan)
    position = group["layout_idx"]
    held = CuteLaunchDescriptor.of(plans).held_layouts
    assert held == ((position, group["device_layout_dtype"]),)
    offsets = wp.operands()[2]
    launch = marshalled_launch(monkeypatch)
    assert launch(plans, (*(None,) * position, offsets))
    with pytest.raises(
        exc.BackendUnsupported,
        match="has the element type torch.int32, and its kernel was compiled for",
    ):
        launch(plans, (*(None,) * position, offsets.to(torch.int32)))


def test_a_program_of_mn_lanes_alone_has_no_worklist_where_no_bind_is_held() -> None:
    """The planner asks of a bind what the heuristic asks before it seeds an
    M,N tile: that the bind is held. Under 64-bit row indices none is, so a
    program whose lanes are M,N lanes alone has no seed there and is no
    worklist: the kernel keeps the default and the seeds it has without the
    planner, and no worklist kernel is left without a seed that renders it.
    The same program under 32-bit row indices is one."""
    arguments = wp.operands(width=256)
    with cute_epilogue.gb300_render_target():
        held = wp.near_pairs._bind_isolated(arguments).config_spec
        assert held.tcgen05.grouped_worklist_program
        assert held.compiler_seed_configs and all(
            _mn(seed) for seed in held.compiler_seed_configs
        )
        wide = helion.kernel(
            wp.near_pairs.fn, **(_SETTINGS | {"index_dtype": torch.int64})
        )
        spec = wide._bind_isolated(arguments).config_spec
    assert not spec.tcgen05.grouped_worklist_program
    decline = spec.tcgen05.epilogue_decline
    assert decline is not None and decline.code == "E-LIMIT"
    assert (
        "in the M,N orientation alone, which has no seed where the bind is not held"
        in decline.message
    )
    assert not any(
        seed.get("tcgen05_grouped_mode") for seed in spec.compiler_seed_configs
    )


def test_every_seed_of_a_small_program_is_a_worklist() -> None:
    """At 256 packed rows the heuristic lists flat collective seeds beside a
    plain worklist's. No lowering but the worklist takes a program's split,
    so a program's list keeps none of them: every seed is a worklist of a
    tile its lanes hold, and the default, the first of them, renders the
    program."""
    require_cute_codegen()
    with cute_epilogue.gb300_render_target():
        bound = wp.gated._bind_isolated((*wp.operands(rows=256, width=256), "swiglu"))
        spec = bound.config_spec
        assert spec.tcgen05.grouped_worklist_program
        seeds = list(spec.compiler_seed_configs)
        assert seeds
        tiles = spec.tcgen05.grouped_worklist_program_tiles
        for seed in seeds:
            assert seed.get("tcgen05_grouped_mode") == "worklist_nm"
            assert tcgen05_worklist_program_tile(seed) in tiles
        default = spec.default_config()
        assert default.get("tcgen05_grouped_mode") == "worklist_nm"
        assert wp.WORKLIST_PROGRAM in bound.to_code(default, output_origin_lines=False)


def test_an_instruction_the_scalar_lowering_refuses_is_no_lane_instruction() -> None:
    """The lanes compute an instruction over single lanes that is pure scalar
    arithmetic with one result. Two such instructions stay with the scalar
    lowering: one with a read-write constraint, which that lowering refuses
    by name, and one without an input, which has no operand to compute on."""
    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    value.meta["val"] = torch.empty(4)

    def instruction(asm: str, constraints: str, operands: list[torch.fx.Node]):
        node = graph.call_function(
            hl.inline_asm_elementwise,
            (asm, constraints, operands, torch.float32, True, 1),
        )
        node.meta["val"] = torch.empty(4)
        return fragment_epilogue._lane_instruction_operands(node)

    assert instruction("add.f32 $0, $1, $1;", "=f,f", [value]) == (value,)
    assert instruction("add.f32 $0, $0, $1;", "+f,f", [value]) is None
    assert instruction("mov.b32 $0, 42;", "=r", []) is None


def test_a_programs_seed_list_keeps_worklists_of_its_tiles_alone() -> None:
    """The filter itself, on a list a builder could hand it: a flat
    collective seed (no worklist mode), a worklist of a tile the lanes
    hold and one of a tile they do not. Only the second is a seed of the
    program, whatever the order."""
    flat = helion.Config.from_dict({"block_sizes": [64, 64, 64]})
    held = helion.Config.from_dict(
        {"tcgen05_grouped_mode": "worklist_nm", "tcgen05_cluster_m": 2}
    )
    other = helion.Config.from_dict(
        {"tcgen05_grouped_mode": "worklist_nm", "tcgen05_cluster_m": 1}
    )
    tiles = frozenset({tcgen05_worklist_program_tile(held)})
    assert tcgen05_worklist_program_tile(other) not in tiles
    for seeds in ([flat, held, other], [other, held, flat]):
        assert _tcgen05_grouped_program_seeds(seeds, tiles) == [held]
    assert _tcgen05_grouped_program_seeds([flat], tiles) == []


@_once
def _panelled_window(panel: int, mixed: bool = False) -> helion.Kernel:
    """``gated_saved_window`` in M,N with a panel of ``panel`` column tiles
    (1: the worklist's own order, the kernel
    ``test_rows_of_a_flat_buffer_are_the_sources_elements_on_device`` compiles),
    its row tiles in the ``mixed`` order or the panel's own: one compile of
    each per module."""
    if panel == 1:
        assert not mixed
        return _program_kernel("gated_saved_window", "mn")
    options: dict[str, object] = {"tcgen05_l2_swizzle_size": panel}
    if mixed:
        options["tcgen05_grouped_mixed_rows"] = True
    return helion.kernel(
        wp.gated_saved_window.fn,
        config=wp.worklist_config("mn", **options),
        **_SETTINGS,
    )


@pytest.mark.cuda
def test_panel_keeps_a_program_into_callers_tensors_on_device() -> None:
    """A named panel only reorders a group's tiles, and its mixed rows
    reorder them once more: the gate stored into a caller's tensor and the
    saved product stored into a window of a caller's flat buffer are, bit for
    bit and byte for byte, what the worklist's own order stores, under the
    panel and under the panel with its rows in the mixed order.  640 columns
    are three column tiles, the last one partial.  The mixed order differs
    from the panel's own where a group has three row tiles or more: the
    group of 727 rows (three, walked 0, 2, 1) and, in one table more, a
    group of all 1,024 rows (four, walked 0, 2, 1, 3).
    (What a buffer that shares bytes with the launch's loads meets is in
    ``test_program_into_callers_tensors_takes_a_named_panel_behind_the_guard``.)"""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 640, 128
    generator = torch.Generator(device=DEVICE).manual_seed(37)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    weight = torch.randn((4, n, k), generator=generator, device=DEVICE) * 0.25
    weight = weight.bfloat16()
    field = torch.tensor([2 * 2048, 0], dtype=torch.int64, device=DEVICE)
    # The worklist's own order, the panel, the panel with mixed rows.
    orders = ((1, False), (2, False), (2, True))
    gates = [torch.empty((rows, n // 2), dtype=a.dtype, device=DEVICE) for _ in orders]
    saved = [
        torch.empty(_SLACK + rows * n, dtype=a.dtype, device=DEVICE) for _ in orders
    ]
    assert [grouped_mixed_row_tile(at, 3) for at in range(3)] == [0, 2, 1]
    assert [grouped_mixed_row_tile(at, 4) for at in range(4)] == [0, 2, 1, 3]
    stored = 0
    for table in (*_OFFSETS, [0, 1024, 1024, 1024, 1024]):
        offsets = torch.tensor(table, device=DEVICE)
        for order, gate, buffer in zip(orders, gates, saved, strict=True):
            gate.fill_(_SENTINEL)
            buffer.fill_(_SENTINEL)
            _panelled_window(*order)(a, weight, offsets, gate, buffer, field, "swiglu")
        for other in (1, 2):
            assert torch.equal(
                gates[0].view(torch.int16), gates[other].view(torch.int16)
            )
            assert torch.equal(
                saved[0].view(torch.int16), saved[other].view(torch.int16)
            )
        stored += int((saved[1] != _SENTINEL).sum())
    assert stored >= (700 + 1024 + 983 + 1024) * n


@_once
def _fresh_saved(panel: int) -> helion.Kernel:
    """``gated_saved_fresh`` in M,N on 256-column tiles (the tile of
    transposed weights) with a panel of ``panel`` column tiles (1: the
    worklist's own order): one compile of each per module."""
    options: dict[str, object] = {
        "tcgen05_grouped_worklist_mma_n": 256,
        "tcgen05_ab_stages": 6,
    }
    if panel > 1:
        options["tcgen05_l2_swizzle_size"] = panel
    return helion.kernel(
        wp.gated_saved_fresh.fn,
        config=wp.worklist_config("mn", **options),
        **_SETTINGS,
    )


# 2 cases: one panel of every column tile, and two panels, whose second
# walks the row tiles backwards.
@pytest.mark.cuda
@pytest.mark.parametrize("panel", [32, 2])
def test_panel_on_transposed_weights_keeps_a_fresh_program_on_device(
    panel: int,
) -> None:
    """A named panel only reorders a group's tiles: on the transposed view
    of stored weights, the program that stores the gate and the product it
    gates into two tensors of its own stores, bit for bit, what it stores in
    the worklist's order.  768 columns are three column tiles."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    rows, n, k = 1024, 768, 128
    generator = torch.Generator(device=DEVICE).manual_seed(31)
    a = torch.randn((rows, k), generator=generator, device=DEVICE).bfloat16()
    stored = torch.randn((4, k, n), generator=generator, device=DEVICE) * 0.25
    weight = stored.bfloat16().transpose(1, 2)
    assert not weight.is_contiguous()
    for table in _OFFSETS:
        offsets = torch.tensor(table, device=DEVICE)
        expected = _fresh_saved(1)(a, weight, offsets, "swiglu")
        actual = _fresh_saved(panel)(a, weight, offsets, "swiglu")
        owned = slice(table[0], table[-1])
        for mine, theirs in zip(actual, expected, strict=True):
            assert torch.equal(
                mine[owned].view(torch.int16), theirs[owned].view(torch.int16)
            )
    assert all(part[owned].float().abs().max() > 1.0e-3 for part in expected)
