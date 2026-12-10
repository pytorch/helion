"""The ``cute_mixed_tile_order`` knob: the order in which the blocks of a
flat grid take its tiles.

Block ``b`` of a flat grid runs tile ``b``; under the knob it runs tile
``(b * s) % n`` of each grid coordinate with ``n`` tiles, ``s`` coprime to
``n`` and near its golden section (``mixed_tile_order``).  Every tile still
runs once, consecutive blocks of a coordinate run tiles far apart, and
nothing else of the kernel changes.  The knob is off by default and no
search sets it, so a saved config renders the code it was tuned with.  The
GPU numerics are at the end of the module.
"""

from __future__ import annotations

import ast
import math
import random
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.backend import Backend
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.mixed_tile_order import assembly_names_block_register
from helion._compiler.cute.mixed_tile_order import check_block_index_readers
from helion._compiler.cute.mixed_tile_order import check_mixed_tile_order
from helion._compiler.cute.mixed_tile_order import mixed_tile_coordinate_expr
from helion._compiler.cute.mixed_tile_order import mixed_tile_stride
from helion._compiler.cute.mixed_tile_order import names_block_register
from helion._compiler.cute.mixed_tile_order import refuse_kernel_generators
from helion._compiler.cute.target_facts import TargetFacts
from helion._compiler.emitter_protocols import KernelGenerator
from helion._compiler.program_id import FlatProgramIDs
from helion._compiler.program_id import PIDInfo
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

# Source checks, in the CPU lane: CUDA hidden and native compilation
# forbidden.  The GPU numerics at the end of the module are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]

_KNOB = "cute_mixed_tile_order"

# -- the step --------------------------------------------------------------------


# Powers of two, multiples of three, primes, a Fibonacci number, a count
# whose rounded product is not coprime to it (20) and the row counts of
# grids of several thousand rows: one case per kind of count.
@pytest.mark.parametrize(
    "count", [5, 6, 7, 8, 13, 20, 64, 97, 384, 1000, 2048, 4096, 24576, 73728]
)
def test_the_step_visits_every_tile_once_and_spreads_them(count: int) -> None:
    stride = mixed_tile_stride(count)
    assert 1 < stride < count and math.gcd(stride, count) == 1
    order = [(block * stride) % count for block in range(count)]
    assert sorted(order) == list(range(count))
    # Near the golden section: no other coprime step is nearer the rounded
    # product, and of two equally near the lower one is taken.
    target = count * (math.sqrt(5.0) - 1.0) / 2.0
    nearest = min(
        (step for step in range(2, count) if math.gcd(step, count) == 1),
        key=lambda step: (abs(step - round(target)), step),
    )
    assert stride == nearest
    if count >= 64:
        # Any 16 consecutive blocks reach every eighth of the range.
        for start in (0, count // 3, count - 16):
            eighths = {8 * tile // count for tile in order[start : start + 16]}
            assert eighths == set(range(8))


def test_the_product_is_rounded_before_the_nearest_coprime_step_is_taken() -> None:
    # 20 tiles: the product is 12.36 and rounds to 12, which shares a factor
    # with 20.  11 and 13 are equally near 12 and the lower one is the step,
    # although 13 is nearer the product itself.
    assert mixed_tile_stride(20) == 11
    # 96 tiles: 59.33 rounds to 59, coprime to 96.
    assert mixed_tile_stride(96) == 59


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4])
def test_a_range_too_short_to_mix_keeps_its_order(count: int) -> None:
    assert mixed_tile_stride(count) == 1
    assert mixed_tile_coordinate_expr("b", count, index_dtype="Int32") == "b"


def test_the_product_is_taken_in_64_bits_where_32_would_overflow() -> None:
    small = mixed_tile_coordinate_expr("b", 24576, index_dtype="cutlass.Int32")
    assert small == f"((b) * {mixed_tile_stride(24576)}) % 24576"
    count = 100_000
    stride = mixed_tile_stride(count)
    assert (count - 1) * stride >= 2**31
    wide = mixed_tile_coordinate_expr("b", count, index_dtype="cutlass.Int32")
    assert wide == f"cutlass.Int32((cutlass.Int64(b) * {stride}) % {count})"


# -- kernels -------------------------------------------------------------------


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _scale_rows(x: torch.Tensor, out: torch.Tensor, count: torch.Tensor) -> None:
    # Twice the rows before ``count``; the rows past it keep their values.
    for r, d in hl.tile([x.size(0), x.size(1)]):
        live = r.index < count[0]
        hl.store(out, [r, d], x[r, d] * 2, extra_mask=live[:, None])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_roots(x: torch.Tensor, out: torch.Tensor, other: torch.Tensor) -> None:
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = x[r, d] * 2
    for r, d in hl.tile([x.size(0), x.size(1)]):
        other[r, d] = x[r, d] + 1


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
)
def _scale_each_row(x: torch.Tensor, out: torch.Tensor, count: torch.Tensor) -> None:
    # One row a tile, fixed in the source: the form ``cute_tiles_per_block`` packs.
    for r, d in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(out, [row, d], x[row, d] * 2, extra_mask=row < count[0])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _block_register(x: torch.Tensor, out: torch.Tensor) -> None:
    # Each element is the index of the block that stored it.
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = hl.inline_asm_elementwise(
            "mov.u32 $0, %ctaid.x;", "=r,r", [x[r, d]], torch.int32, True, 1
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grid_register(x: torch.Tensor, out: torch.Tensor) -> None:
    # Each element is the number of blocks of the launch.
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = hl.inline_asm_elementwise(
            "mov.u32 $0, %nctaid.x;", "=r,r", [x[r, d]], torch.int32, True, 1
        )


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _specialized_sum(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    # Two sizes fixed through their sum: neither is a constant of the
    # kernel's shapes, and the launch is sized with both all the same.
    hl.specialize(x.size(0) + y.size(0))
    for r, d in hl.tile([x.size(0), x.size(1)]):
        out[r, d] = x[r, d] * 2


_ROWS, _WIDTH = 96, 2500
# One row and 1,024 columns per block: 96 by 3 tiles.
_TILES = {
    "block_sizes": [1, 1024],
    "num_threads": [0, 128],
    "cute_vector_widths": [1, 8],
}


def _args(
    rows: int = _ROWS, width: int = _WIDTH
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.zeros(rows, width, dtype=torch.bfloat16)
    count = torch.full([1], rows, dtype=torch.int32)
    return (x, torch.zeros_like(x), count)


def _code(*, rows: int = _ROWS, width: int = _WIDTH, **extra: object) -> str:
    bound = cpu_bind(_scale_rows, _args(rows, width))
    return bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(_TILES | extra))
    )


def _coordinates(code: str) -> dict[str, str]:
    """The assignments of the grid's coordinates, by variable."""
    return {
        line.split(" = ")[0].strip(): line.split(" = ", 1)[1]
        for line in code.splitlines()
        if line.strip().startswith(("pid_0 = ", "pid_1 = "))
    }


def test_the_knob_steps_each_coordinate_and_changes_nothing_else() -> None:
    plain, mixed = _code(), _code(**{_KNOB: True})
    assert plain == _code(**{_KNOB: False})
    before, after = _coordinates(plain), _coordinates(mixed)
    assert set(before) == set(after) == {"pid_0", "pid_1"}
    # 96 rows are stepped; three column tiles are too few to mix.
    stride = mixed_tile_stride(_ROWS)
    assert after["pid_0"] == f"{before['pid_0']} * {stride} % {_ROWS}"
    assert after["pid_1"] == before["pid_1"]
    assert "block_idx()[0]" in before["pid_0"]
    # Every other line of the kernel is the same.
    changed = [
        (a, b)
        for a, b in zip(plain.splitlines(), mixed.splitlines(), strict=True)
        if a != b
    ]
    assert len(changed) == 1 and changed[0][0].strip().startswith("pid_0 = ")
    assert f"({_ROWS * 3},)" in plain.splitlines()[-1]
    assert plain.splitlines()[-1] == mixed.splitlines()[-1]


def test_only_this_backend_steps_the_coordinate() -> None:
    # The hook a flat grid passes its coordinates through is the identity in
    # the base class, and Triton keeps the base's: the code of another
    # backend holds the expression it held before the hook existed.
    assert TritonBackend.flat_tile_coordinate_expr is Backend.flat_tile_coordinate_expr
    assert (
        CuteBackend.flat_tile_coordinate_expr is not Backend.flat_tile_coordinate_expr
    )
    expr = "(pid) % (num_blocks_0)"
    for count in (None, 3, 96):
        linear = Backend.flat_tile_coordinate_expr(
            TritonBackend(), expr, count, index_dtype="tl.int32"
        )
        assert linear is expr


# The second axis has 3 tiles, too few to mix, or 5, stepped by 3.
@pytest.mark.parametrize(("width", "tiles"), [(_WIDTH, 3), (5120, 5)])
def test_the_stepped_coordinates_are_a_bijection_of_the_grid(
    width: int, tiles: int
) -> None:
    # Evaluate the two assignments for every block of the launch.
    after = _coordinates(_code(width=width, **{_KNOB: True}))
    stride = mixed_tile_stride(tiles)
    assert (stride != 1) is (f"* {stride} % {tiles}" in after["pid_1"])
    order = []
    for block in range(_ROWS * tiles):
        scope = {"num_blocks_0": _ROWS}
        values = {}
        for name, source in after.items():
            source = source.replace("cutlass.Int32(cute.arch.block_idx()[0])", "b")
            values[name] = eval(source, {"b": block, **scope})
        order.append((values["pid_0"], values["pid_1"]))
    assert set(order) == {(row, tile) for row in range(_ROWS) for tile in range(tiles)}
    assert len(order) == len(set(order))
    # Each coordinate is stepped on its own: the first block of the second
    # row of blocks runs the first row's tile at the second axis's step.
    assert order[_ROWS] == (0, stride)


def test_packed_tiles_are_stepped_a_block_at_a_time() -> None:
    # ``cute_tiles_per_block``: a block runs four rows on thread sub-groups.
    # The knob steps the 24 blocks, and each still runs four neighbouring rows.
    bound = cpu_bind(_scale_each_row, _args())
    packed = {"block_sizes": [1024], "num_threads": [32], "cute_tiles_per_block": 4}
    codes = [
        bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )
        for config in (packed, packed | {_KNOB: True})
    ]
    before, after = (_coordinates(code) for code in codes)
    blocks = _ROWS // 4
    stride = mixed_tile_stride(blocks)
    head, tail = before["pid_0"].split(" * 4 + ")
    assert "thread_idx()[0]" in tail
    assert after["pid_0"] == f"{head} * {stride} % {blocks} * 4 + {tail}"
    rows = set()
    for block in range(blocks * 3):
        for group in range(4):
            source = after["pid_0"]
            source = source.replace("cutlass.Int32(cute.arch.block_idx()[0])", "b")
            source = source.replace("cutlass.Int32(cute.arch.thread_idx()[0])", "g")
            rows.add(eval(source, {"b": block, "g": group, "num_blocks_0": blocks}))
    assert rows == set(range(_ROWS))


def test_a_dependent_launch_keeps_its_last_wave_under_the_knob() -> None:
    # ``cute_pdl`` releases the next kernel from the blocks of the last wave,
    # which it finds by the block index: the order blocks start in, whatever
    # tiles they run.  The two knobs compose and change disjoint lines.
    # 65,536 one-row blocks: more than one wave of any device.
    pdl = _code(rows=65536, width=64, cute_pdl=True)
    both = _code(rows=65536, width=64, cute_pdl=True, **{_KNOB: True})
    assert "pdl_cta = cutlass.Int32(cute.arch.block_idx()[0])" in pdl
    changed = [
        a.strip()
        for a, b in zip(pdl.splitlines(), both.splitlines(), strict=True)
        if a != b
    ]
    assert len(changed) == 1 and changed[0].startswith("pid_0 = ")


def test_the_knob_is_a_boolean_of_a_flat_grid() -> None:
    bound = cpu_bind(_scale_rows, _args())
    spec = bound.config_spec
    base = spec.default_config().config
    with pytest.raises(exc.InvalidConfig, match=f"{_KNOB} must be a boolean"):
        spec.normalize(helion.Config.from_dict(base | {_KNOB: 1}))
    for value in (False, True):
        normalized = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: value})
        )
        assert normalized.config[_KNOB] is value
    # Absent stays absent: no config gets the knob it did not name.
    assert _KNOB not in spec.normalized_config(helion.Config.from_dict(base)).config
    assert _KNOB not in base
    persistent = base | {_KNOB: True, "pid_type": "persistent_interleaved"}
    with pytest.raises(exc.InvalidConfig, match="requires pid_type='flat'"):
        spec.normalize(helion.Config.from_dict(persistent))
    repaired = dict(persistent)
    spec.normalize(repaired, _fix_invalid=True)
    assert repaired[_KNOB] is False
    # An L2 grouping is another order of the grid, in any spelling of it.
    for grouping in ([2], (2,), 2, [8]):
        grouped = base | {_KNOB: True, "l2_groupings": grouping}
        with pytest.raises(exc.InvalidConfig, match="without an L2 grouping"):
            spec.normalize(helion.Config.from_dict(grouped))
        repaired = dict(grouped)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired[_KNOB] is False
    for grouping in ([1], 1):
        unit = spec.normalized_config(
            helion.Config.from_dict(base | {_KNOB: True, "l2_groupings": grouping})
        )
        assert unit.config[_KNOB] is True


def test_a_search_keeps_the_knob_a_kernel_states_as_an_override() -> None:
    # No search sets the knob; a kernel whose tiles live on two devices
    # states it (``autotune_config_overrides``) and every candidate of its
    # search then has it, on the flat grid it needs.
    overrides = {_KNOB: True}
    bound = cpu_bind(_scale_rows, _args())
    spec = bound.config_spec
    assert len(spec.allowed_pid_types) > 1
    candidates = spec.create_config_generation(overrides=overrides)
    plain = spec.create_config_generation()
    # Seeded draws, and the worker's random state as the test found it.
    state = random.getstate()
    random.seed(20261128)
    try:
        drawn = [candidates.unflatten(candidates.default_flat())]
        drawn += [candidates.random_config() for _ in range(24)]
        control = [plain.random_config() for _ in range(8)]
    finally:
        random.setstate(state)
    for config in drawn:
        assert config.config[_KNOB] is True
        assert config.pid_type == "flat"
        # Neither another pid type nor an L2 grouping is a field of this
        # search, so no candidate has what the knob refuses ...
        assert "l2_groupings" not in config.config
    # ... and the candidates compile (the search's start and three draws).
    for config in drawn[:4]:
        assert "_launcher(" in bound.to_code(config)
    # A search of the same kernel without the override sets it nowhere.
    assert all(_KNOB not in config.config for config in control)


def test_a_kernel_with_several_roots_does_not_take_the_knob() -> None:
    x = torch.zeros(_ROWS, _WIDTH, dtype=torch.bfloat16)
    bound = cpu_bind(_two_roots, (x, torch.zeros_like(x), torch.zeros_like(x)))
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict({"block_sizes": [1, 1024, 1, 1024], _KNOB: True})
    )
    with pytest.raises(exc.BackendUnsupported, match="one flat grid of tiles"):
        bound.to_code(config)


# One case per form of statement the check tells apart: a coordinate's own
# assignment (plain and stepped), a reader in an assignment, in the test of
# an ``if``, in the header of a loop and inside an ``if``'s body, a reader of
# the cluster's index and of the block's place in its cluster (a triple and
# a rank: the two calls that read the registers of that name), another index
# altogether, and the index of a dependent launch's last-wave release under
# both of its names, which is exempt in a dependent launch alone.
@pytest.mark.parametrize(
    ("body", "dependent", "refused"),
    [
        ("pid_0 = cute.arch.block_idx()[0] % 4", False, False),
        ("pid_0 = (cute.arch.block_idx()[0] % 4) * 3 % 5\npid_1 = 0", False, False),
        ("row = cute.arch.block_idx()[0] * 2", False, True),
        ("pid_0 = 1\nif cute.arch.block_idx()[0] == 0:\n    pid_1 = 2", False, True),
        (
            "pid_0 = 1\nfor i in range(cute.arch.block_idx()[0]):\n    pid_1 = i",
            False,
            True,
        ),
        ("if True:\n    pid_1 = cute.arch.block_idx()[0]", False, False),
        ("row = cute.arch.cluster_idx()[0]", False, True),
        ("place = cute.arch.block_in_cluster_idx()[1]", False, True),
        ("if cute.arch.block_idx_in_cluster() == 0:\n    pid_1 = 2", False, True),
        ("x = cute.arch.thread_idx()[0]", False, False),
        (
            "pdl_cta = cute.arch.block_idx()[0] + cute.arch.grid_dim()[0] * 0",
            True,
            False,
        ),
        (
            "pdl_cta_2 = cute.arch.block_idx()[0]\nif pdl_cta_2 >= 4:\n    pass",
            True,
            False,
        ),
        ("pdl_cta = cute.arch.block_idx()[0]", False, True),
    ],
)
def test_a_reader_of_the_block_index_outside_the_coordinates_is_refused(
    body: str, dependent: bool, refused: bool
) -> None:
    indented = "\n".join(f"    {line}" for line in body.splitlines())
    definition = ast.parse(f"def kernel():\n{indented}\n").body[0]
    assert isinstance(definition, ast.FunctionDef)

    def check() -> None:
        check_block_index_readers(
            definition, ["pid_0", "pid_1"], dependent_launch=dependent
        )

    if not refused:
        check()
        return
    with pytest.raises(exc.BackendUnsupported, match="reads the block index"):
        check()


# The registers that say which block a thread is in, and the ones that say
# how large the launch is, which every block and either order agree on.
@pytest.mark.parametrize(
    ("asm", "names"),
    [
        ("mov.u32 $0, %ctaid.x;", True),
        ("mov.u32 $0, %clusterid.y;", True),
        ("add.u32 $0, $1, %cluster_ctaid.x;", True),
        ("mov.u32 $0, %cluster_ctarank;", True),
        ("mov.u32 $0, %nctaid.x;", False),
        ("mov.u32 $0, %nclusterid.x;", False),
        ("mov.u32 $0, %cluster_nctaid.x;", False),
        ("add.rn.f32 $0, $1, $2;", False),
    ],
)
def test_assembly_names_a_block_by_its_registers(asm: str, names: bool) -> None:
    assert names_block_register(asm) is names


def test_assembly_that_reads_the_block_index_does_not_take_the_knob() -> None:
    # The read is in a string no check of the generated code sees.  With
    # 96 row tiles the step is 59 and block 1 would store its index as tile
    # 59's value: other output than the linear order's.
    x = torch.zeros(_ROWS, 64, dtype=torch.int32)
    bound = cpu_bind(_block_register, (x, torch.zeros_like(x)))
    assert bound.host_function is not None
    assert assembly_names_block_register(bound.host_function.device_ir)
    tiles: dict[str, Any] = {"block_sizes": [1, 64]}
    assert "%ctaid.x" in bound.to_code(
        bound.config_spec.normalized_config(helion.Config.from_dict(tiles))
    )
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict(tiles | {_KNOB: True})
    )
    with pytest.raises(exc.BackendUnsupported, match="names a register of the block"):
        bound.to_code(config)
    # The size of the launch is the same for every block: such assembly
    # keeps the knob.
    bound = cpu_bind(_grid_register, (x, torch.zeros_like(x)))
    assert bound.host_function is not None
    assert not assembly_names_block_register(bound.host_function.device_ir)
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict(tiles | {_KNOB: True})
    )
    stepped = _coordinates(bound.to_code(config))["pid_0"]
    assert stepped.endswith(f"* {mixed_tile_stride(_ROWS)} % {_ROWS}")


def test_an_extent_a_specialization_fixes_is_stepped() -> None:
    # The launch is sized with the specialized count (a literal), so the
    # coordinate has a static count to be stepped by, although the size is
    # no constant of the kernel's shapes.
    x = torch.zeros(_ROWS, _WIDTH, dtype=torch.bfloat16)
    y = torch.zeros(7, 3, dtype=torch.bfloat16)
    bound = cpu_bind(_specialized_sum, (x, y, torch.zeros_like(x)))
    codes = [
        bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config.from_dict({"block_sizes": [1, 1024], _KNOB: knob})
            )
        )
        for knob in (False, True)
    ]
    assert all(f"({_ROWS} * " in code.splitlines()[-1] for code in codes)
    before, after = (_coordinates(code) for code in codes)
    assert after["pid_0"] == f"{before['pid_0']} * {mixed_tile_stride(_ROWS)} % {_ROWS}"
    # The columns are counted when the kernel runs: they keep their order.
    assert after["pid_1"] == before["pid_1"]


def _flat_kernel() -> tuple[FlatProgramIDs, ast.FunctionDef]:
    """One flat grid of two coordinates and the kernel that reads them."""
    definition = ast.parse(
        "def kernel():\n"
        "    pid_0 = cute.arch.block_idx()[0] % 4\n"
        "    pid_1 = cute.arch.block_idx()[0] // 4\n"
    ).body[0]
    assert isinstance(definition, ast.FunctionDef)
    pid = FlatProgramIDs(
        pid_info=[PIDInfo("pid_0", "1", "4", 0), PIDInfo("pid_1", "1", "8", 1)]
    )
    return pid, definition


def test_a_launch_a_host_wrapper_plans_does_not_take_the_knob() -> None:
    # The step is a bijection of the tiles on the grid of one block a tile
    # that a flat kernel launches itself; a plan launches a grid of its own.
    pid, definition = _flat_kernel()
    check_mixed_tile_order(pid, definition)
    with pytest.raises(exc.BackendUnsupported, match="a host wrapper plans"):
        check_mixed_tile_order(pid, definition, planned_launch=True)


def test_assembly_of_the_kernel_is_one_more_reader() -> None:
    pid, definition = _flat_kernel()
    with pytest.raises(exc.BackendUnsupported, match="names a register of the block"):
        check_mixed_tile_order(pid, definition, block_register_assembly=True)


def test_a_whole_kernel_generator_does_not_take_the_knob() -> None:
    # A generator returns its kernel ahead of the kernel definition passes
    # and their check, and makes its tiles of the block index by itself:
    # under the knob it would run in the linear order without a word.
    calls: list[helion.Config] = []

    def generate(func: Any, config: helion.Config, *rest: Any) -> ast.Module:
        calls.append(config)
        return ast.Module(body=[], type_ignores=[])

    whole = KernelGenerator("whole", lambda *args: True, generate)
    (refusing,) = refuse_kernel_generators((whole,))
    assert refusing.name == "whole" and refusing.applies is whole.applies
    assert refusing.transform_policy is whole.transform_policy
    plain = helion.Config.from_dict({})
    refusing.generate(None, plain, False, None)  # type: ignore[arg-type]
    assert calls == [plain]
    with pytest.raises(
        exc.BackendUnsupported, match="whole-kernel generator whole emits"
    ):
        refusing.generate(  # type: ignore[arg-type]
            None, helion.Config.from_dict({_KNOB: True}), False, None
        )
    assert calls == [plain]
    # Every generator of the backend refuses it.
    bound = cpu_bind(_scale_rows, _args())
    with bound.env:
        generators = bound.env.backend.kernel_generators()
    assert generators
    for generator in generators:
        with pytest.raises(exc.BackendUnsupported, match=generator.name):
            generator.generate(  # type: ignore[arg-type]
                None, helion.Config.from_dict({_KNOB: True}), False, None
            )


# -- GPU numerics --------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
def test_the_mixed_order_writes_what_the_linear_order_writes() -> None:
    # The same rows in both orders: every live row doubled, the rows past
    # the count untouched, bit for bit the same.
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(_ROWS, _WIDTH, device=DEVICE, generator=generator).to(
        torch.bfloat16
    )
    count = torch.full([1], _ROWS - 5, dtype=torch.int32, device=DEVICE)
    expected = (x * 2).to(torch.bfloat16)
    expected[_ROWS - 5 :] = -7.0
    results = []
    for knob in (False, True):
        out = torch.full_like(x, -7.0)
        bound = _scale_rows.bind((x, out, count))
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict(_TILES | {_KNOB: knob})
        )
        bound.compile_config(config)(x, out, count)
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        results.append(out)
    assert torch.equal(results[0], results[1])
