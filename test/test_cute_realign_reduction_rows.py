"""``cute_realign_reduction_rows``: a rolled reduction's row loop on the
16-byte packet grid of its row, for rows that start off a packet boundary.
The pass that splits a chunk's statements by its whole-chunk predicate, on
hand-written bodies run on a small memory model beside the body as it was;
the knob on the search surface, its normalization and its witnesses; and
the code of a kernel.  ``test_cute_realign_reduction_rows_cuda.py`` checks
the values on a GPU.
"""

from __future__ import annotations

import ast
import textwrap
from types import SimpleNamespace

import pytest
import torch

import helion
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.row_lookahead import stage_row_lookahead
from helion._compiler.cute.whole_chunk_arms import whole_chunk_arms
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.off_grid_row_kernels import ROW_CONFIG
from helion._testing.off_grid_row_kernels import doubled_rows_in_place
from helion._testing.off_grid_row_kernels import half_row_sums
from helion._testing.off_grid_row_kernels import negated_rows_then_sums
from helion._testing.off_grid_row_kernels import placed_row_sums
from helion._testing.off_grid_row_kernels import row_argmax
from helion._testing.off_grid_row_kernels import row_sums
from helion._testing.off_grid_row_kernels import rows_into_two_planes
from helion._testing.off_grid_row_kernels import scaled_row_sums
from helion._testing.off_grid_row_kernels import selected_rows_magnitudes
import helion.language as hl

pytestmark = pytest.mark.cpu_only

KEY = "cute_realign_reduction_rows"

# One thread's walk of a row of ``N`` elements that starts ``shift`` elements
# past a packet boundary, in chunks of four lanes: the statements the
# emitter writes for a shifted row.  A packet is four elements at an offset
# that is a multiple of four from the tensor's start (the model checks it).
_BODY = """
acc = 0.0
for offset in range(0, N + 3, 4):
    base = offset - shift
    packet = cute.arch.load(x.iterator + row + base if base >= 0 and base + 3 < N else x.iterator + 0, PACKET)
    reduction_grid_chunk_full_0 = base >= 0 and base + 3 < N
    values = []
    for lane in cutlass.range_constexpr(4):
        index = base + cutlass.Int32(lane)
        mask = index >= 0 and index < N
        a = (packet[lane] if reduction_grid_chunk_full_0 else (x.iterator + row + index).load()) if mask else 0.0
        value = a * 2.0
        values.append(value)
        if not reduction_grid_chunk_full_0 and mask:
            (out.iterator + row + index).store(value)
        acc = acc + (value if mask else 0.0)
    if reduction_grid_chunk_full_0:
        _cute_store_u16_vec(out.iterator + row + base, values)
"""


class _Pointer:
    def __init__(self, values: list[float], stats: dict[str, int], offset: int = 0):
        self.values, self.stats, self.offset = values, stats, offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.values, self.stats, self.offset + int(offset))

    def load(self) -> float:
        self.stats["loads"] += 1
        return self.values[self.offset]

    def store(self, value: float) -> None:
        self.stats["stores"] += 1
        self.values[self.offset] = value

    def packet(self) -> list[float]:
        assert self.offset % 4 == 0, "a packet off its boundary"
        self.stats["packets"] += 1
        return self.values[self.offset : self.offset + 4]

    def store_packet(self, values: list[float]) -> None:
        assert self.offset % 4 == 0 and len(values) == 4, "a packet off its boundary"
        self.stats["packet stores"] += 1
        self.values[self.offset : self.offset + 4] = values


def _run(
    body: list[ast.stmt], shift: int, length: int
) -> tuple[list[float], float, dict]:
    """``body`` on a row of ``length`` elements that starts at element
    ``8 + shift`` of its tensors: ``(out, acc, access counts)``."""
    stats = dict.fromkeys(("loads", "packets", "stores", "packet stores"), 0)
    out = [-1.0] * 40
    names: dict[str, object] = {
        "cutlass": SimpleNamespace(Int32=int, range_constexpr=range),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(load=lambda pointer, _kind: pointer.packet())
        ),
        "_cute_store_u16_vec": lambda pointer, values: pointer.store_packet(values),
        "PACKET": None,
        "x": SimpleNamespace(iterator=_Pointer([float(i) for i in range(40)], stats)),
        "out": SimpleNamespace(iterator=_Pointer(out, stats)),
        "row": 8 + shift,
        "shift": shift,
        "N": length,
    }
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, "<arms>", "exec"), names)
    return out, float(names["acc"]), stats  # type: ignore[arg-type]


def _parsed(source: str = _BODY) -> list[ast.stmt]:
    return ast.parse(source).body


def _text(statements: list[ast.stmt]) -> str:
    return ast.unparse(ast.Module(body=statements, type_ignores=[]))


def _lookahead(definition: ast.FunctionDef) -> None:
    """``stage_row_lookahead`` (``cute_row_lookahead_stages=1``, the pass the
    pipeline runs behind this one) on a kernel of one block of 32 threads
    whose ``x`` and ``out`` are apart."""
    stage_row_lookahead(
        definition,
        thread_block_dims=(32, 1, 1),
        tensors=frozenset({"x", "out"}),
        proven_disjoint_tensor_pairs={frozenset({"x", "out"})},
        constexpr_values={},
        uniform_names=frozenset(),
        footprint=lambda definition: (0, 0),
        smem_budget=232448,
        smem_per_sm=233472,
        declared_blocks=2,
        hinted_copies=False,
    )


def test_the_row_lookahead_refuses_a_shifted_rows_loop_whole_or_in_arms() -> None:
    """The loop of a shifted row loads its packet at the row's address or,
    where the chunk is not whole, at the tensor's start: an address that is
    not affine in the trip.  The row lookahead, which the pipeline runs
    behind this pass (``test_cute_pass_pipeline.py`` pins the order),
    refuses the loop for that with or without the arms, so the two keys on
    one such kernel are refused with the lookahead's reason and no loop is
    staged around arms."""
    body = textwrap.indent(
        _BODY.replace("range(0, N + 3, 4)", "range(0, 20, 4)")
        .replace("< N", "< 16")
        .replace("PACKET", "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"),
        "    ",
    )
    refusal = "cute_row_lookahead_stages=1 requires each staged packet's address"
    for arms in (False, True):
        (definition,) = ast.parse("def kernel(x, out, row, shift):" + body).body
        assert isinstance(definition, ast.FunctionDef)
        if arms:
            before = ast.unparse(definition)
            definition.body = whole_chunk_arms(definition.body)
            assert ast.unparse(definition) != before
        with pytest.raises(exc.InvalidConfig, match=refusal):
            _lookahead(definition)


# Twelve runs of a memory model in Python (milliseconds, nothing compiled).
# ``shift``: every phase of the model's packet of four, which decides how
# many elements the row's first chunk holds.  ``length``: a row of whole
# packets, one that ends one element into a packet and one that ends two in,
# which with the shift decide whether the last chunk is whole, partial or
# empty.  Each pair is another split of the row into its two ends and its
# whole chunks, so the product is the grid.
@pytest.mark.parametrize("shift", [0, 1, 2, 3])
@pytest.mark.parametrize("length", [8, 13, 22])
def test_a_chunk_runs_whole_or_by_element_and_stores_the_same(
    shift: int, length: int
) -> None:
    """The statements behind the predicate run under it: packets where the
    chunk lies inside the row, elements at the row's two ends.  The stored
    values and the sum are those of the statements as they were, and no
    element outside the row is touched."""
    body = whole_chunk_arms(_parsed())
    (loop,) = (stmt for stmt in body if isinstance(stmt, ast.For))
    switch = loop.body[-1]
    assert isinstance(switch, ast.If)
    assert ast.unparse(switch.test) == "reduction_grid_chunk_full_0"
    whole, by_element = _text(switch.body), _text(switch.orelse)
    # The whole copy selects nothing and loads no element; the other one
    # reads no packet.
    assert "mask" not in whole and ".load()" not in whole and " if " not in whole
    assert "_cute_store_u16_vec(" in whole and ".store(" not in whole
    assert "packet[" not in by_element and "_cute_store_u16_vec" not in by_element
    assert ".load()" in by_element and "if mask" in by_element
    expected, expected_acc, before = _run(_parsed(), shift, length)
    actual, actual_acc, after = _run(body, shift, length)
    assert actual == expected and actual_acc == expected_acc
    row = 8 + shift
    assert actual[row : row + length] == [2.0 * i for i in range(row, row + length)]
    assert all(value == -1.0 for value in actual[:row] + actual[row + length :])
    # The packets, the element loads and both kinds of stores are the ones
    # the selects chose.
    assert after == before


def test_an_element_mask_is_folded_only_where_the_predicate_implies_it() -> None:
    """``index >= 0 and index < N`` is true in the whole copy because the
    predicate holds ``base >= 0`` and ``base + 3 < N`` and the V-loop has
    four lanes.  A predicate that bounds fewer lanes, another extent, or a
    base that is bound again behind the predicate proves nothing: the mask
    stays, and the copies still run the right statements."""
    for old, new in [
        (
            "reduction_grid_chunk_full_0 = base >= 0 and base + 3 < N",
            "reduction_grid_chunk_full_0 = base >= 0 and base + 2 < N",
        ),
        (
            "reduction_grid_chunk_full_0 = base >= 0 and base + 3 < N",
            "reduction_grid_chunk_full_0 = base >= 0 and base + 3 < M",
        ),
        ("    values = []", "    values = []\n    base = base + 0"),
    ]:
        source = _BODY.replace(old, new, 1)
        assert source != _BODY
        body = whole_chunk_arms(_parsed(source))
        (loop,) = (stmt for stmt in body if isinstance(stmt, ast.For))
        switch = loop.body[-1]
        assert isinstance(switch, ast.If), new
        assert "mask = index >= 0 and index < N" in _text(switch.body), new
        if "base = base + 0" in source:
            # (the model's names; the other variants are no valid loops)
            for shift in (0, 3):
                assert _run(body, shift, 13) == _run(_parsed(), shift, 13)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A reduce across threads behind the predicate: threads that take
        # the other copy would not join it.
        (
            "    if reduction_grid_chunk_full_0:\n",
            (
                "    acc = cute.arch.warp_reduction_sum(acc)\n"
                "    if reduction_grid_chunk_full_0:\n"
            ),
        ),
        # A predicate that reads memory is no value of the chunk's names.
        (
            "= base >= 0 and base + 3 < N\n",
            "= base >= 0 and (x.iterator + 0).load() < N\n",
        ),
        # A name another pass made.
        ("reduction_grid_chunk_full_0", "chunk_is_full"),
        # The predicate bound a second time behind its binding.
        (
            "    if reduction_grid_chunk_full_0:\n",
            "    reduction_grid_chunk_full_0 = False\n    if reduction_grid_chunk_full_0:\n",
        ),
        # A list bound ahead of the predicate, which both copies would fill.
        (
            "    reduction_grid_chunk_full_0 = base >= 0 and base + 3 < N\n    values = []\n",
            "    values = []\n    reduction_grid_chunk_full_0 = base >= 0 and base + 3 < N\n",
        ),
    ],
    ids=[
        "a cross-thread reduce",
        "a predicate that loads",
        "another name",
        "bound twice",
        "an outer list",
    ],
)
def test_other_statements_stay_as_they_are(old: str, new: str) -> None:
    source = _BODY.replace(old, new)
    assert source != _BODY
    assert _text(whole_chunk_arms(_parsed(source))) == _text(_parsed(source))


def test_the_knob_is_offered_by_structure_and_read_off_on_the_grid() -> None:
    """A kernel with a reduction that may roll along a tensor's rows has
    the field at every shape (one search space, one structural
    fingerprint).  Rows of 4003 bf16 start off a packet boundary: the first
    compiler seeds that roll the reduction carry knob-on witnesses.  Rows
    of 4000 start on the grid: the normalization reads the knob off (a
    config tuned at another shape, which names it on, stays valid and
    renders the knob-off code) and no seed carries a witness."""
    with mock_cuda_unavailable(), cpu_render_target():
        off = cpu_bind(scaled_row_sums, _args(4003))
        on = cpu_bind(scaled_row_sums, _args(4000))
        for bound in (off, on):
            assert KEY in bound.config_spec._flat_fields()
            assert bound.config_spec.cute_rolled_reduction_row_blocks
        assert (
            off.config_spec.structural_fingerprint()
            == on.config_spec.structural_fingerprint()
        )
        assert off.config_spec.cute_off_grid_reduction_row_blocks
        (group,) = (g for g in off.config_spec.compiler_coverage_groups if g.key == KEY)
        assert group.witnesses
        assert all(witness.value is True for witness in group.witnesses)
        assert not on.config_spec.cute_off_grid_reduction_row_blocks
        (group,) = (g for g in on.config_spec.compiler_coverage_groups if g.key == KEY)
        assert not group.witnesses
        plain = helion.Config(**ROW_CONFIG)
        on.config_spec.normalize(plain)
        for value in (True, False):
            named = helion.Config(**ROW_CONFIG, **{KEY: value})
            on.config_spec.normalize(named)
            assert named == plain


def test_the_loop_of_an_argmax_is_not_shifted() -> None:
    """A shifted row's first chunk starts ahead of the row: its masked lanes
    hold the identity at indices below every element's, and an argmax breaks
    a tie towards the lower index, so a row that is all ``-inf`` would
    return a position ahead of the row.  The knob is not offered for the
    block of an argmin/argmax, reads as off there, and the loop keeps the
    code as written."""
    args = (torch.zeros(6, 4003),)
    lanes = {**ROW_CONFIG, "cute_vector_widths": [4, 1]}
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(row_argmax, args)
        assert KEY not in bound.config_spec._flat_fields()
        assert not bound.config_spec.cute_rolled_reduction_row_blocks
        assert not bound.config_spec.cute_off_grid_reduction_row_blocks
        plain = helion.Config(**lanes)
        named = helion.Config(**lanes, **{KEY: True})
        bound.config_spec.normalize(plain)
        bound.config_spec.normalize(named)
        assert named == plain
    assert "reduction_row_shift" not in _code(row_argmax, args, **lanes, **{KEY: True})


def test_a_seed_without_lanes_along_the_row_carries_no_witness() -> None:
    """With one element a lane the knob changes nothing (the shifted loop
    needs lanes of a vector width), so such a seed's witness would render
    the seed's own code: every witness's carrier asks for a width along
    the rolled row, and its code is shifted."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(scaled_row_sums, _args(20003))
        (group,) = (
            g for g in bound.config_spec.compiler_coverage_groups if g.key == KEY
        )
        assert group.witnesses
        for witness in group.witnesses:
            config = helion.Config.from_dict(dict(witness.carrier.config) | {KEY: True})
            assert "reduction_row_shift_1" in bound.to_code(config)


def test_a_witness_rolls_one_vector_a_thread() -> None:
    """The lanes of a rolled reduction take the vector width only where it
    divides a thread's elements of a chunk, which a seed of rows off the
    grid has no reason to ask for: a witness's carrier is the seed with its
    chunk at the threads times the width, and its code is shifted.  (Rows
    of 20003 elements: the first seed's 1024 threads take a chunk of 8192.)"""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(scaled_row_sums, _args(20003))
        (group,) = (
            g for g in bound.config_spec.compiler_coverage_groups if g.key == KEY
        )
        witness = group.witnesses[0]
        assert witness.carrier.config["reduction_loops"] == [8192]
        config = helion.Config.from_dict(dict(witness.carrier.config) | {KEY: True})
        assert "reduction_row_shift_1" in bound.to_code(config)
        assert "reduction_row_shift_1" not in bound.to_code(witness.carrier)


def test_a_row_that_loads_packets_through_an_index_keeps_its_loop() -> None:
    """``cute_indexed_packets`` proves a chunk's packets, and that a mask
    along the row is one truth over a chunk, for chunks that start a
    multiple of the packet into the row (``r < 2048`` over lanes 2044 to
    2047).  A shifted row's chunks start elsewhere and straddle 2048, so a
    config that names both knobs keeps the row's loop as written."""
    args = (torch.zeros(5, 3001),)
    lanes = {"cute_vector_widths": [4, 1], "cute_indexed_packets": True}
    plain = _code(half_row_sums, args, **lanes)
    assert "reduction_row_shift" not in plain
    assert _code(half_row_sums, args, **lanes, **{KEY: True}) == plain
    del lanes["cute_indexed_packets"]
    assert "reduction_row_shift" in _code(half_row_sums, args, **lanes, **{KEY: True})


def _args(length: int, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(6, length, dtype=dtype),
        torch.zeros(6, length, dtype=dtype),
    )


def _code(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], **config: object
) -> str:
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(helion.Config(**{**ROW_CONFIG, **config}))
    # (without the lines that quote the kernel's source)
    return "\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("# src[")
    )


def test_rows_off_the_grid_move_whole_packets_on_the_rows_grid() -> None:
    """Rows of 4003 bf16 start three elements apart modulo a packet of
    eight.  As written the loop cannot load a packet (its lanes move single
    elements); shifted by the row's phase, a chunk inside the row loads and
    stores 16-byte packets and the row's ends move by element."""
    plain = _code(scaled_row_sums, _args(4003))
    assert "reduction_row_shift" not in plain
    assert "ir.VectorType.get([8], cutlass.Uint16" not in plain
    code = _code(scaled_row_sums, _args(4003), **{KEY: True})
    # The phase of row ``r`` of a tensor with rows of 4003: ``3 r mod 8``.
    assert (
        "reduction_row_shift_1 = _cute_python_mod(cutlass.Int32(indices_0) * 3, 8)"
        in code
    )
    assert "- reduction_row_shift_1" in code
    assert "range(cutlass.Int32(0), cutlass.Int32(4003 + 7)" in code
    assert code.count("ir.VectorType.get([8], cutlass.Uint16") == 2
    whole, _, by_element = code.partition("if reduction_grid_chunk_full_1:")[
        2
    ].partition("\n            else:\n")
    assert "_cute_store_u16_vec(" in whole and ".load()" not in whole
    assert "mask_1" not in whole
    assert ".load()" in by_element and "_cute_store_u16_vec(" not in by_element
    assert "if mask_1:" in by_element


def test_an_unversioned_aot_bundle_keeps_the_rows_loop() -> None:
    """An unversioned AOT bundle launches a binding's code for inputs at any
    base residue (``ConfigSpec.unversioned_aot_code``), and a shifted row
    loads packets at the residue the binding proved where its lanes loaded
    single elements; its shift is a call of ``_cute_python_mod`` besides.
    The code such a bundle may hold renders the knob-off code for a config
    that names the knob, and so does a stage of it, which is rendered in an
    environment of its own while the kernel's waits
    (``CompileEnvironment.owners``: a companion root's code is the
    kernel's)."""
    on = helion.Config(**{**ROW_CONFIG, KEY: True})
    off = helion.Config(**ROW_CONFIG)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(scaled_row_sums, _args(4003))
        shifted = bound.to_code(on)
        assert "reduction_row_shift" in shifted and shifted != bound.to_code(off)
        held = cpu_bind(scaled_row_sums, _args(4003))
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        code = held.to_code(on)
        assert "reduction_row_shift" not in code and code == held.to_code(off)
        stage = cpu_bind(scaled_row_sums, _args(4003))
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            staged = stage.to_code(on)
            assert staged == stage.to_code(off)
        assert "reduction_row_shift" not in staged
        assert stage.to_code(on) == shifted


def test_a_roll_that_is_not_shifted_keeps_its_statements() -> None:
    """The whole-chunk arms are for the loops that are shifted, whose
    predicate has a name of its own.  Two rolls that are refused the shift
    and have a whole-chunk predicate without it: code that an unversioned
    AOT bundle may hold, and a tensor stored at two subscripts.  Each
    renders the code it renders without the knob."""
    bf16 = torch.bfloat16
    on = helion.Config(**{**ROW_CONFIG, KEY: True})
    off = helion.Config(**ROW_CONFIG)
    with mock_cuda_unavailable(), cpu_render_target():
        padded = torch.zeros(6, 4008, dtype=bf16)[:, :4003]
        held = cpu_bind(scaled_row_sums, (torch.zeros(6, 4003, dtype=bf16), padded))
        held.config_spec.unversioned_aot_owner = True
        planes = torch.zeros(2, 8, 4008, dtype=bf16)[:, :, :4003]
        stored = cpu_bind(
            rows_into_two_planes, (torch.zeros(8, 4003, dtype=bf16), planes)
        )
        for bound in (held, stored):
            code = bound.to_code(off)
            assert "reduction_chunk_full_" in code
            assert bound.to_code(on) == code


@helion.kernel(backend="cute", static_shapes=True)
def _rows_into_the_row_above(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row's sum, and the row stored into the row above: an index that
    may be negative, which the lane body computes."""
    m, n = x.shape
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(m):
        i = tile_r.begin
        value = x[i, :].to(torch.float32)
        out[i - 1, :] = value.to(out.dtype)
        sums[i] = torch.sum(value, dim=-1)
    return sums


@helion.kernel(backend="cute", static_shapes=True)
def _rows_into_planes_in_a_loop(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Each row's sum, and the row stored into two planes by a loop nested
    in the roll."""
    m, n = x.shape
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(m):
        value = x[tile_r, :].to(torch.float32)
        for p in hl.grid(2):
            dst[p, tile_r, :] = value.to(dst.dtype)
        sums[tile_r] = torch.sum(value, dim=-1)
    return sums


@pytest.mark.parametrize("case", ["above", "nested", "strided"])
def test_a_store_that_is_no_packet_stays_out_of_the_predicate(case: str) -> None:
    """The whole-chunk predicate and the shift stand ahead of the V-loop,
    and a store's row phase joins them only once the store is a packet.  A
    store whose row the lane body addresses (an index that may be negative
    is bound in the V-loop) stays single elements, and so does one in a
    loop nested in the roll, whose variable they would read ahead of the
    loop; such a store gives the loop no shift either, where the input's
    rows load no packet (every other element)."""
    bf16 = torch.bfloat16
    planes = torch.zeros(2, 9, 4003, dtype=bf16)
    if case == "above":
        args = (torch.zeros(6, 4003, dtype=bf16), torch.zeros(6, 4003, dtype=bf16))
        code = _code(_rows_into_the_row_above, args, **{KEY: True})
    elif case == "nested":
        args = (torch.zeros(9, 4003, dtype=bf16), planes)
        code = _code(_rows_into_planes_in_a_loop, args, **{KEY: True})
    else:
        args = (torch.zeros(9, 8006, dtype=bf16)[:, ::2], planes)
        code = _code(_rows_into_planes_in_a_loop, args, **{KEY: True})
        assert "reduction_row_shift_1 = cutlass.Int32(0)\n" in code
        return
    assert "reduction_row_shift" in code
    (predicate,) = [
        line.strip()
        for line in code.splitlines()
        if line.strip().startswith("reduction_grid_chunk_full_1 = ")
    ]
    assert predicate == (
        "reduction_grid_chunk_full_1 = "
        "reduction_lane_base_1 >= 0 and reduction_lane_base_1 + 7 < 4003"
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rows_behind_a_wider_loop(
    x: torch.Tensor, y: torch.Tensor, second: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two root loops of full rows, the second into the middle of rows of
    ``second``: its loop runs on fewer threads than the launch has."""
    first = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        second[s, 4 : y.size(1) + 4] = y[s, :] * 2
    return first, second


def test_a_shifted_row_behind_a_wider_loop_keeps_its_elements_bounds() -> None:
    """A row loop beside a wider root loop masks the threads that the
    launch has in surplus, and plans its chunk mask anew: one bound of the
    chunk's base where the extent is a multiple of the packet.  A shifted
    chunk starts ahead of its row, so its elements keep both bounds and the
    whole-chunk predicate: rows of 130 bf16 in rows of 131 start an element
    off every other row, and a chunk at -1 or at 129 stores inside the row
    alone."""
    bf16 = torch.bfloat16
    args = (
        torch.empty(2, 64, dtype=bf16),
        torch.ones(3, 131, dtype=bf16)[:, :130],
        torch.empty(3, 138, dtype=bf16),
    )
    config = helion.Config(
        block_sizes=[1, 1],
        reduction_loops=[None, 32],
        num_threads=[0, 0, 64, 16],
        cute_vector_widths=[1, 2, 1, 1],
        **{KEY: True},
    )
    with mock_cuda_unavailable(), cpu_render_target():
        code = cpu_bind(_rows_behind_a_wider_loop, args).to_code(config)
    assert "reduction_row_shift_3 = _cute_python_mod(" in code
    surplus = "cutlass.Int32(cute.arch.thread_idx()[0]) < 16"
    assert f"mask_3 = {surplus} and (rindex_3 >= 0 and rindex_3 < 130)" in code
    assert (
        f"reduction_grid_chunk_full_3 = {surplus} and "
        "(reduction_lane_base_3 >= 0 and reduction_lane_base_3 + 1 < 130)"
    ) in code
    assert "and reduction_lane_base_3 < 130\n" not in code


def test_a_row_stored_through_a_tensor_not_proven_apart_keeps_its_loop() -> None:
    """A chunk on the grid loads its packets ahead of its lanes' stores,
    which flush behind them; the loop as written stores a lane's element
    ahead of a later load of it.  So a row loop is shifted only where every
    tensor the kernel stores through is proven apart from the others it
    names, for every call of the code
    (``lane_memory_order.device_ir_stores_stand_alone``): the binding's key
    holds two arguments apart for its own calls and not for the calls that
    nothing holds to it, and one tensor passed as the input and as the
    stored tensor is no pair it proves.  There a config that names the
    knob renders the code it renders without it."""
    on = helion.Config(**{**ROW_CONFIG, KEY: True})
    off = helion.Config(**ROW_CONFIG)
    with mock_cuda_unavailable(), cpu_render_target():
        x = torch.zeros(8, 4003, dtype=torch.bfloat16)
        apart = cpu_bind(negated_rows_then_sums, (x, torch.zeros_like(x)))
        shifted = apart.to_code(on)
        assert "reduction_row_shift" in shifted and shifted != apart.to_code(off)
        # The sum's load of ``x`` stays in the lanes, ahead of the packet
        # store that flushes behind them: the order the proof is for.
        whole = shifted.partition("if reduction_grid_chunk_full_1:")[2].partition(
            "\n            else:\n"
        )[0]
        assert whole.index("x.layout.stride[1])).load()") < whole.index(
            "_cute_store_u16_vec(dst.iterator"
        )
        for name, context in codes_not_held_to_the_storage_facts(apart).items():
            with context():
                code = apart.to_code(on)
                assert "reduction_row_shift" not in code, name
                assert code == apart.to_code(off), name
        same = cpu_bind(negated_rows_then_sums, (x, x))
        code = same.to_code(on)
        assert "reduction_row_shift" not in code and code == same.to_code(off)


def test_a_tensor_stored_at_two_subscripts_keeps_its_rows_loop() -> None:
    """A packet store flushes behind its lanes, and a rolled loop returns
    none of its stores to their lanes once an earlier statement stores
    through the same tensor at another address
    (``demote_reordered_tile_vec_stores``): shifted, the packet of
    ``dst[1]`` would flush behind the masked store of the same elements,
    which the loop as written runs last.  A kernel that reaches a tensor it
    stores through at more than one subscript keeps its rows' loop
    (``device_ir_stores_stand_alone``), whatever its arguments' storage."""
    on = helion.Config(**{**ROW_CONFIG, KEY: True})
    off = helion.Config(**ROW_CONFIG)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(
            rows_into_two_planes,
            (
                torch.zeros(8, 4003, dtype=torch.bfloat16),
                torch.zeros(2, 8, 4003, dtype=torch.bfloat16),
            ),
        )
        code = bound.to_code(on)
        assert "reduction_row_shift" not in code and code == bound.to_code(off)
        # (as written: the two stores of a lane, then its masked store)
        assert "_cute_store_u16_vec(" not in code and code.count(".store(") == 4


@pytest.mark.parametrize("shared", [True, False])
def test_a_coordinate_read_from_the_stored_tensors_memory_keeps_the_rows_loop(
    shared: bool,
) -> None:
    """A rank-zero tensor that a subscript takes as a coordinate is loaded
    by a statement of the lanes, which no load of the device IR names.
    Where it shares the stored tensor's allocation (another row of one
    buffer) that load keeps the loop's packet stores from returning to
    their lanes, and the packet of ``dst`` would flush behind the masked
    store of the same elements.  The stored tensors are held against every
    host tensor the kernel names (``device_ir_stores_stand_alone``), so
    such a kernel keeps its rows' loop; with a selector of its own memory
    the loop is shifted and its first store returns to the lanes."""
    config = {**ROW_CONFIG, "cute_vector_widths": [4, 1]}
    buffer = torch.zeros(9, 4003)
    selector = (
        buffer.view(torch.int32)[8, 0] if shared else torch.zeros((), dtype=torch.int32)
    )
    # (strided, so its rows are off the packet grid and its loads elements)
    x = torch.zeros(2, 8, 8006)[:, :, ::2]
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(selected_rows_magnitudes, (x, selector, buffer[:8]))
        on = bound.to_code(helion.Config(**config, **{KEY: True}))
        off = bound.to_code(helion.Config(**config))
    assert ("reduction_row_shift" in on) == (not shared)
    assert (on == off) == shared
    assert "_cute_store_u32_vec(" not in on


def test_rows_stored_in_place_or_into_the_kernels_own_output_are_shifted() -> None:
    """One tensor loaded and stored through one name is no pair (its
    accesses were ordered before the row's loop was written), and an output
    the kernel allocates is apart from every argument at any call: both
    take the shift, the second also in the code of calls that nothing holds
    to the binding's storage facts."""
    on = helion.Config(**{**ROW_CONFIG, KEY: True})
    with mock_cuda_unavailable(), cpu_render_target():
        in_place = cpu_bind(
            doubled_rows_in_place, (torch.zeros(8, 4003, dtype=torch.bfloat16),)
        )
        assert "reduction_row_shift" in in_place.to_code(on)
        own = cpu_bind(scaled_row_sums, _args(4003))
        shifted = own.to_code(on)
        assert "reduction_row_shift" in shifted
        for name, context in codes_not_held_to_the_storage_facts(own).items():
            with context():
                assert "reduction_row_shift" in own.to_code(on), name


def test_a_row_sum_alone_takes_the_shift_too() -> None:
    code = _code(
        row_sums, (torch.zeros(5, 3001),), **{KEY: True, "cute_vector_widths": [4, 1]}
    )
    assert (
        "reduction_row_shift_1 = _cute_python_mod(cutlass.Int32(indices_0) * 1, 4)"
        in code
    )
    assert "if reduction_grid_chunk_full_1:" in code
    assert "cutlass.Uint32(_unroll_vec_0[reduction_vec_lane_1]).bitcast(" in code


def test_rows_the_wrapper_places_keep_their_loop() -> None:
    """A shifted row's packets are aligned by their tensor's base, which the
    trace proves for the pointer it saw.  The rows of ``placed_row_sums``
    start one bf16 element into their storage in this call and at offset 0
    in the trace,
    and off the grid they loaded single elements at any base: with the knob
    they still do (no access gives the loop a shift), and the rows of the
    kernel's own input load packets."""
    x = torch.zeros(8 * 4003 + 8, dtype=torch.bfloat16)[1:-7].view(8, 4003)
    packet = "ir.VectorType.get([8], cutlass.Uint16"
    placed = _code(placed_row_sums, (x,), **{KEY: True})
    assert packet not in placed and packet not in _code(placed_row_sums, (x,))
    assert "reduction_row_shift_1 = cutlass.Int32(0)" in placed
    assert "v.iterator" in placed and ".load()" in placed
    own = _code(row_sums, (torch.zeros_like(x),), **{KEY: True})
    assert packet in own and "reduction_row_shift_1 = _cute_python_mod(" in own


def test_tensors_of_other_phases_join_the_predicate() -> None:
    """``y`` is a view of rows of 4011 elements: its rows' phase is ``3 r``
    as well; a view of rows of 4012 has phase ``4 r``, which the predicate
    compares with the shift, so a chunk of a row where they differ moves by
    element."""
    x = torch.zeros(6, 4003, dtype=torch.bfloat16)
    same = _code(
        scaled_row_sums,
        (x, torch.zeros(6, 4011, dtype=torch.bfloat16)[:, :4003]),
        **{KEY: True},
    )
    other = _code(
        scaled_row_sums,
        (x, torch.zeros(6, 4012, dtype=torch.bfloat16)[:, :4003]),
        **{KEY: True},
    )
    predicate = "reduction_grid_chunk_full_1 = "
    assert "_cute_python_mod" not in same.partition(predicate)[2].partition("\n")[0]
    line = other.partition(predicate)[2].partition("\n")[0]
    assert (
        "_cute_python_mod(cutlass.Int32(indices_0) * 4, 8) == reduction_row_shift_1"
        in line
    )


def test_rows_on_the_grid_render_the_same_either_way() -> None:
    """A config that names the knob off is the config without it."""
    plain = _code(scaled_row_sums, _args(4000))
    assert _code(scaled_row_sums, _args(4000), **{KEY: False}) == plain


def test_lanes_collected_ahead_of_their_arithmetic_keep_their_selects() -> None:
    """``cute_lane_unroll`` loads the lanes of several trips ahead of their
    arithmetic and collects them in lists around the lane loop.  The loop
    that fills those lists keeps its selects (one list has one length for
    both statement lists); the loop that reads them runs from two."""
    code = _code(
        scaled_row_sums,
        _args(4003),
        **{KEY: True, "reduction_loops": [4096], "cute_lane_unroll": 2},
    )
    loads, _, arithmetic = code.partition("if reduction_grid_chunk_full_1:")
    assert "_lane_unroll_loads_2.append(load)" in loads
    assert " if reduction_grid_chunk_full_1 else " in loads
    assert "_lane_unroll_loads_2.append" not in arithmetic
    assert "_cute_store_u16_vec(" in arithmetic
