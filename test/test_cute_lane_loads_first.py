"""Which statements the loads-first lane unroll moves into its load phase.

``unroll_lane_loads`` issues every unrolled lane's loads before the first lane
computes, together with the pure index arithmetic those loads read, which the
compute phase derives again.  A name a lane reads before it assigns it
carries the previous lane's value: its assignment stays in place, and so do
the loads that read it, since a copy in the load phase would leave the last
lane's value where the compute phase reads the carried one.
"""

from __future__ import annotations

import ast
import textwrap
import types

import pytest

from helion._compiler.ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from helion._compiler.ast_read_writes import HELION_VEC_LANE_OF_ATTR
from helion._compiler.cute.unroll_lane_loads import GuardedPackets
from helion._compiler.cute.unroll_lane_loads import _integer_names
from helion._compiler.cute.unroll_lane_loads import unroll_lane_loads

pytestmark = pytest.mark.cpu_only


def _unroll(source: str, *, vloops: bool = False) -> tuple[str, bool]:
    """Unroll the top-level lane loops of ``source`` 4 ways; with ``vloops``,
    the ``for`` loops directly in their bodies are tile V-loops of the lane
    loop (``HELION_VEC_LANE_OF_ATTR``, as a ``VecLaneWrapper`` tags them)."""
    body = ast.parse(textwrap.dedent(source)).body
    for stmt in body:
        if isinstance(stmt, ast.For):
            assert isinstance(stmt.target, ast.Name)
            setattr(stmt, HELION_LANE_LOOP_VAR_ATTR, stmt.target.id)
            for inner in stmt.body if vloops else ():
                if isinstance(inner, ast.For):
                    setattr(inner, HELION_VEC_LANE_OF_ATTR, stmt.target.id)
    new_body, fired = unroll_lane_loads(body, 4, lambda name: name)
    return "\n".join(ast.unparse(stmt) for stmt in new_body), fired


class _Pointer:
    """``tensor.iterator + offset`` over a Python list (``_stores``)."""

    def __init__(self, data: list[int], offset: int = 0) -> None:
        self.data = data
        self.offset = offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.data, self.offset + offset)

    def load(self) -> int:
        return self.data[self.offset]

    def store(self, value: int) -> None:
        self.data[self.offset] = value


def _stores(code: str, **values: int) -> list[int]:
    """What ``code`` stores into ``out`` run as Python, with ``x`` holding
    1, 2, 3, ... and ``values`` bound."""
    out = [0] * 64
    exec(
        code,
        {
            "cutlass": types.SimpleNamespace(range_constexpr=range, Int32=int),
            "x": types.SimpleNamespace(iterator=_Pointer(list(range(1, 65)))),
            "out": types.SimpleNamespace(iterator=_Pointer(out)),
            **values,
        },
    )
    return out


def test_a_load_of_a_loop_carried_value_stays_in_place() -> None:
    # Hoisted with the load that reads it, ``acc = acc + 1`` also stayed in
    # the compute phase: eight increments for four lanes.
    _code, fired = _unroll(
        """
        acc = cutlass.Int32(0)
        for lane in range(4):
            acc = acc + 1
            v = (x.iterator + acc).load()
            (out.iterator + lane).store(v)
        """
    )
    assert not fired


def test_a_v_loop_load_of_a_loop_carried_value_stays_in_place() -> None:
    # The same through the trips of a tile V-loop, a level of its own: copied
    # into the load phase, ``offset = offset + 1`` also ran there, and the
    # compute phase loaded and stored past the 16 elements.
    source = textwrap.dedent(
        """
        offset = base
        for lane in range(4):
            for vec_lane_0 in cutlass.range_constexpr(4):
                offset = offset + 1
                v = (x.iterator + offset).load()
                (out.iterator + offset).store(v)
        """
    )
    code, _fired = _unroll(source, vloops=True)
    assert _stores(code, base=0) == _stores(source, base=0)


def test_a_load_of_lane_arithmetic_moves_with_it() -> None:
    # Over 4 lanes, and over 8 in rolled trips of 4: the index is derived in
    # both phases, the load moves to the first, and the stores stay the
    # original's.
    for lanes in (4, 8):
        source = textwrap.dedent(
            f"""
            for lane in range({lanes}):
                index = base + lane
                v = (x.iterator + index).load()
                (out.iterator + lane).store(v)
            """
        )
        code, fired = _unroll(source)
        assert fired
        assert code.count("index = base + lane") == 2
        assert code.count(".load()") == 1
        assert _stores(code, base=3) == _stores(source, base=3)


_LOAD_READ_BEFORE_IT = """
    for lane in range(LANES):
        acc = acc + v
        v = (x.iterator + lane).load()
        (out.iterator + lane).store(acc)
"""
_INDEX_READ_BEFORE_IT = """
    idx = base
    for lane in range(LANES):
        w = idx * 2
        idx = base + lane + 1
        v = (x.iterator + idx).load()
        (out.iterator + w).store(v)
"""


@pytest.mark.parametrize("lanes", [4, 8])
@pytest.mark.parametrize(
    ("source", "values"),
    [
        (_LOAD_READ_BEFORE_IT, {"acc": 0, "v": 100}),
        (_INDEX_READ_BEFORE_IT, {"base": 0}),
    ],
    ids=["load", "index"],
)
def test_an_assignment_read_before_it_keeps_the_carried_value(
    source: str, values: dict[str, int], lanes: int
) -> None:
    # Lane 0 reads the ``v`` or ``idx`` from before the loop, each later lane
    # the previous lane's.  Moved into the load phase, the assignment left the
    # last lane's value for lane 0 (stores 4, 5, 7, 10 for 100, 101, 103, 106)
    # and, over 8 lanes in two rolled trips of 4, for lane 4.
    source = textwrap.dedent(source).replace("LANES", str(lanes))
    code, _fired = _unroll(source)
    assert _stores(code, **values) == _stores(source, **values)


# --------------------------------------------------------------------------
# The packets that lead a guarded branch
# --------------------------------------------------------------------------

# A sweep that stores along the tile it gathers (a BatchNorm's normalize over
# the flat NCHW elements of a channel): ``affine_vector_io`` gives a lane its
# packets under the guard of its bound, and the element loop to the lanes the
# guard turns away.
_GUARDED_LANES = """
    for tile_offset in range(cutlass.Int32(0), cutlass.Int32(EXTENT), cutlass.Int32(16)):
        for lane in range(4):
            lane_base = tile_offset + cutlass.Int32(lane) * 4
            if GUARD:
                packet = cute.arch.load(POINTER, VECTOR)
                other = cute.arch.load(y.iterator + cutlass.Int32(lane_base), VECTOR, level1_eviction_priority='evict_last')
                values = []
                for vec_lane in cutlass.range_constexpr(4):
                    values.append(cutlass.Uint16(packet[vec_lane]).bitcast(LANE_TYPE) + cutlass.Uint16(other[vec_lane]).bitcast(LANE_TYPE))
                _cute_store_u16_vec(out.iterator + cutlass.Int32(lane_base), values)
            else:
                for vec_lane in cutlass.range_constexpr(4):
                    if lane_base + vec_lane < EXTENT:
                        (out.iterator + cutlass.Int32(lane_base + vec_lane)).store((x.iterator + cutlass.Int32(lane_base + vec_lane)).load() + (y.iterator + cutlass.Int32(lane_base + vec_lane)).load())
"""
_VECTOR = "ir.VectorType.get([4], cutlass.Uint16.mlir_type)"


def _guarded(
    *,
    extent: int = 30,
    guard: str = "lane_base + cutlass.Int32(3) < EXTENT",
    pointer: str = "x.iterator + cutlass.Int32(lane_base)",
    lane_type: str = "cutlass.BFloat16",
) -> str:
    return (
        textwrap.dedent(_GUARDED_LANES)
        .replace("GUARD", guard)
        .replace("POINTER", pointer)
        .replace("VECTOR", _VECTOR)
        .replace("LANE_TYPE", lane_type)
        .replace("EXTENT", str(extent))
    )


_TENSORS = GuardedPackets(frozenset({"x", "y", "out"}))


def _unroll_guarded(
    source: str,
    unroll: int = 4,
    *,
    guarded_packets: GuardedPackets | None = _TENSORS,
    nested: tuple[str, ...] = (),
    forced: tuple[str, ...] = (),
) -> tuple[str, bool]:
    """Unroll the lane loop of ``_GUARDED_LANES`` (the loop in the tile
    loop's body) ``unroll`` ways; ``nested`` names the lane loops nested in
    it, ``forced`` those of them that a cross-lane fold must unroll."""
    body = ast.parse(source).body
    (tile,) = (stmt for stmt in body if isinstance(stmt, ast.For))
    (lanes,) = (stmt for stmt in tile.body if isinstance(stmt, ast.For))
    setattr(lanes, HELION_LANE_LOOP_VAR_ATTR, "lane")
    for node in ast.walk(lanes):
        if isinstance(node, ast.For) and node.target.id in nested:  # type: ignore[union-attr]
            setattr(node, HELION_LANE_LOOP_VAR_ATTR, node.target.id)  # type: ignore[union-attr]
    new_body, fired = unroll_lane_loads(
        body,
        unroll,
        lambda name: name,
        forced_full=forced,
        guarded_packets=guarded_packets,
    )
    return "\n".join(ast.unparse(stmt) for stmt in new_body), fired


class _Bits:
    """A lane's bits, as ``cutlass.Uint16(packet[i]).bitcast(T)`` reads them."""

    mlir_type = None

    def __init__(self, value: int) -> None:
        self.value = value

    def bitcast(self, kind: object) -> int:
        return self.value


class _Memory(_Pointer):
    """A pointer whose loads of a packet read four elements, and fail
    outside the tensor: a packet loaded where its guard is false does."""

    def __add__(self, offset: int) -> _Memory:
        return _Memory(self.data, self.offset + offset)

    def packet(self) -> list[int]:
        if not 0 <= self.offset <= len(self.data) - 4:
            raise IndexError(self.offset)
        return self.data[self.offset : self.offset + 4]


def _run_guarded(code: str, extent: int) -> list[int]:
    """What ``code`` stores into ``out`` run as Python on tensors of
    ``extent`` elements (``x`` holds 1, 2, 3, ..., ``y`` their hundredfold)."""
    out = [0] * extent

    def store(pointer: _Memory, values: list[int]) -> None:
        out[pointer.offset : pointer.offset + 4] = values

    def predicated(
        pointer: _Memory, guard: bool, kind: object, priority: str = ""
    ) -> list[int]:
        return pointer.packet() if guard else [0, 0, 0, 0]

    names = types.SimpleNamespace
    exec(
        code,
        {
            "cutlass": names(
                range_constexpr=range,
                Int32=int,
                Uint16=_Bits,
                BFloat16=None,
                Float16=None,
            ),
            "cute": names(
                arch=names(load=lambda pointer, kind, **hint: pointer.packet())
            ),
            "ir": names(VectorType=names(get=lambda shape, kind: None)),
            "_cute_load_v8b_if": predicated,
            "_cute_store_u16_vec": store,
            "x": names(iterator=_Memory(list(range(1, extent + 1)))),
            "y": names(iterator=_Memory([100 * i for i in range(1, extent + 1)])),
            "out": names(iterator=_Memory(out)),
        },
    )
    return out


def test_the_packets_that_lead_a_guarded_branch_load_first() -> None:
    # 30 elements in tiles of 16, four lanes of four a thread: the last
    # lane of the second tile is partial (its guard is false, its packet
    # would read past the tensor) and runs the element loop.
    source = _guarded()
    code, fired = _unroll_guarded(source)
    assert fired
    load_phase, compute_phase = code.split("for lane in cutlass.range_constexpr(4):")[
        1:
    ]
    # Both packets load in the load phase, predicated on the branch's guard,
    # the second with its cache hint; the branch reads them back.
    guard = "lane_base + cutlass.Int32(3) < 30"
    # (each under a name of the load phase's own: the packet's name is bound
    # under the branch alone, as in the source)
    assert (
        f"_lane_unroll_loads_0_lane = _cute_load_v8b_if(x.iterator + cutlass.Int32(lane_base), {guard}, {_VECTOR})"
        in load_phase
    )
    assert (
        f"_lane_unroll_loads_1_lane = _cute_load_v8b_if(y.iterator + cutlass.Int32(lane_base), {guard}, {_VECTOR}, 'evict_last')"
        in load_phase
    )
    assert "_lane_unroll_loads_0.append(_lane_unroll_loads_0_lane)" in load_phase
    assert "packet = " not in load_phase and "other = " not in load_phase
    assert "store" not in load_phase
    assert "cute.arch.load" not in compute_phase
    assert "packet = _lane_unroll_loads_0[lane]" in compute_phase
    assert "other = _lane_unroll_loads_1[lane]" in compute_phase
    assert f"if {guard}:" in compute_phase
    # The element loop of the lanes the guard turns away stays as it was.
    assert compute_phase.count(".load()") == 2
    assert _run_guarded(code, 30) == _run_guarded(source, 30)
    assert _run_guarded(source, 30)[:2] == [101, 202]


@pytest.mark.parametrize("unroll", [2, 4, 8])
def test_guarded_packets_unroll_in_blocks(unroll: int) -> None:
    # Two lanes at a time keep the lane loop rolled around the two phases.
    source = _guarded(extent=64)
    code, fired = _unroll_guarded(source, unroll)
    assert fired
    assert ("for lane_blk in range(2):" in code) == (unroll == 2)
    assert code.count("_cute_load_v8b_if(") == 2
    assert _run_guarded(code, 64) == _run_guarded(source, 64)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        # The load phase evaluates the guard and the address for a lane whose
        # guard is false.
        ({"guard": "lane_base // step < 7"}, "a quotient by a name"),
        ({"guard": "cutlass.Int32(scale * 2.0) < 7"}, "a converted float"),
        ({"guard": "(x.iterator + cutlass.Int32(lane_base)).load() < 7"}, "a load"),
        (
            {"pointer": "x.iterator + cutlass.Int32(position)"},
            "an address that converts a name no evidence calls an integer",
        ),
        (
            {"pointer": "x.iterator + cutlass.Int32(lane_base) % rows"},
            "a remainder by a name",
        ),
        (
            {
                "pointer": "x.iterator + cutlass.Int32(lane_base) % cutlass.Int32(4294967296)"
            },
            "a remainder by a constant its conversion narrows to zero",
        ),
        # A predicated packet loads global memory: an address of one tensor
        # argument of the kernel.
        ({"pointer": "stage + cutlass.Int32(lane_base)"}, "a pointer of no tensor"),
        (
            {"pointer": "x.iterator + (y.iterator - y.iterator)"},
            "an address of two tensors",
        ),
        # ptxas widens an fp16 lane of a predicated packet from the wrong half.
        ({"lane_type": "cutlass.Float16"}, "fp16 lanes"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_guarded_packets_that_stay_where_they_are(
    change: dict[str, str], why: str
) -> None:
    code, fired = _unroll_guarded(
        "step = 4\nscale = 1.5\nposition = scale * 2.0\nrows = 3\n" + _guarded(**change)
    )
    assert not fired, why
    assert "_cute_load_v8b_if" not in code


def test_a_guarded_packet_behind_another_statement_stays() -> None:
    # Only the packets that lead the branch move: a statement ahead of one
    # may be what its address reads, or a memory effect.
    indent = " " * 12
    source = _guarded().replace(
        f"{indent}other = cute.arch.load(",
        f"{indent}values_ahead = []\n{indent}other = cute.arch.load(",
    )
    assert "values_ahead" in source
    code, fired = _unroll_guarded(source)
    assert fired
    assert code.count("_cute_load_v8b_if(") == 1
    assert "other = cute.arch.load(y.iterator" in code
    assert _run_guarded(code, 30) == _run_guarded(source, 30)


def test_positive_constant_divisors_keep_an_address_defined() -> None:
    # The flat NCHW address of a channel's elements: a quotient and the
    # printer's remainder by the plane, positive constants.
    pointer = (
        "x.iterator + cutlass.Int32(cutlass.Int32(lane_base // 8 * 8 + "
        "_cute_python_mod(cutlass.Int32(lane_base), cutlass.Int32(8))))"
    )
    code, fired = _unroll_guarded(_guarded(pointer=pointer))
    assert fired
    assert f"_lane_unroll_loads_0_lane = _cute_load_v8b_if({pointer}, " in code


def test_integer_names() -> None:
    body = ast.parse(
        textwrap.dedent(
            """
            block = cutlass.Int32(cute.arch.block_idx()[0])
            scale = weights[block]
            twice = block * 2 + 1
            rounded = cutlass.Int32(scale)
            mixed = twice
            for offset in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(16)):
                for lane in cutlass.range_constexpr(4):
                    base = offset + cutlass.Int32(lane) * 4
                    mixed = scale
                    first, second = pair
            for item in items:
                pass
            """
        )
    ).body
    assert _integer_names(body) == {
        "block",
        "twice",
        "rounded",
        "offset",
        "lane",
        "base",
    }


def test_guarded_packets_stay_without_the_kernels_tensors() -> None:
    # A caller that names no tensor arguments (a binding whose code an
    # unversioned AOT bundle may hold: its export takes no predicated-load
    # helper) keeps the packets where they are, and the loop rolled.
    code, fired = _unroll_guarded(_guarded(), guarded_packets=None)
    assert not fired
    assert "_cute_load_v8b_if" not in code
    assert "for lane in range(4):" in code


def test_a_packet_read_outside_its_branch_reads_what_it_read() -> None:
    # ``packet`` is bound ahead of the loop and again under the guard, and
    # read behind the branch and behind the loop.  The load phase binds the
    # lanes' predicated loads to names of its own, so a lane that skips the
    # branch, and the statement behind the loop, read the binding they read
    # in the source: not the last lane's packet, zeros where its guard is
    # false.
    lane_body = " " * 8
    source = (
        f"packet = cute.arch.load(x.iterator, {_VECTOR})\n"
        + _guarded()
        + f"{lane_body}(out.iterator + cutlass.Int32(lane_base)).store("
        "cutlass.Uint16(packet[1]).bitcast(cutlass.BFloat16))\n"
        "(out.iterator + cutlass.Int32(29)).store("
        "cutlass.Uint16(packet[2]).bitcast(cutlass.BFloat16))\n"
    )
    code, fired = _unroll_guarded(source)
    assert fired
    assert code.count("_cute_load_v8b_if(") == 2
    assert "packet = _lane_unroll_loads_0[lane]" in code
    assert _run_guarded(code, 30) == _run_guarded(source, 30)
    # The last tile's last lane is partial: it stores the second element of
    # the lane before's packet of ``x``, and the statement behind the loop
    # the third.
    assert _run_guarded(source, 30)[28:] == [26, 27]


_UNSTORED_BRANCH = """
packet = cute.arch.load(x.iterator, VECTOR)
for tile_offset in range(cutlass.Int32(0), cutlass.Int32(16), cutlass.Int32(16)):
    for lane in range(4):
        lane_base = tile_offset + cutlass.Int32(lane) * 4
        if lane == 1:
            packet = cute.arch.load(x.iterator + cutlass.Int32(lane_base), VECTOR)
        READER
        (out.iterator + cutlass.Int32(lane_base)).store(value)
"""
_FIRST_LANE = "cutlass.Uint16(packet[0]).bitcast(cutlass.BFloat16)"


@pytest.mark.parametrize(
    ("reader", "stored"),
    [
        # A load that reads the packet itself.
        (
            f"value = {_FIRST_LANE} + (y.iterator + cutlass.Int32(lane_base)).load()",
            [101, 505, 905, 1305],
        ),
        # A pure statement that reads it, which a load behind it would pull
        # into the load phase.
        (
            (
                f"where = cutlass.Int32({_FIRST_LANE})\n"
                "        value = (y.iterator + cutlass.Int32(where)).load()"
            ),
            [200, 600, 600, 600],
        ),
    ],
    ids=["load", "pure-statement"],
)
def test_a_load_behind_a_branch_that_reads_its_packet_stays(
    reader: str, stored: list[int]
) -> None:
    # Neither arm of the branch stores, so the planner goes on behind it.
    # The load phase binds the moved packet to a name of its own: a
    # statement that reads the packet's name there would read the binding
    # ahead of the loop for every lane (lane 1 reads its own packet, the
    # lanes behind it lane 1's).
    source = (
        _UNSTORED_BRANCH.strip().replace("READER", reader).replace("VECTOR", _VECTOR)
    )
    code, fired = _unroll_guarded(source)
    assert fired
    assert code.count("_cute_load_v8b_if(") == 1
    assert _run_guarded(source, 16)[::4] == stored
    assert _run_guarded(code, 16) == _run_guarded(source, 16)


def test_integer_names_see_targets_without_store_context() -> None:
    # A generated target may carry Load context: the name it binds from a
    # float is no integer, whatever its other binding.
    source = "for lane in range(4):\n    count = lane * 2\n    count = scale"
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    assert "count" not in _integer_names([loop])
    rebound = loop.body.pop()
    assert isinstance(rebound, ast.Assign)
    assert "count" in _integer_names([loop])
    rebound.targets[0].ctx = ast.Load()  # type: ignore[attr-defined]
    loop.body.append(rebound)
    assert "count" not in _integer_names([loop])


def test_a_guard_that_reads_a_renamed_name_keeps_its_packets() -> None:
    # ``limit_1`` becomes ``limit`` in the final rename: the guard's name is
    # then carried from lane to lane, and the load phase would evaluate it
    # with its value ahead of the loop for every lane.
    lane_body = " " * 8
    source = (
        "limit = 30\nstep = 3\n"
        + _guarded(guard="lane_base + step < limit")
        + f"{lane_body}limit_1 = limit - 4\n"
    )
    tensors = _TENSORS.tensor_names
    for rename, moves in (
        ({}, True),
        ({"other_1": "unrelated"}, True),
        ({"limit_1": "limit"}, False),
        ({"step_1": "step"}, False),
        # The packet's own name: a read of the name it is merged with would
        # read the packet.
        ({"packet_1": "packet"}, False),
    ):
        code, fired = _unroll_guarded(
            source, guarded_packets=GuardedPackets(tensors, rename)
        )
        assert fired is moves, rename
    # Through a pure statement of the lane body that the guard reads, which
    # would move with it.
    source = "limit = 30\n" + _guarded(guard="bound < 30").replace(
        "        if bound < 30:",
        "        bound = lane_base + limit\n        if bound < 30:",
    )
    assert "bound = lane_base + limit" in source
    code, fired = _unroll_guarded(source)
    assert fired
    code, fired = _unroll_guarded(
        source, guarded_packets=GuardedPackets(tensors, {"limit_1": "limit"})
    )
    assert not fired


def test_a_tensor_the_kernel_binds_again_is_no_global_root() -> None:
    # ``x`` is a tensor argument by its name, but the body binds the name
    # again: what its iterator addresses is not known to be global memory.
    # Its packet leads the branch, so the one behind it stays as well.
    code, fired = _unroll_guarded("x = staged\n" + _guarded())
    assert not fired
    assert "_cute_load_v8b_if" not in code


def test_the_knob_declines_a_nest_whose_unroll_would_leave_a_forced_loop() -> None:
    # A lane loop the knob unrolls is not visited again and loses its lane
    # markers, so a loop nested behind its store that a cross-lane fold must
    # unroll would stay rolled, and the fold would reject the config.  The
    # knob declines such a nest, with a guarded packet or with a plain load
    # ahead of the branch, and the forced loop is unrolled as without it.
    lane_body = " " * 8
    nested = (
        f"{lane_body}for inner in range(2):\n"
        f"{lane_body}    (out.iterator + cutlass.Int32(inner)).store(0)\n"
    )
    plain = _guarded().replace(
        f"{lane_body}if lane_base",
        f"{lane_body}first = (x.iterator + cutlass.Int32(lane)).load()\n"
        f"{lane_body}if lane_base",
    )
    assert "first = " in plain
    for source in (_guarded() + nested, plain + nested):
        code, fired = _unroll_guarded(source, nested=("inner",), forced=("inner",))
        assert not fired
        assert "_cute_load_v8b_if" not in code
        assert "_lane_unroll_loads_" not in code
        assert "for lane in range(4):" in code
        assert "for inner in cutlass.range_constexpr(2):" in code
        # Where no fold needs the nested loop, the same nest takes the unroll.
        code, fired = _unroll_guarded(source, nested=("inner",))
        assert fired
        assert code.count("_cute_load_v8b_if(") == 2
        assert "for inner in range(2):" in code
        # Nor does a fold need a nested loop of one trip, which stays rolled
        # without the knob as well.
        single = source.replace("for inner in range(2):", "for inner in range(1):")
        code, fired = _unroll_guarded(single, nested=("inner",), forced=("inner",))
        assert fired
        assert code.count("_cute_load_v8b_if(") == 2
        assert "for inner in range(1):" in code


def test_a_guard_or_an_address_that_a_lane_can_change_keeps_its_packets() -> None:
    # The load phase evaluates a guard and its packets' addresses for every
    # lane ahead of the lanes' statements.  One that reads the counter of a
    # loop that the lane body runs behind it (the value the lane before
    # left), or, through a statement that would move with it, an element of
    # a list that another name writes, may have another value there than at
    # the branch: its packets stay where they are, and the code stores what
    # it stored.
    lane_body = " " * 8

    def aliased(before: str, **forms: str) -> str:
        return (
            "flags = [0]\nalias = flags\n"
            + _guarded(extent=16, **forms).replace(
                f"{lane_body}if ", f"{lane_body}{before}\n{lane_body}if ", 1
            )
            + f"{lane_body}alias[0] = 4\n"
        )

    sources = [
        "vec_lane = 0\n" + _guarded(extent=16, guard="vec_lane == 3"),
        "vec_lane = 0\n" + _guarded(extent=16, pointer="x.iterator + vec_lane * 4"),
        aliased("enabled = flags[0]", guard="enabled"),
        aliased("enabled = (flags if lane > 0 else [0])[0]", guard="enabled"),
        aliased("offset = flags[0]", pointer="x.iterator + offset"),
    ]
    for source in sources:
        code, _fired = _unroll_guarded(source)
        assert "_cute_load_v8b_if" not in code
        assert _run_guarded(code, 16) == _run_guarded(source, 16)
    # A lane loop behind the branch, which the load phase does not run.
    nested = (
        "inner = 0\n"
        + _guarded(extent=16, guard="inner == 1")
        + f"{lane_body}for inner in range(2):\n{lane_body}    pass\n"
    )
    code, _fired = _unroll_guarded(nested, nested=("inner",))
    assert "_cute_load_v8b_if" not in code
    assert _run_guarded(code, 16) == _run_guarded(nested, 16)


def test_a_load_that_reads_a_later_loops_counter_stays() -> None:
    # A loop writes its counter: the load reads what the lane before left.
    source = """
    vec_lane = 0
    for lane in range(4):
        v = (x.iterator + vec_lane).load()
        (out.iterator + lane).store(v)
        for vec_lane in cutlass.range_constexpr(4):
            pass
    """
    code, _fired = _unroll(source)
    plain = textwrap.dedent(source)
    assert _stores(plain)[:4] == [1, 4, 4, 4]
    assert _stores(code) == _stores(plain)


@pytest.mark.parametrize("carrier", ["cutlass.Uint8", "cutlass.Uint64"])
def test_packets_of_other_carriers_stay(carrier: str) -> None:
    # The emitters predicate packets of 16- and 32-bit words alone.
    source = _guarded().replace("cutlass.Uint16.mlir_type", f"{carrier}.mlir_type")
    code, fired = _unroll_guarded(source)
    assert not fired
