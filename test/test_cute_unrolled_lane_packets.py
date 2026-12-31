"""The lanes that the lane unroll issues first, as packets
(``cute_unrolled_lane_packets``).

``helion/_compiler/cute/unrolled_lane_packets.py`` (the pass and the
argument).

CPU: the pass on load phases as ``unroll_lane_loads`` writes them (the runs
it takes and their widths, what it declines, and the lists it fills run as
Python against the element loads'), the knob on the search surface, and
renders of a statistics kernel over the flat elements of an NCHW channel.
GPU (``cuda``): that kernel with the knob on against the knob off, bit for
bit.
"""

from __future__ import annotations

import ast
import operator
import textwrap
import types

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import unrolled_lane_packets
from helion._compiler.cute.cache_policy_loads import CachePolicy
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import kernel_named
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_element_load_hints import assert_same_bits
from helion.autotuner.compiler_coverage import append_compiler_coverage
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


# --------------------------------------------------------------------------
# The pass on load phases
# --------------------------------------------------------------------------


def _tensors(
    *,
    strides: dict[tuple[str, int], int] | None = None,
    alignments: dict[str, int] | None = None,
    dtypes: dict[str, str] | None = None,
    policies: dict[str, CachePolicy | None] | None = None,
) -> unrolled_lane_packets.PacketTensors:
    return unrolled_lane_packets.PacketTensors(
        {("x", 0): 1} if strides is None else strides,
        {"x": 16} if alignments is None else alignments,
        {"x": "cutlass.BFloat16"} if dtypes is None else dtypes,
        policies or {},
    )


def _pack(
    source: str,
    tensors: unrolled_lane_packets.PacketTensors | None = None,
    *,
    rename_groups: dict[str, str] | None = None,
    constexpr_values: dict[str, int] | None = None,
) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = unrolled_lane_packets.pack_unrolled_lane_loads(
        body,
        lambda name: name,
        tensors or _tensors(),
        constexpr_values=constexpr_values or {},
        rename_groups=rename_groups,
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# The channel a CTA takes: an integer the proof knows (a term of the offset
# whose value it did not know to be one would prove nothing by its
# coefficient).
_CHANNEL = "channel = cutlass.Int32(cute.arch.block_idx()[0])\n"


def _phases(lanes: int, body: str, compute: str = "") -> str:
    """A tile loop of 256 elements a trip holding the load phase of
    ``lanes`` lanes with ``body`` and the compute phase that derives its
    names again (``compute`` behind them), behind the binding of the CTA's
    channel."""
    body = textwrap.dedent(body)
    again = "\n".join(
        line for line in body.splitlines() if not line.startswith(("load", "_lane"))
    )
    return (
        _CHANNEL
        + "for offset in range(cutlass.Int32(0), cutlass.Int32(4096), cutlass.Int32(256)):\n"
        "    _lane_unroll_loads_0 = []\n"
        f"    for lane in cutlass.range_constexpr({lanes}):\n"
        + textwrap.indent(body, "        ")
        + f"    for lane in cutlass.range_constexpr({lanes}):\n"
        + textwrap.indent(again, "        ")
        + "\n        load = _lane_unroll_loads_0[lane]\n"
        + textwrap.indent(textwrap.dedent(compute), "        ")
    )


# 16 lanes a thread over the flat (n, h, w) elements of a channel of an
# [N, C, 14, 14] tensor: element ``i`` of the channel at ``(i // 196) *
# (C * 196) + c * 196 + i % 196``.
_FLAT = """\
index = offset + cutlass.Int32(cute.arch.thread_idx()[0]) * 16 + cutlass.Int32(lane)
mask = index < 4096
image = index // 196
at = image * 200704 + channel * 196 + _cute_python_mod(cutlass.Int32(index), cutlass.Int32(196))
load = (x.iterator + cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])).load() if mask else cutlass.BFloat16(0)
_lane_unroll_loads_0.append(load)
"""
_USE = "total = total + cutlass.Float32(load)\n"


def _packets(lanes: int, width: int, body: str, load: str) -> str:
    """The load phase of ``_phases(lanes, body)`` with a packet a run of
    ``width`` lanes, loaded by ``load`` (the compute phase as it was)."""
    statements = textwrap.dedent(body).splitlines()
    (position,) = [
        index for index, line in enumerate(statements) if line.startswith("load")
    ]
    statements[position] = f"lane_packet = {load}"
    statements[position + 1] = (
        f"for lane_element in cutlass.range_constexpr({width}):\n"
        "    _lane_unroll_loads_0.append(cutlass.Uint16(lane_packet[lane_element])"
        ".bitcast(cutlass.BFloat16))"
    )
    source = _phases(lanes, body, _USE)
    phase = f"    for lane in cutlass.range_constexpr({lanes}):\n" + textwrap.indent(
        textwrap.dedent(body), "        "
    )
    assert source.count(phase) == 1
    return source.replace(
        phase,
        f"    for lane_run in cutlass.range_constexpr({lanes // width}):\n"
        f"        lane = lane_run * {width}\n"
        + textwrap.indent("\n".join(statements), "        ")
        + "\n",
        1,
    )


_FLAT_POINTER = "x.iterator + cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])"
# An offset with a load of its own in it (four times an element of ``x``).
_NESTED_LOAD = "(cutlass.Int32(at) + 4 * cutlass.Int32((x.iterator + channel).load()))"


def test_a_run_of_neighbours_is_one_predicated_packet() -> None:
    # 196 is a multiple of 4 and of no 8: runs of four lanes share their
    # image and their mask, and lie one element apart from a multiple of 4.
    assert _pack(_phases(16, _FLAT, _USE)) == _same(
        _packets(
            16,
            4,
            _FLAT,
            f"_cute_load_v8b_if({_FLAT_POINTER}, mask, "
            "ir.VectorType.get([4], cutlass.Uint16.mlir_type))",
        )
    )


def test_the_widest_run_within_one_packet_is_taken() -> None:
    # A row of 256 elements: eight bf16 lanes are one 16-byte packet, and
    # sixteen are two runs of eight.
    row = _FLAT.replace("196", "256").replace("200704", "262144")
    assert _pack(_phases(16, row, _USE)) == _same(
        _packets(
            16,
            8,
            row,
            f"_cute_load_v16b_if({_FLAT_POINTER}, mask, "
            "ir.VectorType.get([8], cutlass.Uint16.mlir_type))",
        )
    )


def test_a_load_without_a_guard_is_a_plain_packet_with_its_tensors_hint() -> None:
    plain = _FLAT.replace(" if mask else cutlass.BFloat16(0)", "")
    assert _pack(_phases(16, plain, _USE)) == _same(
        _packets(
            16,
            4,
            plain,
            f"cute.arch.load({_FLAT_POINTER}, "
            "ir.VectorType.get([4], cutlass.Uint16.mlir_type))",
        )
    )
    hinted = _tensors(policies={"x": CachePolicy(l1_priority="evict_last")})
    assert "level1_eviction_priority='evict_last'" in _pack(
        _phases(16, plain, _USE), hinted
    )
    # A guarded packet carries the hint as its priority.
    assert ", 'evict_last')" in _pack(_phases(16, _FLAT, _USE), hinted)


def test_a_32_bit_tensor_takes_runs_of_its_own_width() -> None:
    # Four fp32 lanes are 16 bytes; eight would be two packets.
    row = _FLAT.replace("196", "256").replace("200704", "262144")
    code = _pack(
        _phases(16, row.replace("BFloat16", "Float32"), _USE),
        _tensors(dtypes={"x": "cutlass.Float32"}),
    )
    assert "for lane_run in cutlass.range_constexpr(4):" in code
    assert "_cute_load_v16b_if(" in code
    assert "cutlass.Uint32(lane_packet[lane_element]).bitcast(cutlass.Float32)" in code


@pytest.mark.parametrize(
    ("change", "tensors"),
    [
        # The lanes a row apart (a channels-last tensor walked along its rows).
        (("x.layout.stride[0])", "x.layout.stride[0]) * 64"), None),
        (None, _tensors(strides={("x", 0): 64})),
        # A stride that is not proven.
        (None, _tensors(strides={})),
        # A base that is not proven aligned to any packet of the lanes.
        (None, _tensors(alignments={})),
        # fp16 lanes have no predicated packet.
        (("BFloat16", "Float16"), _tensors(dtypes={"x": "cutlass.Float16"})),
        # A thread's first lane off every run: neither aligned nor proven
        # to share an image.
        (("thread_idx()[0]) * 16", "thread_idx()[0]) * 3"), None),
        # A divisor that no run divides: lanes of a run in two images.
        (("196", "49"), None),
        # A bound that no run divides: the guard differs within a run.
        (("index < 4096", "index < 4095"), None),
        # A lane read through another load (a gathered coordinate).
        (
            ("image = index // 196", "image = (x.iterator + index).load()"),
            None,
        ),
        # A term of the offset that is no integer arithmetic: the integer
        # conversion of a float's product with 4 is no multiple of 4 (one
        # element for a ``shift`` of 0.25), whatever its coefficient says.
        (("channel * 196", "cutlass.Int32(shift * 4)"), None),
        (("channel * 196", "cutlass.Int32(channel * 0.5) * 8"), None),
        # ... also where the form's terms of it cancel (one element for a
        # ``shift`` of 0.25: 1 - 0).
        (
            (
                "channel * 196",
                "channel * 196 + cutlass.Int32(shift * 4) - 4 * cutlass.Int32(shift)",
            ),
            None,
        ),
        # An Int32 sum that wraps and is widened behind the wrap: the form
        # reads ``at + 2**32``, and lane 0 of the first run lies that far
        # from lane 1.
        (
            (
                "cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])).load()",
                (
                    "(cutlass.Int64(cutlass.Int32(at + 2147483647))"
                    " + cutlass.Int64(2147483649))).load()"
                ),
            ),
            None,
        ),
        # Three additions to the pointer, each sign-extended by itself:
        # their forms sum to ``at + 2**32``, and the last one wraps between
        # lane 0 and lane 1 of the first run.
        (
            (
                "cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])).load()",
                (
                    "cutlass.Int32(2147483647) + cutlass.Int32(2)"
                    " + cutlass.Int32(at + 2147483647)).load()"
                ),
            ),
            None,
        ),
        # A quotient in the address of a guarded load, which the element
        # load's conditional skips where the guard is false and the packet
        # does not.
        (
            (
                "cutlass.Int32(x.layout.stride[0])).load()",
                "cutlass.Int32(x.layout.stride[0]) + 4 * (1 // channel)).load()",
            ),
            None,
        ),
        # ... nor is one of a name the proof does not know to hold an
        # integer.
        (("channel * 196", "rows * 196"), None),
        # A load inside the address of a load: the packet would evaluate it
        # where the guard is false.
        (("cutlass.Int32(at)", _NESTED_LOAD), None),
        # The loaded value read by another statement of the load phase.
        (
            (
                "_lane_unroll_loads_0.append(load)",
                "seen = load\n_lane_unroll_loads_0.append(load)",
            ),
            None,
        ),
        # A packet of the unroll's own (the lead of a guarded branch).
        (
            (".load() if mask else cutlass.BFloat16(0)", ".load()"),
            None,
        ),
    ],
)
def test_a_load_phase_that_is_no_run_of_neighbours_stays(
    change: tuple[str, str] | None,
    tensors: unrolled_lane_packets.PacketTensors | None,
) -> None:
    body = _FLAT
    if change is not None:
        assert change[0] in body
        body = body.replace(*change)
    if change is not None and change[0].startswith(".load() if mask"):
        # (the unroll's predicated packet in place of the element load)
        body = body.replace(
            "(x.iterator + cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])).load()",
            f"_cute_load_v8b_if({_FLAT_POINTER}, mask, "
            "ir.VectorType.get([4], cutlass.Uint16.mlir_type))",
        )
    source = _phases(16, body, _USE)
    assert _pack(source, tensors) == _same(source)


def test_float_terms_that_cancel_are_no_integers_under_any_name() -> None:
    # One element for a ``shift`` of 0.25 (1 - 0), where the form's terms
    # of it cancel.  Without a guard nothing but the offset's own check
    # declines the load, and the integer cast of a name is an integer
    # whatever the name was bound to.
    cancel = "channel * 196 + cutlass.Int32(shift * 4) - 4 * cutlass.Int32(shift)"
    bare = _FLAT.replace(" if mask else cutlass.BFloat16(0)", "")
    named = "scaled = shift * 4\n" + _FLAT.replace(
        "channel * 196",
        "channel * 196 + cutlass.Int32(scaled) - 4 * cutlass.Int32(shift)",
    )
    for body in (
        bare.replace("channel * 196", cancel),
        named,
        named.replace(" if mask else cutlass.BFloat16(0)", ""),
    ):
        source = _phases(16, body, _USE)
        assert _pack(source) == _same(source)


def test_each_addition_to_the_pointer_is_an_offset_of_its_own() -> None:
    # A row of a 2-D tensor: the row's offset, then the column's.
    rows = _FLAT.replace(
        "cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])",
        "cutlass.Int32(channel) * cutlass.Int32(x.layout.stride[0])"
        " + cutlass.Int32(at) * cutlass.Int32(x.layout.stride[1])",
    )
    source = _phases(16, rows, _USE)
    even = _tensors(strides={("x", 0): 256, ("x", 1): 1})
    assert "_cute_load_v8b_if(" in _pack(source, even)
    # Rows of a length that no run divides: the row's offset is no
    # multiple of a run.
    odd = _tensors(strides={("x", 0): 255, ("x", 1): 1})
    assert _pack(source, odd) == _same(source)


def test_an_offset_too_long_for_the_affine_form_keeps_its_element_loads() -> None:
    # Four steps that each sum 64 copies of the one before: 2**24 reads of
    # the first for the form, which reads a binding at every read of its
    # name (and gives up on none of them: the first is 31 levels down).
    def copies(name: str, count: int) -> str:
        if count == 1:
            return name
        half = count // 2
        return f"({copies(name, half)} + {copies(name, count - half)})"

    for count, taken in ((2, True), (64, False)):
        chain = "d0 = channel\n" + "".join(
            f"d{step} = {copies(f'd{step - 1}', count)}\n" for step in range(1, 5)
        )
        body = chain + _FLAT.replace(
            "cutlass.Int32(at) * cutlass.Int32(x.layout.stride[0])",
            "cutlass.Int32(index + d4 * 4)",
        )
        source = _phases(16, body, _USE)
        assert (_pack(source) != _same(source)) == taken


def test_a_load_whose_address_holds_a_load_is_no_load_of_a_phase() -> None:
    # Whatever the proof would say of its offset: a predicated packet
    # evaluates its address for a lane whose guard is false, where the
    # element load's conditional skips it.
    nested = _FLAT.replace("cutlass.Int32(at)", _NESTED_LOAD)
    for body, taken in ((_FLAT, True), (nested, False)):
        (loop,) = (
            statement
            for statement in ast.parse(_phases(16, body, _USE)).body
            if isinstance(statement, ast.For)
        )
        phase = unrolled_lane_packets._phase(loop.body, 1, _tensors(), frozenset())
        assert (phase is not None) == taken


def test_two_runs_of_a_lane_narrower_than_the_first_take_the_narrower() -> None:
    # A row of 6 elements: pairs of lanes never straddle a row (2 divides
    # 6), runs of four do.
    row = _FLAT.replace("196", "6").replace("200704", "6144")
    code = _pack(_phases(16, row, _USE))
    assert "for lane_run in cutlass.range_constexpr(8):" in code
    assert "_cute_load_v4b_if(" in code
    assert "ir.VectorType.get([2], cutlass.Uint16.mlir_type)" in code


def test_a_static_value_is_of_a_name_the_kernel_does_not_bind() -> None:
    shifted = _FLAT.replace("channel * 196", "channel * 196 + shift")
    source = _phases(16, shifted, _USE)
    # A module constant: a multiple of the run.
    assert "_cute_load_v8b_if(" in _pack(source, constexpr_values={"shift": 8})
    assert _pack(source) == _same(source)
    # The host's literal for a name that the kernel binds is not the
    # name's value in the kernel.
    bound = "shift = cutlass.Int32(cute.arch.block_idx()[1])\n" + source
    assert _pack(bound, constexpr_values={"shift": 8}) == _same(bound)


def test_a_definition_read_twice_a_step_is_not_copied_for_every_read() -> None:
    # 24 steps that each read the one before twice: 2**24 copies of the
    # first where an offset is expanded through its bindings.
    chain = "d0 = channel\n" + "".join(
        f"d{step} = d{step - 1} + d{step - 1}\n" for step in range(1, 25)
    )
    body = chain + _FLAT.replace(
        "channel * 196",
        "channel * 196 + _cute_python_mod(cutlass.Int32(d24), cutlass.Int32(64)) * 4",
    )
    assert "_cute_load_v8b_if(" in _pack(_phases(16, body, _USE))


def test_a_phase_whose_names_the_rename_merges_stays() -> None:
    source = _phases(16, _FLAT, _USE)
    assert _pack(source, rename_groups={"image": "row", "row": "row"}) == _same(source)
    assert _pack(source, rename_groups={"other": "row", "row": "row"}) != _same(source)


def test_a_phase_whose_names_the_compute_phase_leaves_alone_stays() -> None:
    # ``image`` would hold the last run's first lane where the element
    # loads left the last lane's: a reader behind the load phase would see
    # another value.
    source = _phases(16, _FLAT, _USE).replace(
        "        image = index // 196\n        at", "        at", 2
    )
    kept = source.replace("        at", "        image = index // 196\n        at", 1)
    assert kept.count("image = index // 196") == 1
    assert _pack(kept) == _same(kept)


def test_a_compute_phase_that_reads_the_load_phases_values_keeps_them() -> None:
    source = _phases(16, _FLAT, _USE)
    # A name of the load phase read ahead of its binding in the compute
    # phase (the value the load phase left).
    early = source.replace(
        "    for lane in cutlass.range_constexpr(16):\n        index =",
        "    for lane in cutlass.range_constexpr(16):\n        seen = image\n        index =",
    )
    assert early.count("seen = image") == 2
    early = early.replace("        seen = image\n", "", 1)
    assert _pack(early) == _same(early)
    # The loaded name bound from somewhere else than its list.
    other = source.replace("load = _lane_unroll_loads_0[lane]", "load = other[lane]")
    assert _pack(other) == _same(other)
    # A compute phase of other lanes, or none behind the load phase.
    fewer = source.replace(
        "    for lane in cutlass.range_constexpr(16):\n        index",
        "    for lane in cutlass.range_constexpr(8):\n        index",
    )
    assert fewer.count("range_constexpr(8)") == 2
    fewer = fewer.replace("range_constexpr(8)", "range_constexpr(16)", 1)
    assert _pack(fewer) == _same(fewer)


def test_a_partial_unroll_packs_inside_its_rolled_loop() -> None:
    # ``cute_lane_unroll`` 8 of 16 lanes: the lane is ``block * 8 + lane_u``.
    body = "lane = lane_blk * 8 + lane_u\n" + _FLAT
    phases = _phases(8, body, _USE).replace("for lane in", "for lane_u in")
    phases = phases.replace(
        "_lane_unroll_loads_0[lane]", "_lane_unroll_loads_0[lane_u]"
    )
    lines = phases.splitlines()
    source = (
        "\n".join(lines[:2])
        + "\n    for lane_blk in range(2):\n"
        + textwrap.indent("\n".join(lines[2:]), "    ")
    )
    code = _pack(source)
    assert "for lane_u_run in cutlass.range_constexpr(2):" in code
    assert "lane_u = lane_u_run * 4\n" in code
    assert code.count("_cute_load_v8b_if(") == 1


class _Pointer:
    """``tensor.iterator + offset`` of a tensor whose element ``i`` holds
    ``i + 1``; a load at or past ``limit`` fails."""

    def __init__(self, limit: int, offset: int = 0) -> None:
        self.limit = limit
        self.offset = offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.limit, self.offset + int(offset))

    def load(self) -> int:
        assert 0 <= self.offset < self.limit, self.offset
        return self.offset + 1


class _Word(int):
    mlir_type = None

    def bitcast(self, _dtype: object) -> int:
        return int(self)


def _lists(code: str, *, limit: int, thread: int) -> list[list[int]]:
    """The loads-first list of every trip of ``code`` run as Python for one
    thread of channel 3, on a tensor of ``limit`` elements."""
    seen: list[list[int]] = []

    def packet(pointer: _Pointer, predicate: object, width: int) -> list[int]:
        # One aligned packet, read only where its predicate holds.
        assert pointer.offset % width == 0, (pointer.offset, width)
        if not predicate:
            return [0] * width
        return [(pointer + lane).load() for lane in range(width)]

    namespace = {
        "cutlass": types.SimpleNamespace(
            range_constexpr=range, Int32=int, BFloat16=int, Uint16=_Word
        ),
        "cute": types.SimpleNamespace(
            arch=types.SimpleNamespace(
                thread_idx=lambda: (thread, 0, 0),
                block_idx=lambda: (3, 0, 0),
                load=lambda pointer, width: packet(pointer, True, width),
            )
        ),
        "ir": types.SimpleNamespace(
            VectorType=types.SimpleNamespace(get=lambda shape, _dtype: shape[0])
        ),
        "_cute_python_mod": operator.mod,
        "_cute_load_v4b_if": packet,
        "_cute_load_v8b_if": packet,
        "_cute_load_v16b_if": packet,
        "x": types.SimpleNamespace(
            iterator=_Pointer(limit), layout=types.SimpleNamespace(stride=(1,))
        ),
        "seen": seen,
    }
    exec(code, namespace)
    return seen


@pytest.mark.parametrize("divisor", [196, 256, 6])
def test_the_packets_fill_the_lists_the_element_loads_fill(divisor: int) -> None:
    body = _FLAT.replace("196", str(divisor)).replace("200704", str(1024 * divisor))
    # 3072 elements a channel of a tensor that ends with channel 3's last:
    # the lanes past them load nothing, and a packet that read past them
    # would fail.
    body = body.replace("4096", "3072")
    limit = (3071 // divisor) * 1024 * divisor + 3 * divisor + 3071 % divisor + 1
    record = "seen.append(list(_lane_unroll_loads_0)) if lane == 15 else None\n"
    source = _phases(16, body, record)
    packed = _pack(source)
    assert packed != _same(source)
    for thread in (0, 5, 15):
        lists = _lists(packed, limit=limit, thread=thread)
        assert lists == _lists(_same(source), limit=limit, thread=thread)
        assert len(lists) == 16 and any(0 in trip for trip in lists)


# --------------------------------------------------------------------------
# The knob and the renders
# --------------------------------------------------------------------------

_N, _C, _HW = 16, 24, 196


@helion.kernel(static_shapes=True)
def _channel_statistics(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per channel of an [N, C, H*W] view of a contiguous NCHW tensor: the
    fp32 sum of its flat (n, h, w) elements and of their squares (the first
    sweep of the better-benchmark BatchNorm ports that take a channel's
    statistics and normalize it in one kernel)."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    total_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    square_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float32)
        squares = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            values = x_flat[index].to(torch.float32)
            total = total + torch.sum(values, dim=0)
            squares = squares + torch.sum(values * values, dim=0)
        total_out[tile_c] = total
        square_out[tile_c] = squares
    return total_out, square_out


@helion.kernel(static_shapes=True)
def _channel_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_channel_statistics`` with its sums in fp64 (which
    ``cute_fixed_point_sums`` takes in integers)."""
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    total_out = torch.empty([channels], dtype=torch.float64, device=x.device)
    square_out = torch.empty([channels], dtype=torch.float64, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float64)
        squares = hl.zeros([tile_c], dtype=torch.float64)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            values = x_flat[index].to(torch.float64)
            total = total + torch.sum(values, dim=0)
            squares = squares + torch.sum(values * values, dim=0)
        total_out[tile_c] = total
        square_out[tile_c] = squares
    return total_out, square_out


@helion.kernel(static_shapes=True)
def _shifted_statistics(x: torch.Tensor, shift: int) -> torch.Tensor:
    """The sums of ``_channel_statistics`` from ``shift`` elements on, with
    a host literal of the parameter's name behind the launch."""
    batch, channels, plane = x.shape
    count = (batch - 1) * plane
    x_flat = x.view(-1)
    total_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(channels):
        total = hl.zeros([tile_c], dtype=torch.float32)
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
                + shift
            )
            total = total + torch.sum(x_flat[index].to(torch.float32), dim=0)
        total_out[tile_c] = total
    shift = 0
    return total_out


@helion.kernel(static_shapes=True)
def _row_sums(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        out[tile_r] = torch.sum(x[tile_r, :].to(torch.float32), dim=1)
    return out


# One channel a CTA of 32 threads; ``lanes`` lanes a thread a trip.
def _config(lanes: int, on: bool = True, **more: object) -> helion.Config:
    return helion.Config(
        block_sizes=[1, 32 * lanes],
        num_threads=[1, 32],
        cute_lane_layouts=["blocked", "blocked"],
        cute_defer_tile_reduce=True,
        cute_lane_unroll=lanes,
        cute_unrolled_lane_packets=on,
        **more,  # type: ignore[arg-type]
    )


def _args(
    device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor]:
    return (torch.empty(_N, _C, _HW, dtype=dtype, device=device),)


def _group(spec: object) -> object:
    (group,) = [
        group
        for group in spec.compiler_coverage_groups  # type: ignore[attr-defined]
        if group.key == "cute_unrolled_lane_packets"
    ]
    return group


def _outcomes(spec: object) -> list[str]:
    """What the search's coverage stage says of each witness of the knob."""
    _rows, outcomes = append_compiler_coverage(
        [],
        spec.create_config_generation(),  # type: ignore[attr-defined]
        cached_configs=list,
        pin=lambda config: None,
    )
    return [
        entry.outcome
        for entry in outcomes
        if entry.mechanism == "cute.unrolled_lane_packets"
    ]


def test_the_knob_is_offered_where_a_load_is_gathered_or_masked() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(_channel_statistics, _args()).config_spec
        assert spec.cute_unrolled_lane_packet_sites
        assert "cute_unrolled_lane_packets" in spec._flat_fields()
        assert spec.default_config().config["cute_unrolled_lane_packets"] is False
        # Its group owns the field (off in the random configs of a search)
        # with no witness: no seed of this kernel unrolls its lanes.
        assert not _group(spec).witnesses  # type: ignore[attr-defined]
        # A plain tile load takes the packets of its vector width: no site,
        # and the knob is rejected.
        other = cpu_bind(
            _row_sums, (torch.empty(8, 256, dtype=torch.bfloat16),)
        ).config_spec
        assert not other.cute_unrolled_lane_packet_sites
        assert "cute_unrolled_lane_packets" not in other._flat_fields()
        with pytest.raises(helion.exc.InvalidConfig, match="requires a load of a bf16"):
            other.normalize({"cute_unrolled_lane_packets": True})
        # fp16 lanes have no predicated packet.
        half = cpu_bind(_channel_statistics, _args(dtype=torch.float16)).config_spec
        assert not half.cute_unrolled_lane_packet_sites


def test_the_witnesses_unroll_runs_of_neighbours_beside_the_integer_sums() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(_channel_moments, _args()).config_spec
        group = _group(spec)
        # The carriers of ``cute_fixed_point_sums`` that unroll a thread's
        # lanes, with the sums in integers and the lanes blocked.
        assert [(entry.key, entry.value) for entry in group.dependencies] == [  # type: ignore[attr-defined]
            ("cute_fixed_point_sums", True)
        ]
        assert group.witnesses  # type: ignore[attr-defined]
        for witness in group.witnesses:  # type: ignore[attr-defined]
            carrier = witness.carrier.config
            assert witness.value is True
            assert carrier["cute_fixed_point_sums"] is True
            assert carrier["cute_lane_unroll"] > 1
            assert set(carrier["cute_lane_layouts"]) == {"blocked"}
            assert carrier.get("cute_unrolled_lane_packets", False) is False
        # Each is a candidate of the search.
        assert _outcomes(spec) == ["added"] * len(group.witnesses)  # type: ignore[attr-defined]


@pytest.mark.parametrize("lanes", [4, 8, 16])
def test_the_channels_lanes_load_as_packets(lanes: int) -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_channel_statistics, _args())
        code = bound.to_code(_config(lanes))
        plain = bound.to_code(_config(lanes, on=False))
    # 196 = 4 * 49: runs of four lanes, a packet of 8 bytes each.
    assert (
        code.count("_cute_load_v8b_if(")
        + code.count("ir.VectorType.get([4], cutlass.Uint16.mlir_type)")
        >= 2
    ), code
    assert f"_run in cutlass.range_constexpr({lanes // 4}):" in code
    assert "_run in cutlass.range_constexpr" not in plain
    assert ".load()" in plain
    # The compute phase reads the lists as it did.
    assert code.count("_lane_unroll_loads_0[") == plain.count("_lane_unroll_loads_0[")


def test_an_unversioned_aot_bundle_loads_the_lanes_one_by_one() -> None:
    # The packets rest on the tensors' base residues, which an unversioned
    # AOT bundle does not key, and load predicated through a helper of
    # ``masked_packet_load``, an import that the bundle's standalone export
    # does not take.  A binding whose code such a bundle may hold renders
    # the knob-off code for a config that names the knob, and so does a
    # stage of one, which is rendered in an environment of its own while
    # the kernel's waits (``CompileEnvironment.owners``: a companion root's
    # code is the kernel's).
    helper = "helion._compiler.cute.masked_packet_load"
    with mock_cuda_unavailable(), forbid_native_compile():
        held = cpu_bind(_channel_statistics, _args())
        plain = held.to_code(_config(4, on=False))
        assert helper in held.to_code(_config(4)) and helper not in plain
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        assert held.to_code(_config(4)) == plain
        stage = cpu_bind(_channel_statistics, _args())
        assert not stage.config_spec.unversioned_aot_code
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            staged = stage.to_code(_config(4))
            assert staged == stage.to_code(_config(4, on=False))
        assert helper not in staged
        assert helper in stage.to_code(_config(4))


def test_a_kernel_named_like_a_packet_helper_loads_the_lanes_one_by_one() -> None:
    # The generated module defines the host function, by the user's name for
    # it, after its imports: in a kernel named as a helper that the packets
    # call, the call would reach the kernel's function.  Such a kernel
    # renders the knob-off code for a config that names the knob.
    helper = "_cute_load_v8b_if"
    with mock_cuda_unavailable(), forbid_native_compile():
        again = cpu_bind(
            kernel_named(_channel_statistics, "_statistics_again"), _args()
        )
        assert f"= {helper}(" in again.to_code(_config(4))
        named = cpu_bind(kernel_named(_channel_statistics, helper), _args())
        code = named.to_code(_config(4))
        assert f"def {helper}(x: torch.Tensor)" in code
        assert f"= {helper}(" not in code
        assert code == named.to_code(_config(4, on=False))
        # ... and so does a kernel named as the module that a packet reads
        # its vector type from.
        typed = cpu_bind(kernel_named(_channel_statistics, "ir"), _args())
        code = typed.to_code(_config(4))
        assert "def ir(x: torch.Tensor" in code and "ir.VectorType" not in code
        assert code == typed.to_code(_config(4, on=False))


def test_a_parameter_the_host_binds_again_is_no_static_value() -> None:
    # The host's last literal for ``shift`` is 0, which is not what the
    # launch passes: the lanes of a run start ``shift`` elements off a
    # multiple of the run.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_shifted_statistics, (*_args(), 3))
        code = bound.to_code(_config(4))
        assert "    shift = 0\n" in code
        assert "_run in cutlass.range_constexpr" not in code
        assert code == bound.to_code(_config(4, on=False))


def test_the_knob_alone_changes_nothing() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_channel_statistics, _args())
        # No load phase without the unroll.
        on = _config(1)
        off = _config(1, on=False)
        assert bound.to_code(on) == bound.to_code(off)


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("lanes", [4, 16])
def test_cuda_the_packets_hold_the_elements(lanes: int) -> None:
    bound = _channel_statistics._bind_isolated(_args(DEVICE))
    packed = bound.compile_config(_config(lanes))
    plain = bound.compile_config(_config(lanes, on=False))
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(_N, _C, _HW, generator=generator).to(torch.bfloat16)
    x[3, 5, 7] = float("inf")
    x[4, 6] = float("nan")
    got = packed(x.to(DEVICE))
    reference = plain(x.to(DEVICE))
    for value, ref in zip(got, reference, strict=True):
        assert_same_bits(value.cpu(), ref.cpu())
    finite = [c for c in range(_C) if c not in (5, 6)]
    values = x.float().permute(1, 0, 2).reshape(_C, -1)
    torch.testing.assert_close(
        got[0].cpu()[finite], values.sum(dim=1)[finite], rtol=1e-4, atol=1e-3
    )
