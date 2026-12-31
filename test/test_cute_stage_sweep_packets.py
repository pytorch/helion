"""The ``stage_sweep_packets`` pass (``cute_reduction_reloads`` ``"smem"`` and
``"smem_prefetch"``): executed on a model of the device, its refusals, and
the kernels and seeds it gives a row normalization.  No native compilation
or GPU is needed.
"""

from __future__ import annotations

import ast
import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion._compiler.ast_read_writes import binding_targets
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteMaskedRolledClusterHeuristic,
)
from helion._compiler.cute.cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from helion._compiler.cute.packet_access import match_packet_access
from helion._compiler.cute.stage_sweep_packets import CP_ASYNC_HELPER
from helion._compiler.cute.stage_sweep_packets import _address_roots
from helion._compiler.cute.stage_sweep_packets import stage_sweep_packets
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import roll_loops
from helion._testing.cute_sweep_kernels import rms_norm
from helion._testing.cute_sweep_kernels import staged_row_config
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

THREADS = 4
ROW_STRIDE = 4096
ROW = 3
_BASES = {"x": 1 << 20, "weight": 2 << 20, "out": 3 << 20}
_STAGE_BASE = 16 << 20


def source(
    *, trips: int = 2, lanes: int = 2, width: int = 8, carrier: str = "Uint16"
) -> str:
    """A two-sweep row kernel as the emitters render it: ``trips`` chunks of
    ``lanes`` packets of ``width`` elements per thread, strided over the
    threads; the second sweep also loads a weight packet."""
    step = lanes * THREADS * width
    sweep = (
        f"range(cutlass.Int32(0), cutlass.Int32({trips * step}), cutlass.Int32({step}))"
    )
    vector = f"ir.VectorType.get([{width}], cutlass.{carrier}.mlir_type)"
    row = "cutlass.Int64(row) * cutlass.Int64(x.layout.stride[0])"

    def base(name: str) -> str:
        return (
            f"{name} = roffset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * {width}"
            f" + cutlass.Int32(reduction_lane_1) * {THREADS * width}"
        )

    return f"""
row = cutlass.Int64(cute.arch.block_idx()[0])
total = cutlass.Float32(0)
for roffset_1 in {sweep}:
    for reduction_lane_1 in range({lanes}):
        {base("base_1")}
        px = cute.arch.load(x.iterator + {row} + cutlass.Int64(base_1), {vector})
        for v in cutlass.range_constexpr({width}):
            total = total + cutlass.Float32(px[v])
total = cute.arch.warp_reduction_sum(total)
for roffset_1 in {sweep}:
    for reduction_lane_1 in range({lanes}):
        {base("base_2")}
        qx = cute.arch.load(x.iterator + {row} + cutlass.Int64(base_2), {vector})
        pw = _cute_load_l2_evict_last(weight.iterator + cutlass.Int64(base_2), {vector})
        values = []
        for v in cutlass.range_constexpr({width}):
            values.append(cutlass.Float32(qx[v]) * total * cutlass.Float32(pw[v]))
        _cute_store_u16_vec(out.iterator + {row} + cutlass.Int64(base_2), values)
"""


def run_pass(
    text: str | list[ast.stmt],
    *,
    mode: str = "smem",
    disjoint: bool = True,
    capacity: int = 1 << 20,
    blocks: tuple[int, ...] = (1,),
    rename_groups: dict[str, str] | None = None,
    scalars: tuple[str, ...] = (),
    pointers: tuple[str, ...] = (),
) -> list[ast.stmt]:
    return stage_sweep_packets(
        ast.parse(text).body if isinstance(text, str) else text,
        constexpr_values={},
        thread_block_dims=(THREADS, 1, 1),
        tensor_dtypes={
            "x": "cutlass.BFloat16",
            "weight": "cutlass.BFloat16",
            "out": "cutlass.BFloat16",
        },
        stage_modes=dict.fromkeys(blocks, mode)
        if mode in ("smem", "smem_prefetch")
        else {},
        argument_names={"x", "weight", "out", *scalars},
        scalar_argument_names=set(scalars),
        # (``pointers``: parameters the launch passes beside the arguments)
        parameter_names={"x", "weight", "out", *scalars, *pointers},
        proven_disjoint_tensor_pairs={
            frozenset(("x", "out")),
            frozenset(("weight", "out")),
        }
        if disjoint
        else set(),
        smem_capacity_bytes=capacity,
        rename_groups=rename_groups,
    )


def text_of(body: list[ast.stmt]) -> str:
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def dumped(body: list[ast.stmt]) -> str:
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def staged(body: list[ast.stmt]) -> bool:
    return CP_ASYNC_HELPER in text_of(body)


class Scalar:
    mlir_type = "raw"

    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes

    def __call__(self, value: object) -> object:
        return value


class Pointer:
    """An address in one of the model's buffers, in elements."""

    def __init__(self, memory: Memory, name: str, offset: int = 0) -> None:
        self.memory, self.name, self.offset = memory, name, offset

    def __add__(self, offset: int) -> Pointer:
        return Pointer(self.memory, self.name, self.offset + offset)

    def toint(self) -> int:
        return (
            self.memory.bases[self.name] + self.offset * self.memory.itemsize[self.name]
        )


class Memory:
    """Global tensors and the block's shared memory, shared by the threads
    of one run: every thread executes the body in turn, as each thread's
    copies, loads and stores only touch its own slots and elements."""

    def __init__(self, itemsize: int) -> None:
        elements = 2 * ROW_STRIDE * (ROW + 2)
        self.data: dict[str, list[float | None]] = {
            "x": [float(i % 251 - 100) for i in range(elements)],
            "weight": [float(i % 7 + 1) for i in range(elements)],
            "out": [-999.0] * elements,
        }
        self.itemsize = dict.fromkeys(self.data, itemsize)
        self.bases = dict(_BASES)
        self.alignments: dict[str, int] = {}
        self.pending: list[tuple[str, int, str, int]] = []
        self.events: list[tuple] = []
        # The stage slots (buffer, element) each thread filled and read.
        self.filled: dict[int, set[tuple[str, int]]] = {}
        self.read: dict[int, set[tuple[str, int]]] = {}
        self.thread = 0

    def locate(self, address: int) -> tuple[str, int]:
        for name, base in self.bases.items():
            end = base + len(self.data[name]) * self.itemsize[name]
            if base <= address < end:
                assert (address - base) % self.itemsize[name] == 0
                return name, (address - base) // self.itemsize[name]
        raise AssertionError(f"address {address:#x} is in no buffer")

    def alloc_smem(self, dtype: Scalar, count: int, alignment: int = 1) -> Pointer:
        name = f"stage{len(self.alignments)}"
        if name not in self.data:
            self.data[name] = [None] * count
            self.itemsize[name] = dtype.nbytes
            self.bases[name] = _STAGE_BASE + len(self.alignments) * (1 << 20)
        self.alignments[name] = alignment
        return Pointer(self, name)

    def cp_async_16(self, target: int, source: int) -> None:
        assert target % 16 == 0 and source % 16 == 0
        to_name, to_offset = self.locate(target)
        from_name, from_offset = self.locate(source)
        assert to_name.startswith("stage") and not from_name.startswith("stage")
        self.events.append(("copy", self.thread, from_name, from_offset))
        self.pending.append((to_name, to_offset, from_name, from_offset))

    def wait(self, group: int) -> None:
        assert group == 0
        self.events.append(("wait", self.thread))
        for to_name, to_offset, from_name, from_offset in self.pending:
            count = 16 // self.itemsize[to_name]
            assert self.itemsize[from_name] == self.itemsize[to_name]
            for element in range(count):
                self.data[to_name][to_offset + element] = self.data[from_name][
                    from_offset + element
                ]
                self.filled.setdefault(self.thread, set()).add(
                    (to_name, to_offset + element)
                )
        self.pending.clear()

    def load(self, pointer: Pointer, shape: list[int], **hint: str) -> list:
        width = shape[0]
        values = self.data[pointer.name][pointer.offset : pointer.offset + width]
        assert len(values) == width and None not in values
        if pointer.name.startswith("stage"):
            assert not self.pending, "a stage read ahead of the wait"
            self.read.setdefault(self.thread, set()).update(
                (pointer.name, pointer.offset + element) for element in range(width)
            )
        else:
            self.events.append(("load", self.thread, pointer.name, pointer.offset))
        return values

    def store(self, pointer: Pointer, values: list[float]) -> None:
        self.events.append(("store", self.thread, pointer.name, pointer.offset))
        self.data[pointer.name][pointer.offset : pointer.offset + len(values)] = values


def execute(body: list[ast.stmt], *, itemsize: int = 2) -> Memory:
    """Run ``body`` on every thread of one block of the model."""
    memory = Memory(itemsize)
    code = compile(ast.parse(text_of(body)), "<staged sweeps>", "exec")
    for thread in range(THREADS):
        memory.thread = thread
        memory.alignments.clear()
        arch = SimpleNamespace(
            thread_idx=lambda thread=thread: (thread, 0, 0),
            block_idx=lambda: (ROW, 0, 0),
            load=memory.load,
            alloc_smem=memory.alloc_smem,
            cp_async_commit_group=lambda thread=thread: memory.events.append(
                ("commit", thread)
            ),
            cp_async_wait_group=memory.wait,
            warp_reduction_sum=lambda value: value,
            griddepcontrol_wait=lambda thread=thread: memory.events.append(
                ("grid_wait", thread)
            ),
        )
        tensors = {
            name: SimpleNamespace(
                iterator=Pointer(memory, name),
                layout=SimpleNamespace(stride=(ROW_STRIDE, 1)),
            )
            for name in ("x", "weight", "out")
        }
        env = {
            "cute": SimpleNamespace(
                arch=arch, make_rmem_tensor=lambda count, dtype: [None] * count
            ),
            "cutlass": SimpleNamespace(
                Int32=Scalar(4),
                Int64=Scalar(8),
                Float32=Scalar(4),
                Uint16=Scalar(2),
                Uint32=Scalar(4),
                range_constexpr=range,
            ),
            "ir": SimpleNamespace(
                VectorType=SimpleNamespace(get=lambda shape, dtype: shape)
            ),
            CP_ASYNC_HELPER: memory.cp_async_16,
            "_cute_load_l2_evict_last": memory.load,
            "_cute_store_u16_vec": memory.store,
            **tensors,
        }
        exec(code, env)
    return memory


# Chunks per row, packets per chunk, and the packet: one and two cp.async
# units of each carrier.  Six cases: every axis at its extremes once.
@pytest.mark.parametrize(
    ("trips", "lanes", "width", "carrier"),
    [
        (1, 1, 8, "Uint16"),
        (1, 4, 8, "Uint16"),
        (3, 2, 8, "Uint16"),
        (2, 2, 16, "Uint16"),
        (2, 3, 4, "Uint32"),
        (1, 2, 8, "Uint32"),
    ],
)
# Both modes: the side packets move only under ``smem_prefetch``.
@pytest.mark.parametrize("mode", ["smem", "smem_prefetch"])
def test_staged_sweeps_compute_what_the_global_loads_did(
    trips: int, lanes: int, width: int, carrier: str, mode: str
) -> None:
    text = source(trips=trips, lanes=lanes, width=width, carrier=carrier)
    itemsize = 2 if carrier == "Uint16" else 4
    before = execute(ast.parse(text).body, itemsize=itemsize)
    after_body = run_pass(text, mode=mode)
    assert staged(after_body)
    after = execute(after_body, itemsize=itemsize)
    assert after.data["out"] == before.data["out"]
    # The row is read from global memory once: each packet the sweeps
    # loaded is copied, in 16-byte units, and no sweep loads ``x`` again.
    unit = 16 // itemsize
    assert sorted(_accesses(after, "copy", "x")) == sorted(
        {
            (thread, offset + part * unit)
            for thread, offset in _accesses(before, "load", "x")
            for part in range(width // unit)
        }
    )
    assert not _accesses(after, "load", "x")
    # A thread reads the slots it filled, all of them, and no other
    # thread's.
    assert after.read == after.filled
    slots = [slot for filled in after.filled.values() for slot in filled]
    assert len(slots) == len(set(slots)) == trips * lanes * width * THREADS
    # The weight is loaded where the second sweep loaded it, or, prefetched,
    # between the commit and the wait: the same packets either way.
    assert sorted(_accesses(after, "load", "weight")) == sorted(
        _accesses(before, "load", "weight")
    )
    prefetched = mode == "smem_prefetch" and trips * lanes * width <= 128
    for thread in range(THREADS):
        own = [event for event in after.events if event[1] == thread]
        commit, wait = own.index(("commit", thread)), own.index(("wait", thread))
        for position, event in enumerate(own):
            if event[0] == "copy":
                assert position < commit
            elif event[0] == "load" and event[2] == "weight":
                assert (commit < position < wait) if prefetched else position > wait


def _accesses(memory: Memory, kind: str, name: str) -> list[tuple[int, int]]:
    """``(thread, element)`` of every ``kind`` event on buffer ``name``."""
    return [
        (event[1], event[3])
        for event in memory.events
        if event[0] == kind and event[2] == name
    ]


def test_stage_layout_and_alignment() -> None:
    body = run_pass(source(trips=2, lanes=2, width=8), mode="smem_prefetch")
    text = text_of(body)
    # Two chunks of two packets on four threads: 16 slots of eight elements,
    # on a boundary that keeps a warp's copies in whole 64-byte units.
    assert (
        "_cute_stage_0_0 = cute.arch.alloc_smem(cutlass.Uint16, 128, alignment=128)"
    ) in text
    assert "_cute_stage_0_side_0 = cute.make_rmem_tensor(32, cutlass.Uint16)" in text
    # Declarations first; then the issue ahead of the accumulator's initial
    # value, which stays the statement before the first sweep.
    statements = [ast.unparse(statement).split("\n")[0] for statement in body]
    assert statements[:3] == [
        "_cute_stage_0_0 = cute.arch.alloc_smem(cutlass.Uint16, 128, alignment=128)",
        "_cute_stage_0_side_0 = cute.make_rmem_tensor(32, cutlass.Uint16)",
        "row = cutlass.Int64(cute.arch.block_idx()[0])",
    ]
    assert statements[3].startswith("for _cute_stage_0_offset in range(")
    assert statements[4] == "cute.arch.cp_async_commit_group()"
    assert statements[5].startswith("for _cute_stage_0_offset in range(")
    assert statements[6:9] == [
        "cute.arch.cp_async_wait_group(0)",
        "total = cutlass.Float32(0)",
        "for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(64)):",
    ]
    # Both sweeps read the slot of their iteration and thread.
    slot = (
        "cute.arch.load(_cute_stage_0_0 + (((roffset_1 - cutlass.Int32(0)) // "
        "cutlass.Int32(64) * 2 + reduction_lane_1) * 4 + "
        "cutlass.Int32(cute.arch.thread_idx()[0])) * 8, "
        "ir.VectorType.get([8], cutlass.Uint16.mlir_type))"
    )
    assert text.count(slot) == 2
    assert "pw = " not in text and "_cute_stage_0_side_0[" in text


def test_side_packets_past_the_register_budget_stay_in_their_sweep() -> None:
    # 2 x 5 packets of 16 elements are 160 register slots: the stage is
    # filled, the weight keeps its load in the second sweep.
    body = run_pass(source(trips=2, lanes=5, width=16), mode="smem_prefetch")
    text = text_of(body)
    assert staged(body) and "make_rmem_tensor" not in text
    assert "pw = _cute_load_l2_evict_last(weight.iterator" in text


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # The kernel may write the staged tensor.
        ("_cute_store_u16_vec(out.iterator +", "_cute_store_u16_vec(x.iterator +"),
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "(x.iterator + 1).store(total)",
        ),
        ("total = cute.arch.warp_reduction_sum(total)", "opaque(total)"),
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "alias = x\nalias[1] = total",
        ),
        # Another grid's writes become visible between the sweeps.
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "cute.arch.griddepcontrol_wait()",
        ),
        # The second sweep's packets are not the first one's.
        ("cutlass.Int64(base_2), ir", "cutlass.Int64(base_2 + 8), ir"),
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "row = row + 1",
        ),
        # An address the sweep does not spell in its indices alone.
        (
            "        px = cute.arch.load(",
            "        base_1 = base_1 + table[0]\n        px = cute.arch.load(",
        ),
        (
            "        px = cute.arch.load(",
            "        base_1 = base_1 + 0\n        px = cute.arch.load(",
        ),
        # An iteration may end before its loads, or run another index.
        (
            "        px = cute.arch.load(",
            "        if roffset_1 > limit:\n            break\n        px = cute.arch.load(",
        ),
        (
            "            total = total + cutlass.Float32(px[v])",
            (
                "            total = total + cutlass.Float32(px[v])\n"
                "        reduction_lane_1 = reduction_lane_1 + 1"
            ),
        ),
        # No whole 16-byte unit.
        ("[8]", "[4]"),
        # The sweeps differ in their lanes.
        ("range(2):\n        base_2", "range(1):\n        base_2"),
    ],
)
def test_unproved_stage_declines_without_ast_changes(old: str, new: str) -> None:
    text = source()
    changed = text.replace(old, new)
    assert changed != text
    for mode in ("smem", "smem_prefetch"):
        assert dumped(run_pass(changed, mode=mode)) == dumped(ast.parse(changed).body)


def _without_store_context(text: str, statement: str = "") -> list[ast.stmt]:
    """``text`` parsed, with the targets of the statements and loops whose
    source starts with ``statement`` in Load context: a generated target
    may carry no Store context (``ast_read_writes.binding_field``)."""
    body = ast.parse(text).body
    targets = [
        target
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.stmt) and ast.unparse(node).startswith(statement)
        for target in binding_targets(node)
    ]
    assert targets
    for target in targets:
        cast("ast.Name | ast.Subscript | ast.Attribute", target).ctx = ast.Load()
    return body


@pytest.mark.parametrize("mode", ["smem", "smem_prefetch"])
def test_targets_without_store_context_are_staged_alike(mode: str) -> None:
    text = source()
    assert text_of(run_pass(_without_store_context(text), mode=mode)) == text_of(
        run_pass(text, mode=mode)
    )
    assert staged(run_pass(text, mode=mode))


# A binding is one by its place, whatever context its target carries: each
# refusal that rests on a binding or a store, once.
@pytest.mark.parametrize(
    ("old", "new", "statement"),
    [
        # The row is another one in the second sweep.
        ("total = cute.arch.warp_reduction_sum(total)", "row = row + 1", "row ="),
        ("total = cute.arch.warp_reduction_sum(total)", "row += 1", "row +="),
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "for row in range(2):\n    pass",
            "for row in",
        ),
        # An iteration runs another lane.
        (
            "            total = total + cutlass.Float32(px[v])",
            (
                "            total = total + cutlass.Float32(px[v])\n"
                "        reduction_lane_1 = reduction_lane_1 + 1"
            ),
            "reduction_lane_1 =",
        ),
        # The kernel may write the staged tensor.
        ("total = cute.arch.warp_reduction_sum(total)", "x[1] = total", "x[1] ="),
        (
            "total = cute.arch.warp_reduction_sum(total)",
            "x.field = total",
            "x.field =",
        ),
    ],
    ids=["row", "augmented row", "row loop", "lane", "subscript", "attribute"],
)
def test_binding_without_store_context_declines(
    old: str, new: str, statement: str
) -> None:
    text = source()
    changed = text.replace(old, new)
    assert changed != text
    for mode in ("smem", "smem_prefetch"):
        body = _without_store_context(changed, statement)
        before = dumped(body)
        assert dumped(run_pass(body, mode=mode)) == before


# A fragment or a shared-memory view is the kernel's own storage while one
# target binds its name, and its pointer's: bound again, it may be a tensor.
@pytest.mark.parametrize(
    ("statements", "rebinding"),
    [
        ("alias = cute.make_rmem_tensor(8, cutlass.Uint16)\n{}", "alias = x"),
        (
            (
                "ptr = cute.arch.alloc_smem(cutlass.Uint16, 8)\n"
                "alias = cute.make_tensor(ptr, layout)\n{}"
            ),
            "alias = x",
        ),
        (
            (
                "ptr = cute.arch.alloc_smem(cutlass.Uint16, 8)\n{}\n"
                "alias = cute.make_tensor(ptr, layout)"
            ),
            "ptr = x.iterator",
        ),
    ],
    ids=["fragment", "view", "pointer"],
)
def test_store_through_a_rebound_private_container_declines(
    statements: str, rebinding: str
) -> None:
    store = "alias[row, cute.arch.thread_idx()[0] * 8] = 0"
    between = "total = cute.arch.warp_reduction_sum(total)"

    def kernel(rebound: str) -> str:
        text = source()
        changed = text.replace(between, f"{statements.format(rebound)}\n{store}")
        assert changed != text
        return changed

    # A store to the kernel's own storage leaves the tensor as it was.
    assert staged(run_pass(kernel("pass")))
    changed = kernel(rebinding)
    for body in (
        ast.parse(changed).body,
        _without_store_context(changed, rebinding),
    ):
        before = dumped(body)
        assert dumped(run_pass(body)) == before
    # The final rename makes a binding of a merged name one of the container.
    name = rebinding.partition(" ")[0]
    merged = kernel(rebinding.replace(name, "other", 1))
    assert dumped(run_pass(merged, rename_groups={"other": name})) == dumped(
        ast.parse(merged).body
    )
    assert staged(run_pass(merged))


# A parameter of the kernel holds what the launch gave it until the body
# binds it: a container or a pointer of that name is not the kernel's own
# ahead of its allocation, nor is a name the final rename gives a parameter's.
@pytest.mark.parametrize(
    ("statements", "name"),
    [
        (
            (
                "if row >= 0:\n"
                "    alias = cute.make_tensor(ptr, x.layout)\n"
                "    alias[row, cute.arch.thread_idx()[0] * 8] = 0\n"
                "ptr = cute.arch.alloc_smem(cutlass.Uint16, 8)"
            ),
            "ptr",
        ),
        (
            (
                "if row >= 0:\n"
                "    alias[0] = 0\n"
                "alias = cute.make_rmem_tensor(8, cutlass.Uint16)"
            ),
            "alias",
        ),
    ],
    ids=["pointer", "fragment"],
)
def test_container_named_as_a_parameter_is_not_private(
    statements: str, name: str
) -> None:
    text = source()
    changed = text.replace("total = cute.arch.warp_reduction_sum(total)", statements)
    assert changed != text
    unchanged = dumped(ast.parse(changed).body)
    assert dumped(run_pass(changed, pointers=(name,))) == unchanged
    renamed = changed.replace(name, "local")
    assert dumped(
        run_pass(renamed, pointers=(name,), rename_groups={"local": name})
    ) == dumped(ast.parse(renamed).body)
    # (no parameter: the name is the kernel's own, as the pass reads it)
    assert staged(run_pass(changed))


def test_predicated_packet_is_not_staged() -> None:
    # A predicated load reads nothing where its guard fails; a copy would.
    helper = MASKED_PACKET_LOAD_HELPERS[16]
    address = (
        "x.iterator + cutlass.Int64(row) * cutlass.Int64(x.layout.stride[0]) "
        "+ cutlass.Int64(base_1), "
    )
    text = source().replace(
        f"px = cute.arch.load({address}", f"px = {helper}({address}base_1 < 64, "
    )
    load = next(
        node.value
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "px"
    )
    access = match_packet_access(load)
    assert access is not None and access.kind == "masked_packet"
    assert dumped(run_pass(text)) == dumped(ast.parse(text).body)


def test_distinct_arguments_are_not_alias_proof() -> None:
    assert not staged(run_pass(source(), disjoint=False))
    assert staged(run_pass(source(), disjoint=True))


def test_stage_past_the_block_capacity_declines() -> None:
    text = source(trips=2, lanes=2, width=8)
    # 16 slots of 16 bytes and the alignment's padding.
    assert staged(run_pass(text, capacity=256 + 128))
    declined = run_pass(text, capacity=256 + 127)
    assert dumped(declined) == dumped(ast.parse(text).body)


def test_other_allocations_count_at_their_upper_bound() -> None:
    # A buffer under a test the compiler may fold either way: no certain
    # allocation (the per-block check's lower bound leaves it out of a
    # lesser branch), but one that may be traced beside the stage.
    text = source(trips=2, lanes=2, width=8).replace(
        "total = cutlass.Float32(0)",
        "total = cutlass.Float32(0)\n"
        "if cute.arch.block_idx()[0] > 5:\n"
        "    scratch = cute.arch.alloc_smem(cutlass.Uint32, 1024)\n"
        "    total = total + cutlass.Float32(cute.arch.load(scratch, cutlass.Uint32))",
    )
    # 16 slots of 16 bytes and the stage's padding; 4096 bytes of scratch
    # and its own padding (an element less one).
    assert staged(run_pass(text, capacity=256 + 128 + 4096 + 3))
    declined = run_pass(text, capacity=256 + 128 + 4096 + 2)
    assert dumped(declined) == dumped(ast.parse(text).body)
    # Beside an allocation of no known size there is no bound to fit.
    unsized = text.replace("cutlass.Uint32, 1024)", "cutlass.Uint32, count)")
    assert dumped(run_pass(unsized)) == dumped(ast.parse(unsized).body)


def test_address_in_two_tensors_is_not_staged() -> None:
    row = "cutlass.Int64(row) * cutlass.Int64(x.layout.stride[0])"

    def mixed(pointer: str) -> str:
        """Both sweeps load their row packet from ``x`` or, on row 0, from
        the pointer the sweep's own name ``other`` holds."""
        text = source()
        for name in ("px", "qx"):
            old = f"        {name} = cute.arch.load(x.iterator + {row}"
            assert old in text
            text = text.replace(
                old,
                f"        other = {pointer}\n"
                f"        {name} = cute.arch.load("
                f"(x.iterator if row > 0 else other) + {row}",
            )
        return text

    # The name stands for ``x``'s own pointer: one tensor, staged.
    assert staged(run_pass(mixed("x.iterator")))
    # It stands for ``out``'s, which the second sweep stores to.
    text = mixed("out.iterator")
    for mode in ("smem", "smem_prefetch"):
        assert dumped(run_pass(text, mode=mode)) == dumped(ast.parse(text).body)
    # A name bound outside the sweeps is not inlined, so it has to hold an
    # integer: an index expression without a tensor's pointer in it.
    outside = (
        source()
        .replace("total = cutlass.Float32(0)", "other = {}\ntotal = cutlass.Float32(0)")
        .replace(
            f"cute.arch.load(x.iterator + {row}",
            f"cute.arch.load((x.iterator if row > 0 else other) + {row}",
        )
    )
    assert outside.count("else other") == 2
    for pointer in (
        "out.iterator",
        "x.iterator + 8",
        # What a call returns or a subscript selects may be a pointer too.
        "(out.iterator,)[0]",
        "cute.recast_ptr(out.iterator, dtype=cutlass.Uint16)",
    ):
        text = outside.format(pointer)
        assert dumped(run_pass(text)) == dumped(ast.parse(text).body), pointer
    # An integer the kernel computes from launch coordinates is an index.
    offset = (
        source()
        .replace(
            "total = cutlass.Float32(0)",
            "other = cutlass.Int64(cute.arch.block_idx()[1]) * 0\n"
            "total = cutlass.Float32(0)",
        )
        .replace(
            f"cute.arch.load(x.iterator + {row}",
            f"cute.arch.load(x.iterator + cutlass.Int64(other) + {row}",
        )
    )
    assert offset.count("cutlass.Int64(other)") == 2
    body = run_pass(offset)
    assert staged(body)
    assert execute(body).data["out"] == execute(ast.parse(offset).body).data["out"]


def test_store_through_a_pointer_name_may_write_the_staged_tensor() -> None:
    # The second sweep stores through a name that may hold ``x``'s pointer:
    # the address spells ``out`` alone, and the store may still write the
    # row the stage would hold.
    row = "cutlass.Int64(row) * cutlass.Int64(x.layout.stride[0])"
    store = f"_cute_store_u16_vec(out.iterator + {row}"
    assert store in source()
    for pointer, writes in (("x.iterator", True), ("cutlass.Int64(0)", False)):
        text = (
            source()
            .replace(
                "total = cutlass.Float32(0)",
                f"alias = {pointer}\ntotal = cutlass.Float32(0)",
            )
            .replace(
                store,
                "_cute_store_u16_vec((out.iterator if row > 0 else alias) + " + row
                if writes
                else f"_cute_store_u16_vec(out.iterator + alias + {row}",
            )
        )
        assert "alias" in text.split("total = cute.arch.warp_reduction_sum")[1]
        body = run_pass(text)
        if writes:
            assert dumped(body) == dumped(ast.parse(text).body)
        else:
            assert staged(body)
    # A name the kernel never binds is an integer only as one of its scalar
    # arguments: any other may be a pointer the launch passes.
    unbound = source().replace(
        store, f"_cute_store_u16_vec(out.iterator + cutlass.Int64(alias) + {row}"
    )
    assert unbound != source()
    assert staged(run_pass(unbound, scalars=("alias",)))
    assert dumped(run_pass(unbound)) == dumped(ast.parse(unbound).body)
    # A scalar argument that the final rename merges with a name holding
    # ``x``'s pointer is that name.
    merged = unbound.replace(
        "total = cutlass.Float32(0)",
        "alias_next = x.iterator\ntotal = cutlass.Float32(0)",
    )
    assert staged(run_pass(merged, scalars=("alias",)))
    declined = run_pass(
        merged, scalars=("alias",), rename_groups={"alias_next": "alias"}
    )
    assert dumped(declined) == dumped(ast.parse(merged).body)
    # A parameter that is no scalar holds what the launch gave it, however
    # the body binds it again, itself or through a name the rename merges
    # with it.
    for rebind, renames in (
        ("alias = alias + 0", None),
        ("alias_next = alias + 16", {"alias_next": "alias"}),
    ):
        rebound = unbound.replace(
            "total = cutlass.Float32(0)", f"{rebind}\ntotal = cutlass.Float32(0)"
        )
        assert staged(run_pass(rebound, scalars=("alias",), rename_groups=renames))
        declined = run_pass(rebound, pointers=("alias",), rename_groups=renames)
        assert dumped(declined) == dumped(ast.parse(rebound).body), rebind
    # An attribute of a tensor that is not its ``iterator``, and a call
    # that is no integer cast or launch coordinate.
    for other in ("x._iterator", "x.pointer()", "cute.recast_ptr(x.iterator)"):
        private = source().replace(
            store,
            f"_cute_store_u16_vec((out.iterator if row > 0 else {other}) + {row}",
        )
        assert private != source()
        assert dumped(run_pass(private)) == dumped(ast.parse(private).body), other


def test_address_roots_resolve_only_what_the_pass_knows() -> None:
    def roots(text: str) -> frozenset[str] | None:
        return _address_roots(
            ast.parse(text, mode="eval").body, {"x", "out"}, {"row", "n"}, {}
        )

    offset = "cutlass.Int64(row) * cutlass.Int64(out.layout.stride[0])"
    assert roots(f"out.iterator + {offset}") == frozenset({"out"})
    both = roots(f"(out.iterator if row > n else x.iterator) + {offset}")
    assert both == frozenset({"out", "x"})
    for other in (
        # a name that holds no proven integer
        "out.iterator + cutlass.Int64(alias)",
        # an attribute that is no ``iterator`` or layout metadata
        "(out.iterator if row > 0 else x._iterator) + cutlass.Int64(row)",
        "out.iterator + cutlass.Int64(holder.offset)",
        # a call that is no integer cast or launch coordinate
        "(out.iterator if row > 0 else x.pointer()) + cutlass.Int64(row)",
        "(out.iterator if row > 0 else cute.recast_ptr(x.iterator)) + row",
        "out.iterator + offset_of(row)",
    ):
        assert roots(other) is None, other


def test_exit_between_the_sweeps_keeps_the_side_packets_behind_it() -> None:
    # A guard that may leave the row before the second sweep: the copies of
    # the row the first sweep reads stand, the weight's loads stay where the
    # kernel reads it.
    text = source().replace(
        "total = cute.arch.warp_reduction_sum(total)",
        "total = cute.arch.warp_reduction_sum(total)\nif row > rows:\n    return",
    )
    assert text != source()
    body = run_pass(text, mode="smem_prefetch")
    rendered = text_of(body)
    assert staged(body) and "make_rmem_tensor" not in rendered
    assert "pw = _cute_load_l2_evict_last(weight.iterator" in rendered
    # A ``break`` of a loop between the sweeps ends only that loop.
    text = source().replace(
        "total = cute.arch.warp_reduction_sum(total)",
        "total = cute.arch.warp_reduction_sum(total)\n"
        "for step in range(4):\n    if step > row:\n        break",
    )
    assert "make_rmem_tensor" in text_of(run_pass(text, mode="smem_prefetch"))


@pytest.mark.parametrize("mode", ["smem", "smem_prefetch"])
def test_every_sweep_group_is_staged(mode: str) -> None:
    # A second reduction block sweeps the next row: its own stage, behind
    # the first group's copies, loads and waits.
    first = source()
    second = "\n".join(first.strip().split("\n")[1:])
    for old, new in (
        ("roffset_1", "roffset_2"),
        ("reduction_lane_1", "reduction_lane_2"),
        ("base_1", "base_3"),
        ("base_2", "base_4"),
        ("px", "px_2"),
        ("qx", "qx_2"),
        ("pw", "pw_2"),
        ("cutlass.Int64(row)", "cutlass.Int64(row + 1)"),
    ):
        assert old in second
        second = second.replace(old, new)
    text = first + second + "\n"
    body = run_pass(text, mode=mode, blocks=(1, 2))
    rendered = text_of(body)
    assert "_cute_stage_0_0 = cute.arch.alloc_smem(" in rendered
    assert "_cute_stage_1_0 = cute.arch.alloc_smem(" in rendered
    assert rendered.count("cute.arch.cp_async_wait_group(0)") == 2
    assert "cute.arch.load(x.iterator" not in rendered
    # Both groups' weight packets share the register budget.
    for fragment in ("_cute_stage_0_side_0", "_cute_stage_1_side_0"):
        assert (
            f"{fragment} = cute.make_rmem_tensor(32, cutlass.Uint16)" in rendered
        ) == (mode == "smem_prefetch")
    before, after = execute(ast.parse(text).body), execute(body)
    assert after.data["out"] == before.data["out"]
    assert after.read == after.filled
    # One block alone: the other keeps its global loads.
    alone = text_of(run_pass(text, mode=mode, blocks=(2,)))
    assert "_cute_stage_0_0" in alone and "_cute_stage_1_0" not in alone
    assert alone.count("cute.arch.load(x.iterator") == 2


@pytest.mark.parametrize("mode", ["auto", "register", "gmem", "register_prefetch"])
def test_other_modes_unchanged(mode: str) -> None:
    text = source()
    assert dumped(run_pass(text, mode=mode)) == dumped(ast.parse(text).body)


def test_diagnostic_fuser_override_disables_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HELION_FUSER_MODE", "disabled")
    assert not staged(run_pass(source()))


def test_grid_wait_ahead_of_the_sweeps_precedes_the_copies() -> None:
    text = source().replace(
        "total = cutlass.Float32(0)",
        "cute.arch.griddepcontrol_wait()\ntotal = cutlass.Float32(0)",
    )
    body = run_pass(text, mode="smem_prefetch")
    assert staged(body)
    memory = execute(body)
    for thread in range(THREADS):
        own = [e for e in memory.events if e[1] == thread]
        assert own[0] == ("grid_wait", thread)


def test_sweeps_in_a_row_loop_are_staged_in_it() -> None:
    lines = source().strip().split("\n")
    nested = "\n".join(
        [lines[0], "for lane_0 in range(2):", *("    " + line for line in lines[1:])]
    )
    body = run_pass(nested, mode="smem_prefetch")
    assert staged(body)
    # The declarations lead the kernel; the copies are issued per row.
    assert ast.unparse(body[0]).startswith("_cute_stage_0_0 = cute.arch.alloc_smem(")
    loop = body[-1]
    assert isinstance(loop, ast.For) and ast.unparse(loop.target) == "lane_0"
    assert ast.unparse(loop.body[0]).startswith("for _cute_stage_0_offset in ")
    before, after = execute(ast.parse(nested).body), execute(body)
    assert after.data["out"] == before.data["out"]


@functools.cache
def _bound(n: int = 16384, m: int = 256) -> BoundKernel:
    kernel = helion.kernel(rms_norm, backend="cute", static_shapes=True)
    x = torch.empty([m, n], dtype=torch.bfloat16)
    weight = torch.empty([n], dtype=torch.bfloat16)
    return cpu_bind(kernel, (x, weight, 1e-5), capability=(10, 0))


def _config(bound: BoundKernel, reloads: str, **knobs: object) -> helion.Config:
    return staged_row_config(bound.config_spec, reloads, **knobs)


def _global_packets(loop: ast.For, tensor: str) -> int:
    return sum(
        isinstance(node, ast.Call)
        and ast.unparse(node.func).startswith(("cute.arch.load", "_cute_load"))
        and f"{tensor}.iterator" in ast.unparse(node.args[0])
        for node in ast.walk(loop)
    )


def test_rms_norm_cluster_slice_is_read_once() -> None:
    bound = _bound()
    gmem = bound.to_code(_config(bound, "gmem"))
    first, second = roll_loops(gmem)
    assert (_global_packets(first, "x"), _global_packets(second, "x")) == (1, 1)
    code = bound.to_code(_config(bound, "smem"))
    # A CTA's 4096-element slice: four 16-byte packets on each of 128 threads.
    assert (
        "_cute_stage_0_0 = cute.arch.alloc_smem(cutlass.Uint16, 4096, alignment=128)"
    ) in code
    assert "import cp_async_16 as _cute_stage_cp_async_16" in code
    first, second = roll_loops(code)
    assert (_global_packets(first, "x"), _global_packets(second, "x")) == (0, 0)
    assert (_global_packets(first, "weight"), _global_packets(second, "weight")) == (
        0,
        1,
    )
    # One issue statement: the slice's packets are single 16-byte units.
    assert code.count("_cute_stage_cp_async_16(") == 1
    assert code.index("cp_async_commit_group()") < code.index("cp_async_wait_group(0)")
    assert code.index("cp_async_wait_group(0)") < code.index("for roffset_1 in ")
    prefetched = bound.to_code(_config(bound, "smem_prefetch"))
    first, second = roll_loops(prefetched)
    assert _global_packets(second, "weight") == 0
    assert (
        "_cute_stage_0_side_0 = cute.make_rmem_tensor(32, cutlass.Uint16)" in prefetched
    )


@pytest.mark.parametrize(
    "knobs",
    [
        {"cute_lane_unroll": 4},
        {"cute_pdl": True},
        {"vector_width": 16, "reduction_loops": [2048]},
        {"cute_independent_reduction": True},
        {"block_sizes": [2]},
    ],
    ids=["lane unroll", "pdl", "two units, two chunks", "independent sums", "two rows"],
)
def test_rms_norm_stage_composes_with_the_sweep_knobs(knobs: dict) -> None:
    bound = _bound()
    code = bound.to_code(_config(bound, "smem", **knobs))
    assert "_cute_stage_cp_async_16(cutlass.Int32(" in code
    sweeps = roll_loops(code)
    assert sweeps and not any(_global_packets(loop, "x") for loop in sweeps)
    if "cute_pdl" in knobs:
        assert code.index("griddepcontrol_wait()") < code.index(
            "_cute_stage_cp_async_16(cutlass.Int32("
        )
    if "vector_width" in knobs:
        # A 32-byte packet is two units.
        assert code.count("_cute_stage_cp_async_16(cutlass.Int32(") == 2


def test_rms_norm_padded_slice_copies_its_anchor_packets() -> None:
    # 16000 columns leave the last slice's packets past the row: the sweeps
    # load the tensor's first packet for those and mask its values, and the
    # stage copies what they load.
    bound = _bound(n=16000)
    code = bound.to_code(_config(bound, "smem_prefetch"))
    issue = next(
        line for line in code.split("\n") if "_cute_stage_cp_async_16(cut" in line
    )
    assert " < 16000 else x.iterator + " in issue
    first, second = roll_loops(code)
    assert (_global_packets(first, "x"), _global_packets(second, "x")) == (0, 0)
    assert "if mask_1 else cutlass.BFloat16(0)" in ast.unparse(first)


def _row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1)
    return out


def _staged_seeds(bound: BoundKernel) -> list[helion.Config]:
    seeds = CuteMaskedRolledClusterHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    return [
        seed
        for seed in seeds
        if "smem_prefetch" in seed.config.get("cute_reduction_reloads", [])
        and not seed.config.get("cute_independent_reduction", False)
    ]


# Rows from one staged slice per CTA up to the widest cluster.
@pytest.mark.parametrize(
    ("n", "geometry"),
    [
        (16384, [(128, 1, 16384), (256, 1, 16384)]),
        (65536, [(128, 4, 16384), (256, 2, 32768)]),
        (131072, [(128, 8, 16384), (256, 4, 32768)]),
        (262144, [(128, 16, 16384), (256, 8, 32768)]),
        # Past sixteen 128-thread slices a thread's side packets no longer
        # fit its registers; 16000 columns leave a padded slice.
        (524288, [(256, 16, 32768)]),
        (16000, []),
    ],
)
def test_staged_seeds_hold_a_side_packet_budget_per_thread(
    n: int, geometry: list[tuple[int, int, int]]
) -> None:
    bound = _bound(n=n, m=512)
    spec = bound.config_spec
    (rdim,) = spec.reduction_loops.valid_block_ids()
    seeds = _staged_seeds(bound)
    assert [
        (
            spec.num_threads.config_get(seed.config["num_threads"], rdim),
            seed.config["cute_cluster_n"],
            seed.config["reduction_loops"][0],
        )
        for seed in seeds
    ] == geometry
    for seed in seeds:
        assert seed.config["cute_min_blocks_per_mp"] == 0
        assert seed in spec.compiler_seed_configs
        code = bound.to_code(seed)
        # Every seed stages its slice and holds the weight in registers:
        # a thread's elements of the slice, 128 at most.
        elements = seed.config["reduction_loops"][0] // spec.num_threads.config_get(
            seed.config["num_threads"], rdim
        )
        assert elements <= 128
        assert "_cute_stage_cp_async_16(cutlass.Int32(" in code
        assert f"_cute_stage_0_side_0 = cute.make_rmem_tensor({elements}, " in code


def test_row_without_a_second_sweep_gets_no_staged_seed() -> None:
    kernel = helion.kernel(_row_sum, backend="cute", static_shapes=True)
    bound = cpu_bind(kernel, (torch.empty([512, 65536], dtype=torch.bfloat16),))
    assert CuteMaskedRolledClusterHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    assert _staged_seeds(bound) == []
