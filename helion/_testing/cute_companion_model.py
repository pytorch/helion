"""Run the companion pipeline's device lines on the host.

``companion_device`` returns the protocol as kernel source lines.  This module
executes those lines, unchanged, as warps of a launch over one launch state:
a warp is a Python generator that yields at every memory operation, task
and vote, and a schedule picks the warp that moves next.  The lanes of
a warp move in lockstep, as on the device: a value that differs by lane is a
NumPy vector of 32, a warp-uniform one a Python scalar.

Two source forms are rewritten for that, both the protocol's own idioms:
``a if lanes else b`` becomes a lane-wise select, and ``if lanes:`` (only
ever "lane 0 does this") runs its body once, as that lane.

Memory outside the launch state is what a test puts there: 64-bit words by
address (``Launches.outside``), which the alias guard's check reads its
address tables from.

What the model does not cover: memory ordering (every operation here is
sequentially consistent), the TMA proxy, and programmatic dependent launches
(launches that share a state run one after another).
"""

from __future__ import annotations

import ast
import textwrap
import types
from typing import TYPE_CHECKING
from typing import cast

import numpy as np

from .._compiler.cute import companion_device as device

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Sequence
    import random

    # A value of the device lines: warp-uniform, or one per lane.
    Value = int | np.ndarray
    # A typed pointer into the launch state: the type's stand-in and the
    # address (one per lane where the lanes read different words).
    Pointer = tuple[Callable[[Value], Value], Value]
    # What a warp yields: the operation's name and its operands.
    Operation = tuple[object, ...]
    Warp = Generator[Operation, object, None]

LANES = 32
# Where the launch state stands in the modelled address space.
STATE_ADDRESS = 1 << 20

_MEMORY_OPS = ("load", "store", "atomic_add", "atomic_max", "atomic_exch")
_YIELDING = (*_MEMORY_OPS, "vote_all_sync", "vote_any_sync")


def _int32(value: Value) -> Value:
    return value


def model_int64(value: Value) -> Value:
    """The stand-in of ``cutlass.Int64``: the type of a 64-bit word for
    ``Launches.word``."""
    return value


def _uint32(value: Value) -> Value:
    return value & 0xFFFFFFFF


_WIDTH: dict[Callable[[Value], Value], int] = {_int32: 4, _uint32: 4, model_int64: 8}


def _lanewise(
    scalar: Callable[..., int], vector: Callable[[Value, Value], np.ndarray]
) -> Callable[..., Value]:
    def call(*values: Value) -> Value:
        if any(isinstance(value, np.ndarray) for value in values):
            result = values[0]
            for value in values[1:]:
                result = vector(result, value)
            return result
        return scalar(*values)

    return call


def _select(condition: object, yes: Value, no: Value) -> Value:
    if isinstance(condition, np.ndarray):
        return np.where(condition, yes, no)
    return yes if condition else no


def _lane_zero(condition: object) -> bool:
    """An ``if`` over a lane mask: its body runs once, as lane 0."""
    if isinstance(condition, np.ndarray):
        assert condition.tolist() == [True] + [False] * (LANES - 1), condition
        return True
    return bool(condition)


class _Rewrite(ast.NodeTransformer):
    """The device operations as yields, and the two lane idioms."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        name = ast.unparse(node.func)
        operation = name.removeprefix("cute.arch.")
        operands = [*node.args, *(keyword.value for keyword in node.keywords)]
        if name.endswith("." + device.PRODUCER_TASK):
            # A producer's task of a row: its stores are memory operations.
            operation = "task"
            operands = [ast.Constant(name.rsplit(".", 1)[0]), *operands]
        elif name.endswith("." + device.PRODUCER_IDLE_END):
            # Where a producer's tasks that store nothing end: it reads.
            operation = "idle_end"
            operands = [ast.Constant(name.rsplit(".", 1)[0]), *operands]
        elif operation not in _YIELDING or operation == name:
            return node
        return ast.Yield(
            value=ast.Tuple(elts=[ast.Constant(operation), *operands], ctx=ast.Load())
        )

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        return ast.Call(
            func=ast.Name("_select", ast.Load()),
            args=[node.test, node.body, node.orelse],
            keywords=[],
        )

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        node.test = ast.Call(
            func=ast.Name("_lane_zero", ast.Load()), args=[node.test], keywords=[]
        )
        return node


class Launches:
    """The launches of one launch state: the state's words, the grid, and
    the rows the producers' tasks have written in the launch at hand."""

    def __init__(
        self,
        *,
        ctas: int,
        tasks: int,
        chunk: int,
        producers: int = 1,
        idle_end: Callable[[int, int], int] | None = None,
    ) -> None:
        self.ctas = ctas
        self.tasks = tasks
        self.producers = producers
        # What a producer's ``device.PRODUCER_IDLE_END`` returns for a task:
        # the task itself where it stores something (every task, by default).
        self.idle_end = idle_end if idle_end is not None else lambda _, task: task
        self.memory = bytearray(device.state_bytes(tasks, chunk))
        # 64-bit words outside the state, by address.
        self.outside: dict[int, int] = {}
        # Calls of each producer's task per row, in this launch, and the
        # calls in their order: (producer, row).
        self.ran = [[0] * tasks for _ in range(producers)]
        self.order: list[tuple[int, int]] = []
        self._producers = {
            device.producer_module(index): index for index in range(producers)
        }
        # Memory operations of each warp, by the warp's name.
        self.operations: dict[str, list[str]] = {}

    def idle(self, producer: int, row: int) -> bool:
        """Whether ``producer``'s task of ``row`` stores nothing."""
        return self.idle_end(producer, row) > row

    def written(self, row: int) -> bool:
        """Every producer's task of ``row`` has run, once; a task that
        stores nothing need not have."""
        return all(
            ran[row] == 1 or (ran[row] == 0 and self.idle(producer, row))
            for producer, ran in enumerate(self.ran)
        )

    def next_launch(self) -> None:
        self.ran = [[0] * self.tasks for _ in range(self.producers)]
        self.order = []
        self.operations = {}

    # -- memory -------------------------------------------------------------
    def _slot(self, dtype: Callable[[Value], Value], address: int) -> tuple[int, int]:
        offset = address - STATE_ADDRESS
        width = _WIDTH[dtype]
        assert offset >= 0 and offset + width <= len(self.memory), (offset, width)
        return offset, width

    def _read(self, dtype: Callable[[Value], Value], address: int) -> int:
        if address in self.outside:
            assert dtype is model_int64, dtype
            return self.outside[address]
        offset, width = self._slot(dtype, address)
        return int.from_bytes(
            self.memory[offset : offset + width], "little", signed=dtype is not _uint32
        )

    def _write(self, dtype: Callable[[Value], Value], address: int, value: int) -> None:
        offset, width = self._slot(dtype, address)
        mask = (1 << (8 * width)) - 1
        self.memory[offset : offset + width] = (value & mask).to_bytes(width, "little")

    def word(self, index: int, dtype: Callable[[Value], Value] = _uint32) -> int:
        """Word ``index`` of the state (a 64-bit word from its low half)."""
        return self._read(dtype, STATE_ADDRESS + 4 * index)

    def perform(self, name: str, operation: Operation) -> object:
        """Warp ``name``'s next operation on the state; what the warp gets
        back."""
        kind, *operands = operation
        assert isinstance(kind, str)
        if kind in _MEMORY_OPS:
            self.operations.setdefault(name, []).append(kind)
            dtype, address = cast("Pointer", operands[0])
            if kind == "load":
                assert operands[1] is dtype
                if isinstance(address, np.ndarray):
                    return np.array(
                        [self._read(dtype, lane) for lane in address.tolist()],
                        dtype=np.int64,
                    )
                return self._read(dtype, int(address))
            value = int(cast("int", operands[1]))
            old = self._read(dtype, int(address))
            new = {
                "store": value,
                "atomic_add": old + value,
                "atomic_max": max(old, value),
                "atomic_exch": value,
            }[kind]
            self._write(dtype, int(address), new)
            return None if kind == "store" else old
        if kind == "task":
            module, row, address = operands[:3]
            assert address == STATE_ADDRESS
            assert isinstance(module, str) and isinstance(row, int | np.integer)
            assert 0 <= row < self.tasks
            self.ran[self._producers[module]][int(row)] += 1
            self.order.append((self._producers[module], int(row)))
            return None
        if kind == "idle_end":
            module, row, address = operands[:3]
            assert address == STATE_ADDRESS
            assert isinstance(module, str) and isinstance(row, int | np.integer)
            assert 0 <= row < self.tasks
            end = self.idle_end(self._producers[module], int(row))
            assert row <= end <= self.tasks, (row, end)
            return end
        if kind == "vote_all_sync":
            return bool(np.all(operands[0]))
        if kind == "vote_any_sync":
            return bool(np.any(operands[0]))
        # A warp a test holds back passes its turn.
        assert kind == "sleep", kind
        return None

    # -- warps --------------------------------------------------------------
    def warp(
        self,
        lines: Sequence[str],
        *,
        cta: int = 0,
        warp: int = 0,
        thread: int | None = None,
        names: dict[str, object] | None = None,
    ) -> Warp:
        """``lines`` as one warp of CTA ``cta``, or as the single thread
        ``thread`` of that warp.  ``names`` are further names the lines
        read."""
        lanes: Value = np.arange(LANES, dtype=np.int64) if thread is None else thread
        arch = types.SimpleNamespace(
            lane_idx=lambda: lanes,
            warp_idx=lambda: warp,
            make_warp_uniform=lambda value: value,
            thread_idx=lambda: (lanes, warp, 0),
            block_idx=lambda: (cta, 0, 0),
            grid_dim=lambda: (self.ctas, 1, 1),
            shuffle_sync=lambda value, lane: (
                int(value[lane]) if isinstance(value, np.ndarray) else value
            ),
            sync_warp=lambda: None,
            fence_proxy=lambda kind: None,
            fence_acq_rel_gpu=lambda: None,
            griddepcontrol_wait=lambda: None,
        )
        namespace: dict[str, object] = {
            "cutlass": types.SimpleNamespace(
                Int32=_int32, Int64=model_int64, Uint32=_uint32, Boolean=bool
            ),
            "cute": types.SimpleNamespace(
                arch=arch,
                AddressSpace=types.SimpleNamespace(gmem="gmem"),
                make_ptr=lambda dtype, address, space: (dtype, address),
            ),
            device.STATE: types.SimpleNamespace(
                iterator=types.SimpleNamespace(toint=lambda: STATE_ADDRESS)
            ),
            "min": _lanewise(min, np.minimum),
            "max": _lanewise(max, np.maximum),
            "_select": _select,
            "_lane_zero": _lane_zero,
            **(names or {}),
        }
        # A generator whatever the lines hold.
        source = "def _warp():\n" + textwrap.indent(
            "\n".join([*lines, "if False:", "    yield"]), "    "
        )
        tree = ast.fix_missing_locations(_Rewrite().visit(ast.parse(source)))
        exec(compile(tree, "<companion model>", "exec"), namespace)
        return cast("Callable[[], Warp]", namespace["_warp"])()

    def run(
        self, warps: dict[str, Warp], schedule: random.Random, *, steps: int = 200_000
    ) -> None:
        """Move the warps in the schedule's order until every one has ended."""
        pending: dict[str, Operation] = {}
        live = dict(warps)
        for name in list(live):
            try:
                pending[name] = next(live[name])
            except StopIteration:
                del live[name]
        for _ in range(steps):
            if not live:
                return
            name = schedule.choice(sorted(live))
            result = self.perform(name, pending[name])
            try:
                pending[name] = live[name].send(result)
            except StopIteration:
                del live[name]
        raise AssertionError(f"warps still running after {steps} steps: {sorted(live)}")


def consumer_lines(
    setup: Iterable[str], wait: Iterable[str], finish: Iterable[str] = ()
) -> list[str]:
    """A consumer's TMA warp: ``setup`` once, then ``wait`` for each of its
    ``tiles`` (pairs of rows the wait names ``tile_first`` and ``tile_end``),
    each followed by ``after_wait(tile_first, tile_end)``, then ``finish``."""
    return [
        *setup,
        "for tile_first, tile_end in tiles:",
        *("    " + line for line in wait),
        "    after_wait(tile_first, tile_end)",
        *finish,
    ]
