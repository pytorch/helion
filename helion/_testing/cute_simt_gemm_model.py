"""Run the packed layout of the exact fp32 GEMM on the CPU, thread by thread.

The generated module runs as it is, with Python numbers for the device's
scalars, and so do the helpers of ``_simt_gemm_runtime``; what they read and
write goes through a model of the memories that knows addresses:

* An asynchronous copy reads global memory when it is issued.  It has to lie
  inside the operand's storage, at an address that is a multiple of its size.
* Its bytes reach shared memory at once, or when the thread waits for it
  (``late_copies``): a program that is right for both does not write a buffer
  that another thread still reads, and does not read one before it is filled.
* Shared memory starts out as NaN, and every access has to be aligned and
  inside the block's allocation.
* ``cute.arch.sync_threads()`` is a barrier: every thread of a CTA runs up to
  it before one passes it.

Values are double precision numbers, so integers small enough for their sums
of products to be exact in single precision give the device's results.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import field
import itertools
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest import mock

import torch

import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

_SHARED_BASE = 1 << 12
_GLOBAL_BASE = 1 << 32


@dataclass
class _Memory:
    """The global storages of a launch and the shared memory of one CTA."""

    storages: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    shared: list[float] = field(default_factory=list)
    late_copies: bool = False
    pending: dict[tuple[int, ...], list[tuple[int, list[float]]]] = field(
        default_factory=dict
    )
    thread: tuple[int, ...] = (0, 0, 0)
    block_index: tuple[int, ...] = (0, 0, 0)
    copies: dict[int, int] = field(default_factory=dict)

    def address(self, tensor: torch.Tensor) -> int:
        key = tensor.untyped_storage().data_ptr()
        for base, storage in self.storages:
            if storage.untyped_storage().data_ptr() == key:
                return base + int(tensor.storage_offset()) * 4
        words = tensor.untyped_storage().nbytes() // 4
        flat = torch.empty(0).set_(tensor.untyped_storage(), 0, (words,), (1,))
        base = _GLOBAL_BASE * (len(self.storages) + 1)
        self.storages.append((base, flat))
        return base + int(tensor.storage_offset()) * 4

    def read_global(self, address: int, words: int) -> list[float]:
        assert address % (4 * words) == 0, f"a {4 * words}-byte copy from {address:#x}"
        base, storage = self.storages[address // _GLOBAL_BASE - 1]
        first = (address - base) // 4
        assert first >= 0 and first + words <= storage.numel(), "outside the operand"
        return storage[first : first + words].tolist()

    def _shared_index(self, address: int, words: int) -> int:
        assert address % (4 * words) == 0, f"{4 * words} shared bytes at {address:#x}"
        first = (address - _SHARED_BASE) // 4
        assert first >= 0 and first + words <= len(self.shared), "outside the block"
        return first

    def read_shared(self, address: int, words: int) -> list[float]:
        first = self._shared_index(address, words)
        return self.shared[first : first + words]

    def write_shared(self, address: int, values: list[float]) -> None:
        first = self._shared_index(address, len(values))
        self.shared[first : first + len(values)] = values

    def copy(self, dst: int, src: int, nbytes: int, read: int) -> None:
        values = self.read_global(src, nbytes // 4) if read else [0.0] * (nbytes // 4)
        self.copies[nbytes] = self.copies.get(nbytes, 0) + 1
        if self.late_copies:
            self.pending.setdefault(self.thread, []).append((dst, values))
        else:
            self.write_shared(dst, values)

    def wait(self, groups: int) -> None:
        assert groups == 0
        for dst, values in self.pending.pop(self.thread, []):
            self.write_shared(dst, values)


class _GlobalPointer:
    def __init__(self, memory: _Memory, tensor: torch.Tensor, offset: int = 0) -> None:
        self.memory, self.tensor, self.offset = memory, tensor, offset

    def __add__(self, offset: int) -> _GlobalPointer:
        return _GlobalPointer(self.memory, self.tensor, self.offset + offset)

    def toint(self) -> int:
        return self.memory.address(self.tensor) + self.offset * 4

    def store(self, value: float) -> None:
        address = self.toint()
        base, storage = self.memory.storages[address // _GLOBAL_BASE - 1]
        storage[(address - base) // 4] = value


@dataclass(frozen=True)
class _SharedTensor:
    memory: _Memory
    address: int
    stride: tuple[int, ...]

    def __getitem__(self, index: tuple[int, ...]) -> float:
        offset = sum(i * s for i, s in zip(index, self.stride, strict=True))
        return self.memory.read_shared(self.address + offset * 4, 1)[0]


class _Barriers(ast.NodeTransformer):
    """``cute.arch.sync_threads()`` becomes ``yield``."""

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        if ast.unparse(node) == "cute.arch.sync_threads()":
            return ast.copy_location(ast.Expr(ast.Yield(value=None)), node)
        return node


def _multiply_add(
    factor: tuple[float, float],
    pair: tuple[float, float],
    total: tuple[float, float],
    *,
    rnd: str,
    ftz: bool,
) -> tuple[float, float]:
    assert rnd == "rn" and not ftz
    return factor[0] * pair[0] + total[0], factor[1] * pair[1] + total[1]


def run_packed_gemm(
    source: str,
    inputs: tuple[torch.Tensor, ...],
    *,
    late_copies: bool = False,
    last_thread_first: bool = False,
) -> tuple[torch.Tensor, dict[int, int]]:
    """The result of the generated wrapper, and its copies by size.

    Between two barriers one thread runs after the other, the last one first if
    ``last_thread_first``: each order shows the values that a thread overwrites
    before the threads behind it have read them.
    """
    from helion._compiler.cute import _simt_gemm_runtime as runtime
    from helion._compiler.cute import simt_gemm_packed as packed

    memory = _Memory(late_copies=late_copies)
    allocated: dict[tuple[int, ...], int] = {}

    def alloc_smem(_dtype: object, words: int, *, alignment: int) -> SimpleNamespace:
        # One allocation: the operands' buffers and the finished tiles.  A
        # persistent CTA comes back to the same one for its next tile.
        assert allocated.get(memory.thread, words) == words, "a second allocation"
        allocated[memory.thread] = words
        assert len(set(allocated.values())) == 1 and _SHARED_BASE % alignment == 0
        memory.shared = memory.shared or [math.nan] * words
        return SimpleNamespace(toint=lambda: _SHARED_BASE)

    def launcher(
        function: Callable[..., Iterator[None]],
        grid: tuple[int, ...],
        *arguments: torch.Tensor | int,
        block: tuple[int, ...],
    ) -> None:
        args = [
            SimpleNamespace(
                iterator=_GlobalPointer(memory, argument),
                layout=SimpleNamespace(stride=argument.stride()),
            )
            if isinstance(argument, torch.Tensor)
            else argument
            for argument in arguments
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            memory.block_index = (*cta, 0, 0)[:3]
            memory.shared, memory.pending = [], {}
            allocated.clear()
            running = [
                (thread, function(*args))
                for thread in itertools.product(*(range(size) for size in block))
            ]
            if last_thread_first:
                running.reverse()
            while running:
                waiting = []
                for thread, program in running:
                    memory.thread = thread
                    if next(program, StopIteration) is not StopIteration:
                        waiting.append((thread, program))
                assert len(waiting) in (0, len(running)), "a thread left the barriers"
                running = waiting
            assert not memory.pending, "a copy no thread waited for"

    scalars = SimpleNamespace(
        Int32=int, Int64=int, Float32=float, range_constexpr=range
    )
    device = SimpleNamespace(
        arch=SimpleNamespace(
            block_idx=lambda: memory.block_index,
            thread_idx=lambda: memory.thread,
            alloc_smem=alloc_smem,
            cp_async_commit_group=lambda: None,
            cp_async_wait_group=memory.wait,
            fma_packed_f32x2=_multiply_add,
        ),
        make_rmem_tensor=lambda words, _dtype: [math.nan] * words,
        make_layout=lambda shape, *, stride: SimpleNamespace(stride=stride),
        make_tensor=lambda pointer, layout: _SharedTensor(
            memory, pointer.toint(), layout.stride
        ),
    )
    body: list[ast.stmt] = []
    for node in _Barriers().visit(ast.parse(source)).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        body.append(node)
    namespace: dict[str, Any] = {
        "helion": helion,
        "torch": torch,
        "cutlass": scalars,
        "cute": device,
        packed.RUNTIME: runtime,
        # (a value that the branches of an ``if`` give one type)
        "_cute_join_cast": lambda value, *_types: value,
        "_default_cute_launcher": launcher,
    }
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, "<packed-gemm-model>", "exec"), namespace)
    wrapper = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    stand_ins = {
        "cutlass": scalars,
        "cute": device,
        "cp_async_4": lambda dst, src: memory.copy(dst, src, 4, 4),
        "cp_async_16": lambda dst, src: memory.copy(dst, src, 16, 16),
        "cp_async_4_zfill": lambda dst, src, read: memory.copy(dst, src, 4, read),
        "cp_async_16_zfill": lambda dst, src, read: memory.copy(dst, src, 16, read),
        "ldg_v4_f32": lambda src: memory.read_global(src, 4),
        "ldg_v4_f32_pred": lambda src, inside: (
            memory.read_global(src, 4) if inside else [0.0] * 4
        ),
        "lds_v4_f32": lambda address: memory.read_shared(address, 4),
        "sts_v4_f32": lambda address, *values: memory.write_shared(
            address, list(values)
        ),
    }
    with mock.patch.multiple(runtime, **stand_ins):
        result = namespace[wrapper](*inputs)
    return result, memory.copies
