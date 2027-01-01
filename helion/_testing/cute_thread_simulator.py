"""Execute scalar CuTe thread programs on CPU for tests."""

from __future__ import annotations

import ast
import inspect
import itertools
import math
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import torch

import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


def execute_pointwise_thread_program(
    source: str,
    inputs: Sequence[object],
    *,
    int32: Callable[[int], object] | None = None,
    int64: Callable[[int], object] = int,
    expected_writes: int | None = None,
) -> tuple[torch.Tensor, list[tuple[int, ...]]]:
    """Execute the actual scalar program for every launched CTA/thread on CPU.

    An atomic add is an add in place, of any tensor and any number of times:
    it is no store, so it does not count toward the output's ownership.  A
    register tensor is a list of its element type's zeros.

    A program that calls ``cute.arch.shuffle_sync`` runs the 32 threads of
    each warp in lockstep (consecutive linear thread ids, x fastest), each
    until its next shuffle: every lane of a complete warp must reach each
    shuffle together, at the same call of the source, and each reads the
    value of the lane its index names (``mask=0xffffffff``,
    ``mask_and_clamp=31``: the index's low five bits).
    """
    writes: dict[tuple[int, int], int] = {}

    def scalar(tensor: torch.Tensor) -> object:
        # Keep narrow signed loads typed: CuTe uses their source width when
        # it zero-extends into a wider unsigned integer.
        if tensor.dtype in (torch.int8, torch.int16, torch.int32):
            return tensor.numpy()[()]
        return tensor.item()

    def unsigned(value: int, bits: int) -> int:
        if isinstance(value, np.signedinteger):
            bits = min(bits, value.dtype.itemsize * 8)
        return int(value) % (1 << bits)

    def device_range(start: int, *args: int) -> object:
        values = range(start, *args)
        if isinstance(start, np.integer):
            return map(type(start), values)
        return values

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor, self.offset = tensor, int(offset)

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset))

        def load(self) -> object:
            storage = self.tensor.as_strided(
                (self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
            offset = int(self.tensor.storage_offset()) + self.offset
            assert 0 <= offset < storage.numel()
            return scalar(storage[offset])

        def store(self, value: float | bool) -> None:
            storage = self.tensor.as_strided(
                (self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
            offset = int(self.tensor.storage_offset()) + self.offset
            assert 0 <= offset < storage.numel()
            key = (self.tensor.untyped_storage().data_ptr(), offset)
            writes[key] = writes.get(key, 0) + 1
            storage[offset] = value

        @property
        def llvm_ptr(self) -> Pointer:
            return self

        def add(self, value: float) -> None:
            storage = self.tensor.as_strided(
                (self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
            offset = int(self.tensor.storage_offset()) + self.offset
            assert 0 <= offset < storage.numel()
            storage[offset] += value

    class TensorRef:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor
            self.iterator = Pointer(tensor)
            self.layout = SimpleNamespace(stride=tensor.stride())

        def __getitem__(self, key: int | tuple[int, ...]) -> object:
            return scalar(self.tensor[key])

    current: dict[str, tuple[int, ...]] = {"block": (0, 0, 0), "thread": (0, 0, 0)}
    launches: list[tuple[int, ...]] = []

    def launcher(
        function: Callable[..., None],
        grid: tuple[int, ...],
        *arguments: object,
        block: tuple[int, ...],
    ) -> None:
        launches.append(block)
        args = [
            TensorRef(arg) if isinstance(arg, torch.Tensor) else arg
            for arg in arguments
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            current["block"] = (*cta, *((0,) * (3 - len(cta))))
            if not inspect.isgeneratorfunction(function):
                for thread in itertools.product(*(range(size) for size in block)):
                    current["thread"] = thread
                    function(*args)
                continue
            sizes = (*block, 1, 1)[:3]
            ordered: list[tuple[int, ...]] = [
                (x, y, z)
                for z in range(sizes[2])
                for y in range(sizes[1])
                for x in range(sizes[0])
            ]
            for first in range(0, len(ordered), 32):
                run_warp(function, args, ordered[first : first + 32])

    def run_warp(
        function: Callable[..., Any],
        args: list[object],
        warp: list[tuple[int, ...]],
    ) -> None:
        lanes = []
        for thread in warp:
            current["thread"] = thread
            lanes.append(function(*args))
        replies: list[object] = [None] * len(warp)
        while True:
            requests = []
            for lane, (thread, program) in enumerate(zip(warp, lanes, strict=True)):
                current["thread"] = thread
                try:
                    requests.append(program.send(replies[lane]))
                except StopIteration:
                    requests.append(None)
            if all(request is None for request in requests):
                return
            # Every lane of a complete warp is at the same shuffle.
            assert (
                len(warp) == 32
                and None not in requests
                and len({request[0] for request in requests}) == 1
            ), "a shuffle that not every lane of a complete warp reaches"
            for _, _, _, mask, clamp in requests:
                assert (int(mask), int(clamp)) == (0xFFFFFFFF, 31)
            values = [request[1] for request in requests]
            replies = [values[int(request[2]) & 31] for request in requests]

    class _Shuffles(ast.NodeTransformer):
        """``cute.arch.shuffle_sync(v, i, mask=m, mask_and_clamp=c)``
        becomes ``(yield (site, v, i, m, c))``, ``site`` numbering the call
        in the source: the launcher answers each lane."""

        def __init__(self) -> None:
            self.sites = 0

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if ast.unparse(node.func) != "cute.arch.shuffle_sync":
                return node
            options = {keyword.arg: keyword.value for keyword in node.keywords}
            assert len(node.args) == 2 and set(options) == {"mask", "mask_and_clamp"}
            self.sites += 1
            site = ast.Constant(self.sites)
            return ast.Yield(
                value=ast.Tuple(
                    elts=[
                        site,
                        *node.args,
                        options["mask"],
                        options["mask_and_clamp"],
                    ],
                    ctx=ast.Load(),
                )
            )

    tree = ast.parse(source)
    body = []
    shuffles = _Shuffles()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
            node = shuffles.visit(node)
        body.append(node)
    namespace: dict[str, Any] = {
        "helion": helion,
        "torch": torch,
        "operator": operator,
        "range": device_range,
        "_cute_python_mod": operator.mod,
        "cutlass": SimpleNamespace(
            Int8=lambda v: np.asarray(v).astype(np.int8)[()],
            Int16=lambda v: np.asarray(v).astype(np.int16)[()],
            Int32=int32 or (lambda v: np.asarray(v).astype(np.int32)[()]),
            Int64=int64,
            Uint32=lambda v: np.uint32(unsigned(v, 32)),
            Uint64=lambda v: np.uint64(unsigned(v, 64)),
            Float32=float,
            Float64=float,
            Boolean=bool,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: current["block"],
                thread_idx=lambda: current["thread"],
                atomic_add=lambda pointer, val, sem=None: pointer.add(val),
            ),
            # Of two values of one type; a NaN stays where the call says so.
            math=SimpleNamespace(
                max=lambda a, b, propagate_nan=False: type(a)(
                    (np.maximum if propagate_nan else np.fmax)(a, b)
                ),
                min=lambda a, b, propagate_nan=False: type(a)(
                    (np.minimum if propagate_nan else np.fmin)(a, b)
                ),
            ),
            crd2idx=lambda coordinates, layout: sum(
                int(coordinate) * int(stride)
                for coordinate, stride in zip(coordinates, layout.stride, strict=True)
            ),
            make_rmem_tensor=lambda shape, dtype: [dtype(0)] * math.prod(shape),
        ),
        "_default_cute_launcher": launcher,
        "_next_power_of_2": lambda value: 1 << (value - 1).bit_length(),
        # The join of a value two branches assign: the type of the one before.
        "_cute_join_cast": lambda value, like, exact=False: type(like)(value),
        "_cute_lane_value": lambda value, *lanes: value,
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            "<pointwise-thread-model>",
            "exec",
        ),
        namespace,
    )
    wrapper = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    result = namespace[wrapper](*inputs)
    assert len(writes) == (
        result.numel() if expected_writes is None else expected_writes
    )
    assert set(writes.values()) <= {1}, "duplicate or missing output ownership"
    return result, launches
