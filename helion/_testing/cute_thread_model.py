"""Run generated CuTe scalar code thread by thread on the CPU.

Cutlass scalars are Python numbers and ``cutlass.range_constexpr`` runs as
Python ``range``. Every launched CTA and thread runs in turn, and nothing
is compiled.  ``cute.arch.sync_threads()`` is a barrier:
every thread of a CTA runs up to it before one passes it.  The model asserts
that none waits at another barrier or has ended, which can hang the device.
The CTAs can run in reverse launch order, and the values stored per element
are returned: a program that is free of races between CTAs has one result in
both orders, and a pointwise one stores every element once.

A grouped reduce of the backend (``_cute_grouped_reduce_warp``,
``_cute_grouped_reduce_shared_two_stage`` and
``_cute_grouped_reduce_shared_tree``) is a collective as well: every
thread of the CTA reaches it, then each receives the combine of the values
of its group, the lanes that share ``lane // group_span`` and ``lane %
pre``, in lane order.  So is a ``cute.arch.warp_reduction_sum`` or
``warp_reduction_max``, or the minimum index of an argmax (a group of
``threads_in_group`` consecutive lanes).
That is the set the helpers combine, not their order of operations: values
whose combines round alike in every order (integers held exactly) give the
device's results.  The device's shuffles pair hardware lanes whatever lane
a grouped reduce passes, so the model asserts that the lane each thread
passes is its linear index in the CTA (``x`` fastest): generated code whose
lane expression departed from the launch would be grouped otherwise on the
device.  It also asserts the group sizes for which the helpers combine that
set: the groups tile the CTA; a warp's butterfly shuffles at offsets
``group_span // 2``, ..., 1, which pair aligned groups of ``group_span``
lanes only when that is a power of two within a warp (``threads_in_group``
for a warp reduction), with ``pre`` dividing it; the two-stage form takes
whole warps per group, and both shared-memory forms the CTA's group count
(the tree, which takes any span, its thread count as well).  A NaN, which the
model's ``max`` and ``min`` would not propagate as the device does, and a
combine the model does not know are refused.

``%`` is C's, as on the device: it has the sign of the dividend.  Where Python's
differs, one of two floats is computed so and one of two integers is refused, since
the DSL folds two integer constants as Python does.
"""

from __future__ import annotations

import ast
import ctypes
import inspect
import itertools
import math
import operator
import re
import struct
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import torch

from .._compiler.cute.thread_budget import checked_thread_block_dims
from .cute_cta_emulator import _numeric_extremum

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing_extensions import Self


class _Uint32(int):
    def __new__(cls, value: int) -> Self:
        return int.__new__(cls, int(value) & 0xFFFFFFFF)


class _Float32(float):
    def __new__(cls, value: float) -> Self:
        # An explicit cast rounds even when the next operation widens
        # again (a double product passed through .float() to an atomic).
        return float.__new__(cls, ctypes.c_float(value).value)

    def bitcast(self, target: type) -> _Uint32:
        assert target is _Uint32
        return _Uint32(struct.unpack("I", struct.pack("f", self))[0])


class _Uint16(int):
    mlir_type = torch.uint16

    def bitcast(self, target: object) -> float:
        assert target is _bfloat16
        return struct.unpack("f", struct.pack("I", self << 16))[0]


def _bfloat16(value: float) -> float:
    return torch.tensor(value, dtype=torch.bfloat16).item()


def _multiply_word(
    args: tuple[int], *, asm: str, constraints: str, dtype: type, is_pure: bool
) -> int:
    """One high or low word of a Philox round's unsigned product."""
    match = re.search(r"mul\.(lo|hi)\.u32 product, (\d+), operand1;", asm)
    assert is_pure and constraints == "=l,l" and match is not None
    (word,) = args
    product = (word & 0xFFFFFFFF) * int(match[2])
    return product >> 32 if match[1] == "hi" else product & 0xFFFFFFFF


class ThreadProgramRun(NamedTuple):
    result: object
    #: The values stored per element, by ``(storage address, element)``.
    stored: dict[tuple[int, int], list[float]]
    #: ``(grid, block)`` of every launch.
    launches: list[tuple[tuple[int, ...], tuple[int, ...]]]


# The grouped reduces of ``helion._compiler.cute.reduce_helpers``: (value,
# reduction type, identity, lane, ...) with ``pre`` and ``group_span``.
_GROUPED_REDUCES = frozenset(
    {
        "_cute_grouped_reduce_warp",
        "_cute_grouped_reduce_shared_two_stage",
        "_cute_grouped_reduce_shared_tree",
    }
)
_COMBINES: dict[str, Callable[..., Any]] = {
    "sum": operator.add,
    "max": max,
    "min": min,
}


# ``cute.arch`` warp reductions as ``reduction_expr`` emits them, with their
# reduction types (``warp_reduction_max`` also passes its NaN-propagating
# ``op``, which a combine of integers does not need).
_WARP_REDUCTIONS = {"warp_reduction_sum": "sum", "warp_reduction_max": "max"}


class _GroupedReduce(NamedTuple):
    value: object
    reduction_type: str
    #: The lane the call passes; ``None`` for a warp reduction, which passes
    #: none and combines hardware lanes.
    lane: int | None
    pre: int
    group_span: int
    #: The group count the shared-memory forms size their slots by, and the
    #: thread count the tree does; ``None`` where the call passes none.
    group_count: int | None
    num_threads: int | None


def _is_warp_group(lanes: int) -> bool:
    """Whether a butterfly over ``lanes`` lanes pairs aligned groups of that
    many: a power of two within a warp."""
    return 0 < lanes <= 32 and lanes & (lanes - 1) == 0


def _grouped_reduce(
    value: object,
    reduction_type: str,
    identity: object,
    lane: int,
    *lane_parts: int,
    pre: int,
    group_span: int,
    group_count: int | None = None,
    num_threads: int | None = None,
    _helper: str,
    **options: object,
) -> _GroupedReduce:
    """A grouped reduce call's request.  The shared-memory forms pass the
    lane in group and its residue as well, which follow from the lane."""
    lane = int(lane)
    parts = tuple(int(part) for part in lane_parts)
    sizes = f"pre={pre}, group_span={group_span}"
    assert reduction_type in _COMBINES, f"the model has no {reduction_type!r}"
    assert group_span % pre == 0, f"{_helper} over {sizes}"
    if _helper == "_cute_grouped_reduce_warp":
        assert _is_warp_group(group_span), f"{_helper} over {sizes}"
        assert parts == () and group_count is None, f"{_helper} with {parts}"
    else:
        assert parts == (lane % group_span, lane % group_span % pre), (
            f"lane {lane} with parts {parts} ({sizes})"
        )
        assert group_count is not None, f"{_helper} without a group count"
        group_count = int(group_count)
        if _helper == "_cute_grouped_reduce_shared_two_stage":
            assert group_span % 32 == 0, f"{_helper} over {sizes}"
        else:
            assert num_threads is not None, f"{_helper} without a thread count"
            num_threads = int(num_threads)
    return _GroupedReduce(
        value, reduction_type, lane, pre, group_span, group_count, num_threads
    )


def _warp_reduction(
    value: object, reduction_type: str, *, threads_in_group: int = 32
) -> _GroupedReduce:
    """A warp reduction's request: groups of ``threads_in_group``
    consecutive hardware lanes."""
    assert _is_warp_group(threads_in_group), (
        f"warp reduction over {threads_in_group} lanes"
    )
    return _GroupedReduce(value, reduction_type, None, 1, threads_in_group, None, None)


def _mod(left: float, right: float) -> float:
    if isinstance(left, float) or isinstance(right, float):
        if math.isinf(left) or right == 0:
            return math.nan
        return math.fmod(left, right)
    remainder = left % right
    assert remainder == 0 or (left < 0) == (right < 0), (
        f"{left} % {right} of integers is not the same in Python and on the device"
    )
    return remainder


class _Barriers(ast.NodeTransformer):
    """``cute.arch.sync_threads()`` as a statement becomes ``yield``, and a
    grouped reduce or a warp reduction becomes ``(yield <its request>)``: the
    thread's result is what the driver sends back.  ``a % b`` becomes
    ``_mod(a, b)``."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Mod):
            return node
        call = ast.Call(
            func=ast.Name(id="_mod", ctx=ast.Load()),
            args=[node.left, node.right],
            keywords=[],
        )
        return ast.copy_location(call, node)

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "sync_threads"
        ):
            return ast.copy_location(ast.Expr(ast.Yield(value=None)), node)
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in _GROUPED_REDUCES:
            request = ast.Call(
                func=ast.Name(id="_grouped_reduce", ctx=ast.Load()),
                args=node.args,
                keywords=[
                    *node.keywords,
                    ast.keyword(arg="_helper", value=ast.Constant(node.func.id)),
                ],
            )
            return ast.copy_location(ast.Yield(value=request), node)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("warp_reduction")
            and ast.unparse(node.func.value) == "cute.arch"
        ):
            reduction = _WARP_REDUCTIONS.get(node.func.attr)
            if (
                node.func.attr == "warp_reduction"
                and len(node.args) == 2
                and ast.unparse(node.args[1]) == "_cute_nan_min"
            ):
                reduction = "min"
            if reduction is None:
                return node
            request = ast.Call(
                func=ast.Name(id="_warp_reduction", ctx=ast.Load()),
                args=[node.args[0], ast.Constant(reduction)],
                keywords=[
                    keyword
                    for keyword in node.keywords
                    if keyword.arg == "threads_in_group"
                ],
            )
            return ast.copy_location(ast.Yield(value=request), node)
        return node


def _linear_thread_index(thread: tuple[int, ...], block: tuple[int, ...]) -> int:
    """``thread``'s index in a CTA of ``block`` threads, ``x`` fastest: the
    hardware lane order that the device's shuffles pair."""
    return sum(index * math.prod(block[:axis]) for axis, index in enumerate(thread))


def _grouped_results(
    requests: list[tuple[tuple[int, ...], _GroupedReduce | None]],
    block: tuple[int, ...],
) -> dict[tuple[int, ...], object]:
    """Each thread's result of the collective the CTA's threads stopped at:
    nothing at a barrier, its group's combine at a grouped reduce."""
    kinds = {request is None for _thread, request in requests}
    if kinds <= {True}:
        return {}
    assert kinds == {False} and len(requests) == math.prod(block), (
        "a grouped reduce that not every thread of the CTA reaches"
    )
    reduces = [(thread, request) for thread, request in requests if request is not None]
    lanes = {}
    for thread, request in reduces:
        lane = _linear_thread_index(thread, block)
        assert request.lane in {None, lane}, (
            f"thread {thread} of a {block} CTA passes lane {request.lane}; "
            "the device combines hardware lanes"
        )
        lanes[thread] = lane
    sites = {request._replace(value=None, lane=None) for _thread, request in reduces}
    assert len(sites) == 1, f"threads at different grouped reduces: {sites}"
    ((_, reduction_type, _, pre, group_span, group_count, num_threads),) = sites
    threads = math.prod(block)
    assert (
        threads % group_span == 0
        and group_count in {None, threads // group_span}
        and num_threads in {None, threads}
    ), f"a {block} CTA in groups of {group_span} ({group_count=}, {num_threads=})"
    for _thread, request in reduces:
        value = request.value
        assert not (isinstance(value, float) and math.isnan(value)), (
            "a NaN, which the device's combine propagates"
        )
    combine = _COMBINES[reduction_type]
    groups: dict[tuple[int, int], list[tuple[int, object]]] = {}
    for thread, request in reduces:
        lane = lanes[thread]
        key = (lane // group_span, lane % group_span % pre)
        groups.setdefault(key, []).append((lane, request.value))
    totals = {}
    for key, members in groups.items():
        values = [value for _lane, value in sorted(members, key=operator.itemgetter(0))]
        total = values[0]
        for value in values[1:]:
            total = combine(total, value)
        totals[key] = total
    return {
        thread: totals[(lane // group_span, lane % group_span % pre)]
        for thread, lane in lanes.items()
    }


def execute_thread_program(
    source: str,
    inputs: tuple[object, ...],
    *,
    reverse_ctas: bool = False,
    reverse_threads: bool = False,
    members: tuple[torch.Tensor, ...] = (),
) -> ThreadProgramRun:
    """Call the wrapper of ``source`` with ``inputs``, running the kernel
    for every launched CTA and thread in turn. Only addresses of ``members``
    are valid for pointer-table accesses."""
    stored: dict[tuple[int, int], list[float]] = {}
    current: dict[str, tuple[int, ...]] = {"block": (0, 0, 0), "thread": (0, 0, 0)}
    launches: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class Pointer:
        def __init__(
            self, tensor: torch.Tensor, offset: int = 0, *, member: bool = False
        ) -> None:
            self.tensor, self.offset = tensor, int(offset)
            self.member = member

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset), member=self.member)

        def _element(self) -> tuple[torch.Tensor, int]:
            tensor = self.tensor
            storage = tensor.as_strided(
                (tensor.untyped_storage().nbytes() // tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
            offset = int(tensor.storage_offset()) + self.offset
            assert 0 <= offset < storage.numel()
            return storage, offset

        @property
        def llvm_ptr(self) -> Pointer:
            return self

        def load(self) -> float:
            storage, offset = self._element()
            value = storage[offset].item()
            if self.member and storage.dtype in (torch.uint8, torch.uint32):
                # The DSL returns signed native registers for these pointers.
                width = 1 << torch.iinfo(storage.dtype).bits
                return value - width if value >= width // 2 else value
            return value

        def store(self, value: float) -> None:
            storage, offset = self._element()
            key = (self.tensor.untyped_storage().data_ptr(), offset)
            stored.setdefault(key, []).append(float(value))
            storage[offset] = value

    addresses = {tensor.data_ptr(): tensor for tensor in members}

    def make_ptr(dtype: object, address: int, space: str) -> Pointer:
        assert space == "gmem"
        return Pointer(addresses[address], member=True)

    class TensorArgument:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor, self.iterator = tensor, Pointer(tensor)
            self.layout = SimpleNamespace(stride=tensor.stride())

        def __getitem__(self, index: tuple[int, ...]) -> object:
            return self.tensor[index].item()

        def __setitem__(self, index: tuple[int, ...], value: float) -> None:
            strides = self.layout.stride
            offset = sum(int(i) * s for i, s in zip(index, strides, strict=True))
            (self.iterator + offset).store(value)

    def atomic_add(pointer: Pointer, *, val: float, sem: str) -> float:
        old = pointer.load()
        pointer.store(old + val)
        return old

    def fmax(left: float, right: float, *, nan: bool) -> float:
        assert not math.isnan(left) and not math.isnan(right)
        return max(left, right)

    def atomic_cas(pointer: Pointer, *, cmp: int, val: int, sem: str) -> float:
        old = pointer.load()
        if old == cmp:
            pointer.store(val)
        return old

    def vector_load(
        pointer: Pointer, vector: tuple[list[int], torch.dtype]
    ) -> list[int]:
        (width,), dtype = vector
        storage, offset = pointer._element()
        assert storage.dtype is torch.bfloat16 and dtype is torch.uint16
        assert offset + width <= storage.numel()
        return storage[offset : offset + width].view(dtype).tolist()

    def vector_store(pointer: Pointer, words: list[int]) -> None:
        assert pointer.tensor.dtype is torch.float32
        for i, word in enumerate(words):
            (pointer + i).store(struct.unpack("f", struct.pack("I", word))[0])

    def launcher(
        function: Callable[..., Any],
        grid: tuple[int, ...],
        *arguments: object,
        block: tuple[int, ...],
    ) -> None:
        launches.append((tuple(grid), tuple(block)))
        current["block_dim"] = (*block, *((1,) * (3 - len(block))))
        args = [
            TensorArgument(arg) if isinstance(arg, torch.Tensor) else arg
            for arg in arguments
        ]
        ctas = list(itertools.product(*(range(size) for size in grid)))
        if reverse_ctas:
            ctas.reverse()
        threads = list(itertools.product(*(range(size) for size in block)))
        if reverse_threads:
            threads.reverse()
        for cta in ctas:
            current["block"] = (*cta, *((0,) * (3 - len(cta))))
            if not inspect.isgeneratorfunction(function):
                for thread in threads:
                    current["thread"] = thread
                    function(*args)
                continue
            running = [(thread, function(*args)) for thread in threads]
            results: dict[tuple[int, ...], object] = {}
            while running:
                waiting = []
                requests = []
                for thread, generator in running:
                    current["thread"] = thread
                    try:
                        request = generator.send(results.get(thread))
                    except StopIteration:
                        continue
                    waiting.append((thread, generator))
                    requests.append((thread, request))
                places = {generator.gi_frame.f_lineno for _thread, generator in waiting}
                assert not waiting or (
                    len(waiting) == len(threads) and len(places) == 1
                ), (
                    f"{len(waiting)} of {len(threads)} threads wait, at lines "
                    f"{sorted(places)}: the others never reach that barrier"
                )
                results = _grouped_results(requests, block)
                running = waiting

    body: list[ast.stmt] = []
    source_module = None
    for node in _Barriers().visit(ast.parse(source)).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # The wrapper qualifies shadowed builtins (including errors
            # raised by its guards) with a fresh alias. Keep that alias.
            if isinstance(node, ast.Import) and all(
                alias.name == "builtins" for alias in node.names
            ):
                body.append(node)
            elif isinstance(node, ast.Import):
                # The wrapper reads kernel globals from the defining module.
                # Only use the already loaded module, as for torch itself.
                for alias in node.names:
                    if alias.asname == "_source_module":
                        source_module = sys.modules.get(alias.name)
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        body.append(node)
    namespace: dict[str, Any] = {
        "torch": torch,
        # A persistent grid runs all of its tiles on one simulated SM.
        "helion": SimpleNamespace(runtime=SimpleNamespace(get_num_sm=lambda device: 1)),
        "operator": operator,
        "_source_module": source_module,
        "_cute_numeric_extremum": _numeric_extremum,
        "_cute_python_mod": operator.mod,
        "_cute_checked_block_dims": checked_thread_block_dims,
        "_cute_join_cast": lambda value, like, exact=False: type(like)(value),
        "cutlass": SimpleNamespace(
            BFloat16=_bfloat16,
            Uint16=_Uint16,
            Int8=lambda value: (int(value) + 128) % 256 - 128,
            Uint32=_Uint32,
            Uint64=lambda value: int(value) % (1 << 64),
            Uint8=lambda value: int(value) % 256,
            Int16=lambda value: (int(value) + 32768) % 65536 - 32768,
            Int32=int,
            Int64=int,
            Float32=_Float32,
            Float64=float,
            Boolean=bool,
            range_constexpr=range,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: current["block"],
                block_dim=lambda: current["block_dim"],
                thread_idx=lambda: current["thread"],
                atomic_add=atomic_add,
                fmax=fmax,
                atomic_cas=atomic_cas,
                load=vector_load,
            ),
            make_ptr=make_ptr,
            AddressSpace=SimpleNamespace(gmem="gmem"),
            crd2idx=lambda place, layout: sum(map(operator.mul, place, layout.stride)),
            # A thread's own array of one dimension, which starts with zeros here.
            make_rmem_tensor=lambda size, dtype: (
                [dtype(0)]
                * operator.index(*size if isinstance(size, tuple) else [size])
            ),
            # The round-to-nearest quotient of a statistic's count.
            math=SimpleNamespace(
                RoundingMode=SimpleNamespace(NEAREST_EVEN="rn"),
                div=lambda a, b, rounding=None: operator.truediv(a, b),
            ),
        ),
        "_default_cute_launcher": launcher,
        "_grouped_reduce": _grouped_reduce,
        "ir": SimpleNamespace(
            VectorType=SimpleNamespace(get=lambda shape, dtype: (shape, dtype))
        ),
        "_cute_store_u32_vec": vector_store,
        "_cute_inline_asm_elementwise": _multiply_word,
        "_warp_reduction": _warp_reduction,
        "_mod": _mod,
        "_next_power_of_2": lambda value: 1 << (value - 1).bit_length(),
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            "<cute-thread-model>",
            "exec",
        ),
        namespace,
    )
    wrapper = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    result = namespace[wrapper](*inputs)
    return ThreadProgramRun(result, stored, launches)
