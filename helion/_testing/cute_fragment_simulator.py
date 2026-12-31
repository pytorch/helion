"""CPU replay of generated CuTe fragments with independent element loops."""

from __future__ import annotations

import ast
import math
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping


class _IntegerType:
    """Use the caller's scalar conversion and the CuTe type's storage dtype."""

    def __init__(self, convert: Callable[..., object], storage: type) -> None:
        self.convert = convert
        self.dtype = np.dtype(storage)

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self.convert(*args, **kwargs)


class _LanePrivate:
    """One thread's register, read for every thread's element of a serial walk.

    The walk cannot replay the other threads' registers, so the value refuses
    every use; a read that a later assignment replaces is still allowed.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def refuse(self, *args: object) -> object:
        raise NotImplementedError(
            f"{self.name} holds the simulated thread's registers; a serial "
            "walk over every thread's elements cannot replay it"
        )


for _method in (
    "__bool__",
    "__float__",
    "__int__",
    "__index__",
    "__array__",
    "__getitem__",
    "__neg__",
    "__abs__",
    "__invert__",
    *(f"__{op}__" for op in ("lt", "le", "gt", "ge", "eq", "ne")),
    *(
        f"__{side}{op}__"
        for op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow")
        for side in ("", "r")
    ),
    *(
        f"__{side}{op}__"
        for op in ("and", "or", "xor", "lshift", "rshift")
        for side in ("", "r")
    ),
):
    setattr(_LanePrivate, _method, _LanePrivate.refuse)


def _unrolled_walk(name: str) -> object:
    raise NotImplementedError(
        f"{name} walks the simulated thread's element slots; the serial walk "
        "replays every thread's elements only in fragment_index loops"
    )


def _register_names(tree: ast.AST, *, written: bool) -> set[str]:
    """The register tensors that ``tree`` allocates, and with ``written`` also
    those whose elements it assigns, fills or copies into."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "cute.make_rmem_tensor"
        ):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if not written:
            continue
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AugAssign)
            else []
        )
        names.update(
            t.value.id
            for t in targets
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
        )
        if isinstance(node, ast.Call):
            function = ast.unparse(node.func)
            if function == "cute.copy" and len(node.args) == 3:
                destination = node.args[2]
                if isinstance(destination, ast.Name):
                    names.add(destination.id)
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "fill"
                and isinstance(node.func.value, ast.Name)
            ):
                names.add(node.func.value.id)
    return names


def simulate_independent_fragment(
    source: str,
    inputs: Mapping[str, object],
    outputs: Mapping[str, object],
    blocks: int,
    *,
    thread: tuple[int, int, int] = (0, 0, 0),
    block_y: int = 0,
    per_thread_stores: bool = False,
    int32: Callable[..., object] = int,
    int64: Callable[..., object] = int,
    uint64: Callable[..., object] = int,
    inline_asm: Callable[..., object] | None = None,
    gather_registers: Callable[..., object] | None = None,
) -> dict[str, int]:
    """Execute generated fragment phases serially, preserving every coordinate.

    Each fragment element loop visits all coordinates instead of one thread's
    residue class. The barriers therefore delimit complete CPU phases. This
    validates generated indexing/math, not native CUDA synchronization.
    With per_thread_stores, prepare the shared input phases as usual but
    keep element loops containing a store on their original thread. Call
    once per physical thread to check the complete output ownership.
    What one thread alone holds raises NotImplementedError when it is
    reached instead of standing in for every thread: an unrolled walk over
    its element slots, and a register it filled outside an element loop
    that the loop reads.
    """
    packets = {
        "vector": 0,
        "scalar": 0,
        "host_vector_reads": 0,
        "host_vector_writes": 0,
    }

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor = tensor
            self.offset = offset

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset))

        def storage(self) -> torch.Tensor:
            return self.tensor.as_strided(
                (self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),),
                (1,),
                storage_offset=0,
            )

        @property
        def llvm_ptr(self) -> Pointer:
            return self

        def toint(self) -> int:
            return self.tensor.data_ptr() + self.offset * self.tensor.element_size()

        @property
        def alignment(self) -> int:
            address = self.toint()
            return min(16, address & -address) if address else 16

        def align(self, alignment: int) -> Pointer:
            assert (
                self.tensor.data_ptr() + self.offset * self.tensor.element_size()
            ) % alignment == 0
            return self

        def load(self) -> object:
            packets["scalar"] += 1
            storage = self.storage()
            offset = self.tensor.storage_offset() + self.offset
            assert 0 <= offset < storage.numel()
            return storage[offset].item()

        def store(self, value: float | bool | np.generic) -> None:
            storage = self.storage()
            offset = self.tensor.storage_offset() + self.offset
            assert 0 <= offset < storage.numel()
            storage[offset] = value.item() if isinstance(value, np.generic) else value

    def atomic_add(ptr: Pointer, *, val: float, sem: str) -> object:
        previous = ptr.load()
        assert isinstance(previous, (float, int))
        ptr.store(previous + val)
        return previous

    class Shared:
        def __init__(self, dtype: type, shape: tuple[int, ...]) -> None:
            self.values = np.empty(math.prod(shape), dtype=dtype)
            self.written = np.zeros(math.prod(shape), dtype=bool)

        def fill(self, value: object) -> None:
            self.values.fill(value)
            self.written.fill(True)

        @property
        def iterator(self) -> ScratchPointer:
            return ScratchPointer(self, 0)

        def _checked_index(self, index: int) -> int:
            index = int(index)
            assert 0 <= index < self.values.size, (
                f"fragment scratch index {index} out of bounds for {self.values.size} elements"
            )
            return index

        def __getitem__(self, index: int) -> np.generic:
            index = self._checked_index(index)
            assert self.written[index], f"read before shared write: {index}"
            return self.values[index]

        def __setitem__(self, index: int, value: object) -> None:
            index = self._checked_index(index)
            self.values[index] = value
            self.written[index] = True

    class ScratchPointer:
        def __init__(self, owner: Shared, offset: int) -> None:
            self.owner, self.offset = owner, offset

        def __add__(self, offset: int) -> ScratchPointer:
            return ScratchPointer(self.owner, self.offset + int(offset))

        def align(self, alignment: int) -> ScratchPointer:
            assert (self.offset * self.owner.values.itemsize) % alignment == 0
            return self

        def load(self) -> object:
            return self.owner[self.offset]

        def store(self, value: object) -> None:
            self.owner[self.offset] = value

    class Allocator:
        def allocate_tensor(
            self, dtype: type, layout: tuple[int, ...], byte_alignment: int
        ) -> Shared:
            return Shared(dtype, layout)

    def copy_packet(
        atom: int,
        source: SimpleNamespace | Shared,
        destination: SimpleNamespace | Shared,
    ) -> None:
        packets["vector"] += 1
        if isinstance(source, Shared):
            assert isinstance(destination, SimpleNamespace)
            assert source.values.nbytes * 8 == atom
            destination.iterator.align(atom // 8)
            packets["host_vector_writes"] += int(
                isinstance(destination.iterator, Pointer)
            )
            for lane in range(source.values.size):
                (destination.iterator + lane).store(source[lane])
        else:
            assert isinstance(destination, Shared)
            assert destination.values.nbytes * 8 == atom
            packets["host_vector_reads"] += int(isinstance(source.iterator, Pointer))
            source.iterator.align(atom // 8)
            for lane in range(destination.values.size):
                destination[lane] = (source.iterator + lane).load()

    class SerialElements(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.Call:
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "bitcast":
                # NumPy scalars expose view(), unlike the generated scalar's bitcast().
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_bitcast", ctx=ast.Load()),
                        args=[node.func.value, *node.args],
                        keywords=node.keywords,
                    ),
                    node,
                )
            return node

        def visit_For(self, node: ast.For) -> ast.For:
            self.generic_visit(node)
            if per_thread_stores and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "store"
                for call in ast.walk(node)
            ):
                return node
            if isinstance(node.target, ast.Name) and node.target.id.startswith(
                ("fragment_index", "fragment_packet_index")
            ):
                assert isinstance(node.iter, ast.Call) and len(node.iter.args) == 3
                node.iter.args[0] = ast.Constant(0)
                node.iter.args[2] = ast.Constant(1)
                # A register tensor that the loop neither allocates nor
                # writes was filled for the simulated thread alone (a sibling
                # packet's lanes, say).
                LanePrivateReads(registers - _register_names(node, written=True)).visit(
                    node
                )
            elif isinstance(node.target, ast.Name) and node.target.id.startswith(
                ("fragment_slot", "fragment_register_slot")
            ):
                # An unrolled walk visits one thread's elements; refuse it
                # when it runs rather than replay that thread alone.
                node.iter = ast.Call(
                    func=ast.Name(id="_unrolled_walk", ctx=ast.Load()),
                    args=[ast.Constant(node.target.id)],
                    keywords=[],
                )
            return node

    class LanePrivateReads(ast.NodeTransformer):
        def __init__(self, names: set[str]) -> None:
            self.names = names

        def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
            self.generic_visit(node)
            if (
                isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name)
                and node.value.id in self.names
            ):
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_LanePrivate", ctx=ast.Load()),
                        args=[ast.Constant(node.value.id)],
                        keywords=[],
                    ),
                    node,
                )
            return node

    tree = ast.parse(source)
    # A host name that shadows a builtin puts the device function and
    # its module constants together inside a definitions function.
    definitions = next(
        (
            node.body
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name.startswith("_kernel_definitions")
        ),
        tree.body,
    )
    function = next(
        node
        for node in definitions
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    function.decorator_list = []
    registers = _register_names(function, written=False)
    SerialElements().visit(function)
    constants = [
        node
        for node in definitions
        if isinstance(node, ast.Assign)
        and all(isinstance(target, ast.Name) for target in node.targets)
    ]
    # Int32 and Int64 may both use Python int for arithmetic. Keep their
    # declarations distinct when NumPy resolves a scratch or register dtype.
    integer_types = {
        "Int32": _IntegerType(int32, np.int32),
        "Int64": _IntegerType(int64, np.int64),
        "Uint32": _IntegerType(int, np.uint32),
        "Uint64": _IntegerType(uint64, np.uint64),
    }
    for block in range(blocks):
        environment: dict[str, object] = {
            "operator": operator,
            "_LanePrivate": _LanePrivate,
            "_unrolled_walk": _unrolled_walk,
            "_cute_python_mod": operator.mod,
            "_bitcast": lambda value, dtype: np.asarray(value).view(dtype)[()],
            "cutlass": SimpleNamespace(
                const_expr=lambda value: value,
                range_constexpr=range,
                Float16=np.float16,
                Float32=np.float32,
                Float64=np.float64,
                Int8=np.int8,
                Int16=np.int16,
                Uint8=np.uint8,
                Boolean=bool,
                utils=SimpleNamespace(SmemAllocator=Allocator),
                **integer_types,
            ),
            "cute": SimpleNamespace(
                math=SimpleNamespace(
                    min=lambda a, b, propagate_nan=False: (
                        np.minimum(a, b) if propagate_nan else np.fmin(a, b)
                    ),
                    max=lambda a, b, propagate_nan=False: (
                        np.maximum(a, b) if propagate_nan else np.fmax(a, b)
                    ),
                    tanh=np.tanh,
                    sqrt=np.sqrt,
                    # The round-to-nearest quotient of a statistic's count:
                    # numpy's division of the operands' own type.
                    RoundingMode=SimpleNamespace(NEAREST_EVEN="rn"),
                    div=lambda a, b, rounding=None: operator.truediv(a, b),
                ),
                make_layout=lambda shape: shape,
                assume=lambda value, *, divby: value,
                crd2idx=lambda coords, layout: sum(
                    i * stride for i, stride in zip(coords, layout.stride, strict=True)
                ),
                make_rmem_tensor=lambda layout, dtype: Shared(dtype, layout),
                make_tensor=lambda iterator, layout: SimpleNamespace(
                    iterator=iterator, layout=layout
                ),
                make_copy_atom=lambda op, dtype, num_bits_per_copy: num_bits_per_copy,
                nvgpu=SimpleNamespace(CopyUniversalOp=lambda: None),
                copy=copy_packet,
                arch=SimpleNamespace(
                    thread_idx=lambda: thread,
                    block_idx=lambda block=block: (block, block_y, 0),
                    sync_threads=lambda: None,
                    atomic_add=atomic_add,
                    fmax=lambda a, b, nan=False: (
                        np.maximum(a, b) if nan else np.fmax(a, b)
                    ),
                    fmin=lambda a, b, nan=False: (
                        np.minimum(a, b) if nan else np.fmin(a, b)
                    ),
                ),
            ),
        }
        if gather_registers is not None:
            environment["_cute_gather_registers"] = gather_registers
        if inline_asm is not None:
            environment["_cute_inline_asm_elementwise"] = inline_asm
        for name, tensor in {**inputs, **outputs}.items():
            if isinstance(tensor, torch.Tensor):
                environment[name] = SimpleNamespace(
                    iterator=Pointer(tensor),
                    shape=tensor.shape,
                    layout=SimpleNamespace(stride=tensor.stride()),
                )
            else:
                environment[name] = tensor
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[*constants, function], type_ignores=[])
                ),
                "<generated-fragment-cpu>",
                "exec",
            ),
            environment,
        )
        kernel = environment[function.name]
        assert callable(kernel)
        kernel(*(environment[arg.arg] for arg in function.args.args))
    return packets
