"""A CuTe store through a slice is guarded by the block that addresses it.

The address of a slice is the index of the slice's own block, whose lanes
are a power of two (8 for a dim of 6).  The mask builder binds the slice to
the first block of the dim's extent that has a mask, which is a loop tile's
when one of that extent is open at the store and is no entry of the
subscript: under that tile's mask alone the slice's lanes past the dim
store past the row, and past the tensor in the last row
(``_cute_mask_with_slice_addresses``).
"""

from __future__ import annotations

import ast
import itertools
import operator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _slice_beside_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _tile_r, tile_c in hl.tile([x.size(0), x.size(1)]):
        out[:, tile_c] = x[:, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _partial_slice_beside_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for _tile_r, tile_c in hl.tile([x.size(0) - 1, x.size(1)]):
        out[1:, tile_c] = x[1:, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_along_a_slice(y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([3, y.size(0)], dtype=y.dtype, device=y.device)
    for tile in hl.tile(y.size(0)):
        out[1, :] = y[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stacked_rows_beside_a_tile(
    dev_ptrs: torch.Tensor, example: torch.Tensor
) -> torch.Tensor:
    rows = hl.specialize(dev_ptrs.size(0))
    out = torch.empty(
        [rows, example.size(0)], dtype=example.dtype, device=dev_ptrs.device
    )
    for _tile_r, tile_c in hl.tile([rows, example.size(0)]):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        out[:, tile_c] = tensors[tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_slice_beside_a_tile(dev_ptrs: torch.Tensor, example: torch.Tensor) -> None:
    for _tile_r, tile_c in hl.tile([example.size(0), example.size(1)]):
        tensors = hl.stacktensor_like(example, dev_ptrs[0])
        tensors[:, tile_c] = 1.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stacked_rows_stored_beside_a_tile(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    rows = hl.specialize(dev_ptrs.size(0))
    for _tile_r, tile_c in hl.tile([rows, example.size(0)]):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile_c] = x[:, tile_c]


_SOURCES: dict[tuple[str, tuple[int, ...]], str] = {}


def _source(kernel: object, args: tuple[object, ...], block_sizes: list[int]) -> str:
    """The generated code of ``kernel`` at ``block_sizes``, rendered once."""
    key = (kernel.name, tuple(block_sizes))  # type: ignore[attr-defined]
    if key not in _SOURCES:
        with cpu_target():
            bound = cpu_bind(kernel, args)  # type: ignore[arg-type]
            _SOURCES[key] = bound.to_code(
                bound.config_spec.normalized_config(
                    helion.Config(block_sizes=block_sizes)
                )
            )
    return _SOURCES[key]


def _run_threads(
    source: str,
    inputs: tuple[torch.Tensor, ...],
    stacked: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor | None:
    """Run the generated scalar program of every CTA and thread of the launch
    on the CPU.  Every load and store must address an element of its tensor.
    ``stacked`` are the tensors a pointer table of the inputs points to: a
    stack tensor's access must go through the address of one of them, which
    the address 0 of a masked pointer load is not."""
    table = {tensor.data_ptr(): tensor for tensor in stacked}

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor, self.offset = tensor, offset

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset))

        def element(self) -> tuple[int, ...]:
            assert self.tensor.is_contiguous()
            assert 0 <= self.offset < self.tensor.numel(), (
                f"element {self.offset} of a tensor of {self.tensor.numel()}"
            )
            return tuple(
                torch.unravel_index(torch.tensor(self.offset), self.tensor.shape)
            )

        def load(self) -> object:
            return self.tensor[self.element()].item()

        def store(self, value: object) -> None:
            self.tensor[self.element()] = value

    def make_ptr(dtype: object, address: int, space: object) -> Pointer:
        assert address in table, (
            f"a stack tensor's access through the address {address}"
        )
        return Pointer(table[address])

    current = {"block": (0, 0, 0), "thread": (0, 0, 0)}

    def launcher(
        function: object,
        grid: tuple[int, ...],
        *arguments: object,
        block: tuple[int, ...],
    ) -> None:
        args = [
            SimpleNamespace(
                iterator=Pointer(arg), layout=SimpleNamespace(stride=arg.stride())
            )
            for arg in arguments
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            current["block"] = (*cta, *((0,) * (3 - len(cta))))
            for thread in itertools.product(*(range(size) for size in block)):
                current["thread"] = thread
                function(*args)  # type: ignore[operator]

    body: list[ast.stmt] = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        body.append(node)
    # The scalar types that generated code names, as Python numbers: this
    # model computes addresses, indexes, guards and the tests' element
    # values, all inside the types' ranges, so an integer type does not wrap
    # here and a float type does not round.
    scalars: dict[str, type] = dict.fromkeys(
        (
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "Uint8",
            "Uint16",
            "Uint32",
            "Uint64",
        ),
        int,
    )
    scalars.update(Float32=float, Float64=float, Boolean=bool)
    namespace = {
        "torch": torch,
        "operator": operator,
        "cutlass": SimpleNamespace(**scalars),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: current["block"], thread_idx=lambda: current["thread"]
            ),
            make_ptr=make_ptr,
            AddressSpace=SimpleNamespace(gmem="gmem"),
        ),
        "_default_cute_launcher": launcher,
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            "<generated>",
            "exec",
        ),
        namespace,
    )
    host = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    return namespace[host](*inputs)


def _slice_lane_guard(source: str, tensor: str, dim: int) -> tuple[str, set[str]]:
    """The index of ``tensor``'s dim ``dim`` in the kernel's store to it, and
    the names its guards read."""
    kernel = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    found: list[tuple[str, set[str]]] = []

    def walk(body: list[ast.stmt], guards: set[str]) -> None:
        for statement in body:
            if isinstance(statement, ast.If):
                names = {
                    node.id
                    for node in ast.walk(statement.test)
                    if isinstance(node, ast.Name)
                }
                walk(statement.body, guards | names)
                walk(statement.orelse, guards)
            elif isinstance(statement, (ast.For, ast.While)):
                walk(statement.body, guards)
            else:
                for node in ast.walk(statement):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "store"
                        and f"{tensor}.iterator" in ast.unparse(node.func.value)
                    ):
                        stride = f"{tensor}.layout.stride[{dim}]"
                        index = next(
                            ast.unparse(term.left)
                            for term in ast.walk(node.func.value)
                            if isinstance(term, ast.BinOp)
                            and isinstance(term.op, ast.Mult)
                            and stride in ast.unparse(term.right)
                        )
                        found.append((index, guards))

    walk(kernel.body, set())
    (store,) = found
    return store


def _lane_masks(source: str, index: str) -> set[str]:
    """The names bound to a bound of the lane index in ``index``."""
    lane = next(
        node.id
        for node in ast.walk(ast.parse(index, mode="eval"))
        if isinstance(node, ast.Name)
    )
    return {
        statement.targets[0].id
        for statement in ast.walk(ast.parse(source))
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and isinstance(statement.value, ast.Compare)
        and ast.unparse(statement.value.left) == lane
        and isinstance(statement.value.ops[0], ast.Lt)
    }


# A block of 4 does not divide the tile's 6 rows, so that tile has a mask and
# the mask builder takes it for the slice; a block of 2 divides them, the tile
# has no mask and the builder takes the slice's own.
@pytest.mark.parametrize("block", [4, 2])
def test_a_slice_beside_a_tile_of_its_extent_stores_inside_its_dim(block: int) -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    source = _source(_slice_beside_a_tile, (x,), [block, 4])
    torch.testing.assert_close(_run_threads(source, (x,)), x)


# The tile runs over the slice's 5 rows: a block of 4 leaves it a mask, a
# block of 1 none.  The load of the partial slice reads by the same lanes.
@pytest.mark.parametrize("block", [4, 1])
def test_a_partial_slice_loads_and_stores_inside_its_dim(block: int) -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    source = _source(_partial_slice_beside_a_tile, (x,), [block, 4])
    expected = x.clone()
    expected[0] = 0
    torch.testing.assert_close(_run_threads(source, (x,)), expected)


def test_a_tiles_block_stored_along_a_slice_is_guarded_by_the_slices_lanes() -> None:
    # Six elements on eight lanes: the value is exchanged from the tile's
    # lanes to the slice's, and the store runs on the slice's.
    source = _source(_tile_along_a_slice, (torch.arange(6.0),), [8])
    index, guards = _slice_lane_guard(source, "out", 1)
    assert _lane_masks(source, index) & guards, source


def _pointer_table(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.as_tensor(
        [tensor.data_ptr() for tensor in tensors], dtype=torch.uint64
    )


def test_a_stack_load_stored_along_a_slice_is_guarded_by_the_slices_lanes() -> None:
    # Six pointers on eight lanes: a lane past the table holds the pointer 0,
    # through which nothing may be loaded, and stores nothing either.
    members = tuple(torch.arange(4.0) + 10 * row for row in range(6))
    dev_ptrs = _pointer_table(members)
    source = _source(_stacked_rows_beside_a_tile, (dev_ptrs, members[0]), [4, 4])
    index, guards = _slice_lane_guard(source, "out", 0)
    assert _lane_masks(source, index) & guards, source
    result = _run_threads(source, (dev_ptrs, members[0]), stacked=members)
    assert result is not None
    torch.testing.assert_close(result, torch.stack(members))


def test_a_store_into_a_stack_tensors_slice_stays_inside_the_pointed_tensor() -> None:
    # The slice of six rows has eight lanes, beside a tile of the six rows
    # that the store does not index.
    target = torch.zeros(6, 4)
    dev_ptrs = _pointer_table((target,))
    source = _source(_stack_slice_beside_a_tile, (dev_ptrs, target), [4, 4])
    _run_threads(source, (dev_ptrs, target), stacked=(target,))
    torch.testing.assert_close(target, torch.ones(6, 4))


def test_a_store_into_stacked_rows_goes_through_the_pointers_of_its_lanes() -> None:
    members = tuple(torch.zeros(4) for _ in range(6))
    dev_ptrs = _pointer_table(members)
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    source = _source(
        _stacked_rows_stored_beside_a_tile, (dev_ptrs, members[0], x), [4, 4]
    )
    _run_threads(source, (dev_ptrs, members[0], x), stacked=members)
    torch.testing.assert_close(torch.stack(members), x)


def test_every_guard_is_given_its_index_expressions() -> None:
    # ``_cute_combined_mask`` binds a slice to the block that addresses it
    # only where its caller hands it the access's index expressions: a
    # lowering that calls it without them takes the walk's guess alone.
    # One call is the walk alone: the mask of a stack tensor's pointer
    # table.  A dim of the pointer value is the symbol of the block that
    # loaded it, so the walk has that one block for the dim and there is
    # nothing to bind (the comment at the call in
    # ``_cute_stack_tensor_mask_expr`` names the form outside that).
    root = Path(helion.__file__).parent / "_compiler" / "cute"
    without: list[str] = []
    pointer_tables: list[str] = []
    calls = 0
    for path in sorted(root.rglob("*.py")):
        text = path.read_text()
        if "_cute_combined_mask(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_cute_combined_mask"
            ):
                calls += 1
                if any(keyword.arg == "index_exprs" for keyword in node.keywords):
                    continue
                where = f"{path.relative_to(root)}:{node.lineno}"
                if any(
                    keyword.arg == "tensor" and ast.unparse(keyword.value) == "dev_ptrs"
                    for keyword in node.keywords
                ):
                    pointer_tables.append(where)
                else:
                    without.append(where)
    assert calls and not without, without
    assert len(pointer_tables) == 1, pointer_tables
