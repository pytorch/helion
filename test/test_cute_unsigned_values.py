"""CPU tests: an element of an unsigned tensor is an unsigned register in the
generated CuTe code.

CuTe rebuilds the integer that a pointer, or a tensor made over one, reads as
a signed Numeric, whatever the tensor holds.  Left like that, an element of
2**(bits - 1) and above is a negative number to every compare, extremum,
division, right shift, conversion and sort that follows, and the DSL refuses
the join of such a read with a zero of the unsigned type.  The backend types
the values of a uint8, uint32 or uint64 tensor as ``cutlass.Uint8`` /
``Uint32`` / ``Uint64`` and casts each element read to that type
(``dtypes.cute_unsigned_read``); a uint64 tensor keeps the
``Int64`` pointer it has always had.  A shared-memory buffer is a tensor over
a pointer as well, so its reads are cast the same way.

A byte of a packed ``float4_e2m1fn_x2`` tensor is a ``Uint8`` to the backend
too.  The scalar tile load reads it with the dtype's own typed load
(``cute.arch.load(..., cutlass.Uint8)``), a ``Uint8`` without a cast; its
pointer and subscript reads that go through ``dtypes.cute_unsigned_read``
(a stack tensor's element, the element-by-element copy of a one-byte row
through a loaded index) take the same cast.  It holds two fp4 values, so the
backend moves such bytes, compares two of them for equality and writes zero
ones, and refuses by name what would compute with them, make a byte of a
number, put a number or another dtype beside them or read a byte as a
number (``packed_values.refuse_packed_operations``).

The values are compared on a GPU in
``test/test_cute_integer_extrema_cuda.py``.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.dtypes import cute_unsigned_read
from helion._compiler.packed_values import _OWN_PLACES
from helion._compiler.packed_values import refuse_packed_operations
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.unsigned_value_kernels import CROSS_WARP
from helion._testing.unsigned_value_kernels import ROW_FRAGMENTS
from helion._testing.unsigned_value_kernels import SERIAL_RESCAN
from helion._testing.unsigned_value_kernels import arange_maxima_into
from helion._testing.unsigned_value_kernels import column_maxima_as_int16
from helion._testing.unsigned_value_kernels import column_maxima_through_uint32
from helion._testing.unsigned_value_kernels import converted_and_filled_rows
from helion._testing.unsigned_value_kernels import converted_and_stored
from helion._testing.unsigned_value_kernels import converted_column_sums
from helion._testing.unsigned_value_kernels import converted_rows
from helion._testing.unsigned_value_kernels import converted_split_halves
from helion._testing.unsigned_value_kernels import filled_with_an_element
from helion._testing.unsigned_value_kernels import gathered_after_a_scalar_index
from helion._testing.unsigned_value_kernels import largest_pair_sums_into
from helion._testing.unsigned_value_kernels import masked_adds_into
from helion._testing.unsigned_value_kernels import packed_zero_bytes
from helion._testing.unsigned_value_kernels import row_sums_into
from helion._testing.unsigned_value_kernels import tile_maxima_into
from helion._testing.unsigned_value_kernels import unsigned_arange_maxima
from helion._testing.unsigned_value_kernels import unsigned_column_maxima
from helion._testing.unsigned_value_kernels import unsigned_elementwise
from helion._testing.unsigned_value_kernels import unsigned_from_floats
from helion._testing.unsigned_value_kernels import unsigned_leader_compare
from helion._testing.unsigned_value_kernels import unsigned_masked_row_lookup
from helion._testing.unsigned_value_kernels import unsigned_row_extrema
from helion._testing.unsigned_value_kernels import unsigned_row_gather
from helion._testing.unsigned_value_kernels import unsigned_row_lookup
from helion._testing.unsigned_value_kernels import unsigned_row_sort
from helion._testing.unsigned_value_kernels import unsigned_row_topk
from helion._testing.unsigned_value_kernels import unsigned_stack_copy
from helion._testing.unsigned_value_kernels import unsigned_stack_halves
import helion.language as hl
from helion.language._tracing_ops import _inductor_lowering_extra
from helion.language._tracing_ops import _mask_select
from helion.language.scan_ops import _associative_scan

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_DTYPES = {
    "Uint8": torch.uint8,
    "Uint32": torch.uint32,
    "Uint64": torch.uint64,
    "Int16": torch.int16,
    "Int32": torch.int32,
    "Int64": torch.int64,
    "Float32": torch.float32,
    "packed fp4": torch.float4_e2m1fn_x2,
    "Float8E4M3FN": torch.float8_e4m3fn,
}
_KERNELS = {
    "elementwise": unsigned_elementwise,
    "extrema": unsigned_row_extrema,
    "sort": unsigned_row_sort,
    "topk": unsigned_row_topk,
    "gather": unsigned_row_gather,
    "lookup": unsigned_row_lookup,
    "lookup_one": unsigned_row_lookup,
    "lookup_masked": unsigned_masked_row_lookup,
    "rescan": unsigned_column_maxima,
    "cross_warp": unsigned_column_maxima,
    "leader": unsigned_leader_compare,
    "arange_atomic": unsigned_arange_maxima,
    "stack": unsigned_stack_halves,
    "stack_copy": unsigned_stack_copy,
}
_CONFIGS = {"rescan": SERIAL_RESCAN, "cross_warp": CROSS_WARP}


@functools.cache
def _code(kernel_name: str, cutlass_name: str) -> str:
    """The code of one of the kernels for a dtype, rendered once per process:
    the default config's, or the one of ``_CONFIGS`` for a scan."""
    dtype = _DTYPES[cutlass_name]
    rows = torch.empty(8, 16, dtype=dtype)
    args: tuple[torch.Tensor, ...]
    if kernel_name == "elementwise":
        args = (torch.empty(72, dtype=dtype), torch.empty(72, dtype=dtype))
    elif kernel_name == "gather":
        args = (rows, torch.empty(8, 16, dtype=torch.int64))
    elif kernel_name == "lookup":
        args = (rows, torch.empty(8, dtype=torch.int64))
    elif kernel_name in ("lookup_one", "lookup_masked"):
        # Rows of one element: no lane strategy holds the slice's block, so
        # the store copies the row element by element, through a subscript,
        # unless the load carries an ``extra_mask``.
        args = (torch.empty(8, 1, dtype=dtype), torch.empty(8, dtype=torch.int64))
    elif kernel_name == "cross_warp":
        # Two columns: an unsigned scan across warps is refused for a
        # tile at a dim of one element.
        args = (torch.empty(128, 2, dtype=dtype),)
    elif kernel_name == "arange_atomic":
        args = (torch.empty(8, dtype=dtype),)
    elif kernel_name == "leader":
        args = (torch.empty(8, dtype=dtype), rows)
    elif kernel_name in ("stack", "stack_copy"):
        args = (torch.empty(72, dtype=dtype), torch.empty(3, dtype=torch.uint64))
    else:
        args = (rows,)
    kernel: Kernel[Any] = _KERNELS[kernel_name]
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        if kernel_name in _CONFIGS:
            config = helion.Config(**{**config.config, **_CONFIGS[kernel_name]})
        return bound.to_code(config)


def _table_reads(code: str) -> list[str | None]:
    """For each read of ``table`` in ``code``, the ``cutlass`` type whose
    call takes the read alone, None for a read without one.

    A read is an element subscript ``table[...]``, a pointer load
    ``(table.iterator + ...).load()`` or the scalar load of a float
    ``cute.arch.load(table.iterator + ..., ...)``; the statement around it
    (a store of the read, or of a name bound to it) is not looked at."""

    def holds_table_pointer(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Attribute)
            and child.attr == "iterator"
            and isinstance(child.value, ast.Name)
            and child.value.id == "table"
            for child in ast.walk(node)
        )

    def is_read(node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            return isinstance(node.value, ast.Name) and node.value.id == "table"
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return False
        if node.func.attr == "load" and not node.args:
            return holds_table_pointer(node.func.value)
        return ast.unparse(node.func) == "cute.arch.load" and holds_table_pointer(
            node.args[0]
        )

    tree = ast.parse(code)
    wrapped = {
        id(node.args[0]): node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cutlass"
        and len(node.args) == 1
    }
    return [wrapped.get(id(node)) for node in ast.walk(tree) if is_read(node)]


def test_a_uint64_element_is_an_unsigned_register() -> None:
    """Loads, extrema and the masked zero of a uint64 kernel are ``Uint64``:
    no value is typed ``Int64``, the type that ordered, divided, shifted and
    converted the upper half of the range as negative numbers.  ``Int64``
    stands only inside a conversion to uint64, which goes through it
    (``dtypes.cute_cast_text``) and is a ``Uint64``."""
    code = _code("elementwise", "Uint64")
    assert "cutlass.Uint64(cutlass.Int64(" in code
    assert "cutlass.Int64" not in code.replace("cutlass.Uint64(cutlass.Int64(", "")
    loads = re.findall(r"^\s*\w+ = (.*\.load\(\).*)$", code, re.MULTILINE)
    assert len(loads) == 2
    for load in loads:
        assert load.startswith("cutlass.Uint64((")
        assert load.endswith(".load()) if mask_0 else cutlass.Uint64(0)")
    assert code.count("cute.math.max(cutlass.Uint64(") == 2
    assert code.count("cute.math.min(cutlass.Uint64(") == 2
    assert code.count(".store(cutlass.Uint64(") == 8


@pytest.mark.parametrize("cutlass_name", ["Uint8", "Uint32", "Uint64"])
def test_element_reads_of_an_unsigned_tensor_are_cast_to_its_dtype(
    cutlass_name: str,
) -> None:
    """The scalar load, the two re-reads of a rank sort (``torch.sort`` and
    ``torch.topk``), the re-read of a serial scan, the read of a row through
    a loaded index (a row of one element too, which the store copies element
    by element) and the load of a stack tensor's element each cast what
    they read; without the cast the DSL refuses the kernel (the read is
    signed, the zero it joins unsigned).  So does the read of a
    ``torch.gather`` of uint64 elements, which compiled while its zero was
    an ``Int64`` and has to go on compiling."""
    cast = rf"cutlass\.{cutlass_name}\(x\["
    for kernel_name in ("sort", "topk"):
        code = _code(kernel_name, cutlass_name)
        assert len(re.findall(rf"sort_candidate\w* = {cast}", code)) == 1
        assert len(re.findall(rf"sort_probe\w* = {cast}", code)) == 1
    if cutlass_name == "Uint64":
        gather = _code("gather", cutlass_name)
        assert len(re.findall(rf"gather\w* = {cast}", gather)) == 1
    rescan = _code("rescan", cutlass_name)
    assert "for scan_i in range(" in rescan
    reread = rf"scan_value\w* = cutlass\.{cutlass_name}\({cast}"
    assert len(re.findall(reread, rescan)) == 1
    # The row through a loaded index: the cast takes the read alone, before
    # the mask joins its zero.  A row of one element is copied through an
    # element subscript of ``table``, cast the same way.
    for kernel_name in ("lookup", "lookup_one", "lookup_masked"):
        reads = _table_reads(_code(kernel_name, cutlass_name))
        assert reads and set(reads) == {cutlass_name}
    assert re.search(r"\btable\[", _code("lookup_one", cutlass_name))
    # A load with an ``extra_mask`` reads zero where the mask is unset, which
    # the element-by-element copy does not see: such a row is stored by the
    # regular store, whose load is masked, and has no subscript read.
    assert not re.search(r"\btable\[", _code("lookup_masked", cutlass_name))
    loads = re.findall(r"= (.*)\.load\(\)", _code("elementwise", cutlass_name))
    assert len(loads) == 2
    assert all(load.startswith(f"cutlass.{cutlass_name}((") for load in loads)
    # The element of a stack tensor: a pointer made from a table's entry.
    element = rf"= cutlass\.{cutlass_name}\(\(cute\.make_ptr\(cutlass\.{cutlass_name}, "
    assert len(re.findall(element, _code("stack", cutlass_name))) == 1
    if cutlass_name == "Uint8":
        return  # no atomic takes 8-bit elements
    # The element of a host vector that an atomic over an ``hl.arange`` index
    # takes for each entry: the DSL picks the unsigned maximum by its type.
    operand = rf"val=cutlass\.{cutlass_name}\(x\[_tensor_index_i\]\), "
    assert len(re.findall(operand, _code("arange_atomic", cutlass_name))) == 1


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint32])
def test_unsigned_pointer_selection_with_a_mask_and_a_tail(dtype: torch.dtype) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def select(example, pointers, other, enabled, out):
        for tile in hl.tile(example.size(0), block_size=8):
            bank = hl.stacktensor_like(example, pointers[1])
            word = hl.load(bank, [tile], extra_mask=enabled[tile])
            out[tile, :] = hl.join(word, other[tile]).long()

    words = torch.iinfo(dtype).max - torch.arange(13)
    member = words.to(dtype)
    example = torch.zeros_like(member)
    pointers = torch.tensor([example.data_ptr(), member.data_ptr()], dtype=torch.uint64)
    other = (words - 5).to(dtype)
    enabled = words % 2 == 0
    backing = torch.full((16, 2), -37)
    args = (example, pointers, other, enabled, backing[:13])
    bound = cpu_bind(select, args)
    code = bound.to_code(bound.config_spec.default_config())
    carrier = f"cutlass.Uint{torch.iinfo(dtype).bits}"
    (read,) = [line for line in code.splitlines() if "cute.make_ptr(" in line]
    assert f"{carrier}((cute.make_ptr(" in read and f"else {carrier}(0)" in read
    run = execute_thread_program(code, args, members=(member,))
    assert len(run.stored) == 26 and all(len(v) == 1 for v in run.stored.values())
    expected = torch.stack((torch.where(enabled, words, 0), other.long()), dim=1)
    assert torch.equal(backing[:13], expected)
    assert torch.all(backing[13:] == -37)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint32])
def test_masked_member_copy_through_selected_pointers(dtype: torch.dtype) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copy(example, pointers, enabled):
        for tile in hl.tile(example.size(0), block_size=8):
            src = hl.stacktensor_like(example, pointers[1])
            dst = hl.stacktensor_like(example, pointers[2])
            dst[tile] = hl.load(src, [tile], extra_mask=enabled[0])

    words = torch.iinfo(dtype).max - torch.arange(13)
    member = words.to(dtype)
    example = torch.zeros_like(member)
    backing = torch.full((16,), 37, dtype=dtype)
    dest = backing[1:14]
    pointers = torch.tensor(
        [value.data_ptr() for value in (example, member, dest)], dtype=torch.uint64
    )
    enabled = torch.tensor([True])
    args = (example, pointers, enabled)
    bound = cpu_bind(copy, args)
    code = bound.to_code(bound.config_spec.default_config())
    for live in (True, False):
        enabled.fill_(live)
        run = execute_thread_program(code, args, members=(member, dest))
        assert len(run.stored) == 13 and all(len(v) == 1 for v in run.stored.values())
        expected = torch.full((16,), 37, dtype=torch.int64)
        expected[1:14] = words if live else 0
        assert torch.equal(backing.long(), expected)


def _gather_reads(cutlass_name: str) -> tuple[str, str]:
    """The one gather read of the rows of a tile and of the rows after a
    scalar index, for a dtype, in the default config's code."""
    with cpu_render_target():
        elements = torch.empty(2, 4, 6, dtype=_DTYPES[cutlass_name])
        index = torch.empty(2, 4, 6, dtype=torch.int64)
        bound = cpu_bind(gathered_after_a_scalar_index, (elements, index))
        after_a_scalar_index = bound.to_code(bound.config_spec.default_config())
    (of_a_tile,) = re.findall(
        r"gather\w* = (.*)$", _code("gather", cutlass_name), re.MULTILINE
    )
    (after_an_index,) = re.findall(
        r"gather\w* = (.*)$", after_a_scalar_index, re.MULTILINE
    )
    return of_a_tile, after_an_index


@pytest.mark.parametrize(
    "cutlass_name", ["Uint8", "Uint32", "Uint64", "Int32", "Float32"]
)
def test_a_gather_reads_the_subscript_it_read(cutlass_name: str) -> None:
    """The cast of an unsigned read leaves what a ``torch.gather`` reads as
    it is, for every dtype: the subscript of the rows of a tile, and of the
    rows after a scalar index, is the one the same kernel reads of int64
    elements, which no cast reaches.  The read of an unsigned tensor is cast
    back to its dtype around that subscript, as every unsigned element read
    is (``dtypes.cute_unsigned_read``), and joins the unsigned zero of its
    masked lanes, which the DSL refuses of the uncast, signed read
    (``TYPE_UNSTABLE_JOIN``: a masked gather of uint8 or uint32 elements
    did not compile); a signed and a float read have no cast.  The gather's
    dim counts the dims of the loaded value, and a scalar entry of the
    load's subscript makes none: behind the block's index the gathered
    coordinate stands at the first slice, entry 1 of the subscript (at
    entry 0, the scalar's place, it would name blocks that the tensor does
    not have)."""
    signed_zero = " else cutlass.Int64(0)"
    for read, signed in zip(
        _gather_reads(cutlass_name), _gather_reads("Int64"), strict=True
    ):
        # The signed kernel's read: ``<subscript> if <mask> else <zero>``,
        # without a cast.
        subscript, _, rest = signed.partition(" if ")
        assert rest.endswith(signed_zero)
        assert "cutlass.Uint" not in signed
        mask = rest.removesuffix(signed_zero)
        expected = cute_unsigned_read(subscript, _DTYPES[cutlass_name])
        # The cast is the dtype's own type around the whole read, and only
        # an unsigned dtype has one.
        cast = f"cutlass.{cutlass_name}({subscript})"
        assert expected == (cast if cutlass_name.startswith("Uint") else subscript)
        assert read == f"{expected} if {mask} else cutlass.{cutlass_name}(0)"
    # The place of the gathered coordinate in the rows after a scalar index,
    # counted by entries: the entry that the mask holds below the dim's four
    # rows is entry 1; the block and the column keep the load's own indices.
    _, after_an_index = _gather_reads(cutlass_name)
    subscript, _, mask = after_an_index.partition(" if ")
    entries = re.search(r"x\[(\w+), (\w+), (\w+)\]", subscript)
    assert entries is not None, after_an_index
    block, gathered, column = entries.groups()
    assert f"{gathered} < 4" in mask, after_an_index
    assert block.startswith("indices_") and column.startswith("indices_")
    assert gathered not in (block, column)


@pytest.mark.parametrize("cutlass_name", ["Uint8", "Uint32", "Uint64"])
def test_reads_of_an_unsigned_shared_memory_buffer_are_cast_to_its_type(
    cutlass_name: str,
) -> None:
    """The warp totals that a scan over several warps exchanges, and the
    value that the one thread of a row that runs an atomic hands to the
    others (an atomic of bytes does not compile, so no ``Uint8`` there)."""
    scan = _code("cross_warp", cutlass_name)
    assert f"cute.arch.alloc_smem(cutlass.{cutlass_name}, 32)" in scan
    total = rf"scan_tot\w* = cutlass\.{cutlass_name}\(scan_smem\w*\["
    assert len(re.findall(total, scan)) == 1
    if cutlass_name == "Uint8":
        return
    atomic = _code("leader", cutlass_name)
    assert f"cute.arch.alloc_smem(cutlass.{cutlass_name}, " in atomic
    handed = rf"_atomic_prev\w* = cutlass\.{cutlass_name}\(_atomic_prev_smem\w*\["
    assert len(re.findall(handed, atomic)) == 1


def test_element_reads_of_a_signed_tensor_stay_as_they_are() -> None:
    # (Rows of int32 are selected in registers: ``test_cute_topk_integer_keys.py``.)
    assert re.search(r"sort_candidate\w* = x\[", _code("sort", "Int16"))
    assert re.search(r"gather\w* = x\[", _code("gather", "Int32"))
    assert re.search(r"scan_value\w* = cutlass\.Int32\(x\[", _code("rescan", "Int32"))
    for kernel_name in ("lookup", "lookup_one", "lookup_masked"):
        reads = _table_reads(_code(kernel_name, "Int32"))
        assert reads and set(reads) == {None}
    assert re.search(r"scan_tot\w* = scan_smem\w*\[", _code("cross_warp", "Int32"))
    assert re.search(
        r"_atomic_prev\w* = _atomic_prev_smem\w*\[", _code("leader", "Int32")
    )
    assert re.search(r"= \(cute\.make_ptr\(cutlass\.Int32, ", _code("stack", "Int32"))
    assert "val=x[_tensor_index_i], " in _code("arange_atomic", "Int32")
    assert "cutlass.Int32((" not in _code("elementwise", "Int32")


def test_element_reads_of_a_float_tensor_stay_as_they_are() -> None:
    """An fp8 tensor's among them, which the backend reads as bytes too:
    they are values of a float dtype with casts of their own."""
    assert re.search(r"gather\w* = x\[", _code("gather", "Float8E4M3FN"))
    for kernel_name in ("lookup", "lookup_one"):
        reads = _table_reads(_code(kernel_name, "Float8E4M3FN"))
        assert reads and set(reads) == {None}


def test_the_bytes_of_a_packed_fp4_tensor_are_copied_as_uint8() -> None:
    """A byte of a ``float4_e2m1fn_x2`` tensor packs two values, and the
    backend holds it as a ``Uint8``.  A gather, a row through a loaded index
    and an element of a stack tensor copy bytes, and read them as a uint8
    kernel does: the text of the two kernels differs at most in the scalar
    tile load, which has a form of its own for the dtype
    (``cute.arch.load(..., cutlass.Uint8)``, a ``Uint8`` read: the row's).
    The gather's read and the stack tensor's element are cast to ``Uint8``;
    without the cast the DSL refuses each (the read is signed, the zero it
    joins unsigned)."""
    for kernel_name, tile_loads in (("gather", 1), ("lookup", 1), ("stack_copy", 0)):
        packed = _code(kernel_name, "packed fp4").splitlines()
        plain = _code(kernel_name, "Uint8").splitlines()
        assert len(packed) == len(plain)
        different = [(a, b) for a, b in zip(packed, plain, strict=True) if a != b]
        assert len(different) == tile_loads
        for ours, theirs in different:
            assert "cute.arch.load(" in ours and ".load()" in theirs
    gather = re.findall(
        r"gather\w* = (.*)$", _code("gather", "packed fp4"), re.MULTILINE
    )
    assert len(gather) == 1 and gather[0].startswith("cutlass.Uint8(x[")
    assert gather[0].endswith(" else cutlass.Uint8(0)")
    # The row's reads are the dtype's scalar load, which reads a ``Uint8``
    # and takes no cast (the one line above that differs from the uint8
    # kernel, whose read is ``cutlass.Uint8((...).load())``).
    reads = _table_reads(_code("lookup", "packed fp4"))
    assert reads and set(reads) == {None}
    # A row of one byte is copied element by element, through a subscript of
    # ``table`` whose read is cast to ``Uint8`` before the mask joins its
    # zero (without the cast the DSL refuses it); the scalar tile load beside
    # it is the dtype's own, uncast.
    one = _code("lookup_one", "packed fp4")
    assert re.search(r"\btable\[", one)
    assert sorted(_table_reads(one), key=str) == [None, "Uint8"]
    element = r"= cutlass\.Uint8\(\(cute\.make_ptr\(cutlass\.Uint8, "
    assert len(re.findall(element, _code("stack_copy", "packed fp4"))) == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _same_bytes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = y[tile]
        again = a.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        same = (a == b) | torch.isnan(a)
        out[tile] = torch.where(same, again, b.unsqueeze(0).squeeze(0).clone())
    return out


def test_equality_and_selects_of_packed_fp4_bytes_stay() -> None:
    """What eager has for the dtype stays with the copies: whether two bytes
    are the same, ``torch.isnan`` (a byte is itself: fp4 has no NaN), a
    select between them, a view of them, and the same bytes as a uint8
    tensor and back."""
    packed = torch.empty(64, dtype=torch.float4_e2m1fn_x2)
    with cpu_render_target():
        bound = cpu_bind(_same_bytes, (packed, packed.clone()))
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.kernel" in code
    assert re.search(r"operator\.ne\((\w+), \1\)", code)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reversed_bytes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].flip(0)
    return out


def test_a_flip_of_packed_fp4_bytes_is_a_move() -> None:
    """``flip`` reaches the backend as ``prims.rev``, a move like the ATen
    ones: what refuses it is Helion's rule for a read at another position,
    as for every dtype, and not the refusal of a computation with bytes."""
    packed = torch.empty(64, dtype=torch.float4_e2m1fn_x2)
    with (
        cpu_render_target(),
        pytest.raises(exc.UnsupportedIndexRemapping, match="prims.rev"),
    ):
        bound = cpu_bind(_reversed_bytes, (packed,))
        bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copied_bytes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :].to(x.dtype, copy=True)
    return out


def test_a_conversion_to_the_packed_dtype_is_a_copy() -> None:
    """``x.to(x.dtype, copy=True)`` reaches the backend as
    ``prims.convert_element_type`` of packed bytes to the packed dtype: a
    copy, which renders.  To another dtype it would make numbers of the
    bytes, and of another dtype's elements bytes of numbers."""
    packed = torch.float4_e2m1fn_x2
    with cpu_render_target():
        bound = cpu_bind(_copied_bytes, (torch.empty(8, 16, dtype=packed),))
        code = bound.to_code(bound.config_spec.default_config())
    assert re.search(r"cute\.arch\.load\(x\.iterator", code)
    convert = torch.ops.prims.convert_element_type.default
    refusal = r"prims\.convert_element_type\.default of a float4_e2m1fn_x2 tensor"
    to_float = _one_operation(convert, (PACKED, torch.float32), torch.float32)
    with pytest.raises(exc.BackendUnsupported, match=refusal + " to another dtype:"):
        refuse_packed_operations(to_float, "cute")
    of_bytes = _one_operation(convert, (BYTES, packed), packed)
    with pytest.raises(
        exc.BackendUnsupported, match=refusal + r" and a torch\.uint8 tensor:"
    ):
        refuse_packed_operations(of_bytes, "cute")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spliced_bytes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.slice_scatter(x[tile, :], y[tile, :], dim=1)
    return out


def test_a_slice_scatter_of_packed_fp4_bytes_is_a_move() -> None:
    """``torch.slice_scatter`` copies one packed operand with a slice of it
    taken from the other, and ``torch.select_scatter`` with one position:
    moves, which eager has for the dtype.  The kernel renders, and copies
    the bytes of ``y``."""
    packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
    with cpu_render_target():
        bound = cpu_bind(_spliced_bytes, (packed, packed.clone()))
        code = bound.to_code(bound.config_spec.default_config())
    assert re.search(r"cute\.arch\.load\(y\.iterator", code)
    aten = torch.ops.aten
    spliced = (PACKED, PACKED, 1, 0, 8)
    for target, arguments in (
        (aten.slice_scatter.default, spliced),
        (aten.select_scatter.default, (PACKED, PACKED, 1, 3)),
    ):
        refuse_packed_operations(
            _one_operation(target, arguments, torch.float4_e2m1fn_x2), "cute"
        )
    refusal = r"aten\.slice_scatter\.default of a float4_e2m1fn_x2 tensor and a"
    with pytest.raises(exc.BackendUnsupported, match=refusal + r" torch\.uint8 tensor"):
        refuse_packed_operations(
            _one_operation(
                aten.slice_scatter.default, (PACKED, BYTES, 1, 0, 8), torch.uint8
            ),
            "cute",
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bytes_of(
    x: torch.Tensor, index: torch.Tensor, operation: hl.constexpr
) -> torch.Tensor:
    """One operation that computes with packed elements: of a tile load
    (which compiled, to the arithmetic of the bytes), or of a gather."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        loaded = x[tile, :]
        gathered = torch.gather(loaded, 1, index[tile, :])
        if operation == "greater":
            out[tile, :] = torch.where(loaded > gathered, loaded, gathered)
        elif operation == "relu of a gather":
            out[tile, :] = torch.relu(gathered)
        elif operation == "sum of a gather":
            out[tile, 0] = gathered.sum(-1)
        elif operation == "sum":
            out[tile, 0] = loaded.sum(-1)
        else:
            out[tile, :] = loaded * gathered
    return out


@pytest.mark.parametrize(
    ("kernel_name", "operation"),
    # One case for each kind of operation that reaches the backend with
    # packed elements, and for each of the two reads (a tile load, a copy).
    [
        ("sort", "aten.sort.default"),
        ("topk", "aten.topk.default"),
        ("extrema", "aten.amax.default"),
        # (The running maximum's combine function.)
        ("rescan", "aten.maximum.default"),
        ("greater", "aten.gt.Tensor"),
        ("relu of a gather", "aten.relu.default"),
        ("sum of a gather", "aten.sum.dim_IntList"),
        ("sum", "aten.sum.dim_IntList"),
        ("product", "aten.mul.Tensor"),
    ],
)
def test_an_operation_that_computes_with_packed_fp4_bytes_is_refused(
    kernel_name: str, operation: str
) -> None:
    """A sort, a top-k, an extremum, a compare, a ``relu``, a sum or a
    product of packed fp4 elements would order, clamp, add or multiply
    their bytes, which is no order, sign, sum or product of the two values
    in each; eager PyTorch implements none of them for the dtype.  The
    backend names the operation.  (Of a tile load the extrema, the sum and
    the product compiled, to those of the bytes; behind a gather, and the
    sorts and the scan, ended in the DSL's refusal of a join of ``Int8`` and
    ``Uint8``.)"""
    refusal = rf"{re.escape(operation)} of a float4_e2m1fn_x2 tensor"
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        if kernel_name in _KERNELS:
            _code(kernel_name, "packed fp4")
        else:
            packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
            index = torch.empty(8, 16, dtype=torch.int64)
            with cpu_render_target():
                bound = cpu_bind(_bytes_of, (packed, index, kernel_name))
                bound.to_code(bound.config_spec.default_config())


def _the_second_unless_equal(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left == right, left, right)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bytes_and_numbers(
    x: torch.Tensor,
    index: torch.Tensor,
    mask: torch.Tensor,
    other: torch.Tensor,
    operation: hl.constexpr,
) -> torch.Tensor:
    """One operation that makes packed bytes of a number, or has a number or
    an element of another dtype (``other``'s) beside them; each compiled, to
    the arithmetic of the bytes."""
    m, n = x.size()
    out = torch.empty_like(x)
    same = torch.empty([m, n], dtype=torch.bool, device=x.device)
    plain = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile in hl.tile(m):
        loaded = x[tile, :]
        gathered = torch.gather(loaded, 1, index[tile, :])
        if operation == "where over a gather":
            out[tile, :] = torch.where(mask[tile, :], gathered, 1)
        elif operation == "full_like":
            out[tile, :] = torch.full_like(loaded, 1.0)
        elif operation == "negative zero":
            out[tile, :] = torch.full_like(loaded, -0.0)
        elif operation == "hl.full":
            out[tile, :] = hl.full([tile, n], 1.0, dtype=torch.float4_e2m1fn_x2)
        elif operation == "store":
            out[tile, :] = 1.0
        elif operation == "other of a reduction":
            out[tile, 0] = hl.reduce(_the_second_unless_equal, loaded, dim=1, other=3)
        elif operation == "!= 0.5":
            same[tile, :] = gathered != 0.5
        elif operation == "== 0":
            same[tile, :] = loaded == 0
        elif operation == "== another dtype":
            same[tile, :] = loaded == other[tile, :]
        elif operation == "hl.full of another dtype":
            out[tile, :] = hl.full([tile, n], other[0, 0], dtype=torch.float4_e2m1fn_x2)
        else:
            plain[tile, :] = hl.full([tile, n], x[0, 0], dtype=torch.float32)
    return out


_ONE_BYTE = r"for the elements of a float4_e2m1fn_x2 tensor"
_OTHER_ELEMENTS = r"tensor of another dtype"


# One case for each way a number, or an element of another dtype, meets
# packed bytes in the graph: the fills that a scalar ``where``, a
# ``masked_fill`` or a ``full_like`` decomposes into, Helion's own fill,
# store and value of the lanes outside a tile, the scalar compares, and a
# compare with and a fill from or as another dtype.
_NUMBER_CASES = [
    (
        "where over a gather",
        torch.uint8,
        r"aten\.scalar_tensor\.default of the number 1 as a float4_e2m1fn_x2",
    ),
    ("full_like", torch.uint8, r"aten\.full\.default of the number 1\.0 as a"),
    ("negative zero", torch.uint8, r"aten\.full\.default of the number -0\.0 as"),
    ("hl.full", torch.uint8, r"hl\.full with the number 1\.0 " + _ONE_BYTE),
    ("store", torch.uint8, r"a store with the number 1\.0 " + _ONE_BYTE),
    (
        "other of a reduction",
        torch.uint8,
        r"a fill of the lanes outside a tile with the number 3 " + _ONE_BYTE,
    ),
    (
        "!= 0.5",
        torch.uint8,
        r"aten\.ne\.Scalar of a float4_e2m1fn_x2 tensor and the number 0\.5",
    ),
    (
        "== 0",
        torch.uint8,
        r"aten\.eq\.Scalar of a float4_e2m1fn_x2 tensor and the number 0:",
    ),
    (
        "== another dtype",
        torch.uint8,
        r"aten\.eq\.Tensor of a float4_e2m1fn_x2 tensor and a torch\.uint8 tensor",
    ),
    (
        "hl.full of another dtype",
        torch.float32,
        r"hl\.full with a torch\.float32 element " + _ONE_BYTE,
    ),
    (
        "hl.full as another dtype",
        torch.uint8,
        r"hl\.full with a torch\.float4_e2m1fn_x2 element for the elements of a "
        + _OTHER_ELEMENTS,
    ),
]


@pytest.mark.parametrize(
    ("operation", "other", "refusal"),
    _NUMBER_CASES,
    ids=[case[0] for case in _NUMBER_CASES],
)
def test_a_number_or_another_dtype_beside_packed_fp4_bytes_is_refused(
    operation: str, other: torch.dtype, refusal: str
) -> None:
    """A number has no byte of two fp4 values, the zero apart: a fill with
    ``1.0`` wrote the byte 1 (the values 0.5 and 0), a compare with ``0.5``
    compared each byte, as a number, with it, and a compare with a uint8 or
    a float32 tensor compared a byte with an element of that tensor made a
    byte.  Eager PyTorch has an equality of two such tensors and a ``where``
    between them, and nothing with a number."""
    packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
    index = torch.empty(8, 16, dtype=torch.int64)
    mask = torch.empty(8, 16, dtype=torch.bool)
    arguments = (packed, index, mask, torch.empty(8, 16, dtype=other), operation)
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match=refusal),
    ):
        bound = cpu_bind(_bytes_and_numbers, arguments)
        bound.to_code(bound.config_spec.default_config())


def _whether_equal(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    # A bool for each pair of elements (not ``operator.eq``: the scan names
    # the function it traces).
    return torch.eq(left, right)


def _as_packed(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left.view(torch.float4_e2m1fn_x2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scanned(x: torch.Tensor, function: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if function == "compares":
            out[tile, :] = hl.associative_scan(_whether_equal, x[tile, :], dim=1)
        else:
            out[tile, :] = hl.associative_scan(_as_packed, x[tile, :], dim=1)
    return out


@pytest.mark.parametrize(
    ("dtype", "function", "made"),
    [
        (
            torch.float4_e2m1fn_x2,
            "compares",
            r"a torch\.bool element of float4_e2m1fn_x2 elements:",
        ),
        (
            torch.uint8,
            "views",
            r"a float4_e2m1fn_x2 element of elements of another dtype:",
        ),
    ],
    ids=["a bool of packed elements", "packed bytes of uint8 elements"],
)
def test_a_scan_whose_function_makes_another_dtype_than_its_elements_is_refused(
    dtype: torch.dtype, function: str, made: str
) -> None:
    """The result of a scan has its input's dtype, whatever its function
    returns.  A function that compares two packed elements returns a bool,
    which the scan would store as the byte 1 (the values 0.5 and 0); and
    one that returns the bytes of uint8 elements as packed values makes
    bytes that the scan's result has as numbers, in a kernel with no packed
    tensor outside that function.  A function that selects between two
    packed elements returns a packed element, and renders
    (``test_packed_fp4_bytes_pass_through_helions_own_operations``).  The
    same check holds the function of a reduction, which this backend does
    not take from a kernel (the Triton lane's module has those cases)."""
    refusal = r"a function of hl\.associative_scan that makes " + made
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match=refusal),
    ):
        bound = cpu_bind(_scanned, (torch.empty(8, 16, dtype=dtype), function))
        bound.to_code(bound.config_spec.default_config())


def test_a_scan_that_names_no_function_is_left_to_the_lowering() -> None:
    """The rule reads the function of every scan and reduction, and it runs
    before the lowering.  A call whose function id names no graph (the
    lowering's own tests build one, and expect its ``InvalidConfig``) has
    no function to read: the rule says nothing of it."""
    call = (7, BYTES, 1, False, False)
    graphs = _one_operation(_associative_scan, call, torch.uint8)
    refuse_packed_operations(graphs, "cute")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _selected_beside_another_dtype(
    x: torch.Tensor, mask: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.where(mask[tile, :], x[tile, :], other[0, 0])
    return out


def test_a_select_between_packed_fp4_bytes_and_another_dtype_is_refused() -> None:
    """``torch.where`` takes a condition of another dtype and two values of
    one.  Type promotion counts the packed dtype as a float, so a select
    between packed bytes and a 0-dim tensor of another dtype would have a
    packed result (a number would become a byte), and one between elements
    of another dtype and a packed element a result of that dtype (a byte
    would be read as a number).  Tracing ends in torch's own refusal of the
    cast; the rule refuses the operation by name, whatever makes its
    graph."""
    packed = torch.float4_e2m1fn_x2
    where = torch.ops.aten.where.self
    refusal = (
        r"aten\.where\.self of a float4_e2m1fn_x2 tensor and a torch\.uint8 tensor:"
    )
    for arguments, result in (
        ((BYTES, PACKED, BYTES), packed),
        ((BYTES, BYTES, PACKED), torch.uint8),
    ):
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            refuse_packed_operations(_one_operation(where, arguments, result), "cute")
    both_packed = _one_operation(where, (BYTES, PACKED, PACKED), packed)
    refuse_packed_operations(both_packed, "cute")
    arguments = (
        torch.empty(8, 16, dtype=packed),
        torch.empty(8, 16, dtype=torch.bool),
        torch.empty(1, 1),
    )
    # torch's refusal of the cast today, the rule's once torch has the cast.
    refused = (exc.TorchOpTracingError, exc.BackendUnsupported)
    with cpu_render_target(), pytest.raises(refused, match="float4_e2m1fn_x2"):
        bound = cpu_bind(_selected_beside_another_dtype, arguments)
        bound.to_code(bound.config_spec.default_config())


def test_zero_bytes_of_a_packed_fp4_tensor_are_written() -> None:
    """Zero is the number that has a byte, of two fp4 zeros: a ``where`` or
    a ``masked_fill`` with it, ``torch.zeros_like``, ``hl.zeros`` and a store
    of it render, and every ``Uint8`` that the kernel makes of a number is
    that byte."""
    packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
    mask = torch.empty(8, 16, dtype=torch.bool)
    with cpu_render_target():
        bound = cpu_bind(packed_zero_bytes, (packed, mask))
        code = bound.to_code(bound.config_spec.default_config())
    numbers = re.findall(r"cutlass\.Uint8\((-?[\d.]+)\)", code)
    assert len(numbers) >= 5
    assert {float(number) for number in numbers} == {0.0}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bytes_as_numbers(
    x: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    counts: torch.Tensor,
    storage: torch.Tensor,
    operation: hl.constexpr,
) -> torch.Tensor:
    """One of Helion's own operations with a packed tile of ``x``, or its
    first element, where the operation reads a number: ``operation`` names
    the argument."""
    out = torch.zeros(x.size(), dtype=torch.float32, device=x.device)
    lanes = torch.zeros(x.size(), dtype=torch.float16, device=x.device)
    for tile in hl.tile(x.size(0)):
        loaded = x[tile, :]
        at = index[tile, :]
        if operation == "the index of a load":
            out[tile, :] = table[0, loaded]
        elif operation == "the index of a load, of gathered bytes":
            out[tile, :] = table[0, torch.gather(loaded, 1, at)]
        elif operation == "the index of a store":
            table[0, loaded] = out[tile, :]
        elif operation == "the index of hl.prefetch":
            hl.prefetch(table, [0, loaded])
        elif operation == "the extra_mask of a load":
            out[tile, :] = hl.load(table, [0, at], extra_mask=loaded)
        elif operation == "the extra_mask of a store":
            hl.store(table, [0, at], out[tile, :], extra_mask=loaded)
        elif operation == "the index of hl.atomic_add":
            hl.atomic_add(counts, [0, loaded], at)
        elif operation == "the value of hl.atomic_add":
            hl.atomic_add(counts, [0, at], loaded)
        elif operation == "the expected of hl.atomic_cas":
            hl.atomic_cas(counts, [0, at], loaded, at)
        elif operation == "the target of hl.atomic_xchg":
            hl.atomic_xchg(x, [0, at], loaded)
        elif operation == "the group_offsets of hl.load_float4_e2m1fn_x16_to_float16":
            lanes[tile, :] = hl.load_float4_e2m1fn_x16_to_float16(storage, loaded)[0]
        elif operation == "the extra_mask of hl.load_float4_e2m1fn_x16_to_float16":
            lanes[tile, :] = hl.load_float4_e2m1fn_x16_to_float16(
                storage, at, extra_mask=loaded
            )[0]
        elif operation == "the group_offsets of hl.load_bfloat16_x16_to_float16":
            lanes[tile, :] = hl.load_bfloat16_x16_to_float16(storage, loaded)[0]
        elif operation == "the end of a loop":
            for step in hl.grid(x[0, 0]):
                out[tile, step] = table[0, step]
        elif operation == "the test of an if":
            if x[0, 0]:
                out[tile, :] = table[0, at]
        else:
            while x[0, 0]:
                out[tile, :] = table[0, at]
    return out


def _refused_as_a_number(operation: str, argument: str) -> None:
    packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
    index = torch.empty(8, 16, dtype=torch.int64)
    table = torch.empty(4, 256)
    counts = torch.empty(4, 256, dtype=torch.int64)
    storage = torch.empty(
        1024,
        dtype=torch.bfloat16 if "bfloat16" in operation else torch.float4_e2m1fn_x2,
    )
    refusal = rf"a float4_e2m1fn_x2 tensor as {re.escape(argument)}:"
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match=refusal),
    ):
        arguments = (packed, index, table, counts, storage, operation)
        bound = cpu_bind(_bytes_as_numbers, arguments)
        bound.to_code(bound.config_spec.default_config())


# One case for each argument that an operation of Helion's reads numbers
# from: an index, a mask, offsets, a bound, a condition, and what an atomic
# takes (an operation with no place for bytes at all, like the load of
# bfloat16).
@pytest.mark.parametrize(
    "argument",
    [
        "the index of a load",
        "the index of a store",
        "the index of hl.prefetch",
        "the extra_mask of a load",
        "the extra_mask of a store",
        "the index of hl.atomic_add",
        "the value of hl.atomic_add",
        "the expected of hl.atomic_cas",
        "the target of hl.atomic_xchg",
        "the group_offsets of hl.load_float4_e2m1fn_x16_to_float16",
        "the extra_mask of hl.load_float4_e2m1fn_x16_to_float16",
        "the group_offsets of hl.load_bfloat16_x16_to_float16",
        "the end of a loop",
        "the test of an if",
        "the condition of a while loop",
    ],
)
def test_packed_fp4_bytes_are_no_numbers(argument: str) -> None:
    """A byte of two fp4 values is no position, condition or count.  Where
    one of Helion's own operations reads numbers, the byte was read as one:
    ``cutlass.Int32(byte)`` as an index, ``if byte`` as a mask or a test,
    ``cutlass.Int64(byte)`` as the value of an atomic on an int64 tensor,
    the byte as the number of a loop's steps.
    (``hl.prefetch`` is a hint that the backend may drop, and its index is a
    position like a load's; an atomic on a packed tensor has no instruction,
    and a ``while`` on a byte did not compile.)  PyTorch takes no tensor of
    the dtype as an index or a condition."""
    _refused_as_a_number(argument, argument)


def test_gathered_packed_fp4_bytes_are_no_index() -> None:
    """The bytes that a gather copies are an index as little as the loaded
    ones.  Before the cast of the copies this kernel did not compile; with
    it, and without the refusal, it reads a table at the bytes."""
    _refused_as_a_number(
        "the index of a load, of gathered bytes", "the index of a load"
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bytes_passed_on(
    x: torch.Tensor,
    pages: torch.Tensor,
    counts: torch.Tensor,
    storage: torch.Tensor,
    values: torch.Tensor,
    lanes: torch.Tensor,
    operation: hl.constexpr,
) -> torch.Tensor:
    """Packed rows of ``x`` and of ``pages`` (two per row) through one of
    Helion's own operations that moves them on, or decodes them."""
    out = torch.zeros_like(pages)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        if operation == "a loop":
            for page in hl.grid(pages.size(2)):
                row = _the_second_unless_equal(row, pages[tile, :, page])
            out[tile, :, 0] = row
        elif operation == "a stepped loop":
            for page in hl.grid(0, pages.size(2), 2):
                row = _the_second_unless_equal(row, pages[tile, :, page])
            out[tile, :, 0] = row
        elif operation == "a while loop":
            left = counts[0, 0]
            while left > 0:
                row = _the_second_unless_equal(row, pages[tile, :, 0])
                left = left - 1
            out[tile, :, 0] = row
        elif operation == "an if":
            if tile.begin > 0:
                row = pages[tile, :, 1]
            out[tile, :, 0] = row
        elif operation == "a scan":
            out[tile, :, 0] = hl.associative_scan(_the_second_unless_equal, row, dim=1)
        elif operation == "a new dimension":
            out[tile, :, :] = row[:, :, None]
        elif operation == "hl.split":
            first, second = hl.split(pages[tile, :, :])
            out[tile, :, 0] = _the_second_unless_equal(first, second)
        elif operation == "hl.join":
            out[tile, :, :] = hl.join(row, pages[tile, :, 0])
        elif operation == "the decode":
            low, high = hl.float4_e2m1fn_x2_to_float32(row)
            values[tile, :] = low + high
        elif operation == "the load of sixteen":
            lanes[tile, :] = hl.load_float4_e2m1fn_x16_to_float16(
                storage, counts[tile, :]
            )[0]
        elif operation == "hl.prefetch":
            hl.prefetch(storage, [counts[tile, :]])
        elif operation == "hl.full of an element":
            out[tile, :, 0] = hl.full([tile, x.size(1)], x[0, 0], dtype=x.dtype)
        elif operation == "inline assembly":
            values[tile, :] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [row], torch.int32, True, 1
            )
        elif operation == "inline assembly that makes bytes":
            out[tile, :, 0] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [counts[tile, :]], x.dtype, True, 1
            )
        else:
            hl.device_print("bytes", row)
    return out


# One case for each of Helion's own operations that packed bytes pass
# through, beside the loads, the stores and the zeros of the tests above.
@pytest.mark.parametrize(
    "operation",
    [
        "a loop",
        "a stepped loop",
        "a while loop",
        "an if",
        "a scan",
        "a new dimension",
        "hl.split",
        "hl.join",
        "the decode",
        "the load of sixteen",
        "hl.prefetch",
        "hl.full of an element",
        "inline assembly",
        "inline assembly that makes bytes",
        "hl.device_print",
    ],
)
def test_packed_fp4_bytes_pass_through_helions_own_operations(operation: str) -> None:
    """A loop, a branch, a view, a scan whose function selects between bytes,
    the decodes, a prefetch, a fill with a packed element and a print take
    packed bytes as they are, and inline assembly takes and makes them as
    raw bits: the kernel renders, and makes no byte of a number."""
    arguments = (
        torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2),
        torch.empty(8, 16, 2, dtype=torch.float4_e2m1fn_x2),
        torch.empty(8, 16, dtype=torch.int64),
        torch.empty(1024, dtype=torch.float4_e2m1fn_x2),
        torch.empty(8, 16),
        torch.empty(8, 16, dtype=torch.float16),
        operation,
    )
    with cpu_render_target():
        bound = cpu_bind(_bytes_passed_on, arguments)
        code = bound.to_code(bound.config_spec.default_config())
    numbers = re.findall(r"cutlass\.Uint8\((-?[\d.]+)\)", code)
    assert {float(number) for number in numbers} <= {0.0}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_bytes(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x[:, 0])
    for tile in hl.tile(x.size(0)):
        gathered = torch.gather(x[tile, :], 1, index[tile, :])
        out[tile] = hl.reduce(_the_second_unless_equal, gathered, dim=1, other=0)
    return out


def test_a_reduction_that_selects_packed_fp4_bytes_is_the_backends_to_refuse() -> None:
    """A reduction hands the bytes to the kernel's function, and a zero to
    the lanes outside the tile (``_mask_to``, here of gathered bytes: those
    of a load are zero already).  With a function that selects between bytes
    this rule has nothing to refuse; the backend folds a function of the
    kernel's own for other dtypes (``reduce_ops._fold_custom_reduce``) and
    reduces packed bytes with the functions it knows alone, and says so."""
    packed = torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2)
    index = torch.empty(8, 16, dtype=torch.int64)
    with (
        cpu_render_target(),
        pytest.raises(exc.BackendUnsupported, match="hl.reduce custom combine"),
    ):
        bound = cpu_bind(_kept_bytes, (packed, index))
        bound.to_code(bound.config_spec.default_config())


def _one_operation(
    target: object, arguments: tuple[object, ...], result: torch.dtype
) -> list[Any]:
    """The graphs of a kernel with one call of ``target``; ``PACKED`` among
    ``arguments``, or in a list among them, stands for a packed tensor and
    ``BYTES`` for a uint8 one."""
    graph = torch.fx.Graph()
    packed = graph.placeholder("x")
    packed.meta["val"] = torch.empty(4, dtype=torch.float4_e2m1fn_x2)
    numbers = graph.placeholder("y")
    numbers.meta["val"] = torch.empty(4, dtype=torch.uint8)

    def node_of(argument: object) -> object:
        if isinstance(argument, (list, tuple)):
            return type(argument)(map(node_of, argument))
        return {PACKED: packed, BYTES: numbers}.get(argument, argument)

    operation = graph.call_function(cast("Any", target), node_of(arguments))
    operation.meta["val"] = torch.empty(4, dtype=result)
    return [SimpleNamespace(graph=graph)]


PACKED = "a packed tensor"
BYTES = "a uint8 tensor"


def test_the_lanes_outside_a_tile_of_a_packed_fp4_carry_take_bytes() -> None:
    """``_mask_select`` gives the lanes outside a tile another value of a
    loop's carry, or a number: packed, the carried bytes or zero."""
    packed = torch.float4_e2m1fn_x2
    carried = _one_operation(_mask_select, (PACKED, PACKED, (0,)), packed)
    refuse_packed_operations(carried, "cute")
    zero = _one_operation(_mask_select, (PACKED, 0, (0,)), packed)
    refuse_packed_operations(zero, "cute")
    refusal = r"a fill of the lanes outside a tile with the number 3 " + _ONE_BYTE
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        three = _one_operation(_mask_select, (PACKED, 3, (0,)), packed)
        refuse_packed_operations(three, "cute")


def test_an_operation_outside_the_lists_makes_no_packed_fp4_bytes() -> None:
    """An operation of Helion's that the rule does not list has no place for
    packed bytes, as an argument or as its result."""
    made = _one_operation(hl.rand, ([4], 0), torch.float4_e2m1fn_x2)
    with pytest.raises(exc.BackendUnsupported, match=r"hl\.rand as a float4_e2m1fn_x2"):
        refuse_packed_operations(made, "cute")
    taken = _one_operation(hl.rand, ([4], PACKED), torch.float32)
    refusal = r"a float4_e2m1fn_x2 tensor as the seed of hl\.rand:"
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        refuse_packed_operations(taken, "cute")


def test_a_scaled_dot_takes_packed_fp4_operands_of_the_packed_format() -> None:
    """``hl.dot_scaled`` decodes an operand by its format: packed bytes are
    an ``e2m1`` operand (the Triton backends lower one; this backend
    declines the format itself), and no operand of another format or scale."""
    packed = (PACKED, None, "e2m1", PACKED, None, "e2m1", None, None)
    refuse_packed_operations(
        _one_operation(hl.dot_scaled, packed, torch.float32), "cute"
    )
    as_fp8 = (PACKED, None, "e4m3", None, None, "e4m3", None, None)
    refusal = (
        r"Backend 'triton' does not support: a float4_e2m1fn_x2 tensor as the mat1 of"
    )
    with pytest.raises(exc.BackendUnsupported, match=refusal + r" hl\.dot_scaled:"):
        refuse_packed_operations(
            _one_operation(hl.dot_scaled, as_fp8, torch.float32), "triton"
        )
    scale = (None, None, "e4m3", None, PACKED, "e4m3", None, None)
    refusal = r"a float4_e2m1fn_x2 tensor as the mat2_scale of hl\.dot_scaled:"
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        refuse_packed_operations(
            _one_operation(hl.dot_scaled, scale, torch.float32), "cute"
        )


def test_code_of_the_kernels_author_and_a_remote_copy_take_packed_fp4_bytes() -> None:
    """Inline Triton and a Triton function take their operands as raw bits
    and say what their result is like, and a copy between devices reads one
    tensor and writes another: bytes pass, in a tuple of operands too.  The
    position that a remote copy reads from and the device it copies to are
    numbers."""
    packed = torch.float4_e2m1fn_x2
    for target in (hl.inline_triton, hl.triton_kernel):
        handed_on = _one_operation(target, ("{0}", (PACKED, BYTES), PACKED), packed)
        refuse_packed_operations(handed_on, "triton")
    copied = (PACKED, [0, 0], 0, PACKED, [0, 0])
    refuse_packed_operations(
        _one_operation(hl.make_async_remote_copy, copied, torch.int64), "triton"
    )
    for arguments, name in (
        ((PACKED, [0, PACKED], 0, PACKED, [0, 0]), "src_index"),
        ((PACKED, [0, 0], PACKED, PACKED, [0, 0]), "device_id"),
        ((PACKED, [0, 0], 0, PACKED, [PACKED, 0]), "dst_index"),
    ):
        refusal = (
            rf"a float4_e2m1fn_x2 tensor as the {name} of hl\.make_async_remote_copy:"
        )
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            refuse_packed_operations(
                _one_operation(hl.make_async_remote_copy, arguments, torch.int64),
                "triton",
            )


def test_the_places_for_packed_fp4_bytes_in_helions_own_operations() -> None:
    """The rule's table, by the names of the arguments: each operation of
    Helion's that packed bytes pass through, and the arguments that may hold
    them, as the message of the commit that adds the rule quotes it."""
    places = {
        target.__name__: [
            list(inspect.signature(cast("Any", target)).parameters)[position]
            for position in positions
        ]
        for target, positions in _OWN_PLACES.items()
    }
    assert places == {
        "_host_tensor": [],
        "_new_var": ["value"],
        "_phi": ["lhs", "rhs"],
        "getitem": ["a"],
        "subscript": ["tensor"],
        "split": ["tensor"],
        "join": ["tensor0", "tensor1"],
        "device_print": ["values"],
        "load": ["tensor"],
        "store": ["tensor", "value"],
        "prefetch": ["tensor"],
        "load_float4_e2m1fn_x16_to_float16": ["storage"],
        "float4_e2m1fn_x2_to_float32": ["value"],
        "dot_scaled": ["mat1", "mat2"],
        "inline_asm_elementwise": ["args"],
        "inline_triton": ["args", "output_like"],
        "triton_kernel": ["args", "output_like"],
        "make_async_remote_copy": ["src", "dst"],
        "_for_loop": ["args"],
        "_for_loop_step": ["args"],
        "_while_loop": ["args"],
        "_if": ["if_args", "else_args"],
        "_reduce": ["input_tensor"],
        "_associative_scan": ["input_tensor"],
        "full": ["value"],
        "_mask_to": ["tensor"],
        "_mask_select": ["tensor", "other"],
    }


def test_a_step_of_a_lowering_with_packed_fp4_bytes_is_refused() -> None:
    """A lowering in several steps leaves a node for each step in front of
    the operation's own, and that one may read none of the operation's
    tensors itself.  No operation that the backend lowers for packed bytes
    has such steps, so one that reads or makes them is refused under the
    operation's name."""
    graph = torch.fx.Graph()
    packed = graph.placeholder("x")
    packed.meta["val"] = torch.empty(4, dtype=torch.float4_e2m1fn_x2)
    operation = graph.call_function(torch.ops.aten.var.default, (None,))
    operation.meta["val"] = torch.empty(())
    with graph.inserting_before(operation):
        step = graph.call_function(_inductor_lowering_extra, ([packed],))
    step.meta["val"] = torch.empty(4)
    step.meta["orig_node"] = operation
    operation.kwargs = {"_extra_args": [step]}
    refusal = r"aten\.var\.default of a float4_e2m1fn_x2 tensor:"
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        refuse_packed_operations([cast("Any", SimpleNamespace(graph=graph))], "cute")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_a_float_is_converted_to_uint64_as_the_number_it_is(dtype: torch.dtype) -> None:
    """A conversion to uint64 goes through ``Int64``, for the signed
    integers' sake (``dtypes.cute_cast_text``).  A float's does not: one of
    2**63 or more is a uint64 value, and through ``Int64`` it would not be
    converted as torch converts it.  Both for ``.to(torch.uint64)`` and for
    the value of a store into a uint64 tensor."""
    with cpu_render_target():
        bound = cpu_bind(unsigned_from_floats, (torch.empty(16, dtype=dtype),))
        code = bound.to_code(bound.config_spec.default_config())
    converted = re.findall(r"^\s+v_\d+ = (.*)$", code, re.MULTILINE)
    assert converted == ["cutlass.Uint64(load)", "cutlass.Uint64(load_1)"]


_THROUGH_INT64 = "cutlass.Uint64(cutlass.Int64({}))"
_THROUGH_INT32 = "cutlass.Uint32(cutlass.Int32({}))"


@pytest.mark.parametrize(
    ("dtype", "target", "conversion"),
    [
        (torch.int8, torch.uint32, _THROUGH_INT32),
        (torch.int16, torch.uint32, _THROUGH_INT32),
        (torch.int32, torch.uint32, "cutlass.Uint32({})"),
        (torch.float32, torch.uint32, "cutlass.Uint32({})"),
        (torch.int8, torch.uint64, _THROUGH_INT64),
        (torch.int8, torch.uint16, "cutlass.Uint16(cutlass.Int16({}))"),
        (torch.uint8, torch.uint16, "cutlass.Uint16({})"),
    ],
    ids=[
        "int8",
        "int16",
        "int32",
        "float32",
        "int8_to_uint64",
        "int8_to_uint16",
        "uint8_to_uint16",
    ],
)
def test_a_narrower_signed_integer_is_converted_through_the_signed_type(
    dtype: torch.dtype, target: torch.dtype, conversion: str
) -> None:
    """The DSL zero-extends a signed integer that it widens to an unsigned
    type, and torch converts the value.  So an int8 or int16 is converted to
    uint32 through ``Int32`` and an int8 to uint16 through ``Int16``
    (``dtypes.cute_cast_text``), as any integer is converted to uint64
    through ``Int64``: for ``.to(dtype)`` and for the value of a store into
    a tensor of the dtype.  An int32, a uint8 and a float keep the direct
    conversion: the first has uint32's width, the second is unsigned, and a
    float of 2**31 or more is a uint32 value."""
    args = (torch.empty(16, dtype=dtype), torch.empty(1, dtype=target))
    with cpu_render_target():
        bound = cpu_bind(converted_and_stored, args)
        code = bound.to_code(bound.config_spec.default_config())
    converted = re.findall(r"^\s+v_\d+ = (.*)$", code, re.MULTILINE)
    assert converted == [conversion.format("load"), conversion.format("load_1")]


@pytest.mark.parametrize(
    ("dtype", "target", "conversion"),
    [
        (torch.int8, torch.uint32, _THROUGH_INT32),
        (torch.int16, torch.uint32, _THROUGH_INT32),
        (torch.uint8, torch.uint32, "cutlass.Uint32({})"),
        (torch.int32, torch.uint32, "cutlass.Uint32({})"),
        (torch.int32, torch.uint64, _THROUGH_INT64),
        (torch.float64, torch.uint64, "cutlass.Uint64({})"),
    ],
    ids=[
        "int8_to_uint32",
        "int16_to_uint32",
        "uint8_to_uint32",
        "int32_to_uint32",
        "int32_to_uint64",
        "float64_to_uint64",
    ],
)
def test_a_tiles_atomic_and_a_fill_convert_their_value_by_its_dtype(
    dtype: torch.dtype, target: torch.dtype, conversion: str
) -> None:
    """The operand of an atomic that a tile's threads make, and the element
    that ``hl.full`` fills with, are converted to the target's dtype by the
    same rule as ``.to``: a narrower signed integer through the signed type
    of an unsigned target's width, a float directly, and any other value as
    it was."""
    with cpu_render_target():
        args = (torch.empty(8, dtype=target), torch.empty(8, dtype=dtype))
        bound = cpu_bind(tile_maxima_into, args)
        atomic = bound.to_code(bound.config_spec.default_config())
        args = (torch.empty(4, dtype=dtype), torch.empty(1, dtype=target))
        bound = cpu_bind(filled_with_an_element, args)
        fill = bound.to_code(bound.config_spec.default_config())
    assert atomic.count(f"val={conversion.format('load')}, sem=") == 1
    fills = re.findall(r"^\s+full\w* = (.*)$", fill, re.MULTILINE)
    assert fills == [conversion.format("load")]


def test_an_atomic_add_that_skips_zeros_converts_the_value_it_keeps() -> None:
    """``hl.atomic_add(out, [i, j], torch.where(mask, x, 0))`` adds ``x``
    under the mask and skips the zeros.  The kept operand is converted by
    its dtype as any atomic's is: an int8 through ``Int32`` for a uint32
    target."""
    args = (
        torch.empty(8, 16, dtype=torch.uint32),
        torch.empty(8, 16, dtype=torch.int8),
        torch.empty(8, 16, dtype=torch.bool),
    )
    with cpu_render_target():
        bound = cpu_bind(masked_adds_into, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert code.count("val=cutlass.Uint32(cutlass.Int32(v)), sem=") == 1
    # The add stands under the mask, and no select makes its operand.
    assert re.search(r"\n +if load_\d+:\n +[\w.]*atomic_add\(", code)


@pytest.mark.parametrize(
    ("dtype", "target", "conversion"),
    [
        (torch.int32, torch.uint64, _THROUGH_INT64),
        (torch.float64, torch.uint64, "cutlass.Uint64({})"),
        (torch.int8, torch.uint32, _THROUGH_INT32),
    ],
    ids=["int32_to_uint64", "float64_to_uint64", "int8_to_uint32"],
)
def test_whole_rows_are_converted_by_their_dtype(
    dtype: torch.dtype, target: torch.dtype, conversion: str
) -> None:
    """A register program and a computed fragment convert with code of
    their own, and by the same rule: a signed integer that is narrower than
    an unsigned target through the signed type of the target's width, a
    float directly.  So do the fragment's fills, whose value is an element
    of another tensor."""
    x = torch.empty(2, 4, 4, dtype=dtype)
    like = torch.empty(1, dtype=target)
    with cpu_render_target():
        bound = cpu_bind(converted_rows, (x, like))
        program = bound.to_code(bound.config_spec.default_config())
        args = (x, torch.empty(2, dtype=dtype), like)
        bound = cpu_bind(converted_and_filled_rows, args)
        fragment = bound.to_code(bound.config_spec.default_config())
    values = re.findall(r"^\s+register_value\w* = (.*)$", program, re.MULTILINE)
    assert values == [conversion.format(f"register_input[{i}]") for i in range(4)]
    rows = re.findall(r"^\s+v_1 = (.*)$", fragment, re.MULTILINE)
    assert rows == [conversion.format("v_0")]
    # The store's own cast is one of a value that has the target's dtype.
    store = _THROUGH_INT64 if target is torch.uint64 else "cutlass.Uint32({})"
    fill = store.format(conversion.format("fragment_buffer[0]"))
    assert fragment.count(f".store({fill})") == 1


@pytest.mark.parametrize(
    ("dtype", "target", "conversion"),
    [
        (torch.int32, torch.uint64, _THROUGH_INT64),
        (torch.int8, torch.uint32, _THROUGH_INT32),
        (torch.uint8, torch.uint32, "cutlass.Uint32({})"),
        (torch.float64, torch.uint64, "cutlass.Uint64({})"),
    ],
    ids=["int32_to_uint64", "int8_to_uint32", "uint8_to_uint32", "float64_to_uint64"],
)
def test_a_scan_a_sum_and_a_split_convert_what_they_read_by_its_dtype(
    dtype: torch.dtype, target: torch.dtype, conversion: str
) -> None:
    """Three more lowerings convert an element with code of their own: the
    serial fallback of a scan re-reads the load behind ``x.to(dtype)``, the
    reduction of a register program converts each summand of
    ``sum(dtype=...)``, and ``hl.split`` re-reads the load behind its
    halves.  Each converts by the element's dtype, as ``.to`` does: a signed
    integer that is narrower than the unsigned target through the signed
    type of the target's width (a direct conversion zero-extends it), an
    unsigned integer directly, and a float directly too (one of 2**63 or
    more is a uint64 value that ``Int64`` does not hold)."""
    like = torch.empty(1, dtype=target)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(converted_column_sums, (torch.empty(8, 16, dtype=dtype), like))
        config = {**bound.config_spec.default_config().config, **SERIAL_RESCAN}
        scan = bound.to_code(helion.Config(**config))
        bound = cpu_bind(row_sums_into, (torch.empty(2, 4, 4, dtype=dtype), like))
        program = bound.to_code(bound.config_spec.default_config())
        bound = cpu_bind(
            converted_split_halves, (torch.empty(16, 8, dtype=dtype), like)
        )
        split = bound.to_code(bound.config_spec.default_config())
    before, after = conversion.split("{}")
    unsigned = dtype is torch.uint8
    element = {torch.int32: "Int32", torch.int8: "Int8", torch.uint8: "Uint8"}.get(
        dtype, "Float64"
    )
    (read,) = re.findall(r"^\s+scan_value\w* = (.*)$", scan, re.MULTILINE)
    assert read.startswith(before + ("cutlass.Uint8(x[" if unsigned else "x["))
    assert read.endswith(f" else cutlass.{element}(0){after}")
    summands = re.findall(r"^\s+register_value_\d+ = (.*)$", program, re.MULTILINE)
    name = before.split("(")[0]
    sums = [
        "register_value",
        "register_value_1",
        "register_value_2",
        "register_value_3",
    ]
    assert summands == [
        f"{name}({total} + {conversion.format(f'register_input[{i}]')})"
        for i, total in enumerate(sums)
    ]
    for half in ("split_lo", "split_hi"):
        (text,) = re.findall(rf"^\s+{half} = (.*)$", split, re.MULTILINE)
        pointer = "cutlass.Uint8((x.iterator + " if unsigned else "(x.iterator + "
        assert text.startswith(before + pointer)
        assert text.endswith(".load()" + (")" if unsigned else "") + after)


@pytest.mark.parametrize(
    ("kernel", "stream", "conversion", "inside"),
    [
        (column_maxima_as_int16, torch.uint64, _THROUGH_INT64, False),
        (column_maxima_as_int16, torch.uint32, _THROUGH_INT32, False),
        (column_maxima_as_int16, torch.int64, "cutlass.Int64({})", False),
        (column_maxima_through_uint32, torch.int64, _THROUGH_INT32, True),
    ],
    ids=["uint64", "uint32", "int64", "uint32_inside_the_function"],
)
def test_a_scan_converts_its_functions_result_by_the_results_dtype(
    kernel: Kernel[Any], stream: torch.dtype, conversion: str, inside: bool
) -> None:
    """A scan gives its result the stream's dtype whatever its function
    returns.  One that returns int16 for an unsigned stream is converted
    through the signed type of the stream's width, in the merges of the
    scan's parallel lowerings and in the fold of its serial fallback.  A
    conversion that the function itself writes (``inside``) takes its
    operand's dtype in the same way: an int8 maximum that the function
    converts to uint32 goes through ``cutlass.Int32`` in each lowering."""
    if inside:
        pattern = r"^\s+v_\d+ = (cutlass\.Uint32\(.*)$"
    else:
        pattern = r"^\s+scan_(?:out|next)\w* = (.*?) if "
    conversions = {}
    for name, overrides, rows in (
        ("default", {}, (8, 16)),
        ("serial", SERIAL_RESCAN, (8, 16)),
        ("cross_warp", CROSS_WARP, (128, 2)),
    ):
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            bound = cpu_bind(kernel, (torch.empty(rows, dtype=stream),))
            config = {**bound.config_spec.default_config().config, **overrides}
            code = bound.to_code(helion.Config(**config))
        conversions[name] = re.findall(pattern, code, re.MULTILINE)
    converted = re.escape(conversion).replace(r"\{\}", r"\w+")
    assert len(conversions["serial"]) == 1
    assert len(conversions["default"]) >= 3 and len(conversions["cross_warp"]) >= 3
    for texts in conversions.values():
        assert all(re.fullmatch(converted, text) for text in texts), texts


@pytest.mark.parametrize(
    ("dtype", "target", "conversion"),
    [
        (torch.int32, torch.uint64, _THROUGH_INT64),
        (torch.int8, torch.uint32, _THROUGH_INT32),
        (torch.int32, torch.int64, "cutlass.Int64({})"),
    ],
    ids=["int32_to_uint64", "int8_to_uint32", "int32_to_int64"],
)
def test_a_row_fragments_sum_converts_its_elements_by_their_dtype(
    dtype: torch.dtype, target: torch.dtype, conversion: str
) -> None:
    """The reduction of a row fragment converts each element to the dtype of
    ``sum(dtype=...)`` with code of its own, and by the same rule."""
    args = (
        torch.empty(5, 4),
        torch.empty(1, dtype=dtype),
        torch.empty(1, dtype=target),
    )
    with cpu_render_target():
        bound = cpu_bind(largest_pair_sums_into, args)
        config = {**bound.config_spec.default_config().config, **ROW_FRAGMENTS}
        code = bound.to_code(helion.Config(**config))
    summands = re.findall(r"^\s+row_reduce_value\w* = (.*)$", code, re.MULTILINE)
    assert summands == [conversion.format("row_fragment_1[row_reduce_register]")]


@pytest.mark.parametrize(
    ("target", "vector", "operand"),
    [
        (torch.int64, torch.int64, "x[_tensor_index_i]"),
        (
            torch.int32,
            torch.uint32,
            "cutlass.Int32(cutlass.Uint32(x[_tensor_index_i]))",
        ),
        (
            torch.uint64,
            torch.int64,
            "cutlass.Uint64(cutlass.Int64(x[_tensor_index_i]))",
        ),
        (
            torch.uint64,
            torch.uint32,
            "cutlass.Uint64(cutlass.Int64(cutlass.Uint32(x[_tensor_index_i])))",
        ),
        (torch.uint64, torch.float64, "cutlass.Uint64(x[_tensor_index_i])"),
        (
            torch.uint32,
            torch.int8,
            "cutlass.Uint32(cutlass.Int32(x[_tensor_index_i]))",
        ),
        (
            torch.uint32,
            torch.int16,
            "cutlass.Uint32(cutlass.Int32(x[_tensor_index_i]))",
        ),
    ],
    ids=[
        "same",
        "uint32_to_int32",
        "int64_to_uint64",
        "uint32_to_uint64",
        "float",
        "int8_to_uint32",
        "int16_to_uint32",
    ],
)
def test_an_atomic_converts_its_host_vector_to_the_targets_dtype(
    target: torch.dtype, vector: torch.dtype, operand: str
) -> None:
    """The element of a host vector that an atomic over an ``hl.arange``
    index takes is converted to the target's dtype, as the operand of every
    other atomic is and as the reference converts it: the DSL picks the
    signed or the unsigned maximum by the operand's type, and its width has
    to be the element's.  A vector of the target's dtype keeps its text."""
    args = (torch.empty(16, dtype=target), torch.empty(8, dtype=vector))
    with cpu_render_target():
        bound = cpu_bind(arange_maxima_into, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert code.count(f"val={operand}, sem=") == 1
