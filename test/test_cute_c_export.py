"""Ahead-of-time C export of CuTe kernels (``helion.experimental.cute_export``).

The module's own tests run on CPU: how a launch is recorded and what its
tensors' storage says, what the export reads from the header and the object
it writes, and the checks of its facts.  The ``cuda``-marked tests export
real kernels, run them from Python, and link one into a C program that
launches it without Python.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import dataclasses
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import threading
from typing import TYPE_CHECKING
from typing import Any

import pytest
import sympy
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef

import helion
from helion import exc
from helion._compiler.cute.memory_ops import _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
from helion._compiler.cute.state import cute_env_state
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import paged_batch
from helion.experimental import cute_export
from helion.experimental.cute_export import CuteCParameter
from helion.experimental.cute_export import CuteCScalar
from helion.experimental.cute_export import CuteCTensor
from helion.experimental.cute_export import CuteKernelExport
from helion.experimental.cute_export import CuteKernelLaunch
from helion.experimental.cute_export import CuteKernelTensor
import helion.language as hl
from helion.runtime.cute import _c_export
from helion.runtime.cute import launcher

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def test_a_recorded_launch_is_the_launcher_call() -> None:
    """A recorded launch is the launcher call as the launcher reads it: the
    grid and the block padded to three values, the launcher's default block
    where the host code names none."""

    def host(x: torch.Tensor, n: int, *, _launcher: Callable[..., None]) -> None:
        _launcher(
            "kernel", (4,), x, n, block=(32, 2), cute_compile_options="--opt-level 2"
        )
        _launcher("other", (1, 2, 3), x)

    x = torch.empty(8)
    first, second = _c_export._record_launches(host, (x, 3))
    assert (first.kernel, first.grid, first.block, first.compile_options) == (
        "kernel",
        (4, 1, 1),
        (32, 2, 1),
        "--opt-level 2",
    )
    assert first.args[0] is x and first.args[1] == 3
    assert (second.kernel, second.grid, second.block) == (
        "other",
        (1, 2, 3),
        (256, 1, 1),
    )


def test_recording_refuses_unknown_launcher_options() -> None:
    def host(*, _launcher: Callable[..., None]) -> None:
        _launcher("kernel", (1,), cluster=(2, 1, 1))

    with pytest.raises(exc.BackendUnsupported, match="cluster"):
        _c_export._record_launches(host, ())


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _prefix_add(k: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_n, tile_d in hl.tile(out.size()):
        out[tile_n, tile_d] = k[tile_n, tile_d] + v[tile_n, tile_d]
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _stack_store(
    x: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    hl.specialize(dev_ptrs.size(0))
    for tile_z, tile_c in hl.tile([example.size(0), example.size(1)]):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile_z, tile_c] = x[tile_z, tile_c][None]


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _store_through_addresses(
    addresses: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    done = torch.empty_like(values)
    for tile in hl.tile(values.size(0)):
        # Inline assembly not declared pure, storing through loaded addresses.
        done[tile] = hl.inline_asm_elementwise(
            "st.global.f32 [$1], $2; mov.b32 $0, $2;",
            "=r,l,r",
            [addresses[tile], values[tile]],
            dtype=torch.float32,
            is_pure=False,
            pack=1,
        )
    return done


def test_the_memory_a_kernel_writes() -> None:
    """The arguments' memory the device code may write (``_written_storages``):
    a kernel that writes ``out`` from ``k`` and ``v`` writes ``out``'s alone, so
    the export may let ``k`` and ``v`` overlap.  A store through a stack
    tensor's device pointers, and inline assembly not declared pure given
    loaded addresses, reach memory no argument bounds: every pair is kept
    (None)."""
    k, v, out = torch.randn(96, 64), torch.randn(96, 64), torch.empty(32, 64)
    bound = cpu_bind(_prefix_add, (k, v, out))
    assert _c_export._written_storages(bound, (k, v, out)) == {
        StorageWeakRef(out.untyped_storage())
    }
    x, example = torch.randn(32, 64), torch.empty(32, 64)
    ptrs = torch.zeros(2, dtype=torch.uint64)
    bound = cpu_bind(_stack_store, (x, ptrs, example))
    assert _c_export._written_storages(bound, (x, ptrs, example)) is None
    addresses, values = torch.zeros(64, dtype=torch.int64), torch.randn(64)
    bound = cpu_bind(_store_through_addresses, (addresses, values))
    assert _c_export._written_storages(bound, (addresses, values)) is None


def test_arguments_declared_disjoint_are_in_no_overlap_pair(tmp_path: Path) -> None:
    """``assume_disjoint`` names tensor arguments whose memory the caller
    guarantees apart: the tensors in their memory (the argument and its views)
    leave every pair that must not overlap, the others' pairs stay.  A
    position that is not a tensor argument's is refused before anything is
    bound."""
    storage, other = torch.empty(64), torch.empty(64)

    def host(
        x: torch.Tensor, y: torch.Tensor, *, _launcher: Callable[..., None]
    ) -> None:
        out = torch.empty(16)
        _launcher("kernel", (1,), x, x[3:], y, out)

    (launch,) = _c_export._record_launches(host, (storage, other))
    assert launch.disjoint == ((0, 3), (1, 3), (2, 3))
    assumed = _c_export._assume_disjoint(launch, (storage, other), (0,))
    assert assumed.assumed_disjoint == (0, 1)
    assert assumed.disjoint == ((2, 3),)
    assert _c_export._assume_disjoint(launch, (storage, other), ()) is launch
    args = (torch.randn(8), torch.randn(8), 2.0)
    for position, message in (
        (3, "not the position of one of the kernel's 3 arguments"),
        (-1, "not the position"),
        (True, "not the position"),
        (2, "argument 2, which is not a tensor"),
    ):
        with pytest.raises(ValueError, match=message):
            cute_export.export_cute_kernel_to_c(
                _scale_add, args, None, tmp_path, "assumed",
                assume_disjoint=[0, position],
            )  # fmt: skip
    assert _c_export._assumed_positions(args, (1, 0, 1)) == (0, 1)


def test_a_recorded_launch_knows_its_views_and_allocations() -> None:
    """A tensor in an argument's memory at an offset is guaranteed the
    alignment the argument's and the offset's leave, whatever its own
    address; a tensor the host code allocates is taken as aligned to the
    allocator's granularity less its offset into the allocation, and overlaps
    no other tensor of the launch."""
    storage = torch.empty(64)  # the CPU allocator aligns to 64 bytes
    x = storage[1:]  # an element-aligned argument, 4 bytes in

    def host(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        out = torch.empty(16)
        _launcher("kernel", (1,), x, x[3:], x[1:], out, out[2:], 7)

    (launch,) = _c_export._record_launches(host, (x,))
    assert launch.max_alignments == (
        None,  # the argument itself
        4,  # three elements in: 16-byte aligned here, but 4 guaranteed
        4,  # one element in: 8-byte aligned here
        None,
        None,
        None,
    )
    assert launch.min_alignments == (None, None, None, 32, 8, None)
    assert launch.disjoint == (
        (0, 3),
        (1, 3),
        (2, 3),
        (0, 4),
        (1, 4),
        (2, 4),
    )


# Each case is a distinct way to read an argument's values.
@pytest.mark.parametrize(
    "size",
    [
        lambda x: int(x.sum().item()),
        lambda x: x.nonzero().shape[0],
        lambda x: x[x > 0].numel(),
        lambda x: torch.ops.aten.index.Tensor_out(
            x, [x > 0], out=torch.empty(0)
        ).numel(),
        lambda x: x[(x + 3).long()].numel(),
        lambda x: x.index_select(0, x.long()).numel(),
        lambda x: torch.nn.functional.max_unpool1d(
            x.view(1, 1, 4), x.view(1, 1, 4).long(), 1
        ).numel(),
        lambda x: 4 if torch.equal(x, torch.zeros_like(x)) else 2,
    ],
    ids=[
        "item",
        "nonzero",
        "mask",
        "mask_out",
        "index",
        "index_select",
        "unpool",
        "equal",
    ],
)
def test_host_code_that_reads_a_tensor_s_values_is_refused(
    size: Callable[[torch.Tensor], int],
) -> None:
    """The export runs the host code on zero-filled examples: host code
    that reads an argument's values, as a Python value, as the size of an
    operator's output, or as positions it indexes by (computed positions
    could be out of bounds on the examples), is refused."""

    def host(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        out = torch.empty(size(x))
        _launcher("kernel", (1,), x, out)

    with pytest.raises(NotImplementedError, match="reads a tensor's values"):
        _c_export._record_launches(host, (torch.ones(4),))

    # Allocating like, viewing, copying, filling and computing elementwise
    # and by reductions is not such a read; nor is an operator other than a
    # value read on tensors the host code makes of nothing of the arguments.
    def fill(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        x.copy_(torch.ones(4))
        out = torch.empty_like(x)
        out.copy_(x * x.abs().amax())
        out[1:].fill_(0.0)
        positions = torch.arange(4)[torch.tensor([0, 2])]
        _launcher("kernel", (1,), x, out.view(2, 2), positions)

    assert not _c_export._copies_to_host(
        (torch.empty(4), torch.ones(4)), torch.empty(4)
    )
    _c_export._record_launches(fill, (torch.empty(4),))


def test_a_tensor_the_host_code_does_not_allocate_or_take_is_refused() -> None:
    """A launch tensor that is neither an argument's memory nor one the host
    code allocates (a module global, say) holds data the export could not
    tell a program where to find."""
    table = torch.empty(4)

    def host(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        _launcher("kernel", (1,), x, table)

    with pytest.raises(NotImplementedError, match="argument 1 of this launch"):
        _c_export._record_launches(host, (torch.empty(4),))
    # Nor one in the memory of such a tensor that an argument shares.
    with pytest.raises(NotImplementedError, match="global or a closure"):
        _c_export._record_launches(
            host, (table.view_as(table),), {StorageWeakRef(table.untyped_storage())}
        )


@pytest.mark.parametrize(
    "size",
    [
        lambda: int(torch.ones(4).sum().item()),
        lambda: torch.arange(4)[torch.arange(4) > 1].numel(),
        lambda: torch.ops.aten.index.Tensor_out(
            torch.arange(4),
            [torch.arange(4) > 1],
            out=torch.empty(0, dtype=torch.int64),
        ).numel(),
    ],
    ids=["item", "mask", "mask_out"],
)
def test_host_code_that_reads_its_own_tensor_s_values_is_refused(
    size: Callable[[], int],
) -> None:
    """Reading the values of a tensor the host code makes, as a Python value
    or an output size (of any overload of index by a mask), is refused too:
    such a tensor could be random or uninitialized, and the export would fix
    the layout one recording drew."""

    def host(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        _launcher("kernel", (1,), x, torch.empty(size()))

    with pytest.raises(NotImplementedError, match="reads a tensor's values"):
        _c_export._record_launches(host, (torch.ones(4),))


def test_input_alignment_places_examples_at_exactly_that_alignment() -> None:
    """An example sits at an address aligned to the stated alignment and to
    no more (up to 16 bytes): a launch compiled for it assumes no more than
    the calls guarantee."""
    x = torch.empty(4, 6, dtype=torch.float16).t()
    for alignment, expected in ((2, 2), (4, 4), (8, 8), (16, 16), (64, 16)):
        (example,) = _c_export._examples((x,), alignment)
        assert example.shape == x.shape and example.stride() == x.stride()
        assert min(16, example.data_ptr() & -example.data_ptr()) == expected
    # None is the element size; one value for all is at least each tensor's
    # element size, in containers too.
    wide = torch.empty(4, dtype=torch.int64)

    def aligned(args: tuple[object, ...]) -> list[int]:
        return [
            min(16, t.data_ptr() & -t.data_ptr())
            for t in torch.utils._pytree.tree_leaves(args)
            if isinstance(t, torch.Tensor)
        ]

    assert aligned(_c_export._examples((x, 1.0), [None, None])) == [2]
    assert aligned(_c_export._examples((x, [wide, x]), 4)) == [4, 8, 4]
    assert aligned(_c_export._examples((x, [wide, x]), [8, 16])) == [8, 16, 16]
    for bad in ([3], [0], 3, -2):
        with pytest.raises(ValueError, match="power of two"):
            _c_export._examples((x,), bad)
    with pytest.raises(ValueError, match="names 1 alignments for 2"):
        _c_export._examples((x, x), [2])
    # The examples are zero-filled, so host code that gathers by an index
    # argument stays in bounds.
    (example,) = _c_export._examples((torch.full((4,), 7, dtype=torch.int64),), 8)
    assert example.tolist() == [0, 0, 0, 0]


# The header the CuTe DSL writes for a launch with a runtime-layout rank-2
# tensor, a baked tensor and a float scalar (trimmed to what the export reads).
_HEADER = """
#pragma once
#include <cuda_runtime.h>
#ifndef CUTE_DSL_CUDA_ERROR_CHECK
#define CUTE_DSL_CUDA_ERROR_CHECK(err) { \\
    if ((err) != cudaSuccess) { printf("Got Cuda Error"); } \\
}
#endif
typedef struct { cudaLibrary_t module; } p_Kernel_Module_t;
static inline void p_Kernel_Module_Load(p_Kernel_Module_t *module) {
    cudaError_t ret = cudaSuccess;
    CUTE_DSL_CUDA_ERROR_CHECK(ret);
}
static inline int32_t cute_dsl_p_wrapper(p_Kernel_Module_t *module, void *arg0_ptr, int64_t arg0_shape0, int64_t arg0_shape1, int64_t arg0_stride0, int64_t arg0_stride1, void *arg1_ptr, float arg2, int32_t grid_x, int32_t grid_y, int32_t grid_z, cudaStream_t stream) {
    return 0;
}
"""
_SCHEMA = (
    ("tensor", "torch.float32", 2, 8),
    ("tensor", "torch.float16", 1, (4,), (1,)),
    ("scalar", "float"),
    ("scalar_constexpr", "int", 3, 3),
)


def test_entry_point_parameters_follow_the_launch_schema() -> None:
    parameters = _c_export._entry_point_parameters(_HEADER, "p", _SCHEMA)
    assert [(p.name, p.c_type, p.role, p.argument, p.dim) for p in parameters] == [
        ("module", "p_Kernel_Module_t *", "module", None, None),
        ("arg0_ptr", "void *", "pointer", 0, None),
        ("arg0_shape0", "int64_t", "size", 0, 0),
        ("arg0_shape1", "int64_t", "size", 0, 1),
        ("arg0_stride0", "int64_t", "stride", 0, 0),
        ("arg0_stride1", "int64_t", "stride", 0, 1),
        ("arg1_ptr", "void *", "pointer", 1, None),
        ("arg2", "float", "scalar", 2, None),
        ("grid_x", "int32_t", "grid", None, 0),
        ("grid_y", "int32_t", "grid", None, 1),
        ("grid_z", "int32_t", "grid", None, 2),
        ("stream", "cudaStream_t", "stream", None, None),
    ]
    # A header whose entry point takes other arguments than the launch's
    # wrapper is refused, as is one without the entry point.
    with pytest.raises(NotImplementedError, match="not the launch's"):
        _c_export._entry_point_parameters(_HEADER, "p", _SCHEMA[1:])
    with pytest.raises(NotImplementedError, match="no entry point"):
        _c_export._entry_point_parameters(_HEADER, "q", _SCHEMA)


def test_the_header_must_let_a_program_see_module_load_errors() -> None:
    _c_export._check_error_check_macro(_HEADER)
    unguarded = _HEADER.replace("#ifndef CUTE_DSL_CUDA_ERROR_CHECK\n", "")
    with pytest.raises(NotImplementedError, match="#ifndef"):
        _c_export._check_error_check_macro(unguarded)
    unused = _HEADER.replace("CUTE_DSL_CUDA_ERROR_CHECK(ret);", "")
    with pytest.raises(NotImplementedError, match="unreported"):
        _c_export._check_error_check_macro(unused)


def test_the_runtime_forwards_forward_to_the_public_cuda_apis() -> None:
    """Every forward the source defines is found and calls the public CUDA
    function of its name: ``_cudaX`` the runtime's ``cudaX``
    (``_cudaLaunchKernelEx`` its C entry ``cudaLaunchKernelExC``), and ``_cuX``
    the driver's ``cuX``, which the driver's entry point query names without
    a version suffix (``_cuEventDestroy_v2`` asks for ``cuEventDestroy``)."""
    source = _c_export.cuda_runtime_forwards_source()
    symbols = _c_export._cuda_runtime_forwarded_symbols()
    assert {
        "_cudaLaunchKernelEx",
        "_cudaLibraryLoadData",
        "_cuTensorMapEncodeTiled",
        "_cuEventDestroy_v2",
        "cuda_dialect_assert_success",
    } <= symbols
    bodies = {
        symbol: source.split(f" {symbol}(", 1)[1].split("\n}", 1)[0]
        for symbol in symbols
    }
    for symbol, body in bodies.items():
        if symbol == "_cudaLaunchKernelEx":
            assert "cudaLaunchKernelExC(" in body
        elif symbol.startswith("_cuda"):
            assert f"return {symbol[1:]}(" in body, symbol
        elif symbol.startswith("_cu"):
            name = symbol[1:].removesuffix("_v2")
            assert f'call_driver<Fn>("{name}"' in body, symbol


def test_the_object_symbol_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exported object may call only the forwarded CUDA symbols, and every
    external symbol it defines carries its prefix as a word of its name."""
    outputs: dict[str, str] = {}

    def nm(*arguments: str) -> str:
        return outputs["-u" if arguments[0] == "-u" else "defined"]

    monkeypatch.setattr(_c_export, "_run_nm", nm)
    outputs["-u"] = (
        "                 U _cudaLibraryLoadData\n                 U memcpy\n"
    )
    outputs["defined"] = (
        "0000000000000000 T _mlir_launch7_cuda_init\n"
        "0000000000000010 W DW.ref.__gxx_personality_v0\n"
    )
    _c_export._check_object_symbols([Path("launch7.o")], "launch7")
    outputs["-u"] += "                 U _cudaNotForwarded\n"
    with pytest.raises(RuntimeError, match="_cudaNotForwarded"):
        _c_export._check_object_symbols([Path("launch7.o")], "launch7")
    outputs["-u"] = ""
    for symbol in ("shared_helper", "_mlir_launch70_cuda_init"):
        outputs["defined"] = f"0000000000000020 T {symbol}\n"
        with pytest.raises(RuntimeError, match=symbol):
            _c_export._check_object_symbols([Path("launch7.o")], "launch7")


def test_a_tensor_matches_the_layout_and_alignment_it_was_compiled_for() -> None:
    fact = CuteCTensor(
        index=0,
        dtype=torch.float32,
        shape=(4, 1, 3),
        stride=(3, 3, 1),
        alignment=16,
        runtime_layout=False,
    )
    storage = torch.empty(64)
    assert fact.matches(storage[:12].view(4, 1, 3))
    # A dimension of one element moves no address, whatever its stride.
    assert fact.matches(storage[:12].as_strided((4, 1, 3), (3, 7, 1)))
    assert not fact.matches(storage[:12].view(4, 3, 1))
    assert not fact.matches(storage[1:13].view(4, 1, 3))  # 4-byte aligned
    assert not fact.matches(storage[:12].view(4, 1, 3).to(torch.float16))
    assert not fact.matches(storage[:24].as_strided((4, 1, 3), (6, 3, 2)))
    assert fact.byte_span == 12 * 4
    assert fact.wrapper_layout == ((4, 1, 3), (3, 3, 1))
    scalar = CuteCTensor(0, torch.float16, (), (), 2, True)
    assert scalar.wrapper_layout == ((1,), (1,))
    assert scalar.byte_span == 2


def _launch(**facts: Any) -> CuteKernelLaunch:
    defaults: dict[str, Any] = {
        "prefix": "p",
        "object_path": Path("p.o"),
        "header_path": Path("p.h"),
        "entry_point": "cute_dsl_p_wrapper",
        "module_type": "p_Kernel_Module_t",
        "module_load": "p_Kernel_Module_Load",
        "module_unload": "p_Kernel_Module_Unload",
        "parameters": (CuteCParameter("module", "p_Kernel_Module_t *", "module"),),
        "tensors": (),
        "scalars": (),
        "disjoint_tensors": (),
        "grid": ("INT64_C(1)",) * 3,
        "integer_arguments": (),
        "block": (32, 1, 1),
        "compile_options": "",
        "arch": "sm_90a",
        "num_sm": None,
        "num_args": 0,
        "device": torch.device("cuda", 0),
        "host_function": None,
        "_compiled": None,
        "_grid": (sympy.Integer(1),) * 3,
    }
    return CuteKernelLaunch(**{**defaults, **facts})


def _export(launch: CuteKernelLaunch) -> CuteKernelExport:
    """The export of fixed shapes ``export_cute_kernel_to_c`` makes of ``launch``."""
    return CuteKernelExport(
        prefix=launch.prefix,
        tensors=tuple(
            CuteKernelTensor(t.index, t.dtype, t.shape, t.stride)
            for t in launch.tensors
        ),
        scalars=tuple(s for s in launch.scalars if not s.constant),
        m=None,
        bounds=None,
        ranges=(),
        launches=(launch,),
        num_args=launch.num_args,
    )


def test_the_checks_of_an_exported_launch() -> None:
    """What a call must match: its tensors and runtime scalars (not the
    scalars the kernel compiles in), every tensor's layout and alignment,
    every scalar's type, and the pairs of tensors that must not overlap; and
    no tensor may be a lazily negated view, whose data pointer holds the
    values before the negation."""
    vector = CuteCTensor(0, torch.float32, (8,), (1,), 16, False)
    launch = _launch(
        tensors=(vector, CuteCTensor(1, torch.float32, (8,), (1,), 4, False)),
        scalars=(CuteCScalar(2, "float", 2.0, False), CuteCScalar(3, "int", 3, True)),
        disjoint_tensors=((0, 1),),
        num_args=4,
    )
    export = _export(launch)
    assert export.scalars == (CuteCScalar(2, "float", 2.0, False),)
    storage = torch.empty(64)
    a, b = storage[:8], storage[16:24]
    export.check(a, b, 5.0)
    with pytest.raises(ValueError, match="takes 2 tensors and 1 scalars, got 4"):
        export.check(a, b, 5.0, 3)
    with pytest.raises(ValueError, match="argument 1 is not a tensor"):
        export.check(a, 5.0, 5.0)
    with pytest.raises(ValueError, match="argument 0 does not have the layout"):
        export.check(storage[1:9], b, 5.0)
    export.check(a, storage[17:25], 5.0)  # argument 1 is 4-byte aligned
    with pytest.raises(ValueError, match="argument 2 is not a float"):
        export.check(a, b, 5)
    with pytest.raises(ValueError, match="arguments 0 and 1 overlap"):
        export.check(a, storage[4:12], 5.0)
    # A tensor that only touches the other tensor's end does not overlap it.
    export.check(a, storage[8:16], 5.0)
    with pytest.raises(ValueError, match="lazily negated"):
        export.check(torch._neg_view(a), b, 5.0)
    # The launch's own check of the compiled-in value, which a call does not
    # pass: the export fills in the recorded one.
    with pytest.raises(ValueError, match="compiled in as 3"):
        launch._check((a, b, 5.0, 4), launch.tensors)
    assert export.m is None and export.ranges == () and export.bounds is None
    with pytest.raises(ValueError, match="fixed shapes"):
        export.range_of(4)


def test_a_failed_launch_of_an_export_does_not_read_the_success_of_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In CuTe DSL 4.8.1 the executor of the compiled function has one cell for the CUDA
    status of all its launches, which it reads after each."""
    launched = threading.Event()
    status: list[int] = []
    codes = iter((1, 0))

    def run(*args: object) -> None:
        status[:] = [next(codes)]
        launched.set()
        threading.Event().wait(0.1)
        if status[0]:
            raise RuntimeError(f"CUDA error {status[0]}")

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(launcher, "_ensure_cuda_context", lambda: None)
    monkeypatch.setattr(launcher, "_cute_current_stream", lambda: None)
    imports = (None, None, None)
    monkeypatch.setattr(launcher, "_get_cute_launcher_imports", lambda: imports)
    launch = _launch(parameters=(), _compiled=run)
    with ThreadPoolExecutor(1) as thread:
        failed = thread.submit(launch._run, (), (1, 1, 1), ())
        assert launched.wait(30)
        launch._run((), (1, 1, 1), ())
        with pytest.raises(RuntimeError, match="CUDA error 1"):
            failed.result(30)


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _scale_add(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * scale + y[tile]
    return out


def test_export_cute_kernel_to_c_takes_one_launch_and_one_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The export takes one Config (or None), and a kernel whose host code
    makes one launch: one with several is refused, saying so."""
    args = (torch.empty(4, 4), torch.empty(4, 4), 2.0)
    with pytest.raises(TypeError, match="takes one Config"):
        cute_export.export_cute_kernel_to_c(
            _scale_add, args, [helion.Config()], "d", "p"
        )
    monkeypatch.setattr(_c_export, "_capture", lambda *_: [object(), object()])
    with pytest.raises(NotImplementedError, match="makes one launch; .* makes 2"):
        cute_export.export_cute_kernel_to_c(_scale_add, args, None, "d", "p")


# --- Exports of real kernels -------------------------------------------------


@pytest.fixture(scope="module")
def scale_add(tmp_path_factory: pytest.TempPathFactory) -> CuteKernelExport:
    """``_scale_add`` on 64 x 96 floats, exported once per module."""
    x = torch.randn(64, 96, device=DEVICE)
    y = torch.randn(64, 96, device=DEVICE)
    return cute_export.export_cute_kernel_to_c(
        _scale_add,
        (x, y, 2.0),
        None,
        tmp_path_factory.mktemp("scale_add"),
        "scale_add",
    )


_DRIVER = textwrap.dedent(
    r"""
    // Launches the exported scale_add on 64 x 96 floats and checks the result.
    #include <cmath>
    #include <cstdio>
    #include <vector>

    #include <cuda_runtime.h>

    static cudaError_t load_status = cudaSuccess;
    #define CUTE_DSL_CUDA_ERROR_CHECK(err) \
      { const cudaError_t e = (err); if (e != cudaSuccess) load_status = e; }
    #include "scale_add.h"

    int main() {
      const int n = 64 * 96;
      std::vector<float> x(n), y(n), out(n);
      for (int i = 0; i < n; ++i) {
        x[i] = 0.25f * (i % 37);
        y[i] = 1.0f - (i % 11);
      }
      float *d_x, *d_y, *d_out;
      cudaMalloc(&d_x, n * sizeof(float));
      cudaMalloc(&d_y, n * sizeof(float));
      cudaMalloc(&d_out, n * sizeof(float));
      cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_y, y.data(), n * sizeof(float), cudaMemcpyHostToDevice);
      scale_add_Kernel_Module_t module;
      scale_add_Kernel_Module_Load(&module);
      if (load_status != cudaSuccess) {
        printf("module load failed: %s\n", cudaGetErrorString(load_status));
        return 1;
      }
      const int status = cute_dsl_scale_add_wrapper(
          &module, d_x, d_y, d_out, 3.0f, GRID_X, GRID_Y, GRID_Z, nullptr);
      if (status != 0 || cudaDeviceSynchronize() != cudaSuccess) {
        printf("launch failed: %d\n", status);
        return 1;
      }
      cudaMemcpy(out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);
      for (int i = 0; i < n; ++i) {
        if (std::fabs(out[i] - (x[i] * 3.0f + y[i])) > 1e-5f) {
          printf("mismatch at %d: %f\n", i, out[i]);
          return 1;
        }
      }
      scale_add_Kernel_Module_Unload(&module);
      printf("C_EXPORT_OK\n");
      return 0;
    }
    """
)


def _c_toolchain() -> tuple[str, Path] | None:
    """The host C++ compiler and the CUDA toolkit to build a C program with."""
    from torch.utils.cpp_extension import CUDA_HOME

    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None or CUDA_HOME is None:
        return None
    return compiler, Path(CUDA_HOME)


def test_helion_and_its_experimental_package_do_not_import_the_export() -> None:
    """helion/__init__.py imports helion.experimental, which imports nothing of
    helion.experimental.cute_export: the export is imported on demand."""
    root = Path(helion.__file__).parent
    for path in (root / "__init__.py", root / "experimental" / "__init__.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                names.append(getattr(node, "module", None) or "")
                assert not any("cute_export" in name for name in names), path


@pytest.mark.slow
def test_the_experimental_export_is_imported_on_demand_without_cutlass() -> None:
    """``import helion`` imports neither helion.experimental.cute_export nor
    its implementation, and the module imports with the CuTe DSL unavailable:
    the DSL is imported when a launch is compiled."""
    code = (
        "import sys\n"
        "sys.modules['cutlass'] = None\n"
        "import helion\n"
        "assert 'helion.experimental.cute_export' not in sys.modules\n"
        "assert not [m for m in sys.modules if m.startswith('helion.runtime.cute._c_')]\n"
        "import helion.experimental.cute_export\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_exported_launch_runs_in_a_c_program(
    scale_add: CuteKernelExport, tmp_path: Path
) -> None:
    """The export of a kernel of fixed shapes records what a call must match
    and runs from Python; linked with the runtime forwards into a C program,
    its launch runs without Python and computes what the kernel computes."""
    export = scale_add
    (launch,) = export.launches
    assert launch.object_path.is_file() and launch.header_path.is_file()
    assert (export.m, export.bounds, export.ranges) == (None, None, ())
    assert export.tensors == tuple(
        CuteKernelTensor(i, torch.float32, (64, 96), (96, 1)) for i in range(3)
    )
    # The output, which the host code allocates, is taken as aligned to the
    # allocator's granularity and apart from the inputs.
    assert [t.alignment for t in launch.tensors] == [16, 16, 32]
    assert set(export.disjoint_tensors) == {(0, 2), (1, 2)}
    assert not any(t.runtime_layout for t in launch.tensors)
    assert export.scalars == (CuteCScalar(3, "float", 2.0, False),)
    assert launch.integer_arguments == ()
    grid = launch.grid_at()
    assert launch.grid == tuple(f"INT64_C({value})" for value in grid)
    assert [p.role for p in launch.parameters] == [
        "module",
        "pointer",
        "pointer",
        "pointer",
        "scalar",
        "grid",
        "grid",
        "grid",
        "stream",
    ]
    assert "--enable-tvm-ffi" not in launch.compile_options
    assert "nvvm-options=-prec-div=0" in launch.compile_options
    major, minor = torch.cuda.get_device_capability(DEVICE)
    assert export.arch == launch.arch and export.arch.startswith(f"sm_{major}{minor}")

    a, b = torch.randn(64, 96, device=DEVICE), torch.randn(64, 96, device=DEVICE)
    out = torch.empty_like(a)
    export.launch(a, b, out, 3.0)
    torch.testing.assert_close(out, a * 3.0 + b)
    with pytest.raises(ValueError, match="layout or alignment"):
        export.launch(a.t().contiguous().t(), b, out, 3.0)
    with pytest.raises(ValueError, match="overlap"):
        export.launch(a, b, a, 3.0)

    toolchain = _c_toolchain()
    if toolchain is None:
        pytest.skip("needs a host C++ compiler and a CUDA toolkit")
    compiler, cuda = toolchain
    library = cute_export.build_cuda_runtime_forwards(tmp_path)
    driver = tmp_path / "driver.cpp"
    driver.write_text(_DRIVER)
    defines = [
        f"-DGRID_{axis}={value}" for axis, value in zip("XYZ", grid, strict=True)
    ]
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            *defines,
            f"-I{launch.header_path.parent}",
            f"-I{cuda / 'include'}",
            str(driver),
            str(launch.object_path),
            str(library),
            f"-L{cuda / 'lib64'}",
            f"-L{cuda / 'lib'}",
            "-lcudart",
            "-o",
            str(tmp_path / "driver"),
        ],
        check=True,
    )
    ran = subprocess.run(
        [str(tmp_path / "driver")], capture_output=True, text=True, timeout=120
    )
    assert "C_EXPORT_OK" in ran.stdout, ran.stdout + ran.stderr


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_standalone_module_launch_records_as_the_kernel_s(
    scale_add: CuteKernelExport,
) -> None:
    """The launch of a module ``to_code(allow_helion_deps=False)`` wrote is
    recorded with the launch schema of the kernel's own launch, which the
    export compiles; the export's host function runs with another launcher,
    as a program that traces it runs it."""
    from torch._inductor.codecache import PyCodeCache

    from helion.runtime.cute.launcher import _build_cute_schema_and_args

    x = torch.randn(64, 96, device=DEVICE)
    y = torch.randn(64, 96, device=DEVICE)
    (launch,) = _c_export._capture(_scale_add, (x, y, 2.0), None, 16)
    bound = _scale_add.bind((x, y, 2.0))
    code = bound.to_code(
        bound.config_spec.default_config(),
        options=helion.OutputCodeOptions(allow_helion_deps=False),
    )
    entrypoint = getattr(PyCodeCache.load(code), _scale_add.name)
    (standalone,) = _c_export._record_launches(entrypoint, (x, y, 2.0))
    for name in ("grid", "block", "compile_options", "min_alignments"):
        assert getattr(standalone, name) == getattr(launch, name), name
    made: list[object] = []
    host_function = scale_add.launches[0].host_function
    assert host_function is not None
    host_function(
        x,
        y,
        2.0,
        **{
            cute_export.LAUNCHER_PARAMETER: lambda kernel, *_, **__: made.append(kernel)
        },
    )
    assert made == [launch.kernel]
    schemas = [
        _build_cute_schema_and_args(
            recorded.kernel,
            recorded.args,
            recorded.grid,  # pyrefly: ignore[bad-argument-type]
        ).schema
        for recorded in (launch, standalone)
    ]
    assert schemas[0] == schemas[1]


@dataclasses.dataclass
class _Record:
    tensor: torch.Tensor


_TABLE: torch.Tensor | None = None
_TABLES: list[_Record] = []


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _plus_table(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + _TABLE[tile]  # pyrefly: ignore[unsupported-operation]
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _plus_local_table(x: torch.Tensor) -> torch.Tensor:
    table = _TABLE
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + table[tile]  # pyrefly: ignore[unsupported-operation]
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _plus_listed_table(x: torch.Tensor) -> torch.Tensor:
    tables = [_TABLES[0].tensor[:]]
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + tables[0][tile]
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_launch_that_reads_a_global_tensor_is_refused(tmp_path: Path) -> None:
    """The host code passes a global tensor of the kernel's module to the
    launch, read directly, through a local, or as a view of a dataclass's
    field in a global list kept in a local list: its contents would have to
    come from the program, so the export refuses it."""
    global _TABLE
    _TABLE = torch.randn(64, 96, device=DEVICE)
    _TABLES[:] = [_Record(_TABLE)]
    x = torch.randn(64, 96, device=DEVICE)
    for kernel in (_plus_table, _plus_local_table, _plus_listed_table):
        with pytest.raises(NotImplementedError, match="global or a closure"):
            cute_export.export_cute_kernel_to_c(kernel, (x,), None, tmp_path, "table")


_READS_ITS_MODULE = """
import helion
import helion.language as hl
import torch

LIMITS = [torch.float32]


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def doubled(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((32,), dtype=LIMITS[0])
    for i in hl.tile(32):
        out[i] = 2 * x[i]
    return out
"""


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_export_reads_the_globals_of_its_own_module(tmp_path: Path) -> None:
    # PyCodeCache finds loaded code by its text.
    (tmp_path / "exported_rows.py").write_text(_READS_ITS_MODULE)
    x = torch.randn(32, device=DEVICE)
    first = load_generated_module(tmp_path / "exported_rows.py")
    _c_export._capture(first.doubled, (x,), None, 16)
    second = load_generated_module(tmp_path / "exported_rows.py")
    second.doubled.bind((x,))
    first.LIMITS[0] = torch.bfloat16
    (launch,) = _c_export._capture(second.doubled, (x,), None, 16)
    dtypes = [arg.dtype for arg in launch.args if isinstance(arg, torch.Tensor)]
    assert dtypes == [torch.float32, torch.float32]


def test_a_function_variable_named_like_an_import_is_no_module_read() -> None:
    """The scan of the reads from outside the arguments tells a module-level
    import from a variable of the same name, as Python scopes it."""
    source = textwrap.dedent(
        """
        import builtins as _source_module

        def host(x, fn):
            a = [_source_module.len(x) for _source_module in x]
            b = (lambda _source_module: _source_module.view(4))
            c = list(_source_module for _source_module in _source_module.iter(x))
            d = (lambda a: _source_module.pow(a), lambda _source_module: _source_module.neg)
            e = (_source_module.sum for _source_module in x), (_source_module.all for i in x)
            f = {sum(_source_module.key for _source_module in x): list(_source_module.value for i in x) for _ in x}
            return _source_module.abs(x)

        def other(y):
            _source_module = y
            def inner():
                global _source_module
                return _source_module.max(y)
            return _source_module.min(4), inner
        """
    )
    module_level = {
        node.attr: _c_export._names_module_level(table, "_source_module")
        for node, table in _c_export._scoped_nodes(source)
        if isinstance(node, ast.Attribute)
        and node.attr
        in (
            "len",
            "view",
            "abs",
            "max",
            "min",
            "iter",
            "pow",
            "neg",
            "sum",
            "all",
            "key",
            "value",
        )
    }
    # From Python 3.12 the comprehension is inlined into ``host`` and has no
    # table of its own, so its target is taken for the module: a refusal at
    # worst, never a hidden read.
    assert module_level == {
        "len": sys.version_info >= (3, 12),
        "view": False,
        "abs": True,
        "max": True,
        "min": False,
        # A generator's first iterable is the enclosing scope's.
        "iter": True,
        # Two lambdas, and two generator expressions, on one line.
        "pow": True,
        "neg": False,
        "sum": False,
        "all": True,
        # Generator expressions in a dict comprehension's key and value.
        "key": False,
        "value": True,
    }


@pytest.mark.cuda
@skipIfNotCUDA()
def test_host_code_that_copies_a_tensor_to_the_host_is_refused() -> None:
    """A CUDA tensor's values reach the host through a copy (``.tolist()``
    reads the copy's memory with no operator after it): an operator with a
    CUDA input and a CPU output or written operand is refused, whatever the
    tensors (an argument or one the host code makes) and the operator, a
    write before it happens; a copy to the device is not."""
    copies = [
        lambda x: x.tolist(),
        lambda x: torch.ones(4, device=x.device).tolist(),
        lambda x: torch.ones(4, device=x.device).to("cpu:0"),
        lambda x: torch.empty(4).copy_(torch.ones(4, device=x.device)),
        lambda x: torch.ops.aten.copy.default(
            torch.empty(4), torch.ones(4, device=x.device)
        ),
        lambda x: torch.ops.aten._to_copy.out(
            torch.ones(4, device=x.device), out=torch.empty(4)
        ),
        lambda x: torch._foreach_copy_(
            [torch.empty(4)], [torch.ones(4, device=x.device)]
        ),
    ]
    for copy in copies:

        def host(
            x: torch.Tensor,
            *,
            _launcher: Callable[..., None],
            copy: Callable[[torch.Tensor], object] = copy,
        ) -> None:
            copy(x)
            _launcher("kernel", (1,), x)

        with pytest.raises(NotImplementedError, match="reads a tensor's values"):
            _c_export._record_launches(host, (torch.ones(4, device=DEVICE),))

    # A refused write leaves the CPU tensor as it was.
    buffer = torch.ones(4)

    def download(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        buffer.copy_(x)
        _launcher("kernel", (1,), x)

    with pytest.raises(NotImplementedError, match="aten::copy_"):
        _c_export._record_launches(download, (torch.zeros(4, device=DEVICE),))
    assert buffer.tolist() == [1.0, 1.0, 1.0, 1.0]

    def upload(x: torch.Tensor, *, _launcher: Callable[..., None]) -> None:
        x.copy_(torch.ones(4))
        _launcher("kernel", (1,), x, torch.ones(4).to(x.device))

    _c_export._record_launches(upload, (torch.ones(4, device=DEVICE),))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_input_alignment_compiles_for_what_the_calls_guarantee(
    scale_add: CuteKernelExport, tmp_path: Path
) -> None:
    """With ``input_alignment`` the launch is compiled for element-aligned
    tensors and runs on any of them, even when exported from fake tensors
    inside the caller's fake mode; the export at the default 16 bytes
    refuses them."""
    with FakeTensorMode() as mode:
        x = mode.from_tensor(torch.empty(64, 96, device=DEVICE))
        y = mode.from_tensor(torch.empty(64, 96, device=DEVICE))
        export = cute_export.export_cute_kernel_to_c(
            _scale_add,
            (x, y, 2.0),
            None,
            tmp_path,
            "element_aligned",
            input_alignment=[4, 4, None],
        )
    assert [t.alignment for t in export.launches[0].tensors] == [4, 4, 32]
    storage = torch.randn(2 * 64 * 96 + 1, device=DEVICE)
    a = storage[1 : 1 + 64 * 96].view(64, 96)
    b = storage[64 * 96 + 1 :].view(64, 96)
    out = torch.empty(64, 96, device=DEVICE)
    export.launch(a, b, out, 2.0)
    torch.testing.assert_close(out, a * 2.0 + b)
    with pytest.raises(ValueError, match="layout or alignment"):
        scale_add.check(a, b, out, 2.0)


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_runtime_layout_launch_takes_its_sizes_and_strides(tmp_path: Path) -> None:
    """A launch whose wrapper reads its tensors' layouts at run time (the
    generic MMA's guards) exports an entry point that takes each tensor's
    sizes and strides after its pointer; the export passes the compiled ones."""
    x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
    y = torch.randn(64, 96, device=DEVICE, dtype=torch.bfloat16)
    export = cute_export.export_cute_kernel_to_c(
        _matmul, (x, y), helion.Config(block_sizes=[16, 16, 16]), tmp_path, "matmul"
    )
    (launch,) = export.launches
    if not all(t.runtime_layout for t in launch.tensors):
        pytest.skip("this GPU's matmul bakes its layouts")
    sizes = [p for p in launch.parameters if p.role in ("size", "stride")]
    assert [(p.name, p.c_type, p.argument, p.dim) for p in sizes[:4]] == [
        ("arg0_shape0", "int64_t", 0, 0),
        ("arg0_shape1", "int64_t", 0, 1),
        ("arg0_stride0", "int64_t", 0, 0),
        ("arg0_stride1", "int64_t", 0, 1),
    ]
    assert len(sizes) == 12
    out = torch.empty(128, 96, device=DEVICE, dtype=torch.bfloat16)
    export.launch(x, y, out)
    torch.testing.assert_close(out, (x.float() @ y.float()).to(torch.bfloat16))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_runtime_owner_binding_exports_its_base_residues(tmp_path: Path) -> None:
    """The paged attention example over dynamic shapes binds as a
    runtime-owner binding (``ir_passes.key_runtime_owner_pass``), whose key
    holds its inputs' base residues and not their size residues
    (``memory_ops.key_vec_alignment_by_bases``): the export preserves that
    key as it does the full alignment key, and its launch runs the call."""
    module = import_path(EXAMPLES_DIR / "paged_attention.py")
    kernel = module.paged_attention_kernel
    batch = paged_batch(
        [1] * 4,
        [40, 37, 20, 50],
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.float16,
        device=DEVICE,
    )
    args = kernel_arguments(module, batch)
    kernel.reset()
    try:
        bound = kernel.bind(args)
        assert cute_env_state(bound.env).runtime_owner_only
        assert (
            _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
            in bound.env.runtime_input_specializations
        )
        export = cute_export.export_cute_kernel_to_c(
            kernel,
            args,
            helion.Config(block_sizes=[1, 4, 4], cute_mma_dag="warp"),
            tmp_path,
            "paged",
        )
    finally:
        kernel.reset()
    # The call's tensors in the launch's order: tensors of one layout in the
    # kernel's order, the output that the host code allocates last.
    q = batch[0]
    assert isinstance(q, torch.Tensor)
    out = torch.empty_like(q)
    pool = [arg for arg in args if isinstance(arg, torch.Tensor)] + [out]
    call = []
    for tensor in export.tensors:
        match = next(
            candidate
            for candidate in pool
            if candidate.dtype == tensor.dtype
            and tuple(candidate.shape) == tensor.shape
            and candidate.stride() == tensor.stride
        )
        pool = [candidate for candidate in pool if candidate is not match]
        call.append(match)
    assert not pool
    export.launch(*call, *(scalar.value for scalar in export.scalars))
    torch.testing.assert_close(
        out.float(),
        module.paged_attention_reference(*batch).float(),
        atol=2e-2,
        rtol=2e-2,
    )
