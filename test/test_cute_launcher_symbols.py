"""The names of a launch: its host wrapper's symbol and source, and its kernel's."""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

from cutlass.cutlass_dsl.cutlass import CuTeDSL
import pytest
import torch

import helion
from helion._testing import cute_offline
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute.launcher import _create_cute_wrapper

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _symbol(wrapper: object, value: float) -> str:
    from cuda.bindings.driver import CUstream
    from cutlass.base_dsl.dsl import BaseDSL

    func = cast("Any", wrapper).__wrapped__
    BaseDSL._lazy_initialize_dsl(func)
    dsl = func._dsl_object
    options = dsl._get_name_options(func)
    default = (
        dsl.mangle_name(
            func.__name__,
            (value, 1, 1, 1, CUstream(0)),
            inspect.signature(func, eval_str=True),
        )
        if options.keep_mangled_name
        else ""
    )
    return cast("str", dsl._customize_generated_name(default, options))


def _parse_global(symbol: str) -> None:
    from cutlass._mlir import ir

    with ir.Context(), ir.Location.unknown():
        # This is the SDK's actual TVM FFI state declaration, before GPU use.
        ir.Operation.parse(
            f"llvm.mlir.global private @__{symbol}_cuda_state(0 : i64) : i64"
        )


@pytest.mark.parametrize("value", [1e16, -1e16, 0.0, -0.0, float("inf"), float("nan")])
def test_runtime_float_wrapper_symbol_is_valid(value: float) -> None:
    wrapper = _create_cute_wrapper(
        SimpleNamespace(__name__="scalar_kernel"), (("scalar", "float"),), (32, 1, 1)
    )
    _parse_global(_symbol(wrapper, value))


def test_wrapper_symbol_is_independent_of_runtime_scalar() -> None:
    wrapper = _create_cute_wrapper(
        SimpleNamespace(__name__="scalar_kernel"), (("scalar", "float"),), (32, 1, 1)
    )
    assert _symbol(wrapper, 1e16) == _symbol(wrapper, 2.0)


def test_wrapper_symbol_preserves_kernel_schema_and_launch_distinctions() -> None:
    kernel = SimpleNamespace(__name__="scalar_kernel")
    other = SimpleNamespace(__name__="scalar_kernel")
    wrappers = [
        _create_cute_wrapper(owner, (("scalar", kind),), block)
        for owner, kind, block in (
            (kernel, "float", (32, 1, 1)),
            (other, "float", (32, 1, 1)),
            (kernel, "int", (32, 1, 1)),
            (kernel, "float", (64, 1, 1)),
        )
    ]
    symbols = [_symbol(wrapper, 2.0) for wrapper in wrappers]
    assert len(set(symbols)) == len(symbols)
    repeated = _create_cute_wrapper(kernel, (("scalar", "float"),), (32, 1, 1))
    assert _symbol(repeated, 2.0) == symbols[0]
    for symbol in symbols:
        _parse_global(symbol)


@pytest.mark.parametrize("kind", ["dynamic", "baked", "wrapper", "runtime_leading"])
def test_pointer_abi_specializations_have_distinct_symbols(kind: str) -> None:
    # Both pointer type facts vary independently across each supported tensor
    # schema encoding. They are absent from the wrapper's generic Pointer AST.
    kernel = SimpleNamespace(__name__="pointer_kernel")
    schemas = []
    symbols = []
    for dtype in (torch.float16, torch.float32):
        for alignment in (16, 8):
            pointer_dtype = str(dtype)
            if kind == "dynamic":
                entry = ("tensor", pointer_dtype, 2)
            elif kind == "baked":
                entry = ("tensor", pointer_dtype, 2, (4, 8), (8, 1))
            elif kind == "wrapper":
                entry = ("wrapper_tensor", "extra", pointer_dtype, 2, (4, 8), (8, 1))
            else:
                entry = (
                    "wrapper_tensor_runtime_leading_extent",
                    "extra",
                    pointer_dtype,
                    2,
                    (8,),
                    (8, 1),
                )
            if alignment != 16:
                entry = (*entry, alignment)
            schema = (entry,)
            schemas.append(schema)
            wrapper = _create_cute_wrapper(kernel, schema, (32, 1, 1))
            symbols.append(_symbol(wrapper, 2.0))
    assert len(set(symbols)) == 4
    for schema, symbol in zip(schemas, symbols, strict=True):
        repeated = _create_cute_wrapper(kernel, schema, (32, 1, 1))
        assert _symbol(repeated, 2.0) == symbol
        _parse_global(symbol)


def _cutlass_double(x: torch.Tensor, out: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        out[i] = x[i] * 2.0


def test_ptxas_sees_no_kernel_name_with_cutlass(tmp_path: Path) -> None:
    """ptxas 13.4.59 assembles a kernel whose name holds "cutlass" in a way
    that can lose a thread's index (``_standalone_compile``). The DSL puts the
    word into every name, and a user's function name can hold it as well."""
    args = (torch.empty(64), torch.empty(64))
    with cpu_target():
        kernel = helion.kernel(_cutlass_double, backend="cute", static_shapes=True)
        code = cpu_bind(kernel, args).to_code(helion.Config(block_sizes=[8]))
    source = tmp_path / "module.py"
    source.write_text(code)
    cute_offline.offline_cubins(
        source,
        "_cutlass_double",
        args,
        target=cpu_target,
        arch="sm_100a",
        num_sm=148,
        ptx_dir=tmp_path / "ptx",
    )
    (ptx,) = (tmp_path / "ptx").glob("*.ptx")
    (name,) = re.findall(r"\.entry (\w+)", ptx.read_text())
    assert "cutlass" not in name
    assert "_cutedsl_double" in name
    # The DSL holds no function that it traced, and so no module's namespace.
    dsl = cast("Any", CuTeDSL)._get_dsl()
    assert dsl.funcBody is None and not dsl.preprocessor.processed_functions


def test_wrappers_of_two_devices_keep_their_sources() -> None:
    """The DSL reads a wrapper's source by the name of its file, when the wrapper
    compiles. By then another thread can have made the one of another device, whose
    grid has another limit."""
    kernel = SimpleNamespace(
        __name__="kernel", _helion_cute_wrapper_plans=[{"kind": "tcgen05_d_tma"}]
    )

    def limit_grid(body: list[str], *_args: object, num_sm: int, **_: object) -> None:
        body.append(f"    grid_x = cutlass.Int32({num_sm})")

    with patch.object(launcher, "_append_cute_wrapper_plan", limit_grid):
        wrappers = {
            num_sm: _create_cute_wrapper(kernel, (), (32, 1, 1), num_sm=num_sm)
            for num_sm in (148, 132)
        }
    for num_sm, wrapper in wrappers.items():
        source = inspect.getsource(cast("Any", wrapper).__wrapped__)
        assert f"Int32({num_sm})" in source
