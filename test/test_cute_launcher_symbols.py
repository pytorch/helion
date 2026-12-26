"""The names of a launch: its host wrapper's symbol and its kernel's."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec
from importlib.util import spec_from_file_location
import inspect
import re
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import MagicMock
from unittest.mock import patch

from cutlass.cutlass_dsl.cutlass import CuTeDSL
import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import cute_offline
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl
from helion.runtime.cute import standalone_launcher
from helion.runtime.cute.launcher import _create_cute_wrapper

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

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
        target=cpu_render_target,
        arch="sm_100a",
        num_sm=148,
        ptx_dir=tmp_path / "ptx",
    )
    (ptx,) = (tmp_path / "ptx").glob("*.ptx")
    (name,) = re.findall(r"\.entry (\w+)", ptx.read_text())
    assert "cutlass" not in name
    assert "_cutedsl_double" in name


def _launcher_copy(name: str) -> ModuleType:
    """The launcher's file once more, as every exported module holds it."""
    spec = spec_from_file_location(name, standalone_launcher.__file__)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_thread_keeps_neutral_names_while_another_copy_finishes() -> None:
    """The DSL's class is one for the process, and every exported module compiles
    through a copy of the launcher of its own. The second copy's compile starts
    inside the first one's and outlives it: its names stay neutral to the end,
    and a thread that does not compile for Helion has the DSL's names."""
    dsl = CuTeDSL()  # the one of the process
    signature = inspect.signature(lambda: None)

    def name() -> str:
        return cast(
            "str", cast("Any", dsl).mangle_name("my_cutlass_gemm", (), signature)
        )

    first_inside, second_inside, first_done = (threading.Event() for _ in range(3))

    def first() -> str:
        first_inside.set()
        assert second_inside.wait(30)
        return name()

    def second() -> list[str]:
        names = [name()]
        second_inside.set()
        assert first_done.wait(30)
        return [*names, name()]

    copies = [_launcher_copy(f"_helion_launcher_copy_{index}") for index in range(2)]
    compiled = MagicMock()
    compiled.__getitem__.return_value = lambda wrapper: wrapper()
    with (
        patch.object(standalone_launcher.cute, "compile", compiled),
        ThreadPoolExecutor(2) as threads,
    ):
        outer = threads.submit(copies[0]._standalone_compile, first, (), None)
        assert first_inside.wait(30)
        inner = threads.submit(copies[1]._standalone_compile, second, (), None)
        assert second_inside.wait(30)
        assert name().startswith("cutlass_my_cutlass_gemm")
        names = [outer.result(30)]
        first_done.set()
        names += inner.result(30)
    assert all(text.startswith("cutedsl_my_cutedsl_gemm") for text in names), names
    assert name().startswith("cutlass_my_cutlass_gemm")
