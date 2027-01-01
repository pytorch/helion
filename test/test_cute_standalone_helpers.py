from __future__ import annotations

import ast
import builtins
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import ctypes
import dataclasses
import importlib.util
import inspect
import math
import re
import struct
import sys
import textwrap
import types
import typing
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler.cute.standalone import _builtins_for_checks_alone
from helion._compiler.cute.standalone import _check_staged_operand_alignment
from helion._compiler.cute.standalone import _concretize_needed_scalars
from helion._compiler.cute.standalone import _constexpr_schema
from helion._compiler.cute.standalone import _drop_parameters
from helion._compiler.cute.standalone import _fit_repro_call
from helion._compiler.cute.standalone import _Helpers
from helion._compiler.cute.standalone import _module_identifiers
from helion._compiler.cute.standalone import _pin_defaults
from helion._compiler.cute.standalone import _schema_repr
from helion._compiler.output_code_utils import _HOST_FUNCTIONS
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion.autotuner.precompile_future import _load_compiled_fn
from helion.autotuner.precompile_future import _serialize_compiled_fn
from helion.autotuner.precompile_future import _unload_compiled_fn
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute import standalone_launcher
from helion.runtime.cute.arg_signature import ScalarArgFact
from helion.runtime.cute.arg_signature import normalize_scalar
from helion.runtime.cute.standalone_launcher import _standalone_validate

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any


def _load_helper_modules(
    sources: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, source in sources.items():
        path = tmp_path / f"{name.rsplit('.', 1)[-1]}.py"
        path.write_text(textwrap.dedent(source))
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        package, _, child = name.rpartition(".")
        monkeypatch.setattr(sys.modules[package], child, module, raising=False)
        spec.loader.exec_module(module)


@contextmanager
def _standalone_helpers(
    helpers: _Helpers, sources: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, Any]]:
    # Like an exported module, with ``from __future__ import annotations``.
    future = ast.parse("from __future__ import annotations").body
    tree = ast.fix_missing_locations(
        ast.Module(body=[*future, *helpers.emit()], type_ignores=[])
    )
    code = compile(tree, "<standalone-helpers>", "exec")
    namespace: dict[str, Any] = {"types": types}
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "helion", None)
        for name in sources:
            isolated.setitem(sys.modules, name, None)
        exec(code, namespace)
        yield namespace


def test_late_dependency_keeps_every_required_symbol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {
        "helion._standalone_test_shared": """
            def first():
                return 3

            def late():
                return 7
        """,
        "helion._standalone_test_consumer": """
            from helion._standalone_test_shared import late

            def consume():
                return late() * 2
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    shared = helpers.require("helion._standalone_test_shared", {"first"})
    consumer = helpers.require("helion._standalone_test_consumer", {"consume"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        assert exported[shared].first() == 3
        assert exported[consumer].consume() == 14


def test_a_stream_queue_names_no_builtin_in_an_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported module defines its kernel after the copied helpers, under
    the kernel's own name, which may be a builtin's.  The key of a stream's
    queue (the Triton launcher's ``stream_queue``, which the host helpers of
    the CuTe runtime import) is made without naming a builtin, in a thread's
    first call as well."""
    helpers = _Helpers()
    launcher = helpers.require("helion.runtime.triton.launcher", {"stream_queue"})
    with _standalone_helpers(helpers, {}, monkeypatch) as exported:
        stream_queue = exported[launcher].stream_queue

        def taken(*args: object, **kwargs: object) -> None:
            raise AssertionError("a copied helper named a builtin")

        # Every builtin's name is the kernel's.
        exported.update(
            {name: taken for name in dir(builtins) if not name.startswith("_")}
        )
        with ThreadPoolExecutor(max_workers=1) as worker:
            mine = stream_queue(2)
            theirs = worker.submit(stream_queue, 2).result()
        assert stream_queue(2) == mine != theirs
        assert stream_queue(7) == 7


def test_shared_dependency_initializes_before_its_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {
        "helion._standalone_test_dependency": """
            OFFSET = 5
        """,
        "helion._standalone_test_left": """
            from helion._standalone_test_dependency import OFFSET

            INITIAL_VALUE = OFFSET + 1

            def value():
                return INITIAL_VALUE
        """,
        "helion._standalone_test_right": """
            from helion._standalone_test_dependency import OFFSET

            INITIAL_VALUE = OFFSET + 2

            def value():
                return INITIAL_VALUE
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    dependency = helpers.require("helion._standalone_test_dependency", {"OFFSET"})
    left = helpers.require("helion._standalone_test_left", {"value"})
    right = helpers.require("helion._standalone_test_right", {"value"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        assert exported[dependency].OFFSET == 5
        assert exported[left].value() == 6
        assert exported[right].value() == 7


def test_a_name_that_a_try_statement_binds_is_exported_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As ``reduce_helpers`` imports an optional part of the CuTe DSL.
    sources = {
        "helion._standalone_test_optional": """
            try:
                from math import no_such_function as fast
            except ImportError:
                fast = None

            try:
                from math import fsum as total
            except ImportError:
                from builtins import sum as total

            FAST_AVAILABLE = fast is not None

            # A default, and a ``try`` statement that binds the name only
            # when its import succeeds: both statements are the name's.
            exact = None
            try:
                from math import no_such_function as exact
            except ImportError:
                pass

            def add(values):
                if exact is not None:
                    return exact(values)
                return fast(values) if FAST_AVAILABLE else total(values)
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    optional = helpers.require("helion._standalone_test_optional", {"add"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        assert exported[optional].FAST_AVAILABLE is False
        assert exported[optional].add([0.5, 1.5]) == 2.0


def test_dataclass_field_types_are_not_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {
        "helion._standalone_test_state": """
            from dataclasses import dataclass
            import typing

            @dataclass
            class State:
                "Softmax state."

                scale: float
                threshold: typing.Final[float] = 0.5
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    state = helpers.require("helion._standalone_test_state", {"State"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        state_type = exported[state].State
        assert [field.type for field in dataclasses.fields(state_type)] == [
            float,
            typing.Final[float],
        ]
        assert state_type(2.0) == state_type(2.0, 0.5)
        assert state_type.__doc__ == "Softmax state."


def _redefine_like_cute_dsl(function: Any, tree: ast.Module) -> Any:
    """Re-run ``function``'s definition as CuTe DSL's preprocessor does: inside
    a wrapper that sets the function's free variables to ``None``, with the
    values of name defaults it cannot resolve taken from the signature."""
    definition = copy.deepcopy(
        next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == function.__name__
        )
    )
    definition.decorator_list = []
    namespace = dict(function.__globals__)
    for name, cell in zip(
        function.__code__.co_freevars, function.__closure__ or (), strict=True
    ):
        namespace[name] = cell.cell_contents
    parameters = inspect.signature(function).parameters
    arguments = definition.args
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [
        *zip(
            positional[len(positional) - len(arguments.defaults) :],
            arguments.defaults,
            strict=True,
        ),
        *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True),
    ]
    for arg, default in defaults:
        if isinstance(default, ast.Name) and default.id not in namespace:
            namespace[default.id] = parameters[arg.arg].default
    wrapper = ast.parse(f"def _wrapper():\n    return {function.__name__}").body[0]
    assert isinstance(wrapper, ast.FunctionDef)
    wrapper.body[:0] = [
        *(
            ast.parse(f"{name} = None").body[0]
            for name in function.__code__.co_freevars
        ),
        definition,
    ]
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(module, "<cute-dsl>", "exec"), namespace)
    return namespace["_wrapper"]()


def test_jit_helper_defaults_survive_cute_dsl_redefinition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cute = types.ModuleType("_standalone_test_cute")
    cute.jit = lambda function: function  # pyrefly: ignore [missing-attribute]
    monkeypatch.setitem(sys.modules, "_standalone_test_cute", cute)
    sources = {
        "helion._standalone_test_store": """
            import math
            import _standalone_test_cute as cute

            @cute.jit
            def store(value, scale=math.pi, *, offset=math.e, rounding=None):
                return math.floor(value * scale + offset)
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    store = helpers.require("helion._standalone_test_store", {"store"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        function = exported[store].store
        assert function(1.0) == math.floor(math.pi + math.e)
        tree = ast.Module(body=helpers.emit(), type_ignores=[])
        redefined = _redefine_like_cute_dsl(function, tree)
        assert redefined.__defaults__ == (math.pi,)
        assert redefined.__kwdefaults__ == {"offset": math.e, "rounding": None}


@pytest.mark.parametrize(
    "import_statement",
    (
        "from helion._standalone_test_dependency import increment",
        "from ._standalone_test_dependency import increment",
    ),
)
def test_helper_local_import_has_no_helion_dependency(
    import_statement: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {
        "helion._standalone_test_dependency": """
            def increment(value):
                return value + 1
        """,
        "helion._standalone_test_consumer": f"""
            def value():
                {import_statement}
                return increment(8)
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    consumer = helpers.require("helion._standalone_test_consumer", {"value"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        assert exported[consumer].value() == 9


@pytest.mark.parametrize(
    ("import_statement", "local_name"),
    (
        ("from . import _standalone_test_dependency as helper", "helper"),
        ("from helion import _standalone_test_dependency as helper", "helper"),
        ("from . import _standalone_test_dependency", "_standalone_test_dependency"),
        (
            "from helion import _standalone_test_dependency",
            "_standalone_test_dependency",
        ),
    ),
)
def test_helper_submodule_import(
    import_statement: str,
    local_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        "helion._standalone_test_dependency": """
            def increment(value):
                return value + 1
        """,
        "helion._standalone_test_consumer": f"""
            def value():
                {import_statement}
                return {local_name}.increment(8)
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    consumer = helpers.require("helion._standalone_test_consumer", {"value"})

    with _standalone_helpers(helpers, sources, monkeypatch) as exported:
        assert exported[consumer].value() == 9


def test_the_staged_operand_copy_is_exported(monkeypatch: pytest.MonkeyPatch) -> None:
    # A dependency-free export of a kernel with a staged GEMM operand copies
    # the runtime's ``padded_rows`` with its tables
    # (``stage_aligned_operands.lower_host_staging_copies``): the copy runs
    # in a process that cannot import helion. Here on CPU operands, which
    # take the constant pad; ``TestCuteStagedOperandCopyGpu`` runs the
    # exported copy on the device.
    helpers = _Helpers()
    namespace = helpers.require("helion.runtime.cute.staged_operand", {"padded_rows"})
    with _standalone_helpers(helpers, {}, monkeypatch) as exported:
        padded_rows = exported[namespace].padded_rows
        x = torch.arange(35.0).reshape(5, 7)
        for operand in (x, x.T.contiguous().T, torch.arange(40.0).reshape(5, 8)):
            staged = padded_rows(operand, 3, (5, 7))
            expected = torch.constant_pad_nd(operand, [0, 3])
            assert staged.stride() == expected.stride()
            assert torch.equal(staged, expected)


@pytest.mark.parametrize(
    ("module_name", "helper_name"),
    (
        ("helion.runtime.cute.paired_sum", "try_paired_sum_cast"),
        ("helion.runtime.cute.single_sum", "try_single_sum_cast"),
        ("helion.runtime.cute.partial_sums", "partial_sum_state"),
    ),
)
def test_runtime_dependent_launch_helper_is_rejected(
    module_name: str,
    helper_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        "helion._standalone_test_consumer": f"""
            def value():
                from {module_name} import {helper_name}
                return {helper_name}
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    helpers.require("helion._standalone_test_consumer", {"value"})

    with pytest.raises(NotImplementedError, match="runtime-dependent launch plan"):
        helpers.emit()


def test_unaliased_dotted_helion_import_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {
        "helion._standalone_test_dependency": "VALUE = 9\n",
        "helion._standalone_test_consumer": """
            def value():
                import helion._standalone_test_dependency
                return helion._standalone_test_dependency.VALUE
        """,
    }
    _load_helper_modules(sources, tmp_path, monkeypatch)
    helpers = _Helpers()
    helpers.require("helion._standalone_test_consumer", {"value"})

    with pytest.raises(NotImplementedError, match="helper imports require an alias"):
        helpers.emit()


def test_standalone_launcher_holds_the_host_functions_of_helion() -> None:
    """A kernel's host code may call ``helion.cdiv`` and
    ``helion.next_power_of_2``, and an export keeps the calls as written. The
    standalone launcher is Helion-free: its ``helion`` namespace holds copies
    of the functions, which compute what the package's do."""
    assert {fn.__name__ for fn in _HOST_FUNCTIONS} == {"cdiv", "next_power_of_2"}
    exported = standalone_launcher.helion
    for numerator in range(-3, 70):
        assert exported.next_power_of_2(numerator) == helion.next_power_of_2(numerator)
        for denominator in range(1, 9):
            assert exported.cdiv(numerator, denominator) == helion.cdiv(
                numerator, denominator
            )


def test_module_identifiers_include_names_held_as_text() -> None:
    """The export puts the schema of its arguments under a name that nothing
    in the module has. The syntax tree holds some names as text; one of them
    in a host function would make the schema's name a variable of it."""
    module = ast.parse(
        "import os.path as located\n"
        "def host(x, *rest, flag=None):\n"
        "    global counted\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError as caught:\n"
        "        pass\n"
        "    match x:\n"
        "        case [first, *others]:\n"
        "            pass\n"
        "        case {'key': value, **more}:\n"
        "            pass\n"
        "        case whole:\n"
        "            pass\n"
        "    return [item for item in rest]\n"
    )
    assert _module_identifiers(module.body) >= {
        "located",
        "host",
        "x",
        "rest",
        "flag",
        "counted",
        "caught",
        "first",
        "others",
        "value",
        "more",
        "whole",
        "item",
    }


def test_under_aligned_staged_operands_are_refused() -> None:
    """The exported launcher cannot stage an under-aligned operand the way
    ``default_cute_launcher`` does, so export refuses one; an unstaged
    under-aligned tensor exports."""
    aligned = ("tensor", "torch.bfloat16", 1, (8,), (1,), 16)
    under_aligned = ("tensor", "torch.bfloat16", 1, (8,), (1,), 8)
    scalar = ("scalar", "float")
    _check_staged_operand_alignment(((0, False),), (aligned, under_aligned, scalar))
    with pytest.raises(NotImplementedError, match="under-aligned operand"):
        _check_staged_operand_alignment(
            ((0, False), (1, True)), (aligned, under_aligned, scalar)
        )


def test_the_exported_launcher_refuses_an_int_that_int64_cannot_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exported wrapper takes a runtime int as ``cutlass.Int64``, as
    Helion's launcher's does: a launch whose int argument does not fit
    raises before the wrapper is compiled or called.  The module's own
    arguments are not launch arguments: an int that only host code reads
    (``m = n // 2``) is taken at any size, as Helion takes it."""

    def _helion_kernel(n: int) -> None:
        pass

    monkeypatch.setitem(
        standalone_launcher._STANDALONE_LAUNCHES,
        "_helion_kernel",
        ((("scalar", "int"),), None, (256, 1, 1), None, None),
    )
    for value in (2**63, 2**64 - 1, -(2**63) - 1):
        _standalone_validate(value, ("scalar", "int"))
        with pytest.raises(
            OverflowError,
            match=(
                "The int argument `n` of the CuTe kernel _helion_kernel is "
                f"{value}, which does not fit in int64"
            ),
        ):
            standalone_launcher._default_cute_launcher(_helion_kernel, (1,), value)
    # An int that fits gets past the check, to the launch's own: no tensor
    # names a device.
    for value in (2**62, 2**63 - 1, -(2**63)):
        with pytest.raises(ValueError, match="must share one CUDA device"):
            standalone_launcher._default_cute_launcher(_helion_kernel, (1,), value)


def test_drop_parameters_keeps_defaults_aligned() -> None:
    """Dropping parameters (callables the export compiles in) keeps every
    remaining default with its parameter: positional-only, defaulted and
    keyword-only ones included."""
    function = ast.parse(
        textwrap.dedent("""
            def kernel(a, fn, /, b, mod=None, c=1.0, *, hook=None, d=True):
                pass
        """)
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    _drop_parameters(function, {"fn", "mod", "hook"})
    assert ast.unparse(function.args) == "a, /, b, c=1.0, *, d=True"


def test_context_check_asks_the_bindings_where_the_probe_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-launch context check returns the context that the probe wrote
    (a context is current) without the driver bindings; a null handle, an
    error status, or no probe (a libcuda that ctypes cannot load), leaves
    the answer to the bindings' ``cuCtxGetCurrent`` as before."""
    standalone = standalone_launcher
    success = standalone._STANDALONE_CUDA_SUCCESS
    asked: list[int] = []
    probed: list[int] = []

    def current() -> tuple[object, int]:
        asked.append(1)
        return success, 7

    def probe(status: int, handle: int | None) -> typing.Callable[[int], int]:
        def call(address: int) -> int:
            probed.append(address)
            ctypes.c_void_p.from_address(address).value = handle
            return status

        return call

    monkeypatch.setattr(standalone, "_standalone_cu_ctx_get_current", current)
    address = standalone._STANDALONE_CONTEXT_PROBE_CELL.address
    monkeypatch.setattr(standalone, "_standalone_context_probe", probe(0, 9))
    assert standalone._standalone_ensure_cuda_context() == 9
    assert (probed, asked) == ([address], [])
    # No context is current on this thread: the driver writes a null handle.
    monkeypatch.setattr(standalone, "_standalone_context_probe", probe(0, None))
    assert standalone._standalone_ensure_cuda_context() == 7
    assert (probed, asked) == ([address] * 2, [1])
    # CUDA_ERROR_NOT_INITIALIZED: the cell holds what an earlier call wrote.
    monkeypatch.setattr(standalone, "_standalone_context_probe", probe(3, 9))
    assert standalone._standalone_ensure_cuda_context() == 7
    assert (probed, asked) == ([address] * 3, [1, 1])
    monkeypatch.setattr(standalone, "_standalone_context_probe", None)
    assert standalone._standalone_ensure_cuda_context() == 7
    assert (probed, asked) == ([address] * 3, [1, 1, 1])


def test_each_thread_has_a_context_cell_of_its_own() -> None:
    """The probe writes where the calling thread reads: another thread's
    probe between a launch's call and its read lands in another cell."""
    cell = standalone_launcher._STANDALONE_CONTEXT_PROBE_CELL
    with ThreadPoolExecutor(1) as pool:
        # (.result() raises what the thread raised: a cell that only the
        # importing thread has would fail here)
        other = pool.submit(lambda: cell.address).result()
        assert isinstance(other, int)
        assert other != cell.address


def test_launcher_context_check_returns_on_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Helion's launcher asks the probe before the exported launcher's check
    and returns the context it wrote, and runs that check where the probe
    wrote a null handle or reports an error status."""
    checked: list[int] = []

    def check() -> int:
        checked.append(1)
        return 7

    monkeypatch.setattr(launcher, "_STANDALONE_ENSURE_CUDA_CONTEXT", check)
    cell = types.SimpleNamespace(pointer=ctypes.c_void_p(9), address=64)
    monkeypatch.setattr(launcher, "_STANDALONE_CONTEXT_PROBE_CELL", cell)
    seen: list[int] = []

    def answering(address: int) -> int:
        seen.append(address)
        return 0

    monkeypatch.setattr(launcher, "_STANDALONE_CONTEXT_PROBE", answering)
    assert launcher._ensure_cuda_context() == 9
    assert (seen, checked) == ([64], [])
    cell.pointer.value = None
    assert launcher._ensure_cuda_context() == 7
    assert (seen, checked) == ([64, 64], [1])
    cell.pointer.value = 9
    monkeypatch.setattr(launcher, "_STANDALONE_CONTEXT_PROBE", lambda address: 3)
    assert launcher._ensure_cuda_context() == 7
    assert checked == [1, 1]
    monkeypatch.setattr(launcher, "_STANDALONE_CONTEXT_PROBE", None)
    assert launcher._ensure_cuda_context() == 7
    assert checked == [1, 1, 1]


def test_repro_caller_fits_the_entry_point() -> None:
    """The repro caller stops passing dropped callables and passes the
    hard-coded scalars their values instead of placeholders. Its variables
    have the parameters' names: the value of one named ``float`` is written
    without that name."""
    call = ast.parse(
        textwrap.dedent("""
            def call():
                from torch._dynamo.testing import rand_strided
                x = rand_strided(size=(8,), stride=(1,), dtype=torch.float32, device='cpu')
                fn = "UNSUPPORTED TYPE - REPLACE"
                check = False
                float = 1.1
                shift = 1.1
                kernel(x, fn, check, float, shift)
        """)
    ).body[0]
    assert isinstance(call, ast.FunctionDef)
    _fit_repro_call(call, "kernel", {"fn"}, {"check": True, "float": -math.inf})
    lines = ast.unparse(call).splitlines()
    assert "    fn = 'UNSUPPORTED TYPE - REPLACE'" not in lines
    assert "    check = True" in lines
    assert "    shift = 1.1" in lines
    assert lines[-1] == "    kernel(x, check, float, shift)"
    seen = []
    namespace = {"torch": torch, "kernel": lambda *args: seen.append(args[1:])}
    exec(
        compile(ast.Module(body=[call], type_ignores=[]), "<repro>", "exec"),
        namespace,
    )
    namespace["call"]()
    assert seen == [(True, -math.inf, 1.1)]


def test_only_scalars_host_guards_need_are_made_concrete() -> None:
    """Capture keeps bool and float arguments symbolic and makes concrete only
    those whose values it needs (a host branch, the ``float()`` a constexpr
    launch parameter takes): not a bool the host code passes on nor a float
    it computes with. A guard on any other value is refused."""
    shape_env = ShapeEnv()
    with shape_env.ignore_fresh_unbacked_symbols():
        fakes: dict[str, object] = {
            "flag": shape_env.create_unbacked_symbool(),
            "other": shape_env.create_unbacked_symbool(),
            "scale": shape_env.create_unbacked_symfloat(),
            "shift": shape_env.create_unbacked_symfloat(),
            "eps": shape_env.create_unbacked_symfloat(),
        }
        nested = shape_env.create_unbacked_symbool()
    scalars: dict[str, bool | float] = {
        "flag": True,
        "other": False,
        "scale": 2.0,
        "shift": 1.0,
        "eps": 1e-6,
    }
    runs: list[dict[str, bool | float]] = []

    def host(
        flag: Any, other: Any, scale: Any, shift: Any, eps: Any
    ) -> tuple[Any, Any, tuple[str, object]]:
        if not flag:
            raise AssertionError("flag is True")
        assert scale > 0
        # A launch passes ``eps`` to a constexpr parameter, as ``capture`` does.
        return other, shift + 1.0, normalize_scalar(eps)

    def run(values: dict[str, bool | float]) -> None:
        runs.append(dict(values))
        host(**{name: values.get(name, fake) for name, fake in fakes.items()})

    assert _concretize_needed_scalars(run, scalars, fakes) == {
        "flag": True,
        "scale": 2.0,
        "eps": 1e-6,
    }
    assert runs == [
        {},
        {"flag": True},
        {"flag": True, "scale": 2.0},
        {"flag": True, "scale": 2.0, "eps": 1e-6},
    ]

    def run_nested(values: dict[str, bool | float]) -> None:
        bool(nested)

    with pytest.raises(NotImplementedError, match="top-level bool or float"):
        _concretize_needed_scalars(run_nested, scalars, fakes)


def _double(t: torch.Tensor) -> torch.Tensor:
    return t * 2.0


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _host_calls(
    x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    y = fn(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = y[tile] + 1.0
    return out


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _mapped(
    x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = fn(x[tile])
    return out


def _scale_mod(scale: float) -> Callable[[torch.Tensor], torch.Tensor]:
    def mod(t: torch.Tensor) -> torch.Tensor:
        return t * scale

    return mod


@pytest.mark.parametrize("case", ["host_call", "closure_cell"])
def test_callable_used_by_host_code_is_refused(case: str) -> None:
    """The entry point omits callable arguments, so export refuses a kernel
    whose host code uses one: calls it, or reads a value its closure captures
    (lifted as a runtime input). Refused before capture runs."""
    x = torch.randn(128)
    kernel, fn = (
        (_host_calls, _double) if case == "host_call" else (_mapped, _scale_mod(2.0))
    )
    with cpu_target():
        bound = cpu_bind(kernel, (x, fn))
        with pytest.raises(NotImplementedError, match="callable argument the host"):
            bound.to_code(
                bound.config_spec.default_config(),
                options=helion.OutputCodeOptions(allow_helion_deps=False),
            )


def test_pinned_scalars_default_to_their_values() -> None:
    """A hard-coded parameter's default becomes its pinned value, so a call
    that leaves it out passes the constant check."""
    function = ast.parse(
        textwrap.dedent("""
            def kernel(x, check=False, /, scale=1.0, shift=0.0, *, _launcher=None):
                pass
        """)
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    _pin_defaults(function, {"check": True, "scale": float("inf")})
    assert (
        ast.unparse(function.args)
        == "x, check=True, /, scale=float('inf'), shift=0.0, *, _launcher=None"
    )


_PAYLOAD_NAN = struct.unpack("!d", bytes.fromhex("7ff8000000000001"))[0]


def test_a_nan_that_the_file_cannot_hold_is_not_exported() -> None:
    """An export writes a NaN as ``float("nan")``, which is one NaN: a
    constant that is a NaN of another sign or payload is refused, where the
    file would hold another value than the kernel was exported with."""
    assert _schema_repr((("constant", float("nan")),)) == (
        """(('constant', float("nan")),)"""
    )
    function = ast.parse("def kernel(x, scale=1.0):\n    pass").body[0]
    assert isinstance(function, ast.FunctionDef)
    for value in (-float("nan"), _PAYLOAD_NAN):
        assert value != value
        with pytest.raises(NotImplementedError, match="sign and payload of a NaN"):
            _schema_repr((("constant", value),))
        with pytest.raises(NotImplementedError, match="sign and payload of a NaN"):
            _pin_defaults(function, {"scale": value})
    assert ast.unparse(function.args) == "x, scale=1.0"


def test_a_non_finite_constexpr_scalar_is_not_exported() -> None:
    """The launch wrapper holds a Constexpr scalar's value.  No literal
    spells an infinity or a NaN, which the launcher's wrapper reads from its
    globals: an export has the wrapper's source alone, and refuses."""
    assert _constexpr_schema(7) == ("scalar_constexpr", "int", 7, 7)
    assert _constexpr_schema(True) == ("scalar_constexpr", "bool", True, True)
    # The launcher's own entry, with the cache value before the value: two
    # launches of a device function must have one schema, and the values
    # alone do not tell the two zeros apart.
    for value in (2.5, 0.0, -0.0):
        entry = ScalarArgFact(0, "float", value, is_constexpr=True).schema_entry()
        assert _constexpr_schema(value) == entry
        assert entry == ("scalar_constexpr", "float", value.hex(), value)
    assert _constexpr_schema(0.0) != _constexpr_schema(-0.0)
    for value in (float("inf"), -float("inf"), float("nan"), _PAYLOAD_NAN):
        with pytest.raises(NotImplementedError, match="non-finite Constexpr scalar"):
            _constexpr_schema(value)


def test_float_constants_match_exactly() -> None:
    """A pinned int, bool or float matches like the launcher's keys: by
    type, floats to the sign of zero, and a NaN by its bits."""
    _standalone_validate(0.0, ("constant", 0.0))
    _standalone_validate(float("nan"), ("constant", float("nan")))
    _standalone_validate(True, ("constant", True))
    _standalone_validate(3, ("constant", 3))
    for arg, entry in (
        (-0.0, ("constant", 0.0)),
        (0.0, ("scalar_constexpr", "float", -0.0, -0.0)),
        (0, ("constant", 0.0)),
        (0, ("scalar_constexpr", "float", -0.0, -0.0)),
        (1, ("constant", True)),
        (1.0, ("constant", True)),
        (2.0, ("constant", 2)),
        (True, ("constant", 1)),
        (-float("nan"), ("constant", float("nan"))),
        (_PAYLOAD_NAN, ("constant", float("nan"))),
        (float("inf"), ("constant", float("nan"))),
    ):
        with pytest.raises(ValueError, match="does not match the exported CuTe"):
            _standalone_validate(arg, entry)


@skipIfRefEager("to_code is asked for generated code; not meaningful in ref-eager")
def test_exports_no_config_has_are_refused_before_code_is_generated() -> None:
    """The two exports this backend has for no config of a kernel without
    static shapes, the dependency-free module and a JAX entry point, are
    refused before any code is generated.  Code generation specializes
    sizes of such a kernel on the bound kernel (the jagged grouped GEMM's
    generic lowering reads K and N as integers), so an export refused
    afterwards changed the code of the next config: after the refused
    exports the bound kernel records no size it did not record before, and
    the config generated next is the first code of a second bind."""
    require_cute_codegen()
    kernel = helion.kernel(
        import_example("grouped_gemm").grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        cute_segmented_matmul_tiling=True,
    )
    args = (
        torch.empty((640, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int32) * 160,
    )
    config = helion.Config(block_sizes=[16, 16, 16])
    # (one device model, a B200: the refusals read nothing of the device)
    with cpu_render_target(mma_support=default_cute_mma_support(), matmul_num_sm=148):
        bound, fresh = kernel._bind_isolated(args), kernel._bind_isolated(args)
        assert bound.config_spec.target_device_capability == (10, 0)
        recorded = dict(bound.env.shape_env.replacements)
        with patch("helion.runtime.kernel.generate_ast") as generate_ast:
            for options, refusal in (
                (
                    helion.OutputCodeOptions(allow_helion_deps=False),
                    "Standalone CuTe export requires static_shapes=True",
                ),
                (
                    helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True),
                    r"the 'cute' backend does not support to_code\(jax_fn=True\)",
                ),
            ):
                with pytest.raises(NotImplementedError, match=refusal):
                    bound.to_code(config, options=options)
        generate_ast.assert_not_called()
        assert dict(bound.env.shape_env.replacements) == recorded
        assert bound.to_code(config) == fresh.to_code(config)


def _export_on_the_cpu(kernel: helion.Kernel, args: tuple[object, ...]) -> str:
    """``kernel``'s Helion-free CuTe export for ``args``, bound on the CPU;
    the launch capture reads the device's SM count, the B200's as cpu_bind
    models it."""
    with (
        cpu_render_target(),
        patch(
            "torch.cuda.get_device_properties",
            return_value=types.SimpleNamespace(multi_processor_count=148),
        ),
    ):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.default_config(),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )


@without_product_tile_default()
def test_builtin_kernel_and_parameter_keep_the_launch_grid_and_signature() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def type(x, y, max=3, min=4):  # noqa: A001, A002 - public names can be builtins
        m, k = x.size()
        _, n = y.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
            out[tm, tn] = acc
        return out, min, max

    x, y = (torch.empty((512, 512), dtype=torch.bfloat16) for _ in range(2))
    with (
        cpu_render_target(mma_support=default_cute_mma_support(), matmul_num_sm=148),
        patch("helion.runtime.get_num_sm", return_value=148),
    ):
        bound = type._bind_isolated((x, y, 3, 4))
        fn = bound.compile_config(bound.config_spec.default_config())
        portable = _load_compiled_fn(_serialize_compiled_fn(fn))
        try:
            for entry in (fn, portable):
                assert entry.__name__ == "type"
                assert inspect.signature(entry).parameters["min"].default == 4
                device = entry.__globals__["_helion_type"]
                # The DSL inserts loads of type when it rewrites the kernel.
                assert "type" not in inspect.unwrap(device).__globals__
                launch = Mock()
                _, low, high = entry(x, y, min=4, _launcher=launch)
                assert (low, high) == (4, 3)
                launch.assert_called_once()
                assert launch.call_args.args[0] is device
                assert launch.call_args.args[1][0] > 0
                assert "_host_builtins.max(" in inspect.getsource(entry)
        finally:
            _unload_compiled_fn(portable)


_host_choice = "first"


def test_host_locals_do_not_capture_the_launch_grid_builtins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def matmul(x, y):
        max = 3  # noqa: A001
        min = abs  # noqa: A001
        low = min(-4) if _host_choice == "first" else min(-5)
        m, k = x.size()
        _, n = y.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
            out[tm, tn] = acc
        return out, low, max

    x, y = (torch.empty((512, 512), dtype=torch.bfloat16) for _ in range(2))
    with (
        cpu_render_target(mma_support=default_cute_mma_support(), matmul_num_sm=148),
        patch("helion.runtime.get_num_sm", return_value=148),
    ):
        bound = matmul._bind_isolated((x, y))
        # The two-CTA persistent launch grid uses both min and max.
        entry = bound.compile_config(
            helion.Config(
                block_sizes=[256, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
            )
        )
        # The second source call can be untyped at bind time. Both call abs.
        for choice, expected in (("first", 4), ("second", 5)):
            monkeypatch.setitem(globals(), "_host_choice", choice)
            launch = Mock()
            _, low, high = entry(x, y, _launcher=launch)
            assert (low, high) == (expected, 3)
            launch.assert_called_once()
            assert launch.call_args.args[1] == (2, 1, 8)


def test_standalone_runtime_reads_builtin_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def zip(x, y):  # noqa: A001 - the validator calls zip with strict=True
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]
        return out

    x = torch.ones(64)
    path = tmp_path / "add_zip.py"
    path.write_text(_export_on_the_cpu(zip, (x, x)))
    monkeypatch.setitem(sys.modules, "helion", None)
    module = load_generated_module(path)
    module._standalone_validate_args((1,), (("constant", 1),))
    with pytest.raises(ValueError, match="tensor layout"):
        module.zip(x, x)
    assert module.zip.__globals__["_STANDALONE_LAUNCHES"] is module._STANDALONE_LAUNCHES


def test_a_kernel_named_like_a_library_of_the_runtime_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embedded runtime imports the library of its context probe under a
    private name, so a kernel may still be called ``ctypes``."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def ctypes(x, y):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + y[tile]
        return out

    x = torch.ones(64)
    path = tmp_path / "add_ctypes.py"
    path.write_text(_export_on_the_cpu(ctypes, (x, x)))
    monkeypatch.setitem(sys.modules, "helion", None)
    module = load_generated_module(path)
    assert module.ctypes.__name__ == "ctypes"
    probe_globals = module._standalone_load_context_probe.__globals__
    assert probe_globals["_standalone_ctypes"].__name__ == "ctypes"


def _load_on_the_cpu(
    code: str, path: Path, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """The exported module ``code``, imported without Helion, with its checks
    of CUDA arguments of the exported layout left out."""
    path.write_text(code)
    monkeypatch.setitem(sys.modules, "helion", None)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_standalone_validate_args", lambda *args: None)
    monkeypatch.setattr(module, "_standalone_validate_alignment", lambda *args: None)
    return module


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _half_power_by_a_float(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** p
    return out


def test_each_export_names_its_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The DSL names the PTX of a launch that it dumps after the host function. The
    launch differs by the shapes, and by the alignment of the tensors. The same export
    has the same name in every process, whose kernels are other objects."""
    names = []
    for x in (torch.ones(64), torch.ones(128), torch.ones(65)[1:], torch.ones(64)):
        monkeypatch.setattr(PyCodeCache, "modules_no_attr", {})
        code = _export_on_the_cpu(_half_power_by_a_float, (x, 0.5))
        names.append(re.findall(r"def (_standalone_launch_0_\w+)\(", code))
    assert names[0] == names[3] and len(names[0]) == 1
    assert len({name for name, *_ in names}) == 3


def test_a_power_with_a_host_check_exports_without_helion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host function checks the float exponent of an fp16 power through
    the generated module's import of ``builtins``.  The export keeps the
    import and the check (its launch capture runs the host function without
    it, as it cannot decide a condition on a float argument that it holds
    symbolic): the exported function raises eager's error at an exponent
    that fp16 cannot hold, before the launch, and launches at one that it
    can."""
    x = torch.ones(64, dtype=torch.float16)
    code = _export_on_the_cpu(_half_power_by_a_float, (x, 2.0))
    assert "import builtins as _global_source0" in code
    module = _load_on_the_cpu(code, tmp_path / "exported_power.py", monkeypatch)
    launches: list[tuple[object, ...]] = []

    def launcher(*args: object, **kwargs: object) -> None:
        launches.append(args)

    module._half_power_by_a_float(x, 2.0, _launcher=launcher)
    assert len(launches) == 1
    with pytest.raises(
        RuntimeError,
        match="^value cannot be converted to type c10::Half without overflow$",
    ):
        module._half_power_by_a_float(x, 1e5, _launcher=launcher)
    assert len(launches) == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _root_grid_over_an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(n):
        out[i] = x[i] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _root_grid_stepped_by_an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(0, x.size(0), n):
        out[i] = x[i] + 1
    return out


def test_a_root_grids_count_checks_keep_the_export_refused() -> None:
    """A root grid over an int argument, and one stepped by an argument,
    raise their count checks' ``OverflowError`` and ``ValueError`` through the
    module's import of ``builtins``; the export takes that import for the
    host checks' ``RuntimeError`` alone, and refuses these as before (one
    counts its programs with ``helion.runtime._grid_range_length``, which the
    export has no copy of)."""
    x = torch.ones(64, dtype=torch.float16)
    for kernel, args in (
        (_root_grid_over_an_argument, (x, 8)),
        (_root_grid_stepped_by_an_argument, (x, 2)),
    ):
        with pytest.raises(
            NotImplementedError,
            match="cannot import values from the original kernel module",
        ):
            _export_on_the_cpu(kernel, args)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _half_power_on_an_axis(
    x: torch.Tensor, p: float, axis: helion.language.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(axis)):
        out[tile] = x[tile] ** p
    return out


def test_an_annotation_spelled_in_full_is_no_read_of_the_export() -> None:
    """An argument annotated `helion.language.constexpr` keeps its annotation
    in the host function, which the exported module never evaluates: the
    power with its host check exports."""
    x = torch.ones(64, dtype=torch.float16)
    code = _export_on_the_cpu(_half_power_on_an_axis, (x, 2.0, 0))
    assert "import builtins as _global_source0" in code


def test_the_builtins_alias_is_read_outside_annotations() -> None:
    """The alias of the module's ``builtins`` avoids the names of the code
    alone, so an annotation of the kernel's source can spell another module
    by it (`x: _global_source0.Tensor`): the postponed annotation is no read
    of it, an argument's, a return's or an assignment's.  A read in the
    code, in a default and in a decorator is one, evaluated when the module
    runs: only ``RuntimeError`` keeps the alias."""
    head = "import builtins as _global_source0\n"
    check = "    if p < 0:\n        raise _global_source0.RuntimeError('p')\n"
    kept = (
        "def k(x: _global_source0.Tensor, p) -> _global_source0.Tensor:\n"
        "    y: _global_source0.Tensor = x\n" + check,
        "def k(x, *rest: _global_source0.Tensor, **more: _global_source0.T):\n" + check,
    )
    for body in kept:
        assert _builtins_for_checks_alone(ast.parse(head + body)) == {"_global_source0"}
    dropped = (
        "def k(x, p):\n" + check + "    raise _global_source0.ValueError('p')\n",
        "def k(x, p=_global_source0.len):\n" + check,
        "@_global_source0.staticmethod\ndef k(x, p):\n" + check,
    )
    for body in dropped:
        assert _builtins_for_checks_alone(ast.parse(head + body)) == set()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_specialized_int(x: torch.Tensor, k: int) -> torch.Tensor:
    k = hl.specialize(k)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * k
    return out


def test_a_specialized_int_is_exported_as_a_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hl.specialize`` replaces the argument's symbol by its value, and the
    device code holds the value: the export records the argument as that
    constant, by the symbols of its expression as traced, so the exported
    module refuses a call with another value, where it multiplied by the
    first."""
    x = torch.ones(64, dtype=torch.float32)
    code = _export_on_the_cpu(_scaled_by_a_specialized_int, (x, 2))
    module = _load_on_the_cpu(code, tmp_path / "exported_scaled.py", monkeypatch)
    entry = module._STANDALONE_ARGUMENTS[1]
    assert entry == ("constant", 2)
    assert type(entry[1]) is int
    _standalone_validate(2, entry)
    for other in (3, 2.0):
        with pytest.raises(
            ValueError, match="does not match the exported CuTe constant 2"
        ):
            _standalone_validate(other, entry)
