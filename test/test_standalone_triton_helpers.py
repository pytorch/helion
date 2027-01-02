from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import types

import pytest
import torch

import helion
from helion._compiler.output_code_utils import dependency_free_runtime_source
from helion._compiler.triton.backend import TritonBackend
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEagerMark
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import cdiv
from helion._utils import next_power_of_2
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def test_standalone_distinguishes_builtin_from_module_access() -> None:
    backend = TritonBackend()
    check = "def check():\n    helion_triton_helpers.device_error('overflow')\n"
    builtin = backend.embedded_helper_source(check)
    assert "def device_error(" in builtin
    assert "def integer_full(" not in builtin
    aliased = backend.embedded_helper_source(check + "alias = helion_triton_helpers\n")
    assert "def integer_full(" in aliased
    with pytest.raises(ValueError, match="unsupported standalone Triton helpers.*size"):
        backend.embedded_helper_source("helion_triton_helpers.size()")


def test_standalone_helper_attribute_after_extended_arg() -> None:
    # LOAD_ATTR reserves a flag bit in its operand starting with Python 3.12.
    count = 130 if sys.version_info >= (3, 12) else 260
    names = "".join(f"    g{i}\n" for i in range(count))
    body = f"def kernel():\n{names}    return helion_triton_helpers."
    backend = TritonBackend()
    with pytest.raises(ValueError, match="unsupported standalone Triton helpers.*size"):
        backend.embedded_helper_source(body + "size()")
    builtin = backend.embedded_helper_source(body + "device_error('overflow')")
    assert "def device_error(" in builtin
    assert "def integer_full(" not in builtin


def test_embedded_triton_helpers_support_dependency_hashing() -> None:
    pytest.importorskip("triton")
    from torch._inductor.codecache import PyCodeCache

    source = (
        "from __future__ import annotations\n"
        "import types\nimport triton\nimport triton.language as tl\n"
        + TritonBackend().embedded_helper_source("helion_triton_helpers.integer_full")
        + "\n@triton.jit\ndef helper_kernel(x):\n"
        "    return helion_triton_helpers.integer_full([1], x, tl.int32)\n"
    )
    module = PyCodeCache.load(source)
    assert isinstance(module.helion_triton_helpers, types.ModuleType)
    # Computing the key traverses the actual JIT dependencies without a GPU.
    assert isinstance(module.helper_kernel.cache_key, str)


@skipIfNotTriton("Triton helper aliases")
@skipIfRefEagerMark("compiles an outlined device function")
def test_hoisted_snippet_does_not_hide_a_helper_in_an_outlined_loop(
    cpu_codegen: None, tmp_path: Path
) -> None:
    pytest.importorskip("triton")

    def copy(x, flags):
        rows, columns = x.size()
        tmp = torch.zeros_like(x)
        out = torch.empty_like(x)
        for c, r in hl.tile([columns, rows], block_size=[64, 1]):
            live = (flags[:] > 0).sum()
            live = hl.inline_triton(
                "helion_triton_helpers = {0}\nhelion_triton_helpers",
                args=(live,),
                output_like=live,
            )
            if r.begin < live:
                tmp[r, c] = x[r, c] + hl.full([r, c], 1, dtype=torch.int32)
        for row in hl.tile(rows, block_size=4):
            out[row, :] = tmp[row, :] * 2 + tmp[0, :][None, :]
        return out

    args = (torch.ones(16, 128), torch.ones(16, dtype=torch.int32))
    with cuda_metadata_trace():
        bound = bind_on_cpu("triton", copy, args)
        config = helion.Config(
            pid_type="persistent_blocked",
            cross_loop_pipeline="static",
            num_sm_multiplier=1,
            num_warps=4,
        )
        code = bound.to_code(config)
    functions = [
        fn
        for fn in ast.parse(code).body
        if isinstance(fn, ast.FunctionDef)
        and any(p.arg == "helion_triton_helpers" for p in fn.args.args)
    ]
    assert len(functions) == 1
    assert "_helion_integer_full(" in ast.unparse(functions[0])
    if compiles_for_nvidia((9, 0)):
        compile_ttgir(code, args, tmp_path / "outlined.py", capability=(9, 0))


@skipIfNotTriton("Triton helper aliases")
@skipIfRefEagerMark("compiles the device helpers")
@pytest.mark.parametrize("check", [False, True])
def test_reduction_and_device_check_beside_shadowing_snippet(
    cpu_codegen: None, tmp_path: Path, check: bool
) -> None:
    pytest.importorskip("triton")

    def row_max(x):
        out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            v = hl.inline_triton(
                "helion_triton_helpers = {0}\nhelion_triton_helpers",
                args=(x[tile, :],),
                output_like=x[tile, :],
            )
            out[tile] = torch.amax(v, dim=1) + hl.full([tile], 3, dtype=torch.int32)
        return out

    def scale(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=128):
            v = hl.inline_triton(
                "helion_triton_helpers = {0}\nhelion_triton_helpers",
                args=(x[t],),
                output_like=x[t],
            )
            out[t] = torch.add(v, x[t], alpha=t.begin)
        return out

    x = torch.ones(256, dtype=torch.int8) if check else torch.ones(32, 128)
    kernel = helion.kernel(
        scale if check else row_max,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
    )
    bound = kernel.bind((x,))
    code = bound.to_code(
        bound.config_spec.default_config(),
        options=helion.OutputCodeOptions(allow_helion_deps=False),
    )
    name = "device_error" if check else "max_propagate_nan"
    assert f"_helion_{name}(" in code
    if compiles_for_nvidia((9, 0)):
        compile_ttgir(code, (x,), tmp_path / "shadowed.py", capability=(9, 0))


@skipIfNotTriton("Triton's integer fill helper")
@skipIfRefEagerMark("executes generated code")
def test_integer_fill_after_a_snippet_binding_both_names(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("triton")

    def previous(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid(x.size(0)):
            # The precision-zero field builds the preferred alias. Its call
            # belongs to the snippet and must keep calling abs.
            value = hl.inline_triton(
                "_helion_integer{0:.0}_full: tl.constexpr = tl.abs\n"
                "helion_triton_helpers = _helion_integer_full({0})\n"
                "helion_triton_helpers",
                args=(x[row],),
                output_like=x[row],
            )
            last = hl.full([], value, dtype=torch.int32)
            for _ in range(3):
                last = value
                value = value + 1
            out[row] = last
        return out

    x = torch.arange(-4, 0, dtype=torch.int32)
    bound = bind_on_cpu("triton", previous, (x,))
    for deps in (True, False):
        code = bound.to_code(
            bound.config_spec.default_config(),
            options=helion.OutputCodeOptions(allow_helion_deps=deps),
        )
        assert "_helion_integer_full_ = helion_triton_helpers.integer_full" in code
        assert " = _helion_integer_full_([]," in code
        assert ("def integer_full(" in code) == (not deps)
        directory = tmp_path / str(deps)
        directory.mkdir()
        if compiles_for_nvidia((9, 0)):
            compile_ttgir(code, (x,), directory / "compiled.py", capability=(9, 0))
        got = run_on_cpu("triton", code, (x,), directory, monkeypatch)
        torch.testing.assert_close(got, x.abs() + 2)


@skipIfNotTriton("Triton's integer fill helper")
@skipIfRefEagerMark("inspects generated code")
@pytest.mark.parametrize("shadow", [False, True])
@pytest.mark.parametrize("backend", ["triton", "tileir"])
def test_only_generated_integer_fills_follow_the_alias(
    cpu_codegen: None, shadow: bool, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "tileir":
        monkeypatch.setenv("ENABLE_TILE", "1")

    def blocks(x: torch.Tensor, shadow: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            first = hl.full([tile], -2, dtype=torch.int16)
            value = hl.inline_triton(
                "helion_triton_helpers.integer_full({0}.shape, 7, tl.int32)",
                args=(x[tile],),
                output_like=x[tile],
            )
            if shadow:
                value = hl.inline_triton(
                    "helion{0:.0}_triton_helpers = {0}\nhelion_triton_helpers",
                    args=(value,),
                    output_like=value,
                )
            out[tile] = first + value + torch.full_like(x[tile], 3)
        return out

    bound = bind_on_cpu(backend, blocks, (torch.arange(4, dtype=torch.int32), shadow))
    module = ast.parse(bound.to_code(bound.config_spec.default_config()))
    # A read alone needs no alias. A binding affects the generated calls on
    # both sides of it, leaving the snippet's qualified call alone.
    helper = "helion_triton_helpers.integer_full"
    generated = "_helion_integer_full" if shadow else helper
    calls = {
        ast.literal_eval(call.args[1]): ast.unparse(call.func)
        for call in ast.walk(module)
        if isinstance(call, ast.Call)
        and ast.unparse(call.func).endswith("integer_full")
    }
    assert calls == {-2: generated, 7: helper, 3: generated}


def test_standalone_host_helpers_execute_canonical_implementations() -> None:
    body = (
        "def block_size(k, split_k):\n"
        "    return helion.next_power_of_2(helion.cdiv(k, split_k))\n"
        "\ndef grid_size(begin, end, step):\n"
        "    return helion.runtime._grid_range_length(begin, end, step)\n"
    )
    source = (
        "from __future__ import annotations\nimport types\n"
        + dependency_free_runtime_source(
            TritonBackend().dependency_free_launcher_info, ast.parse(body)
        )
        + "\n"
        + body
    )
    namespace = {}
    exec(source, namespace)
    embedded = namespace["helion"]
    assert isinstance(embedded, types.SimpleNamespace)
    assert "cdiv" not in namespace  # Helpers cannot collide with kernel names.
    assert "next_power_of_2" not in namespace
    assert namespace["grid_size"](1, 12, 3) == len(range(1, 12, 3))
    for k in (-1, 0, 1, 3, 16, 64, 65):
        for split_k in (1, 2, 8):
            assert embedded.cdiv(k, split_k) == cdiv(k, split_k)
            assert embedded.next_power_of_2(k) == next_power_of_2(k)
            assert namespace["block_size"](k, split_k) == next_power_of_2(
                cdiv(k, split_k)
            )


def test_aot_variants_share_runtime_and_host_helpers() -> None:
    source = (
        "from helion.runtime import default_launcher as _default_launcher\n"
        "def kernel(n):\n"
        "    return helion.next_power_of_2(helion.cdiv(n, 3))\n"
    )
    with tempfile.TemporaryDirectory() as directory:
        path = generate_standalone_file(
            "kernel",
            [source, source],
            "",
            Path(directory),
            dispatch_keys=[_standalone_call_key((n,)) for n in (65, 130)],
        )
        closed = path.read_text()
    assert closed.count("def _make_helion_runtime(") == 1
    assert closed.count("def next_power_of_2(") == 1
    namespace = {}
    exec(closed, namespace)
    assert namespace["_kernel_c0"](65) == 32
    assert namespace["_kernel_c1"](65) == 32
    assert namespace["kernel"](65) == 32
    assert namespace["kernel"](130) == 64


def test_static_dispatch_preserves_literals_when_renaming_symbols() -> None:
    source = """
import types

class tl:
    constexpr = int

_BLOCK_SIZE_0 = tl.constexpr(32)

def _helion_example():
    return _BLOCK_SIZE_0, "_helion_example", "_BLOCK_SIZE_0", b"_helion_example"

region = types.SimpleNamespace(**{"_helion_example__region_0": _helion_example})

def example(tag):
    return region._helion_example__region_0(), tag

example._helion_cute_kernels = (_helion_example,)
"""
    tags = ("_helion_example", "_BLOCK_SIZE_0")
    with tempfile.TemporaryDirectory() as directory:
        path = generate_standalone_file(
            "example",
            [source, source.replace("constexpr(32)", "constexpr(64)")],
            "",
            Path(directory),
            dispatch_keys=[_standalone_call_key((tag,)) for tag in tags],
        )
        closed = path.read_text()
    namespace = {}
    exec(closed, namespace)
    for index, (tag, size) in enumerate(zip(tags, (32, 64), strict=True)):
        assert namespace["example"](tag) == (
            (size, "_helion_example", "_BLOCK_SIZE_0", b"_helion_example"),
            tag,
        )
        assert namespace[f"_example_c{index}"]._helion_cute_kernels == (
            namespace[f"_helion_example_c{index}"],
        )


def test_standalone_keeps_device_names_distinct(tmp_path: Path) -> None:
    source = """
def _helion_k():
    return "first"

def _helion_k_c0():
    return "second"

def k(x):
    return _helion_k(), _helion_k_c0()
"""
    path = generate_standalone_file("k", [source], "", tmp_path)
    namespace = {}
    exec(path.read_text(), namespace)
    assert namespace["k"](None) == ("first", "second")


def test_standalone_reserves_other_variants_imports(tmp_path: Path) -> None:
    first = """
def _helion_k():
    return 1

def k(x):
    _helion_k_c0 = 0
    return _helion_k() + _helion_k_c0
"""
    second = """
import math as _helion_k_c0_

def k(x):
    return _helion_k_c0_.sqrt(x)
"""
    path = generate_standalone_file(
        "k",
        [first, second],
        "",
        tmp_path,
        dispatch_keys=[_standalone_call_key((x,)) for x in (1, 4)],
    )
    namespace = {}
    exec(path.read_text(), namespace)
    assert namespace["k"](1) == 1
    assert namespace["k"](4) == 2


def test_standalone_refuses_shadowed_variant_entrypoint(tmp_path: Path) -> None:
    source = "def k(x): return x\ndef _k_c0(x): return 99\n"
    with pytest.raises(ValueError, match="collides.*_k_c0"):
        generate_standalone_file("k", [source], "", tmp_path)


def test_standalone_keeps_constexpr_reads_in_fstrings(tmp_path: Path) -> None:
    source = """
class tl:
    constexpr = int

_BLOCK_SIZE_0 = tl.constexpr(32)

def example(tag):
    return f"{tag}: {_BLOCK_SIZE_0}"
"""
    path = generate_standalone_file(
        "example",
        [source, source.replace("constexpr(32)", "constexpr(64)")],
        "",
        tmp_path,
        dispatch_keys=[_standalone_call_key((tag,)) for tag in ("size", "block")],
    )
    namespace = {}
    exec(path.read_text(), namespace)
    assert namespace["example"]("size") == "size: 32"
    assert namespace["example"]("block") == "block: 64"


def test_standalone_preserves_class_attribute_named_like_entrypoint(
    tmp_path: Path,
) -> None:
    source = (
        "class Label:\n    example = 7\n    hint: example\n"
        "    if example > 0:\n        value = example\n"
        "def example(x):\n    return Label.value\n"
    )
    path = generate_standalone_file("example", [source], "", tmp_path)
    namespace = {}
    exec(path.read_text(), namespace)
    assert namespace["example"](None) == 7
    assert namespace["Label"].__annotations__["hint"] == "example"
