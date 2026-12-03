from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import types

import pytest

from helion._compiler.output_code_utils import close_artifact_source
from helion._compiler.output_code_utils import dependency_free_runtime_source
from helion._compiler.triton.backend import TritonBackend
from helion._utils import cdiv
from helion._utils import next_power_of_2
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file

pytestmark = pytest.mark.cpu_only


def test_unused_source_import_is_removed() -> None:
    source = """
import original_kernel as _source_module
import torch

def kernel(x):
    return torch.empty_like(x)
"""
    closed = close_artifact_source(source)
    assert "original_kernel" not in closed
    assert "import torch" in closed
    assert close_artifact_source(closed) == closed


def test_shadowed_local_does_not_keep_source_import() -> None:
    source = """
import original_kernel as value

def kernel(value):
    def inner():
        return value
    return inner()
"""
    closed = close_artifact_source(source)
    assert "original_kernel" not in closed
    namespace = {}
    exec(closed, namespace)
    assert namespace["kernel"](7) == 7


@pytest.mark.parametrize(
    "body",
    [
        "def kernel(x):\n    return x * source.factor",
        "def kernel(x):\n    return source.helper(x)",
        "def kernel(x):\n    def inner():\n        return source.factor\n    return inner()",
        "@source.decorate\ndef kernel(x):\n    return x",
        "def kernel(x=source.default):\n    return x",
        "def kernel(*, x=source.default):\n    return x",
        "class Wrapper(source.Base):\n    pass",
        "class Wrapper:\n    value = source.factor",
        "class Wrapper:\n    value = source.factor\n    source = None",
        "class Wrapper:\n    source: object\n    value = source.factor",
        "def kernel(x):\n    return [v for v in source.values]",
        "def kernel(x: source.Tensor):\n    return x",
        'def kernel(x: "source.Tensor"):\n    return x',
        "def kernel(x) -> source.Tensor:\n    return x",
        "value: source.Tensor = None",
    ],
)
def test_live_external_binding_is_rejected(body: str) -> None:
    with pytest.raises(ValueError, match="external module"):
        close_artifact_source(
            "from __future__ import annotations\n"
            "import original_kernel as source\n" + body
        )


def test_live_from_import_is_rejected() -> None:
    with pytest.raises(ValueError, match="external module"):
        close_artifact_source(
            "from original_kernel import factor as scale\n"
            "def kernel(x):\n    return x * scale\n"
        )


def test_only_unused_aliases_are_dropped() -> None:
    closed = close_artifact_source(
        "import original_kernel as source, torch\n"
        "def kernel(x):\n    return torch.empty_like(x)\n"
    )
    assert "original_kernel" not in closed
    assert "import torch" in closed


def test_function_local_annotation_is_not_a_dependency() -> None:
    source = (
        "from __future__ import annotations\n"
        "import original_kernel as source\n"
        "def kernel(x):\n    scratch: source.Type\n    return x\n"
    )
    closed = close_artifact_source(source)
    assert "import original_kernel" not in closed
    namespace = {}
    exec(closed, namespace)
    assert namespace["kernel"](7) == 7


@pytest.mark.parametrize(
    "source",
    [
        "from original_kernel import *",
        "from . import original_kernel",
        "def kernel(x):\n    import original_kernel\n    return x",
        "def unused_helper():\n    import original_kernel\n    return 1",
    ],
)
def test_unrelocatable_imports_are_rejected(source: str) -> None:
    with pytest.raises(ValueError, match="imports|external module"):
        close_artifact_source(source)


@pytest.mark.parametrize(
    "source",
    [
        'def kernel():\n    return __import__("original_kernel")',
        'def kernel():\n    loader = __import__\n    return loader("original_kernel")',
        "from torch import __builtins__ as namespace\n",
        'import importlib as loader\ndef kernel():\n    return loader.import_module("original_kernel")',
        'from importlib import import_module as loader\ndef kernel():\n    return loader("original_kernel")',
        'def kernel():\n    return globals()["original_kernel"]',
        'def kernel():\n    return locals()["original_kernel"]',
        'def kernel():\n    return vars()["original_kernel"]',
        'def kernel():\n    return eval("original_kernel.factor")',
    ],
)
def test_dynamic_namespace_access_is_rejected(source: str) -> None:
    with pytest.raises(ValueError, match="dynamic Python namespace"):
        close_artifact_source(source)


def test_unbound_global_is_rejected() -> None:
    with pytest.raises(ValueError, match="unbound global names: factor"):
        close_artifact_source("def kernel(x):\n    return x * factor\n")
    with pytest.raises(ValueError, match="unbound global names: factor"):
        close_artifact_source("class Wrapper:\n    value = factor\n    factor = 1\n")


@pytest.mark.parametrize(
    "body",
    [
        "import torch as t\ndef kernel(x):\n    return t.ops.aten.clone(x)",
        "from torch import ops as registry\ndef kernel(x):\n    return registry.ns.op(x)",
        "from torch._ops import ops",
        'import torch\ndef kernel(x):\n    return getattr(torch, "ops").ns.op(x)',
        "import torch\nt = torch\ndef kernel(x):\n    return t.ops.ns.op(x)",
    ],
)
def test_process_local_torch_operator_registry_is_rejected(body: str) -> None:
    with pytest.raises(ValueError, match="Torch operator registry"):
        close_artifact_source(body)


def test_native_runtime_shim_remains_closed() -> None:
    source = (
        "from __future__ import annotations\nimport types\n"
        + dependency_free_runtime_source(
            TritonBackend().dependency_free_launcher_info, ast.parse("")
        )
        + "\ndef kernel(x):\n    return _default_launcher\n"
    )
    closed = close_artifact_source(source)
    assert "importlib.import_module('cuda.bindings.driver')" in closed
    assert "def default_launcher" in closed
    assert "def get_num_sm" in closed
    assert "def set_triton_allocator" in closed
    compile(closed, "<artifact>", "exec")
    assert close_artifact_source(closed) == closed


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
    module = PyCodeCache.load(close_artifact_source(source))
    assert isinstance(module.helion_triton_helpers, types.ModuleType)
    # Computing the key traverses the actual JIT dependencies without a GPU.
    assert isinstance(module.helper_kernel.cache_key, str)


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
    exec(close_artifact_source(source), namespace)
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
        closed = close_artifact_source(path.read_text())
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
        closed = close_artifact_source(path.read_text())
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


@pytest.mark.parametrize(
    "expression",
    [
        "helion.unknown(x)",
        "helion.runtime.unknown(x)",
        "getattr(helion, 'unknown')(x)",
        "getattr(helion.runtime, 'unknown')(x)",
        "helion",
        "helion.runtime",
    ],
)
def test_unsupported_helion_namespace_is_rejected(expression: str) -> None:
    source = (
        "import types\n"
        + dependency_free_runtime_source(
            TritonBackend().dependency_free_launcher_info, ast.parse("")
        )
        + f"\ndef kernel(x):\n    return {expression}\n"
    )
    with pytest.raises(ValueError, match="unsupported Helion namespace"):
        close_artifact_source(source)


def test_modified_runtime_shim_does_not_get_runtime_exemption() -> None:
    source = "import types\n" + dependency_free_runtime_source(
        TritonBackend().dependency_free_launcher_info, ast.parse("")
    )
    tree = ast.parse(source)
    runtime = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    runtime.body.insert(1, ast.parse("import original_kernel").body[0])
    with pytest.raises(ValueError, match="external module|dynamic Python namespace"):
        close_artifact_source(ast.unparse(tree))
