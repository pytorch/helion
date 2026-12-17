from __future__ import annotations

import ast

import pytest

from helion._compiler.output_code_utils import dependency_free_runtime_source
from helion._compiler.triton.backend import TritonBackend
from helion.experimental._artifact_source import close_artifact_source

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


def test_inlined_helpers_have_separate_globals() -> None:
    source = (
        "from __future__ import annotations\nimport types\n"
        + TritonBackend().embedded_helper_source("helion_triton_helpers.integer_full")
        + "\n"
    )
    closed = close_artifact_source(source)
    assert "def integer_full(" in closed
    assert close_artifact_source(closed) == closed
    shadowed = source.replace(
        "import types", "import types\nfrom original_kernel import vars", 1
    )
    with pytest.raises(ValueError, match="external module 'original_kernel'"):
        close_artifact_source(shadowed)
    with pytest.raises(ValueError, match="unbound global names: _promote_to_32_bits"):
        close_artifact_source(
            source + "def kernel(x):\n    return _promote_to_32_bits(x)"
        )
    altered = source.replace("vars(helion_triton_helpers)", "vars(other_module)")
    with pytest.raises(ValueError, match="unbound global names: .*other_module"):
        close_artifact_source(altered)

    # Only the compiler's exact initializer and private invocation are exempt.
    edited = source.replace(
        "    import torch\n", "    import torch\n    leaked = original_kernel\n", 1
    )
    with pytest.raises(ValueError, match="unbound global names: .*original_kernel"):
        close_artifact_source(edited)
    direct = source.replace(
        "types.FunctionType(_define_helion_triton_helpers.__code__, "
        "vars(helion_triton_helpers))()",
        "_define_helion_triton_helpers()",
    )
    with pytest.raises(ValueError, match="unbound global names: .*_promote_to_32_bits"):
        close_artifact_source(direct)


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
