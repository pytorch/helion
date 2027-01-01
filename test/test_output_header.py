from __future__ import annotations

import ast
import sys
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.state import cute_env_state
from helion._compiler.output_header import get_needed_import_lines
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


_MODULES = [
    # A parameter, and a variable that the function assigns.
    ("def f(math):\n    return math + torch.ones(1)\n", ["import torch"]),
    ("def f(x):\n    math = x\n    return math\n", []),
    # Bound in one function and read from the module in another.
    (
        "def f(math):\n    return math\n\ndef g(x):\n    return math.sqrt(x)\n",
        ["import math"],
    ),
    # A function inside reads the variable of the function around it.
    ("def f(math):\n    def g():\n        return math\n    return g\n", []),
    # A method binds for itself, as any function does.
    ("class C:\n    def m(self, math):\n        return math\n", []),
    # A loop's variable is the function's.
    ("def f(x):\n    for math in x:\n        y = math\n    return y\n", []),
    # A comprehension inside reads the function's variable, in its target too.
    ("def f(math, out):\n    return [None for out[math.pi] in math]\n", []),
    # Declared global, the name is the module's: in the function, in a
    # function inside it, in a class body inside it.
    (
        "def f(x):\n    global math\n    math = x\n    return math\n",
        ["import math"],
    ),
    (
        (
            "def f(math):\n    def g():\n        global math\n"
            "        return math.pi\n    return g\n"
        ),
        ["import math"],
    ),
    (
        (
            "def f(math):\n    class C:\n        global math\n"
            "        value = math.pi\n    return C\n"
        ),
        ["import math"],
    ),
    # An annotation is read outside the function it annotates, and is
    # counted as it was where the module keeps annotations as strings.
    ("def f(math: math.Foo):\n    return math\n", ["import math"]),
    (
        (
            "from __future__ import annotations\n\n"
            "def f(math) -> math.Foo:\n    return math\n"
        ),
        ["import math"],
    ),
    # The annotation of a function inside is the module's read too: the
    # module postpones it, and whoever evaluates it asks the module.
    (
        (
            "from __future__ import annotations\n\n"
            "def outer(torch):\n    def inner(x: torch.Tensor) -> torch.Tensor:\n"
            "        y: torch.Tensor = x\n        return y\n    return inner\n"
        ),
        ["import torch"],
    ),
    # A function inside binds for itself alone.
    (
        ("def f(x):\n    def g(math):\n        return math\n    return math.sqrt(x)\n"),
        ["import math"],
    ),
    # A default is read where the function is defined, and the parameter of
    # a lambda in a default is not the function's.
    ("def f(x, math=math.pi):\n    return math\n", ["import math"]),
    ("def f(cb=lambda math: math):\n    return math.pi\n", ["import math"]),
    # Read in the target of a comprehension of another function.
    (
        (
            "def f(math):\n    return math\n\n"
            "def g(xs, out):\n    return [None for out[math.pi] in xs]\n"
        ),
        ["import math"],
    ),
    # A class body's reads count as the module's: of a name that it binds
    # (before or behind the read), and in a method that reads the variable of
    # the function around the class.
    (
        "def f(math):\n    class C:\n        math = math\n    return C\n",
        ["import math"],
    ),
    (
        (
            "def f(math):\n    class C:\n        value = math.pi\n"
            "        import math\n    return C\n"
        ),
        ["import math"],
    ),
    (
        (
            "def f(math):\n    class C:\n        def m(self):\n"
            "            return math\n    return C\n"
        ),
        ["import math"],
    ),
    # The target of a comprehension is private to it. Its first iterable
    # and a read after the comprehension still use the outer name.
    ("def f(x):\n    return [math for math in x]\n", []),
    ("def f(x):\n    return [math for math in math.items()]\n", ["import math"]),
    ("def f(x):\n    return [math for math in x], math.pi\n", ["import math"]),
    # The lambda argument and the import are not followed here.
    ("def f(x):\n    return (lambda math: math)(x)\n", ["import math"]),
    (
        "def f(x):\n    import math\n    return math.sqrt(x), [y for y in x]\n",
        ["import math"],
    ),
    # No function binds the name: read anywhere, it is the module's.
    ("def f(x):\n    return math.sqrt(x)\n", ["import math"]),
]
if sys.version_info >= (3, 12):
    # A type parameter's bound is read outside the function or class.
    _MODULES += [
        ("def f[T: torch.Tensor](torch):\n    return torch\n", ["import torch"]),
        (
            "class C[T: math.Foo]:\n    def m(self, math):\n        return math\n",
            ["import math"],
        ),
    ]


@pytest.mark.parametrize(("source", "expected"), _MODULES)
def test_import_discovery_leaves_out_a_name_its_function_binds(
    source: str, expected: list[str]
) -> None:
    assert get_needed_import_lines(ast.parse(source)) == expected


@skipUnlessBackends(["cute"])
@skipIfRefEager("renders compiled code, which ref mode does not build")
def test_a_parameter_named_like_a_library_helper_imports_no_helper(
    tmp_path: Path,
) -> None:
    """A kernel may name a tensor like a helper that the backend's code
    imports under that name.  The host function then reads its own parameter,
    so the module imports the helper only where the device function calls it:
    here in the store of eight lanes.  That import is none the standalone AOT
    export accepts, so it takes the other module alone."""

    def add_one(_cute_store_u32_vec: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(_cute_store_u32_vec)
        for tile in hl.tile(_cute_store_u32_vec.size(0)):
            out[tile] = _cute_store_u32_vec[tile] + 1.0
        return out

    kernel = helion.kernel(
        add_one, backend="cute", static_shapes=True, autotune_effort="none"
    )
    helper = "import store_u32_vec as _cute_store_u32_vec"
    with cpu_target():
        bound = cpu_bind(kernel, (torch.empty(1 << 14),))
        single = bound.config_spec.autotune_reference_config()
        elements = bound.to_code(single)
        with_a_caller = bound.to_code(single, emit_repro_caller=True)
        packets = bound.to_code(
            helion.Config(block_sizes=[1024], num_threads=[128], cute_vector_widths=[8])
        )
    assert helper not in elements
    assert "_cute_store_u32_vec(" not in elements
    # The repro caller is one more function of the module, without arguments.
    assert "def call():" in with_a_caller
    assert helper not in with_a_caller
    assert helper in packets
    assert "    _cute_store_u32_vec(" in packets
    exported = generate_standalone_file("add_one", [elements], "", tmp_path)
    assert "def _add_one_c0(_cute_store_u32_vec" in exported.read_text()
    with pytest.raises(ValueError, match="unsupported Helion import"):
        generate_standalone_file("add_one", [packets], "", tmp_path)


@skipUnlessBackends(["cute"])
@skipIfRefEager("renders compiled code, which ref mode does not build")
def test_a_fissioned_kernel_takes_a_parameter_named_like_a_helper() -> None:
    """The module of a kernel that region fission splits gets its imports
    while it holds statements without a source location."""

    def pair(_cute_store_u32_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, columns = _cute_store_u32_vec.shape
        middle = torch.empty_like(_cute_store_u32_vec)
        out = torch.empty_like(_cute_store_u32_vec)
        for row in hl.tile(rows):
            for column in hl.tile(columns):
                middle[row, column] = _cute_store_u32_vec[row, column] + 1
            for column in hl.tile(columns):
                out[row, column] = middle[row, column] * 2
        return out, middle

    kernel = helion.kernel(
        pair,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_region_fission=True,
        cute_full_slice_matmul_tiling=False,
    )
    with cpu_target():
        bound = cpu_bind(kernel, (torch.empty(13, 37),))
        assert cute_env_state(bound.env).fission_plan is not None
        code = bound.to_code(bound.config_spec.default_config())
    assert "def pair(_cute_store_u32_vec" in code
    assert "import store_u32_vec" not in code
