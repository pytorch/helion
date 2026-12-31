"""The Triton backend's ``fast_math`` on CPU renders: the operations
``exc.FastMathUnused`` names are those whose code the setting changes, and
Inductor's process-wide ``use_fast_math`` changes nothing.  The warning's
tests that run kernels are in ``test_fast_math_warning.py``."""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.util
import io
import sys
from types import FunctionType
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._inductor import config as inductor_config
import torch.nn.functional as F

import helion
from helion._compiler.output_code_utils import global_name_accesses
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]


def _rsqrt(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.rsqrt(x[tile])
    return out


def _mixed_fast_and_exact(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = x[tile]
        out[tile] = torch.rsqrt(value) + torch.exp(value)
    return out


def _raw_local_rsqrt(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.inline_triton(
            "fast_expf = {value}\nfast_expf",
            args={"value": x[tile]},
            output_like=x[tile],
        )
        out[tile] = torch.rsqrt(value)
    return out


def _combine_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.exp(a) + torch.exp(b))


def _combine_prim_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.ops.prims.exp.default(a) + torch.ops.prims.exp.default(b))


def _reduce_prim_exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for t in hl.tile(x.size(0)):
        out[t] = hl.reduce(_combine_prim_exp, x[t, :], dim=1, other=-float("inf"))
    return out


def _reduce_exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for t in hl.tile(x.size(0)):
        out[t] = hl.reduce(_combine_exp, x[t, :], dim=1, other=-float("inf"))
    return out


def _sin(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.sin(x[tile])
    return out


def _inline_exp2(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = x[tile]
        out[tile] = hl.inline_triton(
            "tl.extra.libdevice.exp2({0})", args=[value], output_like=value
        )
    return out


def _erf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.erf(x[tile])
    return out


def _reciprocal(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.reciprocal(x[tile])
    return out


def _gelu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = F.gelu(x[tile])
    return out


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = F.gelu(x[tile], approximate="tanh")
    return out


def _divide(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] / (x[tile] + 3.0)
    return out


def _exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.exp(x[tile])
    return out


def fast_expf(x: torch.Tensor) -> torch.Tensor:
    """A kernel named like the libdevice function its fast_math exp calls,
    whose wrapper takes ``_helion_fast_expf_``, and a raw snippet after the
    exp that uses that name."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = torch.exp(x[tile])
        out[tile] = hl.inline_triton(
            "_helion_fast_expf_ = {value}\n_helion_fast_expf_",
            args={"value": value},
            output_like=value,
        )
    return out


def _maximum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.maximum(x[tile], x[tile] * 0.5)
    return out


def _combine_maximum(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.maximum(left, right)


def _reduce_maximum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.reduce(_combine_maximum, x[tile, :], dim=1)
    return out


def _render(
    fn: Callable[[torch.Tensor], torch.Tensor], dtype: torch.dtype, *, fast_math: bool
) -> tuple[str, str]:
    """The Triton code of ``fn`` at its default config, and what binding it
    wrote to stderr."""
    kernel = helion.kernel(
        fn, backend="triton", static_shapes=True, fast_math=fast_math
    )
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        bound = kernel._bind_isolated((torch.empty([64, 128], dtype=dtype),))
        code = bound.to_code(bound.config_spec.default_config())
    return code, buffer.getvalue()


@skipIfRefEager("checks the generated launcher")
def test_libdevice_launch_option(cpu_codegen: None) -> None:
    option = "enable_reflect_ftz"
    with patch(
        "helion._compat._supported_launch_options", return_value=frozenset({option})
    ):
        code, _ = _render(_rsqrt, torch.float32, fast_math=False)
        if "libdevice.rsqrt" in code:
            assert code.count("enable_reflect_ftz=False") == 1
        code, _ = _render(_mixed_fast_and_exact, torch.float32, fast_math=True)
        assert "fast_expf" in code
        assert option not in code
        code, _ = _render(_raw_local_rsqrt, torch.float32, fast_math=True)
        assert "enable_reflect_ftz=False" in code
        for fn in (_reduce_exp, _reduce_prim_exp):
            code, _ = _render(fn, torch.float32, fast_math=True)
            assert "fast_expf" in code
            assert option not in code
        for fn in (_inline_exp2, _sin):
            code, _ = _render(fn, torch.float32, fast_math=False)
            assert code.count("enable_reflect_ftz=False") == 1
        code, _ = _render(_reciprocal, torch.float32, fast_math=False)
        assert option not in code

    with patch("helion._compat._supported_launch_options", return_value=frozenset()):
        code, _ = _render(_rsqrt, torch.float32, fast_math=False)
        assert option not in code


@pytest.mark.parametrize(
    ("fn", "dtype", "name"),
    [
        # Lowered the same with or without fast_math: rsqrt and erf through
        # Inductor's (``tl.rsqrt`` / ``libdevice.rsqrt``, ``libdevice.erf``),
        # a reciprocal as ``1 / x``, gelu through libdevice's erf or tanh,
        # and a float64 division keeps its ``/``.
        (_rsqrt, torch.float32, None),
        (_erf, torch.bfloat16, None),
        (_reciprocal, torch.float32, None),
        (_gelu, torch.float32, None),
        (_gelu_tanh, torch.float32, None),
        (_divide, torch.float64, None),
        # Approximated under fast_math: fast_dividef and fast_expf.
        (_divide, torch.float32, "fp32 division"),
        (_exp, torch.float32, "exp"),
    ],
)
@skipIfRefEager("Warning emitted in compile mode only")
def test_warning_names_what_fast_math_changes(
    cpu_codegen: None,
    fn: Callable[[torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
    name: str | None,
) -> None:
    exact, text = _render(fn, dtype, fast_math=False)
    fast, _ = _render(fn, dtype, fast_math=True)
    if name is None:
        assert fast == exact
        assert "FastMathUnused" not in text
    else:
        assert fast != exact
        assert f"WARNING[FastMathUnused]: This kernel computes {name}," in text


@pytest.mark.parametrize(
    ("fn", "dtype"),
    [
        (_maximum, torch.float32),
        (_exp, torch.float32),
        (_reduce_maximum, torch.bfloat16),
    ],
)
@skipIfRefEager("renders generated code")
def test_inductor_fast_math_leaves_kernels_without_fast_math_alone(
    cpu_codegen: None,
    fn: Callable[[torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
) -> None:
    """TORCHINDUCTOR_USE_FAST_MATH=1 turns Inductor's use_fast_math on for
    the process; a kernel without fast_math renders as without it:
    torch.maximum keeps its NaN propagation, torch.exp libdevice's, and a
    bf16 hl.reduce of torch.maximum the strict extremum of its combine
    function together with the casts that return each slot in its dtype
    (``match_bfloat16_combine_slots``), which run after the lowering."""
    with inductor_config.patch(use_fast_math=False):
        exact, _ = _render(fn, dtype, fast_math=False)
    with inductor_config.patch(use_fast_math=True):
        under_inductor, _ = _render(fn, dtype, fast_math=False)
    assert under_inductor == exact


@pytest.mark.parametrize("fn", [_exp, fast_expf])
@skipIfRefEager("interprets generated code")
def test_fast_math_exp_source_runs_in_the_triton_interpreter(
    cpu_codegen: None,
    fn: Callable[[torch.Tensor], torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module rendered for the GPU also runs under Triton's interpreter,
    whose libdevice functions are stubs that return None: its fast_expf
    wrapper takes Inductor's tl_math.exp there.  A kernel named fast_expf
    calls the wrapper under another name."""
    code, _ = _render(fn, torch.float32, fast_math=True)
    assert "from triton.language.extra.libdevice import fast_expf as " in code
    x = torch.linspace(-4.0, 4.0, 64 * 128).view(64, 128)
    out = interpret_triton_selection(code, (x,), tmp_path / "kernel.py", monkeypatch)
    torch.testing.assert_close(out, torch.exp(x))


def _exp_of_kernel_named_like_the_wrappers_import(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.triton_kernel(
            "@triton.jit\ndef _helion_libdevice_fast_expf(value):\n    return value",
            args=(x[tile],),
            output_like=x[tile],
        )
        out[tile] = torch.exp(value)
    return out


def _exp_of_kernel_named_like_the_wrapper(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.triton_kernel(
            "@triton.jit\ndef fast_expf(value):\n    return value",
            args=(x[tile],),
            output_like=x[tile],
        )
        out[tile] = torch.exp(value)
    return out


def _exp_of_raw_local_named_like_the_check(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.inline_triton(
            "_helion_hasattr = {value}\n_helion_hasattr",
            args={"value": x[tile]},
            output_like=x[tile],
        )
        out[tile] = torch.exp(value)
    return out


def _exp_of_raw_local_named_fast_expf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.inline_triton(
            "fast_expf = {value}\nfast_expf",
            args={"value": x[tile]},
            output_like=x[tile],
        )
        out[tile] = torch.exp(value)
    return out


def _exp_into_raw_local_named_like_the_import(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = torch.exp(x[tile])
        out[tile] = hl.inline_triton(
            "_helion_libdevice_fast_expf = {value}\n_helion_libdevice_fast_expf",
            args={"value": value},
            output_like=value,
        )
    return out


def _exp_into_kernel_defining_fast_expf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = torch.exp(x[tile])
        out[tile] = hl.triton_kernel(
            "@triton.jit\ndef _identity(value):\n    return fast_expf(value)\n"
            "@triton.jit\ndef fast_expf(value):\n    return value",
            args=(value,),
            output_like=value,
        )
    return out


def fast_dividef(x: torch.Tensor) -> torch.Tensor:
    """A kernel named like the libdevice function its fast_math sigmoid
    calls, which takes it under another name, and an ``hl.triton_kernel``
    named like that."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = hl.triton_kernel(
            "@triton.jit\ndef _helion_libdevice_fast_dividef(value):\n    return value",
            args=(x[tile],),
            output_like=x[tile],
        )
        out[tile] = torch.sigmoid(value)
    return out


@pytest.mark.parametrize(
    ("fn", "interpret"),
    [
        (_exp_of_kernel_named_like_the_wrappers_import, True),
        (_exp_of_kernel_named_like_the_wrapper, True),
        (_exp_of_raw_local_named_like_the_check, True),
        (_exp_of_raw_local_named_fast_expf, True),
        (_exp_into_raw_local_named_like_the_import, True),
        (_exp_into_kernel_defining_fast_expf, True),
        # Not interpreted: the fast sigmoid calls libdevice's functions,
        # which are stubs under Triton's interpreter.
        (fast_dividef, False),
    ],
)
@skipIfRefEager("renders generated code")
def test_fast_math_libdevice_names_keep_clear_of_inline_triton(
    cpu_codegen: None,
    fn: Callable[[torch.Tensor], torch.Tensor],
    interpret: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The module names that a fast_math exp, sigmoid or division adds (the
    exp's wrapper, its libdevice import, the attribute check it calls, the
    libdevice aliases) are reserved against the names of the kernel's
    ``hl.triton_kernel`` sources and ``hl.inline_triton`` snippets: each
    libdevice alias is libdevice's function in the module, which no user
    definition replaces, and the interpreted module computes the exp of the
    user's identity function (an exp of 0 is 1, not the user's 0)."""
    from triton import JITFunction
    from triton.language.extra import libdevice

    code, _ = _render(fn, torch.float32, fast_math=True)
    path = tmp_path / "kernel.py"
    if interpret:
        x = torch.linspace(-4.0, 4.0, 64 * 128).view(64, 128)
        out = interpret_triton_selection(code, (x,), path, monkeypatch)
        torch.testing.assert_close(out, torch.exp(x))
    # The module's names, from a load of its own: the interpreter's helper
    # keeps the module it runs to itself.
    path.write_text(code)
    spec = importlib.util.spec_from_file_location("fast_math_render_fixture", path)
    assert spec is not None and spec.loader is not None
    monkeypatch.setitem(sys.modules, spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(sys.modules[spec.name])
    module = vars(sys.modules[spec.name])
    body = ast.parse(code).body
    aliases = [
        (alias.name, alias.asname)
        for node in body
        if isinstance(node, ast.ImportFrom)
        and node.module == "triton.language.extra.libdevice"
        for alias in node.names
        if alias.asname not in (None, alias.name)
    ]
    assert aliases, code
    for name, bound in aliases:
        assert module[bound] is getattr(libdevice, name), (bound, code)
    # No module-level name is bound twice, but the header's import of
    # libdevice's fast_expf that the exp's wrapper replaces.
    bound_names = [node.name for node in body if isinstance(node, ast.FunctionDef)]
    bound_names += [
        alias.asname or alias.name
        for node in body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    twice = {name for name in bound_names if bound_names.count(name) > 1}
    assert twice <= {"fast_expf"}, (twice, code)
    # Every global that a function reads is defined, also in the wrapper's
    # branch that the interpreter does not take.
    # Each inline entry carries its own globals, including its nested
    # helpers. Check the names Python actually loads in each function.
    scopes = [module]
    checked: set[int] = set()
    while scopes:
        scope = scopes.pop()
        if id(scope) in checked:
            continue
        checked.add(id(scope))
        for value in scope.values():
            fn = value.fn if isinstance(value, JITFunction) else value
            if not isinstance(fn, FunctionType) or fn.__code__.co_filename != str(path):
                continue
            scopes.append(fn.__globals__)
            reads = {name for name, _ in global_name_accesses(fn.__code__)}
            undefined = reads - fn.__globals__.keys() - vars(builtins).keys()
            assert not undefined, (fn.__name__, undefined, code)
