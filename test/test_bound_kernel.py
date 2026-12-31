"""Tests for :meth:`helion.runtime.kernel.BoundKernel.to_code` with
:class:`helion.OutputCodeOptions` -- i.e. emitting dependency-free ("standalone")
output code that runs with no ``helion`` runtime dependency (``torch`` + the
backend DSL only, or ``jax`` alone for ``jax_fn=True``)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend import Backend
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfCute
from helion._testing import skipIfRefEager
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessPallas
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.standalone import run_add_without_helion
from helion._testing.standalone import run_without_helion
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
import helion.language as hl
from helion.runtime.settings import _get_backend

_FREE = helion.OutputCodeOptions(allow_helion_deps=False)
_JAX = helion.OutputCodeOptions(allow_helion_deps=False, jax_fn=True)


@helion.kernel(config=helion.Config(block_sizes=[32, 32]))
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = torch.broadcast_tensors(x, y)
    out = torch.empty(
        x.shape,
        dtype=torch.promote_types(x.dtype, y.dtype),
        device=x.device,
    )
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[64, 64], pid_type="persistent_blocked")
)
def add_persistent(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Persistent grid -> the launch computes its grid from ``get_num_sm``."""
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(config=helion.Config(block_sizes=[64, 64], indexing="tensor_descriptor"))
def add_tma(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """TMA (tensor-descriptor) indexing -> the launch calls
    ``set_triton_allocator`` for the device-side descriptor allocator."""
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(config=helion.Config(block_sizes=[32, 32]), static_shapes=False)
def add_dynamic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """static_shapes=False -> the standalone must run at any shape: the emitted
    host wrapper derives the grid + output shape from the runtime input rather than
    baking the sample shape."""
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[64, 64], pid_type="persistent_blocked")
)
def get_num_sm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A kernel deliberately named like a launcher helper. The launcher helpers
    live in the private ``_make_helion_runtime`` scope, so this name cannot
    collide with them (the persistent grid still calls the shim's get_num_sm)."""
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(config=helion.Config(block_sizes=[32]), static_shapes=False)
def first_chunk(x: torch.Tensor) -> torch.Tensor:
    """Host code that calls functions of ``helion`` on a size of the call. An
    export keeps the calls as written."""
    n = helion.next_power_of_2(helion.cdiv(x.size(0), 3))
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile in hl.tile(n):
        out[tile] = x[tile]
    return out


def _write(tmp: str, code: str) -> str:
    path = Path(tmp) / "generated.py"
    path.write_text(code)
    return str(path)


@helion.kernel(config=helion.Config(block_sizes=[32]), static_shapes=True)
def row_max_plus_integer_fill(x: torch.Tensor) -> torch.Tensor:
    """A row maximum and an integer fill: in a Triton kernel each calls a
    device helper of ``helion.runtime.triton.helpers``."""
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        steps = torch.full([tile], 3, dtype=torch.int32)
        out[tile] = torch.amax(x[tile, :], dim=1) + steps
    return out


@pytest.mark.cpu_only
@skipIfRefEagerMark("binds a kernel, which ref mode does not")
@onlyBackends(["triton"])
def test_inlined_device_helpers_run_in_the_interpreter(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a GPU.  Triton's CPU interpreter runs a function with its
    module's names and no enclosing function's: the kernel finds the helpers'
    module, and ``max_propagate_nan`` the two functions of that module it
    calls."""
    x = torch.randn([64, 16])
    x[5, 3] = float("nan")
    bound = bind_on_cpu("triton", row_max_plus_integer_fill.fn, (x,))
    code = bound.to_code(bound.config_spec.default_config(), options=_FREE)
    assert "helion_triton_helpers.max_propagate_nan(" in code
    assert "import helion" not in code and "from helion" not in code
    out = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, torch.amax(x, dim=1) + 3, equal_nan=True)


def _import_code(code: str, name: str, tmp: str) -> Any:
    """Import generated standalone source as a module (registered in
    ``sys.modules`` before ``exec_module`` so any inlined ``@dataclass`` can
    resolve ``cls.__module__``)."""
    import importlib.util

    path = _write(tmp, code)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def metal_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


# An export that a backend has for no config is refused before any code is
# generated (``Backend.check_export``): code generation may specialize sizes on
# the bound kernel, and a call that failed afterwards would leave them to the
# configs generated next.  Both classes bind CPU tensors and generate nothing.
@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("to_code is asked for generated code; not meaningful in ref-eager")
class TestExportRefusedBeforeCodeGeneration(TestCase):
    def test_backend_without_export_paths(self) -> None:
        """The stand-in is the bound kernel's own backend with the base
        class's export hooks: a backend with neither a dependency-free
        launcher nor a JAX launch path.  Each export is refused with the
        base class's error and ``generate_ast`` is not reached."""
        kernel = helion.kernel(add.fn, config=helion.Config(block_sizes=[32, 32]))
        x = torch.zeros([64, 64], dtype=torch.bfloat16)
        with cpu_render_target():
            bound = kernel.bind((x, x))
            backend = type(bound.env.backend)
            with (
                patch.object(backend, "check_export", Backend.check_export),
                patch.object(
                    backend,
                    "dependency_free_launcher_info",
                    Backend.dependency_free_launcher_info,
                ),
                patch("helion.runtime.kernel.generate_ast") as generate_ast,
            ):
                for options, refusal in (
                    (_FREE, r"does not support to_code\(allow_helion_deps=False\)"),
                    (_JAX, r"does not support to_code\(jax_fn=True\)"),
                    (
                        helion.OutputCodeOptions(jax_fn=True),
                        r"does not support to_code\(jax_fn=True\)",
                    ),
                ):
                    with self.assertRaisesRegex(NotImplementedError, refusal):
                        bound.to_code(options=options)
                # (options that ask for no export refuse nothing)
                bound.env.backend.check_export(bound, helion.OutputCodeOptions())
            generate_ast.assert_not_called()


@pytest.mark.cpu_only
@onlyBackends(["metal"])
class TestExportRefusedBeforeCodeGenerationMetal(TestCase):
    def test_metal_has_neither_export(self) -> None:
        """Metal has no dependency-free launcher and no JAX launch path."""
        x = torch.zeros([64, 64])
        bound = metal_add.bind((x, x))
        config = bound.config_spec.default_config()
        with patch("helion.runtime.kernel.generate_ast") as generate_ast:
            for options, refusal in (
                (_FREE, r"'metal' backend does not support to_code\(allow_helion"),
                (_JAX, r"'metal' backend does not support to_code\(jax_fn=True\)"),
            ):
                with self.assertRaisesRegex(NotImplementedError, refusal):
                    bound.to_code(config, options=options)
        generate_ast.assert_not_called()


@helion.kernel(backend="triton", static_shapes=True)
def _prefetch_code_add(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    hl.prefetch_code()
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


@pytest.mark.cpu_only
@onlyBackends(["triton"])
@skipIfRefEager("generates code")
class TestExportRefusedForCodePrefetch(TestCase):
    def test_kernel_with_a_code_prefetch_has_no_helion_free_export(self) -> None:
        """``hl.prefetch_code()``'s call compiles under a compiler hook that
        the import of its module installs. The helion-free export drops the
        import, and left a module that calls an unbound name: refused, for
        every config, before any code is generated."""
        with cpu_render_target():
            bound = _prefetch_code_add.bind((torch.zeros(256),))
            config = helion.Config(block_sizes=[64])
            with (
                patch("helion.runtime.kernel.generate_ast") as generate_ast,
                self.assertRaisesRegex(
                    NotImplementedError, r"calls hl.prefetch_code\(\), which compiles"
                ),
            ):
                bound.to_code(config, options=_FREE)
            generate_ast.assert_not_called()
            self.assertIn("helion_prefetch_code.prefetch_code(", bound.to_code(config))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("to_code compiles real kernels; not meaningful in ref-eager")
class TestToCode(TestCase):
    def test_default_still_has_helion_deps(self) -> None:
        x = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        # options=None (default) keeps the original to_code behavior, which still
        # depends on helion at runtime (here: the launcher import).
        code = add.bind((x, y)).to_code()
        launcher = (
            "default_cute_launcher" if _get_backend() == "cute" else "default_launcher"
        )
        self.assertIn(f"from helion.runtime import {launcher}", code)

    def test_to_triton_code_alias_unchanged(self) -> None:
        x = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        bound = add.bind((x, y))
        # Back-compat: to_triton_code is an alias for to_code's default behavior.
        self.assertEqual(bound.to_triton_code(), bound.to_code())


# Helion-free output needs a dependency-free launcher; CuTe's launcher and the
# device helpers its kernels import still live in helion
# (CuteBackend inherits Backend.dependency_free_launcher_info, which raises
# NotImplementedError).
@onlyBackends(["triton", "cute"])
@skipIfCute("to_code(allow_helion_deps=False) needs a helion-free CuTe launcher")
@skipIfRefEager("to_code compiles real Triton code; not meaningful in ref-eager")
class TestToCodeTriton(TestCase):
    def test_allow_helion_deps_false_has_no_helion_import(self) -> None:
        x = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([64, 64], device=DEVICE, dtype=torch.bfloat16)
        code = add.bind((x, y)).to_code(options=_FREE)
        # The helion *package* is never imported. The body DOES contain
        # ``helion.runtime.*`` references, but they resolve against the inlined
        # local ``helion`` shim (see the shim banner), not the real package.
        self.assertNotIn("import helion", code)
        self.assertNotIn("from helion", code)
        self.assertIn("def default_launcher(", code)
        self.assertIn(
            "helion = types.SimpleNamespace(runtime=_make_helion_runtime())", code
        )
        self.assertIn("_default_launcher = helion.runtime.default_launcher", code)
        self.assertIn("def add(", code)
        # No device helper is called, and none is inlined.
        self.assertNotIn("helion_triton_helpers", code)

    def test_device_helpers_are_inlined(self) -> None:
        """The kernel calls ``helion_triton_helpers.integer_full`` and
        ``max_propagate_nan``.  The module that the file defines holds them:
        a Helion-free export inlined ``device_error`` alone and refused a
        kernel that names another helper."""
        x = torch.randn([64, 16], device=DEVICE)
        x[5, 3] = float("nan")
        code = row_max_plus_integer_fill.bind((x,)).to_code(options=_FREE)
        self.assertIn("helion_triton_helpers.integer_full(", code)
        self.assertIn("helion_triton_helpers.max_propagate_nan(", code)
        self.assertNotIn("import helion", code)
        self.assertNotIn("from helion", code)
        self.assertEqual(code.count("def _define_helion_triton_helpers("), 1)
        with tempfile.TemporaryDirectory() as tmp:
            name = "device_helpers_standalone_test"
            mod = _import_code(code, name, tmp)
            try:
                # A Triton kernel may name a module among its globals, and
                # the helpers' own names stay out of the file's.
                self.assertIs(type(mod.helion_triton_helpers), types.ModuleType)
                self.assertFalse(hasattr(mod, "integer_full"))
                self.assertFalse(hasattr(mod, "_promote_to_32_bits"))
                self.assertFalse(hasattr(mod, "_define_helion_triton_helpers"))
                torch.testing.assert_close(
                    mod.row_max_plus_integer_fill(x),
                    torch.amax(x, dim=1) + 3,
                    equal_nan=True,
                )
            finally:
                sys.modules.pop(name, None)

    @pytest.mark.slow  # spawns an interpreter
    def test_device_helpers_run_without_helion(self) -> None:
        """The same export in an interpreter in which ``helion`` cannot be
        imported."""
        x = torch.randn([64, 16], device=DEVICE)
        x[5, 3] = float("nan")
        code = row_max_plus_integer_fill.bind((x,)).to_code(options=_FREE)
        out = run_without_helion(code, "row_max_plus_integer_fill", (x,))
        torch.testing.assert_close(out, torch.amax(x, dim=1) + 3, equal_nan=True)

    def test_host_code_calls_functions_of_helion(self) -> None:
        """A kernel's host code may call ``helion.cdiv`` and
        ``helion.next_power_of_2``. The export keeps the calls as written, so
        its ``helion`` namespace carries the two functions; the export of a
        kernel that calls neither has the namespace as before."""
        x = torch.randn([100], device=DEVICE)
        code = first_chunk.bind((x,)).to_code(options=_FREE)
        self.assertNotIn("import helion", code)
        self.assertIn("helion = _make_helion_namespace()", code)
        self.assertIn("def cdiv(", code)
        self.assertIn("def next_power_of_2(", code)
        self.assertIn("helion.next_power_of_2(helion.cdiv(", code)
        name = "exported_first_chunk"
        with tempfile.TemporaryDirectory() as tmp:
            exported = _import_code(code, name, tmp)
            try:
                for size, chunk in ((100, 64), (20, 8)):
                    y = torch.randn([size], device=DEVICE)
                    torch.testing.assert_close(exported.first_chunk(y), y[:chunk])
            finally:
                sys.modules.pop(name, None)
        y = torch.randn([64, 64], device=DEVICE)
        self.assertNotIn(
            "_make_helion_namespace", add.bind((y, y)).to_code(options=_FREE)
        )

    @pytest.mark.slow  # spawns an interpreter
    def test_standalone_runs_without_helion(self) -> None:
        x = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = add.bind((x, y)).to_code(options=_FREE)
        run_add_without_helion(code, "add", (128, 128))

    @pytest.mark.slow  # spawns an interpreter
    def test_persistent_kernel_get_num_sm_via_shim(self) -> None:
        """A persistent kernel calls ``helion.runtime.get_num_sm`` to size its
        grid. The body is emitted verbatim and the call is satisfied by the inlined
        ``helion.runtime`` shim, so it runs with no real helion."""
        x = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = add_persistent.bind((x, y)).to_code(options=_FREE)
        self.assertNotIn("import helion", code)
        self.assertIn("helion.runtime.get_num_sm(", code)  # verbatim body call
        self.assertIn("get_num_sm=get_num_sm", code)  # shim re-export
        run_add_without_helion(code, "add_persistent", (128, 128))

    @pytest.mark.slow  # spawns an interpreter
    def test_tma_kernel_set_triton_allocator_via_shim(self) -> None:
        """A tensor-descriptor (TMA) kernel calls
        ``helion.runtime.set_triton_allocator``; the shim satisfies it."""
        x = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = add_tma.bind((x, y)).to_code(options=_FREE)
        self.assertNotIn("import helion", code)
        self.assertIn("helion.runtime.set_triton_allocator(", code)  # verbatim call
        self.assertIn("set_triton_allocator=set_triton_allocator", code)
        run_add_without_helion(code, "add_tma", (128, 128))

    @pytest.mark.slow  # spawns an interpreter
    def test_dynamic_shapes_run_at_other_shapes(self) -> None:
        """A static_shapes=False kernel's standalone runs correctly at shapes other
        than the one it was bound with (grid + output shape derived from input)."""
        x = torch.zeros([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.zeros([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = add_dynamic.bind((x, y)).to_code(options=_FREE)
        for shape in ((128, 128), (256, 64), (64, 256)):
            run_add_without_helion(code, "add_dynamic", shape)

    @pytest.mark.slow  # spawns an interpreter
    def test_kernel_named_like_runtime_helper(self) -> None:
        """A kernel literally named ``get_num_sm`` exports safely: the launcher
        helpers are isolated in a private scope, so the kernel name can't shadow
        them (this would previously have produced two module-level defs)."""
        x = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = get_num_sm.bind((x, y)).to_code(options=_FREE)
        run_add_without_helion(code, "get_num_sm", (128, 128))


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[8]), static_shapes=False, backend="pallas"
)
def pallas_rows_times_two(x: torch.Tensor) -> torch.Tensor:
    """static_shapes=False Pallas (torch-tensor): the standalone must run at any
    leading dim (grid + output shape derived from the runtime input)."""
    n, _d = x.shape
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile, :] = x[tile, :] * 2.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_cast_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """bf16 in, f32 out -- the ``.to(float32)`` casts emit ``lax.*`` in the device
    body, so the jax_fn module must import ``jax.lax``."""
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile].to(torch.float32) + y[tile].to(torch.float32)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_add_sub(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two outputs -- exercises the multi-output launcher return / unpack."""
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        a[tile] = x[tile] + y[tile]
        b[tile] = x[tile] - y[tile]
    return a, b


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Uses dot_general -- a Pallas feature the jax_fn path gates out."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc += x[tile_m, tile_k] @ y[tile_k, tile_n]
        out[tile_m, tile_n] = acc
    return out


_JAX_FN_FILL = -1e30  # module scalar -> host wrapper lifts it to a (1,) const tensor


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_masked_row_sum(x: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    """Launch args beyond the user inputs: ``hl.specialize(k)`` passes the
    reduction-dim size as a non-tensor int, and the module scalar ``_JAX_FN_FILL``
    is lifted to a ``(1,)`` constant tensor. jax_fn export must bake both in."""
    t, k = x.shape
    k = hl.specialize(k)
    out = torch.empty([t], dtype=torch.float32, device=x.device)
    for tile_t in hl.tile(t):
        row = x[tile_t, :]
        keep = row > thr[tile_t][:, None]
        masked = torch.where(keep, row, _JAX_FN_FILL)
        z = torch.zeros_like(masked)
        masked = torch.where(masked > 0.0, masked, z)
        out[tile_t] = torch.sum(masked, dim=-1)
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[8]), static_shapes=False, backend="pallas"
)
def pallas_dynamic_rows(x: torch.Tensor) -> torch.Tensor:
    """static_shapes=False: the jax_fn module must run at any leading (row) dim."""
    n, _d = x.shape
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile, :] = x[tile, :] * 2.0
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[128]), static_shapes=False, backend="pallas"
)
def pallas_dynamic_row_sum(x: torch.Tensor) -> torch.Tensor:
    """static_shapes=False *reduction*: a per-row reduction makes the host wrapper
    materialize the row count as a scalar launch arg (the tile mask ``indices <
    t``); jax_fn export must derive that scalar from the runtime input too, else
    the mask is wrong at other shapes. (T, k) -> (T,)."""
    t, _k = x.shape
    out = torch.empty([t], dtype=torch.float32, device=x.device)
    for tile in hl.tile(t):
        row = x[tile, :]
        out[tile] = torch.sum(
            torch.exp(row - torch.amax(row, dim=-1, keepdim=True)), dim=-1
        )
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def pallas_initialized_output(x: torch.Tensor) -> torch.Tensor:
    """A wrapper-created initialized output cannot be rebuilt from launch metadata."""
    out = torch.zeros_like(x)
    for tile in hl.tile(out.size()):
        out[tile] += x[tile]
    return out


def _pallas_to_code(
    kernel: Any, args: tuple[object, ...], options: helion.OutputCodeOptions
) -> str:
    """``to_code`` with an explicit config. These kernels are never run/autotuned in
    the test, so ``to_code(config=None)`` has no implicit config to resolve; use the
    kernel's own config when it declares one, else the backend default."""
    bound = kernel.bind(args)
    configs = bound.kernel.configs
    config = configs[0] if len(configs) == 1 else bound.config_spec.default_config()
    return bound.to_code(config, options=options)


@skipUnlessPallas("Pallas to_code test requires the Pallas backend / TPU")
@skipIfRefEager("to_code compiles real kernels; not meaningful in ref-eager")
class TestToCodePallas(TestCase):
    def test_pallas_torch_standalone_runs(self) -> None:
        x = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)
        y = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_add, (x, y), _FREE)
        # The helion package is never imported; the dependency-free Pallas launcher
        # is inlined into a local ``helion.runtime`` shim instead.
        self.assertNotIn("import helion", code)
        self.assertNotIn("from helion", code)
        self.assertIn("def default_pallas_launcher(", code)
        self.assertIn(
            "_default_pallas_launcher = helion.runtime.default_pallas_launcher", code
        )
        self.assertIn("def pallas_add(", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_add_standalone_test"
            mod = _import_code(code, name, tmp)
            try:
                torch.testing.assert_close(mod.pallas_add(x, y), x + y)
            finally:
                sys.modules.pop(name, None)

    def test_pallas_torch_dynamic_shapes(self) -> None:
        """A static_shapes=False Pallas (torch) standalone runs at other shapes."""
        d = 128
        x0 = torch.zeros(512, d, device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_rows_times_two, (x0,), _FREE)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_rt2_test"
            mod = _import_code(code, name, tmp)
            try:
                for t in (512, 128, 256):
                    x = torch.randn(t, d, device=DEVICE, dtype=torch.float32)
                    out = mod.pallas_rows_times_two(x)
                    self.assertEqual(tuple(out.shape), (t, d))
                    torch.testing.assert_close(out, x * 2.0)
            finally:
                sys.modules.pop(name, None)

    def test_pallas_kernel_named_like_a_truth_helper(self) -> None:
        """A ``not`` calls ``_helion_not``, and the standalone embeds that
        function beside the kernel ``name`` and its device function
        ``_helion_name``, where it refuses a kernel whose name another
        top-level symbol has.  It embeds the helpers the code reads and no
        other name, so these kernels export as they did before the helpers
        existed.  The exception classes a helper catches are bound when it is
        defined, ahead of the host function, so a kernel named like one of
        them exports too.  The one name that cannot work, a kernel named like
        the helper its own code calls, is refused."""

        config = helion.Config(block_sizes=[256])

        # A name the helpers' module once had for a function of its own.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def truth_not(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        # Its device function is ``_helion_or_``.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def or_(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        # Names that an import of the helpers' module would bind.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def TYPE_CHECKING(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def jax(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        # The name of a helper that its code does not read.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def _helion_or(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        # Builtins: the class that a ``not`` of a traced bool raises, which the
        # helper catches, and that class's base.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def TypeError(x: torch.Tensor, n: int) -> torch.Tensor:  # noqa: A001
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def Exception(x: torch.Tensor, n: int) -> torch.Tensor:  # noqa: A001
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        # The names of helpers, and no ``and``, ``or`` or ``not``.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def and_(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + n
            return out

        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def _helion_and(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + n
            return out

        # The name of the helper that its own code calls.
        @helion.kernel(backend="pallas", static_shapes=True, config=config)
        def _helion_not(x: torch.Tensor, n: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + (not (n > 5))
            return out

        x = torch.randn([1024], device=DEVICE, dtype=torch.float32)
        named = (truth_not, or_, TYPE_CHECKING, jax, _helion_or, TypeError, Exception)
        for kernel in named:
            code = _pallas_to_code(kernel, (x, 3), _FREE)
            self.assertEqual(code.count("def _helion_not("), 1)
            self.assertEqual(code.count(f"\ndef {kernel.name}("), 1)
            self.assertEqual(code.count(f"def _helion_{kernel.name}("), 1)
            with tempfile.TemporaryDirectory() as tmp:
                name = f"pallas_{kernel.name}_standalone_test"
                mod = _import_code(code, name, tmp)
                try:
                    device = getattr(mod, f"_helion_{kernel.name}")
                    self.assertIs(device.__globals__["_helion_not"], mod._helion_not)
                    for n in (3, 9):
                        torch.testing.assert_close(
                            getattr(mod, kernel.name)(x, n), x + (not n > 5)
                        )
                finally:
                    sys.modules.pop(name, None)
            # The JAX module also publishes that helper at module level,
            # including when a private scope protects builtin names.
            code = _pallas_to_code(kernel, (x, 3), _JAX)
            self.assertEqual(code.count("def _helion_not("), 1)
            self.assertNotIn("from helion", code)
            with tempfile.TemporaryDirectory() as tmp:
                name = f"pallas_{kernel.name}_jax_test"
                mod = _import_code(code, name, tmp)
                try:
                    device = getattr(mod, f"_helion_{kernel.name}")
                    self.assertIs(device.__globals__["_helion_not"], mod._helion_not)
                finally:
                    sys.modules.pop(name, None)
        # A kernel that only has such a name gets no helper.
        for kernel in (and_, _helion_and):
            for options in (_FREE, _JAX):
                code = _pallas_to_code(kernel, (x, 3), options)
                self.assertEqual(code.count(f"\ndef {kernel.name}("), 1)
                self.assertIn(f"\ndef _helion_{kernel.name}(", code)
                self.assertNotIn("_helion_or", code)
                self.assertNotIn("_helion_not", code)
        # A kernel named like the helper that its own code calls would take
        # the helper's name in the generated module, with or without helion:
        # its host function stands below the import.  It is refused.
        refusal = "`not` in a kernel named `_helion_not`"
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, refusal):
            _helion_not(x, 3)
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, refusal):
            _pallas_to_code(_helion_not, (x, 3), _FREE)

    def test_pallas_jax_launcher_keeps_its_builtins(self) -> None:
        import jax.numpy as jnp
        import numpy as np

        @helion.kernel(backend="pallas", static_shapes=True)
        def len(x: torch.Tensor) -> torch.Tensor:  # noqa: A001
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + 1
            return out

        x = torch.ones([256, 128], device=DEVICE)
        code = _pallas_to_code(len, (x,), _JAX)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_len_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                np.testing.assert_array_equal(
                    mod.len(jnp.ones(x.shape)), np.full(x.shape, 2.0)
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_launcher_keeps_its_imports(self) -> None:
        import jax.numpy as jnp
        import numpy as np

        @helion.kernel(backend="pallas", static_shapes=True)
        def inspect(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + 1
            return out

        x = torch.ones([256, 128], device=DEVICE)
        code = _pallas_to_code(inspect, (x,), _JAX)
        self.assertNotIn("from helion", code)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_inspect_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                # Only the inlined launcher imports inspect, to probe pl.kernel.
                self.assertIn(
                    mod._pallas_kernel_scratch_kwarg(mod.pl),
                    ("scratch_shapes", "scratch_types"),
                )
                np.testing.assert_array_equal(
                    mod.inspect(jnp.ones(x.shape)), np.full(x.shape, 2.0)
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_standalone_runs(self) -> None:
        import jax.numpy as jnp
        import numpy as np

        x = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)
        y = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_add, (x, y), _JAX)
        # jax_fn module is jax-only: no helion AND no torch.
        self.assertNotIn("import helion", code)
        self.assertNotIn("from helion", code)
        self.assertNotIn("import torch", code)
        self.assertIn("import jax", code)
        # Reuses the real pl.kernel compile core via the inlined _pallas_jax_call.
        self.assertIn("def _pallas_jax_call(", code)
        self.assertIn("pl.kernel(", code)
        self.assertIn("def pallas_add(", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_add_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                xj = jnp.asarray(x.detach().float().cpu().numpy())
                yj = jnp.asarray(y.detach().float().cpu().numpy())
                out = mod.pallas_add(xj, yj)
                np.testing.assert_allclose(
                    np.asarray(out), (x + y).cpu().numpy(), rtol=1e-5, atol=1e-5
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_cast_imports_lax(self) -> None:
        """A dtype-casting kernel emits ``lax.*`` in the device body; the jax_fn
        module must import ``jax.lax`` (else NameError)."""
        import jax.numpy as jnp
        import numpy as np

        x = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.bfloat16)
        code = _pallas_to_code(pallas_cast_add, (x, y), _JAX)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        self.assertIn("import jax.lax as lax", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_cast_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                xj = jnp.asarray(x.float().cpu().numpy()).astype(jnp.bfloat16)
                yj = jnp.asarray(y.float().cpu().numpy()).astype(jnp.bfloat16)
                out = mod.pallas_cast_add(xj, yj)
                expected = (x.float() + y.float()).cpu().numpy()
                np.testing.assert_allclose(
                    np.asarray(out), expected, rtol=1e-3, atol=1e-3
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_multi_output(self) -> None:
        """Two-output kernel: exercises the tuple launcher return / multi-out."""
        import jax.numpy as jnp
        import numpy as np

        x = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_add_sub, (x, y), _JAX)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_add_sub_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                xj = jnp.asarray(x.cpu().numpy())
                yj = jnp.asarray(y.cpu().numpy())
                a, b = mod.pallas_add_sub(xj, yj)
                np.testing.assert_allclose(
                    np.asarray(a), (x + y).cpu().numpy(), rtol=1e-5, atol=1e-5
                )
                np.testing.assert_allclose(
                    np.asarray(b), (x - y).cpu().numpy(), rtol=1e-5, atol=1e-5
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_const_and_nontensor_args(self) -> None:
        """A kernel whose host wrapper passes launch args beyond the user inputs (a
        lifted module-scalar constant tensor + a non-tensor specialization int):
        both are baked into the jax_fn module, whose entrypoint still takes only the
        user tensor inputs."""
        import jax.numpy as jnp
        import numpy as np

        t_dim, k_dim = 32, 16
        x = torch.randn([t_dim, k_dim], device=DEVICE, dtype=torch.float32)
        thr = torch.zeros([t_dim], device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_masked_row_sum, (x, thr), _JAX)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        self.assertIn("constants baked in from the original host wrapper", code)
        self.assertIn("jnp.array(", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "masked_row_sum_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                xj = jnp.asarray(x.detach().cpu().numpy())
                thrj = jnp.asarray(thr.detach().cpu().numpy())
                out = mod.pallas_masked_row_sum(xj, thrj)
                m = torch.where(x > thr[:, None], x, torch.full_like(x, _JAX_FN_FILL))
                m = torch.where(m > 0.0, m, torch.zeros_like(m))
                expected = m.sum(dim=-1).cpu().numpy()
                np.testing.assert_allclose(
                    np.asarray(out), expected, rtol=1e-4, atol=1e-4
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_dynamic_shapes(self) -> None:
        """A static_shapes=False kernel's jax_fn module derives the grid + output
        shapes from the runtime input, so it runs at shapes other than the sample."""
        import jax.numpy as jnp
        import numpy as np

        d = 128
        x0 = torch.zeros(512, d, device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_dynamic_rows, (x0,), _JAX)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        self.assertIn("inputs[0].shape[0]", code)  # derived, not baked
        with tempfile.TemporaryDirectory() as tmp:
            name = "dynamic_rows_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                for t in (512, 128, 256):
                    xj = jnp.arange(t * d, dtype=jnp.float32).reshape(t, d)
                    out = mod.pallas_dynamic_rows(xj)
                    self.assertEqual(tuple(out.shape), (t, d))
                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(xj) * 2.0, rtol=1e-6, atol=1e-6
                    )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_dynamic_shapes_reduction(self) -> None:
        """A static_shapes=False *reduction* jax_fn module must derive the scalar
        row-count launch arg from the runtime input too -- checked by running at
        shapes other than the sample and comparing values (a baked row count would
        be wrong even where the output shape looks right)."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        k = 64
        x0 = torch.zeros(128, k, device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(pallas_dynamic_row_sum, (x0,), _JAX)
        self.assertNotIn("import helion", code)
        self.assertNotIn("import torch", code)
        self.assertIn("jnp.array([inputs[0].shape[0]]", code)  # derived, not baked
        self.assertNotIn("jnp.array([128]", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "dynamic_row_sum_jax_test"
            mod = _import_code(code, name, tmp)
            try:
                for t in (128, 256, 384):
                    xj = jax.random.normal(jax.random.PRNGKey(t), (t, k), jnp.float32)
                    out = mod.pallas_dynamic_row_sum(xj)
                    ref = jnp.sum(jnp.exp(xj - jnp.max(xj, -1, keepdims=True)), -1)
                    self.assertEqual(tuple(out.shape), (t,))
                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(ref), rtol=1e-2, atol=1e-2
                    )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_rejects_wrapper_created_inplace_output(self) -> None:
        x = torch.zeros(128, device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(
            NotImplementedError, "wrapper-created in-place outputs"
        ):
            _pallas_to_code(pallas_initialized_output, (x,), _JAX)

    def test_jax_fn_with_helion_deps_imports_launcher(self) -> None:
        """``jax_fn`` is orthogonal to ``allow_helion_deps``: with deps allowed the
        entrypoint still operates on ``jax.Array``s, but imports the launch core from
        helion instead of inlining the jax-only slice."""
        import jax.numpy as jnp
        import numpy as np

        x = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        code = _pallas_to_code(
            pallas_add,
            (x, y),
            helion.OutputCodeOptions(jax_fn=True, allow_helion_deps=True),
        )
        # Launch core imported from helion, not inlined; still jax-array (no torch).
        self.assertIn(
            "from helion.runtime.pallas.launcher import _pallas_jax_call", code
        )
        self.assertNotIn("def _pallas_jax_call(", code)
        self.assertNotIn("import torch", code)
        self.assertIn("def pallas_add(", code)
        with tempfile.TemporaryDirectory() as tmp:
            name = "pallas_add_jax_deps_test"
            mod = _import_code(code, name, tmp)
            try:
                xj = jnp.asarray(x.detach().float().cpu().numpy())
                yj = jnp.asarray(y.detach().float().cpu().numpy())
                out = mod.pallas_add(xj, yj)
                np.testing.assert_allclose(
                    np.asarray(out), (x + y).cpu().numpy(), rtol=1e-5, atol=1e-5
                )
            finally:
                sys.modules.pop(name, None)

    def test_pallas_jax_fn_unsupported_feature_raises(self) -> None:
        """A dot_general (matmul) kernel is gated: jax_fn export must raise a clear
        ``NotImplementedError`` rather than emit a silently-wrong module."""
        x = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        y = torch.randn([128, 128], device=DEVICE, dtype=torch.float32)
        with self.assertRaises(NotImplementedError):
            _pallas_to_code(pallas_matmul, (x, y), _JAX)


@pytest.mark.cpu_only
@skipIfRefEagerMark("renders an exported module")
@onlyBackends(["triton"])
def test_standalone_computed_subscript_keeps_rank_check(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(x: torch.Tensor, at: int) -> torch.Tensor:
        coordinates = ((0,), (2,))
        row = x[coordinates[at]]
        out = torch.empty_like(row)
        for t in hl.tile(row.size(0)):
            out[t] = row[t] + 1
        return out

    x = torch.arange(32).reshape(4, 8)
    bound = bind_on_cpu("triton", read, (x, 1))
    code = bound.to_code(bound.config_spec.default_config(), options=_FREE)
    assert "import helion" not in code and "from helion" not in code
    out = run_on_cpu("triton", code, (x, 0), tmp_path, monkeypatch)
    torch.testing.assert_close(out, x[0] + 1)


if __name__ == "__main__":
    unittest.main()
