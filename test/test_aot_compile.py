"""Tests for canonical runtime embedding in autotuner AOT output."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfCute
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfTileIR
from helion.autotuner.aot_cache import _config_uses_tensor_descriptor
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl
from helion.runtime.triton import launcher as triton_launcher


def _synthetic_code(kernel_name: str = "add") -> str:
    return f"""from helion.runtime import default_launcher as _default_launcher
import torch

def _helion_{kernel_name}():
    pass

def {kernel_name}(x):
    helion.runtime.set_triton_allocator()
    helion.runtime.get_num_sm(x)
    helion.runtime.get_num_xcd(x)
    return _default_launcher
"""


# The AOT file embeds the Triton launcher (default_launcher shim); CuTe AOT
# output keeps its helion launcher import (test_cute_structural_aot*.py cover it).
_TRITON_RUNTIME_EMBEDDING = (
    "checks the embedded Triton launcher; CuTe AOT keeps its helion launcher"
)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfCute(_TRITON_RUNTIME_EMBEDDING)
class TestAOTRuntimeEmbedding(TestCase):
    def test_invalid_runtime_contract_is_rejected(self) -> None:
        cases = (
            (
                "alias",
                "add",
                _synthetic_code().replace("as _default_launcher", "as launch"),
                "unsupported Helion import",
            ),
            (
                "helper",
                "add",
                _synthetic_code().replace("get_num_xcd", "unknown_helper"),
                "unsupported Helion runtime helper",
            ),
            ("collision", "helion", _synthetic_code("helion"), "collides"),
            (
                "class fallback",
                "add",
                (
                    "import helion.language as hl\n"
                    "class Label:\n    value = hl.constexpr\n    hl = None\n"
                    "def add(x):\n    return Label.value\n"
                ),
                "unsupported Helion import",
            ),
        )
        for name, kernel_name, code, error in cases:
            with (
                self.subTest(name=name),
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(ValueError, error),
            ):
                generate_standalone_file(
                    kernel_name,
                    [code],
                    "",
                    Path(tmp),
                )

    def test_host_code_calls_functions_of_helion(self) -> None:
        """A kernel's host code may call ``helion.cdiv`` and
        ``helion.next_power_of_2``. The file is written without the package,
        so its ``helion`` namespace carries the two functions; a file whose
        host code calls neither has the namespace as before."""
        code = (
            "import helion\n\n"
            "def _helion_chunk():\n"
            "    pass\n\n"
            "def chunk(k, parts):\n"
            "    return helion.next_power_of_2(helion.cdiv(k, parts))\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("chunk", [code], "", Path(tmp))
            self.assertNotIn("import helion", path.read_text())
            self.assertEqual(import_path(path).chunk(100, 3), 64)
            plain = generate_standalone_file("add", [_synthetic_code()], "", Path(tmp))
            self.assertNotIn("_make_helion_namespace", plain.read_text())

    def test_removes_helion_language_import_for_postponed_class_annotations(
        self,
    ) -> None:
        code = (
            "import helion.language as hl\n"
            "class Label:\n    value: hl.constexpr\n    hl = None\n"
            "def label(x):\n    return Label.__annotations__['value']\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("label", [code], "", Path(tmp))
            self.assertNotIn("import helion", path.read_text())
            self.assertEqual(import_path(path).label(None), "hl.constexpr")


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[64], num_warps=4, num_stages=1),
)
def _aot_add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


def _shared_names_code(name: str, high: int) -> str:
    """A module as a config's generated code is laid out, with more names at
    module level than the kernel's own: ``LOW`` and ``HIGH`` (one statement
    binds both), ``leaf`` and ``_<name>`` depend on the config, by themselves
    or through what they read; ``BLOCK``, ``scaled`` and ``own`` do not.
    ``own`` has a variable ``HIGH`` of its own, as the host wrapper of a CuTe
    module has its block sizes."""
    return f"""import torch

LOW, HIGH = 1, {high}
BLOCK = 32

def scaled(x, BLOCK):
    return x * BLOCK

def leaf(x):
    return ("é", x + HIGH)[1]

def own(x):
    HIGH = 10
    return x + HIGH

def _{name}(x):
    return leaf(x) + LOW + own(0) - 10

def _helion_{name}():
    pass

def {name}(x):
    return scaled(_{name}(x), BLOCK=BLOCK)
"""


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestAOTConfigNames(TestCase):
    def test_names_that_configs_bind_differently(self) -> None:
        """In one file the configs' modules share a namespace. A name that
        they bind differently at module level gets a name per config, with
        the code that reads it, or every variant reads the last config's. A
        function's own variable of that spelling stays, and so does a name
        that the configs bind alike, where a parameter or a keyword argument
        has the same spelling too."""
        heuristic = "def key_pick(*args):\n    return 0\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "pick",
                [_shared_names_code("pick", 2), _shared_names_code("pick", 3)],
                heuristic,
                Path(tmp),
            )
            text = path.read_text()
            module = import_path(path)
        self.assertEqual(vars(module)["_pick_c0"](1), ((1 + 2) + 1) * 32)
        self.assertEqual(vars(module)["_pick_c1"](1), ((1 + 3) + 1) * 32)
        self.assertEqual(text.count("def scaled(x, BLOCK):"), 2)
        self.assertEqual(text.count("BLOCK = 32"), 2)
        # The helper ``_pick`` gets a name beside the wrapper's ``_pick_c0``.
        self.assertIn("scaled(_pick_c0_(x), BLOCK=BLOCK)", text)
        self.assertIn("LOW_c1, HIGH_c1 = 1, 3", text)
        self.assertEqual(text.count("    HIGH = 10\n    return x + HIGH\n"), 2)

    def test_one_config_keeps_its_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "pick_one", [_shared_names_code("pick_one", 2)], "", Path(tmp)
            )
            text = path.read_text()
            self.assertEqual(import_path(path).pick_one(1), ((1 + 2) + 1) * 32)
        self.assertIn("LOW, HIGH = 1, 2", text)
        self.assertIn("def leaf(x):", text)

    def test_name_that_an_f_string_reads(self) -> None:
        """Rewriting the whole f-string also works before Python 3.12."""
        codes = [
            _shared_names_code("pick_text", high)
            + '\ndef show():\n    return f"{HIGH}"\n'
            for high in (2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            module = import_path(
                generate_standalone_file("pick_text", codes, "", Path(tmp))
            )
        self.assertEqual(module.show_c0(), "2")
        self.assertEqual(module.show_c1(), "3")

    def test_name_that_a_parameter_and_a_keyword_spell(self) -> None:
        """A parameter and a keyword argument are not the module's name, also
        where they are spelled as a name that the configs bind differently."""
        codes = [
            _shared_names_code("pick_spelled", high)
            + "\ndef lifted(x, HIGH=None):\n"
            + "    return x if HIGH is None else x + HIGH\n"
            + "\ndef through(x):\n    return lifted(x, HIGH=HIGH)\n"
            for high in (2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("pick_spelled", codes, "", Path(tmp))
            text = path.read_text()
            module = import_path(path)
        self.assertEqual(module.through_c0(1), 3)
        self.assertEqual(module.through_c1(1), 4)
        self.assertEqual(text.count("def lifted(x, HIGH=None):"), 2)
        self.assertIn("lifted(x, HIGH=HIGH_c1)", text)

    def test_name_that_an_annotation_spells(self) -> None:
        """The file postpones the evaluation of annotations, so an annotation
        is text there. Whoever evaluates it (CuTe DSL does, for the functions
        that it compiles) reads its names from the module, whatever scope the
        function is in: it is renamed with the code beside it."""
        codes = [
            _shared_names_code("pick_noted", high)
            + "\ndef noted(x: HIGH, more: HIGH = HIGH) -> HIGH:\n"
            + "    total: HIGH = x + more\n    return total\n"
            + "\ndef inner():\n    HIGH = 7\n\n"
            + "    def typed(x: HIGH, y: (lambda HIGH: HIGH) = None):\n"
            + "        return x + HIGH\n\n    return typed\n"
            for high in (2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("pick_noted", codes, "", Path(tmp))
            text = path.read_text()
            module = import_path(path)
        self.assertEqual(module.noted_c0(1), 3)
        self.assertEqual(module.noted_c1(1), 4)
        self.assertIn("(x: HIGH_c1, more: HIGH_c1 = HIGH_c1) -> HIGH_c1:", text)
        self.assertIn("    total: HIGH_c1 = x + more\n", text)
        signature = inspect.signature(module.noted_c1, eval_str=True)
        self.assertEqual(signature.return_annotation, 3)
        self.assertEqual(signature.parameters["x"].annotation, 3)
        # The annotation of a nested function reads the module's name too,
        # beside code that reads the variable of the function around it; a
        # parameter of a lambda in an annotation is the lambda's own.
        typed = module.inner_c0()
        self.assertEqual(typed(1), 8)
        self.assertIn("def typed(x: HIGH_c0, y: (lambda HIGH: HIGH) = None):", text)
        self.assertEqual(
            inspect.signature(typed, eval_str=True).parameters["x"].annotation, 2
        )

    def test_name_that_only_an_annotation_has_is_not_taken(self) -> None:
        """A fresh name is one that no module has. An annotation is text in
        the file, but its names count: the parameter of a lambda in one would
        capture the name that the pass writes into it."""
        codes = [
            "from __future__ import annotations\n"
            + _shared_names_code("pick_taken", high)
            + "\ndef taken(x: (lambda HIGH_c0, HIGH_c1: HIGH)(4, 5)):\n"
            + "    return x\n"
            for high in (2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file("pick_taken", codes, "", Path(tmp))
            text = path.read_text()
            module = import_path(path)
        self.assertIn("LOW_c0, HIGH_c0_ = 1, 2", text)
        for index, high in enumerate((2, 3)):
            signature = inspect.signature(
                vars(module)[f"taken_c{index}"], eval_str=True
            )
            self.assertEqual(signature.parameters["x"].annotation, high)

    def test_name_that_a_function_binds_as_global(self) -> None:
        """A function binds a name of the module under a ``global``
        declaration, and the configs must not share that name either. The
        statement holds its names as text, one of which can start with the
        other. A function that only reads a name under the declaration binds
        nothing: a builtin keeps its name."""
        codes = [
            _shared_names_code("pick_global", high)
            + "\ndef remember():\n    global KEPT, KEPTé\n"
            + "    KEPT = HIGH\n    KEPTé = HIGH + 1\n"
            + "\nremember()\n"
            + "\ndef kept():\n    return KEPT, KEPTé\n"
            + "\ndef count(x):\n    global len\n    return len(x) + HIGH\n"
            for high in (2, 3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            module = import_path(
                generate_standalone_file("pick_global", codes, "", Path(tmp))
            )
        self.assertEqual(module.kept_c0(), (2, 3))
        self.assertEqual(module.kept_c1(), (3, 4))
        self.assertEqual(module.count_c0("ab"), 4)

    def test_name_that_an_import_binds_is_refused(self) -> None:
        """An import holds the name that it binds as text, which the pass does
        not rewrite. The configs would share the name, so the file is
        refused."""
        codes = [
            _shared_names_code("pick_import", 2)
            + f"\nfrom math import {function} as ROUND\n"
            for function in ("floor", "ceil")
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(
                ValueError, "'ROUND'.*a statement binds it without an identifier"
            ),
        ):
            generate_standalone_file("pick_import", codes, "", Path(tmp))

    def test_name_that_a_class_binds_too_is_refused(self) -> None:
        """A class attribute and a module read can have the same spelling."""
        bodies = [
            "    original = HIGH\n    HIGH = 0\n",
            "    HIGH += 1\n",
        ]
        if sys.version_info >= (3, 12):
            # The inlined comprehension reads the module's HIGH.
            bodies.append("    HIGH = 0\n    values = [HIGH for _ in range(1)]\n")
        for body in bodies:
            codes = [
                _shared_names_code("pick_refused", high) + "\nclass Holder:\n" + body
                for high in (2, 3)
            ]
            with (
                self.subTest(body=body),
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(
                    ValueError, "the class 'Holder' has an attribute of that name"
                ),
            ):
                generate_standalone_file("pick_refused", codes, "", Path(tmp))


@helion.kernel(autotune_effort="none")
def _aot_add_pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _aot_chain(x: torch.Tensor) -> torch.Tensor:
    batch, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_batch, tile_width in hl.tile([batch, width]):
        tmp[tile_batch, tile_width] = x[tile_batch, tile_width] + 1
    for tile_batch, tile_width in hl.tile([batch, width]):
        out[tile_batch, tile_width] = tmp[tile_batch, tile_width] * 2
    return out


@onlyBackends(["triton", "cute"])
@skipIfNotCUDA()
class TestAOTStandaloneConfigs(RefEagerTestDisabled, TestCase):
    def test_each_config_computes_with_its_block_sizes(self) -> None:
        """A config's module has its block sizes at module level
        (``_BLOCK_SIZE_0 = tl.constexpr(32)``; a CuTe module writes the
        literal), and its device function reads them when it is compiled,
        which is at its first launch: in one file each config needs names of
        its own for them, or every variant computes with the last config's.
        The host wrapper of a CuTe module with dynamic shapes has variables
        of the same names for its grid, which are its own."""
        x = torch.randn(256, 512, device=DEVICE)
        y = torch.randn(256, 512, device=DEVICE)
        bound = _aot_add_pair.bind((x, y))
        default = bound.config_spec.default_config()
        reference = bound.config_spec.autotune_reference_config()
        if bound.settings.backend == "cute" and default != reference:
            # On a B200 or a GB300 it moves packets of 16 bytes. A file without dispatch keys
            # launches its code for inputs at any address, so it takes no such code.
            # (``aot_compile`` has a default without packets for such a file.)
            with (
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(ValueError, "unsupported Helion import"),
            ):
                generate_standalone_file(
                    "_aot_add_pair", [bound.to_triton_code(default)], "", Path(tmp)
                )
            default = reference
        other = helion.Config(**{**dict(default), "block_sizes": [64, 16]})
        self.assertNotEqual(list(default["block_sizes"]), [64, 16])
        sources = [bound.to_triton_code(config) for config in (default, other)]
        with tempfile.TemporaryDirectory() as tmp:
            module = import_path(
                generate_standalone_file("_aot_add_pair", sources, "", Path(tmp))
            )
            for index in range(2):
                variant = vars(module)[f"__aot_add_pair_c{index}"]
                torch.testing.assert_close(variant(x, y), x + y, atol=0, rtol=0)

    @skipIfNotTriton("static/dynamic cross-loop pipelines are Triton-only codegen")
    @skipIfTileIR("implicit tile-dependency lowering is unavailable on TileIR")
    def test_each_config_calls_its_outlined_loop_helpers(self) -> None:
        """The ``dynamic`` cross-loop pipeline outlines each loop into
        helpers at module level (``tile_dependency_root_0``), written for
        the config's block sizes, and the device function calls them by
        name: in one file each config needs its own."""
        x = torch.randn(64, 256, device=DEVICE)
        bound = _aot_chain.bind((x,))
        default = dict(bound.config_spec.default_config())
        sources = [
            bound.to_triton_code(
                helion.Config(
                    **{
                        **default,
                        "cross_loop_pipeline": "dynamic",
                        "block_sizes": block_sizes,
                    }
                )
            )
            for block_sizes in ([2, 2, 4, 2], [4, 4, 8, 4])
        ]
        self.assertIn("def tile_dependency_root_0(", sources[0])
        with tempfile.TemporaryDirectory() as tmp:
            module = import_path(
                generate_standalone_file("_aot_chain", sources, "", Path(tmp))
            )
            for index in range(2):
                variant = vars(module)[f"__aot_chain_c{index}"]
                torch.testing.assert_close(variant(x), (x + 1) * 2, atol=0, rtol=0)


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[64, 64], prefetch_indexing="tensor_descriptor"),
)
def _aot_prefetch_copy(w: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(w)
    for tile_p in hl.tile(wp.size(0), block_size=1):
        hl.prefetch(wp, [tile_p.begin, slice(None), slice(None)])
    for tile_k, tile_n in hl.tile(w.size()):
        out[tile_k, tile_n] = w[tile_k, tile_n]
    return out


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[64], num_warps=4, num_stages=1),
)
def _aot_add_integer_fill(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + torch.full([tile], 3, dtype=torch.int32)
    return out


@onlyBackends(["triton", "cute"])
@skipIfCute(_TRITON_RUNTIME_EMBEDDING)
@onlyOn(["cuda", "xpu"])
class TestAOTStandaloneRuntime(RefEagerTestDisabled, TestCase):
    def test_device_helpers_are_inlined(self) -> None:
        """A kernel that calls a device helper of Helion (an integer fill)
        compiles to a file without a Helion import: the helpers are inlined
        as ``to_code``'s Helion-free output inlines them.  A helper other
        than ``device_error`` was refused as unsupported."""
        x = torch.randn(64, device=DEVICE)
        code = _aot_add_integer_fill.bind((x,)).to_triton_code()
        self.assertIn("helion_triton_helpers.integer_full(", code)
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "_aot_add_integer_fill", [code], "", Path(tmp)
            )
            source = path.read_text()
            self.assertNotIn("import helion", source)
            self.assertNotIn("from helion", source)
            self.assertEqual(source.count("def _define_helion_triton_helpers("), 1)
            name = "_helion_aot_device_helpers_test"
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            torch.testing.assert_close(module._aot_add_integer_fill(x), x + 3)

    def test_multiple_configs_share_and_execute_canonical_runtime(self) -> None:
        heuristic = "def key_add(*args):\n    return 0\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "add",
                [_synthetic_code(), _synthetic_code()],
                heuristic,
                Path(tmp),
            )
            source = path.read_text()
            self.assertEqual(source.count("def _make_helion_runtime"), 1)
            self.assertEqual(source.count("def default_launcher("), 1)
            self.assertNotIn("import helion", source)
            self.assertNotIn("from helion", source)

            name = "_helion_aot_runtime_test"
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {name: module}):
                spec.loader.exec_module(module)
                self.assertIs(
                    module.add(torch.device(DEVICE)), module._default_launcher
                )

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((9, 0), reason="TMA needs sm90")
    def test_box_prefetch_inlines_tensor_maps(self) -> None:
        """A box-form prefetch's tensor maps are inlined (no helion import),
        and its config counts as descriptor indexing for the dispatch's
        alignment predicates."""
        w = torch.randn(1024, 256, device=DEVICE, dtype=torch.bfloat16)
        bound = _aot_prefetch_copy.bind((w, w.view(16, 64, 256)))
        self.assertTrue(_config_uses_tensor_descriptor(_aot_prefetch_copy.configs[0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "_aot_prefetch_copy", [bound.to_triton_code()], "", Path(tmp)
            )
            source = path.read_text()
            self.assertNotIn("import helion", source)
            self.assertNotIn("from helion", source)
            self.assertEqual(source.count("def _make_helion_tensor_maps"), 1)
            self.assertIn("cp.async.bulk.prefetch.tensor", source)
            name = "_helion_aot_prefetch_test"
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            # Not registered in sys.modules: the inlined maps need no module.
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            out = module._aot_prefetch_copy(w, w.view(16, 64, 256))
            torch.testing.assert_close(out, w, atol=0, rtol=0)

    def test_generated_aot_reuses_canonical_runtime(self) -> None:
        x = torch.randn(64, device=DEVICE)
        bound = _aot_add_one.bind((x,))
        code = bound.to_triton_code()
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_standalone_file(
                "_aot_add_one",
                [code],
                "",
                Path(tmp),
            )
            source = path.read_text()
            self.assertNotIn("import helion", source)
            self.assertNotIn("from helion", source)

            name = "_helion_aot_prepared_test"
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
                from triton import knobs

                # Triton's default launch hooks for both calls (a hook
                # installed by another test of the process would send the
                # launches through run).
                chain = getattr(knobs, "HookChain", None)
                with knobs.runtime.scope():
                    knobs.runtime.launch_enter_hook = None if chain is None else chain()
                    knobs.runtime.launch_exit_hook = (
                        None if chain is None else chain(True)
                    )
                    first = module._aot_add_one(x)
                    torch.testing.assert_close(first, x + 1)
                    jit_fn = module._helion__aot_add_one_c0

                    other = torch.randn_like(x)
                    with patch.object(jit_fn, "run", wraps=jit_fn.run) as jit_run:
                        second = module._aot_add_one(other)
                torch.testing.assert_close(second, other + 1)
                # The inlined launcher launches the kernel that the first call
                # compiled without JITFunction.run, where it reproduces this
                # Triton's run (``_launch_runtime``), else through run.
                cached = triton_launcher._launch_runtime() is not None
                self.assertEqual(jit_run.call_count, 0 if cached else 1)
            finally:
                sys.modules.pop(name, None)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
