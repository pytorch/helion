from __future__ import annotations

from collections import UserList
from collections import defaultdict
import enum
import functools
import math
import os
from unittest.mock import NonCallableMagicMock
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler._dynamo import config_digest
from helion._compiler._dynamo.variables import infer_output_spec
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfPallas
from helion._testing import skipIfRefEager
import helion.language as hl
from helion.runtime.kernel import BoundKernel


class _Warps(enum.IntEnum):
    TWO = 2
    FOUR = 4


class _Sizes(list):
    """A list of the user's own class."""


class _Name(str):
    """A string of the user's own class."""

    __slots__ = ()


class _Count(int):
    """An integer of the user's own class."""


@onlyBackends(["triton", "cute"])
class TestCustomOp(RefEagerTestBase, TestCase):
    def test_custom_op(self):
        """Test directly registering a helion kernel as PyTorch custom op"""

        @torch.library.custom_op("testlib::sub_one", mutates_args=())
        @helion.kernel(autotune_effort="none")
        def sub_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] - 1.0
            return out

        @sub_one.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        x = torch.randn([64, 64], device=DEVICE)
        expected = x - 1.0

        # Test calling via torch.ops.testlib.sub_one (registry access)
        result_registry = torch.ops.testlib.sub_one(x)
        torch.testing.assert_close(result_registry, expected)

        # Verify the direct call also works (backwards compatibility)
        result_direct = sub_one(x)
        torch.testing.assert_close(result_direct, expected)


def _k_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + y[tile]
    return out


def _k_add_scale(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> tuple[torch.Tensor, int, torch.Tensor]:
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out_x[tile] = x[tile] + y[tile] * scale
        out_y[tile] = out_x[tile] * 2.0
    return out_x, 42, out_y


def _make_fake_tensors(shape):
    shape_env = ShapeEnv()
    mode = FakeTensorMode(shape_env=shape_env)
    with mode:
        sizes = []
        for _ in shape:
            s = shape_env.create_unbacked_symint()
            torch._check(s >= 2)
            torch._check(s <= 4096)
            sizes.append(s)
        x = torch.empty(sizes, dtype=torch.float16, device=torch.device("cpu"))
        y = torch.empty(sizes, dtype=torch.float16, device=torch.device("cpu"))
    return x, y, mode


def _bind_and_run_fake(kernel, x, y):
    bound = kernel.bind((x, y))
    cfg = bound.config_spec.default_config()
    compiled = bound.compile_config(cfg)
    return compiled(x, y, _launcher=lambda *a, **kw: None)


def _make_backed_fake_tensors(*shapes):
    """Create FakeTensors with backed symbolic sizes from an outer ShapeEnv.

    Uses DimDynamic.DYNAMIC to force all dimensions to be symbolic,
    matching the behavior of make_fx(tracing_mode="symbolic").
    """
    shape_env = ShapeEnv()
    mode = FakeTensorMode(shape_env=shape_env)
    tensors = []
    with mode:
        for shape in shapes:
            sym_sizes = []
            for j, val in enumerate(shape):
                source = torch._dynamo.source.TensorPropertySource(
                    torch._dynamo.source.ConstantSource(f"t{len(tensors)}"),
                    torch._dynamo.source.TensorProperty.SIZE,
                    j,
                )
                sym = shape_env.create_symbol(
                    val, source, dynamic_dim=DimDynamic.DYNAMIC
                )
                sym_sizes.append(
                    shape_env.create_symintnode(sym, hint=val, source=source)
                )
            tensors.append(
                torch.empty(sym_sizes, dtype=torch.float16, device=torch.device("cpu"))
            )
    return tensors, mode


class TestInferFakeImpl(TestCase):
    @skipIfRefEager("compile_config requires host_function")
    @skipIfPallas("fake launcher incompatible with output-only return capture")
    def test_static_shapes(self):
        k = helion.kernel(static_shapes=True, autotune_effort="none")(_k_add)
        x, y, mode = _make_fake_tensors((4, 8))
        with mode:
            result = _bind_and_run_fake(k, x, y)
            self.assertEqual(result.shape, x.shape)
            self.assertEqual(result.dtype, x.dtype)

    @skipIfRefEager("compile_config requires host_function")
    @skipIfPallas("fake launcher incompatible with output-only return capture")
    def test_unbacked_symints(self):
        k = helion.kernel(static_shapes=False, autotune_effort="none")(_k_add)
        x, y, mode = _make_fake_tensors((4, 8))
        with mode:
            result = _bind_and_run_fake(k, x, y)
            self.assertEqual(result.shape, x.shape)
            self.assertEqual(result.dtype, x.dtype)

    @skipIfRefEager("compile_config requires host_function")
    @skipIfPallas("fake launcher incompatible with output-only return capture")
    def test_backed_symints(self):
        k = helion.kernel(static_shapes=False, autotune_effort="none")(_k_add)
        (x, y), mode = _make_backed_fake_tensors((7, 13), (7, 13))
        with mode:
            result = _bind_and_run_fake(k, x, y)
            self.assertEqual(result.shape, x.shape)
            self.assertEqual(result.dtype, x.dtype)

    @skipIfRefEager("compile_config requires host_function")
    @skipIfPallas("fake launcher incompatible with output-only return capture")
    def test_backed_symints_shared_dim(self):
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def k_square(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile] + 1.0
            return out

        (x,), mode = _make_backed_fake_tensors((8, 8))
        with mode:
            bound = k_square.bind((x,))
            cfg = bound.config_spec.default_config()
            compiled = bound.compile_config(cfg)
            result = compiled(x, _launcher=lambda *a, **kw: None)
            self.assertEqual(result.shape, x.shape)

    @skipIfRefEager("infer_output_spec requires host_function")
    def test_infer_output_spec_remaps_symbols(self):
        k = helion.kernel(static_shapes=False, autotune_effort="none")(_k_add)
        (x, y), mode = _make_backed_fake_tensors((7, 13), (7, 13))
        with mode:
            spec = infer_output_spec(k, (x, y))
        leaf_specs = spec["leaf_specs"]
        self.assertEqual(len(leaf_specs), 1)
        out_shape = leaf_specs[0]["shape"]
        # Output shape should reference the outer (caller's) SymInts,
        # not helion's internal ones.
        for out_s, inp_s in zip(out_shape, x.shape, strict=True):
            if isinstance(inp_s, torch.SymInt):
                self.assertIsInstance(out_s, torch.SymInt)
                self.assertIs(out_s.node.shape_env, inp_s.node.shape_env)

    @skipIfRefEager("infer_output_spec requires host_function")
    def test_the_spec_differs_with_the_configs_and_settings(self):
        defaults = {
            "autotune_config_overrides": {},
            "autotune_effort": "quick",
            "autotune_force_persistent": False,
            "fast_math": False,
            "force_autotune": False,
        }

        def spec(**options):
            kernel = helion.kernel(_k_add, static_shapes=True, **defaults | options)
            x = torch.zeros(8, 8)
            return infer_output_spec(kernel, (x, x))

        def check(atol):
            return helion.autotuner.AccuracyCheck(atol=atol, rtol=0.0)

        def tuner(*args, **kwargs):
            raise NotImplementedError

        a, b = helion.Config(block_sizes=[2, 4]), helion.Config(block_sizes=[4, 4])
        specs = [
            spec(),
            spec(config=a),
            spec(config=b),
            spec(configs=[a, b]),
            spec(configs=[b, a]),
            spec(autotune_config_overrides={"block_sizes": [2, 4]}),
            spec(autotune_effort="none"),
            spec(autotune_force_persistent=True),
            spec(autotune_baseline_accuracy_check_fn=check(1e-2)),
            spec(autotune_baseline_accuracy_check_fn=check(1e-3)),
            spec(config=a, autotuner_fn=tuner),
            spec(fast_math=True),
        ]
        for variable in (
            "HELION_AOT_MODE",
            "HELION_CUTE_FLASH_E2E_OFFSET",
            "HELION_DISABLE_HOIST_RECIP",
        ):
            with patch.dict(os.environ, {variable: "this test's"}):
                specs.append(spec())
        with patch.object(config_digest, "helion_key", lambda: "another Helion"):
            specs.append(spec())
        for i, one in enumerate(specs):
            assert all(one != other for other in specs[:i])

    @skipIfRefEager("infer_output_spec requires host_function")
    def test_the_spec_is_the_same_in_every_process(self):
        def spec(kernel):
            x = torch.zeros(8, 8)
            return infer_output_spec(kernel, (x, x))

        def kernel(config=None, **settings):
            return helion.kernel(
                _k_add,
                static_shapes=True,
                config=config,
                force_autotune=False,
                **settings,
            )

        def of_options(**options):
            return spec(kernel(helion.Config(**options)))

        # Another seed, and an equal check.
        one, other = (
            kernel(
                autotune_random_seed=seed,
                autotune_baseline_accuracy_check_fn=helion.autotuner.AccuracyCheck(
                    atol=1e-2, rtol=0.0
                ),
            )
            for seed in range(2)
        )
        assert spec(one) == spec(other)
        # A search can change these.
        one.settings.autotune_precompile = None
        one.settings.autotune_compile_timeout += 1
        one.settings.autotune_benchmark_subprocess = False
        assert spec(one) == spec(other)
        # The same config, with its options in another order.
        options = [("block_sizes", [np.int64(4), 4]), ("num_warps", np.int64(4))]
        one, other = (
            helion.Config.from_dict(dict(o)) for o in (options, options[::-1])
        )
        assert spec(kernel(one)) == spec(kernel(other))
        # Each made twice, as by two processes.
        specs = [
            [
                of_options(num_warps=_Warps.TWO),
                of_options(num_warps=_Warps.FOUR),
                of_options(pid_type=np.str_("flat")),
                of_options(block_sizes=torch.Size([2, 4])),
                of_options(factor=math.nan),
                of_options(factor=-math.nan),
                of_options(factor=np.int8(0)),
                of_options(factor=np.int16(0)),
                of_options(factor={2: "a", 4: "b"}),
                of_options(factor={4: "b", 2: "a"}),
            ]
            for _ in range(2)
        ]
        assert specs[0] == specs[1]
        assert all(one not in specs[0][:i] for i, one in enumerate(specs[0]))

    @pytest.mark.cpu_only
    def test_an_unknown_setting_counts_by_whether_there_is_one(self):
        def digest(**options):
            defaults = {"autotune_effort": "quick", "force_autotune": False}
            kernel = helion.kernel(_k_add, **defaults | options)
            return config_digest.configs_and_settings(kernel)

        a, b = helion.Config(num_warps=2), helion.Config(num_warps=4)
        check = helion.autotuner.AccuracyCheck(atol=1e-2, rtol=0.0)
        for name, one, other in (
            ("autotune_baseline_fn", torch.add, torch.sub),
            ("autotune_baseline_accuracy_check_fn", check.__call__, lambda a, b: None),
            ("autotune_seed_configs", UserList([a]), UserList([b])),
        ):
            one, other = {name: one}, {name: other}
            for configs in (None, [a, b]):
                assert digest(**one, configs=configs) == digest(
                    **other, configs=configs
                )
                assert digest(**one, configs=configs) != digest(configs=configs)
            if name != "autotune_seed_configs":
                # Nothing calls it.
                assert digest(**one, config=a) == digest(config=a)
        assert digest(autotune_baseline_accuracy_check_fn=check, config=a) == digest(
            config=a
        )

    @pytest.mark.cpu_only
    def test_prewarmed_graph_with_callback_state(self):
        def digest(allowed):
            device = torch.device("cpu")
            scale = functools.partial(max, float("-inf"))

            def keep(config):
                return config if config["num_warps"] in allowed else None

            def time(fns, **kwargs):
                return [scale(_Warps.TWO) for fn in fns if device.type == "cpu"]

            kernel = helion.kernel(
                _k_add,
                autotune_effort="quick",
                force_autotune=False,
                autotune_config_filter=keep,
                autotune_benchmark_fn=time,
            )
            return config_digest.configs_and_settings(kernel)

        for kind in (set, frozenset):
            warm = digest(kind([_Warps.TWO]))
            with patch.dict(os.environ, {"HELION_DISALLOW_AUTOTUNING": "1"}):
                assert digest(kind([_Warps.TWO])) == warm
                assert digest(kind([_Warps.FOUR])) != warm

    @pytest.mark.cpu_only
    def test_search_callbacks_partition_compiled_functions(self):
        a, b = helion.Config(num_warps=2), helion.Config(num_warps=4)

        def digest(warps, scale, **options):
            kernel = helion.kernel(
                _k_add,
                autotune_effort="quick",
                force_autotune=False,
                autotune_config_filter=lambda c: c if c["num_warps"] == warps else None,
                autotune_benchmark_fn=lambda *args: [scale],
                **options,
            )
            return config_digest.configs_and_settings(kernel)

        for configs in (None, [a, b]):
            first = digest(2, 1, configs=configs)
            assert first == digest(2, 1, configs=configs)
            assert first != digest(4, 1, configs=configs)
            assert first != digest(2, 2, configs=configs)
        opaque = object()
        assert digest(opaque, 1) != digest(opaque, 1)
        # Fixed configs run without either callback.
        fixed = helion.kernel(
            _k_add, config=a, autotune_effort="quick", force_autotune=False
        )
        assert digest(2, 1, config=a) == config_digest.configs_and_settings(fixed)

    def test_what_only_logs_is_not_in_the_digest(self):
        def digest(**settings):
            settings |= {"autotune_effort": "quick", "ref_mode": helion.RefMode.OFF}
            return config_digest.configs_and_settings(helion.kernel(_k_add, **settings))

        for name, one, other in (
            ("autotune_log", "job_1.csv", "job_2.csv"),
            ("autotune_log_details", False, True),
            ("autotune_log_level", 0, 20),
            ("autotune_log_search_space", False, True),
            ("autotune_log_search_space_path", "job_1.json", "job_2.json"),
            ("autotune_log_search_space_verbose", False, True),
            ("autotune_progress_bar", False, True),
            ("print_output_code", False, True),
            ("print_repro", False, True),
        ):
            assert digest(**{name: one}) == digest(**{name: other}), name

        def digest_under(name, value):
            with patch.dict(os.environ, {name: value}):
                return digest()

        for name in (
            "HELION_AOT_VERBOSE",
            "HELION_AUTOTUNER_TRITON_FAILURE_DUMP_DIR",
            "HELION_CUTE_LAUNCH_SHAPE_LOG",
            "HELION_DISABLE_MERGE_VLOOPS",
        ):
            assert digest_under(name, "1") == digest_under(name, "2"), name
        name = "HELION_CUTE_MMA_IMPL"
        assert digest_under(name, "1") != digest_under(name, "2")

    def test_an_object_in_a_config_is_for_one_compile(self):
        class Auto(enum.Enum):
            AUTO = "auto"

            def __index__(self):
                return 2

        class AutoStr(str, enum.Enum):
            AUTO = "auto"

            def __index__(self):
                return 2

        with_itself = helion.Config(num_warps=2)
        with_itself.config["factor"] = [with_itself]
        for config in (
            helion.Config(factor=object()),
            helion.Config(num_warps=Auto.AUTO),
            helion.Config(num_warps=AutoStr.AUTO),
            helion.Config(block_sizes=_Sizes([2, 4])),
            helion.Config(num_warps=_Count(2)),
            with_itself,
        ):
            kernel = helion.kernel(_k_add, config=config, force_autotune=False)
            digests = [config_digest.configs_and_settings(kernel) for _ in range(2)]
            assert digests[0] != digests[1]

        # Among the settings it counts as one, and what is beside it by its value. So does
        # a value of a subclass.
        def digest(**overrides):
            precision = overrides.pop("precision", "tf32")
            as_mapping = overrides.pop("as_mapping", dict)
            kernel = helion.kernel(
                _k_add,
                autotune_effort="quick",
                force_autotune=False,
                dot_precision=precision,
                autotune_config_overrides=as_mapping(overrides),
                autotune_seed_configs=with_itself,
            )
            return config_digest.configs_and_settings(kernel)

        settings = (
            {"num_warps": Auto.AUTO, "factor": 2},
            {"num_warps": Auto.AUTO, "factor": 3},
            {"factor": 2},
            {"num_warps": _Count(2)},
            {"num_warps": _Count(4)},
            {"block_sizes": _Sizes([2, 4])},
            {"block_sizes": _Sizes([4, 4])},
            {"as_mapping": functools.partial(defaultdict, int), "factor": 2},
            {"as_mapping": functools.partial(defaultdict, int), "factor": 3},
            {"precision": _Name("tf32")},
            {"precision": _Name("ieee")},
        )
        digests = [digest(**one) for one in settings]
        assert digests == [digest(**one) for one in settings]
        assert len(set(digests)) == len(digests)
        # An object of another class that says it is an int counts as an object.
        claims_int = NonCallableMagicMock(spec=int)
        assert digest(num_warps=claims_int) == digest(num_warps=Auto.AUTO)

    @skipIfRefEager("infer_output_spec requires host_function")
    def test_no_process_finds_the_code_of_a_config_that_was_set(self):
        x = torch.zeros(8, 8)
        a, b = helion.Config(block_sizes=[2, 4]), helion.Config(block_sizes=[4, 4])

        def is_shared(kernel):
            specs = [infer_output_spec(kernel, (x, x)) for _ in range(2)]
            return specs[0] == specs[1]

        with (
            cpu_render_target(),
            patch.object(BoundKernel, "compile_config", lambda *_: lambda *_: None),
        ):
            for configs in ([a], [a, b], None):
                kernel = helion.kernel(
                    _k_add,
                    static_shapes=True,
                    configs=configs,
                    autotune_effort="quick",
                    force_autotune=False,
                )
                bound = kernel.bind((x, x))
                spec = infer_output_spec(kernel, (x, x))

                def search(*args, bound=bound, **kwargs):
                    # As a tuner of the user may try a config.
                    bound.set_config(a)
                    return b

                with patch.object(bound.env.backend, "autotune", search):
                    # The call runs the kernel's own config, or the one that is faster.
                    kernel(x, x)
                    assert bound._config is not None
                    assert infer_output_spec(kernel, (x, x)) == spec
                    bound.set_config(b)
                    assert not is_shared(kernel)
                    # What the search finds takes its place.
                    bound.autotune((x, x), force=False)
                    assert infer_output_spec(kernel, (x, x)) == spec
                    # This search sets the given configs aside, if there are any.
                    bound.autotune((x, x), force=True)
                    assert is_shared(kernel) == (configs is None)

                # Another thread's, while a first call looks for a config.
                kernel.reset()
                bound = kernel.bind((x, x))

                def set_meanwhile(bound=bound):
                    bound.set_config(b)
                    return None, False

                with patch.object(bound, "_retained_fresh_selection", set_meanwhile):
                    kernel(x, x)
                assert not is_shared(kernel)

    @skipIfRefEager("infer_output_spec requires host_function")
    def test_infer_output_spec_multi_output(self):
        k = helion.kernel(static_shapes=False, autotune_effort="none")(_k_add_scale)
        (x, y), mode = _make_backed_fake_tensors((7, 13), (7, 13))
        with mode:
            spec = infer_output_spec(k, (x, y, 0.5))
        leaf_specs = spec["leaf_specs"]
        # _k_add_scale returns (tensor, int, tensor) -> 3 leaves
        self.assertEqual(len(leaf_specs), 3)
        self.assertEqual(leaf_specs[0]["type"], "tensor")
        self.assertEqual(leaf_specs[1]["type"], "scalar")
        self.assertEqual(leaf_specs[1]["scalar_value"], 42)
        self.assertEqual(leaf_specs[2]["type"], "tensor")
        # Both output tensors should have shapes remapped to outer symbols
        for spec_entry in [leaf_specs[0], leaf_specs[2]]:
            for out_s, inp_s in zip(spec_entry["shape"], x.shape, strict=True):
                if isinstance(inp_s, torch.SymInt):
                    self.assertIsInstance(out_s, torch.SymInt)
                    self.assertIs(out_s.node.shape_env, inp_s.node.shape_env)
