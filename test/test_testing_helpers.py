"""Tests of the shared test helpers in ``helion._testing``."""

from __future__ import annotations

import ctypes
import dataclasses
import decimal
import errno
import functools
import inspect
import itertools
import json
import mmap
import os
from pathlib import Path
import runpy
import shutil
import sys
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import SkipTest
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion import _compat
from helion import _hardware
from helion._compiler.compile_environment import shape_env_var_hints
from helion._compiler.cute.autotune.search_surface import CuteSearchSurface
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.target_facts import B200
from helion._compiler.triton.backend import TritonBackend
from helion._testing import cpu_render_target
from helion._testing import cuda_page_touch
from helion._testing import default_cute_mma_support
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import pairwise
from helion._testing import patch_target_facts
from helion._testing import sharding
from helion._testing.cute_codegen import CpuRefMode
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.sharding import MIN_WEIGHT
from helion._testing.sharding import assign_shards
from helion._testing.sharding import load_durations
from helion._testing.sharding import shard_loads
from helion.autotuner import config_spec
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.search_surface import BackendSearchSurface
import helion.language as hl

if TYPE_CHECKING:
    from helion._compiler.backend import Backend

pytestmark = pytest.mark.cpu_only


def test_generated_module_reloads_equal_length_source(tmp_path):
    path = tmp_path / "decimal.py"
    # A test can render two specializations to the same file within
    # one clock tick. Triton reads the source of the loaded function.
    with patch.dict(sys.modules):
        for value in (0, 1, 0):
            source = f"def kernel():\n    return {value}\n"
            path.write_text(source)
            os.utime(path, (1_700_000_000, 1_700_000_000))
            module = load_generated_module(path)
            assert module.kernel() == value
            assert inspect.getsource(module.kernel) == source
            assert sys.modules[module.__name__] is module
            assert sys.modules["decimal"] is decimal


@onlyBackends(["cute"])
def test_direct_cute_config_uses_the_scoped_target() -> None:
    probe = _compat.target_device_capability
    sm_probe = config_spec.device_num_sm
    with (
        patch.object(_compat, "target_device_capability", return_value=(9, 0)),
        patch.object(config_spec, "device_num_sm", return_value=120),
    ):
        with cpu_render_target(capability=(10, 3), num_sm=148):
            outer = ConfigSpec(backend=CuteBackend())
            assert (outer.target_device_capability, outer.num_sm) == ((10, 3), 148)
            with patch_target_facts(capability=None, num_sm=17):
                inner = ConfigSpec(backend=CuteBackend())
                assert (inner.target_device_capability, inner.num_sm) == (None, 17)
            restored = ConfigSpec(backend=CuteBackend())
            assert (restored.target_device_capability, restored.num_sm) == (
                (10, 3),
                148,
            )
        external = ConfigSpec(backend=CuteBackend())
        assert (external.target_device_capability, external.num_sm) == ((9, 0), 120)
    assert _compat.target_device_capability is probe
    assert config_spec.device_num_sm is sm_probe


@pytest.mark.parametrize("backend", [TritonBackend, CuteBackend])
def test_descriptor_choices_follow_the_bound_gpu(backend: type[Backend]) -> None:
    # Simulate two devices on opposite sides of the SM90 boundary.
    # Keep the other GPU current throughout construction and validation.
    capabilities = [(8, 0), (10, 0)]
    with (
        patch.object(_compat, "_supports_tensor_descriptor", return_value=True),
        patch.object(config_spec, "get_num_xcd", return_value=1),
        patch.object(torch.cuda, "current_device", return_value=0) as current,
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(
            _compat, "_target_device_capability", side_effect=capabilities.__getitem__
        ),
    ):
        for ordinal in (1, 0):
            current.return_value = 1 - ordinal
            implicit = ConfigSpec(
                backend=backend(), device=torch.device("cuda", ordinal), num_sm=128
            )
            spec = ConfigSpec(
                backend=backend(),
                device=torch.device("cuda", ordinal),
                target_device_capability=capabilities[ordinal],
                num_sm=128,
            )
            expected = ordinal == 1
            assert implicit.target_device_capability == capabilities[ordinal]
            assert implicit.tensor_descriptor_supported == expected
            assert _compat.supports_tensor_descriptor() != expected
            for choices in (
                spec.indexing.inner.choices,
                spec.atomic_indexing.inner.choices,
                spec.prefetch_indexing.inner.choices,
                spec.valid_indexing_types(),
                spec.valid_atomic_indexing_types(),
                spec.valid_prefetch_indexing_types(),
            ):
                assert ("tensor_descriptor" in choices) == expected
            spec.epilogue_subtile_candidate_enabled = True
            spec.configure_epilogue_subtile_autotune(
                [torch.empty(1, 8192), torch.empty(8192, 1)]
            )
            assert spec._should_keep_epilogue_subtile_for_autotune() == expected


@pytest.mark.skipif(not _compat.triton_is_available(), reason="requires Triton")
def test_descriptor_availability_recovers_after_cuda_becomes_visible() -> None:
    import triton.language as tl

    installed = functools.cache(_compat._supports_tensor_descriptor.__wrapped__)
    with (
        patch.object(_compat, "_supports_tensor_descriptor", installed),
        patch.object(torch.version, "hip", None),
        patch.object(tl, "make_tensor_descriptor", create=True),
        patch.object(torch.xpu, "is_available", return_value=False),
        patch.object(torch.cuda, "is_available", return_value=False) as available,
        patch.object(torch.cuda, "current_device", return_value=0) as current,
        patch.object(
            _compat, "_target_device_capability", side_effect=[(10, 0), (8, 0)]
        ),
    ):
        assert not _compat.supports_tensor_descriptor()
        available.return_value = True
        assert _compat.supports_tensor_descriptor()
        current.return_value = 1
        assert not _compat.supports_tensor_descriptor()


@onlyBackends(["cute"])
def test_direct_config_uses_its_device_for_an_implicit_capability() -> None:
    b200 = torch.device("cuda:1")
    with (
        patch.object(
            _compat,
            "target_device_capability",
            side_effect=lambda device=None: (10, 0) if device == b200 else (9, 0),
        ) as probe,
        patch.object(
            config_spec,
            "device_num_sm",
            side_effect=lambda device: 148 if device == b200 else 120,
        ),
    ):
        backend = CuteBackend()
        current = ConfigSpec(backend=backend)
        requested = ConfigSpec(backend=backend, device=b200)
        assert (current.target_device_capability, current.num_sm) == ((9, 0), 120)
        assert (requested.target_device_capability, requested.num_sm) == ((10, 0), 148)
        probe.reset_mock()
        unknown = ConfigSpec(
            backend=backend, device=b200, target_device_capability=None
        )
        explicit = ConfigSpec(
            backend=backend, device=b200, target_device_capability=(8, 0)
        )
        assert (unknown.target_device_capability, unknown.num_sm) == (None, 148)
        assert explicit.target_device_capability == (8, 0)
        probe.assert_not_called()


@onlyBackends(["cute"])
def test_unavailable_cuda_skips_cold_and_warm_indexed_capability_caches() -> None:
    # A fresh instance of the actual indexed cache leaves other tests' state
    # alone and makes the cold-to-warm transition deterministic.
    cached = functools.cache(_compat._target_device_capability.__wrapped__)
    device = torch.device("cuda:0")
    backend = CuteBackend()
    with (
        patch.object(_compat, "_target_device_capability", cached),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(
            torch.cuda, "get_device_capability", return_value=(10, 0)
        ) as hardware,
    ):
        for start_size in (0, 1):
            before = cached.cache_info()
            assert before.currsize == start_size
            with mock_cuda_unavailable():
                direct = ConfigSpec(backend=backend, device=device, num_sm=148)
                assert direct.target_device_capability is None
            assert cached.cache_info() == before
            assert _compat.target_device_capability(device) == (10, 0)
        hardware.assert_called_once_with(0)

        # Explicit test models are above the raw cache, so an outer model
        # remains effective inside the CUDA-denied renderer.
        with patch_target_facts(capability=(9, 0)), mock_cuda_unavailable():
            assert ConfigSpec(
                backend=backend, device=device
            ).target_device_capability == (9, 0)


def test_indexed_capability_retries_after_cuda_becomes_visible() -> None:
    cached = functools.cache(_compat._target_device_capability.__wrapped__)
    device = torch.device("cuda:0")
    with (
        patch.object(_compat, "_target_device_capability", cached),
        patch.object(torch.cuda, "is_available", return_value=False) as visible,
        patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)) as read,
    ):
        assert _compat.target_device_capability(device) is None
        assert cached.cache_info().currsize == 0
        read.assert_not_called()

        visible.return_value = True
        assert _compat.target_device_capability(device) == (10, 0)
        visible.reset_mock()
        assert _compat.target_device_capability(device) == (10, 0)
        visible.assert_not_called()
        read.assert_called_once_with(0)
        assert cached.cache_info().hits == 1


@pytest.mark.parametrize("backend_type", [TritonBackend, CuteBackend])
def test_direct_config_handles_only_an_unavailable_cuda_ordinal(
    backend_type: type[Backend],
) -> None:
    # Exercise Torch's actual get_device_capability -> get_device_properties
    # validation with one visible ordinal; only device discovery is simulated.
    cached = functools.cache(_compat._target_device_capability.__wrapped__)
    backend = backend_type()
    device = torch.device("cuda:1")
    with (
        mock_cuda_unavailable(),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(_compat, "_target_device_capability", cached),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(config_spec, "get_num_xcd", return_value=1),
        patch.object(torch.cuda, "_lazy_init"),
        patch.object(torch.cuda, "device_count", return_value=1) as count,
        patch.object(
            torch.cuda,
            "_get_device_properties",
            create=True,
            return_value=SimpleNamespace(major=10, minor=0),
        ) as properties,
    ):

        def capability() -> tuple[int, int] | None:
            return ConfigSpec(
                backend=backend, device=device, num_sm=1
            ).target_device_capability

        assert capability() is None
        assert cached.cache_info().currsize == 0
        properties.assert_not_called()
        with patch_target_facts(capability=(9, 0)):
            assert capability() == (9, 0)
        assert ConfigSpec(
            backend=backend, device=device, num_sm=1, target_device_capability=(8, 0)
        ).target_device_capability == (8, 0)

        count.return_value = 2
        assert capability() == (10, 0)
        before = count.call_count
        assert capability() == (10, 0)
        assert count.call_count == before
        properties.assert_called_once_with(1)

        for available, error in (
            (1, AssertionError("unrelated assertion")),
            (2, AssertionError("Invalid device id")),
            (1, RuntimeError("driver failed")),
        ):
            count.return_value = available
            with (
                patch.object(
                    _compat,
                    "target_device_capability",
                    side_effect=error,
                ),
                pytest.raises(type(error), match=str(error)),
            ):
                capability()


@onlyBackends(["cute"])
def test_direct_config_keeps_legacy_capability_hook() -> None:
    class PluginSurface(BackendSearchSurface):
        def default_target_device_capability(self) -> tuple[int, int]:
            return (7, 0)

    class SpecializedSurface(CuteSearchSurface):
        def default_target_device_capability(self) -> tuple[int, int]:
            return (8, 0)

    backend = CuteBackend()
    with patch_target_facts(capability=(10, 0), num_sm=148):
        for surface, expected in (
            (PluginSurface(), (7, 0)),
            (SpecializedSurface(), (8, 0)),
        ):
            with patch.object(backend, "config_spec_extension", return_value=surface):
                assert ConfigSpec(backend=backend).target_device_capability == expected
                assert (
                    ConfigSpec(
                        backend=backend, device=torch.device("cuda:1")
                    ).target_device_capability
                    == expected
                )
        with patch.object(
            CuteSearchSurface, "default_target_device_capability", lambda self: (8, 9)
        ):
            assert ConfigSpec(
                backend=backend, device=torch.device("cuda:1")
            ).target_device_capability == (8, 9)


@onlyBackends(["triton", "cute"])
def test_cpu_render_target_constructs_cache_without_host_cuda_runtime(monkeypatch):
    @helion.kernel()
    def pointwise(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    args = (torch.empty(8),)
    with cpu_render_target():
        assert not torch.cuda.is_available()
        bound = cpu_bind(pointwise, args)
        with (
            patch(
                "helion.autotuner.local_cache.extract_device",
                return_value=torch.device("cuda:0"),
            ),
            patch(
                "helion.autotuner.local_cache.get_device_name",
                return_value=B200.hardware_name,
            ),
            patch("torch.cuda.is_available", return_value=True),
        ):
            cache = LocalAutotuneCache(BaseSearch(bound, args))
        assert cache.key.runtime_name == B200.runtime_version
        assert cache.key.hardware == B200.hardware_name
    assert torch.version.cuda is None and torch.version.hip is None


@pytest.mark.parametrize("mock_cuda", [True, False])
@pytest.mark.parametrize("host_cached", [False, True])
def test_cpu_render_target_leaves_the_launch_option_cache_alone(
    mock_cuda: bool, host_cached: bool
) -> None:
    # Under the B200 model the probe answers for CUDA, whether or not the
    # host's options are cached already; a later kernel on the host (a ROCm
    # one, say) must still get the host's options.
    probe = _compat._supported_launch_options
    host = probe.__wrapped__(_compat._triton_launch_backend())
    probe.cache_clear()
    try:
        if host_cached:
            _compat.supported_launch_options()
        with cpu_render_target(mock_cuda=mock_cuda):
            assert torch.version.hip is None
            assert _compat.supported_launch_options() == probe.__wrapped__(
                _compat._triton_launch_backend()
            )
        assert probe.cache_info().currsize == int(host_cached)
        assert _compat.supported_launch_options() == host
    finally:
        probe.cache_clear()


@onlyBackends(["cute"])
def test_a_fake_device_traces_the_inputs_that_a_bind_on_the_device_makes() -> None:
    """``fake_device_sm_count`` traces the CPU arguments as tensors of
    ``cuda:0`` (``device_inputs``), each the tensor that a bind on the device
    makes. A copy of the compiler's tensor was another input to it: one
    tensor passed as two arguments rendered as two inputs."""

    def doubled(result: torch.Tensor, x: torch.Tensor) -> None:
        num_tokens, hidden = x.shape
        for tile_m in hl.tile(num_tokens, block_size=1):
            for tile_n in hl.tile(hidden):
                result[tile_m, tile_n] = x[tile_m, tile_n] * 2.0

    dynamic = helion.kernel(doubled, backend="cute", static_shapes=False)
    static = helion.kernel(doubled, backend="cute", static_shapes=True)
    x = torch.zeros(8, 64)
    with cpu_render_target(
        mma_support=default_cute_mma_support(), fake_device_sm_count=B200.num_sm
    ):
        bound = dynamic.bind((x, x))
        config = bound.config_spec.default_config()
        code = bound.to_code(config, output_origin_lines=False)
        (fake,) = bound.env.input_sources
        # Views of one storage still share it.
        first, second = dynamic.bind((x[:4], x[4:])).env.input_sources
        # A static-shape kernel gets a tensor for every argument.
        made = list(static.bind((x, x)).env.input_sources)
    assert "def _helion_doubled(result, hidden):" in code
    assert "_launcher(_helion_doubled, (num_tokens,), result, hidden," in code
    assert first.untyped_storage()._cdata == second.untyped_storage()._cdata
    assert len(made) == 2
    for tensor in (fake, first, second, *made):
        assert tensor.device == torch.device("cuda:0")
        # The device's dispatch keys, not only its name: autocast and the
        # like route by them.
        assert "AutocastCUDA" in str(torch._C._dispatch_keys(tensor))


@onlyBackends(["cute"])
def test_moving_a_proof_view_to_the_fake_device_keeps_its_offset() -> None:
    with cpu_render_target(fake_device_sm_count=B200.num_sm), FakeTensorMode():
        sliced = torch.empty(20)[4:].view(4, 4)
        resident = CuteBackend.normalize_input_fake_tensor(CuteBackend(), sliced)
        assert resident.device == torch.device("cuda:0")
        assert resident.storage_offset() == 4
        assert resident.stride() == sliced.stride()


@onlyBackends(["cute"])
def test_a_fake_device_gives_a_scalar_input_no_value() -> None:
    """torch's converter gives a 0-D integer argument on the CPU a symbol for
    its value, which the tensor answers ``item()`` with. It asks the argument
    itself where it is, and an argument on the device gets neither: so the
    input of a render gets neither."""

    def scaled(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] * 2.0
        return out

    def scalar_input(dtype: torch.dtype) -> tuple[object, set[str]]:
        # A kernel of its own: no bind is answered with an earlier one.
        kernel = helion.kernel(scaled, backend="cute", static_shapes=False)
        bound = kernel.bind((torch.zeros(64), torch.tensor(7, dtype=dtype)))
        fake = bound.fake_args[1]
        assert isinstance(fake, FakeTensor)
        return fake.item_memo, set(map(str, shape_env_var_hints(bound.env.shape_env)))

    with cpu_render_target():
        memo, with_value = scalar_input(torch.int64)
    # What the converter makes of the CPU argument, without a fake device.
    assert memo is not None and str(memo) in with_value
    with cpu_render_target(fake_device_sm_count=B200.num_sm):
        memos, symbols = zip(
            *map(
                scalar_input, (torch.int64, torch.int32, torch.float64, torch.float32)
            ),
            strict=True,
        )
    assert memos == (None, None, None, None)
    # A float32 argument has no such symbol on any device: nor have the others.
    assert symbols[0] == symbols[1] == symbols[2] == symbols[3]
    assert symbols[0] == with_value - {str(memo)}


def test_patch_target_runtime_versions_restore_nested_models(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "host-cuda")
    monkeypatch.setattr(torch.version, "hip", "host-hip")
    cuda = dataclasses.replace(B200.hardware_info(), runtime_version="modeled-cuda")
    hip = dataclasses.replace(
        cuda,
        device_kind="rocm",
        hardware_name="AMD Instinct MI350X",
        compute_capability="gfx950",
        runtime_version="modeled-hip",
    )
    with patch_target_facts(hardware=cuda, is_hip=False):
        assert (torch.version.cuda, torch.version.hip) == ("modeled-cuda", None)
        with (
            pytest.raises(RuntimeError, match="leave nested model"),
            patch_target_facts(hardware=hip, is_hip=True),
        ):
            assert (torch.version.cuda, torch.version.hip) == (None, "modeled-hip")
            assert _hardware.get_hardware_info() is hip
            assert _compat.is_hip()
            raise RuntimeError("leave nested model")
        assert (torch.version.cuda, torch.version.hip) == ("modeled-cuda", None)
        assert _hardware.get_hardware_info() is cuda
        assert not _compat.is_hip()
    assert (torch.version.cuda, torch.version.hip) == ("host-cuda", "host-hip")


def test_tcgen05_target_models_runtime_and_restores_nested_contexts(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "host-hip")
    expected = (B200.runtime_version, None)
    with tcgen05_target():
        assert (torch.version.cuda, torch.version.hip) == expected
        with pytest.raises(RuntimeError, match="leave tcgen05 model"), tcgen05_target():
            assert (torch.version.cuda, torch.version.hip) == expected
            raise RuntimeError("leave tcgen05 model")
        assert (torch.version.cuda, torch.version.hip) == expected
    assert (torch.version.cuda, torch.version.hip) == (None, "host-hip")


@pytest.mark.parametrize("device_kind,is_hip", [("cuda", True), ("rocm", False)])
def test_patch_target_runtime_versions_reject_inconsistent_models(device_kind, is_hip):
    outer = dataclasses.replace(B200.hardware_info(), runtime_version="outer-cuda")
    inconsistent = dataclasses.replace(outer, device_kind=device_kind)
    with patch_target_facts(hardware=outer, is_hip=False):
        with (
            pytest.raises(
                AssertionError, match="is_hip must match hardware.device_kind"
            ),
            patch_target_facts(hardware=inconsistent, is_hip=is_hip),
        ):
            pass
        assert _hardware.get_hardware_info() is outer
        assert not _compat.is_hip()
        assert (torch.version.cuda, torch.version.hip) == ("outer-cuda", None)


def test_patch_target_runtime_versions_leave_unspecified_models_untouched(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "host-hip")
    hardware = B200.hardware_info()

    def uncalled_probe(*args):
        raise AssertionError("an opaque hardware probe must not be evaluated")

    with patch_target_facts(hardware=uncalled_probe, is_hip=False):
        assert (torch.version.cuda, torch.version.hip) == (None, "host-hip")
    with patch_target_facts(hardware=hardware):
        assert (torch.version.cuda, torch.version.hip) == (None, "host-hip")


def test_import_path_supports_dataclass_annotations_and_cached_defaults(tmp_path):
    path = tmp_path / "helper_dataclass.py"
    name = "helion._testing.helper_dataclass"
    path.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from dataclasses import dataclass, fields
            from typing import ClassVar

            @dataclass(slots=True)
            class Defaults:
                marker: ClassVar[int] = 7
                scale: float = -0.0

            default = Defaults()
            def call(value=default):
                return value
            """
        )
    )
    try:
        module = import_path(path)
        assert [field.name for field in module.fields(module.Defaults)] == ["scale"]
        assert module.call() is module.default
        assert module.call().scale.hex() == (-0.0).hex()
        assert import_path(path) is module
        assert sys.modules[name] is module
    finally:
        sys.modules.pop(name, None)


def test_import_path_failed_execution_does_not_publish_partial_module(tmp_path):
    path = tmp_path / "helper_failed_import.py"
    name = "helion._testing.helper_failed_import"
    path.write_text(
        "import sys\n"
        "published_during_execution = sys.modules[__name__]\n"
        "raise RuntimeError('failed during execution')\n"
    )
    try:
        with pytest.raises(RuntimeError, match="failed during execution"):
            import_path(path)
        assert name not in sys.modules
        path.write_text("value = 2\n")
        assert import_path(path).value == 2
    finally:
        sys.modules.pop(name, None)


def _assert_all_pairs_covered(rows: list[tuple[object, ...]], **axes: tuple) -> None:
    names = list(axes)
    for i, j in itertools.combinations(range(len(names)), 2):
        seen = {(row[i], row[j]) for row in rows}
        assert seen == set(itertools.product(axes[names[i]], axes[names[j]]))


def test_pairwise_covers_every_pair_of_eight_flags() -> None:
    flags = {f"flag{i}": (False, True) for i in range(8)}
    rows = pairwise(**flags)
    _assert_all_pairs_covered(rows, **flags)
    assert len(rows) == 9  # a full product would be 256 rows


def test_pairwise_mixes_axis_sizes_and_keeps_axis_order() -> None:
    axes = {
        "dtype": ("f16", "bf16", "f32"),
        "lanes": (1, 2, 4),
        "largest": (True, False),
    }
    rows = pairwise(**axes)
    _assert_all_pairs_covered(rows, **axes)
    assert len(rows) == 9
    assert all(
        row[0] in axes["dtype"]
        and row[1] in axes["lanes"]
        and row[2] in axes["largest"]
        for row in rows
    )


def test_pairwise_is_deterministic() -> None:
    axes = {"a": (1, 2, 3), "b": ("x", "y"), "c": (0.5, 1.5)}
    assert pairwise(**axes) == pairwise(**axes)


def test_pairwise_single_axis_lists_every_value() -> None:
    assert pairwise(width=(16, 32, 64)) == [(16,), (32,), (64,)]


def test_pairwise_rejects_an_empty_axis() -> None:
    with pytest.raises(ValueError, match="no values"):
        pairwise(a=(1, 2), b=())


def test_assign_shards_balances_recorded_durations() -> None:
    durations = {"a": 10.0, "b": 9.0, "c": 5.0, "d": 4.0, "e": 1.0, "f": 1.0}
    assignment = assign_shards(durations, 2, durations)
    assert sorted(assignment) == sorted(durations)
    assert assignment["a"] != assignment["b"]  # the two heaviest stay apart
    assert shard_loads(assignment, 2, durations) == [15.0, 15.0]


def test_assign_shards_is_deterministic_in_module_order() -> None:
    durations = {f"m{i}": float(i % 7 + 1) for i in range(40)}
    modules = list(durations)
    forward = assign_shards(modules, 3, durations)
    backward = assign_shards(reversed(modules), 3, durations)
    assert forward == backward
    assert set(forward.values()) == {0, 1, 2}


def test_assign_shards_weighs_unrecorded_modules_as_the_median() -> None:
    durations = {"heavy": 100.0, "light1": 1.0, "light2": 1.0}
    assignment = assign_shards(
        ["heavy", "light1", "light2", "new1", "new2"], 2, durations
    )
    # The new modules weigh 1.0 (the median), so everything else fits opposite
    # the heavy module.
    assert {m for m, s in assignment.items() if s == assignment["heavy"]} == {"heavy"}


def test_assign_shards_single_shard_and_invalid_count() -> None:
    assert assign_shards(["a", "b"], 1, {}) == {"a": 0, "b": 0}
    with pytest.raises(ValueError, match="positive"):
        assign_shards(["a"], 0, {})


def test_assign_shards_counts_zero_second_modules_at_the_floor() -> None:
    durations = {"heavy": 30.0, "mid": 20.0, **{f"skipped{i}": 0.0 for i in range(20)}}
    assignment = assign_shards(durations, 2, durations)
    # Each skipped module weighs MIN_WEIGHT, so they fill the lighter shard up
    # to the heavier one and then alternate, instead of all tying onto one.
    assert shard_loads(assignment, 2, durations) == [
        30.0 + 5 * MIN_WEIGHT,
        20.0 + 15 * MIN_WEIGHT,
    ]
    assert assignment["heavy"] != assignment["mid"]


def test_recorded_shard_durations_name_existing_test_modules() -> None:
    durations = load_durations()
    assert durations, "test/shard_durations.json is missing or empty"
    root = Path(__file__).resolve().parents[1]
    missing = [m for m in durations if not (root / m).is_file()]
    assert not missing, (
        f"run scripts/shard_durations.py (without reports it drops them): {missing}"
    )
    assert all(m.startswith("test/") and m.endswith(".py") for m in durations)
    assert all(seconds >= 0 for seconds in durations.values())


@pytest.mark.parametrize("explicit_output", [False, True])
def test_shard_duration_script_uses_its_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_output: bool,
) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    (checkout / "test").mkdir()
    script = checkout / "scripts" / "shard_durations.py"
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "scripts" / script.name, script
    )
    for name in ("test_kept.py", "test_small.py", "test_measured_zero.py"):
        (checkout / "test" / name).touch()
    (checkout / "test" / "test_unreported.py").touch()
    (checkout / "test" / "test_legacy_zero.py").touch()

    # The helper is imported from another checkout. Redirect its duration path
    # to a sentinel so the regression cannot overwrite that checkout's real file.
    foreign_output = tmp_path / "installed-durations.json"
    foreign_contents = '{"test/test_unreported.py": 99.0}\n'
    foreign_output.write_text(foreign_contents)
    monkeypatch.setattr(sharding, "DURATIONS_FILE", foreign_output)
    # Keep even a mistaken cwd-relative output path inside the temporary tree.
    monkeypatch.chdir(tmp_path)

    local_output = checkout / "test" / "shard_durations.json"
    local_contents = (
        '{"test/test_kept.py": 1.0, "test/test_deleted.py": 2.0, '
        '"test/test_unreported.py": 3.0, "test/test_legacy_zero.py": 0.0}\n'
    )
    local_output.write_text(local_contents)
    output = tmp_path / "explicit.json" if explicit_output else local_output
    if explicit_output:
        output.write_text('{"test/test_unreported.py": 4.0}\n')
    report = tmp_path / "report.xml"
    report.write_text(
        '<testsuite><testcase classname="test.test_kept.TestKept" time="3.5"/>'
        '<testcase classname="test.test_small.TestSmall" time="0.004"/>'
        '<testcase classname="test.test_measured_zero.TestZero" time="0.0"/>'
        "</testsuite>"
    )
    args = [str(report)]
    if explicit_output:
        args.extend(["--output", str(output)])

    namespace = runpy.run_path(str(script))
    assert namespace["read_junit"](report, checkout) == {
        "test/test_kept.py": 3.5,
        "test/test_small.py": 0.004,
        "test/test_measured_zero.py": 0.0,
    }
    assert namespace["main"](args) == 0
    assert json.loads(output.read_text()) == {
        "test/test_kept.py": 3.5,
        "test/test_small.py": 0.1,
        "test/test_measured_zero.py": 0.0,
        "test/test_unreported.py": 4.0 if explicit_output else 3.0,
        **({} if explicit_output else {"test/test_legacy_zero.py": 0.0}),
    }
    assert foreign_output.read_text() == foreign_contents
    if explicit_output:
        assert local_output.read_text() == local_contents


def test_cpu_ref_mode_matmuls_follow_torch() -> None:
    """``CpuRefMode`` multiplies in FP32 where CPU ``torch.mm`` has no
    ``out_dtype`` (``hl.dot``'s reference path) and, as ``torch.addmm``,
    ignores the bias under a zero ``beta``, NaN included."""
    lhs = torch.randn(3, 5, dtype=torch.bfloat16)
    rhs = torch.randn(5, 2, dtype=torch.bfloat16)
    bias = torch.randn(3, 2)
    nan = torch.full((3, 2), float("nan"))
    product = lhs.float() @ rhs.float()
    scaled = 2 * product + bias
    with CpuRefMode():
        dot = torch.mm(lhs, rhs, out_dtype=torch.float32)
        plain = torch.mm(lhs, rhs)
        ignored = torch.addmm(nan, lhs, rhs, beta=0)
        added = torch.addmm(bias, lhs, rhs, alpha=2)
    assert torch.equal(dot, product)
    assert plain.dtype is torch.bfloat16
    assert torch.equal(ignored, product)
    assert torch.equal(added, scaled)


def _pagemap_opens() -> bool:
    try:
        with open("/proc/self/pagemap", "rb"):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _pagemap_opens(), reason="needs /proc/self/pagemap")
def test_page_touch_probe_reads_the_pagemap_in_pages_of_the_host() -> None:
    """``/proc/self/pagemap`` has one entry a page of the host, and that page
    is not 4 KiB everywhere: an arm64 kernel may be built for 64 KiB. A probe
    that counts 4 KiB pages there seeks sixteen times too far into the pagemap
    and reads short, which it reports as a skip, so the page-touch tests
    observed nothing on such a host."""
    page = mmap.PAGESIZE
    size = 8 * page

    def resident(address: int) -> list[bool]:
        try:
            return cuda_page_touch.cpu_resident_pages(address, size).tolist()
        except SkipTest as skip:  # the pagemap opens: the probe has to read it
            pytest.fail(f"the probe does not see this host's pages: {skip}")

    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE) as region:
        address = ctypes.addressof(ctypes.c_char.from_buffer(region))
        for index in range(8):
            region[index * page] = 1  # a write maps the page
        assert resident(address) == [True] * 8
        # What a migration to the device does to a managed page: it is unmapped.
        region.madvise(mmap.MADV_DONTNEED, 2 * page, 3 * page)
        assert resident(address) == [True, True, False, False, False, True, True, True]


class _HostDriver:
    """``cuda.bindings.driver``'s managed allocator on the CPU's own memory: an
    anonymous mapping, handed out ``offset`` bytes into a page, on a device
    that answers ``concurrent`` when asked whether it shares managed memory
    with the CPU."""

    CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    CUmemAttach_flags = SimpleNamespace(CU_MEM_ATTACH_GLOBAL=SimpleNamespace(value=1))
    CUdevice_attribute = SimpleNamespace(
        CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS="concurrent managed access"
    )
    DEVICE = "the current context's device"

    def __init__(self, offset: int, *, concurrent: int = 1) -> None:
        self.offset = offset
        self.concurrent = concurrent
        self.allocated: list[int] = []
        self.freed: list[int] = []
        # Room for a small tensor's block, its slack and two blocks of margin
        # on each side; no page of it until written.
        room = 7 * cuda_page_touch.UVM_BLOCK_BYTES
        self.mapping = mmap.mmap(-1, room, flags=mmap.MAP_PRIVATE)
        self.start = ctypes.addressof(ctypes.c_char.from_buffer(self.mapping))

    def cuCtxGetDevice(self) -> tuple[int, str]:
        return 0, self.DEVICE

    def cuDeviceGetAttribute(self, attribute: str, device: str) -> tuple[int, int]:
        assert attribute == "concurrent managed access" and device == self.DEVICE
        return 0, self.concurrent

    def cuMemAllocManaged(self, size: int, flags: int) -> tuple[int, int]:
        assert self.offset + size <= len(self.mapping)
        self.allocated.append(self.start + self.offset)
        return 0, self.start + self.offset

    def cuMemFree(self, pointer: int) -> tuple[int]:
        self.freed.append(pointer)
        return (0,)

    def take(self, address: int, pages: int) -> None:
        """What a device access does to managed pages: the CPU loses them."""
        self.mapping.madvise(
            mmap.MADV_DONTNEED, address - self.start, pages * mmap.PAGESIZE
        )


class _HostTorch:
    """``torch`` for the probe, its three device calls kept on the CPU."""

    cuda = SimpleNamespace(synchronize=lambda device: None)

    def __getattr__(self, name: str) -> object:
        return getattr(torch, name)

    @staticmethod
    def zeros(*size: int, device: str) -> torch.Tensor:
        return torch.zeros(*size)

    @staticmethod
    def as_tensor(probe: cuda_page_touch.BlockEndTensor, device: str) -> torch.Tensor:
        return torch.from_numpy(probe._host)


@pytest.mark.skipif(not _pagemap_opens(), reason="needs /proc/self/pagemap")
def test_page_touch_probe_reports_the_pages_a_device_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole probe on the CPU's own memory: a stand-in driver allocates
    from an anonymous mapping and takes pages as a device access takes managed
    ones. The probe reports the pages taken, of the tensor, behind it and in
    front of its first block, in pages of the host. A tensor of one whole
    block begins on a block's edge, and a control's read of the byte in
    front of it shows as the page in front."""
    driver = _HostDriver(0)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(cuda_page_touch, "torch", _HostTorch())
    # The probe's own device reads, one in each margin, take their pages too.
    read: list[int] = []

    def read_on_device(address: int, device: torch.device) -> None:
        read.append(address)
        driver.take(address - address % mmap.PAGESIZE, 1)  # the byte's page

    monkeypatch.setattr(cuda_page_touch, "_read_on_device", read_on_device)
    page = mmap.PAGESIZE
    block = cuda_page_touch.UVM_BLOCK_BYTES
    untouched = cuda_page_touch.PageTouches(
        tensor_pages=0,
        past_end_pages=0,
        past_end_reach=0,
        front_pages=0,
        front_reach=0,
        front_seen=True,
        behind_seen=True,
    )
    try:
        with cuda_page_touch.tensor_at_block_end((4, 128)) as probe:
            # One block of margin on each side: the reads are the first page
            # of the block in front of the tensor's and the last page of the
            # block behind it.
            assert probe.touches() == untouched
            assert read == [probe.end - 2 * block, probe.end + block - page]
            probe.reset()
            driver.take(probe.end - 2 * page, 1)  # before the tensor: not its page
            driver.take(probe.end - page, 1)  # the page the tensor lies in
            driver.take(probe.end + page, 2)  # the second and third behind it
            # In front of the tensor's block: its last page and the one before.
            driver.take(probe.end - block - 2 * page, 2)
            assert probe.touches() == dataclasses.replace(
                untouched,
                tensor_pages=1,
                past_end_pages=2,
                past_end_reach=3 * page,
                front_pages=2,
                front_reach=probe.base - (probe.end - block - 2 * page),
            )
            probe.reset()
            assert probe.touches() == untouched
        read.clear()
        # Two blocks of margin: the far pages lie two blocks out, and a page
        # taken there counts on its side.
        with cuda_page_touch.tensor_at_block_end((4, 128), margin_blocks=2) as probe:
            driver.take(probe.end - 3 * block, 1)
            driver.take(probe.end + 2 * block - page, 1)
            assert probe.touches() == dataclasses.replace(
                untouched,
                past_end_pages=1,
                past_end_reach=2 * block,
                front_pages=1,
                front_reach=probe.base - (probe.end - 3 * block),
            )
            assert read == [probe.end - 3 * block, probe.end + 2 * block - page]
        read.clear()
        # One whole block: the tensor's first byte is its first block's, and
        # the byte in front of it lies in the page in front of it.
        with cuda_page_touch.tensor_at_block_end((block,), torch.uint8) as probe:
            assert probe.base == probe.end - block
            probe.read_on_device(probe.base - 1)
            assert probe.touches() == dataclasses.replace(
                untouched, front_pages=1, front_reach=page
            )
            assert read == [
                probe.base - 1,
                probe.end - 2 * block,
                probe.end + block - page,
            ]
            # (a control reads the allocation, which is mapped, and no other)
            with pytest.raises(AssertionError):
                probe.read_on_device(probe.end + 2 * block)
    except SkipTest as skip:  # the pagemap opens: the probe has to read it
        pytest.fail(f"the probe does not see this host's pages: {skip}")
    finally:
        driver.mapping.close()
    assert driver.freed == [driver.start] * 3


@pytest.mark.skipif(not _pagemap_opens(), reason="needs /proc/self/pagemap")
@pytest.mark.parametrize("unseen", ["front", "behind"])
def test_page_touch_probe_is_not_observable_where_a_margin_hides_a_read(
    monkeypatch: pytest.MonkeyPatch, unseen: str
) -> None:
    """A count of zero on a side means something only where a device read on
    that side takes its page from the CPU. A margin that keeps its page under
    the probe's own read is reported for its side, and the observation is not
    observable whatever the tensor's pages show: a caller that requires the
    touches inside the tensor skips. A page that did leave that margin is
    counted all the same, and the same caller fails."""
    driver = _HostDriver(0)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(cuda_page_touch, "torch", _HostTorch())
    page = mmap.PAGESIZE
    try:
        with cuda_page_touch.tensor_at_block_end((4, 128)) as probe:
            hidden, stray = probe.end - 2 * cuda_page_touch.UVM_BLOCK_BYTES, page
            if unseen == "behind":
                hidden, stray = (
                    probe.end + cuda_page_touch.UVM_BLOCK_BYTES - page,
                    -page,
                )

            def read_on_device(address: int, device: torch.device) -> None:
                if address != hidden:
                    driver.take(address, 1)

            monkeypatch.setattr(cuda_page_touch, "_read_on_device", read_on_device)
            driver.take(probe.end - page, 1)  # the tensor's page
            touches = probe.touches()
            assert touches.tensor_pages == 1
            assert (touches.front_pages, touches.past_end_pages) == (0, 0)
            assert (touches.front_seen, touches.behind_seen) == (
                unseen != "front",
                unseen != "behind",
            )
            assert not touches.observable
            with pytest.raises(SkipTest, match="not observable"):
                touches.require_inside("the tensor")
            probe.reset()
            driver.take(probe.end - page, 1)
            driver.take(hidden + stray, 1)  # the page next to the hidden one
            touches = probe.touches()
            assert (touches.front_pages, touches.past_end_pages) == (
                int(unseen == "front"),
                int(unseen == "behind"),
            )
            assert not touches.observable
            with pytest.raises(AssertionError, match="pages left the CPU"):
                touches.require_inside("the tensor")
    except SkipTest as skip:  # the pagemap opens: the probe has to read it
        pytest.fail(f"the probe does not see this host's pages: {skip}")
    finally:
        driver.mapping.close()


# Linux's MADV_PAGEOUT (asm-generic/mman-common.h; glibc's bits/mman-linux.h
# defines it too). Python's mmap here does not name it.
_MADV_PAGEOUT = 21


def _pagemap_entry(address: int) -> int:
    with open("/proc/self/pagemap", "rb") as pagemap:
        pagemap.seek(address // mmap.PAGESIZE * 8)
        return int.from_bytes(pagemap.read(8), "little")


@pytest.mark.skipif(not _pagemap_opens(), reason="needs /proc/self/pagemap")
def test_page_touch_probe_keeps_a_page_the_kernel_paged_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page that the kernel reclaims under memory pressure is not present
    either, but its entry says swapped: it went to no device, and the probe
    counts it as the CPU's, in the tensor and in either margin. Counted as
    gone, reclaim on a loaded host between ``reset`` and ``touches`` read as
    pages that a kernel had touched. ``MADV_PAGEOUT`` reclaims them here."""
    driver = _HostDriver(0)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(cuda_page_touch, "torch", _HostTorch())

    def read_on_device(address: int, device: torch.device) -> None:
        driver.take(address - address % mmap.PAGESIZE, 1)  # the byte's page

    monkeypatch.setattr(cuda_page_touch, "_read_on_device", read_on_device)
    page = mmap.PAGESIZE
    block = cuda_page_touch.UVM_BLOCK_BYTES
    try:
        with cuda_page_touch.tensor_at_block_end((4, 128)) as probe:
            # Behind the end, in front of the tensor's block, and the tensor's.
            for address in (
                probe.end + page,
                probe.end - block - page,
                probe.end - page,
            ):
                try:
                    driver.mapping.madvise(_MADV_PAGEOUT, address - driver.start, page)
                except OSError as error:
                    if error.errno != errno.EINVAL:
                        raise
                    # A kernel without the advice, or a locked mapping.
                    pytest.skip(f"madvise refuses MADV_PAGEOUT here: {error}")
                entry = _pagemap_entry(address)
                if entry >> 63 & 1:
                    pytest.skip("MADV_PAGEOUT left the page in memory (no swap?)")
                assert entry >> 62 & 1  # a swap entry
            assert probe.touches() == cuda_page_touch.PageTouches(
                tensor_pages=0,
                past_end_pages=0,
                past_end_reach=0,
                front_pages=0,
                front_reach=0,
                front_seen=True,
                behind_seen=True,
            )
    except SkipTest as skip:  # the pagemap opens: the probe has to read it
        pytest.fail(f"the probe does not see this host's pages: {skip}")
    finally:
        driver.mapping.close()


def test_page_touches_fail_on_a_page_outside_before_they_skip() -> None:
    """``require_inside`` judges the counts first. A page seen outside the
    tensor fails whatever hides the rest of the observation (the device read
    of either margin, or the kernel's own reads of the tensor); only counts
    of zero skip where they say nothing."""
    clean = cuda_page_touch.PageTouches(
        tensor_pages=3,
        past_end_pages=0,
        past_end_reach=0,
        front_pages=0,
        front_reach=0,
        front_seen=True,
        behind_seen=True,
    )

    def judged(touches: cuda_page_touch.PageTouches) -> str:
        # (a skip that escaped here would skip this test)
        try:
            touches.require_inside("the operand")
        except SkipTest as skip:
            return f"skips: {skip}"
        except AssertionError as error:
            return f"fails: {error}"
        return "passes"

    hides: list[dict[str, int]] = [
        {},
        {"front_seen": False},
        {"behind_seen": False},
        {"tensor_pages": 0},
    ]
    for hidden in hides:
        seen = dataclasses.replace(clean, **hidden)
        assert seen.observable is (not hidden)
        assert judged(seen) == (
            "skips: the kernel's page touches are not observable here"
            if hidden
            else "passes"
        )
        behind = dataclasses.replace(seen, past_end_pages=1, past_end_reach=4096)
        assert judged(behind) == (
            "fails: pages left the CPU up to 4096 bytes past the operand"
        )
        front = dataclasses.replace(seen, front_pages=2, front_reach=8192)
        assert judged(front) == (
            "fails: pages left the CPU up to 8192 bytes in front of the operand"
        )


def test_page_touch_probe_skips_and_frees_memory_off_a_host_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The driver promises managed memory aligned for any variable, not for a
    page. The probe reads and counts pages from the allocation's start, so
    memory that starts inside a page is one more thing it cannot observe: it
    skips, and frees what it was given."""
    driver = _HostDriver(256)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(cuda_page_touch, "torch", _HostTorch())
    try:
        with pytest.raises(SkipTest, match="does not start on a host page"):
            cuda_page_touch.BlockEndTensor((4, 128), torch.float32)
    finally:
        driver.mapping.close()
    assert driver.freed == [driver.start + 256]


def test_page_touch_probe_skips_a_device_that_keeps_managed_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page of managed memory moves to the device that touches it only
    where the device shares managed memory with the CPU (the driver's
    ``CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS``). On any other device
    the driver keeps the storage on one device or in host memory, no access
    shows in the CPU's page table, and a control that expects a read to show
    would fail: the probe asks the current context's device first, skips
    there and allocates nothing."""
    driver = _HostDriver(0, concurrent=0)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(cuda_page_touch, "torch", _HostTorch())
    try:
        with pytest.raises(SkipTest, match="does not migrate on access"):
            cuda_page_touch.BlockEndTensor((4, 128), torch.float32)
    finally:
        driver.mapping.close()
    assert driver.allocated == [] and driver.freed == []
