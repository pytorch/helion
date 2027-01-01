"""Exercise FlyDSL candidate construction without its ROCm compiler/runtime."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import helion
from helion import exc
from helion._compiler.flydsl.backend import FlyDSLBackend
from helion._process_state import settings_here
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
import helion.autotuner
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import ReductionLoopSpec
import helion.language as hl
from helion.runtime.settings import Settings

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "persistent", [(False,), (True,), (True, False), (False, True)]
)
def test_candidates_preserve_legacy_slots_and_registered_vector_widths(
    monkeypatch: pytest.MonkeyPatch, persistent: tuple[bool, ...]
) -> None:
    with cpu_render_target():
        backend = FlyDSLBackend()
        spec = ConfigSpec(backend=backend, target_device_capability=None)
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=2))
        env = SimpleNamespace(config_spec=spec, block_sizes=())
        for index, required in enumerate(persistent):
            block_id = index + 7
            spec.reduction_loops.append(
                ReductionLoopSpec(
                    block_id=block_id,
                    size_hint=8192,
                    persistent_reason="complete ownership" if required else None,
                )
            )
            if not required:
                backend.register_reduction_loop_config_slots(env, block_id, 8192)

        bound = MagicMock(
            config_spec=spec, env=env, settings=Settings(backend="flydsl")
        )
        bound.settings.autotune_baseline_fn = lambda *args: None
        candidates = []

        def capture_search(bound_kernel, args, configs):
            candidates.extend(configs)
            return SimpleNamespace(autotune=lambda: configs[0])

        monkeypatch.setattr(helion.autotuner, "FiniteSearch", capture_search)
        backend.autotune(bound, (torch.empty(2, 8192),))
        bound.to_triton_code.assert_called_once()
        assert candidates
        rolled = []
        for candidate in candidates:
            loops = candidate.config.get("reduction_loops")
            if loops is not None:
                rolled.append(candidate)
                assert len(loops) == len(persistent)
                assert all(
                    loops[index] is None
                    for index, required in enumerate(persistent)
                    if required
                )
            widths = candidate.config.get("cute_vector_widths")
            if widths is not None:
                assert len(widths) == len(spec.cute_vector_widths)
            spec.normalize(candidate)
            assert len(candidate.reduction_loops) == len(persistent)
        assert bool(rolled) == (not all(persistent))


def test_a_search_sets_its_baseline_in_settings_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is compiled for the arguments of that search.  Another binding of the kernel,
    which has the same settings, can be searched meanwhile, in another thread."""
    shared = Settings(backend="flydsl", autotune_benchmark_subprocess=True)
    callers = copy.copy(shared)
    args = (torch.empty(2, 8192),)

    class Bound(MagicMock):
        settings = property(lambda self: settings_here(shared))

    def search(bound, args, configs):
        assert bound.settings.autotune_baseline_fn is not None
        assert not bound.settings.autotune_benchmark_subprocess
        assert shared == callers
        return SimpleNamespace(autotune=lambda: configs[0])

    with cpu_render_target():
        backend = FlyDSLBackend()
        spec = ConfigSpec(backend=backend, target_device_capability=None)
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=2))
        spec.reduction_loops.append(ReductionLoopSpec(block_id=7, size_hint=8192))
        env = SimpleNamespace(config_spec=spec, block_sizes=())
        backend.register_reduction_loop_config_slots(env, 7, 8192)
        monkeypatch.setattr(helion.autotuner, "FiniteSearch", search)
        backend.autotune(Bound(config_spec=spec, env=env), args)
    assert shared == callers


@pytest.mark.parametrize("extents", [(8192, 768), (768, 8192)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_candidates_bound_every_rolled_axis(
    monkeypatch: pytest.MonkeyPatch,
    extents: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    with cpu_render_target():
        backend = FlyDSLBackend()
        spec = ConfigSpec(backend=backend, target_device_capability=None)
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=2))
        # A short mandatory-persistent axis is not subject to the chunk bound.
        spec.reduction_loops.append(
            ReductionLoopSpec(
                block_id=3, size_hint=3, persistent_reason="complete ownership"
            )
        )
        env = SimpleNamespace(config_spec=spec, block_sizes=())
        for block_id, extent in zip((7, 11), extents, strict=True):
            spec.reduction_loops.append(
                ReductionLoopSpec(block_id=block_id, size_hint=extent)
            )
            backend.register_reduction_loop_config_slots(env, block_id, extent)

        bound = MagicMock(
            config_spec=spec, env=env, settings=Settings(backend="flydsl")
        )
        candidates = []

        def capture_search(bound_kernel, args, configs):
            candidates.extend(configs)
            assert bound_kernel.settings.autotune_baseline_fn is not None
            return SimpleNamespace(autotune=lambda: configs[0])

        monkeypatch.setattr(helion.autotuner, "FiniteSearch", capture_search)
        backend.autotune(bound, (torch.empty(2, extents[0], dtype=dtype),))
        bound.to_triton_code.assert_called_once()
        bound.compile_config.assert_called_once()
        assert (
            bound.compile_config.call_args.args[0].config.get("reduction_loops") is None
        )
        assert bound.settings.autotune_baseline_fn is None
        assert candidates
        assert any(
            "reduction_loops" not in candidate.config for candidate in candidates
        )

        chunks_by_rows: dict[int, set[int]] = {1: set(), 2: set()}
        for candidate in candidates:
            explicitly_rolled = "reduction_loops" in candidate.config
            spec.normalize(candidate)
            first, second, third = candidate.reduction_loops
            assert first is None
            if not explicitly_rolled:
                continue
            assert second is not None
            assert second == third
            chunks_by_rows[candidate.block_sizes[0]].add(second)
        # Chunk 512 would pass the 8192-axis check, but its second 4-wide
        # vector pass reaches element 1020 on the 768-element axis. Chunk 256
        # stays valid for both axes, in both orders and for both input dtypes.
        assert chunks_by_rows == {1: {256}, 2: {64, 128, 256}}


def _flydsl_kernel(fn: object) -> helion.Kernel:
    # FlyDSL refuses debug_dtype_asserts (they are Triton checks), which the
    # dtype-asserts job turns on for every kernel.
    return helion.kernel(fn, backend="flydsl", debug_dtype_asserts=False)


def _doubled_rows(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :] = x[tile_m, :] * 2 + weight[:]
    return out


def _doubled_rows_new_axis(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, None, :] = x[tile_m, None, :] * 2 + weight[None, :]
    return out


_SLICE_BEHIND_A_NEW_AXIS = r"a whole ':' slice behind a new axis \(None\)"


@skipIfRefEagerMark("renders code; ref mode generates none")
@pytest.mark.parametrize("rolled", [256, None])
def test_a_row_behind_a_new_axis_is_refused(
    monkeypatch: pytest.MonkeyPatch, rolled: int | None
) -> None:
    """The ``:`` of a row is mapped to the rolled column loop by the size of
    the dim it runs over.  Behind a new axis (``weight[None, :]``,
    ``x[tile_m, None, :]``) the entry's position is one past that dim, here
    past the tensor's rank, where the size used to be read: the kernel is
    refused, as it was by that read's internal error, where the kernel
    without the new axes renders its rows.  (Rendered without the ROCm
    compiler.)"""
    monkeypatch.setattr(FlyDSLBackend, "validate_environment", lambda self: None)
    args = (
        torch.empty(8, 1024, dtype=torch.float16),
        torch.empty(1024, dtype=torch.float16),
    )
    config = helion.Config(block_sizes=[1], reduction_loops=[rolled])
    with cpu_render_target():
        plain = _flydsl_kernel(_doubled_rows).bind(args)
        assert "flydsl_row" in plain.to_code(config)
        new_axes = _flydsl_kernel(_doubled_rows_new_axis).bind(args)
        with pytest.raises(exc.BackendUnsupported, match=_SLICE_BEHIND_A_NEW_AXIS):
            new_axes.to_code(config)


def _doubled_planes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :, :] = x[tile_m, :, :] * 2
    return out


def _doubled_planes_new_axis(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, None, :, :] = x[tile_m, None, :, :] * 2
    return out


def _doubled_planes_new_axis_last(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m, :, :, None] = x[tile_m, :, :, None] * 2
    return out


def _planes_code(fn: object, x: torch.Tensor) -> str:
    bound = _flydsl_kernel(fn).bind((x,))
    code = bound.to_code(bound.config_spec.default_config(), output_origin_lines=False)
    return code[code.index("def _helion_") :].replace(fn.__name__, "kernel")


@skipIfRefEagerMark("renders code; ref mode generates none")
def test_slices_behind_a_new_axis_keep_the_loop_of_their_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two ``:`` behind a new axis the size at the first one's position
    is the second one's dim's.  When the two dims differ in size and the
    config rolls the first (2048 and 1024) that finds the 1024 dim for the
    2048 row, which compiled without the row's loop offset and tail guard:
    refused.  When they agree the positions find the loop the dims find, and
    the code stays that of the kernel without the new axis, as it does with
    the new axis behind the slices.  So it does when they differ and the
    config rolls neither (64 and 1024): a column is then indexed by its lane
    alone, and the code was the kernel's without the new axis but for the
    lane's name."""
    monkeypatch.setattr(FlyDSLBackend, "validate_environment", lambda self: None)
    with cpu_render_target():
        uneven = torch.empty(8, 2048, 1024, dtype=torch.float16)
        plain = _planes_code(_doubled_planes, uneven)
        assert "roffset" in plain
        with pytest.raises(exc.BackendUnsupported, match=_SLICE_BEHIND_A_NEW_AXIS):
            _planes_code(_doubled_planes_new_axis, uneven)
        assert _planes_code(_doubled_planes_new_axis_last, uneven) == plain

        even = torch.empty(8, 1024, 1024, dtype=torch.float16)
        plain = _planes_code(_doubled_planes, even)
        assert _planes_code(_doubled_planes_new_axis, even) == plain
        assert _planes_code(_doubled_planes_new_axis_last, even) == plain

        unrolled = torch.empty(8, 64, 1024, dtype=torch.float16)
        plain = _planes_code(_doubled_planes, unrolled)
        assert "roffset" not in plain
        assert _planes_code(_doubled_planes_new_axis, unrolled) == plain
        assert _planes_code(_doubled_planes_new_axis_last, unrolled) == plain
