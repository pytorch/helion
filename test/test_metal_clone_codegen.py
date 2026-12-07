"""Metal lane-store storage proofs, rendered on CPU without a Metal device."""

from __future__ import annotations

import ast
from unittest.mock import Mock

import pytest
import torch

import helion
from helion._compiler.metal.buffer_overlap import _relation
from helion._compiler.metal.buffer_overlap import _Span
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.local_cache import LocalAutotuneCache
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def _lane_output(x: torch.Tensor, allocation: hl.constexpr) -> torch.Tensor:
    if allocation == "method":
        out = x.clone()
    elif allocation == "function":
        out = torch.clone(x)
    elif allocation == "empty":
        out = torch.empty_like(x)
    else:
        out = x.view_as(x)
    for rows in hl.tile(x.size(0)):
        for cols in hl.tile(x.size(1)):
            value = x[rows, cols]
            out[rows, cols] = value - value.sum(dim=1)[:, None]
    return out


@pytest.mark.parametrize("allocation", ["method", "function", "empty"])
@forbid_cuda_work()
def test_metal_lane_stores_accept_proved_clone_allocation(allocation):
    value = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    bound = _lane_output.bind((value, allocation))
    code = bound.to_code(helion.Config(block_sizes=[16, 16], num_threads=[16, 1]))
    lane_loops = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("lane_")
    ]
    assert len(lane_loops) == 2
    out = bound.host_function.local_types["out"].fake_value
    assert bound.env.tensor_storage_is_compiler_allocated(out)
    assert not bound.env.tensor_storage_is_zero_filled_allocation(out)
    if allocation != "empty":
        # clone is fresh even when its memory-format/layout proof is unknown.
        assert (
            out.untyped_storage() not in bound.env._symbolically_exact_layout_storages
        )


@forbid_cuda_work()
def test_metal_lane_stores_still_reject_aliasing_view():
    value = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="may share memory|stored and loaded"
    ):
        _lane_output.bind((value, "view")).to_code(
            helion.Config(block_sizes=[16, 16], num_threads=[16, 1])
        )


@helion.kernel(backend="metal", static_shapes=True)
def _lane_output_argument(x: torch.Tensor, out: torch.Tensor) -> None:
    for rows in hl.tile(x.size(0)):
        for cols in hl.tile(x.size(1)):
            value = x[rows, cols]
            out[rows, cols] = value - value.sum(dim=1)[:, None]


@forbid_cuda_work()
def test_metal_lane_stores_recheck_storage_after_cached_launch(monkeypatch):
    storage = torch.empty(2 * 16 * 16)
    x, out = storage.view(2, 16, 16).unbind()
    config = helion.Config(block_sizes=[16, 16], num_threads=[16, 1])
    compiled = _lane_output_argument.bind((x, out)).compile_config(config)

    # Exercise the real host wrapper, plan cache and MSL assembly, with a
    # fake shader compiler and launch so neither call uses an MPS device.
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    compiled(x, out)
    compiled(x, out)
    assert compiler.call_count == 1
    assert len(compiler.return_value.mock_calls) == 2

    # The same object (same sizes/strides and storage group) now overlaps x.
    # This also exercises callers of compile_config that bypass bound dispatch.
    out.set_(x.untyped_storage(), 1, x.size(), x.stride())
    with pytest.raises(helion.exc.BackendUnsupported, match="overlaps x in memory"):
        compiled(x, out)
    assert compiler.call_count == 1
    assert len(compiler.return_value.mock_calls) == 2


@forbid_cuda_work()
def test_frombuffer_storage_overlap_rebinds_and_rechecks_warmed_plan(monkeypatch):
    # All three tensors have different storage base addresses. Only x and
    # alias intersect: out starts exactly after x's last byte.
    lane = helion.Config(block_sizes=[16, 16], num_threads=[16, 1])
    threaded = helion.Config(block_sizes=[16, 16], num_threads=[16, 16])
    backing = bytearray(2 * 16 * 16 * 4)
    x, out, alias = (
        torch.frombuffer(backing, dtype=torch.float32, count=256, offset=offset).view(
            16, 16
        )
        for offset in (0, 1024, 4)
    )
    assert len({t.untyped_storage().data_ptr() for t in (x, out, alias)}) == 3
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    k = helion.kernel(_lane_output_argument.fn, static_shapes=True, backend="metal")
    disjoint = k.bind((x, out))
    disjoint.set_config(lane)
    disjoint(x, out)
    assert disjoint._direct_prepared_call is not None
    overlapping = k.bind((x, alias))
    assert overlapping is not disjoint
    with pytest.raises(helion.exc.InvalidConfig, match="overlaps x in memory"):
        overlapping.to_code(lane)
    with pytest.raises(helion.exc.BackendUnsupported, match="overlaps x in memory"):
        disjoint.compile_config(lane)(x, alias)
    assert compiler.call_count == 1
    overlapping.set_config(threaded)
    disjoint(x, alias)  # Warmed binding must select the threaded config.
    assert compiler.call_count == 2


def test_opaque_buffers_are_not_linear_addresses():
    # True: the bytes overlap; False: proven apart; None: no proof either way.
    cpu, mps = torch.device("cpu"), torch.device("mps", 0)
    owned = _Span(mps, 1, 0, 4, True)
    assert _relation(_Span(cpu, 1, 0, 4, True), owned) is False
    assert _relation(owned, _Span(torch.device("mps", 1), 1, 0, 4, True)) is False
    assert _relation(owned, _Span(mps, 1, 2, 6, True)) is True
    assert _relation(owned, _Span(mps, 1, 4, 8, False)) is False
    assert _relation(owned, _Span(mps, 2, 0, 4, True)) is False
    # An external handle, or any handle on a Torch without the ownership check.
    assert _relation(owned, _Span(mps, 2, 0, 4, False)) is None


@forbid_cuda_work()
def test_overlap_selects_its_own_config_and_persistent_cache(tmp_path, monkeypatch):
    # Render real candidates; stub the benchmark, not disk I/O or cache keys.
    monkeypatch.setattr(
        "helion.autotuner.local_cache.get_helion_cache_dir", lambda: tmp_path
    )
    monkeypatch.setattr(
        "helion.autotuner.local_cache.get_device_name", lambda _: "CPU render"
    )
    monkeypatch.setattr(
        "helion.autotuner.local_cache.platform.mac_ver", lambda: ("test", (), "")
    )
    # The renderer binds real CPU tensors. Give the cache key its Metal runtime
    # identity without querying hardware or initializing an MPS device.
    monkeypatch.setattr(
        "helion.autotuner.local_cache.extract_device", lambda _: torch.device("mps")
    )
    monkeypatch.setenv("HELION_SKIP_CACHE", "0")
    monkeypatch.delenv("HELION_ASSERT_CACHE_HIT", raising=False)
    monkeypatch.setattr(torch.mps, "compile_shader", Mock())
    k = helion.kernel(_lane_output_argument.fn, static_shapes=True, backend="metal")
    x = torch.empty(16, 16)
    y = torch.empty_like(x)
    alias = x.view_as(x)
    lane = helion.Config(block_sizes=[16, 16], num_threads=[16, 1])
    threaded = helion.Config(block_sizes=[16, 16], num_threads=[16, 16])
    attempted = []

    def make_cache(bound, args):
        def choose(*, skip_cache=False):
            for config in (lane, threaded):
                attempted.append(config)
                try:
                    bound.to_code(config)
                except helion.exc.InvalidConfig:
                    continue
                return config
            raise AssertionError("no compatible configuration")

        search = FiniteSearch(bound, args, configs=[lane, threaded])
        monkeypatch.setattr(search, "autotune", choose)
        return LocalAutotuneCache(search)

    separate = k.bind((x, y))
    overlapping = k.bind((x, alias))
    assert separate is not overlapping
    assert not overlapping.env.input_storage_aliases  # no barrier-policy change
    assert make_cache(separate, (x, y)).autotune() == lane
    assert make_cache(overlapping, (x, alias)).autotune() == threaded
    assert attempted == [lane, lane, threaded]
    assert len(list(tmp_path.glob("*.best_config"))) == 2

    k.reset()
    separate = k.bind((x, y))
    assert make_cache(separate, (x, y)).autotune() == lane
    separate.set_config(lane)
    separate(x, y)  # Warm its direct-call shortcut before changing overlap.
    overlapping = k.bind((x, alias))
    assert make_cache(overlapping, (x, alias)).autotune() == threaded
    overlapping.set_config(threaded)
    separate(x, alias)  # The old bound must rebind and run the threaded config.
    assert attempted == [lane, lane, threaded]  # Both disk reads were cache hits.
