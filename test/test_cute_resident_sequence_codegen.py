from __future__ import annotations

import ast
from typing import Literal
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_resident_sequence import (
    CuteResidentSequenceHeuristic,
)
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

row_softmax = import_example("aot_example").row_softmax
welford = import_example("welford").welford

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _arguments(kind: str, columns: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    matrix = torch.empty((32, columns), dtype=dtype)
    if kind == "welford":
        return (
            torch.empty(columns, dtype=dtype),
            torch.empty(columns, dtype=dtype),
            matrix,
        )
    return (matrix,)


# The column extents pick the seed geometries of each kernel and static shapes
# change the generated source; only softmax has an online sweep to rewrite,
# so the welford rows run with the rewrite disabled alone.
@pytest.mark.parametrize(
    "kind,columns,dtype,online_rewrite",
    [
        ("welford", 512, torch.float32, False),
        ("welford", 1024, torch.float32, False),
        ("welford", 1536, torch.float32, False),
        ("welford", 2048, torch.float32, False),
        ("softmax", 256, torch.bfloat16, False),
        ("softmax", 256, torch.bfloat16, True),
        ("softmax", 1024, torch.bfloat16, False),
        ("softmax", 1024, torch.bfloat16, True),
        ("softmax", 4096, torch.bfloat16, False),
        ("softmax", 4096, torch.bfloat16, True),
    ],
)
@pytest.mark.parametrize("static", [False, True])
def test_original_sequence_seeds_roundtrip_and_emit(
    kind: str,
    columns: int,
    dtype: torch.dtype,
    static: bool,
    online_rewrite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "0" if online_rewrite else "1")
    kernel = helion.kernel(
        welford.fn if kind == "welford" else row_softmax.fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU-only test")),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(kernel, _arguments(kind, columns, dtype))
        host = bound.host_function
        assert host is not None
        with bound.env:
            seeds = CuteResidentSequenceHeuristic.get_seed_configs(
                bound.env, host.device_ir
            )
            assert seeds
            generation = ConfigGeneration(bound.config_spec)
            surviving = [
                config for _flat, config in generation.seed_flat_config_pairs()
            ]
        rendered: set[tuple[object, ...]] = set()
        for seed in seeds:
            assert (
                seed.block_sizes[1]
                > seed.num_threads[1]
                * cast("list[int]", seed.config["cute_vector_widths"])[1]
            )
            normalized = bound.config_spec.normalized_config(seed)
            flat, roundtrip = generation.canonicalize_flat(generation.flatten(seed))
            assert roundtrip in surviving
            assert generation.unflatten(flat) == roundtrip
            for key in (
                "block_sizes",
                "num_threads",
                "cute_vector_widths",
                "cute_lane_layouts",
                "cute_reduction_sequence",
                "cute_cluster_n",
            ):
                assert roundtrip.config[key] == normalized.config[key]
            # Render one seed per sequence lowering (the thread count picks
            # the register-tile or looped reduction form): the row tile only
            # resizes the loops of the source checked below.
            family = (
                roundtrip.config["cute_reduction_sequence"],
                roundtrip.config["cute_cluster_n"],
                tuple(cast("list[str]", roundtrip.config["cute_lane_layouts"])),
                tuple(cast("list[int]", roundtrip.config["cute_vector_widths"])),
                tuple(cast("list[int]", roundtrip.config["num_threads"])),
                roundtrip.block_sizes[0],
            )
            if family in rendered:
                continue
            rendered.add(family)
            source = bound.to_code(roundtrip)
            assert "sequence_acc" in source
            assert "_helion_sequence_reduce" not in source
            if kind == "softmax" and online_rewrite:
                # Independent max/first-tile-max/sum sweeps do not require
                # the dependent-phase register cache. Keep the original
                # resident assertion below for every rewrite-disabled seed,
                # and check the full active-rewrite reduction schedule here.
                tree = ast.parse(source)
                parents = {
                    child: parent
                    for parent in ast.walk(tree)
                    for child in ast.iter_child_nodes(parent)
                }
                reductions = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and (
                        ast.unparse(node.func)
                        in {"cute.arch.warp_reduction", "cute.arch.warp_reduction_sum"}
                        or ast.unparse(node.func).startswith("_cute_grouped_reduce_")
                    )
                ]
                assert len(reductions) == 3
                for reduction in reductions:
                    current: ast.AST = reduction
                    while current in parents:
                        current = parents[current]
                        if isinstance(current, ast.For):
                            assert isinstance(current.target, ast.Name)
                            assert not current.target.id.startswith(
                                ("lane_", "vec_lane_")
                            )
            elif seed.config["cute_reduction_sequence"] == "resident":
                assert "sequence_values" in source
            else:
                assert "sequence_values" not in source


@pytest.mark.parametrize("value", ["other", 0, True, ["resident"]])
def test_sequence_config_rejects_unknown_schedule(value: object) -> None:
    kernel = helion.kernel(welford.fn, backend="cute", autotune_effort="none")
    bound = cpu_bind(kernel, _arguments("welford", 2048, torch.float32))
    with pytest.raises(helion.exc.InvalidConfig):
        bound.config_spec.normalized_config(
            helion.Config(cute_reduction_sequence=value)
        )


def test_sequence_uses_realized_shared_sibling_thread_extent() -> None:
    kernel = helion.kernel(
        welford.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = cpu_bind(kernel, _arguments("welford", 2048, torch.float32))
    config = helion.Config(
        block_sizes=[1, 2048, 2048],
        num_threads=[1, 32, 128],
        cute_vector_widths=[1, 4, 4],
        cute_lane_layouts=["blocked", "strided", "strided"],
        cute_reduction_sequence="resident",
        cute_cluster_n=1,
    )
    source = bound.to_code(config)
    # Existing sibling planning shares the physical 128-thread extent with
    # both loops. The sequence must use that extent, not the requested 32.
    assert "block=(128, 1, 1)" in source
    assert "cutlass.Int32(lane_1) * 128" in source
    assert "cute.arch.alloc_smem(cutlass.Int64, 4)" in source
    assert "sequence_tid // 128" in source


@pytest.mark.parametrize("policy", ["streaming", "first", "last", "l2_last"])
def test_sequence_vector_cache_policies_remain_eligible(
    policy: Literal["streaming", "first", "last", "l2_last"],
) -> None:
    kernel = helion.kernel(
        welford.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = cpu_bind(kernel, _arguments("welford", 2048, torch.float32))
    config = helion.Config(
        block_sizes=[4, 2048, 2048],
        num_threads=[4, 32, 32],
        cute_vector_widths=[1, 4, 4],
        cute_lane_layouts=["blocked", "strided", "strided"],
        cute_reduction_sequence="resident",
        cute_cluster_n=1,
    )
    config = helion.Config.from_dict(
        config.config | {"load_eviction_policies": [policy, "", "", ""]}
    )
    source = bound.to_code(config)
    assert "sequence_acc" in source
    assert "if sequence_initialized" in source


@pytest.mark.parametrize("policy", ["streaming", "first", "last", "l2_last"])
def test_sequence_scalar_cache_policies_remain_eligible(
    policy: Literal["streaming", "first", "last", "l2_last"],
) -> None:
    kernel = helion.kernel(
        welford.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = cpu_bind(kernel, _arguments("welford", 2048, torch.float32))
    config = helion.Config(
        block_sizes=[4, 2048, 2048],
        num_threads=[4, 32, 32],
        cute_vector_widths=[1, 1, 1],
        cute_lane_layouts=["blocked", "strided", "strided"],
        cute_reduction_sequence="resident",
        cute_cluster_n=1,
    )
    config = helion.Config.from_dict(
        config.config | {"load_eviction_policies": [policy, "", "", ""]}
    )
    source = bound.to_code(config)
    assert "sequence_acc" in source
    assert "sequence_values" in source
    assert "if sequence_initialized" in source
    if policy in ("streaming", "first", "last"):
        assert "_cute_scalar_policy_load" in source


def test_sequence_scalar_cache_policy_float64_reload() -> None:
    kernel = helion.kernel(
        welford.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = cpu_bind(kernel, _arguments("welford", 2048, torch.float64))
    config = helion.Config.from_dict(
        {
            "block_sizes": [4, 2048, 2048],
            "num_threads": [4, 32, 32],
            "cute_vector_widths": [1, 1, 1],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_reduction_sequence": "reload",
            "cute_cluster_n": 1,
            "load_eviction_policies": ["first", "", "", ""],
        }
    )
    source = bound.to_code(config)
    assert "sequence_acc" in source
    assert "_cute_scalar_policy_load" in source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _abs_two_pass_fp8_quant(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = y.size()
    q = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=y.device)
    s_out = torch.empty([m, 1], dtype=torch.float32, device=y.device)
    for tile_m in hl.tile(m):
        rmax = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            rmax = torch.maximum(
                rmax, torch.amax(torch.abs(y[tile_m, tile_n].to(torch.float32)), 1)
            )
        s = torch.clamp_min(rmax, 1e-12) / 448.0
        s_out[tile_m, 0] = s
        for tile_n in hl.tile(n):
            g = y[tile_m, tile_n].to(torch.float32)
            q[tile_m, tile_n] = torch.clamp(g / s[:, None], -448.0, 448.0).to(
                torch.float8_e4m3fn
            )
    return q, s_out


def test_sequence_resident_allows_abs_two_pass_fp8_quant() -> None:
    """Python built-in ``abs()`` emitted for ``torch.abs`` must be accepted by
    ``resident_sequence`` so two-pass rowwise quantization kernels keep the
    input tile resident in registers instead of reloading it from HBM."""
    bound = cpu_bind(
        _abs_two_pass_fp8_quant,
        (torch.empty((128, 4096), dtype=torch.bfloat16),),
    )
    config = helion.Config.from_dict(
        {
            "block_sizes": [1, 4096, 4096],
            "num_threads": [1, 256, 256],
            "cute_vector_widths": [1, 8, 8],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_reduction_sequence": "resident",
            "cute_cluster_n": 1,
        }
    )
    source = bound.to_code(config)
    assert "sequence_acc" in source
    assert "_one_trip_packets_0" in source
    assert source.count("cute.arch.load(") == 1
    assert "abs(" in source
