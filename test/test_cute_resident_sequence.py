from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import helion
from helion import exc
from helion._compiler.cute.resident_sequence import _MARKER
from helion._compiler.cute.resident_sequence import _inferred_expr_dtype
from helion._compiler.cute.resident_sequence_cache import (
    _prune_dead_pure_scalar_assigns,
)
from helion._compiler.cute.resident_sequence_cache import (
    strided_live_lanes_for_consumer,
)
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_resident_sequence import _execute
from helion._testing.cute_resident_sequence import _indent
from helion._testing.cute_resident_sequence import _reduce
from helion._testing.cute_resident_sequence import _reference
from helion._testing.cute_resident_sequence import _rewrite
from helion._testing.cute_resident_sequence import _source
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

row_softmax = import_example("aot_example").row_softmax
welford = import_example("welford").welford

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "threads,groups,slots", [(32, 1, 2), (32, 4, 4), (64, 2, 2), (128, 1, 4)]
)
@pytest.mark.parametrize("tail", [0, 1, 17])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("softmax", [False, True])
def test_ordered_sequence_cpu_semantics(
    threads: int, groups: int, slots: int, tail: int, resident: bool, softmax: bool
) -> None:
    source = _source(threads=threads, slots=slots, softmax=softmax)
    original, lowered = _rewrite(
        source, threads=threads, groups=groups, slots=slots, resident=resident
    )
    assert _MARKER in ast.unparse(ast.Module(body=original, type_ignores=[]))
    assert _MARKER not in lowered
    rows = max(groups - 1, 1)
    columns = threads * slots * 2 + tail
    rng = np.random.default_rng(771)
    values = rng.normal(size=(rows, columns)).astype(np.float32)
    initial = (-0.25, 0.75) if softmax else (3.0, -0.75, 2.0)
    actual, tensor = _execute(
        lowered,
        values,
        rows=rows,
        threads=threads,
        groups=groups,
        initial=initial,
        softmax=softmax,
    )
    expected = _reference(values, threads * slots, initial, softmax=softmax)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-5)
    assert np.all(tensor.reads == (1 if resident else 2))


@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize("columns", [0, 1, 127, 128, 129])
@pytest.mark.parametrize("initial_zero", [False, True])
def test_empty_tail_and_nonfinite_sequences(
    softmax: bool, columns: int, initial_zero: bool
) -> None:
    _, lowered = _rewrite(_source(softmax=softmax))
    values = np.linspace(-3, 3, 2 * columns, dtype=np.float32).reshape(2, columns)
    if columns > 2:
        values[0, 1] = np.nan
        values[1, 2] = np.inf
    initial = (
        ((-np.inf, 0.0) if initial_zero else (-1.0, 2.0))
        if softmax
        else ((0.0, 0.0, 0.0) if initial_zero else (3.0, -1.0, 2.0))
    )
    actual, _ = _execute(
        lowered, values, rows=2, threads=32, groups=2, initial=initial, softmax=softmax
    )
    expected = _reference(values, 128, initial, softmax=softmax)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-5, equal_nan=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "store",
        "atomic",
        "unknown",
        "shadow",
        "carry",
        "undefined",
        "outer_if",
        "outer_loop",
        "asm",
        "bound_store",
        "prior_loop",
    ],
)
def test_sequence_rejects_unproved_effects_and_dependencies(mutation: str) -> None:
    source = _source()
    renames = {}
    if mutation == "store":
        source = source.replace(
            "        valid =", "        (x.iterator).store(value)\n        valid ="
        )
    elif mutation == "atomic":
        source = "cute.arch.atomic_add(x.iterator, cutlass.Float32(1))\n" + source
    elif mutation == "unknown":
        source = source.replace("centered * centered", "unmodelled(centered)")
    elif mutation == "shadow":
        source = source.replace(
            "        valid =", "        value = cutlass.Float32(4)\n        valid ="
        )
    elif mutation == "carry":
        source = source.replace(
            "        valid =", "        extra_new = mean + value\n        valid ="
        )
        renames = {"extra_new": "mean"}
    elif mutation == "undefined":
        source = source.replace("centered * centered", "centered * unavailable")
    elif mutation in {"outer_if", "outer_loop", "asm"}:
        prefix = {
            "outer_if": "if cute.arch.thread_idx()[0] < 16:\n",
            "outer_loop": "for trip in range(cute.arch.thread_idx()[0] + 1):\n",
            "asm": "if cute.arch.inline_asm('mov.u32 $0, %tid.x;', has_side_effects=False):\n",
        }[mutation]
        source = prefix + _indent(source)
    elif mutation == "bound_store":
        source = (
            "width = cutlass.Int32(metadata.iterator.load())\n"
            + source
            + "metadata.iterator.store(cutlass.Int32(0))\n"
        )
    elif mutation == "prior_loop":
        source = source.replace(
            "for offset in",
            "for warmup in range(1):\n    previous = cutlass.Float32(cute.arch.thread_idx()[0])\nfor offset in",
        )
        renames = {"previous": "mean"}
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(source, extra_renames=renames)


def test_sequence_requires_disjoint_written_storage() -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source(), disjoint=False)


@pytest.mark.parametrize(
    "extra",
    [
        "out.append(cutlass.Float32(1))",
        "unmodelled = x[0, 0]",
        "out[0, 0] = cutlass.Float32(1)",
    ],
)
def test_sequence_rejects_unmodelled_memory_effects(extra: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source() + extra + "\n")


@pytest.mark.parametrize(
    "extra",
    [
        "unhinted_u8 = cute.arch.load(x.iterator, cutlass.Uint8)",
        "unhinted_u32 = cute.arch.load(x.iterator, cutlass.Uint32)",
        "wrong_dtype = cute.arch.load(x.iterator, cutlass.Float64, cop='cs')",
        "bad_l2_kw = cute.arch.load(x.iterator, cutlass.Float32, level2_eviction_priority='evict_last')",
        "bad_cop = cute.arch.load(x.iterator, cutlass.Float32, cop='cv')",
        "bad_val = cute.arch.load(x.iterator, cutlass.Float32, cop=1)",
        "scalar_v = cute.arch.load(x.iterator, cutlass.Float32, cop='cs')\nbad_sub = scalar_v[0]",
    ],
)
def test_sequence_rejects_invalid_scalar_arch_loads(extra: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(_source() + extra + "\n")


def test_sequence_rejects_excessive_reduction_graph() -> None:
    source = _source().replace(
        "        valid =",
        "".join(f"        extra{i} = {_reduce('value')}\n" for i in range(17))
        + "        valid =",
    )
    with pytest.raises(exc.BackendUnsupported, match="sequence proof declined"):
        _rewrite(source)


def test_sequence_keeps_vector_load_and_loop_metadata() -> None:
    _, source = _rewrite(_source(vector=4), vector=4)
    assert source.count("cute.arch.load(") == 1
    assert "sequence_values" in source
    assert "cutlass.range_constexpr(4)" in source


@pytest.mark.parametrize("kind", ["welford", "softmax"])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("online_rewrite", [False, True])
def test_unchanged_examples_emit_logical_reduction_phases(
    kind: str,
    static: bool,
    dtype: torch.dtype,
    online_rewrite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    row_softmax = import_example("aot_example").row_softmax
    welford = import_example("welford").welford

    from helion._testing.cute_codegen import cpu_bind

    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "0" if online_rewrite else "1")
    function = welford.fn if kind == "welford" else row_softmax.fn
    kernel = helion.kernel(
        function, backend="cute", static_shapes=static, autotune_effort="none"
    )
    matrix = torch.empty((17, 77), dtype=dtype)
    arguments = (
        (torch.empty(77, dtype=dtype), torch.empty(77, dtype=dtype), matrix)
        if kind == "welford"
        else (matrix,)
    )
    count = 3 if kind == "welford" else 2
    config = helion.Config(
        block_sizes=[4, *([128] * (count - 1))],
        num_threads=[4, *([32] * (count - 1))],
        cute_vector_widths=[1, *([1] * (count - 1))],
        cute_lane_layouts=["blocked", *(["strided"] * (count - 1))],
        cute_reduction_sequence="resident",
        cute_cluster_n=1,
    )
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU-only test")),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(kernel, arguments)
        code = bound.to_code(config)
    assert "_helion_sequence_reduce" not in code
    assert "sequence_acc" in code
    # Preserve the original dependent-phase cache coverage with the rewrite
    # disabled. Independent dynamic max/sum sweeps have no intra-tile replay;
    # static one-trip sweeps can still use the existing sibling-loop cache.
    assert ("cute.make_rmem_tensor" in code) == (
        kind != "softmax" or not online_rewrite or static
    )
    if kind == "softmax":
        tree = ast.parse(code)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        reductions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func)
            in {"cute.arch.warp_reduction", "cute.arch.warp_reduction_sum"}
        ]
        assert sorted(ast.unparse(node.func) for node in reductions) == [
            "cute.arch.warp_reduction",
            "cute.arch.warp_reduction_sum",
        ]
        for node in reductions:
            current: ast.AST = node
            while current in parents:
                current = parents[current]
                if isinstance(current, ast.For):
                    assert isinstance(current.target, ast.Name)
                    assert current.target.id.startswith("tile_offset_")


@helion.kernel(static_shapes=True)
def _gelu_layernorm_two_pass(
    h: torch.Tensor, g: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    out = torch.empty([m, k], dtype=h.dtype, device=h.device)
    for tile_m in hl.tile(m):
        s1 = hl.zeros([tile_m], dtype=torch.float32)
        s2 = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            hs = h[tile_m, tile_k].to(torch.float32)
            u = hs * 0.5 * (torch.erf(hs * 0.7071067811865476) + 1.0)
            s1 = s1 + torch.sum(u, dim=-1)
            s2 = s2 + torch.sum(u * u, dim=-1)
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + 1e-12)
        for tile_k in hl.tile(k):
            hs = h[tile_m, tile_k].to(torch.float32)
            u = hs * 0.5 * (torch.erf(hs * 0.7071067811865476) + 1.0)
            gk = g[tile_k].to(torch.float32)
            bk = b[tile_k].to(torch.float32)
            out[tile_m, tile_k] = (
                ((u - mean[:, None]) * rstd[:, None]) * gk[None, :] + bk[None, :]
            ).to(h.dtype)
    return out


@helion.kernel(static_shapes=True)
def _res_layernorm_two_pass(
    r: torch.Tensor, y: torch.Tensor, g: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = r.size()
    out = torch.empty([m, k], dtype=r.dtype, device=r.device)
    for tile_m in hl.tile(m):
        s1 = hl.zeros([tile_m], dtype=torch.float32)
        s2 = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            h = r[tile_m, tile_k].to(torch.float32) + y[tile_m, tile_k].to(
                torch.float32
            )
            s1 = s1 + torch.sum(h, dim=-1)
            s2 = s2 + torch.sum(h * h, dim=-1)
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + 1e-5)
        for tile_k in hl.tile(k):
            h = r[tile_m, tile_k].to(torch.float32) + y[tile_m, tile_k].to(
                torch.float32
            )
            gk = g[tile_k].to(torch.float32)
            bk = b[tile_k].to(torch.float32)
            out[tile_m, tile_k] = (
                ((h - mean[:, None]) * rstd[:, None]) * gk[None, :] + bk[None, :]
            ).to(r.dtype)
    return out


@helion.kernel(static_shapes=True)
def _plain_layernorm_two_pass(
    x: torch.Tensor, g: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    out = torch.empty([m, k], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        s1 = hl.zeros([tile_m], dtype=torch.float32)
        s2 = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xs = x[tile_m, tile_k].to(torch.float32)
            s1 = s1 + torch.sum(xs, dim=-1)
            s2 = s2 + torch.sum(xs * xs, dim=-1)
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + 1e-5)
        for tile_k in hl.tile(k):
            xs = x[tile_m, tile_k].to(torch.float32)
            gk = g[tile_k].to(torch.float32)
            bk = b[tile_k].to(torch.float32)
            out[tile_m, tile_k] = (
                ((xs - mean[:, None]) * rstd[:, None]) * gk[None, :] + bk[None, :]
            ).to(x.dtype)
    return out


def test_resident_sequence_trims_one_trip_strided_lanes_and_caches_cross_loop() -> None:
    """Verify dead trailing-lane trimming (K=768 in B=1024 -> 3 live lanes)
    and maximal cross-loop expression caching for expensive (erf) and
    multi-load (r + y) two-pass norms, plus safety guards for blocked layout,
    multi-trip loops, and plain single-load LayerNorm."""
    bf = torch.bfloat16
    with cpu_target():
        # 1. GELU + LayerNorm (K=768, B=1024, T=32, V=8): 3 live lanes, single
        #    erf() pass cached in (24,) Float32 rmem, g/b prefetched in pass 1.
        b_gl = cpu_bind(
            _gelu_layernorm_two_pass,
            (
                torch.empty(64, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(768, dtype=bf),
            ),
        )
        cfg_gl = dict(b_gl.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": "resident",
        }
        b_gl.config_spec.normalize(cfg_gl, _fix_invalid=True)
        src_gl = b_gl.to_code(helion.Config(**cfg_gl))
        assert src_gl.count("cute.math.erf(") == 1
        assert "cute.make_rmem_tensor((24,), cutlass.Float32)" in src_gl
        assert src_gl.count("cutlass.range_constexpr(3)") == 2
        assert "cutlass.range_constexpr(4)" not in src_gl
        assert "_one_trip_packets_0" in src_gl

        # 2. Residual LayerNorm (K=768, B=1024, T=32, V=8): zero-preserving
        #    OOB trim to 3 lanes + cross-loop cache of h = r + y in (24,) rmem.
        b_rl = cpu_bind(
            _res_layernorm_two_pass,
            (
                torch.empty(64, 768, dtype=bf),
                torch.empty(64, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(768, dtype=bf),
            ),
        )
        cfg_rl = dict(b_rl.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": "resident",
        }
        b_rl.config_spec.normalize(cfg_rl, _fix_invalid=True)
        src_rl = b_rl.to_code(helion.Config(**cfg_rl))
        assert "cute.make_rmem_tensor((24,), cutlass.Float32)" in src_rl
        assert src_rl.count("cutlass.range_constexpr(3)") == 2
        assert "cutlass.range_constexpr(4)" not in src_rl

        # 3. Safety guards:
        #    (a) blocked layout must NOT trim lanes (stays at 4);
        cfg_blk = dict(cfg_gl) | {
            "cute_lane_layouts": ["blocked", "blocked", "blocked"],
        }
        b_gl.config_spec.normalize(cfg_blk, _fix_invalid=True)
        src_blk = b_gl.to_code(helion.Config(**cfg_blk))
        assert "cutlass.range_constexpr(4)" in src_blk

        #    (b) multi-trip K=2048 > B=1024 keeps dynamic origin/initialized
        #        guard and full 4 lanes;
        b_mt = cpu_bind(
            _gelu_layernorm_two_pass,
            (
                torch.empty(64, 2048, dtype=bf),
                torch.empty(2048, dtype=bf),
                torch.empty(2048, dtype=bf),
            ),
        )
        cfg_mt = dict(b_mt.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": "resident",
        }
        b_mt.config_spec.normalize(cfg_mt, _fix_invalid=True)
        src_mt = b_mt.to_code(helion.Config(**cfg_mt))
        assert "sequence_initialized" in src_mt
        assert "cutlass.range_constexpr(4)" in src_mt

        #    (c) plain single-load LayerNorm keeps _one_trip_packets (no extra
        #        Float32 sequence_values cache) while still trimming to 3 lanes.
        b_pln = cpu_bind(
            _plain_layernorm_two_pass,
            (
                torch.empty(64, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(768, dtype=bf),
            ),
        )
        cfg_pln = dict(b_pln.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": "resident",
        }
        b_pln.config_spec.normalize(cfg_pln, _fix_invalid=True)
        src_pln = b_pln.to_code(helion.Config(**cfg_pln))
        assert "cute.make_rmem_tensor" not in src_pln
        assert "_one_trip_packets_0" in src_pln
        assert src_pln.count("cutlass.range_constexpr(3)") == 2

        #    (d) reload schedule also trims dead trailing lanes for K=768.
        cfg_rel = dict(cfg_gl) | {"cute_reduction_sequence": "reload"}
        b_gl.config_spec.normalize(cfg_rel, _fix_invalid=True)
        src_rel = b_gl.to_code(helion.Config(**cfg_rel))
        assert "cute.make_rmem_tensor" not in src_rel
        assert src_rel.count("cutlass.range_constexpr(3)") == 2
        assert "cutlass.range_constexpr(4)" not in src_rel

        # 4. Seed check: (1, 32) and (1, 64) resident/reload seeds exist for K=768.
        res_nt = {
            tuple(s.config["num_threads"])
            for s in b_gl.config_spec.compiler_seed_configs
            if s.config.get("cute_reduction_sequence") == "resident"
        }
        assert (1, 32, 32) in res_nt
        assert (1, 64, 64) in res_nt

        # 5. A search that times the kernel alone cannot see stalls
        # behind its predecessor. Explicit configs still accept PDL.
        gen = ConfigGeneration(b_gl.config_spec)
        for seq_mode in ("resident", "reload"):
            pdl_cfg = dict(cfg_gl) | {
                "cute_reduction_sequence": seq_mode,
                "cute_pdl": True,
                "cute_pdl_release": "exit",
                "cute_pdl_spread": True,
            }
            explicit_cfg = dict(pdl_cfg)
            b_gl.config_spec.normalize(explicit_cfg, _fix_invalid=False)
            assert explicit_cfg["cute_pdl"] is True
            flat = gen.flatten(helion.Config(**explicit_cfg))
            assert flat[gen._key_to_flat_indices["cute_pdl"][0][0]] is False
            repaired_cfg = gen.unflatten(flat)
            assert repaired_cfg["cute_pdl"] is False
            assert gen.flatten(repaired_cfg) == flat
            proposal = helion.Config(**explicit_cfg)
            admitted, returned = b_gl.config_spec.search_proposal(proposal)
            assert admitted["cute_pdl"] is False
            assert "cute_pdl" in returned
            assert not admitted.config.get("cute_pdl_spread", False)
            assert "cute_pdl_release" not in admitted.config
            fixed, _ = b_gl.config_spec.search_proposal(proposal, {"cute_pdl": True})
            assert fixed["cute_pdl"] is True

            # A sequence override is applied after the search repairs the
            # proposal or flat candidate. Apply the hold to that schedule.
            scalar = helion.Config(
                **(explicit_cfg | {"cute_reduction_sequence": "scalar"})
            )
            override = {"cute_reduction_sequence": seq_mode}
            pinned = ConfigGeneration(b_gl.config_spec, overrides=override)
            admitted, _ = b_gl.config_spec.search_proposal(scalar, override)
            for forced in (
                pinned.layer_overrides(admitted),
                pinned.unflatten(pinned.flatten(scalar)),
            ):
                assert forced["cute_reduction_sequence"] == seq_mode
                assert forced["cute_pdl"] is False
        scalar_pdl = dict(b_gl.config_spec.default_config().config) | {
            "cute_reduction_sequence": "scalar",
            "cute_pdl": True,
        }
        b_gl.config_spec.normalize(scalar_pdl, _fix_invalid=False)
        flat_scalar = gen.flatten(helion.Config(**scalar_pdl))
        assert flat_scalar[gen._key_to_flat_indices["cute_pdl"][0][0]] is True


@pytest.mark.parametrize("regime", ["cycle", "flush"])
def test_sequence_pdl_behind_prelude(regime: str) -> None:
    with cpu_target():
        x = torch.empty(64, 768, dtype=torch.bfloat16)
        g = torch.empty(768, dtype=torch.bfloat16)
        kernel = helion.kernel(
            backend="cute", static_shapes=True, autotune_prelude_regime=regime
        )(_gelu_layernorm_two_pass.fn)
        spec = cpu_bind(kernel, (x, g, g.clone())).config_spec
        prelude = BenchmarkPrelude((PreludeStep(fn=lambda: None, args=()),), (x,))
        for sequence in ("resident", "reload"):
            cfg = helion.Config(
                block_sizes=[1, 1024, 1024],
                num_threads=[1, 32, 32],
                cute_lane_layouts=["blocked", "strided", "strided"],
                cute_vector_widths=[1, 8, 8],
                cute_reduction_sequence=sequence,
                cute_pdl=True,
            )
            for predecessor in (None, prelude):
                expected = regime == "cycle" and predecessor is not None
                with timed_behind(predecessor):
                    gen = ConfigGeneration(spec)
                    flat = gen.unflatten(gen.flatten(spec.normalized_config(cfg)))
                    proposal, _ = spec.search_proposal(cfg)
                    for candidate in (flat, proposal):
                        assert candidate["cute_reduction_sequence"] == sequence
                        assert candidate["cute_pdl"] is expected


def test_resident_sequence_trim_and_prune_soundness_guards() -> None:
    """Direct regression checks for consumer trim proof, cache-hit dead-assign
    pruning, and integer true-division dtype inference."""
    # 1. Negative offset from strided base must NOT be accepted as >= base.
    neg_loop = ast.parse(
        "for lane_2 in range(4):\n"
        "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
        "    shifted = lane_base_2 + cutlass.Int32(-256)\n"
        "    if 0 <= shifted and shifted < 768:\n"
        "        out.iterator.store(shifted)\n"
    ).body[0]
    assert isinstance(neg_loop, ast.For)
    assert (
        strided_live_lanes_for_consumer(
            neg_loop,
            origin_var="tile_offset_2",
            extent=768,
            lane_extent=4,
            live_out=set(),
            rename_groups={},
        )
        is None
    )

    # 2. Multi-assigned guard name, rebound base, and non-dominating conditional
    #    guard definitions must ALL be rejected by the consumer trim proof.
    for bad_src in (
        (
            "for lane_2 in range(4):\n"
            "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
            "    if cond:\n"
            "        g = True\n"
            "    else:\n"
            "        g = lane_base_2 < 768\n"
            "    if g:\n"
            "        out.iterator.store(lane_base_2)\n"
        ),
        (
            "for lane_2 in range(4):\n"
            "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
            "    lane_base_2 = lane_base_2 + cutlass.Int32(-256)\n"
            "    if 0 <= lane_base_2 and lane_base_2 < 768:\n"
            "        out.iterator.store(lane_base_2)\n"
        ),
        (
            "for lane_2 in range(4):\n"
            "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
            "    if cond:\n"
            "        g = lane_base_2 < 768\n"
            "    if g:\n"
            "        out.iterator.store(lane_base_2)\n"
        ),
        (
            "for lane_2 in range(4):\n"
            "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
            "    g = idx < 768\n"
            "    idx = lane_base_2 + cutlass.Int32(0)\n"
            "    if g and idx >= 256:\n"
            "        (out.iterator + (idx - 256)).store(cutlass.Float32(1))\n"
        ),
    ):
        bad_loop = ast.parse(bad_src).body[0]
        assert isinstance(bad_loop, ast.For)
        assert (
            strided_live_lanes_for_consumer(
                bad_loop,
                origin_var="tile_offset_2",
                extent=768,
                lane_extent=4,
                live_out=set(),
                rename_groups={},
            )
            is None
        )

    # 3. _prune_dead_pure_scalar_assigns must keep live-out values (last_value),
    #    loop-carried updates (acc via carried-read seed), and multi-step
    #    rebinding chains (v = ...; v = v * 2, exercising backward kill-before-use
    #    order) while dropping dead temps.
    prune_loop = ast.parse(
        "for lane_2 in range(3):\n"
        "    for vec_lane_2 in cutlass.range_constexpr(8):\n"
        "        dead_tmp = a + b\n"
        "        last_value = copied_value\n"
        "        acc = acc + x\n"
        "        acc = acc + y\n"
        "        out.iterator.store(acc)\n"
        "        v = copied_value + 1\n"
        "        v = v * 2\n"
        "        out.iterator.store(v)\n"
    ).body[0]
    assert isinstance(prune_loop, ast.For)
    _prune_dead_pure_scalar_assigns(
        prune_loop,
        vector_index=0,
        tensor_dtypes={},
        live_out={"last_value"},
        rename_groups={},
    )
    pruned_src = ast.unparse(prune_loop)
    assert "dead_tmp" not in pruned_src
    assert "last_value = copied_value" in pruned_src
    assert "acc = acc + x" in pruned_src
    assert "acc = acc + y" in pruned_src
    assert "v = copied_value + 1" in pruned_src
    assert "v = v * 2" in pruned_src

    # 4. Integer true division promotes to Float32 in CuTe DSL; dtype inference
    #    must return None instead of misclassifying it as Int32.
    int_div = ast.parse("a / b", mode="eval").body
    assert (
        _inferred_expr_dtype(int_div, {"a": "cutlass.Int32", "b": "cutlass.Int32"}, {})
        is None
    )
    fp_div = ast.parse("a / b", mode="eval").body
    assert (
        _inferred_expr_dtype(
            fp_div, {"a": "cutlass.Float32", "b": "cutlass.Float32"}, {}
        )
        == "cutlass.Float32"
    )

    # 5. Lane trimming declines when a per-thread assignment outlives the lane
    #    loop (live_out) or carries across lane iterations, including merged
    #    variable aliases in rename_groups.
    outlive_loop = ast.parse(
        "for lane_2 in range(4):\n"
        "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
        "    last_1 = lane_base_2\n"
        "    if lane_base_2 < 768:\n"
        "        out.iterator.store(last_1)\n"
    ).body[0]
    assert isinstance(outlive_loop, ast.For)
    assert (
        strided_live_lanes_for_consumer(
            outlive_loop,
            origin_var="tile_offset_2",
            extent=768,
            lane_extent=4,
            live_out=set(),
            rename_groups={},
        )
        == 3
    )
    assert (
        strided_live_lanes_for_consumer(
            outlive_loop,
            origin_var="tile_offset_2",
            extent=768,
            lane_extent=4,
            live_out={"last"},
            rename_groups={"last_1": "last"},
        )
        is None
    )
    carried_loop = ast.parse(
        "for lane_2 in range(4):\n"
        "    lane_base_2 = tile_offset_2 + (cutlass.Int32(lane_2) * 32 + cutlass.Int32(cute.arch.thread_idx()[0])) * 8\n"
        "    if lane_base_2 < 768:\n"
        "        out.iterator.store(carry)\n"
        "    carry_1 = carry + 1\n"
    ).body[0]
    assert isinstance(carried_loop, ast.For)
    assert (
        strided_live_lanes_for_consumer(
            carried_loop,
            origin_var="tile_offset_2",
            extent=768,
            lane_extent=4,
            live_out=set(),
            rename_groups={"carry_1": "carry"},
        )
        is None
    )

    # 6. Cache-hit scalar pruning runs liveness on canonical rename_groups
    #    names throughout: preserves merged pre-vector-loop carry updates and
    #    same-lane aliased defs/uses while dropping dead temps.
    pre_vec_loop = ast.parse(
        "for lane_2 in range(3):\n"
        "    out.iterator.store(carry)\n"
        "    for vec_lane_2 in cutlass.range_constexpr(8):\n"
        "        dead_tmp = a + b\n"
        "        carry_1 = copied_value + 1\n"
        "        x_1 = copied_value * 2\n"
        "        out.iterator.store(x)\n"
    ).body[0]
    assert isinstance(pre_vec_loop, ast.For)
    _prune_dead_pure_scalar_assigns(
        pre_vec_loop,
        vector_index=1,
        tensor_dtypes={},
        live_out=set(),
        rename_groups={"carry_1": "carry", "x_1": "x"},
    )
    pre_vec_src = ast.unparse(pre_vec_loop)
    assert "dead_tmp" not in pre_vec_src
    assert "carry_1 = copied_value + 1" in pre_vec_src
    assert "x_1 = copied_value * 2" in pre_vec_src


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_resident_sequence_trimmed_lanes_cuda_parity() -> None:
    """CUDA parity for one-trip trimmed strided lanes (resident and reload) +
    cross-loop expression caching (GELU + LayerNorm and Residual LayerNorm at
    non-pow2 K=768)."""
    torch.manual_seed(11)
    bf = torch.bfloat16
    k_dim = 768
    h = torch.randn(64, k_dim, device=CUDA_DEVICE, dtype=bf) * 0.4
    r = torch.randn(64, k_dim, device=CUDA_DEVICE, dtype=bf) * 0.4
    g = torch.randn(k_dim, device=CUDA_DEVICE, dtype=bf) * 0.5 + 1.0
    b = torch.randn(k_dim, device=CUDA_DEVICE, dtype=bf) * 0.2
    ref_gl = F.layer_norm(
        F.gelu(h.float()), (k_dim,), g.float(), b.float(), eps=1e-12
    ).to(bf)
    ref_rl = F.layer_norm(
        r.float() + h.float(), (k_dim,), g.float(), b.float(), eps=1e-5
    ).to(bf)
    for schedule in ("resident", "reload"):
        b_gl = _gelu_layernorm_two_pass._bind_isolated((h, g, b))
        cfg_gl = dict(b_gl.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": schedule,
        }
        b_gl.config_spec.normalize(cfg_gl, _fix_invalid=True)
        got_gl = b_gl.compile_config(helion.Config(**cfg_gl))(h, g, b)
        torch.testing.assert_close(got_gl, ref_gl, atol=2e-2, rtol=2e-2)

        b_rl = _res_layernorm_two_pass._bind_isolated((r, h, g, b))
        cfg_rl = dict(b_rl.config_spec.default_config().config) | {
            "block_sizes": [1, 1024, 1024],
            "cute_lane_layouts": ["blocked", "strided", "strided"],
            "cute_vector_widths": [1, 8, 8],
            "num_threads": [1, 32, 32],
            "cute_reduction_sequence": schedule,
        }
        b_rl.config_spec.normalize(cfg_rl, _fix_invalid=True)
        got_rl = b_rl.compile_config(helion.Config(**cfg_rl))(r, h, g, b)
        torch.testing.assert_close(got_rl, ref_rl, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_resident_sequence_multitrip_cross_loop_cuda_parity() -> None:
    """CUDA parity for multi-trip K=2048 resident sequence cross-loop caching."""
    torch.manual_seed(12)
    bf = torch.bfloat16
    k_dim = 2048
    h = torch.randn(64, k_dim, device=CUDA_DEVICE, dtype=bf) * 0.4
    r = torch.randn(64, k_dim, device=CUDA_DEVICE, dtype=bf) * 0.4
    g = torch.randn(k_dim, device=CUDA_DEVICE, dtype=bf) * 0.5 + 1.0
    b = torch.randn(k_dim, device=CUDA_DEVICE, dtype=bf) * 0.2

    b_gl = _gelu_layernorm_two_pass._bind_isolated((h, g, b))
    cfg_gl = dict(b_gl.config_spec.default_config().config) | {
        "block_sizes": [1, 1024, 1024],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_vector_widths": [1, 8, 8],
        "num_threads": [1, 32, 32],
        "cute_reduction_sequence": "resident",
    }
    b_gl.config_spec.normalize(cfg_gl, _fix_invalid=True)
    got_gl = b_gl.compile_config(helion.Config(**cfg_gl))(h, g, b)
    ref_gl = F.layer_norm(
        F.gelu(h.float()), (k_dim,), g.float(), b.float(), eps=1e-12
    ).to(bf)
    torch.testing.assert_close(got_gl, ref_gl, atol=2e-2, rtol=2e-2)

    b_rl = _res_layernorm_two_pass._bind_isolated((r, h, g, b))
    cfg_rl = dict(b_rl.config_spec.default_config().config) | {
        "block_sizes": [1, 1024, 1024],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_vector_widths": [1, 8, 8],
        "num_threads": [1, 32, 32],
        "cute_reduction_sequence": "resident",
    }
    b_rl.config_spec.normalize(cfg_rl, _fix_invalid=True)
    got_rl = b_rl.compile_config(helion.Config(**cfg_rl))(r, h, g, b)
    ref_rl = F.layer_norm(
        r.float() + h.float(), (k_dim,), g.float(), b.float(), eps=1e-5
    ).to(bf)
    torch.testing.assert_close(got_rl, ref_rl, atol=2e-2, rtol=2e-2)


CUDA_DEVICE = "cuda"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "kind,shape,dtype,static,tile,threads,vector,schedule,nonfinite",
    [
        pytest.param(
            "welford",
            (1024, 512),
            torch.float32,
            True,
            (4, 512),
            32,
            4,
            "resident",
            False,
            id="welford-original0",
        ),
        pytest.param(
            "welford",
            (16384, 1024),
            torch.float32,
            False,
            (4, 1024),
            64,
            4,
            "resident",
            False,
            id="welford-original1",
        ),
        pytest.param(
            "welford",
            (65536, 2048),
            torch.float32,
            True,
            (4, 2048),
            32,
            4,
            "resident",
            False,
            id="welford-original2",
        ),
        pytest.param(
            "welford",
            (65536, 2048),
            torch.float32,
            True,
            (4, 2048),
            32,
            4,
            "reload",
            False,
            id="welford-original2-reload",
        ),
        pytest.param(
            "welford",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            False,
            id="welford-dynamic-tail",
        ),
        pytest.param(
            "welford",
            (129, 2057),
            torch.float32,
            True,
            (1, 512),
            128,
            1,
            "resident",
            False,
            id="welford-multiple-tiles",
        ),
        pytest.param(
            "welford",
            (17, 80),
            torch.bfloat16,
            True,
            (4, 512),
            32,
            8,
            "resident",
            False,
            id="welford-bf16-tail",
        ),
        pytest.param(
            "welford",
            (17, 256),
            torch.float16,
            False,
            (1, 512),
            64,
            4,
            "resident",
            False,
            id="welford-fp16-tail",
        ),
        pytest.param(
            "softmax",
            (256, 256),
            torch.bfloat16,
            False,
            (1, 256),
            32,
            4,
            "resident",
            False,
            id="softmax-original0",
        ),
        pytest.param(
            "softmax",
            (1024, 1024),
            torch.bfloat16,
            False,
            (1, 1024),
            128,
            4,
            "resident",
            False,
            id="softmax-original1",
        ),
        pytest.param(
            "softmax",
            (4096, 4096),
            torch.bfloat16,
            False,
            (1, 4096),
            128,
            8,
            "resident",
            False,
            id="softmax-original-large",
        ),
        pytest.param(
            "softmax",
            (128, 4096),
            torch.float16,
            True,
            (1, 4096),
            128,
            8,
            "reload",
            False,
            id="softmax-fp16-reload",
        ),
        pytest.param(
            "softmax",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            False,
            id="softmax-dynamic-tail",
        ),
        pytest.param(
            "softmax",
            (17, 513),
            torch.bfloat16,
            False,
            (1, 256),
            64,
            1,
            "resident",
            False,
            id="softmax-multiple-tiles",
        ),
        pytest.param(
            "welford",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            True,
            id="welford-nonfinite",
        ),
        pytest.param(
            "softmax",
            (17, 77),
            torch.float32,
            False,
            (4, 128),
            32,
            1,
            "resident",
            True,
            id="softmax-nonfinite",
        ),
    ],
)
def test_resident_sequence_original_examples_and_mutated_graphs(
    kind: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
    static: bool,
    tile: tuple[int, int],
    threads: int,
    vector: int,
    schedule: str,
    nonfinite: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These original cases exercise the dependent max/sum phase cache. The
    # active online rewrite has separate sequence and bounded-cache coverage.
    monkeypatch.setenv("HELION_DISABLE_ONLINE_TO_3PASS", "1")
    kernel = helion.kernel(
        welford.fn if kind == "welford" else row_softmax.fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    rows, columns = shape
    args = (torch.empty(shape, dtype=dtype, device=CUDA_DEVICE),)
    if kind == "welford":
        args = (
            torch.empty(columns, dtype=dtype, device=CUDA_DEVICE),
            torch.empty(columns, dtype=dtype, device=CUDA_DEVICE),
            *args,
        )
    count = 2 if kind == "welford" else 1
    config = helion.Config(
        block_sizes=[tile[0], *([tile[1]] * count)],
        num_threads=[tile[0], *([threads] * count)],
        cute_vector_widths=[1, *([vector] * count)],
        cute_lane_layouts=["blocked", *(["strided"] * count)],
        cute_reduction_sequence=schedule,
        cute_cluster_n=1,
    )
    bound = kernel.bind(args)
    code = bound.to_code(config)
    assert "sequence_acc" in code
    assert "_helion_sequence_reduce" not in code
    if schedule == "resident":
        assert "sequence_values" in code
    if artifact_root := os.environ.get("HELION_SEQUENCE_ARTIFACT_DIR"):
        artifact = Path(artifact_root)
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "generated.py").write_text(code)
        (artifact / "config.json").write_text(
            json.dumps(dict(bound.config_spec.normalized_config(config)), indent=2)
            + "\n"
        )
    compiled = bound.compile_config(config)

    def mutate(values: tuple[torch.Tensor, ...], seed: int) -> None:
        torch.manual_seed(seed)
        for value in values:
            value.uniform_(-0.5, 0.5)
        if seed == 1802:
            values[-1].zero_()
        if nonfinite:
            values[-1][0, 0] = float("nan")
            values[-1][1, 0] = float("inf")

    def check(actual: torch.Tensor, values: tuple[torch.Tensor, ...]) -> None:
        if kind == "welford":
            weight, bias, x = values
            expected = F.layer_norm(
                x.float(), (columns,), weight.float(), bias.float(), eps=1e-5
            ).to(dtype)
        else:
            expected = torch.softmax(values[0].float(), dim=-1).to(dtype)
        # Stricter than the study's default 1e-2 relative/absolute floor;
        # do not relax this if any configuration fails correctness.
        atol = 2e-5 if dtype == torch.float32 else 1e-3
        torch.testing.assert_close(
            actual, expected, rtol=1e-2, atol=atol, equal_nan=True
        )
        if kind == "softmax":
            finite_rows = torch.isfinite(expected).all(dim=-1)
            torch.testing.assert_close(
                actual[finite_rows].float().sum(-1),
                torch.ones_like(actual[finite_rows, 0], dtype=torch.float32),
                rtol=2e-3,
                atol=2e-3,
            )

    for seed in (1801, 1802, 1803):
        mutate(args, seed)
        actual = compiled(*args)
        torch.cuda.synchronize()
        check(actual, args)
    replacements = tuple(torch.empty_like(value) for value in args)
    mutate(replacements, 1804)
    actual = compiled(*replacements)
    torch.cuda.synchronize()
    check(actual, replacements)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(*args)
    for seed in (1805, 1806, 1807):
        mutate(args, seed)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        check(captured, args)
