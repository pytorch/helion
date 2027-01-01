"""CPU codegen of tcgen05 epilogues that store or atomically accumulate row
reductions of the accumulator per output tile (``tcgen05.row_reduction``).

``part[tile_m, tile_n.id] = torch.sum(chain(acc), -1)`` (or ``torch.amax``)
and relaxed FP32 atomic sums ``hl.atomic_add(dest, [*leads, tile_m],
torch.sum(chain(acc), -1), sem="relaxed")`` are sinks of the matmul's epilogue:
one walk over the accumulator's TMEM subtiles folds every sink into registers
and writes one value per row and N tile (or emits one relaxed atomic per row),
beside the tile stores or without one; a sink of a stored value rides that
store's own loop instead, whatever epilogue inputs produced the value.
The GPU side is ``test_cute_tcgen05_row_reduction_gpu``. The baselines that a
search compares such partial sums with, those of columns too, are here as well.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import target_facts
from helion._compiler.cute.cute_mma import _trace_mma_to_stores
from helion._compiler.cute.dense_aligned_n import carrier_n
from helion._compiler.cute.dense_aligned_n import one_cta_aligned_n_defaults
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05.row_reduction import tcgen05_row_reduction_sinks
from helion._compiler.cute.tcgen05_config import facts as tcgen05_facts
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_schedule_facts import analyze_native_gemm
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_row_reduction import bmm_xy_partials
from helion._testing.cute_row_reduction import configured
from helion._testing.cute_row_reduction import ln_args
from helion._testing.cute_row_reduction import matmul_args
from helion._testing.cute_row_reduction import mm_acc_stats
from helion._testing.cute_row_reduction import mm_res_ln_stats
from helion._testing.cute_row_reduction import mm_row_stats
from helion._testing.cute_row_reduction import mm_rowsum
from helion._testing.cute_row_reduction import mm_rowsum_then_relu
from helion._testing.cute_row_reduction import partials
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

CPU_DEVICE = "cpu"

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    # B200's 148 SMs, which the default tile heuristics size waves from
    with (
        cpu_codegen_target(),
        forbid_cuda_work(),
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
    ):
        yield


def _stats_args(m: int, n: int, k: int, block_n: int) -> tuple[torch.Tensor, ...]:
    x, w = matmul_args(m, n, k, device=CPU_DEVICE)
    parts = [torch.empty(m, -(-n // block_n)) for _ in range(3)]
    return (x, w, *parts)


def _code(bound: BoundKernel, **overrides: object) -> str:
    return bound.to_code(configured(bound, overrides))


def _walk(code: str) -> str:
    """The sinks' walk: from its TMEM partition to the end of its block."""
    start = code.index("tcgen05_red_tAcc = ")
    end = code.find("\n        # src[", start)
    return code[start : end if end >= 0 else len(code)]


def _matmul(bound: BoundKernel) -> torch.fx.Node:
    (node,) = (
        node
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is torch.ops.aten.addmm.default
    )
    return node


def test_row_statistics_are_three_sinks() -> None:
    """The sum, the sum of squares and the maximum of the rounded rows are
    sinks; the rounded output is the only tile store."""
    bound = mm_row_stats._bind_isolated(_stats_args(1024, 1024, 512, 128))
    graphs = bound.host_function.device_ir.graphs
    with bound.env, bound.host_function:
        node = _matmul(bound)
        sinks = tcgen05_row_reduction_sinks(graphs, node)
        stores = _trace_mma_to_stores(node, graphs)
    assert [(s.reduction_type, s.identity) for s in sinks] == [
        ("sum", 0.0),
        ("sum", 0.0),
        ("max", -math.inf),
    ]
    # Every chain rounds to bf16; the sum of squares multiplies the carrier
    # by itself.
    assert all("to_torch.bfloat16" in repr(s.chain.steps[0]) for s in sinks)
    assert "op_name='mul'" in repr(sinks[1].chain.steps[-1])
    assert all(len(s.owned) == 2 for s in sinks)
    assert stores is not None
    assert [store.args[0].args[0] for store in stores] == ["out"]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_mins(x: torch.Tensor, w: torch.Tensor, part: torch.Tensor) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m.id, tile_n] = torch.amin(acc, 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_stored_twice(
    x: torch.Tensor, w: torch.Tensor, part: torch.Tensor, twice: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        rows = torch.sum(acc, -1)
        part[tile_m, tile_n.id] = rows
        twice[tile_m, tile_n.id] = rows * 2.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_column(x: torch.Tensor, w: torch.Tensor, part: torch.Tensor) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id + 1] = torch.sum(acc, -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_beside_residual(
    x: torch.Tensor, w: torch.Tensor, res: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty_like(res)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, -1)
        out[tile_m, tile_n] = (acc + res[tile_m, tile_n].to(torch.float32)).to(
            res.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_beside_impure_asm(
    x: torch.Tensor,
    w: torch.Tensor,
    part: torch.Tensor,
    side: torch.Tensor,
    seed: torch.Tensor,
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, -1)
        side[tile_m.id, tile_n.id] = hl.inline_asm_elementwise(
            "mov.b32 $0, $1;",
            "=r,r",
            [seed[0]],
            dtype=torch.float32,
            is_pure=False,
            pack=1,
        )


def _not_sink_cases() -> dict[str, tuple[object, tuple[torch.Tensor, ...]]]:
    x, w = matmul_args(1024, 512, 256, device=CPU_DEVICE)
    parts = torch.empty(1024, 8)
    res = torch.empty(1024, 512, dtype=torch.bfloat16)
    return {
        # Inline assembly that could hide a store sits in the kernel.
        "opaque_asm": (
            _sum_beside_impure_asm,
            (x, w, parts, torch.empty(8, 4), torch.zeros(1)),
        ),
        # The partials share the residual's storage: storing them ahead of
        # the residual's read would change the output.
        "destination_aliases_input": (
            _sum_beside_residual,
            (x, w, res, res[:, :8]),
        ),
        # ``amin`` is not among the lowered reduction ops.
        "column_mins": (_column_mins, (x, w, torch.empty(16, 512))),
        # The sum has a second user besides its store.
        "stored_twice": (_sum_stored_twice, (x, w, parts, torch.empty_like(parts))),
        # The store's column is not the N tile's index.
        "shifted_column": (_shifted_column, (x, w, torch.empty(1024, 9))),
    }


@pytest.mark.parametrize("case", sorted(_not_sink_cases()))
def test_other_reductions_are_no_sinks(case: str) -> None:
    kernel, args = _not_sink_cases()[case]
    bound = kernel._bind_isolated(args)  # pyrefly: ignore [missing-attribute]
    with bound.env, bound.host_function:
        assert (
            tcgen05_row_reduction_sinks(
                bound.host_function.device_ir.graphs, _matmul(bound)
            )
            == ()
        )
    assert not bound.config_spec.tcgen05.search_enabled
    bound.to_code(bound.config_spec.default_config())


# How the TMEM load spreads a CTA's rows over the epilogue threads: one row
# per thread (a 256x256 CTA pair), two warps per row (the bm=128 CTA pair:
# 1024^3's default) or lanes sharing two rows per thread (a 64-row tile).
_OWNERSHIP = {
    "thread": ((4096, 4096, 512), 256, {}),
    "warp_pair": ((1024, 1024, 512), 128, {}),
    "lanes": (
        (1024, 1024, 512),
        128,
        {"block_sizes": [64, 128, 64], "pid_type": "flat", "tcgen05_cluster_m": 1},
    ),
}


@pytest.mark.parametrize("ownership", sorted(_OWNERSHIP))
def test_one_walk_stores_every_sink(ownership: str) -> None:
    """The three sinks of the accumulator share one TMEM walk, which
    releases the accumulator after the rounded output's store read it; the
    threads that share a row combine their halves through shared memory or
    lane shuffles."""
    (m, n, k), block_n, overrides = _OWNERSHIP[ownership]
    bound = mm_acc_stats._bind_isolated(_stats_args(m, n, k, block_n))
    code = _code(bound, **overrides)
    walk = _walk(code)
    assert code.count("for _tcgen05_subtile in cutlass.range(tcgen05_red_") == 1
    assert len(re.findall(r"\.store\(cutlass\.Float32\(", walk)) == (
        6 if ownership == "lanes" else 3
    )
    tile_store = code[: code.index("tcgen05_red_tAcc = ")]
    assert "consumer_release" in walk
    assert "acc_pipeline.consumer_release" not in tile_store.split("@cute.kernel")[-1]
    assert ("tcgen05_red_exchange" in walk) == (ownership == "warp_pair")
    assert ("shuffle_sync_bfly" in walk) == (ownership == "lanes")


def test_a_sink_before_the_tile_store_waits_for_the_accumulator() -> None:
    """Stored first, the row sums' walk waits for the accumulator; the tile
    store after it releases the accumulator and keeps the plan's TMA store
    descriptor, which only a second tile store renames."""
    x, w = matmul_args(2048, 1024, 512, device=CPU_DEVICE)
    bound = mm_rowsum_then_relu._bind_isolated((x, w, torch.empty(2048, 8)))
    code = _code(bound)
    walk = _walk(code)
    after_walk = code[code.index(walk) + len(walk) :]
    assert "consumer_wait" in walk and "consumer_release" not in walk
    assert "acc_pipeline.consumer_release" in after_walk
    assert "consumer_wait(tcgen05_acc_consumer_state)" not in after_walk
    assert "tcgen05_tma_store_atom_1" not in code


@pytest.mark.parametrize("size", (1024, 4096))
def test_sinks_alone_store_no_tile(size: int) -> None:
    """Row sums over a tunable N tile with no tile store: no D TensorMap,
    and the walk both waits for the accumulator and releases it. At 4096
    the default is no direct-entry tile, which needs the TMA store."""
    bound = mm_rowsum._bind_isolated(matmul_args(size, size, 512, device=CPU_DEVICE))
    code = _code(bound)
    walk = _walk(code)
    assert "tcgen05_tma_store_atom" not in code
    assert "consumer_wait" in walk and "consumer_release" in walk
    assert f"({size} + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0" in code


@pytest.mark.parametrize("n", (1024, 1000), ids=("whole_n", "n_edge"))
def test_columns_past_n_read_the_identity(n: int) -> None:
    """Past N the accumulator holds TMA's zeros; the walk replaces them by
    each reduction's identity, and only where an N tile can cross N."""
    bound = mm_acc_stats._bind_isolated(_stats_args(1024, n, 512, 128))
    walk = _walk(
        _code(
            bound,
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
        )
    )
    assert ("tcgen05_red_col_ok" in walk) == (n % 128 != 0)
    if n % 128:
        assert "float('-inf'))" in walk


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum_into_its_own_partials(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    block_n = hl.register_block_size(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    part = torch.empty(
        [m, helion.cdiv(n, block_n)], dtype=torch.float32, device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        v = acc.to(x.dtype)
        out[tile_m, tile_n] = v
        part[tile_m, tile_n.id] = torch.sum(v.to(torch.float32), 1)
    return out, part


@pytest.mark.parametrize("n,k,tile_n", [(4096, 1024, 0), (2112, 7168, 240)])
def test_row_partials_exclude_paired_m_subtiles(n: int, k: int, tile_n: int) -> None:
    x = torch.empty(4096, k, dtype=torch.bfloat16)
    wt = torch.empty(n, k, dtype=torch.bfloat16)
    bound = mm_rowsum_into_its_own_partials._bind_isolated((x, wt.T))
    spec = bound.config_spec
    # The kernel registers the N block first, so block_sizes is [N, M, K].
    seeds = spec.compiler_seed_configs
    assert all(seed["block_sizes"][1] != 512 for seed in seeds)
    config = next(
        dict(seed.config)
        for seed in seeds
        if seed["block_sizes"] == [256, 256, 64]
        and seed.get("tcgen05_tile_n", 0) == tile_n
        and (tile_n != 0 or seed.get("tcgen05_persistence_model") == "clc_persistent")
    )
    config["block_sizes"] = [256, 512, 64]
    spec.normalize(config, _fix_invalid=True)
    assert config["block_sizes"] == [256, 256, 64]
    assert config.get("tcgen05_tile_n", 0) == tile_n
    assert "tcgen05_red_" in bound.to_code(helion.Config(**config))


@pytest.mark.parametrize("k_major", [True, False])
def test_row_partials_walk_the_clc_pairs_groups_of_m_tiles(k_major: bool) -> None:
    x = torch.empty(8192, 4096, dtype=torch.bfloat16)
    w = (
        torch.empty(32768, 4096, dtype=torch.bfloat16).T
        if k_major
        else torch.empty(4096, 32768, dtype=torch.bfloat16)
    )
    with patch.object(target_facts, "l2_bytes", return_value=129 << 20):
        bound = mm_rowsum_into_its_own_partials._bind_isolated((x, w))
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed["block_sizes"] == [256, 256, 64]
            and seed.get("tcgen05_persistence_model") == "clc_persistent"
            and seed.get("tcgen05_cluster_n", 1) == 1
            and seed.get("tcgen05_ab_stages") == 6
        ]
    assert [seed["l2_groupings"] for seed in seeds] == [[16]]
    code = bound.to_code(seeds[0])
    assert "group_size_m = 16" in code
    assert "tcgen05_red_" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum_into_power_of_two_partials(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    block_n = hl.register_block_size(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    part = torch.empty(
        [m, helion.cdiv(n, helion.next_power_of_2(block_n))],
        dtype=torch.float32,
        device=x.device,
    )
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        v = acc.to(x.dtype)
        out[tile_m, tile_n] = v
        part[tile_m, tile_n.id] = torch.sum(v.to(torch.float32), 1)
    return out, part


def test_the_aligned_n_tile_takes_only_partials_of_its_physical_tiles() -> None:
    """An aligned-N tile (``tcgen05_tile_n``) runs a physical width narrower
    than the N block, and a sink stores one partial per tile it runs
    (``part[tile_m, tile_n.id]``). Partials sized from the 256 block hold
    four columns at N = 1024, where 192-wide tiles would write six: the
    plan refuses them, the dense pair and the single-CTA tile alike, and
    the search samples no aligned width. A buffer the kernel allocates from
    its block size as ``cdiv(n, block_n)`` counts the tiles at the projected
    width; one sized from another helper of the block size (the 256 that
    ``next_power_of_2`` makes of 192) does not, and is refused as well."""
    pair = aligned_n_bf16_config(tcgen05_tile_n=192, tcgen05_ab_stages=6)
    one_cta = helion.Config.from_dict(
        {
            **one_cta_aligned_n_defaults(),
            "tcgen05_tile_n": 96,
            "block_sizes": [128, carrier_n(96), 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_ab_stages": 4,
            "tcgen05_c_stages": 2,
        }
    )
    for config, block_n in ((pair, 256), (one_cta, carrier_n(96))):
        fixed = mm_row_stats._bind_isolated(_stats_args(1024, 1024, 512, block_n))
        state = fixed.config_spec._cute_tcgen05_config
        tiles = -(-1024 // block_n)
        assert state.dense_gemm_facts.row_reduction_partials == (tiles,) * 3
        assert tcgen05_facts._dense_aligned_n_plan(state, dict(config.config)) is None
        assert tcgen05_facts._dense_aligned_n_widths(state) == ()
        with pytest.raises(exc.InvalidConfig, match="one column per physical N tile"):
            fixed.to_code(config)
        owned = mm_rowsum_into_its_own_partials._bind_isolated(
            matmul_args(1024, 1024, 512, device=CPU_DEVICE)
        )
        owned_state = owned.config_spec._cute_tcgen05_config
        assert owned_state.dense_gemm_facts.row_reduction_partials == (None,)
        # (the facts enter the environment and host function themselves)
        native = analyze_native_gemm(owned.env, owned.host_function.device_ir)
        assert native is not None and native.row_reduction_partials == (None,)
        assert (
            tcgen05_facts._dense_aligned_n_plan(owned_state, dict(config.config))
            is not None
        )
        rounded = mm_rowsum_into_power_of_two_partials._bind_isolated(
            matmul_args(1024, 1024, 512, device=CPU_DEVICE)
        )
        rounded_state = rounded.config_spec._cute_tcgen05_config
        assert rounded_state.dense_gemm_facts.row_reduction_partials == (-1,)
        assert (
            tcgen05_facts._dense_aligned_n_plan(rounded_state, dict(config.config))
            is None
        )
    code = owned.to_code(pair)
    (store,) = (line for line in code.splitlines() if "part.layout.stride[1]" in line)
    # (the stride is cast to the index dtype, Int64 under HELION_INDEX_DTYPE=int64)
    stride = f"{owned.env.index_type()}(part.layout.stride[1])"
    assert f"// cutlass.Int32(192)) * {stride}" in store
    # (the launch sizes ``part`` from the same projected block size)
    assert re.search(r"^_BLOCK_SIZE_\d+ = 192$", code, re.MULTILINE)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_colsum_into_its_own_partials(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    block_m = hl.register_block_size(m)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    part = torch.empty(
        [helion.cdiv(m, block_m), n], dtype=torch.float32, device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        v = acc.to(x.dtype)
        out[tile_m, tile_n] = v
        part[tile_m.id, tile_n] = torch.sum(v.to(torch.float32), 0)
    return out, part


@contextmanager
def _partials_provider(
    kernel: helion.Kernel[Any], m: int, n: int, k: int
) -> Iterator[tuple[BoundKernel, LocalBenchmarkProvider]]:
    args = matmul_args(m, n, k, device=CPU_DEVICE)
    bound = kernel._bind_isolated(args)
    with skip_accuracy_baseline():
        provider = LocalBenchmarkProvider(
            bound,
            bound.settings,
            bound.config_spec,
            args,
            AutotuningLogger(bound.settings),
            AutotuneMetrics(),
        )
    try:
        yield bound, provider
    finally:
        provider.cleanup()


def test_baseline_matches_the_physical_columns_of_the_returned_partials() -> None:
    kernel = mm_rowsum_into_its_own_partials
    with _partials_provider(kernel, 1024, 1024, 512) as (bound, provider):
        # Both search blocks are 256. The host allocates four columns for
        # one and six for the other, using the physical width in cdiv.
        ordinary = aligned_n_bf16_config(tcgen05_tile_n=0, tcgen05_ab_stages=4)
        narrow = aligned_n_bf16_config(tcgen05_tile_n=192, tcgen05_ab_stages=6)
        assert provider._output_shape_key(ordinary) == (256,)
        assert provider._output_shape_key(narrow) == (192,)
        provider._last_baseline_config = bound.config_spec.default_config()
        assert provider._shape_matched_baseline_templates(narrow)
        for base, target, width in ((ordinary, narrow, 192), (narrow, ordinary, 256)):
            matched = provider._config_with_output_block_sizes(base, target)
            assert matched is not None
            assert provider._output_shape_key(matched) == (width,)
            assert f"block_n = {width}\n" in bound.to_code(matched)


def test_narrow_partials_when_the_reference_tile_cannot_be_resized() -> None:
    kernel = mm_rowsum_into_its_own_partials
    with _partials_provider(kernel, 4096, 4096, 4096) as (bound, provider):
        # Search repair maps the primary's two-CTA schedule back to 256x256.
        # The reference can still use a 128-row tile with a narrower N.
        provider._last_baseline_config = bound.config_spec.default_config()
        seeds = {
            provider._baseline_config_key(s)
            for s in bound.config_spec.autotune_seed_configs()
        }
        for width in (16, 64, 128):
            target = helion.Config(block_sizes=[width, 128, 16])
            (matched,) = provider._shape_matched_baseline_templates(target)
            assert matched.block_sizes[-1] == 64
            assert provider._baseline_config_key(matched) not in seeds
            assert f"block_n = {width}\n" in bound.to_code(matched)


@pytest.mark.parametrize("m", [7864, 7808])
def test_column_partials_of_a_tile_that_takes_two_ctas(m: int) -> None:
    kernel = mm_colsum_into_its_own_partials
    with (
        gb300_target(),
        _partials_provider(kernel, m, 3072, 768) as (bound, provider),
    ):
        # The first baseline and the reference run on one CTA, which goes back
        # to 128 rows a tile. For 7864 rows they return 62 partial sums, and a
        # candidate with tiles of 256 rows, which take two CTAs, returns 31.
        # One CTA is persistent at 7808 rows, 61 tiles of 128, and not at 7864.
        spec = bound.config_spec
        provider._last_baseline_config = default = spec.default_config()
        assert provider._output_shape_key(default) == (128,)
        targets = [
            seed
            for seed in spec.compiler_seed_configs
            if provider._output_shape_key(seed) == (256,)
        ]
        assert targets
        # A config of a user can leave out the number of CTAs.
        targets.append(helion.Config(block_sizes=targets[0].block_sizes))
        baselines = {}
        for target in targets:
            (matched,) = provider._shape_matched_baseline_templates(target)
            assert provider._output_shape_key(matched) == (256,)
            baselines[provider._baseline_config_key(matched)] = matched
        (matched,) = baselines.values()
        assert "block_m = 256\n" in bound.to_code(matched)


def test_the_pair_hand_off_is_charged_on_the_128_row_pair_only() -> None:
    """Only the bm=128 CTA pair's warps share rows and hand them off through
    shared memory: its arena prices 256 B per sink, the 256-row pair's none."""
    bound = mm_row_stats._bind_isolated(_stats_args(1024, 1024, 512, 128))
    facts = bound.config_spec._cute_tcgen05_config.pipeline_smem_facts
    assert facts is not None and facts.exchange_bytes == 3 * 256
    bare = facts._replace(exchange_bytes=0)
    stages = {"bk": 64, "ab_stages": 4, "c_stages": 2, "acc_stages": 2}
    for bm, charged in ((128, 3 * 256), (256, 0)):
        assert (
            pipeline_smem_bytes(facts, bm=bm, bn=128, **stages)
            - pipeline_smem_bytes(bare, bm=bm, bn=128, **stages)
            == charged
        )


@pytest.mark.parametrize("ownership", sorted(_OWNERSHIP))
def test_the_store_walk_folds_sinks_of_its_stored_value(ownership: str) -> None:
    """LayerNorm sums of ``bias + residual``: their chain loads epilogue
    inputs, which no walk of their own renders, so the stored value's walk
    folds them right after it computes each subtile (one FP32 sum per
    thread where a thread holds one row, fragments on the 64-row tile) and
    stores the rows after its loop, releasing the accumulator itself."""
    (m, n, k), block_n, overrides = _OWNERSHIP[ownership]
    x, w = matmul_args(m, n, k, device=CPU_DEVICE)
    bias, res = ln_args(m, n, device=CPU_DEVICE)
    parts = [torch.empty(m, -(-n // block_n)) for _ in range(2)]
    bound = mm_res_ln_stats._bind_isolated((x, w, bias, res, *parts))
    code = _code(bound, **overrides)
    assert "tcgen05_red_tAcc" not in code
    loop = code[code.index("for _tcgen05_subtile in cutlass.range(") :]
    loop = loop[: loop.index("tcgen05_red_row")]
    assert "consumer_release" in loop
    folds = re.findall(r"(tcgen05_red_\d+)\.store\(|(tcgen05_red_\d+) = \2 \+", loop)
    assert len(folds) == 2
    assert ("tcgen05_red_exchange" in code) == (ownership == "warp_pair")
    assert ("shuffle_sync_bfly" in code) == (ownership == "lanes")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ln_stats_into(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    res: torch.Tensor,
    h: torch.Tensor,
    s1: torch.Tensor,
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        g = (acc + bias[tile_n].to(torch.float32)).to(x.dtype).to(torch.float32)
        v = (g + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = v
        s1[tile_m, tile_n.id] = torch.sum(v.to(torch.float32), 1)


def test_sinks_of_a_column_major_value_do_not_ride() -> None:
    """An M-major 16-bit store loads TMEM with the 16-row atom, whose
    threads hold four rows: a sink of its value does not ride it, and with
    epilogue inputs in its chain it is refused."""
    x, w = matmul_args(1024, 1024, 512, device=CPU_DEVICE)
    bias, res = ln_args(1024, 1024, device=CPU_DEVICE)
    h = torch.empty(1024, 1024, dtype=torch.bfloat16).t()
    bound = _ln_stats_into._bind_isolated((x, w, bias, res, h, torch.empty(1024, 8)))
    with pytest.raises(exc.BackendUnsupported, match="without auxiliary loads"):
        bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize("ownership", sorted(_OWNERSHIP))
def test_sinks_of_the_stored_value_ride_its_store(ownership: str) -> None:
    """The statistics of the rounded output ride its store, without
    epilogue inputs: no walk, and where a thread holds one row the sums fold
    a pairwise tree of each subtile into one FP32 value while the maximum
    reduces the bf16 values themselves and widens once; the 64-row tile
    keeps fragments."""
    (m, n, k), block_n, overrides = _OWNERSHIP[ownership]
    bound = mm_row_stats._bind_isolated(_stats_args(m, n, k, block_n))
    code = _code(bound, **overrides)
    assert "tcgen05_red_tAcc" not in code
    loop = code[code.index("for _tcgen05_subtile in cutlass.range(") :]
    loop = loop[: loop.index("tcgen05_red_row")]
    assert "consumer_release" in loop
    trees = re.findall(
        r"^\s*(tcgen05_red_\d+) = .*\b\1\b.*tcgen05_red_tree_\d+\[0\]",
        loop,
        re.MULTILINE,
    )
    assert len(trees) == (0 if ownership == "lanes" else 2)
    narrow = re.findall(
        r"tcgen05_red_max_\d+ = cutlass\.Float32\((\w+)\.reduce\(cute\.ReductionOp\.MAX",
        loop,
    )
    assert len(narrow) == (0 if ownership == "lanes" else 1)
    # (the stored subtile value itself, not one of the FP32 steps)
    assert not any(name.startswith("tcgen05_red_step") for name in narrow)


def _stored_rows_times_a_matrix(
    a: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    sums: torch.Tensor,
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc.to(out.dtype)
        sums[i, j.id] = (acc * weights[i, j]).sum(1)


def _stored_rows_times_a_row(
    a: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    sums: torch.Tensor,
) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc.to(out.dtype)
        sums[i, j.id] = (acc * weights[j][None, :]).sum(1)


@pytest.mark.parametrize("matrix", [True, False])
def test_the_default_of_a_sink_that_loads_a_matrix(matrix: bool) -> None:
    """The threads of the launch path of whole 256x256 tiles load a row of a tile, not a
    matrix.  It was the default beside such a sink as well, and codegen refused it."""
    kernel = helion.kernel(
        _stored_rows_times_a_matrix if matrix else _stored_rows_times_a_row,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    a = torch.empty((512, 256), dtype=torch.bfloat16)
    b = torch.empty((256, 8192), dtype=torch.bfloat16)
    out = torch.empty((512, 8192), dtype=torch.bfloat16)
    weights = torch.empty_like(out) if matrix else torch.empty(8192)
    with gb300_target():
        bound = kernel._bind_isolated((a, b, weights, out, torch.empty((512, 128))))
        whole_tiles = tcgen05_seeds.full_tile_direct_entry_seed_eligible(
            bound.config_spec.tcgen05
        )
        assert whole_tiles == (not matrix)
        assert "cute.gemm(" in bound.to_code(bound.config_spec.default_config())


def test_narrow_maxima_past_n_read_the_identity() -> None:
    """Past N the stored value holds the accumulator's zeros: the narrow
    maximum masks them to -inf before it reduces, as the FP32 path does."""
    bound = mm_row_stats._bind_isolated(_stats_args(1024, 1000, 512, 128))
    code = _code(
        bound,
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
    )
    masked = re.search(
        r"(tcgen05_red_masked_\d+) = cute\.where\(tcgen05_red_col_ok\w*\.load\(\), "
        r"(\w+), cutlass\.BFloat16\(float\('-inf'\)\)\)",
        code,
    )
    assert masked is not None
    assert not masked.group(2).startswith("tcgen05_red_step")
    assert f"cutlass.Float32({masked.group(1)}.reduce(cute.ReductionOp.MAX" in code


def test_an_odd_width_subtile_rides_with_a_tree() -> None:
    """The 16-bit aligned-N pair at physical width 144 stores (128, 48)
    subtiles: 48 values per thread, which the riders' pairwise tree folds
    with its middle entry carried at the odd counts (the GPU module checks
    the sums)."""
    a, b, _ = bf16_mm_args(1024, 144, 512)
    bound = mm_row_stats._bind_isolated(
        (a, b, *partials(1024, 144, 256, 3, device=CPU_DEVICE))
    )
    code = bound.to_code(aligned_n_bf16_config(tcgen05_tile_n=144, tcgen05_ab_stages=6))
    assert "(cute.make_layout(128), cute.make_layout(48))" in code
    assert "tcgen05_red_tAcc" not in code
    assert "tcgen05_red_tree" in code
    assert "_tcgen05_red_n - _tcgen05_red_h" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ln_gemm1_atomic(
    x: torch.Tensor, wo: torch.Tensor, bo: torch.Tensor, res: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wo.size(0)
    h = torch.empty([m, n], dtype=x.dtype, device=x.device)
    stats = torch.zeros([2, m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wo[tile_n, tile_k].T)
        lin = (acc + bo[tile_n].to(torch.float32)).to(x.dtype)
        hv = (lin.to(torch.float32) + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(stats, [0, tile_m], hf.sum(1))
        hl.atomic_add(stats, [1, tile_m], (hf * hf).sum(1))
    return h, stats


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_gemm1_atomic(
    x: torch.Tensor, wo_t: torch.Tensor, res: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wo_t.size(1)
    h = torch.empty([m, n], dtype=x.dtype, device=x.device)
    ss = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wo_t[tile_k, tile_n])
        hv = (acc + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(ss, [tile_m], (hf * hf).sum(-1))
    return h, ss


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_acq_rel_row_sum(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        hl.atomic_add(s, [tile_m], acc.sum(1), sem="acq_rel")
    return out, s


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_amax_row(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        hl.atomic_add(s, [tile_m], acc.amax(1))
    return out, s


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _ln_gemm2_colvec(
    h: torch.Tensor,
    wf: torch.Tensor,
    c: torch.Tensor,
    bf: torch.Tensor,
    stats: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, d = h.size()
    n = wf.size(0)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf[tile_n, tile_k].T)
        mu = stats[0, tile_m] / d
        r = torch.rsqrt(stats[1, tile_m] / d - mu * mu + eps)
        out[tile_m, tile_n] = (
            r[:, None] * (acc - mu[:, None] * c[None, tile_n]) + bf[None, tile_n]
        ).to(h.dtype)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _pre_k_colvec_rmsnorm(
    h: torch.Tensor, ss: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        r = torch.rsqrt(ss[tile_m] / k + 1e-5)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * r[:, None]).to(h.dtype)
    return out


def test_atomic_row_reduction_sinks_ride_two_cta_persistent_epilogue() -> None:
    """Relaxed atomic_add row-sum sinks (1-D and static-leading-index 2-D)
    clear kernel_has_atomics and ride the 2-CTA persistent TMA-store epilogue
    with pairwise register trees and one relaxed atomic per row."""
    m, k, n = 1024, 512, 1024
    x = torch.empty((m, k), dtype=torch.bfloat16)
    wo = torch.empty((n, k), dtype=torch.bfloat16)
    bo = torch.empty((n,), dtype=torch.bfloat16)
    res = torch.empty((m, n), dtype=torch.bfloat16)
    bound_ln = _ln_gemm1_atomic._bind_isolated((x, wo, bo, res))
    assert not bound_ln.config_spec.tcgen05.kernel_has_atomics
    assert bound_ln.config_spec.tcgen05.pipeline_smem_facts is not None
    code_ln = _code(
        bound_ln,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    assert "tcgen05_tma_store_atom" in code_ln
    assert "tcgen05_red_tree" in code_ln
    assert code_ln.count("cute.arch.atomic_add(") == 2
    assert "cutlass.Int32(0), tcgen05_red_row" in code_ln
    assert "cutlass.Int32(1), tcgen05_red_row" in code_ln
    assert "sem='relaxed'" in code_ln

    bound_rms = _rms_gemm1_atomic._bind_isolated((x, wo.T, res))
    assert not bound_rms.config_spec.tcgen05.kernel_has_atomics
    rms_config: dict[str, object] = {
        "block_sizes": [256, 256, 128],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 3,
    }
    code_rms = _code(bound_rms, **rms_config)
    assert "tcgen05_tma_store_atom" in code_rms
    assert code_rms.count("cute.arch.atomic_add(") == 1

    # An atomic row sum needs one group even without a dense GEMM proof.
    sample = configured(bound_rms, {**rms_config, "tcgen05_epi_warp_groups": 2})
    bound_rms.config_spec.normalize(sample.config, _fix_invalid=True)
    assert sample.config["tcgen05_epi_warp_groups"] == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_narrow_cast_row_sum(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        hl.atomic_add(s, [tile_m], acc.sum(1).to(torch.bfloat16))
    return out, s


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_used_result_row_sum(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.zeros([m], dtype=torch.float32, device=x.device)
    prev = torch.empty([m, 64], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        old = hl.atomic_add(s, [tile_m], acc.sum(1))
        prev[tile_m, tile_n.id] = old
    return out, s, prev


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_inplace_residual_row_sum(
    x: torch.Tensor, w: torch.Tensor, res: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    ss = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        hv = (acc + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        res[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(ss, [tile_m], (hf * hf).sum(-1))
    return ss


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _pre_k_colvec_unsqueeze(
    h: torch.Tensor, ss: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        r = torch.rsqrt(ss[tile_m] / k + 1e-5)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * r.unsqueeze(-1)).to(h.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_col_major_output_row_sum(
    x: torch.Tensor, wo_t: torch.Tensor, res: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wo_t.size(1)
    h = torch.empty([n, m], dtype=x.dtype, device=x.device).T
    ss = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wo_t[tile_k, tile_n])
        hv = (acc + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = hv
        hf = hv.to(torch.float32)
        hl.atomic_add(ss, [tile_m], (hf * hf).sum(-1))
    return h, ss


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _colvec_post_broadcast_relu_epilogue(
    h: torch.Tensor, stats: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * torch.relu(stats[0, tile_m][:, None])).to(h.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _colvec_relu_epilogue(
    h: torch.Tensor, ss: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * torch.relu(ss[tile_m])[:, None]).to(h.dtype)
    return out


def test_a_product_beside_an_atomic_that_no_epilogue_takes() -> None:
    """Non-relaxed atomics, non-sum reductions, narrowed casts, used results,
    and in-place residual chains are declined as atomic sinks. Code generation
    refuses them beside a tcgen05 pipeline, so the default is a scalar loop."""
    x = torch.empty((512, 256), dtype=torch.bfloat16)
    w = torch.empty((256, 512), dtype=torch.bfloat16)
    res = torch.empty((512, 512), dtype=torch.bfloat16)
    for kernel, args in (
        (_atomic_acq_rel_row_sum, (x, w)),
        (_atomic_amax_row, (x, w)),
        (_atomic_narrow_cast_row_sum, (x, w)),
        (_atomic_used_result_row_sum, (x, w)),
        (_atomic_inplace_residual_row_sum, (x, w, res)),
    ):
        bound = kernel._bind_isolated(args)
        assert bound.config_spec.tcgen05.kernel_has_atomics
        code = bound.to_code(bound.config_spec.default_config())
        assert "atomic_add" in code
        assert "tcgen05_acc_pipeline" not in code

    # Column-major output destination prevents store riding (tcgen05_rides_embeddable),
    # so an auxiliary-load atomic sink is not owned and keeps kernel_has_atomics=True.
    bound_cm = _atomic_col_major_output_row_sum._bind_isolated((x, w, res))
    assert bound_cm.config_spec.tcgen05.kernel_has_atomics
    assert bound_cm.config_spec.default_config().config.get("pid_type") == "flat"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rank0_scalar_relu_epilogue(
    h: torch.Tensor, scale: torch.Tensor, wf_t: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    n = wf_t.size(1)
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, h[tile_m, tile_k], wf_t[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * torch.relu(scale[()])).to(h.dtype)
    return out


def test_colvec_relu_materializes_tensor_ssa_and_unsqueeze_dces() -> None:
    """Non-scalar-safe colvec unary ops (``relu``, both under and above the
    broadcast) materialize their colvec leaf to TensorSSA on single-row
    fragments (and stay accepted on bm=64 too) instead of binding scalars into
    cute.where; rank-0 scalar ``relu(scale[()])`` lowers via ``cute.arch.fmax``;
    pre-K-loop ``r.unsqueeze(-1)`` DCEs its prologue rsqrt."""
    m, k, n = 1024, 512, 1024
    h = torch.empty((m, k), dtype=torch.bfloat16)
    ss = torch.empty((m,), dtype=torch.float32)
    stats = torch.empty((2, m), dtype=torch.float32)
    scale = torch.empty((), dtype=torch.float32)
    wf_t = torch.empty((k, n), dtype=torch.bfloat16)

    bound_r0 = _rank0_scalar_relu_epilogue._bind_isolated((h, scale, wf_t))
    code_r0 = _code(
        bound_r0,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    assert "cute.arch.fmax(" in code_r0, code_r0

    for bound_relu in (
        _colvec_relu_epilogue._bind_isolated((h, ss, wf_t)),
        _colvec_post_broadcast_relu_epilogue._bind_isolated((h, stats, wf_t)),
    ):
        for cfg in (
            {
                "block_sizes": [256, 256, 128],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 3,
            },
            {
                "block_sizes": [64, 64, 128],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 3,
            },
        ):
            code = _code(bound_relu, **cfg)
            assert "tcgen05_colvec_scalar_full_" not in code
            assert "tcgen05_aux_rmem_0 = cute.make_rmem_tensor(" in code
            assert "cute.autovec_copy(" in code
            assert "cute.where(" in code

    bound_unsq = _pre_k_colvec_unsqueeze._bind_isolated((h, ss, wf_t))
    assert bound_unsq.config_spec.tcgen05.pipeline_smem_facts is not None
    code_unsq = _code(
        bound_unsq,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    rsqrts = [
        i
        for i, ln in enumerate(code_unsq.splitlines(), 1)
        if "cute.math.rsqrt(" in ln and not ln.strip().startswith("#")
    ]
    subtiles = [
        i
        for i, ln in enumerate(code_unsq.splitlines(), 1)
        if "for _tcgen05_subtile in" in ln
    ]
    assert len(rsqrts) == 1 and len(subtiles) == 1 and rsqrts[0] < subtiles[0]


def test_lanes_ownership_same_row_mask_matches_partial_shape() -> None:
    """On bm=64 ('lanes' ownership), the per-row boolean mask allocates
    partials[0].shape so cute.where matches the retiled partial's profile."""
    x = torch.empty((64, 512), dtype=torch.bfloat16)
    wo_t = torch.empty((512, 512), dtype=torch.bfloat16).T
    res = torch.empty((64, 512), dtype=torch.bfloat16)
    bound = _rms_gemm1_atomic._bind_isolated((x, wo_t, res))
    code = _code(
        bound,
        block_sizes=[64, 64, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
    )
    assert re.search(
        r"tcgen05_red_same_row_\d+ = cute\.make_rmem_tensor\(tcgen05_red_\d+\.shape, cutlass\.Boolean\)",
        code,
    )


def test_lanes_hold_their_other_row_in_the_type_of_the_indices() -> None:
    # The DSL refuses a variable that is Int32 on one path and Int64 on another:
    #     other_row = cutlass.Int32(-1)
    #     if c0[i][0] != row:
    #         other_row = c0[i][0]
    (m, n, k), block_n, overrides = _OWNERSHIP["lanes"]
    for dtype, name in ((torch.int32, "Int32"), (torch.int64, "Int64")):
        kernel = with_index_type(mm_acc_stats, dtype)
        code = _code(kernel._bind_isolated(_stats_args(m, n, k, block_n)), **overrides)
        types = re.findall(r"tcgen05_red_other_row_?\d* = cutlass\.(\w+)\(", code)
        assert types == [name, name]


def test_colvec_fx_subgraph_rsqrt_hoists_once_per_row_before_subtile_loop() -> None:
    """1-D colvec FX subgraphs (multi-index stats[k, tile_m], rsqrt, and
    pre-K-loop r = rsqrt(ss[tile_m]/k + eps)) get pipeline SMEM facts and hoist
    rsqrt once per row ahead of the N-subtile loop with no dead prologue rsqrt."""
    m, d, n = 1024, 512, 1024
    h = torch.empty((m, d), dtype=torch.bfloat16)
    wf = torch.empty((n, d), dtype=torch.bfloat16)
    c = torch.empty((n,), dtype=torch.float32)
    bf = torch.empty((n,), dtype=torch.float32)
    stats = torch.empty((2, m), dtype=torch.float32)
    bound_ln2 = _ln_gemm2_colvec._bind_isolated((h, wf, c, bf, stats, 1e-5))
    assert bound_ln2.config_spec.tcgen05.pipeline_smem_facts is not None
    code_ln2 = _code(
        bound_ln2,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    rsqrt_lines = [
        i
        for i, ln in enumerate(code_ln2.splitlines(), 1)
        if "cute.math.rsqrt(" in ln and not ln.strip().startswith("#")
    ]
    subtile_lines = [
        i
        for i, ln in enumerate(code_ln2.splitlines(), 1)
        if "for _tcgen05_subtile in" in ln
    ]
    assert len(rsqrt_lines) == 1
    assert len(subtile_lines) == 1
    assert rsqrt_lines[0] < subtile_lines[0]

    ss = torch.empty((m,), dtype=torch.float32)
    bound_qkv = _pre_k_colvec_rmsnorm._bind_isolated((h, ss, wf.T))
    assert bound_qkv.config_spec.tcgen05.pipeline_smem_facts is not None
    code_qkv = _code(
        bound_qkv,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    rsqrt_qkv = [
        i
        for i, ln in enumerate(code_qkv.splitlines(), 1)
        if "cute.math.rsqrt(" in ln and not ln.strip().startswith("#")
    ]
    subtile_qkv = [
        i
        for i, ln in enumerate(code_qkv.splitlines(), 1)
        if "for _tcgen05_subtile in" in ln
    ]
    assert len(rsqrt_qkv) == 1
    assert len(subtile_qkv) == 1
    assert rsqrt_qkv[0] < subtile_qkv[0]

    # Partial M (1500 % 256 != 0): codegens cleanly without OOB colvec hoist.
    h_p = torch.empty((1500, d), dtype=torch.bfloat16)
    stats_p = torch.empty((2, 1500), dtype=torch.float32)
    bound_p = _ln_gemm2_colvec._bind_isolated((h_p, wf, c, bf, stats_p, 1e-5))
    code_p = _code(
        bound_p,
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=3,
    )
    assert "tcgen05_colvec_scalar_full_" not in code_p
    assert "cute.math.rsqrt(" in code_p


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gelu_bwd_pre_cast_col_sink(
    a: torch.Tensor, b: torch.Tensor, pre: torch.Tensor, c1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    d = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        x = pre[tile_m, tile_n].to(torch.float32)
        cdf = (torch.erf(x * 0.7071067811865476) + 1.0) * 0.5
        pdf = torch.exp(x * x * -0.5) * 0.3989422804014327
        vf = acc * (cdf + x * pdf)
        d[tile_m, tile_n] = vf.to(a.dtype)
        c1[tile_m.id, tile_n] = torch.sum(vf, 0)
    return d, c1


def test_pre_cast_epilogue_ride_and_packed_erf_exp_codegen() -> None:
    """``d = vf.to(bf16); c1 = sum(vf, 0)`` reuses ``tcgen05_acc_pre_cast``
    instead of re-evaluating the GELU backward ``erf``/``exp`` epilogue twice,
    and lowers both ``erf`` and auxiliary ``exp`` to packed ``f32x2`` helpers."""
    a = torch.empty((512, 256), dtype=torch.bfloat16)
    b = torch.empty((256, 512), dtype=torch.bfloat16)
    pre = torch.empty((512, 512), dtype=torch.bfloat16)
    c1 = torch.empty((2, 512), dtype=torch.float32)
    for fast_math in (False, True):
        kern = helion.kernel(
            _gelu_bwd_pre_cast_col_sink.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            fast_math=fast_math,
        )
        bound = kern._bind_isolated((a, b, pre, c1))
        code = _code(
            bound,
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_aux_load_mode="epi_tma",
        )
        assert "tcgen05_acc_pre_cast" in code
        assert code.count("_cute_erf_exact_f32x2(") == 1
        assert code.count("_cute_exp_exact_f32x2(") == 1
        if fast_math:
            assert "fastmath=True" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bmm_post_store_pointwise_stats(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor, pok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([batch, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        pmax[tile_b.begin, tile_m, tile_n.id] = torch.amax(acc, 1)
        ok = torch.where(acc > float("-inf"), 1.0, 0.0)
        pok[tile_b.begin, tile_m, tile_n.id] = torch.amax(ok, 1)
    return out, pmax, pok


def test_post_store_pointwise_dag_ride_codegen() -> None:
    """Any pointwise FX expression over a stored tile (e.g. ``where(s > -inf, 1.0, 0.0)``)
    rides the tile store via general ``PointwiseLowering`` (``post_store_dag``)."""
    q = torch.empty((2, 256, 64), dtype=torch.bfloat16)
    k = torch.empty((2, 64, 256), dtype=torch.bfloat16)
    pmax = torch.empty((2, 256, 2), dtype=torch.float32)
    pok = torch.empty((2, 256, 2), dtype=torch.float32)
    bound = _bmm_post_store_pointwise_stats._bind_isolated((q, k, pmax, pok))
    code = _code(
        bound,
        block_sizes=[128, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
    )
    assert "tcgen05_red_pw" in code
    assert "cute.where(" in code
    assert "tcgen05_tma_store_atom" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bmm_strip_128_stg_v2(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    bn = hl.register_block_size(n)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, None, bn]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        n_strips = tile_n.block_size // 128
        pmax[tile_b.begin, tile_m, tile_n.begin // 128 + hl.arange(0, n_strips)] = (
            torch.amax(acc.reshape(tile_m, n_strips, 128), 2)
        )
    return out, pmax


def test_per_strip_128_stg_v2_f32_codegen() -> None:
    """A 128-column strip partial indexed by ``tile_n.begin // 128`` emits
    ``_cute_stg_v2_f32`` when lowered on a 256-column tile."""
    q = torch.empty((2, 256, 64), dtype=torch.bfloat16)
    k = torch.empty((2, 64, 512), dtype=torch.bfloat16)
    pmax = torch.empty((2, 256, 4), dtype=torch.float32)
    bound = _bmm_strip_128_stg_v2._bind_isolated((q, k, pmax))
    code = _code(
        bound,
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
    )
    assert "_cute_stg_v2_f32" in code


@helion.kernel(static_shapes=True, backend="cute")
def _gemm_res_rms_partial_aux_rider(
    attn: torch.Tensor, wo_t: torch.Tensor, res: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, kk = attn.size()
    _, hd = wo_t.size()
    block_n = hl.register_block_size(hd)
    h = torch.empty([m, hd], dtype=attn.dtype, device=attn.device)
    d = torch.empty([m, hd], dtype=attn.dtype, device=attn.device)
    part = torch.empty(
        [m, helion.cdiv(hd, block_n)], dtype=torch.float32, device=attn.device
    )
    for tile_m, tile_n in hl.tile([m, hd], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(acc, attn[tile_m, tile_k], wo_t[tile_k, tile_n])
        y = acc + res[tile_m, tile_n].to(torch.float32)
        h[tile_m, tile_n] = y.to(attn.dtype)
        d[tile_m, tile_n] = (y * g[tile_n].to(torch.float32)[None, :]).to(attn.dtype)
        part[tile_m, tile_n.id] = torch.sum(y * y, dim=-1)
    return h, d, part


def test_row_reduction_aux_rider_repairs_direct_store_mode() -> None:
    """Row-reduction sinks with auxiliary loads require TMA-store riding, so
    ``tcgen05_c_store_mode='direct'`` is repaired to ``'normal'`` and refused
    when explicit."""
    bf = torch.bfloat16
    bound = _gemm_res_rms_partial_aux_rider._bind_isolated(
        (
            torch.empty((512, 512), dtype=bf),
            torch.empty((512, 512), dtype=bf).T,
            torch.empty((512, 512), dtype=bf),
            torch.empty((512,), dtype=bf),
        )
    )
    assert bound.config_spec.tcgen05.row_reduction_aux_rides_required
    s0 = dict(bound.config_spec.compiler_seed_configs[0].config)
    s0["tcgen05_c_store_mode"] = "direct"
    with pytest.raises(helion.exc.InvalidConfig):
        bound.config_spec.normalize(dict(s0), _fix_invalid=False)
    bound.config_spec.normalize(s0, _fix_invalid=True)
    assert s0["tcgen05_c_store_mode"] == "normal"
    code = bound.to_code(helion.Config(**s0))
    assert "tcgen05_red_" in code


@pytest.mark.parametrize("kind", ("sum", "max", "relu"))
def test_xy_partials_share_mask_only_when_both_stores_lower(kind: str) -> None:
    args = (
        torch.empty((3, 144, 80), dtype=torch.bfloat16),
        torch.empty((3, 208, 80), dtype=torch.bfloat16).mT,
        kind,
    )
    bound = bmm_xy_partials._bind_isolated(args)
    graphs = bound.host_function.device_ir.graphs
    with bound.env, bound.host_function:
        node = _matmul(bound)
        sinks = tcgen05_row_reduction_sinks(graphs, node)
        if kind == "relu":
            # The other use must still see the zero mask before applying ReLU.
            assert not sinks
            return
        assert [s.axis for s in sinks] == [1, 0]
        assert sinks[0].reduction.args[0] is sinks[1].reduction.args[0]
        assert all(s.reduction_type == kind for s in sinks)
    config = helion.Config(
        block_sizes=[128, 128, 64], pid_type="flat", tcgen05_cluster_m=1
    )
    assert "tcgen05_acc_pipeline" in bound.to_code(config)
