"""CPU codegen of tcgen05 epilogues that store row reductions of the
accumulator per output tile (``tcgen05.row_reduction``).

``part[tile_m, tile_n.id] = torch.sum(chain(acc), -1)`` (or ``torch.amax``)
is a sink of the matmul's epilogue: one walk over the accumulator's TMEM
subtiles folds every sink into registers and stores one value per row and N
tile, beside the tile stores or without one; a sink of a stored value rides
that store's own loop instead, whatever epilogue inputs produced the value.
The GPU side is ``test_cute_tcgen05_row_reduction_gpu``.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.cute_mma import _trace_mma_to_stores
from helion._compiler.cute.dense_aligned_n import carrier_n
from helion._compiler.cute.dense_aligned_n import one_cta_aligned_n_defaults
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05.row_reduction import tcgen05_row_reduction_sinks
from helion._compiler.cute.tcgen05_config import facts as tcgen05_facts
from helion._compiler.cute.tcgen05_schedule_facts import analyze_native_gemm
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_row_reduction import configured
from helion._testing.cute_row_reduction import ln_args
from helion._testing.cute_row_reduction import matmul_args
from helion._testing.cute_row_reduction import mm_acc_stats
from helion._testing.cute_row_reduction import mm_res_ln_stats
from helion._testing.cute_row_reduction import mm_row_stats
from helion._testing.cute_row_reduction import mm_rowsum
from helion._testing.cute_row_reduction import mm_rowsum_then_relu
from helion._testing.cute_row_reduction import partials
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
def _column_sums(x: torch.Tensor, w: torch.Tensor, part: torch.Tensor) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m.id, tile_n] = torch.sum(acc, 0)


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
        # The reduction runs over the tile's rows: threads must combine.
        "column_sums": (_column_sums, (x, w, torch.empty(16, 512))),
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
    with pytest.raises(exc.BackendUnsupported):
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
