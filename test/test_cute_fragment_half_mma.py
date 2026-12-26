"""Native correctness of computed FP16/BF16 dots and their FP32 carries."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler._inductor.template_buffer import inductor_call_facts
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute.gathered_panel_layout import working_set_bytes
from helion._compiler.cute.target_facts import per_cta_smem_capacity_bytes
from helion._testing import DEVICE
from helion._testing import matchesBackends
from helion._testing.cuda_graph import cuda_graph_for_replay
from helion._testing.cute_fast_weights import fast_weights
from helion._testing.cute_fast_weights import fast_weights_operands
from helion._testing.cute_fast_weights import fast_weights_reference
from helion._testing.cute_gathered_bf16 import partial_sink_inputs
from helion._testing.cute_gathered_bf16 import routed_transposed_product
from helion._testing.cute_gathered_bf16 import split_paged_attention
from helion._testing.cute_half_mma import batched_dot
from helion._testing.cute_half_mma import cast_dot
from helion._testing.cute_half_mma import computed_dot
from helion._testing.cute_half_mma import recurrent_dot

if matchesBackends(["cute"]):
    pytest.importorskip("cutlass.cute")
    from helion._testing.cute_weighted_merge import merge_one
    from helion._testing.cute_weighted_merge import store_partial_pair

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(32, 32, 32), (24, 19, 11)])
def test_half_mma_matches_fp32_accumulation(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    torch.manual_seed(42)
    m, k, n = shape
    x = torch.randn(2, m, k, device=DEVICE, dtype=dtype) * 0.2
    y = torch.randn(2, k, n, device=DEVICE, dtype=dtype) * 0.2
    acc = torch.randn(2, m, n, device=DEVICE, dtype=torch.float32)
    bound = computed_dot.bind((x, y, acc))
    config = helion.Config.from_dict(
        dict(bound.config_spec.default_config()) | {"cute_fragment_half_mma": True}
    )
    compiled = bound.compile_config(config)
    actual = compiled(x, y, acc)
    expected = torch.bmm(x.float() * 0.5, y.float()) + acc
    expected = expected + expected.amax(dim=1, keepdim=True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_half_mma_keeps_a_computed_loop_accumulator() -> None:
    torch.manual_seed(43)
    x = torch.randn(2, 3, 32, 32, device=DEVICE, dtype=torch.bfloat16) * 0.2
    y = torch.randn(2, 3, 32, 8, device=DEVICE, dtype=torch.bfloat16) * 0.2
    bound = recurrent_dot.bind((x, y))
    config = helion.Config.from_dict(
        dict(bound.config_spec.default_config()) | {"cute_fragment_half_mma": True}
    )
    actual = bound.compile_config(config)(x, y)
    expected = torch.zeros((2, 32, 8), device=DEVICE)
    for step in range(3):
        expected = expected * 0.5 + torch.bmm(
            x[:, step].float() * 0.5, y[:, step].float()
        )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("steps", [256, 250])
def test_products_over_the_steps_of_a_chunk(dtype: torch.dtype, steps: int) -> None:
    args = fast_weights_operands(dtype, 32, 16, DEVICE, steps)
    bound = fast_weights.bind(args)
    mode = (
        {"cute_fragment_half_mma": True}
        if dtype == torch.bfloat16
        else {"cute_fp32_dot": "tf32_mma"}
    )
    # (The default of whole chunks is a register-MMA program.)
    config = dict(bound.config_spec.default_config()) | mode | {"cute_mma_dag": "off"}
    config = helion.Config.from_dict(config)
    states = bound.compile_config(config)(*args)
    for got, want in zip(states, fast_weights_reference(*args), strict=True):
        # A row that a product missed would move each state by 1e-2 of its scale. A
        # bf16 state is rounded by up to 4e-3 of it.
        bound_on_error = 8e-3 if got.dtype == torch.bfloat16 else 3e-3
        scale = want.float().abs().max().item()
        torch.testing.assert_close(got, want, rtol=0, atol=bound_on_error * scale)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_mma_predicates_an_odd_native_contraction(dtype: torch.dtype) -> None:
    torch.manual_seed(44)
    x = torch.randn(2, 19, 19, device=DEVICE, dtype=dtype) * 0.2
    y = torch.randn(2, 19, 11, device=DEVICE, dtype=dtype) * 0.2
    bound = batched_dot.bind((x, y))
    config = helion.Config.from_dict(
        dict(bound.config_spec.default_config()) | {"cute_fragment_half_mma": True}
    )
    actual = bound.compile_config(config)(x, y)
    torch.testing.assert_close(
        actual, torch.bmm(x.float(), y.float()), rtol=1e-4, atol=1e-4
    )


def test_half_mma_partial_in_place_cast_matches_reference() -> None:
    torch.manual_seed(45)
    x = torch.randn(2, 8, 8, device=DEVICE, dtype=torch.bfloat16) * 0.2
    y = torch.randn(2, 8, 8, device=DEVICE, dtype=torch.float16) * 0.2
    bound = cast_dot.bind((x, y))
    config = helion.Config.from_dict(
        dict(bound.config_spec.default_config()) | {"cute_fragment_half_mma": True}
    )
    actual = bound.compile_config(config)(x, y)
    torch.testing.assert_close(
        actual, torch.bmm(x.half().float(), y.float()), rtol=1e-4, atol=1e-4
    )


def test_gathered_nt_signed_pages_and_repeated_routes() -> None:
    # The second rank-2 operand window is a signed physical page; invalid
    # entries must be zero-filled even when other slots use the same page.
    torch.manual_seed(45)
    # 65 native K steps cross the runtime-loop threshold.
    x = torch.randn((32, 1040), device=DEVICE, dtype=torch.bfloat16)
    bank = torch.randn((5, 32, 1040), device=DEVICE, dtype=torch.bfloat16)
    order = torch.tensor([3, -1, -5, -6, 5, 3, 0, 4], device=DEVICE, dtype=torch.int64)
    args = (x, bank, order, 0, 0, False)
    bound = routed_transposed_product.bind(args)
    config = helion.Config(
        block_sizes=bound.config_spec.default_config().block_sizes,
        cute_mma_dag="off",
        cute_fragment_half_mma=True,
    )
    assert "gathered_mma_page" in bound.to_code(config)
    got = bound.compile_config(config)(*args)
    key = bank[order.remainder(bank.size(0))].float()
    reference = torch.einsum("mk,bnk->bmn", x.float(), key)
    reference[(order < -bank.size(0)) | (order >= bank.size(0))] = 0
    torch.testing.assert_close(got, reference, rtol=3e-4, atol=5e-5)


def test_fused_gathered_page_keeps_causal_row_limits_and_online_carry() -> None:
    torch.manual_seed(46)
    query = torch.randn((1, 2, 8, 128), device=DEVICE, dtype=torch.bfloat16)
    bank = torch.randn((5, 1, 32, 128), device=DEVICE, dtype=torch.bfloat16)
    # A distinct final page has one live key; its high score makes accidentally
    # including/excluding that key in either query row easy to detect.
    query[0, 0, 0] = query[0, 1, 0]
    bank[4, 0, 0] = query[0, 1, 0] * 2
    pages = torch.tensor(
        [([2, -5, 3, 1] * 16) + [-1]], device=DEVICE, dtype=torch.int32
    )
    length = 2049  # Two 32-key pages per live split.
    seq = torch.tensor([length], device=DEVICE, dtype=torch.int32)
    scale = 128**-0.5
    args = (query, bank, pages, seq, scale)
    op = helion.kernel(backend="cute", static_shapes=False)(split_paged_attention)
    bound = op.bind(args)
    config = next(
        candidate
        for candidate in bound.config_spec.compiler_seed_configs
        if candidate.config.get("cute_fragment_half_mma")
    )
    assert ".gathered_softmax_page(" in bound.to_code(config)
    actual = bound.compile_config(config)(*args)
    # Independently flatten the permuted physical pages and normalize across
    # every visible key. This oracle does not split the context into pages.
    ordered = bank[pages[0].long(), 0].reshape(-1, 128)[:length].float()
    scores = torch.einsum("qhd,ld->qhl", query[0].float(), ordered) * scale
    limits = torch.tensor([length - 1, length], device=DEVICE)
    visible = torch.arange(length, device=DEVICE)[None, :] < limits[:, None]
    weights = scores.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
    expected = torch.einsum("qhl,ld->qhd", weights, ordered[:, :64]).bfloat16()[None]
    assert (expected[0, 0, 0] - expected[0, 1, 0]).abs().max() > 1
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.008)


@pytest.mark.parametrize("pipelined", (False, True), ids=("direct", "async"))
def test_streaming_split_merge_shares_both_halves_of_the_weight_vector(
    pipelined: bool,
) -> None:
    torch.manual_seed(62)
    query = torch.randn((1, 1, 16, 192), device=DEVICE, dtype=torch.bfloat16)
    page = 64 if pipelined else 32
    keys = torch.randn((64, 1, page, 192), device=DEVICE, dtype=torch.bfloat16)
    pages = torch.randperm(64, device=DEVICE, dtype=torch.int32)[None, :]
    seq = torch.tensor([page], device=DEVICE, dtype=torch.int32)
    scale = 192**-0.5
    args = (query, keys, pages, seq, scale)
    op = helion.kernel(backend="cute", static_shapes=False)(split_paged_attention)
    bound = op.bind(args)
    assert not any(
        c.config.get("cute_gathered_page_stages") == 8
        for c in bound.config_spec.compiler_seed_configs
    )
    candidate = next(
        c
        for c in bound.config_spec.compiler_seed_configs
        if c.config.get("cute_fragment_half_mma")
        and c.pid_type == "persistent_interleaved"
        and (
            c.config.get("cute_gathered_page_stages") == 4
            if pipelined
            else not c.config.get("cute_gathered_page_pipeline")
        )
    )
    assert ".split_weighted_merge(" in bound.to_code(candidate)
    compiled = bound.compile_config(candidate)
    visible = keys[pages[0].long(), 0].reshape(-1, 192).float()
    # Zero, one occupied half-warp, both halves and every one of the 64 slots
    # run a single compilation and the same persistent kernel/allocations.
    for length in (0, page + 3, 32 * page + 1, 64 * page):
        seq.fill_(length)
        actual = compiled(*args).float()
        if length == 0:
            # The public program finishes with 0/0 when there are no splits.
            assert torch.isnan(actual).all()
            continue
        scores = query[0, 0].float() @ visible[:length].T * scale
        reference = scores.softmax(-1) @ visible[:length, :128]
        torch.testing.assert_close(actual[0, 0], reference, rtol=0.02, atol=0.003)


@pytest.mark.parametrize(
    ("stages", "fast_math", "width"),
    [
        (2, False, 128),
        (4, False, 128),
        (8, False, 128),
        (8, True, 128),
        (2, False, 256),
        (8, False, 256),
    ],
    ids=("2", "4", "8", "8-fast-math", "2-wide", "8-wide"),
)
def test_async_panel_ring_refills_and_reuses_slots(
    stages: int, fast_math: bool, width: int
) -> None:
    required = working_set_bytes(16, 64, width, stages)
    capacity = per_cta_smem_capacity_bytes(torch.device(DEVICE))
    if required > capacity:
        pytest.skip(
            f"{required} bytes of shared memory required, device has {capacity}"
        )
    # Nine QK panels refill the ring. At 65 pages the wide and fast-math
    # cases also carry the partial across pages in the same split.
    torch.manual_seed(91)
    query = torch.randn((1, 1, 16, 576), device=DEVICE, dtype=torch.bfloat16)
    keys = torch.randn((2, 1, 64, 576), device=DEVICE, dtype=torch.bfloat16)
    replay_multi_page = width == 256 or fast_math
    page_ids = ([-1, -2] * 32 + [-1]) if replay_multi_page else [-1, -2]
    pages = torch.tensor([page_ids], device=DEVICE, dtype=torch.int32)
    length = torch.tensor([99], device=DEVICE, dtype=torch.int32)
    scale = 576**-0.5
    args = (query, keys, pages, length, scale)
    bound = helion.kernel(backend="cute", static_shapes=False, fast_math=fast_math)(
        split_paged_attention
    ).bind(args)
    cfg = next(
        c
        for c in bound.config_spec.compiler_seed_configs
        if c.config.get("cute_gathered_page_pipeline")
        and c.config.get("cute_gathered_page_stages", 2) == stages
        and c.block_sizes[2] == width
        and (not fast_math or c.get("cute_gathered_page_direct_store"))
    )
    compiled = bound.compile_config(cfg)
    ordered = keys[pages[0].long(), 0].reshape(-1, 576).float()

    def check(result: torch.Tensor, count: int) -> None:
        visible = ordered[:count]
        scores = query[0, 0].float() @ visible.T * scale
        expected = scores.softmax(-1) @ visible[:, :512]
        torch.testing.assert_close(
            result[0, 0].float(), expected, rtol=0.02, atol=0.003
        )

    check(compiled(*args), 99)
    if replay_multi_page:
        with cuda_graph_for_replay() as graph:
            with torch.cuda.graph(graph):
                output = compiled(*args)
            for count in (63, 99, 4097):
                length.fill_(count)
                graph.replay()
                check(output, count)


def test_direct_gathered_page_replays_single_and_multi_page_splits() -> None:
    torch.manual_seed(91)
    query = torch.randn((1, 1, 16, 576), device=DEVICE, dtype=torch.bfloat16)
    keys = torch.randn((2, 1, 64, 576), device=DEVICE, dtype=torch.bfloat16)
    pages = torch.tensor([([-1, -2] * 32) + [-1]], device=DEVICE, dtype=torch.int32)
    length = torch.tensor([63], device=DEVICE, dtype=torch.int32)
    scale = 576**-0.5
    args = (query, keys, pages, length, scale)
    bound = helion.kernel(backend="cute", static_shapes=False)(
        split_paged_attention
    ).bind(args)
    config = next(
        c
        for c in bound.config_spec.compiler_seed_configs
        if c.get("cute_gathered_page_direct_store")
        and c.block_sizes[2] == 256
        and not c.get("cute_in_kernel_grid_init")
    )
    compiled = bound.compile_config(config)
    compiled(*args)
    ordered = keys[pages[0].long(), 0].reshape(-1, 576).float()
    with cuda_graph_for_replay() as graph:
        with torch.cuda.graph(graph):
            output = compiled(*args)
        # 65 pages give 32 two-page splits followed by one single-page split.
        for count in (63, 4097, 99, 63):
            length.fill_(count)
            graph.replay()
            values = ordered[:count]
            expected = (query[0, 0].float() @ values.T * scale).softmax(-1) @ values[
                :, :512
            ]
            torch.testing.assert_close(
                output[0, 0].float(), expected, atol=0.003, rtol=0.02
            )
        # An out-of-range physical page takes the established zero-filling path.
        pages[0, 0] = keys.size(0)
        graph.replay()
        assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize("observe_old_partial", (True, False), ids=("alias", "layout"))
def test_gathered_page_partial_sink_numerics(observe_old_partial: bool) -> None:
    template = torch.empty(64, 16, 512, device=DEVICE)
    args = partial_sink_inputs(template, observe_old_partial)
    bound = helion.kernel(backend="cute", static_shapes=False)(
        split_paged_attention
    ).bind(args)
    staged = [
        c
        for c in bound.config_spec.compiler_seed_configs
        if c.get("cute_gathered_page_pipeline")
        and not c.get("cute_parallel_split_merge")
        and not c.get("cute_in_kernel_grid_init")
        and c.block_sizes[2] == 128
    ]
    if observe_old_partial:
        # A misplaced read would return an LSE of seven in the only live split.
        config = max(
            staged, key=lambda c: bool(c.get("cute_gathered_page_direct_store"))
        )
        output, stats = bound.compile_config(config)(*args)
        torch.testing.assert_close(
            stats[0], torch.full_like(stats[0], 6.0), atol=0, rtol=0
        )
    else:
        config = next(c for c in staged if not c.get("cute_gathered_page_direct_store"))
        with inductor_call_facts(
            bound,
            symbolic_input_layouts=True,
            symbolic_strides=tensor_input_sources(
                {"partial_template": template}, [template]
            ),
        ):
            compiled = bound.compile_config(config)
        # The same compiled program runs with a nonunit column stride.
        alternate = torch.empty(64, 512, 16, device=DEVICE).transpose(1, 2)
        output = compiled(*args[:-2], alternate, False)
    expected = args[6][0, 0].expand(16, 512)
    torch.testing.assert_close(output[0, 0], expected, atol=0, rtol=0)


def test_direct_partial_store_respects_fast_math_for_subnormals() -> None:
    values = torch.tensor([2.0**-130, 1.0], dtype=torch.float32, device=DEVICE)
    out = torch.empty_like(values)
    for fast_math in (False, True):
        out.fill_(float("nan"))
        store_partial_pair(values, out, fast_math=fast_math)
        # The direct store divides by one. Only the approximate FP32
        # division flushes the subnormal; the normal control stays exact.
        expected = [0 if fast_math else 1 << 19, 0x3F800000]
        assert out.view(torch.int32).tolist() == expected


@pytest.mark.parametrize("parallel_rows", (0, 1), ids=("ordered", "sharded"))
def test_split_weighted_merge_respects_fast_math_for_subnormals(
    parallel_rows: int,
) -> None:
    scores = torch.zeros((64, 1), device=DEVICE, dtype=torch.float32)
    partials = torch.zeros((64, 1, 128), device=DEVICE, dtype=torch.float32)
    partials[0].fill_(2.0**-130)
    out = torch.empty((1, 128), device=DEVICE, dtype=torch.bfloat16)
    for fast in (False, True):
        out.fill_(float("nan"))
        merge_one(scores, partials, out, 1, fast, parallel_rows=parallel_rows)
        # exp2(0) = 1. The single input has BF16 bits 0x0008. Approximate
        # FP32 division flushes it; the default quotient preserves it.
        torch.testing.assert_close(
            out.view(torch.int16),
            torch.full_like(out.view(torch.int16), 0 if fast else 8),
            atol=0,
            rtol=0,
        )

    # The quotient is now normal in strict math. The tiny weight times the
    # large partial isolates exp2 flushing, independently of division FTZ.
    scores[1].fill_(-130)
    partials.zero_()
    partials[1].fill_(2.0**126)
    for fast in (False, True):
        out.fill_(float("nan"))
        merge_one(scores, partials, out, 2, fast, parallel_rows=parallel_rows)
        torch.testing.assert_close(
            out, torch.full_like(out, 0.0 if fast else 0.0625), rtol=0, atol=0
        )


@pytest.mark.parametrize("parallel_rows", (2, 4))
def test_parallel_split_merge_guards_live_rows_and_packet_tails(
    parallel_rows: int,
) -> None:
    # 65 slots straddle a third warp-sized score tile and a ninth shard panel.
    # Non-contiguous output rows exercise the actual stride-preserving stores.
    torch.manual_seed(31)
    scores = torch.randn((65, 4), device=DEVICE)
    values = torch.rand((65, 4, 64), device=DEVICE)
    output = torch.empty((64, 4), device=DEVICE, dtype=torch.bfloat16).T
    for live in (-1, 1, 7, 8, 9, 32, 63, 64, 65, 81):
        count = max(0, min(live, 65))
        lse, partials = scores.clone(), values.clone()
        lse[count:] = float("nan")
        partials[count:] = float("nan")
        merge_one(lse, partials, output, live, False, parallel_rows=parallel_rows)
        if count == 0:
            assert torch.isnan(output).all()
        else:
            weights = torch.exp2(
                scores[:count].double() - scores[:count].double().amax(0)
            )
            ref = (weights[:, :, None] * values[:count]).sum(0) / weights.sum(0)[
                :, None
            ]
            torch.testing.assert_close(output, ref.bfloat16(), rtol=0.008, atol=0)
    scores[:, 0] = -torch.inf
    scores[1, 1] = torch.nan
    merge_one(scores, values, output, 3, False, parallel_rows=parallel_rows)
    assert torch.isnan(output[:2]).all() and torch.isfinite(output[2:]).all()
