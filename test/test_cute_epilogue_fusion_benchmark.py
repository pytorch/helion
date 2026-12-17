"""Every arm of benchmarks/cute/dist_moe/epilogue_fusion.py renders for GB300,
and its checks catch an arm that stores nothing, too much or the wrong bits."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

from benchmarks.cute.dist_moe import epilogue_fusion
import pytest
import torch

from helion import exc
from helion._testing import cute_epilogue

if TYPE_CHECKING:
    from collections.abc import Callable

    import helion
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

FRAGMENT_LOOP = cute_epilogue.FRAGMENT_LOOP
DEFAULT_POINT = epilogue_fusion.DENSE_GRID[0]
# What the gate of each activation leaves in the generated code.
GATE_MARKERS = {
    "swiglu": "cute.math.exp",
    "clamped": "1.702",
    "situ": "cute.math.tanh",
}


@functools.cache
def _dense(
    kernel: str, experts: int, rows: int, activation: str | None = None
) -> BoundKernel:
    """A dense arm bound for the GB300 at one operand shape, once per module."""
    ops = epilogue_fusion.operands(experts, rows, "cpu", fill=False)
    args = ops.dense() if activation is None else (*ops.dense(), activation)
    with cute_epilogue.gb300_render_target():
        return getattr(epilogue_fusion, kernel)._bind_isolated(args)


@functools.cache
def _dense_code(
    kernel: str,
    experts: int,
    rows: int,
    activation: str | None,
    point: tuple[int, int, str],
) -> str:
    """The code of a dense arm at one dense configuration, once per module."""
    bound = _dense(kernel, experts, rows, activation)
    with cute_epilogue.gb300_render_target():
        return bound.to_code(epilogue_fusion.dense_config(*point))


@functools.cache
def _gate_renders(activation: str) -> tuple[tuple[helion.Config, ...], str, str]:
    """The candidates of the gate kernel over 512 rows, with the code of two of
    them: the first, and the compiler's first seed."""
    ops = epilogue_fusion.operands(4, 128, "cpu", fill=False)
    seed = len(epilogue_fusion.GATE_BLOCK_SIZES)
    with cute_epilogue.gb300_render_target():
        gate = epilogue_fusion.gate._bind_isolated((ops.h1, ops.h2, activation))
        configs = tuple(epilogue_fusion.gate_configs(gate))
        return configs, gate.to_code(configs[0]), gate.to_code(configs[seed])


@pytest.mark.parametrize(("experts", "rows"), epilogue_fusion.SHAPES)
def test_arms_render_at_every_shape(experts: int, rows: int) -> None:
    code = _dense_code("fused", experts, rows, "swiglu", DEFAULT_POINT)
    assert FRAGMENT_LOOP in code
    assert f"'kind': 'tcgen05_d_tma', 'bm': 128, 'bn': {128 // 2}" in code
    code = _dense_code("identity", experts, rows, None, DEFAULT_POINT)
    assert "'kind': 'tcgen05_d_tma', 'bm': 128, 'bn': 128" in code

    ops = epilogue_fusion.operands(experts, rows, "cpu", fill=False)
    with cute_epilogue.gb300_render_target():
        worklist = epilogue_fusion.worklist._bind_isolated(ops.grouped())
        code = worklist.to_code(epilogue_fusion.WORKLIST_CONFIG)
    assert "'kind': 'tcgen05_grouped_static_persistent'" in code
    # The source names a 256x128 tile; a CTA pair's MMA covers 256 output
    # columns by 224 rows.
    assert (
        "'bm': 256, 'bn': 224, 'bk': 64, 'source_m_tile': 224, 'cluster_m': 2" in code
    )
    assert FRAGMENT_LOOP not in code


# Two candidates stand for the gate's list here: one that stores an element per
# thread and one compiler seed. `--check-only` compiles and checks every
# candidate on the device.
@pytest.mark.parametrize("activation", epilogue_fusion.ACTIVATIONS)
def test_gate_candidates_render(activation: str) -> None:
    configs, scalar_code, seed_code = _gate_renders(activation)
    assert len(configs) > len(epilogue_fusion.GATE_BLOCK_SIZES)
    assert len(set(configs)) == len(configs)
    assert GATE_MARKERS[activation] in scalar_code
    assert GATE_MARKERS[activation] in seed_code
    # The compiler's first seed stores vectors.
    assert "_cute_store_u16_vec" not in scalar_code
    assert "_cute_store_u16_vec" in seed_code


@pytest.mark.parametrize(
    "point", epilogue_fusion.DENSE_GRID, ids=lambda point: "-".join(map(str, point))
)
def test_dense_grid_renders(point: tuple[int, int, str]) -> None:
    _, acc_stages, store = point
    tma = store == "normal"
    code = _dense_code("fused", 4, 128, "swiglu", point)
    assert FRAGMENT_LOOP in code
    assert ("'kind': 'tcgen05_d_tma'" in code) == tma
    assert f"PipelineUmmaAsync.create(num_stages={acc_stages}," in code
    code = _dense_code("identity", 4, 128, None, point)
    assert "'kind': 'tcgen05_ab_tma'" in code
    assert ("'kind': 'tcgen05_d_tma'" in code) == tma


@pytest.mark.parametrize("activation", ["clamped", "situ"])
def test_fused_arm_renders_the_other_activations(activation: str) -> None:
    code = _dense_code("fused", 4, 128, activation, DEFAULT_POINT)
    assert FRAGMENT_LOOP in code
    assert GATE_MARKERS[activation] in code


def test_dist_form_renders_with_the_direct_store_only() -> None:
    assert len(epilogue_fusion.DENSE_GRID) == 8
    direct = [point for point in epilogue_fusion.DENSE_GRID if point[2] == "direct"]
    assert len(direct) == 4
    assert epilogue_fusion.dense_grid("dist", True) == direct
    assert epilogue_fusion.dense_grid("dist", False) == direct[:1]
    assert epilogue_fusion.dense_grid("reference", True) == list(
        epilogue_fusion.DENSE_GRID
    )
    assert epilogue_fusion.dense_grid("reference", False) == [DEFAULT_POINT]
    edges = epilogue_fusion.live_edges(4, 96, "cpu")
    assert edges.tolist() == [0, 96, 192, 288, 384]

    ops = epilogue_fusion.operands(4, 128, "cpu", fill=False)
    out = ops.h2.reshape(4, 128, epilogue_fusion.N // 2)
    with cute_epilogue.gb300_render_target():
        bound = epilogue_fusion.fused_dist._bind_isolated(
            (*ops.dense(), edges, out, "swiglu")
        )
        for bn, acc_stages, store in direct:
            code = bound.to_code(epilogue_fusion.dense_config(bn, acc_stages, store))
            assert FRAGMENT_LOOP in code
            # The live-row bound predicates the store of every lane.
            assert "pred=tcgen05_compact_store_pred" in code
            assert "'kind': 'tcgen05_d_tma'" not in code
            assert f"PipelineUmmaAsync.create(num_stages={acc_stages}," in code
        with pytest.raises(exc.BackendUnsupported, match="C-SINK"):
            bound.to_code(epilogue_fusion.dense_config(128, 2, "normal"))


def _small_operands() -> epilogue_fusion.Operands:
    """Two experts of four rows, K = 8 and two groups of sixteen columns."""
    experts, rows, k, n = 2, 4, 8, 32
    generator = torch.Generator().manual_seed(0)
    return epilogue_fusion.Operands(
        torch.randn([experts, rows, k], generator=generator).to(torch.bfloat16),
        (torch.randn([experts, n, k], generator=generator) * 0.5).to(torch.bfloat16),
        torch.rand([experts, rows], generator=generator) + 0.5,
        torch.rand([experts], generator=generator) + 0.5,
        torch.arange(experts + 1) * rows,
        torch.zeros([experts * rows, n], dtype=torch.bfloat16),
        torch.zeros([experts * rows, n // 2], dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("activation", epilogue_fusion.ACTIVATIONS)
def test_torch_reference_pairs_interleaved_groups_of_eight(activation: str) -> None:
    ops = _small_operands()
    ref = epilogue_fusion.contraction(ops)
    product = torch.einsum("emk,enk->emn", ops.a.float(), ops.weight.float())
    torch.testing.assert_close(ref.product, product)
    value = (ref.product * ops.row_scale[:, :, None]) * ops.post[:, None, None]
    assert torch.equal(ref.value, value.to(torch.bfloat16))

    # Two groups of sixteen columns: the pairing and the boundary between groups.
    width = ref.value.shape[-1] // 2
    gated = epilogue_fusion.gate_pairs(ref.value, activation)
    column = torch.arange(width)
    gate_column = column // 8 * 16 + column % 8
    expected = epilogue_fusion._gate(
        ref.value[:, :, gate_column].float(),
        ref.value[:, :, gate_column + 8].float(),
        activation,
    ).to(torch.bfloat16)
    assert gated.shape == (*ref.value.shape[:2], width)
    assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))


def _graph(store: Callable[[], object]) -> torch.cuda.CUDAGraph:
    """A stand-in for a captured graph on the CPU: replaying it runs `store`."""
    return cast("torch.cuda.CUDAGraph", SimpleNamespace(replay=store))


def _torch_programs(
    ops: epilogue_fusion.Operands, live: int
) -> dict[str, epilogue_fusion.Program]:
    """The five arms in torch on CPU operands: replaying one stores what its
    graph stores on the device, the fused arm on its first `live` rows."""
    ref = epilogue_fusion.contraction(ops)
    gated = epilogue_fusion.gate_pairs(ref.value, "swiglu")
    fused = torch.zeros_like(gated)
    identity = torch.zeros_like(ref.value)
    split = torch.zeros_like(ops.h2)

    def store_fused() -> None:
        fused[:, :live] = gated[:, :live]

    def store_worklist() -> None:
        ops.h1.copy_(ref.product.to(torch.bfloat16).reshape(ops.h1.shape))

    def store_worklist_split() -> None:
        store_worklist()
        ops.h2.copy_(epilogue_fusion.gate_pairs(ops.h1, "swiglu"))

    program = epilogue_fusion.Program
    return {
        "fused": program(_graph(store_fused), fused),
        "identity": program(_graph(lambda: identity.copy_(ref.value)), identity),
        "split": program(
            _graph(lambda: split.copy_(gated.reshape(split.shape))), split
        ),
        "worklist": program(_graph(store_worklist), ops.h1),
        "worklist_split": program(_graph(store_worklist_split), ops.h2),
    }


def test_checks_pass_on_arms_that_store_what_they_should() -> None:
    ops = _small_operands()
    ref = epilogue_fusion.contraction(ops)
    for live in (4, 3, 0):
        programs = _torch_programs(ops, live)
        assert epilogue_fusion.check_arms(programs, ops, ref, "swiglu", live) == (0, 0)
        # Rows past the live ones still hold the pattern they were given.
        masked = programs["fused"].output[:, live:].view(torch.int16)
        assert bool((masked == epilogue_fusion.SENTINEL).all())


@pytest.mark.parametrize("arm", epilogue_fusion.ARMS)
def test_checks_catch_a_replay_that_stores_nothing(arm: str) -> None:
    ops = _small_operands()
    ref = epilogue_fusion.contraction(ops)
    programs = _torch_programs(ops, 4)
    # Every destination holds the right values already, as after the warmup
    # calls of a capture: only the pattern shows that a replay did no work.
    for program in programs.values():
        program.graph.replay()
    programs[arm] = programs[arm]._replace(graph=_graph(lambda: None))
    with pytest.raises(AssertionError, match="not close"):
        epilogue_fusion.check_arms(programs, ops, ref, "swiglu", 4)


def test_checks_count_stores_past_the_live_rows_and_differing_bits() -> None:
    ops = _small_operands()
    ref = epilogue_fusion.contraction(ops)
    gated = epilogue_fusion.gate_pairs(ref.value, "swiglu")

    programs = _torch_programs(ops, 3)
    fused = programs["fused"].output

    def store_zeros_past_the_live_rows() -> None:
        fused[:, :3] = gated[:, :3]
        fused[:, 3:] = 0

    programs["fused"] = programs["fused"]._replace(
        graph=_graph(store_zeros_past_the_live_rows)
    )
    # One row past the live ones in each of two experts, sixteen columns wide.
    assert epilogue_fusion.check_arms(programs, ops, ref, "swiglu", 3) == (0, 32)

    programs = _torch_programs(ops, 4)
    split = programs["split"].output

    def store_one_other_bit() -> None:
        split.copy_(gated.reshape(split.shape))
        split.view(torch.int16)[0, 0] ^= 1

    programs["split"] = programs["split"]._replace(graph=_graph(store_one_other_bit))
    assert epilogue_fusion.check_arms(programs, ops, ref, "swiglu", 4) == (1, 0)
