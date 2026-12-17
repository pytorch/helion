"""Time Dist-MoE's W13 gate fused into the GEMM epilogue against separate launches.

Run on one CUDA GPU from the checkout root:

    PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --check-only
    PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --sweep --json out.json
    PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --form dist --live 96

Every arm is one CUDA graph of its launches, on the same operands:

    fused           batched GEMM whose epilogue scales, rounds, pairs and gates
    identity        the same GEMM storing the scaled, rounded value at full width
    split           identity, then a separate gate kernel
    worklist        Dist-MoE's grouped-worklist GEMM (no scales) on the same weights
    worklist_split  worklist, then the gate kernel

--form dist times the fused arm as Dist-MoE writes its epilogue: the expert as
a scalar, the caller's output and a store bounded by each expert's live rows
(--live R of them; every row by default). The mask needs the register-direct
store, so the dense grid keeps its direct cells only. The other arms have no
row bound and process every row.

Every cell first checks the graphs it times. Each arm's destinations are filled
with a NaN pattern and its graph is replayed once; the run stops unless what it
stored is close to torch's result: for fused and split the gate of the scaled,
rounded product, for identity that product, for the worklist the unscaled
product, and for the gate behind the worklist the gate of what the worklist
stored. The cell then counts the elements of the live rows in which fused and
split differ, and the elements past the live rows that no longer hold the
pattern.

The arms of a cell replay in alternating order. Reported per cell, in
microseconds per replay: the median of each arm, d = identity, w = worklist, and
the medians of the paired differences f = fused - identity and
s = split - identity. Gaps between graph launches issued from Python count.

The gate kernel runs at its fastest configuration, chosen first by timing the
split arm at the default dense configuration with every candidate: one element
per thread at GATE_BLOCK_SIZES, and the seeds the compiler plants for that
kernel. A timing run reports a cell with a nonzero count and continues;
--check-only fails on it, and checks every cell with every candidate, since a
timing run may pick any of them.

The kernels repeat the forms of helion/_testing/cute_epilogue.py (reference,
dist_caller, gate_rows) at Dist-MoE's shape, so that the script reads and runs
on its own.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import operator
from statistics import median
from typing import TYPE_CHECKING
from typing import Annotated
from typing import NamedTuple

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

K, N = 3584, 6144  # Dist-MoE W13: reduction width, interleaved gate / up columns
SHAPES = ((1, 128), (4, 128), (1, 512), (4, 512))  # (experts, rows per expert)
ACTIVATIONS = ("swiglu", "clamped", "situ")
ALPHA, LIMIT = 1.702, 7.0  # ordered clamped SwiGLU
GATE_BETA, UP_BETA = 4.0, 25.0  # SiTU-GLU
GATE_BLOCK_SIZES = ((1, 256), (1, 1024), (4, 256), (8, 128))
# Dense block_n, accumulator stages, output store; the first is the default cell.
DENSE_GRID = tuple(itertools.product((128, 64), (2, 1), ("normal", "direct")))
FORMS = ("reference", "dist")  # the source form of the fused arm
ARMS = ("fused", "identity", "split", "worklist", "worklist_split")
# The bits of a quiet BF16 NaN that no arm stores. Every destination holds them
# before the replay that is checked: an element that still does was not written.
SENTINEL = 0x7FC5
_QUIET = [helion.exc.FastMathUnused]

# Dist-MoE's grouped projection schedule: an N,M worklist on CTA pairs. block_sizes is
# the source's tile; each MMA covers 256 output columns by 224 rows in K steps of 64.
WORKLIST_CONFIG = helion.Config(
    block_sizes=[256, 128, 64],
    l2_groupings=[1],
    loop_orders=[[0, 1, 2]],
    num_stages=7,
    num_warps=8,
    pid_type="persistent_interleaved",
    tcgen05_grouped_mode="worklist_nm",
    tcgen05_cluster_m=2,
    tcgen05_cluster_n=1,
    tcgen05_ab_stages=7,
    tcgen05_acc_stages=2,
    tcgen05_c_stages=2,
    tcgen05_num_epi_warps=4,
)


def dense_config(bn: int, acc_stages: int, store: str) -> helion.Config:
    """One-CTA persistent tcgen05 schedule of the dense arms."""
    return helion.Config(
        block_sizes=[128, bn, 64],
        loop_orders=[[0, 1, 2]],
        num_warps=8,
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=acc_stages,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_c_store_mode=store,
    )


def _gate(x: torch.Tensor, y: torch.Tensor, activation: str) -> torch.Tensor:
    """Gate FP32 `x` by `y`: SwiGLU, ordered clamped SwiGLU or SiTU-GLU."""
    if activation == "swiglu":
        return (x * (1.0 / (1.0 + torch.exp(-x)))) * y
    if activation == "clamped":
        x = torch.where(x < LIMIT, x, LIMIT)
        lo = torch.where(y > -LIMIT, y, -LIMIT)
        y = torch.where(lo < LIMIT, lo, LIMIT) + 1.0
        return (x * (1.0 / (1.0 + torch.exp(-(ALPHA * x))))) * y
    tg = torch.tanh(x / GATE_BETA)
    sig = 0.5 + tg / (1.0 + tg * tg)
    return ((GATE_BETA * tg) * sig) * (UP_BETA * torch.tanh(y / UP_BETA))


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=False, ignore_warnings=_QUIET
)
def fused(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """Contract [E, M, K] with [E, K, N] and gate interleaved groups of eight."""
    e_, m, k = a.shape
    n = w.shape[2]
    out = torch.empty([e_, m, n // 2], dtype=a.dtype, device=a.device)
    for bi, mi, ni in hl.tile([e_, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (
            (acc * row_scale[bi.index[:, None, None], mi.index[None, :, None]])
            * post[bi.index[:, None, None]]
        ).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = _gate(x, y, activation).to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        out[bi.index[:, None, None], mi.index[None, :, None], cols[None, None, :]] = (
            result
        )
    return out


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=False, ignore_warnings=_QUIET
)
def fused_dist(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    out: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """`fused` in the form of Dist-MoE's W13 epilogue: the expert as a scalar,
    the caller's output, and a store bounded by the expert's live rows
    `edges[e + 1] - edges[e]`."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        value = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        panels = value.reshape(m.block_size, n.block_size // 16, 2, 8).permute(
            0, 1, 3, 2
        )
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = _gate(x, y, activation).to(torch.bfloat16)
        live = edges[e + 1] - edges[e]
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
    return out


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=False, ignore_warnings=_QUIET
)
def identity(
    a: torch.Tensor, w: torch.Tensor, row_scale: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    """The contraction of `fused`, storing its scaled and rounded value."""
    e_, m, k = a.shape
    n = w.shape[2]
    out = torch.empty([e_, m, n], dtype=a.dtype, device=a.device)
    for bi, mi, ni in hl.tile([e_, m, n], block_size=[1, None, None]):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        out[bi, mi, ni] = (
            (acc * row_scale[bi.index[:, None, None], mi.index[None, :, None]])
            * post[bi.index[:, None, None]]
        ).to(torch.bfloat16)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=False, ignore_warnings=_QUIET
)
def gate(
    h1: torch.Tensor, out: torch.Tensor, activation: Annotated[str, hl.constexpr]
) -> torch.Tensor:
    """Gate the interleaved groups of eight of [R, N] rows into [R, N // 2]."""
    r, f = out.shape
    for tr, tf in hl.tile([r, f]):
        col = tf.index
        gate_col = col // 8 * 16 + col % 8
        x = h1[tr, gate_col].float()
        y = h1[tr, gate_col + 8].float()
        out[tr, tf] = _gate(x, y, activation).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def worklist(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Dist-MoE's grouped projection: [R, K] rows in expert runs against
    [E, N, K] weights, the product stored without scales."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


class Operands(NamedTuple):
    a: torch.Tensor  # [E, M, K]
    weight: torch.Tensor  # [E, N, K], the storage of every arm
    row_scale: torch.Tensor  # [E, M]
    post: torch.Tensor  # [E]
    offsets: torch.Tensor  # [E + 1], the expert row runs of the worklist
    h1: torch.Tensor  # [E * M, N], written by the worklist
    h2: torch.Tensor  # [E * M, N // 2], written by the gate after the worklist

    def dense(self) -> tuple[torch.Tensor, ...]:
        return self.a, self.weight.transpose(1, 2), self.row_scale, self.post

    def grouped(self) -> tuple[torch.Tensor, ...]:
        return self.a.reshape(-1, K), self.weight, self.offsets, self.h1


def operands(
    experts: int, rows: int, device: str | torch.device, *, fill: bool = True
) -> Operands:
    """Operands of one shape: seeded with products and gates of order one, or
    uninitialized (`fill=False`) for a render."""
    generator = torch.Generator(device=device).manual_seed(experts * 1000 + rows)

    def normal(*shape: int) -> torch.Tensor:
        if not fill:
            return torch.empty(shape, dtype=torch.bfloat16, device=device)
        values = torch.randn(shape, generator=generator, device=device)
        return (values * 0.125).to(torch.bfloat16)

    def scale(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device) + 0.5

    return Operands(
        normal(experts, rows, K),
        normal(experts, N, K),
        scale(experts, rows),
        scale(experts),
        torch.arange(experts + 1, dtype=torch.int64, device=device) * rows,
        torch.zeros([experts * rows, N], dtype=torch.bfloat16, device=device),
        torch.zeros([experts * rows, N // 2], dtype=torch.bfloat16, device=device),
    )


def dense_grid(form: str, sweep: bool) -> list[tuple[int, int, str]]:
    """The dense configurations of a run: the default cell or the whole grid,
    without the TMA store for the row-masked `dist` form."""
    grid = [
        point for point in DENSE_GRID if form == "reference" or point[2] == "direct"
    ]
    return grid if sweep else grid[:1]


def live_edges(experts: int, live: int, device: str | torch.device) -> torch.Tensor:
    """Row edges that give every expert `live` rows."""
    return torch.arange(experts + 1, dtype=torch.int64, device=device) * live


def gate_configs(bound: BoundKernel) -> list[helion.Config]:
    """Candidates of the separate gate kernel: one element per thread at
    GATE_BLOCK_SIZES, then the compiler's own seeds for the kernel."""
    scalar = [helion.Config(block_sizes=list(sizes)) for sizes in GATE_BLOCK_SIZES]
    return list(dict.fromkeys([*scalar, *bound.config_spec.compiler_seed_configs]))


class Reference(NamedTuple):
    product: torch.Tensor  # FP32 [E, M, N]: what the worklist stores, rounded
    value: torch.Tensor  # BF16 [E, M, N], scaled and rounded: identity's output


def contraction(ops: Operands) -> Reference:
    """The FP32 contraction in torch, and its scaled and rounded value."""
    product = torch.bmm(ops.a.float(), ops.weight.float().transpose(1, 2))
    value = (product * ops.row_scale[:, :, None]) * ops.post[:, None, None]
    return Reference(product, value.to(torch.bfloat16))


def gate_pairs(value: torch.Tensor, activation: str) -> torch.Tensor:
    """Gate the interleaved groups of eight of BF16 [..., 2 * F] columns into
    [..., F] in torch, as every arm pairs them."""
    *lead, width = value.shape
    panels = value.float().reshape(*lead, width // 16, 2, 8)
    x, y = (half.reshape(*lead, width // 2) for half in panels.unbind(-2))
    return _gate(x, y, activation).to(torch.bfloat16)


class Program(NamedTuple):
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor


def capture(forward: Callable[[], torch.Tensor]) -> Program:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    stream.synchronize()
    # The graph owns what the CuTe launcher keeps for its captured launches.
    with helion.runtime.cute_cuda_graph(stream=stream) as graph:
        output = forward()
    return Program(graph, output)


def replay_checked(program: Program, *destinations: torch.Tensor) -> torch.Tensor:
    """Replay `program` once into destinations that hold SENTINEL (its output
    unless others are named) and return its output."""
    for destination in destinations or (program.output,):
        destination.view(torch.int16).fill_(SENTINEL)
    program.graph.replay()
    return program.output


def check_arms(
    programs: dict[str, Program],
    ops: Operands,
    ref: Reference,
    activation: str,
    live: int,
) -> tuple[int, int]:
    """Compare with torch what one replay of every arm stores. Returns the
    elements of the live rows in which fused and split differ, and the elements
    fused wrote past them."""
    gated = gate_pairs(ref.value, activation)
    close = functools.partial(torch.testing.assert_close, atol=0.1, rtol=2e-2)

    fused_out = replay_checked(programs["fused"]).reshape(gated.shape)
    close(fused_out[:, :live], gated[:, :live])
    overwritten = int((fused_out[:, live:].view(torch.int16) != SENTINEL).sum())
    close(replay_checked(programs["identity"]), ref.value)
    split = replay_checked(programs["split"]).reshape(gated.shape)
    close(split, gated)
    differing = int(
        (
            fused_out[:, :live].view(torch.int16) != split[:, :live].view(torch.int16)
        ).sum()
    )
    # The worklist stores the product without the scales into h1, and the gate
    # behind it reads h1: that arm's h2 is the gate of what its h1 holds.
    stored = replay_checked(programs["worklist"])
    close(stored.float().reshape(ref.product.shape), ref.product)
    replay_checked(programs["worklist_split"], ops.h1, ops.h2)
    close(ops.h1.float().reshape(ref.product.shape), ref.product)
    close(ops.h2, gate_pairs(ops.h1, activation))
    return differing, overwritten


def time_arms(
    programs: dict[str, Program], windows: int, replays: int
) -> dict[str, list[float]]:
    """Microseconds per replay of each arm in every window, in alternating order."""
    for program in programs.values():
        for _ in range(20):
            program.graph.replay()
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {name: [] for name in programs}
    for window in range(windows):
        for name in list(programs)[:: 1 if window % 2 == 0 else -1]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                programs[name].graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / replays)
    return samples


def split_arm(
    ops: Operands,
    activation: str,
    run_identity: Callable[..., torch.Tensor],
    run_gate: Callable[..., torch.Tensor],
    out: torch.Tensor,
) -> Callable[[], torch.Tensor]:
    """The identity GEMM, then the gate of its output into `out`."""
    dense = ops.dense()

    def forward() -> torch.Tensor:
        return run_gate(run_identity(*dense).reshape(-1, N), out, activation)

    return forward


def fastest_gate(
    ops: Operands,
    activation: str,
    run_identity: Callable[..., torch.Tensor],
    bound: BoundKernel,
    replays: int,
) -> list[tuple[helion.Config, float]]:
    """Every candidate of the bound gate with the microseconds of the split arm
    that runs it, fastest first. A candidate launched as a programmatic
    dependent gains behind the GEMM only, so the candidates are timed there."""
    configs = gate_configs(bound)
    programs = {
        str(index): capture(
            split_arm(
                ops, activation, run_identity, bound.compile_config(config), ops.h2
            )
        )
        for index, config in enumerate(configs)
    }
    times = time_arms(programs, 8, replays)
    ranked = [(config, median(times[str(i)])) for i, config in enumerate(configs)]
    return sorted(ranked, key=operator.itemgetter(1))


def run_cell(
    ops: Operands,
    activation: str,
    point: tuple[int, int, str],
    gate_config: helion.Config,
    run_gate: Callable[..., torch.Tensor],
    run_worklist: Callable[..., torch.Tensor],
    ref: Reference,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Check, and unless --check-only time, the arms at one dense configuration
    with the gate kernel at `gate_config`."""
    bn, acc_stages, store = point
    experts, rows = ops.row_scale.shape
    live = rows if args.live is None else args.live
    config = dense_config(bn, acc_stages, store)
    dense, grouped = ops.dense(), ops.grouped()
    if args.form == "dist":
        masked = (
            *dense,
            live_edges(experts, live, ops.a.device),
            torch.zeros_like(ops.h2).reshape(experts, rows, N // 2),
            activation,
        )
        run_masked = fused_dist.bind(masked).compile_config(config)

        def run_fused_arm() -> torch.Tensor:
            return run_masked(*masked)
    else:
        run_fused = fused.bind((*dense, activation)).compile_config(config)

        def run_fused_arm() -> torch.Tensor:
            return run_fused(*dense, activation)

    run_identity = identity.bind(dense).compile_config(config)
    split_out = torch.zeros_like(ops.h2)
    programs = {
        "fused": capture(run_fused_arm),
        "identity": capture(lambda: run_identity(*dense)),
        "split": capture(split_arm(ops, activation, run_identity, run_gate, split_out)),
        "worklist": capture(lambda: run_worklist(*grouped)),
        "worklist_split": capture(
            lambda: run_gate(run_worklist(*grouped), ops.h2, activation)
        ),
    }
    differing, overwritten = check_arms(programs, ops, ref, activation, live)
    cell: dict[str, object] = {
        "experts": experts,
        "rows": rows,
        "form": args.form,
        "live": live,
        "tiles": experts * (rows // 128) * (N // bn),
        "activation": activation,
        "block_n": bn,
        "acc_stages": acc_stages,
        "store": store,
        "gate_config": dict(gate_config),
        "fused_split_differing_elements": differing,
        "masked_rows_overwritten_elements": overwritten,
    }
    label = f"E={experts} M={rows} {activation} bn={bn} acc={acc_stages} {store}"
    if args.form == "dist":
        label += f" dist live={live}"
    if differing:
        print(
            f"MISMATCH {label}: fused != split in {differing} elements "
            f"with the gate at {gate_config}",
            flush=True,
        )
    if overwritten:
        print(
            f"MISMATCH {label}: {overwritten} elements written past the live rows",
            flush=True,
        )
    if args.check_only:
        return cell
    us = time_arms(programs, args.windows, args.replays)
    paired = {
        key: median(b - a for a, b in zip(us["identity"], us[arm], strict=True))
        for key, arm in (("f", "fused"), ("s", "split"))
    }
    cell |= {
        "us": {arm: median(us[arm]) for arm in ARMS},
        **paired,
        "d": median(us["identity"]),
        "w": median(us["worklist"]),
        "samples_us": us,
    }
    print(
        f"{label}: "
        + " ".join(f"{arm}={median(us[arm]):.2f}" for arm in ARMS)
        + f" us; f={paired['f']:+.2f} s={paired['s']:+.2f}",
        flush=True,
    )
    return cell


def run_shape(
    experts: int,
    rows: int,
    grid: list[tuple[int, int, str]],
    args: argparse.Namespace,
    report: dict[str, object],
) -> None:
    """Run every cell of one operand shape, writing the report after each."""
    cells, gates = report["cells"], report["gates"]
    assert isinstance(cells, list) and isinstance(gates, list)
    ops = operands(experts, rows, "cuda")
    dense, grouped = ops.dense(), ops.grouped()
    run_worklist = worklist.bind(grouped).compile_config(WORKLIST_CONFIG)
    ref = contraction(ops)
    for activation in args.activation:
        bound_gate = gate.bind((ops.h1, ops.h2, activation))
        if args.check_only:
            # A timing run may pick any candidate: every cell is checked with
            # each of them.
            candidates = gate_configs(bound_gate)
        else:
            run_identity = identity.bind(dense).compile_config(dense_config(*grid[0]))
            ranked = fastest_gate(
                ops, activation, run_identity, bound_gate, args.replays
            )
            candidates = [ranked[0][0]]
            gates.append(
                {
                    "experts": experts,
                    "rows": rows,
                    "activation": activation,
                    "candidates": [
                        {"config": dict(config), "split_us": split_us}
                        for config, split_us in ranked
                    ],
                }
            )
            print(
                f"E={experts} M={rows} {activation}: gate at {ranked[0][0]}, split "
                f"{ranked[0][1]:.2f} us (slowest candidate {ranked[-1][1]:.2f} us)",
                flush=True,
            )
        for point in grid:
            for config in candidates:
                cells.append(
                    run_cell(
                        ops,
                        activation,
                        point,
                        config,
                        bound_gate.compile_config(config),
                        run_worklist,
                        ref,
                        args,
                    )
                )
                if args.json:
                    with open(args.json, "w") as f:
                        json.dump(report, f, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify without timing, with every gate candidate; fail unless fused "
        "equals split bit for bit",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Dense block_n (128, 64) x accumulator stages (2, 1) x store (TMA, direct)",
    )
    parser.add_argument(
        "--experts", type=int, nargs="+", default=[1, 4], choices=[1, 4]
    )
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[128, 512], help="Rows per expert"
    )
    parser.add_argument(
        "--activation", nargs="+", default=["swiglu"], choices=ACTIVATIONS
    )
    parser.add_argument(
        "--form",
        default=FORMS[0],
        choices=FORMS,
        help="Source form of the fused arm: the index idiom with a fresh output, "
        "or Dist-MoE's epilogue with the caller's output and a row mask",
    )
    parser.add_argument(
        "--live",
        type=int,
        help="Live rows per expert of --form dist (default: every row)",
    )
    parser.add_argument("--json", help="Write every cell to this file as it completes")
    parser.add_argument("--windows", type=int, default=24, help="Timing windows")
    parser.add_argument(
        "--replays", type=int, default=100, help="Graph replays per window and arm"
    )
    args = parser.parse_args()
    if args.windows < 2 or args.windows % 2 or args.replays < 1:
        parser.error("Use an even number of windows >= 2 and at least one replay.")
    if any(rows <= 0 or rows % 128 for rows in args.rows):
        parser.error("Rows per expert must be a positive multiple of 128.")
    if args.live is not None and args.form != "dist":
        parser.error("--live bounds the store of --form dist.")
    if args.live is not None and not 0 <= args.live <= min(args.rows):
        parser.error("--live must lie between 0 and the rows per expert.")

    grid = dense_grid(args.form, args.sweep)
    cells: list[dict[str, object]] = []
    report: dict[str, object] = {
        "K": K,
        "N": N,
        "form": args.form,
        "live": args.live,
        "device": torch.cuda.get_device_name(),
        "windows": args.windows,
        "replays": args.replays,
        "gates": [],
        "cells": cells,
    }
    for rows, experts in itertools.product(args.rows, args.experts):
        run_shape(experts, rows, grid, args, report)
    if not any(
        cell["fused_split_differing_elements"]
        or cell["masked_rows_overwritten_elements"]
        for cell in cells
    ):
        print(f"fused equals split bit for bit in every cell ({len(cells)} cells)")
    elif args.check_only:
        raise SystemExit("fused and split differ; see the MISMATCH lines")


if __name__ == "__main__":
    main()
