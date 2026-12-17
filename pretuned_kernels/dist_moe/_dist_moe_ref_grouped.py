"""Eager references for BF16 grouped projections with and without a gather.

Each kernel contracts the live rows of every local expert, the runs that the
offsets delimit, with that expert's weight; the eager programs do it with
BF16 ``matmul``: one per expert, and one per expert and half of the pairs
for the gated projection.  A kernel accumulates the same products in FP32 in
another order, so a result can round to another BF16 value than the
program's.  The outputs are compared with a relative bound of 2**-7, which
is one to two BF16 steps (a step is 2**-8 to 2**-7 of its value), and the
gated ones with 2**-5, for what such a step of both H1 operands moves the
gate by.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from pretuned_kernels.dist_moe._dist_moe_bindings import Arguments

_bindings = import_path(Path(__file__).with_name("_dist_moe_bindings.py"))
_gate = import_path(Path(__file__).with_name("_dist_moe_ref_gate.py"))

# (rtol, atol).  One to two BF16 steps, relative, and an absolute floor for
# sums that cancel.
ULP = (2.0**-7, 2.0**-10)
# A gated output moves with both of its H1 operands: up to eight steps,
# relative, and its own floor.
GATED = (2.0**-5, 2.0**-7)


def uniform(tensor: torch.Tensor, generator: torch.Generator, scale: float) -> None:
    """Fill ``tensor`` with values in ``(-scale, scale)``, drawn on the CPU so
    that they are the same on every device."""
    values = torch.rand(tensor.shape, generator=generator, dtype=torch.float32)
    tensor.copy_(((values * 2 - 1) * scale).to(tensor.dtype))


def runs(offsets: torch.Tensor, rows: int) -> list[tuple[int, int]]:
    """The live runs ``[lo, hi)`` that stored offsets delimit, checked: they
    start at row 0, do not decrease and end inside ``rows``."""
    bounds = [int(value) for value in offsets.tolist()]
    assert bounds[0] == 0 and bounds == sorted(bounds) and bounds[-1] <= rows, bounds
    return list(itertools.pairwise(bounds))


def _operands(
    arguments: Arguments, seed: int, source: torch.Tensor | None = None
) -> None:
    """Fill the input or its gather source in (-1, 1) and the weights in
    (-1, 1) / sqrt(K), giving H1 values of order one.
    Stored offsets that delimit no row (a binding captured before its layout
    was written) become balanced runs over the packed rows."""
    generator = torch.Generator().manual_seed(seed)
    a = arguments["a"] if source is None else source
    weight, offsets = arguments["weight"], arguments["offsets"]
    if int(offsets[-1]) == 0:
        experts = offsets.numel() - 1
        offsets.copy_(torch.arange(experts + 1) * (a.size(0) // experts))
    uniform(a, generator, 1.0)
    uniform(weight, generator, weight.size(-1) ** -0.5)


def _project(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``a @ weight.T`` in the operands' BF16."""
    return a @ weight.T


@_bindings.register
class ProjectMma(_bindings.Reference):
    kernel = "helion_grouped._project_mma"
    tolerance: ClassVar = {"out": ULP, "result": ULP}

    def fill(self, arguments: Arguments, seed: int) -> None:
        _operands(arguments, seed)

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        a, weight, offsets, out = arguments.values
        live = runs(offsets, a.size(0))

        def program() -> torch.Tensor:
            for expert, (lo, hi) in enumerate(live):
                out[lo:hi] = _project(a[lo:hi], weight[expert])
            return out

        return program


@_bindings.register
class ProjectMmaDecode(_bindings.Reference):
    kernel = "helion_grouped._project_mma_decode"
    tolerance: ClassVar = {"result": ULP}

    def fill(self, arguments: Arguments, seed: int) -> None:
        _operands(arguments, seed)

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        a, weight, offsets = arguments.values
        live = runs(offsets, a.size(0))

        def program() -> torch.Tensor:
            out = torch.empty(
                (a.size(0), weight.size(1)), dtype=a.dtype, device=a.device
            )
            for expert, (lo, hi) in enumerate(live):
                out[lo:hi] = _project(a[lo:hi], weight[expert])
            return out

        return program

    def written(self, arguments: Arguments, result: object) -> object:
        # The kernel allocates its output uninitialized and writes the live rows.
        return result[: runs(arguments["offsets"], arguments["a"].size(0))[-1][1]]


@_bindings.register
class ProjectGatedMma(_bindings.Reference):
    kernel = "helion_grouped._project_gated_mma"
    tolerance: ClassVar = {"result": GATED}

    def fill(self, arguments: Arguments, seed: int) -> None:
        _operands(arguments, seed)

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        return self._projection(*arguments.values)

    @staticmethod
    def _projection(
        a: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
        *activation: float | bool,
    ) -> Callable[[], torch.Tensor]:
        *gate, stored = activation
        live = runs(offsets, a.size(0))
        half = weight.size(1) // 2

        def program() -> torch.Tensor:
            out = torch.empty((a.size(0), half), dtype=a.dtype, device=a.device)
            for expert, (lo, hi) in enumerate(live):
                rows = weight[expert]
                if stored:
                    # W13 as the layer stores it: the gate rows, then the up rows.
                    x_rows, y_rows = rows[:half], rows[half:]
                else:
                    # Paired: the gate rows of eight features, then their up rows.
                    panels = rows.reshape(half // 8, 2, 8, rows.size(1))
                    x_rows = panels[:, 0].reshape(half, -1)
                    y_rows = panels[:, 1].reshape(half, -1)
                # H1 is BF16 before the gate reads it.
                x = _project(a[lo:hi], x_rows).float()
                y = _project(a[lo:hi], y_rows).float()
                out[lo:hi] = _gate.forward(x, y, *gate).to(out.dtype)
            return out

        return program

    def written(self, arguments: Arguments, result: object) -> object:
        return result[: runs(arguments["offsets"], result.size(0))[-1][1]]


@_bindings.register
class GatherProjectGated(ProjectGatedMma):
    """Gather rows by address, then apply the same gated W13 projection."""

    kernel = "helion_bf16_gather_project._gather_project_gated"
    writes_pointers = True
    pointer_fields: ClassVar = {"ptrs": "offsets"}

    def fill(self, arguments: Arguments, seed: int) -> None:
        dense, ptrs = arguments["dense"], arguments["ptrs"]
        source = torch.empty_like(dense)
        _operands(arguments, seed, source)
        live = runs(arguments["offsets"], dense.size(0))[-1][1]
        assert live <= arguments["capacity"] <= ptrs.numel()
        if arguments["clamped"] and live:
            # One source row takes the gate above its upper bound and the
            # first two up features beyond opposite ends of their range.
            source[0].zero_()
            source[0, 0] = 2 * arguments["limit"]
            weight = arguments["weight"]
            up = weight.size(1) // 2 if arguments["stored"] else 8
            weight[:, :2, 0] = 1
            weight[:, up, 0] = 1
            weight[:, up + 1, 0] = -1
        index = torch.randperm(live, generator=torch.Generator().manual_seed(seed)).to(
            dense.device
        )
        arguments.extra.update(source=source, index=index)
        ptrs.zero_()
        ptrs[:live] = (
            source.data_ptr() + index * source.stride(0) * source.element_size()
        )
        dense.fill_(37)

    def eager(self, arguments: Arguments) -> Callable[[], torch.Tensor]:
        dense, _, _, offsets, arena, byte_offset, weight, _, save, *gate = (
            arguments.values
        )
        project = self._projection(dense, weight, offsets, *gate)
        source, index = arguments.extra["source"], arguments.extra["index"]
        live = dense[: index.numel()]
        saved = None
        if save:
            start = int(byte_offset[0]) // arena.element_size()
            saved = arena.narrow(0, start, live.numel()).view_as(live)

        def program() -> torch.Tensor:
            torch.index_select(source, 0, index, out=live)
            if saved is not None:
                saved.copy_(live)
            return project()

        return program


@_bindings.register
class WeightGradientRowsArena(_bindings.Reference):
    kernel = "helion_grouped._weight_gradient_rows_arena"
    tolerance: ClassVar = {"out": ULP, "result": ULP}

    def fill(self, arguments: Arguments, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        dy, arena, out = arguments["dy"], arguments["arena"], arguments["out"]
        base, rows, inputs = self._field(arguments)
        assert base + rows * inputs <= arena.numel(), (base, rows, inputs)
        uniform(dy, generator, dy.size(0) ** -0.5)
        uniform(arena, generator, 1.0)
        # Every element is written; the program must not lean on zeros.
        out.fill_(1.0)

    @staticmethod
    def _field(arguments: Arguments) -> tuple[int, int, int]:
        """The first element, the rows and the row length of the saved input
        rows in the arena: row-major from byte ``field[0]``."""
        dy, field, out = arguments["dy"], arguments["field"], arguments["out"]
        return (int(field[0]) // 16) * 8, dy.size(0), out.size(2)

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        dy, arena, _field, offsets, out = arguments.values
        base, rows, inputs = self._field(arguments)
        live = runs(offsets, rows)

        def program() -> torch.Tensor:
            x = arena[base : base + rows * inputs].view(rows, inputs)
            for expert, (lo, hi) in enumerate(live):
                out[expert] = dy[lo:hi].T @ x[lo:hi]
            return out

        return program


@_bindings.register
class ProjectPlaced(_bindings.Reference):
    kernel = "helion_grouped._project_placed"
    tolerance: ClassVar = {"dest0": ULP, "dest1": ULP, "result": ULP}

    def fill(self, arguments: Arguments, seed: int) -> None:
        """Routes and owners for the stored runs.  Live row ``m`` of expert
        ``e`` is row ``r`` of the packed input; it goes to rank ``r % 2``, slot
        ``r // 2``, and that slot names it as its owner, but for two kinds of
        row the kernel must not store: every seventh has a route past both
        ranks, and every eleventh a slot that names another row."""
        _operands(arguments, seed)
        # Unowned slots keep the caller's contents in each peer buffer.
        arguments["dest0"].fill_(37)
        arguments["dest1"].fill_(-23)
        offsets, routes, owners = (
            arguments[name] for name in ("offsets", "routes", "owners")
        )
        slots = arguments["dest0"].size(0)
        width = routes.size(1)
        route = torch.zeros(routes.shape, dtype=torch.int64)
        owner = torch.full(owners.shape, -1, dtype=torch.int64)
        for expert, (lo, hi) in enumerate(runs(offsets, arguments["a"].size(0))):
            assert hi - lo <= width, (lo, hi, width)
            for m in range(hi - lo):
                row = lo + m
                rank, slot = row % 2, row // 2
                assert slot < slots, (row, slots)
                if row % 7 == 3:
                    route[expert, m] = 2 * slots + slot
                    continue
                route[expert, m] = rank * slots + slot
                owner[rank, slot] = expert * width + m + (1 if row % 11 == 5 else 0)
        routes.copy_(route.to(routes.dtype))
        owners.copy_(owner.to(owners.dtype))

    def written_rows(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        masks = [
            torch.zeros(dest.size(0), dtype=torch.bool, device=dest.device)
            for dest in (arguments["dest0"], arguments["dest1"])
        ]
        live = runs(arguments["offsets"], arguments["a"].size(0))
        plan = _peer_destination_plan(arguments, [hi - lo for lo, hi in live])
        for placed in plan:
            for mask, (_, slots) in zip(masks, placed, strict=True):
                mask[slots] = True
        return {
            "dest0": masks[0],
            "dest1": masks[1],
            "result0": masks[0],
            "result1": masks[1],
        }

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        a, weight, offsets = arguments.values[:3]
        live = runs(offsets, a.size(0))

        def project(expert: int, count: int) -> torch.Tensor:
            lo = live[expert][0]
            return _project(a[lo : lo + count], weight[expert])

        return peer_projection_program(arguments, [hi - lo for lo, hi in live], project)


def _peer_destination_plan(
    arguments: Arguments, counts: list[int]
) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    routes, owners = arguments["routes"], arguments["owners"]
    slots, width = arguments["dest0"].size(0), routes.size(1)
    # Which rows each destination takes is read from the routes here, on
    # the host; the call then scatters without a data-dependent shape.
    code, owner = routes.cpu().long(), owners.cpu().long()
    plan = []
    for expert, count in enumerate(counts):
        m = torch.arange(count)
        mine = code[expert, :count]
        offset = mine % slots
        placed = []
        for peer in range(2):
            belongs = (mine // slots == peer) & (
                owner[peer, offset] == expert * width + m
            )
            placed.append(
                (m[belongs].to(routes.device), offset[belongs].to(routes.device))
            )
        plan.append(placed)
    return plan


def peer_projection_program(
    arguments: Arguments,
    counts: list[int],
    project: Callable[[int, int], torch.Tensor],
) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
    """Project each expert and scatter rows to the peer slots that own them."""
    dest0, dest1 = arguments["dest0"], arguments["dest1"]
    plan = _peer_destination_plan(arguments, counts)

    def program() -> tuple[torch.Tensor, torch.Tensor]:
        for expert, (count, placed) in enumerate(zip(counts, plan, strict=True)):
            if count:
                value = project(expert, count)
                for dest, (rows, where) in zip((dest0, dest1), placed, strict=True):
                    dest[where] = value[rows]
        return dest0, dest1

    return program
