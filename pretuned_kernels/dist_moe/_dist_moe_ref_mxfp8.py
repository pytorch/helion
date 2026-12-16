"""Eager reference for the G8-interleaved MXFP8 W13 projection."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from helion._testing import import_path
from helion._testing.dot_scaled import reference_dot_scaled

if TYPE_CHECKING:
    from collections.abc import Callable

    from pretuned_kernels.dist_moe._dist_moe_bindings import Arguments

_bindings = import_path(Path(__file__).with_name("_dist_moe_bindings.py"))
_gate = import_path(Path(__file__).with_name("_dist_moe_ref_gate.py"))


def _scale_indices(rows: int, groups: int, device: torch.device) -> torch.Tensor:
    """Map each logical row and K group to its byte in a 128-by-4 scale tile."""
    row_tiles, group_tiles = (rows + 127) // 128, (groups + 3) // 4
    physical = torch.arange(row_tiles * group_tiles * 512, device=device)
    return (
        physical.view(row_tiles, group_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(row_tiles * 128, group_tiles * 4)[:rows, :groups]
    )


def _encode(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale each group of 32 values by its upward-rounded E8M0 exponent."""
    blocks = values.unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1)
    ratio = torch.where(torch.isnan(peak), float("inf"), peak) * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = bits >> 23
    mantissa = bits & 0x7FFFFF
    # Code zero represents 2**-127, halfway through the FP32 subnormal range.
    rounded = exponent + (mantissa != 0)
    code = torch.where(exponent == 0, (mantissa > 0x400000).int(), rounded)
    inverse = ((254 - code) << 23).view(torch.float32)
    inverse = torch.where(code == 255, float("nan"), inverse)
    payload = (blocks * inverse[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return payload.flatten(-2), code.to(torch.uint8)


def _clamped_up(y: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply the G8 kernel's ordered comparisons before shifting the up value."""
    lo = torch.where(y > -limit, y, -limit)
    return torch.where(lo < limit, lo, limit) + 1.0


@_bindings.register
class BatchedGatedRows(_bindings.Reference):
    """Use finite, exactly representable FP8 inputs and the captured expert counts."""

    kernel = "helion_mxfp8_batched._mxfp8_batched_gated_rows"

    def fill(self, arguments: Arguments, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        for name in ("a", "w"):
            tensor = arguments[name]
            tensor.copy_(
                torch.randint(-2, 3, tensor.shape, dtype=torch.int8, generator=gen)
            )
        for name in ("sa", "sw"):
            scale = arguments[name].view(torch.uint8)
            scale.copy_(
                torch.randint(126, 129, scale.shape, dtype=torch.uint8, generator=gen)
            )
        arguments["q"].view(torch.uint8).fill_(42)
        arguments["sf"].fill_(120)

    def _activate(
        self, x: torch.Tensor, y: torch.Tensor, arguments: Arguments
    ) -> torch.Tensor:
        x, y = x.float(), y.float()
        if arguments["clamped"]:
            limit = arguments["limit"]
            gate = torch.where(x < limit, x, limit)
            sigmoid = 1.0 / (1.0 + torch.exp(-arguments["alpha"] * gate))
            return (gate * sigmoid) * _clamped_up(y, limit)
        return _gate.forward(x, y, *arguments.values[7:])

    def eager(self, arguments: Arguments) -> Callable[[], torch.Tensor]:
        a, w, sa, sw, q, sf, edges = arguments.values[:7]
        _, rows, k = a.shape
        width = q.size(-1)
        counts = [hi - lo for lo, hi in itertools.pairwise(edges.tolist())]
        assert len(counts) == a.size(0) and all(0 <= live <= rows for live in counts)
        left = _scale_indices(rows, k // 32, a.device)
        right = _scale_indices(2 * width, k // 32, a.device)
        output = _scale_indices(rows, width // 32, a.device)

        def program() -> torch.Tensor:
            for e, live in enumerate(counts):
                if live == 0:
                    continue
                h1 = reference_dot_scaled(
                    a[e, :live],
                    sa[e, left[:live]],
                    w[e].T,
                    sw[e].view(torch.uint8)[right],
                ).to(torch.bfloat16)
                # Each eight gate columns are followed by the corresponding up columns.
                panels = h1.reshape(live, width // 8, 2, 8)
                x, y = panels.unbind(dim=2)
                gated = self._activate(
                    x.reshape(live, width), y.reshape(live, width), arguments
                )
                payload, codes = _encode(gated)
                q[e, :live].copy_(payload)
                sf[e, output[:live]] = codes
            return q

        return program


@_bindings.register
class BatchedTableRows(BatchedGatedRows):
    """Check both table reads at the encodings produced by the BF16 round."""

    kernel = "helion_mxfp8_batched._mxfp8_batched_table_rows"
    factor_names: ClassVar[tuple[str, ...]] = ("gate_table", "up_table")

    def fill(self, arguments: Arguments, seed: int) -> None:
        super().fill(arguments, seed)
        gen = torch.Generator().manual_seed(seed + 1)
        for name in self.factor_names:
            table = arguments[name]
            values = torch.randint(
                -64, 65, table.shape, dtype=torch.int16, generator=gen
            )
            table.copy_(values.float() * 0.125)

    def _activate(
        self, x: torch.Tensor, y: torch.Tensor, arguments: Arguments
    ) -> torch.Tensor:
        gate = arguments["gate_table"][x.view(torch.int16).int() & 65535]
        up = arguments["up_table"][y.view(torch.int16).int() & 65535]
        return gate * up


@_bindings.register
class BatchedGateTableRows(BatchedTableRows):
    """Use the stored gate factor and the native clamped or ordinary up operand."""

    kernel = "helion_mxfp8_batched._mxfp8_batched_gate_table_rows"
    factor_names = ("gate_table",)

    def _activate(
        self, x: torch.Tensor, y: torch.Tensor, arguments: Arguments
    ) -> torch.Tensor:
        gate = arguments["gate_table"][x.view(torch.int16).to(torch.int32) & 65535]
        up = y.float()
        if arguments["clamped"]:
            up = _clamped_up(up, arguments["limit"])
        return gate * up
