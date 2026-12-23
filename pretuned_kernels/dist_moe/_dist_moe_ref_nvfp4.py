"""Eager checks for NVFP4 input publication, requantization and peer projections."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from helion._testing import import_path
from helion._testing.nvfp4_pool_attention import e2m1_value

if TYPE_CHECKING:
    from collections.abc import Callable

    from pretuned_kernels.dist_moe._dist_moe_bindings import Arguments

_bindings = import_path(Path(__file__).with_name("_dist_moe_bindings.py"))
_grouped = import_path(Path(__file__).with_name("_dist_moe_ref_grouped.py"))
_mx = import_path(Path(__file__).with_name("_dist_moe_ref_mxfp8.py"))


def _edges(device: torch.device) -> torch.Tensor:
    return torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=device)


def _encode(
    x: torch.Tensor, edges: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the packed E2M1 values, natural group scales and row reciprocals."""
    peak = x.abs().amax(-1)
    # The BF16 magnitude reduction saturates NaN peaks to +inf.
    # The row multiplier becomes zero, so finite groups keep
    # their signs and use the smallest positive scale.
    peak = torch.where(peak.isnan(), torch.inf, peak)
    # Preserve both FP32 reciprocal roundings of the token scale.
    global_scale = 2688.0 * peak.amax(-1).clamp(min=1e-8).reciprocal()
    inverse = global_scale.reciprocal()
    raw = peak * global_scale[:, None] * (1.0 / 6.0)
    block = raw.abs().clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    scales = block.view(torch.uint8)
    value = x * (global_scale[:, None] / block.float())[..., None]
    mag = value.abs()
    code = torch.bucketize(mag, edges, out_int32=True).byte()
    # At these three midpoints the higher code is even. Preserve -0.
    code += (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
    code |= torch.signbit(value).byte() << 3
    # The saturating E2M1 conversion maps either sign of NaN to +6.
    code = torch.where(value.isnan(), 7, code)
    payload = (code[..., ::2] | (code[..., 1::2] << 4)).view(torch.int32)
    return payload, scales, inverse


@_bindings.register
class PublishRows(_bindings.Reference):
    kernel = "helion_nvfp4_wire._quant_nv_routes_into_wire"

    def fill(self, arguments: Arguments, seed: int) -> None:
        data = arguments["x_TGP"]
        _mx._fill_publication(arguments, data, arguments["ids_TK"], seed)
        arguments.regions["x_at"].copy_(data.view(torch.uint8).flatten())

    def eager(self, arguments: Arguments) -> Callable[[], None]:
        data = (
            arguments.regions["x_at"]
            .view(torch.bfloat16)
            .view(*arguments["q_TGP"].shape[:2], 16)
        )
        edges = _edges(data.device)

        def program() -> None:
            payload, scales, inverse = _encode(data.float(), edges)
            arguments["q_TGP"].copy_(payload)
            arguments["s_TG"].copy_(scales)
            arguments["inv_T"].copy_(inverse)
            _mx._publish_routes(
                arguments,
                arguments["ids_TK"],
                arguments["routing_TK"],
                arguments["header_1"],
            )

        return program


@_bindings.register
class Requantize(_bindings.Reference):
    kernel = "helion_nvfp4_g8._requant_g8_peer_prefix"

    def fill(self, arguments: Arguments, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        data = arguments["data"].view(torch.bfloat16)
        data.copy_(torch.randint(-8, 9, data.shape, generator=gen, dtype=torch.int8))
        # Alternate peaks so a row cannot reuse its neighbor's inverse
        # scale. Seven also exercises the two separately rounded reciprocals.
        data[::2].clamp_(-7, 7)
        data[::2, 0] = 7
        data[1::2, 0] = 8
        # The layout fixture gives the raw input address its own storage.
        arguments.regions["data_at"].copy_(data.view(torch.uint8).flatten())
        atoms = arguments["atom_rows"]
        slot = arguments.names.index("atom_rows")
        layout = arguments.binding.tensors[arguments.binding.args[slot]["id"]]
        assert layout is not None
        if "values" not in layout:
            # The largest table exceeds the capture limit for integer tensors.
            counts = arguments["edges"].diff().tolist()
            stride = data.size(0) // len(counts)
            bases = [
                e * stride + r for e, n in enumerate(counts) for r in range(0, n, 128)
            ]
            atoms.fill_(-1)
            atoms[: len(bases)].copy_(atoms.new_tensor(bases))
        for name in ("q", "sf", "inv"):
            arguments[name].view(torch.uint8).fill_(0xA5)

    def eager(self, arguments: Arguments) -> Callable[[], None]:
        q, sf, inv = (arguments[key] for key in ("q", "sf", "inv"))
        data = arguments.regions["data_at"].view(torch.bfloat16).view(*q.shape[:2], 16)
        atoms = arguments["atom_rows"]
        rows = (atoms[atoms >= 0, None] + torch.arange(128, device=q.device)).flatten()
        scales = _mx._scale_indices(q.size(0), q.size(1), q.device)[rows]
        edges = _edges(q.device)

        def program() -> None:
            q[rows], sf[scales], inv[rows] = _encode(data[rows].float(), edges)

        return program


@_bindings.register
class PeerRows(_bindings.Reference):
    kernel = "helion_nvfp4_g8._nvfp4_batched_peer_rows"

    def fill(self, arguments: Arguments, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        for name in ("a", "w"):
            dst = arguments[name].view(torch.uint8)
            dst.copy_(torch.randint(256, dst.shape, generator=gen, dtype=torch.uint8))
        # Integral signed factors keep every FP32 partial sum exact.
        for name in ("sa", "sw", "row_scale", "post"):
            dst = arguments[name]
            dst.copy_(torch.randint(-2, 3, dst.shape, generator=gen, dtype=torch.int8))
        _mx.BatchedPeerRows.fill_routes(arguments)

    def eager(
        self, arguments: Arguments
    ) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
        a, w, sa, sw, row_scale, post, edges = arguments.values[:7]
        left = _mx._scale_indices(a.size(1), a.size(2), a.device)
        right = _mx._scale_indices(w.size(-1), a.size(2), a.device)

        # CUDA graph capture requires unpacking without a host-side table copy.
        def unpack(t: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
            bits = t.view(torch.uint8)
            values = e2m1_value(torch.stack((bits, bits >> 4), -1)).flatten(-2)
            return (values * scales[..., None]).flatten(-2)

        def project(e: int, live: int) -> torch.Tensor:
            x = unpack(a[e, :live], sa[e].float()[left[:live]])
            y = unpack(w[e].permute(2, 0, 1), sw[e].float()[right])
            return ((x @ y.T) * row_scale[e, :live, None] * post[e]).bfloat16()

        return _grouped.peer_projection_program(
            arguments, edges.diff().tolist(), project
        )
