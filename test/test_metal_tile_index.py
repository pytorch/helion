"""Subscripted tile indices on Metal (``tile.index[:, None]``, the form a
causal mask takes).  A load of a ``tile.index`` value has no tensor behind
it, so Metal reads it as the ``tile_index`` op's own value: the index
variable as the signed index dtype (``metal/memory_ops._tile_index_load``).
Masks, signed index arithmetic, reductions over masked rows, and causal
attention, on its fragment lowering (``metal_matmul="fragment"``) as well,
run on MPS and are checked against float64 references on the CPU."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._compiler.metal import coop_layout
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import no_mpp_lines
from helion._testing.metal_fragment import fragment_config
import helion.language as hl

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def causal_mask(s: torch.Tensor) -> torch.Tensor:
    m, n = s.size()
    out = torch.empty_like(s)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = torch.where(
            tm.index[:, None] >= tn.index[None, :], s[tm, tn], 0.0
        )
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def shifted_causal_mask(s: torch.Tensor) -> torch.Tensor:
    m, n = s.size()
    out = torch.empty_like(s)
    for tm, tn in hl.tile([m, n]):
        keep = tm.index[:, None] - 3 >= tn.index[None, :]
        out[tm, tn] = torch.where(keep, s[tm, tn], 0.0)
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def relative_position_bias(s: torch.Tensor) -> torch.Tensor:
    m, n = s.size()
    out = torch.empty_like(s)
    for tm, tn in hl.tile([m, n]):
        bias = (tn.index[None, :] - tm.index[:, None]).to(torch.float32)
        out[tm, tn] = s[tm, tn] + bias
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def causal_row_sums(s: torch.Tensor) -> torch.Tensor:
    m, n = s.size()
    out = torch.empty([m], dtype=torch.float32, device=s.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        for tn in hl.tile(n):
            v = torch.where(tm.index[:, None] >= tn.index[None, :], s[tm, tn], 0.0)
            acc = acc + v.sum(-1)
        out[tm] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def causal_mm_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    m, d = q.size()
    n = k.size(0)
    out = torch.empty([m, d], dtype=torch.float32, device=q.device)
    for tm in hl.tile(m):
        qi = q[tm, :]
        mi = hl.full([tm], float("-inf"), dtype=torch.float32)
        li = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, d], dtype=torch.float32)
        for tn in hl.tile(n):
            s = torch.mm(qi.to(torch.float32), k[tn, :].to(torch.float32).T) * 0.125
            s = torch.where(tm.index[:, None] >= tn.index[None, :], s, float("-inf"))
            mnew = torch.maximum(mi, torch.amax(s, dim=-1))
            p = torch.exp(s - mnew[:, None])
            alpha = torch.exp(mi - mnew)
            li = li * alpha + torch.sum(p, dim=-1)
            acc = acc * alpha[:, None]
            acc = torch.addmm(acc, p.to(v.dtype), v[tn, :])
            mi = mnew
        out[tm, :] = acc / li[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def causal_dot_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    m, d = q.size()
    n = k.size(0)
    out = torch.empty([m, d], dtype=q.dtype, device=q.device)
    for tm in hl.tile(m):
        qi = q[tm, :]
        mi = hl.full([tm], float("-inf"), dtype=torch.float32)
        li = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, d], dtype=torch.float32)
        for tn in hl.tile(n):
            s = hl.dot(qi, k[tn, :].T) * 0.125
            s = torch.where(tm.index[:, None] >= tn.index[None, :], s, float("-inf"))
            mnew = torch.maximum(mi, torch.amax(s, dim=-1))
            p = torch.exp(s - mnew[:, None])
            alpha = torch.exp(mi - mnew)
            li = li * alpha + torch.sum(p, dim=-1)
            acc = acc * alpha[:, None]
            acc = hl.dot(p.to(v.dtype), v[tn, :], acc=acc)
            mi = mnew
        out[tm, :] = (acc / li[:, None]).to(out.dtype)
    return out


example_causal_attention = helion.kernel(
    import_example("attention").causal_attention.fn,
    backend="metal",
    static_shapes=True,
    fast_math=True,
)


def _lower(m: int, n: int) -> torch.Tensor:
    return torch.arange(m)[:, None] >= torch.arange(n)[None, :]


def _attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    s = (q.double() @ k.double().T) * 0.125
    s = s.masked_fill(~_lower(q.size(0), k.size(0)), float("-inf"))
    return torch.softmax(s, -1) @ v.double()


def _inputs(*shapes: tuple[int, int], dtype: torch.dtype) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return [torch.randn(*shape, generator=g).to(dtype) for shape in shapes]


def _run(
    kernel: helion.Kernel, args: list[torch.Tensor], config: helion.Config | None
) -> torch.Tensor:
    on_mps = [a.to("mps") for a in args]
    bound = kernel.bind(tuple(on_mps))
    if config is None:
        config = bound.config_spec.default_config()
    out = bound.compile_config(config)(*on_mps)
    torch.mps.synchronize()
    return out.cpu().double()


# A fragment config of the kind the search seeds attention with: one SIMD
# group runs each K loop.
_FRAGMENT = fragment_config([32, 32])


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def shifted_tile_argmax(x: torch.Tensor) -> torch.Tensor:
    """The position of each 8-wide tile's largest element of ``x[1:]``, its
    tiles starting one past a multiple of 8."""
    out = torch.zeros([(x.size(0) - 1) // 8, 1], dtype=torch.int64, device=x.device)
    for tile in hl.tile(1, x.size(0), block_size=8):
        out[tile.id, :] = torch.argmax(x[tile], dim=-1, keepdim=True)
    return out


@_requires_mps
class TestMetalTileIndex(unittest.TestCase):
    def test_argmax_of_a_tile_past_a_shifted_begin(self) -> None:
        """A tile's positions count from its first element, the range's
        begin plus a multiple of the block size, on a grid with a thread
        per element (no lane loop records the tile's base)."""
        x = torch.arange(17, dtype=torch.float32).to("mps")
        out = shifted_tile_argmax(x)
        expected = x[1:].cpu().view(2, 8).argmax(-1, keepdim=True)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    def test_causal_mask(self) -> None:
        """``tm.index[:, None] >= tn.index[None, :]`` selects the lower
        triangle at the default config; it was refused ("arange index")."""
        (s,) = _inputs((45, 70), dtype=torch.float32)
        expected = torch.where(_lower(45, 70), s.double(), 0.0)
        torch.testing.assert_close(_run(causal_mask, [s], None), expected)

    def test_signed_index_arithmetic(self) -> None:
        """The index reads as the signed index dtype, so differences below
        zero stay negative: a mask shifted down by 3 rows keeps nothing in
        rows 0-2, and a relative-position bias j - i is negative below the
        diagonal."""
        (s,) = _inputs((45, 70), dtype=torch.float32)
        i, j = torch.arange(45)[:, None], torch.arange(70)[None, :]
        torch.testing.assert_close(
            _run(shifted_causal_mask, [s], None),
            torch.where(i - 3 >= j, s.double(), 0.0),
        )
        torch.testing.assert_close(
            _run(relative_position_bias, [s], None), s.double() + (j - i)
        )

    def test_causal_row_sums(self) -> None:
        """The outer tile's index, subscripted inside the inner loop, masks
        the row sums of each N tile."""
        (s,) = _inputs((45, 70), dtype=torch.float32)
        expected = torch.where(_lower(45, 70), s.double(), 0.0).sum(-1)
        torch.testing.assert_close(
            _run(causal_row_sums, [s], None), expected, atol=1e-4, rtol=1e-5
        )

    def test_causal_attention_on_fragments(self) -> None:
        """Causal attention in its ``torch.mm`` and ``hl.dot`` forms on the
        fragment lowering, over tails in M and N."""
        cases = [
            (causal_mm_attention, torch.float32, 2e-3),
            (causal_dot_attention, torch.float16, 1e-2),
        ]
        for kernel, dtype, atol in cases:
            with self.subTest(kernel=kernel.fn.__name__):
                q, k, v = _inputs((33, 64), (161, 64), (161, 64), dtype=dtype)
                torch.testing.assert_close(
                    _run(kernel, [q, k, v], _FRAGMENT),
                    _attention_reference(q, k, v),
                    atol=atol,
                    rtol=atol,
                )

    def test_example_causal_attention_on_fragments(self) -> None:
        """``examples/attention.py``'s causal_attention, whose mask is
        ``tile_m.index[None, :, None] >= tile_n.index[None, None, :]``, on
        fragments over two heads."""
        q, k, v = (
            t.view(2, -1, 32)
            for t in _inputs((96, 32), (160, 32), (160, 32), dtype=torch.bfloat16)
        )
        on_mps = [t.to("mps") for t in (q, k, v)]
        bound = example_causal_attention.bind(tuple(on_mps))
        out, _ = bound.compile_config(fragment_config([1, 16, 16]))(*on_mps)
        torch.mps.synchronize()
        s = (q.double() @ k.double().transpose(1, 2)) / 32**0.5
        s = s.masked_fill(~_lower(48, 80), float("-inf"))
        torch.testing.assert_close(
            out.cpu().double(),
            torch.softmax(s, -1) @ v.double(),
            atol=3e-2,
            rtol=2e-2,
        )

    @pytest.mark.m5
    def test_causal_mm_attention_default(self) -> None:
        """At its default config the ``torch.mm`` form keeps S's rows in
        registers where the op's layout allows, as the M5 Max's does
        (``metal/mpp_lines.py``), and runs, over tails in M and N; with them
        in the Scalar layout (``no_mpp_lines``) the lane loop around its MPP
        ops moves into its K loop, and runs too.  It used to fail in codegen
        of the subscripted index (InductorLoweringError)."""
        q, k, v = _inputs((33, 64), (161, 64), (161, 64), dtype=torch.float32)
        if coop_layout.gpu_family() in ("M5", "M6"):
            torch.testing.assert_close(
                _run(causal_mm_attention, [q, k, v], None),
                _attention_reference(q, k, v),
                atol=2e-3,
                rtol=2e-3,
            )
        # A kernel of its own: the bound kernel above keeps its compiled code.
        scalar_rows = helion.kernel(
            causal_mm_attention.fn,
            backend="metal",
            static_shapes=True,
            autotune_effort="none",
        )
        with no_mpp_lines():
            out = _run(scalar_rows, [q, k, v], None)
        torch.testing.assert_close(
            out, _attention_reference(q, k, v), atol=2e-3, rtol=2e-3
        )


if __name__ == "__main__":
    unittest.main()
