"""A register cache's sweeps load and store packets.

Under register reloads ``fuse_two_pass_loads`` keeps the first sweep's
element loads of a row in a register fragment (``_fuse_cache_<i>``) that the
later sweeps read.  ``vectorize_affine_tile_lanes`` reads the cache's slots
as the thread's private memory (``private_register_caches``), so the first
sweep loads its elements as one packet and the store sweep writes one, as
they do under gmem reloads, where each sweep loads its packet again.  The
row is a BatchNorm in training as helion.inductor emits it, read and written
through a flat index (``batch_norm_training_flat_runs``).  CPU code
generation; the ``cuda`` test runs the kernel.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.fuse_two_pass_loads import private_register_caches
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_row_seed_kernels import batch_norm_training_flat_runs

if TYPE_CHECKING:
    from collections.abc import Iterator

cutlass = pytest.importorskip("cutlass")

# Code-generation checks on CPU; the test that runs the kernel is ``cuda``.
pytestmark = pytest.mark.cpu_only

_batch_norm = helion.kernel(
    batch_norm_training_flat_runs,
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)

# One row per CTA, 128 threads of one 4-element packet each.
_ROW = {
    "block_sizes": [1],
    "num_threads": [1, 128],
    "cute_vector_widths": [4, 1],
}


def _args(device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
    x = torch.randn(262144, device=device).to(torch.bfloat16)
    stats = [torch.randn(512, device=device) for _ in range(4)]
    stats[0] = stats[0].abs()
    outputs = [torch.empty(512, device=device) for _ in range(2)]
    return (x, *stats, *outputs, torch.empty_like(x))


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_target():
        yield


def _code(reloads: str, **knobs: object) -> str:
    bound = cpu_bind(_batch_norm, _args())
    config = dict(bound.config_spec.default_config())
    config.update(_ROW, cute_reduction_reloads=[reloads], **knobs)
    return bound.to_code(helion.Config(**config))


def test_register_reloads_keep_the_row_packets(cpu_only: None) -> None:
    # The first sweep loads its packet into the cache, the variance sweep
    # reads the cache, and the normalize sweep stores a packet of what it
    # reads from it (its scalar fallback reads the cache too).  One lane per
    # loop body (``cute_pair_lane_math`` off), so each sweep reads the cache
    # in one statement.
    code = _code("register", cute_pair_lane_math=False)
    assert code.count("cute.arch.load(x.iterator") == 1, code
    assert "_fuse_cache_0[(synthetic_lane_1 - 0) // 1] = load" in code
    assert code.count("load = _fuse_cache_0[(synthetic_lane_1 - 0) // 1]") == 3
    assert code.count("_cute_store_u16_vec(out.iterator") == 1, code


def test_gmem_reloads_load_a_packet_in_every_sweep(cpu_only: None) -> None:
    code = _code("gmem")
    assert "_fuse_cache_" not in code
    assert code.count("cute.arch.load(x.iterator") == 3, code
    assert code.count("_cute_store_u16_vec(out.iterator") == 1, code


def _accesses(source: str) -> frozenset[str]:
    return frozenset().union(*private_register_caches(ast.parse(source).body).values())


def _slot(text: str, ctx: type[ast.expr_context]) -> str:
    """``ast.dump`` of the subscript ``text`` read (``ast.Load``) or written
    (``ast.Store``)."""
    node = ast.parse(text, mode="eval").body
    assert isinstance(node, ast.Subscript)
    node.ctx = ctx()
    return ast.dump(node, include_attributes=False)


_CACHE = """
_fuse_cache_0 = cute.make_rmem_tensor(4, cutlass.Float32)
for synthetic_lane_1 in cutlass.range_constexpr(4):
    _fuse_cache_0[(synthetic_lane_1 - 0) // 1] = v
for synthetic_lane_1 in cutlass.range_constexpr(4):
    w = _fuse_cache_0[(synthetic_lane_1 - 0) // 1]
"""


def test_a_private_register_cache_is_private_memory() -> None:
    slot = "_fuse_cache_0[(synthetic_lane_1 - 0) // 1]"
    assert _accesses(_CACHE) == {_slot(slot, ast.Store), _slot(slot, ast.Load)}


@pytest.mark.parametrize(
    "extra",
    [
        # Escapes into a call, an alias or an attribute.
        "consume(_fuse_cache_0)",
        "alias = _fuse_cache_0",
        "n = _fuse_cache_0.layout",
        # A second binding.
        "_fuse_cache_0 = cute.make_rmem_tensor(4, cutlass.Float32)",
        # A slot read at a loaded index.
        "u = _fuse_cache_0[(idx.iterator + 0).load()]",
    ],
)
def test_a_cache_that_escapes_is_no_private_memory(extra: str) -> None:
    assert _accesses(_CACHE + extra + "\n") == frozenset()


def test_only_register_caches_are_private_memory() -> None:
    # A shared-memory cache, which other threads' slots neighbour, and a
    # register fragment of another pass are left to their own proofs.
    shared = _CACHE.replace(
        "cute.make_rmem_tensor(4, cutlass.Float32)",
        "cute.make_tensor(_fuse_cache_0_ptr, (512,))",
    )
    assert _accesses(shared) == frozenset()
    assert _accesses(_CACHE.replace("_fuse_cache_0", "fragment")) == frozenset()


# The row reloaded from memory in every sweep, then held in registers, and
# held in registers with the bounds the launch proves dropped, as its seed
# spells it (``CuteLaneSplitCtaRowHeuristic``).
_FORMS: list[dict[str, object]] = [
    {"cute_reduction_reloads": ["gmem"]},
    {"cute_reduction_reloads": ["register"]},
    {"cute_reduction_reloads": ["register_prefetch"], "cute_proven_bounds": True},
]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_register_packets_match_gmem_reloads_bitwise() -> None:
    """Each form of the row in registers against the row reloaded from
    memory, bitwise, and against eager PyTorch."""
    torch.manual_seed(0)
    args = _args(DEVICE)
    x, running_var, running_mean, weight, bias = args[:5]
    results = []
    for form in _FORMS:
        run = [a.clone() for a in args]
        bound = _batch_norm.bind(tuple(run))
        bound.set_config(helion.Config(**_ROW, **form))
        bound(*run)
        results.append(run)
    for other in results[1:]:
        for a, b in zip(results[0], other, strict=True):
            assert torch.equal(a, b)
    channels = x.float().view(32, 512, 16).transpose(0, 1).reshape(512, -1)
    var, mean = torch.var_mean(channels, dim=1, correction=0)
    y = (channels - mean[:, None]) * torch.rsqrt(var + 1e-5)[:, None]
    y = y * weight[:, None] + bias[:, None]
    y = torch.where(y > 0, y, y * 0.2).to(torch.bfloat16).float()
    expected = y.view(512, 32, 16).transpose(0, 1).reshape(-1)
    run = results[0]
    torch.testing.assert_close(run[7].float(), expected, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(run[5], mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(run[6], torch.rsqrt(var + 1e-5), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        run[1],
        var * 1.0019569471624266 * 0.1 + running_var * 0.9,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        run[2], mean * 0.1 + running_mean * 0.9, atol=1e-5, rtol=1e-5
    )
