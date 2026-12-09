"""``metal_blocked_slices``: a persistent reduction's ``:`` dim that its
threads walk in lanes deals each thread a block of consecutive positions
instead of every span-th one
(``MetalPersistentReductionStrategy.serialize_lanes``), rendered on CPU.
The search offers the key where a reduction dim may walk in lanes; the
default config, and every config without the key, renders as before.
``test_metal_blocked_slices_mps.py`` runs the kernels on MPS."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal.msl_phases import vector_coherent_loads
from helion._compiler.metal.search_surface import METAL_BLOCKED_SLICES
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.metal import chunk_attention
from helion._testing.metal import elementwise_add
from helion._testing.metal import render_msl
from helion._testing.metal import slice_row_sums
from helion.autotuner.config_fragment import EnumFragment

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: One SIMD group per row tile: a 128-wide slice takes 4 lanes per thread.
_ONE_SIMDGROUP = {"block_sizes": [1], "num_warps": 1}


@pytest.fixture(autouse=True)
def _no_cuda_work() -> Iterator[None]:
    with forbid_cuda_work():
        yield


def test_each_thread_holds_a_block() -> None:
    """Blocked, thread ``t`` holds positions ``4t`` to ``4t + 3``, and each
    lane's load keeps its position beside the masked row, so a thread's four
    elements have consecutive addresses; strided, ``t``, ``t + 32``, ..."""
    x = torch.randn(100, 128)
    blocked = render_msl(
        slice_row_sums, (x,), helion.Config(**_ONE_SIMDGROUP, metal_blocked_slices=True)
    )
    for lane in range(4):
        assert f"auto indices_1__lane{lane} = ((tid[0] * 4) + {lane});" in blocked
        assert (
            f"x[((mask_0 ? (indices_0 * 128) : 0) + (0 + indices_1__lane{lane}))]"
            in blocked
        ), blocked
    strided = render_msl(slice_row_sums, (x,), helion.Config(**_ONE_SIMDGROUP))
    assert "auto indices_1__lane1 = (tid[0] + 32);" in strided, strided
    assert "tid[0] * 4" not in strided


def test_a_ragged_slice_masks_its_last_blocks() -> None:
    """100 positions on 32 threads, 4 lanes each: positions 100 to 127, the
    last blocks' lanes, are masked."""
    blocked = render_msl(
        slice_row_sums,
        (torch.randn(8, 100),),
        helion.Config(**_ONE_SIMDGROUP, metal_blocked_slices=True),
    )
    for lane in range(4):
        assert f"auto indices_1__lane{lane} = ((tid[0] * 4) + {lane});" in blocked
        assert f"auto mask_1__lane{lane} = (indices_1__lane{lane} < 100);" in blocked, (
            blocked
        )


def test_a_decode_walks_blocked_lanes() -> None:
    """The head dim of a chunked one-token attention, 4 lanes per thread
    under a SIMD group per row: blocked lanes, and the key and value loads
    keep each lane's head position beside the masked key."""
    q = torch.randn(2, 4, 128)
    k, v = (torch.randn(2, 300, 128, dtype=torch.float16) for _ in range(2))
    msl = render_msl(
        chunk_attention,
        (q, k, v, 64),
        helion.Config(
            block_sizes=[8, 4],
            num_threads=[1, 4],
            num_warps=4,
            metal_blocked_slices=True,
        ),
    )
    assert "auto indices_4__lane3 = ((tid[0] * 4) + 3);" in msl, msl
    assert "(indices_0 * 128)) : 0) + (0 + indices_4__lane3))]" in msl, msl


def test_the_search_offers_the_key() -> None:
    spec = cpu_bind(slice_row_sums, (torch.randn(100, 128),)).config_spec
    field = spec._flat_fields()[METAL_BLOCKED_SLICES]
    assert isinstance(field, EnumFragment)
    assert field.choices == (False, True)
    assert METAL_BLOCKED_SLICES not in spec.default_config().config
    with pytest.raises(exc.InvalidConfig, match="must be a bool"):
        spec.normalize(helion.Config(**_ONE_SIMDGROUP, metal_blocked_slices=1))
    # With the reduction rolled, no lane walks: the key is dropped.
    rolled = helion.Config(**_ONE_SIMDGROUP, reduction_loops=[32])
    rolled.config[METAL_BLOCKED_SLICES] = True
    assert METAL_BLOCKED_SLICES not in spec.normalized_config(rolled).config
    kept = helion.Config(**_ONE_SIMDGROUP, metal_blocked_slices=True)
    assert spec.normalized_config(kept).config[METAL_BLOCKED_SLICES] is True
    # Without a reduction dim the key changes nothing: not drawn, and dropped.
    pair = (torch.randn(64), torch.randn(64))
    plain = cpu_bind(elementwise_add, pair).config_spec
    assert METAL_BLOCKED_SLICES not in plain._flat_fields()
    config = helion.Config(block_sizes=[64], metal_blocked_slices=True)
    assert METAL_BLOCKED_SLICES not in plain.normalized_config(config).config


@pytest.mark.parametrize("local", [True, False])
def test_a_vector_takes_a_free_name(local: bool) -> None:
    # A blocked slice's 4 lanes read consecutive elements of a coherent
    # buffer: one load4, named apart from the kernel's own v__vec0, a local
    # or a parameter.
    body = ast.parse(
        ("v__vec0 = 1.0\n" if local else "")
        + "".join(f"v__lane{j} = tl.load(o + (tid[0] * 4 + {j}))\n" for j in range(4))
    ).body
    params = ["o"] if local else ["o", "v__vec0"]
    stmts = vector_coherent_loads(body, {"o": "float"}, {}, params)
    out = ast.unparse(ast.fix_missing_locations(ast.Module(stmts, type_ignores=[])))
    assert "v__vec0_ = helion_phase.load4(o, tid[0] * 4 + 0)" in out, out
    assert "v__lane3 = helion_phase.lane4(v__vec0_, 3)" in out, out
