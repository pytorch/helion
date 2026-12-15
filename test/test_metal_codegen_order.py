"""Each render of a Metal bound kernel gives the code and MSL of its first
render, whatever was rendered before it (``BoundKernel._start_codegen``),
and the shape environment's restore forgets every result derived from what
it forgets (``_GuardedShapeEnv.restore_guard_state``)."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.codegen_order import chunk_sums
from helion._testing.codegen_order import tunable_scale
from helion._testing.metal import render_code_and_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

KERNEL = helion.kernel(chunk_sums, backend="metal", static_shapes=False)
CONFIG = helion.Config(block_sizes=[8, 16])


def test_render_after_others_matches_first() -> None:
    """At one column the first render guards ``S == 1`` part way through;
    renders after it, of the same specialization or after another one
    (a binding of 256 columns), give its code and MSL."""
    one = (torch.randn(8, 1), 16)
    first = render_code_and_msl(KERNEL, one, CONFIG)
    assert render_code_and_msl(KERNEL, one, CONFIG) == first
    render_code_and_msl(KERNEL, (torch.randn(8, 256), 16), CONFIG)
    render_code_and_msl(KERNEL, one, helion.Config(block_sizes=[4, 16]))
    assert render_code_and_msl(KERNEL, one, CONFIG) == first


def test_restore_keeps_the_symbolic_op_memo() -> None:
    """A restore between renders keeps the symbolic op memo's entries from
    before it: the tunable's float arithmetic keeps naming the symbol Helion
    recorded, so a config rendered again after another (whose tunable value
    differs) gets its first code."""
    kernel = helion.kernel(tunable_scale, backend="metal", static_shapes=False)
    bound = kernel.bind((torch.tensor([-3.5, 5.5]),))
    shape_env = bound.env.shape_env
    state = shape_env.guard_state()
    sources = []
    for selected in (0.5, 2, 0.5):
        shape_env.restore_guard_state(state)
        sources.append(
            bound.to_code(helion.Config(block_sizes=[16], selected=selected))
        )
    assert sources[0] == sources[2] != sources[1]


@helion.kernel(backend="metal", static_shapes=False)
def _two_inputs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The row sums of ``x`` and ``y``, whose column counts the binding
    leaves symbolic."""
    b, s = x.size()
    t = y.size(1)
    out = torch.empty([b], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b):
        acc = hl.zeros([tile_b], dtype=torch.float32)
        for tile_n in hl.tile(s):
            acc = acc + x[tile_b, tile_n].sum(-1)
        for tile_k in hl.tile(t):
            acc = acc + y[tile_b, tile_k].sum(-1)
        out[tile_b] = acc
    return out


def _expr(size: int | torch.SymInt) -> object:
    """``size`` as an expression, without the guard a comparison makes."""
    return size._sympy_() if isinstance(size, torch.SymInt) else size


def test_restore_forgets_derived_results() -> None:
    """Results derived from a forgotten guard are forgotten with it: a
    size's resolved expression (memoized on its SymNode under the version
    counters, which advance past every value) and a fake tensor op's cached
    output size."""
    bound = _two_inputs.bind((torch.randn(4, 1), torch.randn(4, 1)))
    fx, fy = bound.fake_args
    assert isinstance(fx, torch.Tensor) and isinstance(fy, torch.Tensor)
    with bound.env:
        s1, s2 = fx.size(1), fy.size(1)
        shape_env = bound.env.shape_env
        assert not shape_env.replacements
        state = shape_env.guard_state()
        assert bool(s1 == 1)
        assert s1._sympy_() == 1
        # Read as expressions: comparing a SymInt guards.
        assert _expr(torch.cat([fx, fx], 1).size(1)) == 2
        shape_env.restore_guard_state(state)
        assert bool(s2 == 1)
        assert s1._sympy_() != 1
        assert s2._sympy_() == 1
        assert _expr(torch.cat([fx, fx], 1).size(1)) == 2 * s1._sympy_()
