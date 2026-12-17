"""The rolled (``reduction_loops``) online-softmax pair and its seeds.

``torch.nn.functional.softmax(x[tile, :])`` lowers to one ``for roffset``
sweep per reduction with the cluster reduce emitted after the sweep.  With
``cute_cluster_warp_online`` the two DSM exchanges become one: under
``fast_math`` the CTA-level packed pair with sweep B's exponentials cached
for the write sweep (``cluster_online_pair`` run on the owner-wrapped rolled
body); otherwise the exact warp pair that keeps every exponential as
written.  The knob is honoured whatever ``cute_register_row`` says, and the
masked rolled-cluster seeds only set the knobs a kernel's sweep structure
can use.
"""

from __future__ import annotations

import pytest
import torch

from test.cute_population_contracts import _target

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteMaskedRolledClusterHeuristic,
)
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

PAIR = "_cute_grouped_reduce_cluster_online_pair("
WARP_PAIR = "_cute_grouped_reduce_cluster_warp_online_pair("
CLUSTER = "_cute_grouped_reduce_cluster("
BLOCK = "_cute_grouped_reduce_block("

pytestmark = pytest.mark.cpu_only


def _softmax(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = torch.nn.functional.softmax(x[tile_n, :], dim=1)
    return out


def _logsumexp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.shape[0]):
        values = x[row, :].float()
        maximum = values.amax(-1)
        denominator = torch.exp(values - maximum[:, None]).sum(-1)
        out[row] = denominator.log() + maximum
    return out


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        values = x[tile_n, :].float()
        scale = torch.rsqrt(torch.mean(values * values, dim=-1, keepdim=True) + 1e-6)
        out[tile_n, :] = (values * scale).to(x.dtype)
    return out


def _softmax_scale_rebound_ahead_of_sum(x: torch.Tensor) -> torch.Tensor:
    """``exp(x * c - max(x * c)) / sum`` whose row scalar ``c`` a loop negates
    between the max and the sum: the sum's terms are not the values the max
    reduced, so a warp's own maximum does not bound them."""
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        c = hl.full([tile_n], 1.0, dtype=x.dtype)
        maximum = (x[tile_n, :] * c[:, None]).float().amax(-1)
        for _step in hl.grid(3):
            c = c * -1.0
        values = (x[tile_n, :] * c[:, None]).float()
        denominator = torch.exp(values - maximum[:, None]).sum(-1)
        out[tile_n, :] = (
            torch.exp(values - maximum[:, None]) / denominator[:, None]
        ).to(x.dtype)
    return out


def _softmax_scale_rebound_behind_sum(x: torch.Tensor) -> torch.Tensor:
    """The same row scalar negated between the sum and the write sweep: the
    max and the sum read one value of it."""
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        c = hl.full([tile_n], 1.0, dtype=x.dtype)
        maximum = (x[tile_n, :] * c[:, None]).float().amax(-1)
        denominator = torch.exp(
            (x[tile_n, :] * c[:, None]).float() - maximum[:, None]
        ).sum(-1)
        for _step in hl.grid(3):
            c = c * -1.0
        out[tile_n, :] = (
            torch.exp((x[tile_n, :] * c[:, None]).float() - maximum[:, None])
            / denominator[:, None]
        ).to(x.dtype)
    return out


def _logsumexp_scale_rebound_ahead_of_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.shape[0]):
        c = hl.full([row], 1.0, dtype=x.dtype)
        maximum = (x[row, :] * c[:, None]).float().amax(-1)
        for _step in hl.grid(3):
            c = c * -1.0
        denominator = torch.exp(
            (x[row, :] * c[:, None]).float() - maximum[:, None]
        ).sum(-1)
        out[row] = denominator.log() + maximum
    return out


def _softmax_shifted_by_max_of_negated(x: torch.Tensor) -> torch.Tensor:
    """``exp(v - max(-v)) / sum``: the sum's minuend is not the value the max
    reduced."""
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        values = x[tile_n, :].float()
        maximum = (-values).amax(-1)
        denominator = torch.exp(values - maximum[:, None]).sum(-1)
        out[tile_n, :] = (
            torch.exp(values - maximum[:, None]) / denominator[:, None]
        ).to(x.dtype)
    return out


def _softmax_with_exponentials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A softmax that also stores its unnormalized ``exp(v - max(v))``."""
    n, _m = x.size()
    out = torch.empty_like(x)
    exponentials = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        values = x[tile_n, :].float()
        maximum = values.amax(-1)
        e = torch.exp(values - maximum[:, None])
        exponentials[tile_n, :] = e
        out[tile_n, :] = (e / e.sum(-1)[:, None]).to(x.dtype)
    return out, exponentials


softmax_exact = helion.kernel(backend="cute", static_shapes=True)(_softmax)
softmax_rebound_ahead = helion.kernel(backend="cute", static_shapes=True)(
    _softmax_scale_rebound_ahead_of_sum
)
softmax_rebound_behind = helion.kernel(backend="cute", static_shapes=True)(
    _softmax_scale_rebound_behind_sum
)
logsumexp_rebound_ahead = helion.kernel(backend="cute", static_shapes=True)(
    _logsumexp_scale_rebound_ahead_of_sum
)
softmax_fast_math = helion.kernel(backend="cute", static_shapes=True, fast_math=True)(
    _softmax
)
logsumexp_exact = helion.kernel(backend="cute", static_shapes=True)(_logsumexp)
rms_norm_exact = helion.kernel(backend="cute", static_shapes=True)(_rms_norm)

ROLLED = {
    "block_sizes": [1],
    "num_threads": [1, 128],
    "reduction_loops": [4096],
    "cute_vector_widths": [8, 1],
    "cute_lane_layouts": ["strided", "blocked"],
    "cute_reduction_reloads": ["register"],
    "cute_cluster_n": 4,
    "cute_cluster_warp_online": True,
    "cute_warp_fp32_redux": True,
}


def _render(kernel: object, **patch: object) -> str:
    x = torch.empty((4096, 32768), dtype=torch.float16)
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(kernel, (x,))
        return bound.to_code(helion.Config(**(ROLLED | patch)))


def _seed_values(kernel: object) -> dict[str, set[object]]:
    x = torch.empty((4096, 32768), dtype=torch.float16)
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(kernel, (x,))
        with bound.env:
            seeds = CuteMaskedRolledClusterHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
    assert seeds
    return {
        key: {seed.config.get(key) for seed in seeds}
        for key in (
            "cute_cluster_warp_online",
            "cute_register_row",
            "cute_scalar_epilogue",
            "cute_scalar_epilogue_keep_inputs",
            "cute_warp_fp32_redux",
        )
    }


@pytest.mark.parametrize("register_row", [False, True])
def test_fast_math_rolled_pair_caches_the_exponentials(register_row: bool) -> None:
    """One CTA-level packed exchange; sweep C reuses sweep B's exponentials
    (times the CTA rescale) instead of recomputing ``exp2`` in the global
    frame -- and the knob is reached with ``cute_register_row`` on, whose
    lowering declines the three-sweep softmax."""
    code = _render(softmax_fast_math, cute_register_row=register_row)
    assert code.count(PAIR) == 1
    assert code.count(BLOCK) == 1
    assert CLUSTER not in code
    assert WARP_PAIR not in code
    assert "_pair_exp_cache_0 = cute.make_rmem_tensor(64, cutlass.Float32)" in code
    assert "_pair_rescale_0" in code
    assert "cute.arch.alloc_smem(cutlass.Int64, 4)" in code
    # Sweep B's exp2 and the rescale only: the write sweep's recompute is gone.
    assert code.count("cute.math.exp2(") == 2
    assert "_pair_exp_cache_0[" in code.split("_pair_rescale_0 = ")[1]


@pytest.mark.parametrize("register_row", [False, True])
def test_exact_rolled_pair_keeps_every_exponential(register_row: bool) -> None:
    """Without fast_math the warp pair exchanges once but both sweeps keep
    their natural ``exp`` as written (sweep B in the warp's own frame), and
    the pair rescales in the same base.  The plain division form keeps the
    ``exp`` count structural (the exact hoist's redo copy of the write sweep
    would add a third)."""
    code = _render(
        softmax_exact, cute_register_row=register_row, cute_exact_div_form="plain"
    )
    assert code.count(WARP_PAIR) == 1
    assert code.count("_cute_grouped_reduce_warp(") == 1
    assert CLUSTER not in code
    assert PAIR not in code
    assert "_pair_exp_cache" not in code
    assert code.count("cute.math.exp(") == 2
    assert "cute.math.exp2(" not in code
    assert "scale=None, fastmath=False" in code
    assert "_rolled_pair_frame" in code


def test_scale_rebound_between_the_max_and_the_sum_keeps_two_exchanges() -> None:
    """A loop binds the row scalar of ``x * c`` again between the max and the
    sum.  Ahead of ``ast_rename`` the loop's binding has a name of its own,
    so both sweeps read ``c`` and their elements have the same text; they are
    not the same values, and the sum stays in the frame of the row maximum."""
    code = _render(softmax_rebound_ahead, cute_exact_div_form="plain")
    assert WARP_PAIR not in code
    assert PAIR not in code
    assert code.count(CLUSTER) == 2
    # Bound again behind the sum, both sweeps read one value: the pair forms.
    code = _render(softmax_rebound_behind, cute_exact_div_form="plain")
    assert code.count(WARP_PAIR) == 1
    assert CLUSTER not in code


@pytest.mark.parametrize(
    "function", [_softmax_shifted_by_max_of_negated, _softmax_with_exponentials]
)
def test_fast_math_rolled_pair_needs_the_frame_to_itself(function: object) -> None:
    """The cached pair takes the sum in the frame of each CTA's own maximum.
    A maximum of other values than the sum exponentiates does not bound
    them, and an exponential that is stored as well would be stored in that
    frame: both keep two exchanges."""
    kernel = helion.kernel(backend="cute", static_shapes=True, fast_math=True)(
        function  # pyrefly: ignore [bad-argument-type]
    )
    code = _render(kernel)
    assert PAIR not in code
    assert WARP_PAIR not in code
    assert code.count(CLUSTER) == 2


def test_register_row_declines_a_scale_rebound_between_the_max_and_the_sum() -> None:
    """The register-row lowering takes the same proof as the warp pair."""
    code = _render(logsumexp_exact, cute_register_row=True)
    assert "_register_row" in code
    assert code.count(WARP_PAIR) == 1
    code = _render(logsumexp_rebound_ahead, cute_register_row=True)
    assert "_register_row" not in code
    assert WARP_PAIR not in code
    assert code.count(CLUSTER) == 2


@pytest.mark.parametrize("kernel", [softmax_exact, softmax_fast_math])
def test_knob_off_keeps_the_two_exchange_form(kernel: object) -> None:
    code = _render(kernel, cute_cluster_warp_online=False)
    assert code.count(CLUSTER) == 2
    assert PAIR not in code
    assert WARP_PAIR not in code


@pytest.mark.parametrize("kernel", [rms_norm_exact, softmax_exact], ids=["sum", "max"])
def test_warp_fp32_redux_is_searched_alike_at_every_extent(kernel: object) -> None:
    """The masked rolled cluster seeds ``cute_warp_fp32_redux`` only on some
    extents.  Searching the knob only where a seed set it made the
    structural fingerprint depend on the extent, and ``autotune_multi``
    shares configs only across the shapes of one structural fingerprint (it
    raises ``InvalidAPIUsage`` otherwise)."""
    fingerprints = set()
    for width in (8192, 16384):
        x = torch.empty((64, width), dtype=torch.float16)
        with mock_cuda_unavailable(), _target(), forbid_native_compile():
            spec = cpu_bind(kernel, (x,)).config_spec
            fingerprints.add(spec.structural_fingerprint())
    assert len(fingerprints) == 1


def test_seeds_set_only_the_knobs_the_sweep_structure_admits() -> None:
    """Exact softmax: the pair would un-share the two sweeps' exponentials
    and the register row / scalar epilogue never act on a row-storing
    sweep, so no seed turns them on (the knobs are not searched).  Under
    fast_math the cached pair pays, so the seeds carry it.  A scalar-output
    pair (logsumexp) seeds all three; a kernel without the pair (RMS norm)
    seeds none of them.  ``cute_warp_fp32_redux`` is seeded where it takes a
    row's max natively (the softmaxes and the log-sum-exp on SM100), not on
    the RMS norm, whose sums it leaves alone."""
    exact = _seed_values(softmax_exact)
    assert exact["cute_cluster_warp_online"] == {False}
    assert True not in exact["cute_register_row"]
    assert exact["cute_scalar_epilogue"] == {False}
    assert True not in exact["cute_scalar_epilogue_keep_inputs"]
    assert True in exact["cute_warp_fp32_redux"]

    fast = _seed_values(softmax_fast_math)
    assert fast["cute_cluster_warp_online"] == {True}
    assert True not in fast["cute_register_row"]
    assert fast["cute_scalar_epilogue"] == {False}
    assert True in fast["cute_warp_fp32_redux"]

    lse = _seed_values(logsumexp_exact)
    assert lse["cute_cluster_warp_online"] == {True}
    assert True in lse["cute_register_row"]
    assert lse["cute_scalar_epilogue"] == {True}
    assert True in lse["cute_scalar_epilogue_keep_inputs"]
    assert True in lse["cute_warp_fp32_redux"]

    rms = _seed_values(rms_norm_exact)
    assert rms["cute_cluster_warp_online"] == {False}
    assert True not in rms["cute_register_row"]
    assert rms["cute_scalar_epilogue"] == {False}
    assert True not in rms["cute_warp_fp32_redux"]


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestCuteRolledClusterOnlinePairCuda(TestCase):
    def test_fast_math_cached_pair_matches_torch(self) -> None:
        """The cached single exchange, including a CTA whose whole slice is
        -inf (zero frame, zero rescale) and an all--inf row (NaN like
        torch)."""
        x = torch.randn(64, 32768, device=DEVICE, dtype=torch.float16)
        x[3, :8192] = float("-inf")
        x[5, :] = float("-inf")
        x[7, 8192:] = float("-inf")
        code, out = code_and_output(softmax_fast_math, (x,), **ROLLED)
        self.assertEqual(code.count(PAIR), 1)
        self.assertNotIn(CLUSTER, code)
        ref = torch.nn.functional.softmax(x, dim=1)
        # The outputs are about 2**-15: an absolute tolerance near them would
        # pass exponentials left in a CTA's own frame.
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-6, equal_nan=True)
        self.assertTrue(torch.isnan(out[5]).all())
        self.assertEqual(out[3, :8192].abs().max().item(), 0.0)

    def test_exact_warp_pair_matches_torch(self) -> None:
        x = torch.randn(64, 32768, device=DEVICE, dtype=torch.float16)
        x[3, :8192] = float("-inf")
        code, out = code_and_output(softmax_exact, (x,), **ROLLED)
        self.assertEqual(code.count(WARP_PAIR), 1)
        ref = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-6)

    def test_scale_rebound_between_the_max_and_the_sum_matches_torch(self) -> None:
        """``sum(exp(-x - max(x)))``: rows whose CTA slices lie far apart
        overflow in the frame of a warp's or CTA's own maximum of ``x``."""
        torch.manual_seed(0)
        x = torch.randn(8, 32768, device=DEVICE)
        for row, low_first in ((1, True), (2, False)):
            for segment in range(4):
                columns = slice(segment * 8192, (segment + 1) * 8192)
                if (segment % 2 == 0) == low_first:
                    x[row, columns] = -50 + 5 * torch.rand(8192, device=DEVICE)
                else:
                    x[row, columns] = 40 + 4 * torch.rand(8192, device=DEVICE)
        x = x.to(torch.float16)
        maximum = x.float().amax(1, keepdim=True)
        exponentials = torch.exp(-x.float() - maximum)
        total = exponentials.sum(1, keepdim=True)
        for kernel, config, expected in (
            (softmax_rebound_ahead, {}, (exponentials / total).to(x.dtype)),
            (
                logsumexp_rebound_ahead,
                {"cute_register_row": True},
                (total.log() + maximum)[:, 0],
            ),
        ):
            with self.subTest(kernel=kernel.name):
                code, out = code_and_output(kernel, (x,), **(ROLLED | config))
                self.assertNotIn(WARP_PAIR, code)
                self.assertNotIn("_register_row", code)
                torch.testing.assert_close(out, expected, rtol=2e-3, atol=1e-6)
