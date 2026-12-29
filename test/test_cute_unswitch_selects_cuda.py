"""GPU test: ``cute_unswitch_selects`` stores what the one loop stores
(``test_cute_unswitch_selects.py`` pins the generated copies on CPU): a row
loop that joins two computations by the row's half, with scalar lanes and
with packets, at a row length that leaves a partial last chunk."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.select_loop_kernels import ROW_CONFIG
from helion._testing.select_loop_kernels import gated_halves_reference
from helion._testing.select_loop_kernels import gated_halves_row_sums


@pytest.mark.parametrize(
    "lanes",
    [
        {},
        {"cute_vector_widths": [1, 1, 1]},
        {"cute_vector_widths": [8, 1, 1], "cute_lane_layouts": ["strided"] * 3},
    ],
    ids=["eight lanes", "one lane", "packets"],
)
def test_rows_of_both_halves_match_the_one_loop_and_eager(
    lanes: dict[str, object],
) -> None:
    x = torch.randn(3, 8, 4000, device=DEVICE, dtype=torch.bfloat16)
    g = torch.randn(3, 4, 4000, device=DEVICE, dtype=torch.bfloat16)
    expected, expected_sums = gated_halves_reference(x, g)
    results = []
    for knob in (False, True):
        kernel = helion.kernel(
            gated_halves_row_sums.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**{**ROW_CONFIG, **lanes}, cute_unswitch_selects=knob),
        )
        code = kernel.bind((x, g)).to_code()
        assert ("if v_1:" in code) is knob
        out, sums = kernel(x, g)
        results.append((out, sums))
        # (the sigmoid is the backend's fp32 form: a bf16 value may round
        # the other way)
        torch.testing.assert_close(
            out.to(torch.float32), expected.to(torch.float32), rtol=2e-2, atol=1e-3
        )
        torch.testing.assert_close(sums, expected_sums, rtol=1e-3, atol=1e-2)
    (plain, plain_sums), (switched, switched_sums) = results
    # Each copy runs the statements the one loop ran for its side.
    assert torch.equal(plain.view(torch.int16), switched.view(torch.int16))
    assert torch.equal(plain_sums, switched_sums)
