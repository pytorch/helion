"""Where the CuTe planner decides a branch whose test is a constant of the
config (``loop_nesting.constexpr_live_graph_ids``): at the branches the walk
from the roots reaches, as the lowering does where it emits them, and never
inside a side that is not taken.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.target_facts import TargetFacts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render(TargetFacts())]


def _nested_branch_rows(x: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    # The inner test is undefined at a block size of eight (37 % 0), where
    # the outer one leaves its branch out.
    rows, hidden = x.shape
    out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    block_size = hl.register_block_size(rows)
    for tile in hl.tile(rows, block_size=block_size):
        if block_size > 8:
            if 37 % (block_size - 8) == 5:
                shift = extra[tile, :] * 5.0
            else:
                shift = extra[tile, :] * 7.0
        else:
            shift = extra[tile, :] * 3.0
        out[tile, :] = x[tile, :] + shift
    return out


def test_a_test_inside_a_branch_not_taken_is_not_evaluated() -> None:
    kernel = helion.kernel(
        _nested_branch_rows, backend="cute", static_shapes=True, autotune_effort="none"
    )
    arguments = (torch.empty([4096, 64]), torch.empty([4096, 64]))
    bound = cpu_bind(kernel, arguments)
    spec = bound.config_spec

    def body(rows: int) -> str:
        config = spec.normalized_config(
            helion.Config.from_dict(
                spec.default_config().config | {"block_sizes": [rows]}
            )
        )
        return bound.to_code(config).split("def _helion_")[1].split("\ndef ")[0]

    # Eight rows take the outer ``else``: the planner used to evaluate the
    # inner test as well and raised "Modulo by zero".
    eight = body(8)
    assert "3.0" in eight and "5.0" not in eight and "7.0" not in eight
    # 37 % 8 == 5, and 37 % 24 is not.
    sixteen = body(16)
    assert "5.0" in sixteen and "3.0" not in sixteen and "7.0" not in sixteen
    thirty_two = body(32)
    assert "7.0" in thirty_two and "3.0" not in thirty_two and "5.0" not in thirty_two
