"""A float tunable beside a float64 tensor under Triton.

``KNOWN_GAPS.md``, ``triton-float-tunable-read-as-fp32-beside-fp64``: the
generated code converts the tunable with ``tl.cast(e, tl.float64)``, and
Triton's ``tl.cast`` types a Python float within float32's normal range, as
the test's 0.1 is, as float32 before it converts, so the operation computes
with float32's number.  A fill of the same kernel holds the double.  The test
holds the values the kernel has today, in Triton's CPU interpreter: whoever
writes the constant in the tensor's dtype changes it, and removes the entry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("interprets generated source"),
]


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scaled_and_filled(x: torch.Tensor) -> torch.Tensor:
    e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] * e
        out[1, tile] = torch.full_like(x[tile], e)
    return out


def test_a_float_tunable_times_a_float64_tensor_is_float32s_number(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(16, dtype=torch.float64) * 0.37 - 3.0
    bound = _scaled_and_filled._bind_isolated((x,))
    config = helion.Config(**{**dict(bound.config_spec.default_config()), "e": 0.1})
    code = bound.to_code(config)
    assert "    v_0 = tl.cast(e, tl.float64)\n" in code, code
    got = interpret_triton_selection(code, (x,), tmp_path / "scaled.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    as_float32 = float(torch.tensor(0.1, dtype=torch.float32))
    assert as_float32 != 0.1
    # The product is with 0.10000000149011612 (the gap), where eager
    # multiplies by the double; the fill of the same constant is the double.
    assert torch.equal(got[0], x * as_float32), got[0]
    assert int((got[0] != x * 0.1).sum()) == x.numel(), got[0]
    assert torch.equal(got[1], torch.full_like(x, 0.1)), got[1]
