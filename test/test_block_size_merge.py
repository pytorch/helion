"""A block size (``hl.register_block_size``) is the value of its own block.
Two different ones have no merged value: a host loop over them, or a name
that the arms of a host branch bind to them, is a typed error.  A loop over
one block size, or over the same one twice, compiles."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton", "cute"])]


def _loop_over_two_block_sizes(x: torch.Tensor) -> torch.Tensor:
    def sizes() -> tuple[int, int]:
        return hl.register_block_size(8), hl.register_block_size(8)

    out = torch.empty_like(x)
    count = 7
    for _size in sizes():
        count = count + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + count
    return out


def _branch_binds_two_block_sizes(x: torch.Tensor, pick: int) -> torch.Tensor:
    small = hl.register_block_size(8)
    large = hl.register_block_size(8)
    if pick > 0:
        size = small
    else:
        size = large
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=size):
        out[tile] = x[tile] + 1
    return out


def _loop_over_one_block_size(x: torch.Tensor) -> torch.Tensor:
    def sizes() -> tuple[int]:
        return (hl.register_block_size(8),)

    out = torch.empty_like(x)
    count = 7
    for _size in sizes():
        count = count + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + count
    return out


def _loop_over_one_block_size_twice(x: torch.Tensor) -> torch.Tensor:
    size = hl.register_block_size(8)
    out = torch.empty_like(x)
    count = 7
    for _size in (size, size):
        count = count + 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + count
    return out


def _bind_and_interpret(fn: object, *args: object) -> torch.Tensor | None:
    """``fn`` bound and rendered on the CPU; under Triton, what its code
    computes in Triton's CPU interpreter."""
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(
                fn,  # pyrefly: ignore [bad-argument-type]
                static_shapes=True,
                autotune_effort="none",
            ),
            args,
        )
        code = bound.to_code(bound.config_spec.default_config())
    if bound.settings.backend != "triton":
        return None
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        result = interpret_triton_selection(
            code, args, Path(tmp) / "kernel.py", monkeypatch
        )
    assert isinstance(result, torch.Tensor)
    return result


@skipIfRefEagerMark("the reference mode types no kernel")
def test_two_block_sizes_have_no_merged_value() -> None:
    # Both were an InternalError: the merge built a block size without its
    # block id.
    x = torch.arange(8.0)
    for fn, args in (
        (_loop_over_two_block_sizes, (x,)),
        (_branch_binds_two_block_sizes, (x, 1)),
    ):
        with pytest.raises(
            helion.exc.TypeInferenceError,
            match=r"BlockSizeType\(\d+\) and BlockSizeType\(\d+\)\. A block size .* a loop over several of them",
        ):
            _bind_and_interpret(fn, *args)


@skipIfRefEagerMark("the reference mode types no kernel")
def test_a_loop_over_one_block_size_compiles() -> None:
    # One iteration for the one block size, two for the same one twice.
    x = torch.arange(8.0)
    for fn, expected in (
        (_loop_over_one_block_size, 8),
        (_loop_over_one_block_size_twice, 9),
    ):
        result = _bind_and_interpret(fn, x)
        if result is not None:
            torch.testing.assert_close(result, x + expected, rtol=0, atol=0)
