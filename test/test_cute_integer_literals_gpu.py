"""Native generic comparisons narrow scalar constants before taking predicates."""

from __future__ import annotations

import torch

import helion
from helion._testing.cute_flash import compile_and_source
from helion._testing.cute_integer_literals import integer_literal_comparisons
from helion._testing.cute_integer_literals import integer_literal_inputs
from helion._testing.cute_integer_literals import integer_literal_reference
from helion._testing.cute_integer_literals import unsigned_literal_equalities
from helion._testing.cute_integer_literals import unsigned_literal_reference


def test_integer_literal_comparisons_match_eager() -> None:
    values = integer_literal_inputs(torch.device("cuda"))
    bound = integer_literal_comparisons.bind((values,))
    compiled, _ = compile_and_source(bound, helion.Config(block_sizes=[32]))
    for offset in (0, 1):
        current = values + offset
        torch.testing.assert_close(
            compiled(current), integer_literal_reference(current)
        )


def test_unsigned_literal_equalities_match_eager() -> None:
    # The compared literals lie outside uint32, or outside the uint16 the
    # kernel converts to, and wrap onto one of the values; the products wrap
    # onto one.  Eager has no uint32 product on CUDA: the reference is the
    # host's.
    host = torch.tensor(
        [0, 1, 5, 43691, 2**16 - 1, 2**16, 2**32 - 2, 2**32 - 1] * 6,
        dtype=torch.uint32,
    )
    values = host.to("cuda")
    bound = unsigned_literal_equalities.bind((values,))
    compiled, _ = compile_and_source(bound, helion.Config(block_sizes=[32]))
    expected = unsigned_literal_reference(host)
    assert expected.any(dim=1).all() and not expected.all(dim=1).any()
    torch.testing.assert_close(compiled(values).cpu(), expected)
