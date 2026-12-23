from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from helion.autotuner import accuracy

pytestmark = pytest.mark.cpu_only


def test_strided_comparison_keeps_flat_chunk_boundaries() -> None:
    # A chunk can cross both x and y boundaries. Leave a short final chunk.
    expected = torch.arange(105.0).reshape(3, 5, 7).transpose(0, 1)
    actual = torch.empty(5, 3, 11)[:, :, 1:8].copy_(expected)
    flat = expected.reshape(-1)
    compared = 0

    def check(a: torch.Tensor, b: torch.Tensor, *, atol: float, rtol: float) -> None:
        nonlocal compared
        target = flat[compared : compared + 13]
        for chunk, source in ((a, actual), (b, expected)):
            assert torch.equal(chunk, target)
            storage = chunk.untyped_storage()
            # A slice of the input is free. A copy must fit in one chunk.
            if storage.data_ptr() != source.untyped_storage().data_ptr():
                assert storage.nbytes() <= 13 * chunk.element_size()
        compared += target.numel()

    with patch.object(accuracy, "_assert_close_equal_nan", check):
        accuracy._chunked_assert_close(actual, expected, 0, 0, chunk_size=13)
    assert compared == flat.numel()


def test_chunked_comparison_checks_broadcast_tail() -> None:
    expected = torch.arange(17, dtype=torch.int32).expand(9, -1)
    actual = expected.contiguous()
    accuracy._chunked_assert_close(actual, expected, 0, 0, chunk_size=31)
    actual[-1, -1] += 1
    with pytest.raises(AssertionError, match="Mismatched elements"):
        accuracy._chunked_assert_close(actual, expected, 0, 0, chunk_size=31)


def test_flattenable_strides_keep_their_storage() -> None:
    x = torch.arange(170).reshape(5, 34)[:, ::2]
    # A singleton's stride does not affect whether the other axes collapse.
    for t in (x, x.unsqueeze(1), x[0, 0].expand_as(x)):
        flat = t.view(-1)
        for i, chunk in enumerate(accuracy._flat_chunks(t, 31)):
            assert chunk.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            assert torch.equal(chunk, flat[i * 31 : (i + 1) * 31])


def test_chunked_comparison_preserves_dtype_in_autocast() -> None:
    # Concatenating partial slices under bf16 autocast can reject fp16.
    x = torch.arange(63, dtype=torch.float16).reshape(7, 9).T
    with torch.autocast("cpu", dtype=torch.bfloat16):
        accuracy._chunked_assert_close(x.contiguous(), x, 0, 0, chunk_size=11)


def test_strided_fp8_checks_report_the_original_mismatch() -> None:
    expected = torch.ones(1, 11).to(torch.float8_e8m0fnu).expand(7, -1)
    actual = expected.contiguous()
    accuracy._assert_close_fp8_ulp(actual, expected, 0, 0, chunk_size=13)
    actual.view(torch.uint8)[-1, -1] = 255  # NaN
    with pytest.raises(AssertionError, match=r"index \(6, 10\)"):
        accuracy._assert_close_fp8_ulp(actual, expected, 0, 0, chunk_size=13)
    with pytest.raises(AssertionError, match="inf or NaN"):
        accuracy._assert_non_finite_bytes_match(actual, expected, chunk_size=13)


def test_strided_complex_nan_parts_keep_flat_indices() -> None:
    expected = torch.full((7, 5), complex(float("nan"), 1)).T.conj()
    actual = expected.contiguous()
    accuracy._assert_complex_nan_parts_close(actual, expected, 0, 0, chunk_size=8)
    actual[-1, -1] = complex(float("nan"), 2)
    with pytest.raises(AssertionError, match="flat index 34"):
        accuracy._assert_complex_nan_parts_close(actual, expected, 0, 0, chunk_size=8)
