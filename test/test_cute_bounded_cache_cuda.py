from __future__ import annotations

import pytest
import torch

from helion._testing import import_example
from helion._testing.cute_bounded_cache import CacheCase
from helion._testing.cute_bounded_cache import run_guarded_cache_case

CASES = (
    CacheCase("original0", (256, 256), torch.bfloat16, False, 256, 64, 2),
    CacheCase("original1", (1024, 1024), torch.bfloat16, False, 1024, 128, 4),
    CacheCase("original2", (4096, 4096), torch.bfloat16, False, 4096, 128, 8),
    CacheCase("fp16-dynamic-tail", (17, 513), torch.float16, False, 4096, 128, 8),
    CacheCase("fp16-static-tail", (17, 513), torch.float16, True, 4096, 128, 8),
    CacheCase("bf16-static-tail", (17, 513), torch.bfloat16, True, 4096, 128, 8),
    CacheCase("fp32-dynamic-tail", (17, 513), torch.float32, False, 4096, 128, 4),
    CacheCase("fp32-static-tail", (17, 513), torch.float32, True, 4096, 128, 4),
    CacheCase("rows2", (17, 509), torch.float16, False, 1024, 64, 8, rows=2),
    CacheCase("rows4", (17, 513), torch.bfloat16, False, 1024, 32, 8, rows=4),
    CacheCase(
        "transpose", (17, 255), torch.float16, False, 512, 32, 4, layout="transpose"
    ),
    CacheCase(
        "column-slice", (17, 513), torch.bfloat16, False, 1024, 64, 8, layout="slice"
    ),
    CacheCase(
        "unaligned", (17, 513), torch.float32, False, 4096, 128, 4, layout="unaligned"
    ),
    CacheCase(
        "padded", (17, 1007), torch.bfloat16, False, 1024, 64, 8, layout="padded"
    ),
    CacheCase(
        "odd-stride", (17, 513), torch.bfloat16, False, 1024, 64, 8, layout="odd"
    ),
    CacheCase(
        "bf16-nonfinite",
        (17, 513),
        torch.bfloat16,
        False,
        4096,
        128,
        8,
        pattern="nonfinite",
    ),
    CacheCase(
        "fp32-nonfinite",
        (17, 513),
        torch.float32,
        False,
        4096,
        128,
        4,
        pattern="nonfinite",
    ),
    CacheCase("zero-columns", (5, 0), torch.bfloat16, False, 4096, 128, 8, fast=False),
    CacheCase("oversized", (5, 4097), torch.bfloat16, False, 4096, 128, 8, fast=False),
    CacheCase(
        "first-tile-negative-infinity",
        (5, 8192),
        torch.float32,
        False,
        4096,
        128,
        4,
        pattern="first-inf",
        fast=False,
    ),
    CacheCase(
        "later-tile-negative-infinity",
        (5, 8192),
        torch.float32,
        False,
        4096,
        128,
        4,
        pattern="later-inf",
        fast=False,
    ),
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_guarded_cache_exact_outputs_holes_and_mutated_graphs(case: CacheCase):
    run_guarded_cache_case(case, import_example("aot_example").row_softmax)
