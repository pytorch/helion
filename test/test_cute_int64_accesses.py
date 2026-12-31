"""A 64-bit integer is loaded and stored by one access on the CuTe backend where its
address is known for a multiple of 8, and by two otherwise.

The CuTe DSL's ``Pointer.load`` and ``Pointer.store`` state no alignment, and LLVM
takes 4 bytes for an ``i64``: each access was split into two.  The compile that every
launch goes through states it (``_standalone_align_int64``).  The accesses with a cache
policy, which name their width themselves, ask the same (``l2_policy.in_two_words``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

pytest.importorskip("cutlass")

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_offline import compile_offline
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True)
def _scattered_sums(
    x: torch.Tensor, y: torch.Tensor, places: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        out[places[i]] = x[i] + y[i]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _listed_rows(
    like: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for r, i in hl.tile([rows.size(0), like.size(0)], block_size=[1, None]):
        out[r, i] = hl.stacktensor_like(like, rows[r])[i]
    return out


def _from_byte(offset: int, n: int) -> torch.Tensor:
    """``n`` int64 zeros that start ``offset`` bytes behind a 64-byte boundary."""
    storage = torch.zeros(8 * n + 128, dtype=torch.uint8)
    start = -storage.data_ptr() % 64 + offset
    return torch.frombuffer(storage.numpy(), dtype=torch.int64, count=n, offset=start)


def _accesses(
    kernel: Any, args: tuple[torch.Tensor, ...], config: dict[str, object], path: Path
) -> dict[str, int]:
    """The global accesses of the compiled program: ``ld64`` and so on."""
    bound = cpu_bind(kernel, args)
    values = {**bound.config_spec.default_config().config, **config}
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**values)))
    ptx = compile_offline(bound, args, code, path).ptx
    return {
        f"{kind}{bits}": len(re.findall(rf"\b{kind}\.global\S*\.b{bits}\b", ptx))
        for kind in ("ld", "st")
        for bits in (32, 64)
    }


@pytest.mark.parametrize("policies", [False, True])
@pytest.mark.parametrize("offsets", [(0, 0, 0), (8, 4, 8), (4, 8, 4)])
def test_an_int64_is_one_access_where_its_address_allows(
    offsets: tuple[int, int, int], policies: bool, tmp_path: Path
) -> None:
    n = 256
    x, y, out = (_from_byte(offset, n) for offset in offsets)
    config: dict[str, object] = {
        "block_sizes": [128],
        "num_threads": [128],
        "cute_vector_widths": [1],
    }
    if policies:
        # (``x`` and ``y`` through one helper each, and the helper of the stores.)
        config["load_eviction_policies"] = ["streaming", "l2_last", ""]
        config["cute_scalar_load_hints"] = True
        config["cute_scalar_store_policy"] = "streaming"
    args = (x, y, torch.arange(n, dtype=torch.int32), out)
    split_loads = sum(offset == 4 for offset in offsets[:2])
    split_stores = int(offsets[2] == 4)
    # (The place is a load of 4 bytes.)
    assert _accesses(_scattered_sums, args, config, tmp_path) == {
        "ld64": 2 - split_loads,
        "ld32": 1 + 2 * split_loads,
        "st64": 1 - split_stores,
        "st32": 2 * split_stores,
    }


def test_a_row_of_a_stack_tensor_is_one_access(tmp_path: Path) -> None:
    # The DSL tells LLVM that an address that the kernel reads is a multiple of the
    # element's size, so the row was one access before the entry of the table was.
    n = 128
    rows = torch.zeros(4, n, dtype=torch.int64)
    table = torch.tensor([row.data_ptr() for row in rows], dtype=torch.uint64)
    args = (_from_byte(0, n), table, _from_byte(0, 4 * n).view(4, n))
    config: dict[str, object] = {
        "block_sizes": [n],
        "num_threads": [n],
        "cute_vector_widths": [1],
    }
    assert _accesses(_listed_rows, args, config, tmp_path) == {
        "ld64": 2,
        "ld32": 0,
        "st64": 1,
        "st32": 0,
    }
