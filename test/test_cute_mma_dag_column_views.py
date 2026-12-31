"""Tensor-core programs whose outputs are columns of one matrix: the launch guard
tells views that share no byte from views that overlap
(``host_wrappers.mma_dag.columns_are_disjoint``)."""

from __future__ import annotations

import itertools
import random

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard
from helion.runtime.cute.host_wrappers.mma_dag import _byte_layout
from helion.runtime.cute.host_wrappers.mma_dag import columns_are_disjoint

pytestmark = pytest.mark.cpu_only


def _bytes(view: torch.Tensor) -> set[int]:
    """The offsets in its storage of all bytes of ``view``."""
    width = view.element_size()
    dims = zip(view.shape, view.stride(), strict=True)
    starts = itertools.product(*([stride * i for i in range(n)] for n, stride in dims))
    first = view.storage_offset()
    return {
        (first + sum(start)) * width + byte for start in starts for byte in range(width)
    }


def test_views_that_the_guard_lets_pass_share_no_byte() -> None:
    draw = random.Random(0)
    base = {
        dtype: torch.empty(2, 4, 24, dtype=dtype)
        for dtype in (torch.int8, torch.bfloat16, torch.float32)
    }

    def view() -> torch.Tensor:
        """A part of the matrix, some with two of its dims swapped or with a step."""
        part = base[draw.choice(list(base))]
        for dim, size in enumerate(part.shape):
            begin = draw.randrange(size)
            part = part.narrow(dim, begin, draw.randint(1, size - begin))
        if draw.random() < 0.3:
            part = part[..., :: draw.choice([2, 3])]
        return part.transpose(0, 2) if draw.random() < 0.3 else part

    passed = missed = 0
    for _ in range(4000):
        first, second = view(), view()
        offset = (
            second.storage_offset() * second.element_size()
            - first.storage_offset() * first.element_size()
        )
        apart = _bytes(first).isdisjoint(_bytes(second))
        proven = columns_are_disjoint(_byte_layout(first), _byte_layout(second), offset)
        assert apart or not proven, (first.shape, first.stride(), offset)
        passed += proven
        missed += apart and not proven
    # (The rest are rows apart, which the guard sees by their spans, or interleaved.)
    assert passed > 500, (passed, missed)


@pytest.mark.parametrize(
    "columns, apart",
    [
        ((slice(0, 8), slice(8, 24)), True),
        ((slice(8, 24), slice(0, 8)), True),
        ((slice(0, 9), slice(8, 24)), False),
        ((slice(0, 24), slice(0, 24)), False),
    ],
)
def test_columns_of_one_matrix(columns: tuple[slice, slice], apart: bool) -> None:
    matrix = torch.empty(3, 5, 24, dtype=torch.bfloat16)
    first, second = (matrix[..., part] for part in columns)
    offset = 2 * (second.storage_offset() - first.storage_offset())
    layouts = _byte_layout(first), _byte_layout(second)
    assert columns_are_disjoint(*layouts, offset) == apart


@helion.kernel(backend="cute", static_shapes=True)
def _halves(q: torch.Tensor, k: torch.Tensor, dk: torch.Tensor) -> None:
    """The scores of a tile are made once for both halves of the output."""
    _batch, tokens, heads, d = q.shape
    q0, dk0 = q[:, :, :, 0:128], dk[:, :, :, 0:128]
    q1, dk1 = q[:, :, :, 128:256], dk[:, :, :, 128:256]
    for bt, ht, n in hl.tile([q.size(0), heads, tokens], block_size=[1, 1, None]):
        b, h = bt.begin, ht.begin
        a0 = hl.zeros([128, n], dtype=torch.float32)
        a1 = hl.zeros([128, n], dtype=torch.float32)
        for m in hl.tile(tokens):
            s = hl.zeros([m, n], dtype=torch.float32)
            for i in hl.tile(d):
                s = hl.dot(q[b, m, h, i], k[b, n, h, i].T, acc=s)
            p = torch.sigmoid(s).to(torch.bfloat16)
            a0 = hl.dot(q0[b, m, h, :].T, p, acc=a0)
            a1 = hl.dot(q1[b, m, h, :].T, p, acc=a1)
        dk0[b, n, h, :] = a0.T
        dk1[b, n, h, :] = a1.T


#: ``mma.sync`` tiles, which every device has that the CuTe backend runs on.
_CONFIG = {"block_sizes": [32, 32, 32], "cute_mma_dag": "warp"}


def _plan(**plan: object) -> dict[str, object]:
    names = ["left", "right"]
    return {
        "tensor_idx": [0, 1],
        "tensor_names": names,
        "stored": [True, True],
        **plan,
    }


def test_the_guard_lets_columns_pass_that_are_laid_out_as_compiled() -> None:
    def halves(matrix: torch.Tensor, first: int) -> tuple[object, ...]:
        return matrix[..., first : first + 64], matrix[..., 64:128]

    matrix = torch.empty(4, 8, 128)
    layout = 4, (4, 8, 64), matrix.stride()
    layouts = dict.fromkeys(("left", "right"), layout)
    plan = _plan(column_layouts=layouts)
    MmaDagAliasGuard(plan, halves(matrix, 0)).check(halves(matrix, 0))
    # Columns that overlap; the same columns under a plan of another family.
    for bad, first in ((plan, 32), (_plan(), 0)):
        args = halves(matrix, first)
        with pytest.raises(BackendUnsupported, match="alias"):
            MmaDagAliasGuard(bad, args).check(args)
    # The kernel addresses by the strides that it was compiled for, so columns of a wider
    # matrix, or of other elements, would meet: row 1 of one is row 0 of the other.
    wide = torch.empty(4, 8, 256)
    for args in (
        (wide[..., :64], wide[..., 128:192]),
        halves(torch.empty(4, 8, 128, dtype=torch.float64), 0),
    ):
        with pytest.raises(BackendUnsupported, match="alias"):
            MmaDagAliasGuard(plan, args).check(args)
    # It also writes all columns that it was compiled for, where the launch has fewer.
    args = matrix[..., :32], matrix[..., 32:96]
    with pytest.raises(BackendUnsupported, match="alias"):
        MmaDagAliasGuard(plan, args).check(args)


def test_a_program_names_the_layouts_that_its_addresses_hold() -> None:
    q = torch.empty(1, 64, 2, 256, dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(_halves, (q, q.clone(), torch.empty(q.shape)))
        code = bound.to_code(helion.Config.from_dict(_CONFIG))
    (alias,) = (plan for plan in wrapper_plans(code) if "column_layouts" in plan)
    stored = [
        name
        for name, store in zip(alias["tensor_names"], alias["stored"], strict=True)
        if store
    ]
    assert len(stored) == 2
    for name in stored:
        strides = torch.empty(q.shape).stride()
        assert alias["column_layouts"][name] == (4, (1, 64, 2, 128), strides)


@skipIfNotCUDA()
@pytest.mark.cuda
def test_a_program_writes_two_halves_of_one_output() -> None:
    gen = torch.Generator(DEVICE).manual_seed(0)
    shape, bf16 = (1, 256, 2, 256), torch.bfloat16
    q, k = (torch.randn(shape, generator=gen, device=DEVICE) / 8 for _ in range(2))
    out = torch.full(shape, -7.0, device=DEVICE)
    args = q.to(bf16), k.to(bf16), out
    _halves.bind(args).compile_config(helion.Config.from_dict(_CONFIG))(*args)
    q, k = (x.float().transpose(1, 2) for x in args[:2])
    p = torch.sigmoid(q @ k.mT).to(bf16).float()
    torch.testing.assert_close(out.transpose(1, 2), p.mT @ q, rtol=2e-3, atol=2e-3)
