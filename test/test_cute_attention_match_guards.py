"""What the fused flash attention forward has to hold of a kernel beyond its
online-softmax chain (``helion._compiler.cute.analysis.attention_match``,
``cute_flash._flash_graph_output_plan_from_graphs``):

- the fused bodies cover every batch head and query row of the operand
  tensors, so the kernel's root has to iterate them whole;
- they convert the fp32 probabilities to the V operand's dtype once, so the
  kernel's P operand is its probabilities under at most that one conversion;
- they compute the softmax and store the output, so the kernel has no other
  effect (an atomic, a device print) and no condition on its statements;
- they compute the online softmax's own sums and differences, so the
  kernel's carry no ``alpha`` weight.

The kernel is ``examples/attention.py``'s forward with its PV step, its
loop extents, a statement in each loop body and the three sums of its
online-softmax step as arguments, bound on the CPU; nothing here compiles
CuTe.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import flash_env
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

pytest.importorskip("cutlass")


@helion.kernel(backend="cute", static_shapes=True)
def _attention(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    pv: Callable[..., torch.Tensor],
    rows: int,
    kv_rows: int,
    kv_effect: Callable[..., None],
    root_effect: Callable[..., None],
    centre: Callable[..., torch.Tensor],
    drift: Callable[..., torch.Tensor],
    row_sum: Callable[..., torch.Tensor],
    visible: Callable[..., torch.Tensor],
    total: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Causal attention over the first ``rows`` query rows and ``kv_rows``
    keys of ``[B*H, S, D]`` views; ``pv(acc, p, v)`` is the PV step,
    ``kv_effect(tile_n)`` and ``root_effect(tile_m)`` statements of the KV
    body and of the root, ``centre(qk, m)``, ``drift(m_old, m_new)``
    and ``row_sum(l, l_ij)`` the differences and the sum of the
    online-softmax step (``torch.sub``, ``torch.sub``, ``torch.add``),
    ``visible(q_idx, kv_idx)`` the causal predicate (``torch.ge``) and
    ``total(p)`` a row's sum of probabilities."""
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, k_in.size(-2), head_dim])
    k_view = k_in.reshape([-1, k_in.size(-2), head_dim])
    out = torch.zeros_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), rows]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(kv_rows):
            k = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q * qk_scale, k.transpose(1, 2), torch.float32)
            qk = torch.where(
                visible(tile_m.index[None, :, None], tile_n.index[None, None, :]),
                qk,
                float("-inf"),
            )
            kv_effect(tile_n)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(centre(qk, m_ij[:, :, None]))
            alpha = torch.exp2(drift(m_i, m_ij))
            l_i = row_sum(l_i * alpha, total(p))
            v = v_view[tile_b, tile_n, :]
            acc = pv(acc * alpha[:, :, None], p, v)
            m_i = m_ij
        root_effect(tile_m)
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


def _pv_converted_once(
    acc: torch.Tensor, p: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    return torch.baddbmm(acc, p.to(v.dtype), v)


def _pv_through_bool(
    acc: torch.Tensor, p: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Every positive probability becomes 1."""
    return torch.baddbmm(acc, p.to(torch.bool).to(v.dtype), v)


def _pv_through_fp16(
    acc: torch.Tensor, p: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """A detour through another dtype rounds the probabilities twice."""
    return torch.baddbmm(acc, p.to(torch.float16).to(v.dtype), v)


def _no_effect(tile: hl.Tile) -> None:
    return None


def _sub_twice(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a - 2 * b``."""
    return torch.sub(a, b, alpha=2)


def _add_twice(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a + 2 * b``."""
    return torch.add(a, b, alpha=2)


def _row_total(p: torch.Tensor) -> torch.Tensor:
    return torch.sum(p, -1)


def _row_total_of_truncated(p: torch.Tensor) -> torch.Tensor:
    """Every probability below 1 counts as 0."""
    return torch.sum(p, -1, dtype=torch.int32)


def _row_total_in_its_dtype(p: torch.Tensor) -> torch.Tensor:
    """The plain sum, with the probabilities' own dtype named."""
    return torch.sum(p, -1, dtype=torch.float32)


def _visible_to_half(q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
    """``q_idx - 2 * kv_idx >= 0``: a row sees the keys up to half its
    index."""
    return torch.sub(q_idx, kv_idx, alpha=2) >= 0


def _print_tile(tile: hl.Tile) -> None:
    hl.device_print("tile", tile.begin)


@helion.kernel(backend="cute", static_shapes=True)
def _attention_of_the_first_batch_head(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
) -> torch.Tensor:
    """The same attention under a condition: batch head 0 alone is
    computed and stored."""
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, q_in.size(-2), head_dim])
    v_view = v_in.reshape([-1, k_in.size(-2), head_dim])
    k_view = k_in.reshape([-1, k_in.size(-2), head_dim])
    out = torch.zeros_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), q_view.size(1)]):
        if tile_b.begin == 0:
            m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
            l_i = torch.full_like(m_i, 1.0)
            acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
            q = q_view[tile_b, tile_m, :]
            for tile_n in hl.tile(v_view.size(1)):
                k = k_view[tile_b, tile_n, :]
                qk = torch.bmm(q * qk_scale, k.transpose(1, 2), torch.float32)
                m_ij = torch.maximum(m_i, torch.amax(qk, -1))
                p = torch.exp2(qk - m_ij[:, :, None])
                alpha = torch.exp2(m_i - m_ij)
                l_i = l_i * alpha + torch.sum(p, -1)
                v = v_view[tile_b, tile_n, :]
                acc = torch.baddbmm(acc * alpha[:, :, None], p.to(v.dtype), v)
                m_i = m_ij
            out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


_CONFIG = helion.Config(block_sizes=[1, 128, 128])


def _bound_is_fused(bound: object) -> bool:
    """Whether a CPU bind opened the flash search surface and the fused
    body's block sizes render that body (a declined kernel renders the
    generic lowering under them, or has none for these tiles)."""
    searched = bound.config_spec.cute_flash_search_enabled  # type: ignore[attr-defined]
    try:
        code = bound.to_code(_CONFIG)  # type: ignore[attr-defined]
    except exc.BackendUnsupported as error:
        # The generic lowering's refusal of these tiles, not a flash body
        # that was selected and then failed.
        assert not searched and "flash" not in str(error).lower()
        return False
    assert ("'kind': 'helion_flash'" in code) is searched
    return searched


def _fused(
    pv: Callable[..., torch.Tensor] = _pv_converted_once,
    *,
    rows: int = 256,
    rows_constant: bool = True,
    kv_rows: int = 256,
    kv_effect: Callable[..., None] = _no_effect,
    root_effect: Callable[..., None] = _no_effect,
    centre: Callable[..., torch.Tensor] = torch.sub,
    drift: Callable[..., torch.Tensor] = torch.sub,
    row_sum: Callable[..., torch.Tensor] = torch.add,
    visible: Callable[..., torch.Tensor] = torch.ge,
    total: Callable[..., torch.Tensor] = _row_total,
) -> bool:
    """``_bound_is_fused`` of ``_attention``; the extents are compile-time
    constants unless ``rows_constant`` says that ``rows`` is passed as a
    plain kernel scalar."""
    q, k, v = (torch.randn(1, 2, 256, 64, dtype=torch.bfloat16) for _ in range(3))
    _attention.reset()
    with flash_env(), cpu_codegen():
        bound = _attention.bind(
            (
                *(q, k, v, pv),
                *(hl.constexpr(rows) if rows_constant else rows, hl.constexpr(kv_rows)),
                *(kv_effect, root_effect),
                *(centre, drift, row_sum),
                *(visible, total),
            )
        )
        return _bound_is_fused(bound)


def test_the_whole_kernel_is_fused() -> None:
    assert _fused()


@pytest.mark.parametrize(
    ("rows", "kv_rows"),
    [(128, 128), (128, 256), (256, 128)],
    ids=["first-half-of-both", "first-half-of-the-queries", "first-half-of-the-keys"],
)
def test_a_root_over_part_of_the_operands_is_not_fused(rows: int, kv_rows: int) -> None:
    """The operands hold 256 rows; the fused body would attend all of them
    and store every output row, whatever the kernel's loops iterate."""
    assert not _fused(rows=rows, kv_rows=kv_rows)


@pytest.mark.parametrize(
    "pv", [_pv_through_bool, _pv_through_fp16], ids=["bool", "fp16-then-bf16"]
)
def test_probabilities_converted_twice_are_not_fused(
    pv: Callable[..., torch.Tensor],
) -> None:
    assert not _fused(pv)


@pytest.mark.parametrize("where", ["kv_effect", "root_effect"])
def test_a_kernel_with_an_effect_of_its_own_is_not_fused(where: str) -> None:
    """A device print in the KV body or in the root: the fused body would
    drop it."""
    assert not _fused(**{where: _print_tile})  # type: ignore[arg-type]


def test_a_root_extent_that_is_a_runtime_scalar_is_not_fused() -> None:
    """A root over ``rows`` rows where ``rows`` is a kernel scalar: nothing
    says it is the operands' 256 (it is, at this bind), so the fused body,
    which would store all of them, is not taken."""
    assert not _fused(rows=256, rows_constant=False)


@pytest.mark.parametrize(
    "weighted",
    [{"centre": _sub_twice}, {"drift": _sub_twice}, {"row_sum": _add_twice}],
    ids=["qk-minus-2m", "m-minus-2m", "l-plus-2l"],
)
def test_a_sum_with_an_alpha_weight_is_not_fused(weighted: dict) -> None:
    """``torch.sub(qk, m, alpha=2)`` is ``qk - 2 * m``: no step of the
    online softmax the fused bodies compute.  The chain matcher compared
    the operands of its sums and not their ``alpha``."""
    assert not _fused(**weighted)


def test_an_alpha_weight_in_the_mask_is_not_the_causal_mask() -> None:
    """``torch.sub(q_idx, kv_idx, alpha=2) >= 0`` shows a row the keys up
    to half its index.  The index arithmetic of the mask matcher read the
    difference without its ``alpha`` and took the causal plan, which shows
    the keys up to the row's own index."""
    assert not _fused(visible=_visible_to_half)


def test_a_row_sum_with_a_dtype_of_its_own_is_not_fused() -> None:
    """``torch.sum(p, -1, dtype=torch.int32)`` truncates each probability
    before it adds them; the fused bodies add the fp32 probabilities.  A
    sum that names the probabilities' own dtype is the plain sum."""
    assert not _fused(total=_row_total_of_truncated)
    assert _fused(total=_row_total_in_its_dtype)


def test_a_kernel_under_a_condition_is_not_fused() -> None:
    """The fused body would compute and store every batch head, whatever
    the condition says."""
    q, k, v = (torch.randn(1, 2, 256, 64, dtype=torch.bfloat16) for _ in range(3))
    _attention_of_the_first_batch_head.reset()
    with flash_env(), cpu_codegen():
        assert not _bound_is_fused(_attention_of_the_first_batch_head.bind((q, k, v)))
