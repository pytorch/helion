"""The host code's per-call check of the packed KV views of the BF16-KV attention plan's q4_gs32_zpf16 and NVFP4
modes (``checked_q4_kv_views``, ``checked_nvfp4_kv_views``).

The plan proves, at bind time, a source whose host code takes views of each packed KV storage, and its launch takes
only the codes views:

- q4_gs32_zpf16 (``uint8 [LK, C, Hkv, 80]``: 64 code bytes per token-head, then 4 fp16 (scale, offset) pairs): codes,
  scales and offsets views; the launch reads each row's pairs 64 bytes past its codes;
- NVFP4 (``uint8 [LK, C, Hkv, 72]``: 64 bytes of E2M1 codes per token-head, then 8 E4M3 scales): codes and
  float8_e4m3fn scales views; the launch reads each row's scales 64 bytes past its codes.

A binding keys the views' sizes and strides, not their storage offsets, and a source may compute a view from a storage
property it read at trace time (KNOWN_GAPS.md, ``tensor-storage-property-taken-at-trace-time``), so the plan's
generated host code calls ``checked_q4_kv_views`` on the six views (``checked_nvfp4_kv_views`` on the four) it
computed before every launch.

The views past the codes are deliberately not launch operands: a caller that lowers the Helion call into a graph
(ExecuTorch's CUDA backend) computes every launch operand in that graph, where the source's float16 view of a uint8
slice (float8_e4m3fn for NVFP4) is an ``aten.view.dtype`` that AOTInductor can only emit as a fallback kernel
ExecuTorch's shims lack.  Such a caller traces the host code on fake tensors, whose layouts and storage offsets are the ones its compiled graph gives
the launch: the check compares those (it cannot read addresses, align or stage them), and the views are then dead in
the graph.
"""

from __future__ import annotations

import logging

import torch
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.multiprocessing.reductions import StorageWeakRef

from ... import exc
from ..._compiler.cute.bf16_kv_attention_config import NVFP4_ROW_BYTES
from ..._compiler.cute.bf16_kv_attention_config import NVFP4_SCALES_BYTES
from ..._compiler.cute.bf16_kv_attention_config import Q4_PAIRS_BYTES
from ..._compiler.cute.bf16_kv_attention_config import Q4_ROW_BYTES

log = logging.getLogger(__name__)

# A row's code bytes (head dim 128): everything before its pairs.
_CODES_BYTES = Q4_PAIRS_BYTES
# The byte offsets of a row's first scale and first offset past its codes.
_SCALES_BYTES = Q4_PAIRS_BYTES
_OFFSETS_BYTES = Q4_PAIRS_BYTES + 2
# Whether an under-aligned storage has been staged (warned once per process).
_STAGING_WARNED = False


def checked_q4_kv_views(
    kc: torch.Tensor,
    ks: torch.Tensor,
    ko: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    vo: torch.Tensor,
    rows: int,
    hkv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The K and V codes views to launch on, after checking each storage's codes, scales and offsets views against the
    plan's ``rows`` (``LK * C``, or the flat view's rows in the varlen spelling) and kv heads and one another; raises
    ``BackendUnsupported`` on a mismatch.  A storage
    whose codes are not 16-byte aligned is copied whole into an aligned allocation, and the codes view of the copy is
    returned in its place (its pairs are 64 and 66 bytes past each row's codes there too)."""
    return _checked(kc, ks, ko, rows, hkv), _checked(vc, vs, vo, rows, hkv)


def checked_nvfp4_kv_views(
    kc: torch.Tensor,
    ks: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    rows: int,
    hkv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``checked_q4_kv_views`` for the NVFP4 mode's views: each storage's codes ``uint8 [rows, Hkv, 64]`` and block
    scales ``float8_e4m3fn [rows, Hkv, 8]``, 64 bytes past the codes, of dense 72-byte rows (``uint8 [LK, C, Hkv, 72]``
    storage); a storage whose codes are not 16-byte aligned is copied whole into an aligned allocation."""
    return (
        _checked_views(kc, ((ks, (rows, hkv, 8), (hkv * NVFP4_ROW_BYTES, NVFP4_ROW_BYTES, 1), NVFP4_SCALES_BYTES),),
                       rows, hkv, NVFP4_ROW_BYTES, "NVFP4"),
        _checked_views(vc, ((vs, (rows, hkv, 8), (hkv * NVFP4_ROW_BYTES, NVFP4_ROW_BYTES, 1), NVFP4_SCALES_BYTES),),
                       rows, hkv, NVFP4_ROW_BYTES, "NVFP4"),
    )  # fmt: skip


def _known(condition: object) -> bool:
    """Whether ``condition`` holds: a bool, or a symbolic one that holds for every value of its symbols."""
    if isinstance(condition, torch.SymBool):
        return statically_known_true(condition)
    return bool(condition)


def _checked(
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
    hkv: int,
) -> torch.Tensor:
    pairs = ((rows, hkv, 4), (hkv * Q4_ROW_BYTES // 2, Q4_ROW_BYTES // 2, 2))
    return _checked_views(
        codes,
        ((scales, *pairs, _SCALES_BYTES), (offsets, *pairs, _OFFSETS_BYTES)),
        rows,
        hkv,
        Q4_ROW_BYTES,
        "q4_gs32_zpf16",
    )


def _checked_views(
    codes: torch.Tensor,
    others: tuple[tuple[torch.Tensor, tuple[int, ...], tuple[int, ...], int], ...],
    rows: int,
    hkv: int,
    row_bytes: int,
    format_name: str,
) -> torch.Tensor:
    # the views' layouts, as the launch bakes them in (the plan's rows and kv heads, dense rows of row_bytes at head
    # dim 128): a binding keys them, but a source may compute one from a storage property it read at trace time; and
    # the other views (q4_gs32_zpf16: scales and offsets 64 and 66 bytes past the codes; NVFP4: scales 64 bytes past
    # them) in one storage, by storage offset, which a fake tensor of a tracing caller has too
    layouts = [
        (codes, (rows, hkv, _CODES_BYTES), (hkv * row_bytes, row_bytes, 1)),
        *((x, shape, stride) for x, shape, stride, _ in others),
    ]
    start = codes.storage_offset() * codes.element_size()
    if not (
        all(
            x.dim() == 3
            and all(_known(n == m) for n, m in zip(x.shape, shape, strict=True))
            and all(_known(s == t) for s, t in zip(x.stride(), stride, strict=True))
            for x, shape, stride in layouts
        )
        and all(
            _known(x.storage_offset() * x.element_size() - start == offset)
            for x, _, _, offset in others
        )
        and all(
            StorageWeakRef(codes.untyped_storage())
            == StorageWeakRef(x.untyped_storage())
            for x, _, _, _ in others
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"the {format_name} KV views are not the views of the dense {row_bytes}-byte rows the launch was "
            "compiled for, in one storage at the offsets past the codes the launch reads them at",
        )
    if any(is_fake(x) for x in (codes, *(x for x, _, _, _ in others))):
        # a tracing caller: its compiled launch takes the addresses its graph gives these layouts
        return codes
    base = codes.data_ptr()
    if base % 16 == 0:
        return codes
    global _STAGING_WARNED
    if not _STAGING_WARNED:
        _STAGING_WARNED = True
        log.warning(
            "a packed KV storage whose codes are not 16-byte aligned is copied whole into an aligned "
            "allocation on every call; allocate it 16-byte aligned to avoid the copy"
        )
    # the rows the codes view spans: through its last row's row_bytes
    nbytes = (
        (codes.shape[0] - 1) * codes.stride(0)
        + (codes.shape[1] - 1) * codes.stride(1)
        + row_bytes
    )
    region = torch.as_strided(codes, (nbytes,), (1,), codes.storage_offset())
    copy = torch.empty(nbytes, dtype=torch.uint8, device=codes.device)
    copy.copy_(region)
    return copy.as_strided(codes.shape, codes.stride())
