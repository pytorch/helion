"""The host code's per-call check of the q4_gs32_zpf16 KV views of the SM120 BF16-KV attention plan's q4 mode.

The plan proves, at bind time, a source whose host code takes codes, scales and offsets views of each packed KV
storage (``uint8 [LK, C, Hkv, 80]``: 64 code bytes per token-head, then 4 fp16 (scale, offset) pairs), and its launch
takes only the codes views: it reads each row's pairs 64 bytes past its codes.  A binding keys the views' sizes and
strides, not their storage offsets, and a source may compute a view from a storage property it read at trace time
(KNOWN_GAPS.md, ``tensor-storage-property-taken-at-trace-time``), so the plan's generated host code calls
``checked_q4_kv_views`` on the six views it computed before every launch.

The scales and offsets views are deliberately not launch operands: a caller that lowers the Helion call into a graph
(ExecuTorch's CUDA backend) computes every launch operand in that graph, where the source's float16 view of a uint8
slice is an ``aten.view.dtype`` that AOTInductor can only emit as a fallback kernel ExecuTorch's shims lack.  Such a
caller traces the host code on fake tensors, whose layouts and storage offsets are the ones its compiled graph gives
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
    plan's ``rows`` (``LK * C``) and kv heads and one another; raises ``BackendUnsupported`` on a mismatch.  A storage
    whose codes are not 16-byte aligned is copied whole into an aligned allocation, and the codes view of the copy is
    returned in its place (its pairs are 64 and 66 bytes past each row's codes there too)."""
    return _checked(kc, ks, ko, rows, hkv), _checked(vc, vs, vo, rows, hkv)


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
    # the views' layouts, as the launch bakes them in (the plan's rows and kv heads, dense rows of Q4_ROW_BYTES at head
    # dim 128): a binding keys them, but a source may compute one from a storage property it read at trace time; and
    # the scales and offsets 64 and 66 bytes past the codes in one storage, by storage offset, which a fake tensor of a
    # tracing caller has too
    layouts = [
        (codes, (rows, hkv, _CODES_BYTES), (hkv * Q4_ROW_BYTES, Q4_ROW_BYTES, 1)),
        *(
            (x, (rows, hkv, 4), (hkv * Q4_ROW_BYTES // 2, Q4_ROW_BYTES // 2, 2))
            for x in (scales, offsets)
        ),
    ]
    start = codes.storage_offset() * codes.element_size()
    if not (
        all(
            x.dim() == 3
            and all(_known(n == m) for n, m in zip(x.shape, shape, strict=True))
            and all(_known(s == t) for s, t in zip(x.stride(), stride, strict=True))
            for x, shape, stride in layouts
        )
        and _known(
            scales.storage_offset() * scales.element_size() - start == _SCALES_BYTES
        )
        and _known(
            offsets.storage_offset() * offsets.element_size() - start == _OFFSETS_BYTES
        )
        and StorageWeakRef(codes.untyped_storage())
        == StorageWeakRef(scales.untyped_storage())
        == StorageWeakRef(offsets.untyped_storage())
    ):
        raise exc.BackendUnsupported(
            "cute",
            "the q4_gs32_zpf16 codes, scales and offsets views are not the [rows, Hkv, 64] and [rows, Hkv, 4] views "
            "of the dense 80-byte rows the launch was compiled for, the scales and offsets 64 and 66 bytes past the "
            "codes in one storage: the launch reads them there",
        )
    if any(is_fake(x) for x in (codes, scales, offsets)):
        # a tracing caller: its compiled launch takes the addresses its graph gives these layouts
        return codes
    base = codes.data_ptr()
    if base % 16 == 0:
        return codes
    global _STAGING_WARNED
    if not _STAGING_WARNED:
        _STAGING_WARNED = True
        log.warning(
            "a q4_gs32_zpf16 KV storage whose codes are not 16-byte aligned is copied whole into an aligned "
            "allocation on every call; allocate it 16-byte aligned to avoid the copy"
        )
    # the rows the codes view spans: through its last row's Q4_ROW_BYTES
    nbytes = (
        (codes.shape[0] - 1) * codes.stride(0)
        + (codes.shape[1] - 1) * codes.stride(1)
        + Q4_ROW_BYTES
    )
    region = torch.as_strided(codes, (nbytes,), (1,), codes.storage_offset())
    copy = torch.empty(nbytes, dtype=torch.uint8, device=codes.device)
    copy.copy_(region)
    return copy.as_strided(codes.shape, codes.stride())
