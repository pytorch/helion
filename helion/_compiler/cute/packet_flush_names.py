"""Generated-code names of the packet flushes (``_cute_store_*_vec``).

A packet flush ``NAME(PTR, VALUES)`` writes the lane values collected in
``VALUES`` as one vector store.  The branch-local vectorizer
(``persistent_branch_vec``) emits the plain forms; ``packet_store_policy``
rewrites a proven full global packet to its L2 evict-last or streaming
(evict-first, ``st.global.cs``) twin.  Kept apart
from the helpers themselves (``vec_utils`` / ``l2_policy`` /
``packet_store_helpers``), which import the CuTe DSL: the AST passes that
recognize these calls (``packet_access.match_packet_access``) run wherever
Helion imports.  ``test_cute_packet_access.py`` pins this table to the
dtype table of ``persistent_branch_vec`` and to the backend's
``library_imports``.

``streaming_store_rendered`` recognizes these flushes, the paired attention
body's output stores and the ragged-K TMA epilogue.
"""

from __future__ import annotations

import ast

# Plain packet flush -> its L2 evict-last form.
PACKET_FLUSH_L2_EVICT_LAST = {
    "_cute_store_u16_vec": "_cute_store_u16x8_l2_evict_last",
    "_cute_store_u32_vec": "_cute_store_u32x4_l2_evict_last",
    "_cute_store_u64_vec": "_cute_store_u64_vec_l2_evict_last",
    "_cute_store_fp8e4m3fn_vec": "_cute_store_fp8e4m3fn_vec_l2_evict_last",
    "_cute_store_fp8e5m2_vec": "_cute_store_fp8e5m2_vec_l2_evict_last",
    "_cute_store_u8_vec": "_cute_store_u8_vec_l2_evict_last",
}
# Plain packet flush -> its streaming (evict-first) form.
PACKET_FLUSH_STREAMING = {
    "_cute_store_u16_vec": "_cute_store_u16x8_streaming",
    "_cute_store_u32_vec": "_cute_store_u32x4_streaming",
    "_cute_store_u64_vec": "_cute_store_u64_vec_streaming",
    "_cute_store_fp8e4m3fn_vec": "_cute_store_fp8e4m3fn_vec_streaming",
    "_cute_store_fp8e5m2_vec": "_cute_store_fp8e5m2_vec_streaming",
    "_cute_store_u8_vec": "_cute_store_u8_vec_streaming",
}
# ``cute_store_policy`` value -> its flush table.
PACKET_FLUSH_BY_POLICY = {
    "l2_evict_last": PACKET_FLUSH_L2_EVICT_LAST,
    "streaming": PACKET_FLUSH_STREAMING,
}
# Every generated packet flush, plain or cache-hinted.
PACKET_FLUSH_HELPER_NAMES = (
    frozenset(PACKET_FLUSH_L2_EVICT_LAST)
    | frozenset(PACKET_FLUSH_L2_EVICT_LAST.values())
    | frozenset(PACKET_FLUSH_STREAMING.values())
)

# ``cute_scalar_store_policy`` value -> the helper ``NAME(PTR, VALUE)`` that
# stores one scalar as ``PTR.store(VALUE)`` does, with that cache policy
# (``scalar_store_policy.lower_scalar_store_policy``).  Not packet flushes:
# nothing that matches a flush (``match_packet_access``) knows them, and they
# are written after every pass that reads a kernel's stores but
# ``idle_threads.end_idle_threads``, which takes them by these names.
SCALAR_STORE_BY_POLICY = {
    "l2_evict_last": "_cute_store_scalar_l2_evict_last",
    "l2_evict_first": "_cute_store_scalar_l2_evict_first",
    "streaming": "_cute_store_scalar_streaming",
}


# The paired paged-attention body flushes no packet: it stores its outputs
# itself, with operators of its own template
# (``_paged_attention_io.store_output_rows``).  The kernel calls the body by
# this name and hands it a policy other than the default in this keyword
# (``paged_attention_codegen.codegen_paged_attention``).
PAIRED_BODY_NAME = "paged_attention_paired_body"
PAIRED_BODY_STORE_POLICY = "store_policy"

# The grouped output descriptor uniquely identifies the TMA store in the
# packed template. The operand copies can have their own L2 priorities.
RAGGED_K_STORE_DESCRIPTOR = "tma_desc_ptr=tcgen05_grouped_d_tensormap_desc_ptr"


def _ragged_k_store_streams(call: ast.Call) -> bool:
    """Recognize the output copy in the embedded device module."""
    module = call.args[0] if len(call.args) == 1 else None
    return (
        isinstance(module, ast.Constant)
        and isinstance(module.value, str)
        and f"{RAGGED_K_STORE_DESCRIPTOR}, cache_policy=_cute_tma_l2_evict_first()"
        in module.value
        and ast.unparse(call.func) == "PyCodeCache.load"
    )


def _paired_body_streams(call: ast.Call) -> bool:
    """Whether ``call`` is the paired attention body's with the streaming
    policy for its output stores."""
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == PAIRED_BODY_NAME
        and any(
            keyword.arg == PAIRED_BODY_STORE_POLICY
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "streaming"
            for keyword in call.keywords
        )
    )


def streaming_store_rendered(source: str) -> bool:
    """Whether the generated module ``source`` emits streaming stores.

    The packet helpers and the paired attention body use ``st.global.cs``,
    evict-first at L1 and L2. Ragged-K grouped GEMM sets an L2 evict-first
    priority on its TMA output copy inside ``PyCodeCache.load``. Scalar,
    narrower packet and staged stores keep their default policy under
    ``cute_store_policy``.  The streaming scalar stores of
    ``cute_scalar_store_policy`` are not counted: no search samples that
    key, and an LLM's proposals go without it unless the search's overrides
    name it (``search_surface._hold_unsearched_options``), so the finalists
    of a search all share its value.

    The autotuner's final selection asks this of a
    finalist's rendered source (``CuteBackend.finalist_preference``):
    ``source`` is the module that the search timed, by its hash, or the text
    that ``BoundKernel.to_code`` rendered in this process, or the empty string
    for a kernel without generated code, so it parses.
    """
    module = ast.parse(source)
    streaming = frozenset(PACKET_FLUSH_STREAMING.values())
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id in streaming)
            or _paired_body_streams(node)
            or _ragged_k_store_streams(node)
        )
        for node in ast.walk(module)
    )
