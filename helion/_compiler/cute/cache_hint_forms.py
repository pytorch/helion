"""The PTX forms of a CuTe load site's cache hint.

Grouped and batched TMA copies and their search use the staged L2 priorities here.

Role: general-purpose emitter.  The device helpers that write hinted loads as
inline PTX (``l2_policy``, ``masked_packet_load``, ``element_policy_loads``)
and the MMA DAG's hinted ``cp.async`` packets (``cute_mma_dag``) take their
L1 and L2 qualifiers from these tables.  The ``createpolicy`` descriptor
setup is still written out in ``l2_policy._policy_assembly``,
``masked_packet_load`` and ``element_policy_loads._assembly``, and
``l2_policy.scalar_policy_load``, ``readonly_packet_load_helpers``' 32-byte
load, ``device/ptx.py`` and ``row_matrix_transport_codegen`` keep literal
forms.  The scalar stores of ``cute_scalar_store_policy``
(``l2_policy.store_scalar_*``) take ``L2_EVICT_FIRST_POLICY`` from here.

This module uses only the standard library, so the compiler and device
helpers can share it. The CuTe disk cache follows imported functions
and classes through their defining module. Helpers that import only
the tables also depend on their contents through
``source_dependencies._COMMON_DEPENDENCIES``.
"""

from __future__ import annotations

from typing import NamedTuple


class GroupedTmaPolicySlot(NamedTuple):
    """One configurable load's IR ordinal and whether all searched tiles preserve it."""

    index: int
    stable: bool


# L1 eviction priority -> its PTX qualifier: the values ``cute.arch.load``
# accepts as ``level1_eviction_priority``, which are the searched ``first`` /
# ``last`` and every explicit ``hl.load(..., eviction_policy=...)`` spelling.
L1_PRIORITY_QUALIFIERS: dict[str, str] = {
    "evict_normal": ".L1::evict_normal",
    "evict_first": ".L1::evict_first",
    "evict_last": ".L1::evict_last",
    "evict_unchanged": ".L1::evict_unchanged",
    "evict_no_allocate": ".L1::no_allocate",
}

# L2 cache-policy family (``CachePolicy.l2_helper``) -> the qualifier its
# loads put ahead of ``.L2::cache_hint`` (the family's L1 eviction priority,
# ``.nc`` for the read-only form) and the eviction policy of the
# ``createpolicy.fractional`` descriptor they pass.
L2_POLICY_FORMS: dict[str, tuple[str, str]] = {
    "l2_last": ("", "evict_last"),
    "l1_l2_first": (".L1::evict_first", "evict_first"),
    "l1_l2_last": (".L1::evict_last", "evict_last"),
    "nc_l2_first": (".nc", "evict_first"),
}

# Fixed 64-bit L2::evict_first policy descriptor for streaming TMA loads and
# for the ``l2_evict_first`` scalar stores of ``cute_scalar_store_policy``
# (``l2_policy.store_scalar_l2_evict_first``)
# (``createpolicy.fractional.L2::evict_first`` hardware encoding).
L2_EVICT_FIRST_POLICY: int = 0x12F0000000000000

# Staged loads bypass L1. Streaming requests evict-first at both levels,
# while an L1-only priority leaves an ordinary TMA or cp.async issue.
STAGED_LOAD_L2_HINTS = {
    **{family: policy for family, (_, policy) in L2_POLICY_FORMS.items()},
    "streaming": "evict_first",
}


def uniform_staged_load_policy(
    policies: list[str] | tuple[str, ...], slots: int
) -> str | None:
    """Return the common physical L2 policy spelling across all reachable load slots."""
    if not 0 < slots <= len(policies):
        return None
    first = policies[0]
    hint = STAGED_LOAD_L2_HINTS.get(first)
    return (
        first
        if all(STAGED_LOAD_L2_HINTS.get(p) == hint for p in policies[:slots])
        else None
    )
