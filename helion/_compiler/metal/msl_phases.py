"""Module globals of a Metal kernel's generated code that ``metal_jit``
reads when it makes a launch plan."""

from __future__ import annotations

#: The generated module global (``multi_root.record_repeated_reads``) mapping
#: each tensor argument that a store writes on several threads at once to the
#: tensor arguments it depends on loading: through its value, mask, index, or
#: the tests and loop ranges around it (``multi_root.GuardResult.
#: repeated_reads``).  Emitted only for a kernel that has such a store.
REPEATED_READS_GLOBAL = "_METAL_REPEATED_READS"
