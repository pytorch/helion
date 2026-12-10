"""Whether device loops' signed ``int`` counters stay within ``INT_MAX``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..device_ir import DeviceIR

#: A Metal loop counter is a signed ``int`` (KNOWN_GAPS.md,
#: metal-loop-counter-overflows-int).
_COUNTER_LIMIT = 2**31


def steps_fit_int(device_ir: DeviceIR, steps: Mapping[int, int]) -> bool:
    """Whether every device loop over a block of ``steps``, stepping by its
    width there, ends at a counter value an ``int`` holds for every call the
    binding serves: the counter takes ``begin + ceil((end - begin) / step) *
    step`` after its last increment.  Only bounds the trace gives as plain
    integers prove it; a symbolic bound (an ``int`` argument, a dynamic
    size), whose binding serves every value, or a loop whose bounds the trace
    does not record, fails."""
    # ``device_ir`` imports ``helion.Config``, which is not yet defined when
    # ``runtime.kernel`` imports the heuristic registry that reaches here.
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_parent_entries
    from ..device_ir import device_loop_bounds

    parents = {
        child: entry[0]
        for child, entry in control_flow_parent_entries(device_ir.graphs).items()
    }
    for info in device_ir.graphs:
        if not isinstance(info, ForLoopGraphInfo):
            continue
        for block in info.block_ids:
            step = steps.get(block)
            if step is None:
                continue
            bounds = device_loop_bounds(info, parents, block)
            if bounds is None:
                return False
            begin, end = bounds
            if not isinstance(begin, int) or not isinstance(end, int):
                return False
            if begin + -(-(end - begin) // step) * step >= _COUNTER_LIMIT:
                return False
    return True
