"""``cute_fragment_register_lanes``: the lanes along the axis a root reduces most.

``OFF`` stages the values of a computed fragment in shared memory; any other
choice holds them in registers (``fragment_registers.py``).  A number names how many
lanes of a warp enumerate the axis with the largest reductions.  ``AUTO`` leaves that
number, and whether these sums run over the warps, to a cost model
(``register_layout.choose_axes``), and stages the values of a root after all where no
layout holds them.
"""

from __future__ import annotations

KEY = "cute_fragment_register_lanes"
OFF = 0
AUTO = -1
CHOICES = (OFF, AUTO, 1, 2, 4, 8, 16, 32)
