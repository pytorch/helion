"""``cute_fragment_register_lanes``: the lanes along the axis a root reduces most.

``OFF`` stages the values of a computed fragment in shared memory; any other
choice holds them in registers (``fragment_registers.py``) and names how many
lanes of a warp enumerate the axis with the largest reductions.
"""

from __future__ import annotations

KEY = "cute_fragment_register_lanes"
OFF = 0
CHOICES = (OFF, 1, 2, 4, 8, 16, 32)
