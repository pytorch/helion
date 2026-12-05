"""References of ``helion_swiglu``: the BF16 gates that publish to the planner.

The three kernels read and write rows of BF16 fields at byte offsets of one
arena, through its device address: H1 as rows of gate/up pairs ``[2 * width]``,
H2 and dH2 as rows ``[width]``, the gradient pairs as rows ``[2 * width]``.
The eager programs see the same memory as BF16 views (``views``).

What a kernel copies, it copies bit for bit.  The forward gate of plain and
clamped SwiGLU is the same FP32 arithmetic in the kernel and in the tensor
program, and is compared bit for bit as well.  The SiTU-GLU gate and the
gradients are not: the device code fixes the rounding of single FP32
operations (a fused square, a quotient by a reciprocal) that the tensor
program cannot spell, and a result can round to another BF16 value.  Those
are compared with a relative bound of 2**-6: two to four BF16 steps (a step
is 2**-8 to 2**-7 of its value).
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from pretuned_kernels.dist_moe._dist_moe_bindings import Arguments

_bindings = import_path(Path(__file__).with_name("_dist_moe_bindings.py"))
_gate = import_path(Path(__file__).with_name("_dist_moe_ref_gate.py"))
_grouped = import_path(Path(__file__).with_name("_dist_moe_ref_grouped.py"))

# (rtol, atol).  Two to four BF16 steps, relative, and a floor for gradients
# that cancel in FP32.
GATE = (2.0**-6, 2.0**-12)
# H1 values: where the gates bend, inside the clamp and past it.
H1 = 8.0


def field(memory: torch.Tensor, byte: int, rows: int, columns: int) -> torch.Tensor:
    """``rows x columns`` BF16 elements of ``memory`` (bytes), row-major from
    byte ``byte``."""
    assert byte % 2 == 0 and byte + rows * columns * 2 <= memory.numel(), (
        byte,
        rows,
        columns,
        memory.numel(),
    )
    return (
        memory[byte : byte + rows * columns * 2]
        .view(torch.bfloat16)
        .view(rows, columns)
    )


def _apart(*fields: tuple[int, int]) -> None:
    """The byte ranges ``(start, bytes)`` of the fields are disjoint."""
    spans = sorted(fields)
    for (start, size), (after, _) in itertools.pairwise(spans):
        assert start + size <= after, spans


def _live(arguments: Arguments, capacity: int) -> int:
    return min(int(arguments["count"][0]), capacity)


@_bindings.register
class PrivateGateAndPublish(_bindings.Reference):
    kernel = "helion_swiglu._private_gate_and_publish"
    # ``out_row``, the row template of H2, is a row of the private H2.
    tolerance: ClassVar = {"private_out": GATE, "h2": GATE, "out_row": GATE}
    writes_pointers = True
    viewed: ClassVar = ("arena",)

    def tolerances(self, arguments: Arguments) -> dict[str, tuple[float, float]]:
        return self.tolerance if arguments["situ"] else {}

    @staticmethod
    def _fields(arguments: Arguments) -> tuple[int, int, int, int | None]:
        """Capacity, width, H1's byte offset and H2's (None without it)."""
        width = arguments["private_out"].size(1)
        out = arguments["out_offset"]
        assert (out is None) == (arguments["out_row"] is None)
        return (
            arguments["capacity"],
            width,
            int(arguments["xy_offset"][0]),
            None if out is None else int(out[0]),
        )

    def fill(self, arguments: Arguments, seed: int) -> None:
        """The private H1, and an arena for the planner's fields: the kernel
        reads its address from ``arena_address``, a pointer slot."""
        generator = torch.Generator().manual_seed(seed)
        capacity, width, h1_at, h2_at = self._fields(arguments)
        spans = [(h1_at, capacity * 4 * width)]
        if h2_at is not None:
            spans.append((h2_at, capacity * 2 * width))
        _apart(*spans)
        size = max(start + nbytes for start, nbytes in spans)
        arena = torch.zeros(
            -(-size // 512) * 512, dtype=torch.uint8, device=arguments.device
        )
        arguments.extra["arena"] = arena
        arguments["arena_address"].fill_(arena.data_ptr())
        _grouped.uniform(arguments["private_in"], generator, H1)

    def views(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        capacity, width, h1_at, h2_at = self._fields(arguments)
        arena = arguments.extra["arena"]
        fields = {"h1": field(arena, h1_at, capacity, 2 * width)}
        if h2_at is not None:
            fields["h2"] = field(arena, h2_at, capacity, width)
        return fields

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        capacity, width, _h1_at, _h2_at = self._fields(arguments)
        fields = self.views(arguments)
        private_in, private_out = arguments["private_in"], arguments["private_out"]
        condition = arguments["condition"]
        rows = _live(arguments, capacity)
        if condition is not None and int(condition[0]) == 0:
            rows = 0
        gate = arguments.values[-6:]

        def program() -> None:
            if not rows:
                return
            pairs = private_in[:rows]
            # The published H1 is the private image, bit for bit.
            fields["h1"][:rows] = pairs
            z = _gate.forward(pairs[:, :width].float(), pairs[:, width:].float(), *gate)
            rounded = z.to(torch.bfloat16)
            if "h2" in fields:
                fields["h2"][:rows] = rounded
            private_out[:rows] = rounded

        return program


@_bindings.register
class ReplayGateAndPublish(_bindings.Reference):
    kernel = "helion_swiglu._replay_gate_and_publish"
    tolerance: ClassVar = {"h2": GATE, "private_h2": GATE, "out_row": GATE}
    viewed: ClassVar = ("arena", "private_in", "private_out")

    def tolerances(self, arguments: Arguments) -> dict[str, tuple[float, float]]:
        return self.tolerance if arguments["situ"] else {}

    def fill(self, arguments: Arguments, seed: int) -> None:
        """A saved H1 in the planner's field and another in the private rows,
        so that the two sources of a replay differ.  A gate without
        ``retained`` moves nothing on a retained epoch: its ``private_when`` is
        set, the recomputing replay it serves."""
        generator = torch.Generator().manual_seed(seed)
        fields = self.views(arguments)
        _grouped.uniform(fields["h1"], generator, H1)
        _grouped.uniform(fields["private_h1"], generator, H1)
        if not arguments["retained"]:
            arguments["private_when"].fill_(True)

    def views(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        capacity, width = arguments["capacity"], arguments["width"]
        h1_at = int(arguments["xy_offset"][0])
        h2_at = int(arguments["out_offset"][0])
        _apart((h1_at, capacity * 4 * width), (h2_at, capacity * 2 * width))
        regions = arguments.regions
        return {
            "h1": field(regions["arena"], h1_at, capacity, 2 * width),
            "h2": field(regions["arena"], h2_at, capacity, width),
            "private_h1": field(regions["private_in"], 0, capacity, 2 * width),
            "private_h2": field(regions["private_out"], 0, capacity, width),
        }

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        capacity, width = arguments["capacity"], arguments["width"]
        masked, retained = arguments["masked"], arguments["retained"]
        fields = self.views(arguments)
        replay = bool(arguments["private_when"][0])
        rows = _live(arguments, capacity)
        # The rows whose H1 is published and whose H2 is mirrored, and the
        # rows that are gated at all.
        recomputed = rows if replay or not masked else 0
        live = rows if retained else recomputed
        gate = arguments.values[-6:]

        def program() -> None:
            if not live:
                return
            # The epoch chooses the H1 that is read: the private rows of a
            # recomputing replay, the planner's saved rows otherwise.
            source = fields["private_h1"] if replay else fields["h1"]
            pairs = source[:live]
            z = _gate.forward(pairs[:, :width].float(), pairs[:, width:].float(), *gate)
            rounded = z.to(torch.bfloat16)
            if recomputed and replay:
                fields["h1"][:live] = pairs
                fields["private_h2"][:live] = rounded
            fields["h2"][:live] = rounded

        return program


@_bindings.register
class PublishGateGradients(_bindings.Reference):
    kernel = "helion_swiglu._publish_gate_gradients"
    # ``pair_row``, the row template of the gradient pairs, is a row of the
    # private gradients.
    tolerance: ClassVar = {"private_dxy": GATE, "dxy": GATE, "pair_row": GATE}
    viewed: ClassVar = ("arena",)

    def tolerances(self, arguments: Arguments) -> dict[str, tuple[float, float]]:
        # The renewed H2 is the forward gate's: exact but for SiTU-GLU.
        forward = {"h2": GATE, "h2_row": GATE} if arguments["situ"] else {}
        return {**self.tolerance, **forward}

    @staticmethod
    def _offsets(arguments: Arguments) -> dict[str, int | None]:
        dxy, dz, h2 = (
            arguments[name] for name in ("out_offset", "dz_offset", "h2_offset")
        )
        assert (dxy is None) == (dz is None) == (arguments["dz_row"] is None)
        assert (h2 is None) == (arguments["h2_row"] is None)
        return {
            "h1": int(arguments["xy_offset"][0]),
            "dxy": None if dxy is None else int(dxy[0]),
            "dz": None if dz is None else int(dz[0]),
            "h2": None if h2 is None else int(h2[0]),
        }

    def fill(self, arguments: Arguments, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        _grouped.uniform(self.views(arguments)["h1"], generator, H1)
        _grouped.uniform(arguments["private_dz"], generator, 1.0)

    def views(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        capacity, width = arguments["capacity"], arguments["private_dz"].size(1)
        columns = {"h1": 2 * width, "dxy": 2 * width, "dz": width, "h2": width}
        offsets = {
            name: at for name, at in self._offsets(arguments).items() if at is not None
        }
        _apart(*((at, capacity * 2 * columns[name]) for name, at in offsets.items()))
        arena = arguments.regions["arena"]
        return {
            name: field(arena, at, capacity, columns[name])
            for name, at in offsets.items()
        }

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        capacity, width = arguments["capacity"], arguments["private_dz"].size(1)
        fields = self.views(arguments)
        private_dz, private_dxy = arguments["private_dz"], arguments["private_dxy"]
        rows = _live(arguments, capacity)
        gate = arguments.values[-6:]

        def program() -> None:
            if not rows:
                return
            pairs = fields["h1"][:rows]
            x, y = pairs[:, :width].float(), pairs[:, width:].float()
            words = private_dz[:rows]
            if "dz" in fields:
                # The published dH2 is the private image, bit for bit.
                fields["dz"][:rows] = words
            if "h2" in fields:
                fields["h2"][:rows] = _gate.forward(x, y, *gate).to(torch.bfloat16)
            dx, dy = _gate.backward(x, y, words.float(), *gate)
            dx, dy = dx.to(torch.bfloat16), dy.to(torch.bfloat16)
            if "dxy" in fields:
                fields["dxy"][:rows, :width] = dx
                fields["dxy"][:rows, width:] = dy
            private_dxy[:rows, 0] = dx
            private_dxy[:rows, 1] = dy

        return program
