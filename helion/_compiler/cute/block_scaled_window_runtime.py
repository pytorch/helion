# pyrefly: ignore-errors
"""Replay a window program on the registers of the lane that owns a window.

Plain Python called while ``Sm100BlockScaledGemm`` traces its epilogue: every
entry of ``block_scaled_window_program.WindowProgram.ops`` becomes the DSL
operation the generic lowering emits for the same operator, on scalars the
lane already holds. An entry is a list of W values (one per gated element)
or one value (one per window); the first two are the panels of the lane's
rounded pairs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute

from .block_scaled_window_program import PAYLOAD_DTYPE
from .block_scaled_window_program import window_op_rates
from .inline_asm_helpers import inline_asm_elementwise
from .vec_utils import store_fp8e4m3fn_vec

if TYPE_CHECKING:
    from .block_scaled_runtime import Sm100BlockScaledGemm

_TYPES = {
    "float32": cutlass.Float32,
    "int32": cutlass.Int32,
    "uint8": cutlass.Uint8,
    "bool": cutlass.Boolean,
}


def _apply(name: str, dtype: str, literals: tuple, args: tuple) -> object:
    """One entry on the scalars of one element, or of the window."""
    kind = _TYPES[dtype]
    if name == "isnan":
        # Ordered values equal themselves.
        return args[0] != args[0]
    if name == "abs":
        return abs(args[0])
    if name == "neg":
        return -args[0]
    if name == "exp":
        return cute.math.exp(args[0])
    if name == "tanh":
        return cute.math.tanh(args[0])
    if name == "reciprocal":
        return kind(1.0) / args[0]
    if name == "div":
        return args[0] / args[1]
    if name == "fma":
        return cute.math.fma(args[0], args[1], args[2])
    if name == "where":
        return kind(cutlass.select_(args[0], args[1], args[2]))
    if name == "mul":
        return args[0] * args[1]
    if name == "add":
        return args[0] + args[1]
    if name == "sub":
        return args[0] - args[1]
    if name == "lshift":
        return args[0] << literals[0]
    if name == "eq":
        return args[0] == args[1]
    if name == "lt":
        return args[0] < args[1]
    if name == "gt":
        return args[0] > args[1]
    if name == "clamp_min":
        return cute.math.max(args[0], args[1], propagate_nan=True)
    if name == "clamp_max":
        return cute.math.min(args[0], args[1], propagate_nan=True)
    if name == "cast":
        return kind(args[0])
    assert name == "asm"
    text, constraints = literals
    return inline_asm_elementwise(
        args, asm=text, constraints=constraints, dtype=kind, is_pure=True
    )


# The largest finite E4M3 value: the payload's conversion saturates there.
_PAYLOAD_MAX = 448.0


def _operands(entry: tuple) -> tuple[int, ...]:
    """The earlier entries one entry reads."""
    name, _, *rest = entry
    # A lookup reads the original BF16 lane directly, before its FP32 input entry.
    if name in ("in", "const", "lookup_bf16"):
        return ()
    if name == "asm":
        return tuple(rest[2])
    if name == "lshift":
        return (rest[0],)
    return tuple(rest)


def converted_entry(ops: tuple, payload: int) -> int:
    """The entry the payload's cast converts, behind every clamp at or
    beyond the largest finite value of the format: the conversion saturates
    there itself, and it keeps a NaN as those clamps do."""
    source = ops[payload][2]
    while ops[source][0] in ("clamp_min", "clamp_max"):
        name, _, value, bound = ops[source]
        limit = ops[bound]
        if limit[:2] != ("const", "float32"):
            break
        number = float.fromhex(limit[2])
        if not (
            number >= _PAYLOAD_MAX if name == "clamp_max" else -number >= _PAYLOAD_MAX
        ):
            break
        source = value
    return source


def run_window_program(
    ops: tuple, payload: int, code: int, panels: tuple[list, list], tables: tuple = ()
) -> tuple[list, object]:
    """The W values the payload's cast rounds and the window's code, of the
    two panels of the W pairs of one window."""
    element = window_op_rates(ops, len(tables))
    assert element is not None and element[payload] and not element[code]
    assert ops[payload][:2] == ("cast", PAYLOAD_DTYPE)
    width = len(panels[0])
    source = converted_entry(ops, payload)
    # Only what the two results read is replayed.
    live = {source, code}
    for position in range(len(ops) - 1, -1, -1):
        if position in live:
            live.update(_operands(ops[position]))
    results: list = []
    for position, (name, dtype, *rest) in enumerate(ops):
        if position not in live:
            results.append(None)
        elif name == "in":
            results.append([cutlass.Float32(value) for value in panels[position]])
        elif name == "lookup_bf16":
            # Use the original BF16 bits; a round trip through FP32 can quiet a NaN.
            side, slot = rest
            results.append(
                [
                    tables[slot][cutlass.Int32(value.bitcast(cutlass.Uint16))]
                    for value in panels[side]
                ]
            )
        elif name == "const":
            literal = float.fromhex(rest[0]) if dtype == "float32" else rest[0]
            results.append(_TYPES[dtype](literal))
        elif name == "amax":
            # torch.amax: the larger of two values, a NaN if either is one.
            level = list(results[rest[0]])
            while len(level) > 1:
                level = [
                    cute.arch.fmax(level[i], level[i + 1], nan=True)
                    for i in range(0, len(level), 2)
                ]
            results.append(level[0])
        else:
            if name == "asm":
                literals, operands = tuple(rest[:2]), rest[2]
            elif name == "lshift":
                literals, operands = (rest[1],), (rest[0],)
            else:
                literals, operands = (), tuple(rest)
            if element[position]:
                columns = [
                    results[i] if element[i] else [results[i]] * width for i in operands
                ]
                results.append(
                    [
                        _apply(name, dtype, literals, lane)
                        for lane in zip(*columns, strict=True)
                    ]
                )
            else:
                results.append(
                    _apply(name, dtype, literals, tuple(results[i] for i in operands))
                )
    # The store converts these lanes as packets.
    return results[source], results[code]


def store_gate_window(
    gemm: Sm100BlockScaledGemm,
    narrowed: cute.Tensor,
    output: cute.Tensor,
    codes: cute.Tensor,
    row: cutlass.Int32,
    window: cutlass.Int32 | int,
    tables: tuple = (),
) -> None:
    """Replay the program on the pairs of this lane's row of a chunk
    (``narrowed``, the rounded accumulators in column order) and store the
    bytes of the gated window at ``output[row]`` and its code in the atom of
    ``(row, window)``. ``window`` counts the windows of the whole row. The
    read-only ``tables`` are indexed by the BF16 encodings in ``narrowed``."""
    width, ops, payload, code = gemm.window_program
    group = gemm.gated_columns
    assert cute.size(narrowed) == 2 * width and output.element_type is not None
    first = [(f // group) * (2 * group) + f % group for f in range(width)]
    panels = (
        [narrowed[index] for index in first],
        [narrowed[index + group] for index in first],
    )
    lanes, value = run_window_program(ops, payload, code, panels, tables)
    pointer = output.iterator
    column = cutlass.Int64(window) * width
    if pointer.alignment >= 16:
        # Dense rows of whole windows: every packet starts on 16 bytes.
        address = cutlass.Int64(row) * (gemm.n // 2) + column
        for packet in range(0, width, 16):
            store_fp8e4m3fn_vec(
                pointer + cute.assume(address + packet, divby=16),
                lanes[packet : packet + 16],
            )
    else:
        for lane in range(width):
            output[cutlass.Int64(row), column + lane] = cutlass.Float8E4M3FN(
                lanes[lane]
            )
    # The atoms a row operand's scales take: 128 rows by four windows.
    atoms = (gemm.n // (2 * width) + 3) // 4
    row64 = cutlass.Int64(row)
    codes[
        ((row64 // 128) * atoms + window // 4) * 512
        + (row64 % 32) * 16
        + ((row64 % 128) // 32) * 4
        + window % 4
    ] = value
