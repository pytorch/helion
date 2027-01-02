"""``cute_row_lookahead_stages``: the next trip's packets of a kernel's row
loop copied into shared memory one trip ahead.

A persistent kernel whose program walks rows in a loop of its own reads each
row's packets at the top of the trip and waits for them.  Under the key each
thread copies the next trip's packets into its own shared-memory slots with
``cp.async`` while the current trip runs (``row_lookahead``).  No search
samples it, so a kernel that does not name it keeps its source, its search
space and its config-spec fingerprint.  The tests: the rewrite and each
refusal on sources, the config-level refusals, normalization and the
search, renders of a small kernel of the form that motivated it (a
program's visit loop over rows of 16-byte packets, then a masked tail visit
of separate views), an offline sm_103a compile, and, marked ``cuda``, the
outputs on a device.
"""

from __future__ import annotations

import ast
import functools
import re
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.cache_hint_forms import L2_EVICT_FIRST_POLICY
from helion._compiler.cute.pair_lane_math import _LIBRARY_PAIRS
from helion._compiler.cute.pair_lane_math import EXP_PAIR_HELPER
from helion._compiler.cute.row_lookahead import stage_row_lookahead
from helion._compiler.cute.row_lookahead_config import row_lookahead_config_refusal
from helion._compiler.cute.target_facts import GB300
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_spec import ConfigSpec
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

# Source checks, in the CPU lane; the device outputs at the end are marked
# ``cuda``.
pytestmark = pytest.mark.cpu_only

KEY = "cute_row_lookahead_stages"
ON = {KEY: 1, "cute_min_blocks_per_mp": 2}
HINTED = "helion._compiler.cute.cutedsl_compat.hinted_cp_async_available"
# What a kernel with hinted copies declares: the launcher verifies its SASS
# before its first launch.
HINTED_CHECK = "_helion_cute_sass_checks = ('hinted_cp_async',)"


def _cuda13() -> Any:
    # The read-only packet helpers and the fixed L2 descriptors are validated
    # for SM103 with CUDA 13; the renders model that toolchain whatever the
    # CPU lane's torch is.
    return patch.object(torch.version, "cuda", "13.0")


# -- the rewrite, on sources ---------------------------------------------------

# A program's loop over four rows: one 16-byte packet of ``x`` per thread and
# row (row ``v``, program ``p``, thread ``t``), summed into a register and
# stored once after the loop.
_SOURCE = """
def kernel(x, out):
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    p = cutlass.Int32(cute.arch.block_idx()[0])
    acc = cutlass.Float32(0.0)
    for v in range(cutlass.Int32(0), cutlass.Int32(4)):
        row = v
        a = cute.arch.load(x.iterator + cutlass.Int32(row) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(p) * cutlass.Int32(x.layout.stride[1]) + tid * cutlass.Int32(8), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        acc = acc + cutlass.Float32(a[0])
    (out.iterator + p).store(acc)
"""

_EXPECTED = """
def kernel(x, out):
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    p = cutlass.Int32(cute.arch.block_idx()[0])
    acc = cutlass.Float32(0.0)
    _row_lookahead_smem = cute.arch.alloc_smem(cutlass.Uint8, 512, alignment=16)
    _row_lookahead_slots = cutlass.Int32(_row_lookahead_smem.toint()) + cutlass.Int32(cute.arch.thread_idx()[0]) * cutlass.Int32(16)
    _cute_row_slot_copy16(_row_lookahead_slots + cutlass.Int32(0), x.iterator + cutlass.Int32(cutlass.Int32(0)) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(p) * cutlass.Int32(x.layout.stride[1]) + tid * cutlass.Int32(8))
    cute.arch.cp_async_commit_group()
    for v in range(cutlass.Int32(0), cutlass.Int32(4)):
        cute.arch.cp_async_wait_group(0)
        row = v
        a = _cute_row_slot_load16(_row_lookahead_slots + cutlass.Int32(0), ir.VectorType.get([8], cutlass.Uint16.mlir_type))
        if cutlass.Int32(v) + cutlass.Int32(1) < cutlass.Int32(4):
            _cute_row_slot_copy16(_row_lookahead_slots + cutlass.Int32(0), x.iterator + cutlass.Int32(cutlass.Int32(v) + cutlass.Int32(1)) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(p) * cutlass.Int32(x.layout.stride[1]) + tid * cutlass.Int32(8))
        cute.arch.cp_async_commit_group()
        acc = acc + cutlass.Float32(a[0])
    (out.iterator + p).store(acc)
"""


def _footprint(definition: ast.FunctionDef) -> tuple[int | None, int]:
    """The bytes of the literal ``alloc_smem`` calls of ``definition``."""
    total = 0
    for node in ast.walk(definition):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == (
            "cute.arch.alloc_smem"
        ):
            size = node.args[1]
            assert isinstance(size, ast.Constant)
            total += size.value
    return total, 0


def _stage(source: str, **overrides: Any) -> tuple[str, bool]:
    definition = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(definition, ast.FunctionDef)
    arguments: dict[str, Any] = {
        "thread_block_dims": (32, 1, 1),
        "tensors": frozenset({"x", "out", "idx"}),
        "proven_disjoint_tensor_pairs": {
            frozenset(pair) for pair in (("x", "out"), ("idx", "out"))
        },
        "constexpr_values": {},
        "uniform_names": frozenset(),
        "footprint": _footprint,
        "smem_budget": 232448,
        "smem_per_sm": 233472,
        "declared_blocks": 2,
        "hinted_copies": False,
        **overrides,
    }
    hinted = stage_row_lookahead(definition, **arguments)
    return ast.unparse(definition), hinted


def test_the_rewrite_stages_the_next_trip() -> None:
    # The prologue copies the first trip's packet, each trip waits for its
    # copies, reads its slot and copies the next trip's packet under the
    # guard of the loop's range, and commits.
    code, hinted = _stage(_SOURCE)
    assert code == ast.unparse(ast.parse(_EXPECTED))
    assert not hinted


def test_a_hinted_packet_keeps_its_policy_where_the_copies_may() -> None:
    source = _SOURCE.replace(
        "a = cute.arch.load(", "a = _cute_load_nc_l2_evict_first_16b("
    )
    code, hinted = _stage(source, hinted_copies=True)
    assert hinted
    assert code.count("_cute_row_slot_copy16_evict_first(") == 2
    last = source.replace(
        "_cute_load_nc_l2_evict_first_16b(", "_cute_load_l2_evict_last("
    )
    code, hinted = _stage(last, hinted_copies=True)
    assert hinted
    assert code.count("_cute_row_slot_copy16_evict_last(") == 2
    # Where the copies may not carry it: plain copies, no SASS check.
    code, hinted = _stage(source, hinted_copies=False)
    assert not hinted
    assert code.count("_cute_row_slot_copy16(") == 2


def test_a_loop_with_a_start_and_a_step_stages_its_own_trips() -> None:
    # The prologue copies the first trip's packet (2), and each trip copies
    # the next one's (v + 3) under the guard of the loop's range.
    code, _ = _stage(
        _SOURCE.replace(
            "range(cutlass.Int32(0), cutlass.Int32(4))",
            "range(cutlass.Int32(2), cutlass.Int32(11), cutlass.Int32(3))",
        )
    )
    stride = "cutlass.Int32(x.layout.stride[0])"
    assert code.count(f"x.iterator + cutlass.Int32(cutlass.Int32(2)) * {stride}") == 1
    assert "if cutlass.Int32(v) + cutlass.Int32(3) < cutlass.Int32(11):" in code
    assert (
        code.count(
            f"x.iterator + cutlass.Int32(cutlass.Int32(v) + cutlass.Int32(3)) * {stride}"
        )
        == 1
    )
    assert "cutlass.Int32(v) + cutlass.Int32(1)" not in code


def test_each_thread_of_a_block_of_several_axes_owns_its_slots() -> None:
    # The slot base is the thread's linear index over every axis of the
    # launch block, and the buffer holds a slot of each packet per thread:
    # two packets of 4 x 8 x 2 threads, slot 1 at 64 x 16 bytes.
    source = _SOURCE.replace(
        "        acc = acc +",
        "        b = cute.arch.load(x.iterator + cutlass.Int32(row) * "
        "cutlass.Int32(x.layout.stride[0]) + tid * cutlass.Int32(8) + "
        "cutlass.Int32(256), ir.VectorType.get([8], cutlass.Uint16.mlir_type))\n"
        "        acc = acc +",
    )
    code, _ = _stage(source, thread_block_dims=(4, 8, 2))
    assert "alloc_smem(cutlass.Uint8, 2048, alignment=16)" in code
    assert (
        "_row_lookahead_slots = cutlass.Int32(_row_lookahead_smem.toint()) + "
        "(cutlass.Int32(cute.arch.thread_idx()[0]) + "
        "cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(4) + "
        "cutlass.Int32(cute.arch.thread_idx()[2]) * cutlass.Int32(32)) * "
        "cutlass.Int32(16)"
    ) in code
    assert "b = _cute_row_slot_load16(_row_lookahead_slots + cutlass.Int32(1024)" in (
        code
    )


def test_packets_the_loop_reads_at_one_address_stay_loads() -> None:
    # A second packet at an address every trip reads again (an operand such
    # as a weight) keeps its global load beside the staged one.
    source = _SOURCE.replace(
        "        acc = acc +",
        "        w = cute.arch.load(x.iterator + tid * cutlass.Int32(8), "
        "ir.VectorType.get([8], cutlass.Uint16.mlir_type))\n"
        "        acc = acc +",
    )
    code, _ = _stage(source)
    assert "w = cute.arch.load(x.iterator + tid * cutlass.Int32(8)" in code
    assert code.count("_cute_row_slot_copy16(") == 2
    assert "alloc_smem(cutlass.Uint8, 512," in code


def _replace(old: str, new: str) -> str:
    assert _SOURCE.count(old) == 1, old
    return _SOURCE.replace(old, new)


def test_a_packet_at_a_loop_name_fixed_over_the_loop_stays_a_load() -> None:
    # An address may name a binding of the loop body that does not depend
    # on the loop index (``row = 0``): that packet reads one address in every
    # trip, so it stays a load, and a loop with no other packet is no row
    # loop.
    fixed = _replace("        row = v\n", "        row = cutlass.Int32(0)\n")
    with pytest.raises(exc.InvalidConfig, match=re.escape(NO_ROW_LOOP)):
        _stage(fixed)
    # Nor does such a loop count beside the row loop, which stages; the
    # other loop keeps its load.
    store = "    (out.iterator + p).store(acc)\n"
    second = (
        "    for u in range(cutlass.Int32(0), cutlass.Int32(2)):\n"
        "        col = p\n"
        "        b = cute.arch.load(x.iterator + cutlass.Int32(col) * "
        "cutlass.Int32(x.layout.stride[1]) + tid * cutlass.Int32(8), "
        "ir.VectorType.get([8], cutlass.Uint16.mlir_type))\n"
        "        acc = acc + cutlass.Float32(b[0])\n"
    )
    code, _ = _stage(_replace(store, second + store))
    assert code.count("_cute_row_slot_copy16(") == 2
    assert "b = cute.arch.load(x.iterator + cutlass.Int32(col)" in code


def test_a_trip_whose_next_index_is_the_largest_int32_stages() -> None:
    # The largest last trip plus step the guard can compute: one trip, and
    # its guard is false.
    code, _ = _stage(
        _replace(
            _LOOP,
            "    for v in range(cutlass.Int32(2147483645), cutlass.Int32(2147483647), "
            "cutlass.Int32(2)):\n",
        )
    )
    assert "if cutlass.Int32(v) + cutlass.Int32(2) < cutlass.Int32(2147483647):" in code


def test_the_packed_calls_of_paired_lanes_write_no_memory() -> None:
    # ``pair_lane_math`` runs before this pass, and by default: a kernel whose
    # scalar lanes stage has to stage with paired ones.
    lanes = "(cutlass.Float32(a[0]), cutlass.Float32(a[1]))"
    for pair in (
        *(f"y, y_b = {helper}{lanes}" for helper in _LIBRARY_PAIRS.values()),
        f"y, y_b, scale, scale_b = {EXP_PAIR_HELPER}{lanes}",
    ):
        code, _ = _stage(_replace("        acc =", f"        {pair}\n        acc ="))
        assert pair in code
        assert "_cute_row_slot_copy16(" in code


_LOAD = "a = cute.arch.load("
_LOOP = "    for v in range(cutlass.Int32(0), cutlass.Int32(4)):\n"
_ADDRESS = "cutlass.Int32(row) * cutlass.Int32(x.layout.stride[0])"

# One axis: each case is one refusal of the pass, with the requirement its
# message names (the source edit, the pass's arguments, a fragment of the
# message).
_REFUSALS: list[tuple[str, str, dict[str, Any], str]] = [
    ("no_loop", _replace(_LOOP, "    if True:\n"), {}, "a top-level loop"),
    (
        "one_address",
        _replace(_ADDRESS, "cutlass.Int32(0)"),
        {},
        "at an address that changes from trip to trip",
    ),
    (
        "two_loops",
        _replace(
            "    (out.iterator + p).store(acc)\n",
            _SOURCE.split("    acc = cutlass.Float32(0.0)\n")[1],
        ),
        {},
        "exactly one top-level loop",
    ),
    (
        "dynamic_bound",
        _replace("cutlass.Int32(4)):", "rows):").replace("(x, out)", "(x, out, rows)"),
        {},
        "static integer bounds",
    ),
    ("no_trip", _replace("cutlass.Int32(4)):", "cutlass.Int32(0)):"), {}, "one trip"),
    (
        "zero_step",
        _replace("cutlass.Int32(4)):", "cutlass.Int32(4), cutlass.Int32(0)):"),
        {},
        "a positive step",
    ),
    (
        # One trip, whose index plus the step leaves Int32: the guard of the
        # next trip's copies would wrap and hold.
        "int32_overflow",
        _replace(
            _LOOP,
            "    for v in range(cutlass.Int32(2147483646), cutlass.Int32(2147483647), "
            "cutlass.Int32(2)):\n",
        ),
        {},
        "a loop whose last trip plus its step fits an Int32",
    ),
    (
        "int64_bounds",
        _replace(_LOOP, "    for v in range(cutlass.Int64(0), cutlass.Int64(4)):\n"),
        {},
        "bare or cutlass.Int32",
    ),
    (
        "early_exit",
        _replace(
            "        acc = acc +",
            "        if p > 3:\n            break\n        acc = acc +",
        ),
        {},
        "early exits",
    ),
    (
        "return",
        _replace(
            "        acc = acc +",
            "        if p > 3:\n            return\n        acc = acc +",
        ),
        {},
        "early exits",
    ),
    (
        "masked",
        _replace(
            "a = cute.arch.load(x.iterator",
            "a = _cute_load_v16b_if(x.iterator",
        ).replace(
            "tid * cutlass.Int32(8), ir.VectorType",
            "tid * cutlass.Int32(8), tid < 16, ir.VectorType",
        ),
        {},
        "unmasked packets",
    ),
    (
        "branch",
        _replace(
            "        a = cute.arch.load(",
            "        if p < 2:\n            a = cute.arch.load(",
        ),
        {},
        "unconditional statement",
    ),
    (
        "keywords",
        _replace("cutlass.Uint16.mlir_type))", "cutlass.Uint16.mlir_type), cop=hint)"),
        {},
        "keywords are cache hints",
    ),
    (
        "width",
        _replace("get([8], cutlass.Uint16", "get([4], cutlass.Uint16"),
        {},
        "16-byte packets",
    ),
    (
        "product",
        _replace(_ADDRESS, "cutlass.Int32(row) * cutlass.Int32(row)"),
        {},
        "the product",
    ),
    (
        "quotient",
        _replace(
            _ADDRESS, "cutlass.Int32(row) // 2 * cutlass.Int32(x.layout.stride[0])"
        ),
        {},
        "of the loop index",
    ),
    (
        "remainder",
        _replace(
            _ADDRESS, "cutlass.Int32(row) % 2 * cutlass.Int32(x.layout.stride[0])"
        ),
        {},
        "of the loop index",
    ),
    (
        "loaded_in_loop",
        _replace("        row = v\n", "        row = (idx.iterator + v).load()\n"),
        {},
        "the term",
    ),
    (
        "loaded_before_loop",
        _replace(
            "    p = cutlass.Int32(cute.arch.block_idx()[0])\n",
            "    p = (idx.iterator + cutlass.Int32(cute.arch.block_idx()[0])).load()\n",
        ),
        {},
        "the term",
    ),
    (
        "carried",
        _replace(_ADDRESS, "cutlass.Int32(acc) * cutlass.Int32(x.layout.stride[0])"),
        {},
        "not an index fixed over the loop",
    ),
    (
        "rebound_index",
        _replace("        row = v\n", "        row = v\n        v = v + 1\n"),
        {},
        "binds only as the loop's target",
    ),
    (
        "rebound_scalar",
        _replace(_ADDRESS, "cutlass.Int32(row) * cutlass.Int32(n)").replace(
            "        acc = acc +",
            "        if p > 0:\n            n = n + 1\n        acc = acc +",
        ),
        {"uniform_names": frozenset({"n"})},
        "n, which is not an index fixed over the loop",
    ),
    (
        "bound_after_use",
        _replace("        row = v\n", "").replace(
            "        acc = acc +", "        row = v\n        acc = acc +"
        ),
        {},
        "row, bound in the loop after its use",
    ),
    (
        "written",
        _replace(
            "    (out.iterator + p).store(acc)", "    (x.iterator + p).store(acc)"
        ),
        {},
        "read-only",
    ),
    (
        "maybe_aliased",
        _SOURCE,
        {"proven_disjoint_tensor_pairs": set()},
        "read-only",
    ),
    (
        "unnamed_write",
        _replace(
            "    (out.iterator + p).store(acc)\n",
            "    (out.iterator + p).store(acc)\n    _opaque_helper(x.iterator)\n",
        ),
        {},
        "may write memory it does not name",
    ),
    (
        "other_copies",
        _replace(_LOOP, "    cute.arch.cp_async_commit_group()\n" + _LOOP),
        {},
        "other cp.async",
    ),
    (
        "dependent_launch_wait",
        _replace(
            "        row = v\n",
            "        cute.arch.griddepcontrol_wait()\n        row = v\n",
        ),
        {},
        "programmatic-dependent-launch wait",
    ),
    (
        "kernel_dependent_launch_wait",
        _replace(
            "    acc = cutlass.Float32(0.0)\n",
            "    cute.arch.griddepcontrol_wait()\n    acc = cutlass.Float32(0.0)\n",
        ),
        {},
        "programmatic-dependent-launch wait (cute_pdl)",
    ),
    (
        "unknown_block",
        _SOURCE,
        {"thread_block_dims": None},
        "launch block of known size",
    ),
    (
        "budget",
        _replace(
            _LOOP,
            "    big = cute.arch.alloc_smem(cutlass.Uint8, 232000, alignment=16)\n"
            + _LOOP,
        ),
        {},
        "per-block maximum",
    ),
    (
        "occupancy",
        _replace(
            _LOOP,
            "    big = cute.arch.alloc_smem(cutlass.Uint8, 77000, alignment=16)\n"
            + _LOOP,
        ),
        {"declared_blocks": 3},
        "3 CTAs per SM",
    ),
]


@pytest.mark.parametrize(
    ("source", "arguments", "message"),
    [case[1:] for case in _REFUSALS],
    ids=[case[0] for case in _REFUSALS],
)
def test_each_refusal_names_its_requirement(
    source: str, arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(exc.InvalidConfig, match=re.escape(message)) as raised:
        _stage(source, **arguments)
    assert str(raised.value).startswith(f"{KEY}=1 requires ")


def test_the_occupancy_case_fits_at_two_blocks() -> None:
    # The occupancy refusal above is the declared count's: at two CTAs per
    # SM the same kernel stages.
    code, _ = _stage(
        _replace(
            _LOOP,
            "    big = cute.arch.alloc_smem(cutlass.Uint8, 77000, alignment=16)\n"
            + _LOOP,
        )
    )
    assert "_cute_row_slot_load16(" in code


# -- the config-level conditions -----------------------------------------------


def _spec(**facts: Any) -> Any:
    return SimpleNamespace(
        **{
            "target_device_capability": (10, 3),
            "matmul_facts": (),
            "allowed_pid_types": ("flat", "persistent_blocked"),
            "has_explicit_pdl": False,
            **facts,
        }
    )


@pytest.mark.parametrize(
    ("facts", "config", "message"),
    [
        ({"target_device_capability": (7, 5)}, {}, "a target with cp.async"),
        ({"matmul_facts": ("mm",)}, {}, "a kernel without a matmul"),
        ({}, {"pid_type": "persistent_blocked"}, "pid_type='flat'"),
        ({"has_explicit_pdl": True}, {}, "hl.pdl_* markers"),
        ({}, {"cute_min_blocks_per_mp": 1}, "cute_min_blocks_per_mp of at least 2"),
        ({}, {"cute_min_blocks_per_mp": None}, "cute_min_blocks_per_mp of at least 2"),
    ],
)
def test_the_config_level_refusals(
    facts: dict[str, Any], config: dict[str, object], message: str
) -> None:
    reason = row_lookahead_config_refusal(
        _spec(**facts), {"cute_min_blocks_per_mp": 2, **config}
    )
    assert reason is not None
    assert message in reason
    # Without the fact or the value, nothing is missing.
    assert row_lookahead_config_refusal(_spec(), {"cute_min_blocks_per_mp": 2}) is None


# -- kernels -------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def row_sums(
    x_m: torch.Tensor,
    y_m: torch.Tensor,
    x_t: torch.Tensor,
    y_t: torch.Tensor,
    tail: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Program p of P walks rows p, p + P, ...: x_m [V, P, 8, T] holds column
    # 8 t + e of row v * P + p at [v, p, e, t] (the eight columns of a thread
    # in one 16-byte packet); the ``tail`` rows past V * P are the tail views
    # x_t [R, 8, T] (R >= tail), row V * P + p of program p < tail.
    visits, programs, _, lanes = x_m.size()
    out = torch.empty(
        (visits * programs + tail, lanes), dtype=torch.float32, device=x_m.device
    )
    part = torch.empty((programs, lanes), dtype=torch.float32, device=x_m.device)
    for t, p in hl.tile([lanes, programs], block_size=[lanes, 1]):
        acc = hl.zeros([t, p], dtype=torch.float32)
        for v in hl.grid(visits):
            s = hl.zeros([t, p], dtype=torch.float32)
            for e in hl.static_range(8):
                s = s + x_m[v, p, e, t].float().T * y_m[v, p, e, t].float().T
            out[p.index[None, :] + v * programs, t.index[:, None]] = s
            acc = acc + s
        live = (p.index < tail)[None, :]
        s = hl.zeros([t, p], dtype=torch.float32)
        for e in hl.static_range(8):
            xv = hl.load(x_t, [p.index, e, t], extra_mask=(p.index < tail)[:, None])
            yv = hl.load(y_t, [p.index, e, t], extra_mask=(p.index < tail)[:, None])
            s = s + xv.float().T * yv.float().T
        hl.store(
            out,
            [p.index[None, :] + visits * programs, t.index[:, None]],
            s,
            extra_mask=live,
        )
        part[p, t] = (acc + s).T
    return out, part


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def row_sums_into(x_m: torch.Tensor, out: torch.Tensor) -> None:
    # The visit loop of ``row_sums`` storing into an argument that shares
    # ``x_m``'s storage: a store may write what the loop reads.
    visits, programs, _, lanes = x_m.size()
    for t, p in hl.tile([lanes, programs], block_size=[lanes, 1]):
        for v in hl.grid(visits):
            s = hl.zeros([t, p], dtype=torch.float32)
            for e in hl.static_range(8):
                s = s + x_m[v, p, e, t].float().T
            out[p.index[None, :] + v * programs, t.index[:, None]] = s.to(
                torch.bfloat16
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def pointwise(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + 1
    return out


LANES = 32


def _row_views(
    rows: int, programs: int, device: object = None, seed: int = 0
) -> tuple[Any, ...]:
    columns = 8 * LANES
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, columns, generator=generator).to(torch.bfloat16)
    y = torch.randn(rows, columns, generator=generator).to(torch.bfloat16)
    visits = rows // programs
    tail = rows - visits * programs

    def split(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.to(device)
        main = t.as_strided(
            (visits, programs, 8, LANES), (programs * columns, columns, 1, 8), 0
        )
        # One row at least: a call without a tail reads none of it.
        rest = t[visits * programs :] if tail else t[:1]
        return main, rest.view(-1, LANES, 8).permute(0, 2, 1)

    x_m, x_t = split(x)
    y_m, y_t = split(y)
    return x_m, y_m, x_t, y_t, tail


# The device cases (rows, programs), each rendered on CPU first
# (``test_each_device_case_renders_the_staged_loop``), so that a device has
# only to run them: the smallest form the key takes, two programs of two
# rows (fewer rows leave at most one trip, and one program leaves the loop
# no packet: ``test_a_loop_without_a_packet_at_a_changing_address_is_refused``);
# whole visits without a tail, four trips of which the middle two both read
# copies issued in the loop and issue the next trip's; and three trips then a
# short last visit, a tail of two rows.
DEVICE_CASES = [(4, 2), (16, 4), (14, 4)]
# And one device case (rows, programs, the load slots' policy) of hinted
# copies: whole visits whose packets are read-only loads with the evict-first
# L2 policy, so that each copy takes that policy where the fixed descriptors
# are validated (SM103, CUDA 13) and the launcher can verify the hinted
# encoding (a disassembler runs), and is plain elsewhere
# (``test_the_hinted_device_case_copies_evict_first``).
HINTED_DEVICE_CASE = (16, 4, "nc_l2_first")
NO_ROW_LOOP = (
    f"{KEY}=1 requires a top-level loop of the kernel that reads a 16-byte "
    "packet at an address that changes from trip to trip"
)


@functools.cache
def _row_bound(rows: int, programs: int) -> BoundKernel[Any]:
    with _cuda13(), cpu_render_target(GB300):
        return cpu_bind(
            row_sums, _row_views(rows, programs), capability=(10, 3), num_sm=152
        )


def _bound() -> BoundKernel[Any]:
    return _row_bound(40, 16)


def _config(bound: BoundKernel[Any], **values: object) -> helion.Config:
    base = dict(bound.config_spec.default_config())
    with _cuda13():
        return bound.config_spec.normalized_config(helion.Config(**{**base, **values}))


def _render(
    bound: BoundKernel[Any], config: helion.Config, *, hinted: bool = False
) -> str:
    with (
        _cuda13(),
        patch(HINTED, return_value=hinted),
        cpu_render_target(GB300, reduction_smem_budget_bytes=232448),
    ):
        return bound.to_code(config)


_LOOKAHEAD_NAMES = ("_row_lookahead_", "_cute_row_slot_", "cp_async_")


def _is_lookahead(statement: ast.stmt) -> bool:
    """A statement the rewrite adds: a copy, a commit or wait, a binding of
    the buffer, or the guard around the next trip's copies."""
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        name = ast.unparse(statement.value.func)
        return "cp_async_" in name or name.startswith("_cute_row_slot_copy16")
    if isinstance(statement, ast.Assign):
        return ast.unparse(statement.targets[0]).startswith("_row_lookahead_")
    return (
        isinstance(statement, ast.If)
        and not statement.orelse
        and all(_is_lookahead(inner) for inner in statement.body)
    )


def _undo(code: str, plain: str) -> str:
    """``code`` with the lookahead taken out: its statements dropped, each
    slot read given back the load of the same target in ``plain``, the
    helpers' imports and the launch bound's line left out, unparsed."""
    loads = {
        statement.targets[0].id: statement.value
        for statement in ast.walk(ast.parse(plain))
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id.startswith("_helion_literal_vec_")
    }

    class Undo(ast.NodeTransformer):
        def generic_visit(self, node: ast.AST) -> ast.AST:
            for field in ("body", "orelse"):
                statements = getattr(node, field, None)
                if isinstance(statements, list):
                    statements[:] = [s for s in statements if not _is_lookahead(s)]
            return super().generic_visit(node)

        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            if "_cute_row_slot_load16(" in ast.unparse(node.value):
                target = node.targets[0]
                assert isinstance(target, ast.Name)
                node.value = loads[target.id]
            return node

    module = ast.parse(code)
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, (ast.ImportFrom, ast.Assign))
            and any(
                marker in ast.unparse(node)
                for marker in (
                    "row_lookahead_runtime",
                    "_helion_cute_min_blocks_per_mp",
                )
            )
        )
    ]
    return ast.unparse(ast.fix_missing_locations(Undo().visit(module)))


def _plain_dump(plain: str) -> str:
    module = ast.parse(plain)
    module.body = [
        node
        for node in module.body
        if not (
            isinstance(node, ast.Assign)
            and "_helion_cute_min_blocks_per_mp" in ast.unparse(node)
        )
    ]
    return ast.unparse(module)


# -- normalization and the search ----------------------------------------------


def test_the_key_is_a_cute_config_option() -> None:
    assert helion.Config(**{KEY: 1}).cute_row_lookahead_stages == 1
    assert helion.Config().cute_row_lookahead_stages == 0
    assert CuteBackend().supports_config_key(KEY)
    assert not TritonBackend().supports_config_key(KEY)


def test_no_search_samples_the_key() -> None:
    spec = _bound().config_spec
    assert KEY not in spec._flat_fields()
    assert all(row[0] != KEY for row in spec.structural_fingerprint())
    assert KEY not in spec.default_config().config
    assert not any(KEY in seed.config for seed in spec.compiler_seed_configs)
    generation = spec.create_config_generation()
    assert KEY not in generation.unflatten(generation.default_flat()).config
    assert all(KEY not in generation.random_config().config for _ in range(16))
    assert KEY not in _config(_bound()).config


@pytest.mark.parametrize("value", [2, -1, True, "1", 1.0])
def test_other_values_are_refused_or_dropped(value: object) -> None:
    spec = _bound().config_spec
    config = {**ON, KEY: value}
    with _cuda13(), pytest.raises(exc.InvalidConfig, match=KEY):
        spec.normalize(dict(config))
    repaired = dict(config)
    with _cuda13():
        spec.normalize(repaired, _fix_invalid=True)
    assert KEY not in repaired


def test_zero_normalizes_to_the_absent_key() -> None:
    bound = _bound()
    assert _config(bound, **{KEY: 0}) == _config(bound)


def test_a_config_without_the_launch_bound_is_refused() -> None:
    spec = _bound().config_spec
    base = dict(spec.default_config())
    for blocks in (0, 1):
        with (
            _cuda13(),
            pytest.raises(
                exc.InvalidConfig, match="cute_min_blocks_per_mp of at least 2"
            ),
        ):
            spec.normalize({**base, KEY: 1, "cute_min_blocks_per_mp": blocks})
    assert _config(_bound(), **ON).config[KEY] == 1


def test_a_config_saved_before_the_key_loads_as_before() -> None:
    # A config of the kernel as a search saved it before the key existed
    # (no key) normalizes to itself and renders what it rendered; with the
    # key it round-trips through JSON.
    bound = _bound()
    saved = _config(bound, cute_min_blocks_per_mp=2)
    assert KEY not in saved.config
    assert _config(bound, **saved.config) == saved
    keyed = _config(bound, **ON)
    assert helion.Config.from_json(keyed.to_json()) == keyed
    assert _config(bound, **helion.Config.from_json(keyed.to_json()).config) == keyed


def test_a_pin_rides_every_candidate_into_the_selection() -> None:
    bound = _bound()
    spec = bound.config_spec
    with _cuda13():
        generation = spec.create_config_generation(overrides=ON)
        candidates = [generation.unflatten(generation.default_flat())]
        candidates += [generation.random_config() for _ in range(16)]
        # A seed whose packets carry an L1 priority (a plain copy) and
        # which the selection's simplification asks about.
        donor = _config(bound, load_eviction_policies=["last"])
        transferred = generation.transfer_seed(donor)
        assert transferred is not None
        candidates.append(transferred[1])
        for config in candidates:
            assert config.config[KEY] == 1
            assert config.config["cute_min_blocks_per_mp"] == 2
            assert spec.normalized_config(config) == config
    selected = candidates[-1]
    code = _render(bound, selected)
    assert code.count("_cute_row_slot_load16(") == 2
    asked: list[helion.Config] = []

    def same_source(candidate: helion.Config) -> bool:
        asked.append(candidate)
        try:
            return _render(bound, candidate) == code
        except exc.InvalidConfig:
            return False

    simplified = CuteBackend().simplified_selected_config(spec, selected, same_source)
    assert asked
    assert simplified.config[KEY] == 1
    assert bound._unsearched_config(selected).config[KEY] == 1


def test_a_seed_carries_no_value_into_a_search() -> None:
    spec = _bound().config_spec
    with _cuda13():
        transferred = spec.create_config_generation().transfer_seed(
            _config(_bound(), **ON)
        )
    assert transferred is not None
    assert KEY not in transferred[1].config


def test_a_proposal_goes_without_the_key_unless_the_overrides_name_it() -> None:
    bound = _bound()
    spec = bound.config_spec
    proposal = _config(bound, **ON)
    with _cuda13():
        admitted, returned = spec.search_proposal(proposal, {})
        assert returned == (KEY,)
        assert KEY not in admitted.config
        kept, returned = spec.search_proposal(proposal, ON)
    assert returned == ()
    assert kept.config[KEY] == 1


def test_a_spec_no_kernel_filled_in_refuses_the_key() -> None:
    # Without a target there is no cp.async to copy with.  (Named: a spec
    # given none takes the visible device's capability.)
    with pytest.raises(exc.InvalidConfig, match="a target with cp.async"):
        ConfigSpec(backend=CuteBackend(), target_device_capability=None).normalize(
            {**ON}
        )


# -- renders -------------------------------------------------------------------


def test_without_the_key_the_render_is_unchanged() -> None:
    bound = _bound()
    plain = _render(bound, _config(bound, cute_min_blocks_per_mp=2))
    assert plain == _render(bound, _config(bound, cute_min_blocks_per_mp=2, **{KEY: 0}))
    assert not any(name in plain for name in _LOOKAHEAD_NAMES)


def test_the_visit_loop_reads_its_packets_from_the_slots() -> None:
    bound = _bound()
    plain = _render(bound, _config(bound, cute_min_blocks_per_mp=2))
    code = _render(bound, _config(bound, **ON))
    # Two packets of 32 threads: 1024 bytes, slot 1 at 512.
    assert "cute.arch.alloc_smem(cutlass.Uint8, 1024, alignment=16)" in code
    assert code.count("_cute_row_slot_load16(") == 2
    assert "_cute_row_slot_load16(_row_lookahead_slots + cutlass.Int32(512)" in code
    # Two prologue copies of trip 0, two copies of the next trip in the loop.
    assert code.count("_cute_row_slot_copy16(") == 4
    assert code.count("x_m.iterator + cutlass.Int32(cutlass.Int32(0)) *") == 1
    assert (
        "if cutlass.Int32(tile_offset_2) + cutlass.Int32(1) < cutlass.Int32(2):" in code
    )
    assert code.count("cute.arch.cp_async_commit_group()") == 2
    assert code.count("cute.arch.cp_async_wait_group(0)") == 1
    module = ast.parse(code)
    kernel = next(n for n in module.body if isinstance(n, ast.FunctionDef))
    loop = next(n for n in kernel.body if isinstance(n, ast.For))
    assert ast.unparse(loop.body[0]) == "cute.arch.cp_async_wait_group(0)"
    # The tail visit after the loop keeps its masked element loads.
    tail = ast.unparse(
        ast.Module(body=kernel.body[kernel.body.index(loop) + 1 :], type_ignores=[])
    )
    assert "x_t.iterator" in tail
    assert "_cute_row_slot" not in tail
    assert "_helion_cute_min_blocks_per_mp = 2" in code
    assert "_helion_cute_sass_checks" not in code
    # Taken out again, the lookahead leaves the plain render.
    assert _undo(code, plain) == _plain_dump(plain)


@pytest.mark.parametrize(("rows", "programs"), DEVICE_CASES)
def test_each_device_case_renders_the_staged_loop(rows: int, programs: int) -> None:
    # What the device test asserts of its renders, here for the GB300 target:
    # the keyed config stages the visit loop's two packets (trip 0's copies
    # before the loop, the next trip's under the guard on the visit count),
    # the plain one stages nothing, and nothing else differs.
    bound = _row_bound(rows, programs)
    plain = _render(bound, _config(bound, cute_min_blocks_per_mp=2))
    code = _render(bound, _config(bound, **ON))
    assert not any(name in plain for name in _LOOKAHEAD_NAMES)
    assert code.count("_cute_row_slot_load16(") == 2
    assert code.count("_cute_row_slot_copy16(") == 4
    visits = rows // programs
    assert (
        "if cutlass.Int32(tile_offset_2) + cutlass.Int32(1) < "
        f"cutlass.Int32({visits}):" in code
    )
    assert _undo(code, plain) == _plain_dump(plain)


def test_the_hinted_device_case_copies_evict_first() -> None:
    # What the device test asserts of its hinted case where the hinted
    # encoding can be verified, here for the GB300 target: each of the four
    # copies (trip 0's two before the loop, the next trip's two under the
    # guard on the visit count) is the evict-first one, the loop reads its two
    # packets from the slots, and the kernel declares the SASS check that the
    # launcher runs before its first launch.  The same config without the key
    # reads the packets with evict-first loads and declares no check; where the
    # encoding cannot be verified, the copies are plain and nothing is declared.
    rows, programs, policy = HINTED_DEVICE_CASE
    bound = _row_bound(rows, programs)
    slots = len(bound.config_spec.default_config().config["load_eviction_policies"])
    policies = [policy] * slots
    keyed = _config(bound, load_eviction_policies=policies, **ON)
    code = _render(bound, keyed, hinted=True)
    assert code.count("_cute_row_slot_copy16_evict_first(") == 4
    assert "_cute_row_slot_copy16(" not in code
    assert code.count("_cute_row_slot_load16(") == 2
    assert (
        "if cutlass.Int32(tile_offset_2) + cutlass.Int32(1) < "
        f"cutlass.Int32({rows // programs}):" in code
    )
    assert code.count(HINTED_CHECK) == 1
    unkeyed = _render(
        bound,
        _config(bound, cute_min_blocks_per_mp=2, load_eviction_policies=policies),
        hinted=True,
    )
    assert unkeyed.count("_cute_load_nc_l2_evict_first_16b(x_m.iterator") == 1
    assert not any(name in unkeyed for name in _LOOKAHEAD_NAMES)
    assert "_helion_cute_sass_checks" not in unkeyed
    plain = _render(bound, keyed, hinted=False)
    assert plain.count("_cute_row_slot_copy16(") == 4
    assert "_cute_row_slot_copy16_evict_first(" not in plain
    assert "_helion_cute_sass_checks" not in plain


@pytest.mark.parametrize(
    ("rows", "programs"),
    # One program walking two rows, one program of one row, and two programs
    # of one row each.
    [(2, 1), (1, 1), (2, 2)],
)
def test_a_loop_without_a_packet_at_a_changing_address_is_refused(
    rows: int, programs: int
) -> None:
    # A dim of size 1 (one program, or one visit) is indexed by a literal 0
    # that comes before the element literal in each address of the visit
    # loop's loads, and ``literal_offset_loads`` merges the loads of an
    # address along its first literal: the eight element loads of a packet
    # stay unmerged, and the loop reads no 16-byte packet.  With one visit
    # the loop also runs one trip, at addresses its index does not reach.
    bound = _row_bound(rows, programs)
    plain = _render(bound, _config(bound, cute_min_blocks_per_mp=2))
    assert "_helion_literal_vec_" not in plain
    assert plain.count("= (x_m.iterator + ") == 8
    for dim, size in enumerate((rows // programs, programs)):
        folded = f"cutlass.Int32(0) * cutlass.Int32(x_m.layout.stride[{dim}])"
        assert (folded in plain) == (size == 1)
    with pytest.raises(exc.InvalidConfig, match=re.escape(NO_ROW_LOOP)):
        _render(bound, _config(bound, **ON))


@pytest.mark.parametrize(
    ("policy", "helper"),
    # Each load form the packets take under ``load_eviction_policies``: the
    # noncoherent and L2-policy helpers, the streaming operator, and an L1
    # priority alone, which a copy that bypasses L1 drops.
    [
        ("nc_l2_first", "_cute_row_slot_copy16_evict_first"),
        ("l1_l2_first", "_cute_row_slot_copy16_evict_first"),
        ("l2_last", "_cute_row_slot_copy16_evict_last"),
        ("l1_l2_last", "_cute_row_slot_copy16_evict_last"),
        ("streaming", "_cute_row_slot_copy16_evict_first"),
        ("last", None),
    ],
)
def test_a_hinted_load_gives_its_copies_its_l2_policy(
    policy: str, helper: str | None
) -> None:
    bound = _bound()
    slots = len(bound.config_spec.default_config().config["load_eviction_policies"])
    config = _config(bound, load_eviction_policies=[policy] * slots, **ON)
    plain = _render(bound, config, hinted=False)
    code = _render(bound, config, hinted=True)
    if helper is None:
        assert code == plain
    else:
        assert code.count(f"{helper}(") == 4
        assert HINTED_CHECK in code
    # Where the launcher cannot verify the hinted encoding: plain copies.
    assert plain.count("_cute_row_slot_copy16(") == 4
    assert "_helion_cute_sass_checks" not in plain


def test_a_target_without_the_descriptors_copies_plain() -> None:
    with _cuda13(), patch(HINTED, return_value=True), cpu_render_target():
        bound = cpu_bind(row_sums, _row_views(40, 16), capability=(10, 0))
        base = dict(bound.config_spec.default_config())
        slots = len(base["load_eviction_policies"])
        code = bound.to_code(
            helion.Config(
                **{**base, **ON, "load_eviction_policies": ["nc_l2_first"] * slots}
            )
        )
    assert code.count("_cute_row_slot_copy16(") == 4
    assert "_helion_cute_sass_checks" not in code


def test_a_loop_whose_stores_may_reach_its_packets_is_refused() -> None:
    x_m = _row_views(32, 16)[0]
    rows = torch.as_strided(x_m, (32, LANES), (8 * LANES, 1), 0)
    with _cuda13(), cpu_render_target(GB300):
        bound = cpu_bind(
            row_sums_into,
            (x_m, rows),
            capability=(10, 3),
            num_sm=152,
        )
        plain = bound.to_code(helion.Config(**dict(bound.config_spec.default_config())))
        base = dict(bound.config_spec.default_config())
        with pytest.raises(exc.InvalidConfig, match="read-only for the whole kernel"):
            bound.to_code(helion.Config(**{**base, **ON}))
    # The loop does read a packet of x_m at a changing address.
    assert "_helion_literal_vec_1 = cute.arch.load(x_m.iterator" in plain


def test_a_kernel_without_a_row_loop_is_refused() -> None:
    with _cuda13(), cpu_render_target(GB300):
        bound = cpu_bind(
            pointwise, (torch.empty(64, 64),), capability=(10, 3), num_sm=152
        )
        base = dict(bound.config_spec.default_config())
        with pytest.raises(exc.InvalidConfig, match="a top-level loop of the kernel"):
            bound.to_code(helion.Config(**{**base, **ON}))


def test_a_dependent_launch_is_refused() -> None:
    # ``cute_pdl`` waits at the kernel's entry: refused with that reason,
    # not as a write the effects proof cannot name.
    bound = _bound()
    config = _config(bound, cute_pdl=True, **ON)
    assert config.config["cute_pdl"] is True
    with pytest.raises(
        exc.InvalidConfig,
        match=re.escape("programmatic-dependent-launch wait (cute_pdl)"),
    ):
        _render(bound, config)


# -- the offline compile -------------------------------------------------------


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(
    ("policy", "hinted"),
    # Plain packets and plain copies; read-only packets and hinted copies.
    [("", False), ("nc_l2_first", True)],
)
def test_the_lookahead_assembles_for_sm103(
    tmp_path: Path, policy: str, hinted: bool
) -> None:
    from helion._testing import cute_offline
    from helion._testing.cute_epilogue import gb300_render_target
    from helion.runtime.cute import sass_check

    bound = _bound()
    slots = len(bound.config_spec.default_config().config["load_eviction_policies"])
    config = _config(bound, load_eviction_policies=[policy] * slots, **ON)
    source = tmp_path / "row_sums.py"
    source.write_text(_render(bound, config, hinted=hinted))
    dump = tmp_path / "ptx"
    with _cuda13():
        (cubin,) = cute_offline.offline_cubins(
            source,
            "row_sums",
            _row_views(40, 16),
            target=gb300_render_target,
            arch="sm_103a",
            num_sm=152,
            ptx_dir=dump,
        )
    ptx = "\n".join(path.read_text() for path in dump.glob("*.ptx"))
    # The compiler may unroll the two trips: the prologue's two copies and
    # one commit, then per trip a wait, two slot reads, and a commit (the
    # last trip's guard false: no copy).
    copies = re.findall(r"\bcp\.async\.cg\.shared\.global[^\s]*", ptx)
    hint = ".L2::cache_hint" if hinted else ""
    assert set(copies) == {f"cp.async.cg.shared.global{hint}"}
    assert len(copies) >= 4
    assert len(re.findall(r"\bcp\.async\.commit_group", ptx)) >= 2
    assert len(re.findall(r"\bcp\.async\.wait_group\s+0;", ptx)) >= 1
    assert len(re.findall(r"\bld\.shared\.v4\.b32", ptx)) >= 2
    # No 16-byte global load of the inputs is left.
    assert not re.findall(r"\bld\.global[^;]*\.v4\.", ptx)
    if sass_check.cutedsl_compat.nvdisasm_path() is None:
        return
    sass = sass_check.disassemble(cubin)
    assert len(re.findall(r"\bLDGSTS\.", sass)) == len(copies)
    assert len(re.findall(r"\bLDS\.128\b", sass)) >= 2
    assert "DEPBAR" in sass
    # The hinted copies name the evict-first descriptor (its high word in a
    # uniform register); the plain ones the default one.
    assert (f"{L2_EVICT_FIRST_POLICY >> 32:#x}" in sass) == hinted
    if hinted:
        producer = sass_check.assembler(cubin)
        assert producer in sass_check._KEEP_UNIFORM_ADDRESSES, (
            f"{producer} has to show that hinted copies keep their uniform registers: "
            "until then a search loses the configs whose kernels have such copies"
        )
        assert sass_check.hinted_cp_async_misencoding(sass, producer) is None


# -- on a device ---------------------------------------------------------------


@pytest.mark.cuda
@skipIfNotCUDA()
# The cases and why each, with their renders checked on CPU: ``DEVICE_CASES``
# (default load policies) and ``HINTED_DEVICE_CASE``.
@pytest.mark.parametrize(
    ("rows", "programs", "policy"),
    [
        *(pytest.param(r, p, "", id=f"{r}-{p}") for r, p in DEVICE_CASES),
        pytest.param(*HINTED_DEVICE_CASE, id="-".join(map(str, HINTED_DEVICE_CASE))),
    ],
)
def test_the_outputs_are_bitwise_those_without_the_key(
    rows: int,
    programs: int,
    policy: str,
    record_property: Callable[[str, object], None],
) -> None:
    args = _row_views(rows, programs, DEVICE, seed=rows)
    bound = row_sums.bind(args)
    spec = bound.config_spec
    base = dict(spec.default_config())
    hinted = False
    if policy:
        base["load_eviction_policies"] = [policy] * len(base["load_eviction_policies"])
        # The copies take the loads' evict-first policy where the descriptors
        # are validated and the launcher can verify the hinted encoding, and
        # are plain elsewhere; the junit report says which this device ran.
        hinted = (
            cutedsl_compat.fixed_l2_evict_last_store_policy_supported(
                spec.target_device_capability, torch.version.cuda
            )
            and cutedsl_compat.hinted_cp_async_available()
        )
        record_property("lookahead_copies", "hinted" if hinted else "plain")
    results = {}
    for name, values in (("plain", {"cute_min_blocks_per_mp": 2}), ("lookahead", ON)):
        config = spec.normalized_config(helion.Config(**{**base, **values}))
        # The config with the key runs the staged loop, its copies hinted
        # (and its SASS verified at the first launch) or plain as above.
        code = bound.to_code(config)
        staged = "_cute_row_slot_load16(" in code
        assert staged == (name == "lookahead")
        if staged:
            assert ("_cute_row_slot_copy16_evict_first(" in code) == hinted
            assert ("_cute_row_slot_copy16(" in code) == (not hinted)
        assert (HINTED_CHECK in code) == (staged and hinted)
        out, part = bound.compile_config(config)(*args)
        torch.cuda.synchronize()
        results[name] = (out.view(torch.int32).clone(), part.view(torch.int32).clone())
    assert torch.equal(results["lookahead"][0], results["plain"][0])
    assert torch.equal(results["lookahead"][1], results["plain"][1])
    # And the plain kernel computes the sums.
    x_m, y_m, x_t, y_t, tail = args
    visits = rows // programs
    full = (x_m.float() * y_m.float()).sum(2).reshape(visits * programs, LANES)
    rest = (x_t.float() * y_t.float()).sum(1)[:tail]
    torch.testing.assert_close(
        results["plain"][0].view(torch.float32),
        torch.cat([full, rest]),
        rtol=1e-5,
        atol=1e-5,
    )
