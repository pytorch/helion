"""The lane split's register stash holds one scalar per lane, nothing else.

A lane loop that runs an operation once per lane (a matrix product, a
reduction across threads) ahead of a reduction over the lanes is split around
that operation: its region runs once, and each value the later sweeps read is
kept in ``_lane_stash_<n>_<name>``, one register slot per lane.  A slot is a
scalar of the DSL.  The accumulator fragment of a universal MMA is a value of
that region which the statements after it read (they copy it to shared
memory), and so was written to a slot: the DSL then failed the kernel with
``ValueError: unsupported data type`` when it was compiled for a device.  The
split now refuses a stashed value that the loop shows to be no scalar, by
name.  The rule is tested on lane loops built by hand, one per kind of value,
and on a kernel rendered on CPU for a B200.
"""

from __future__ import annotations

import ast
import re
from types import SimpleNamespace

import pytest
import torch

import helion
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _lane_reduce_marker_expr
from helion._compiler.cute.lane_loops.split import _non_scalar_lane_value
from helion._compiler.cute.lane_loops.split import split_lane_loop_reductions
from helion._testing import default_cute_mma_support
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_COLLECTIVE = (
    "_cute_grouped_reduce_shared_two_stage(cutlass.Float32(lane + 1), 'sum', "
    "cutlass.Float32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), "
    "pre=1, group_span=64, group_count=1)"
)
_RENAMES = {"acc_1": "acc", "mma_result": "acc", "acc": "acc"}


def _lane_loop(
    in_loop: str, read: str = "cutlass.Float32(0)", setup: str = "", after: str = ""
) -> ast.For:
    """matmul_layernorm's shape: a collective K loop re-derives the per-lane
    ``acc`` that the reduction over the lane axis consumes.  ``in_loop`` holds
    statements of the K loop that write one more value, ``setup`` and ``after``
    statements ahead of the loop and behind it, and ``read`` is an expression
    of the store behind the reduction."""
    marker = _lane_reduce_marker_expr(
        "acc", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
    )
    k_loop = "".join(f"    {line}\n" for line in in_loop.splitlines())
    source = (
        "acc = cutlass.Float32(0.0)\n"
        f"{setup}\n"
        "for step in range(2):\n"
        "    acc_copy = acc\n"
        f"    partial = {_COLLECTIVE}\n"
        f"{k_loop}"
        "    acc_1 = acc_copy + partial\n"
        f"{after}\n"
        f"reduced = {marker}\n"
        f"(out.iterator + lane).store(acc - reduced + {read})"
    )
    return _create_lane_loop("lane", 8, list(ast.parse(source).body))


def _lower(loop: ast.For) -> str:
    lowered = split_lane_loop_reductions([loop], rename_groups=_RENAMES)
    return ast.unparse(ast.Module(body=lowered, type_ignores=[]))


# One case per kind of value the generated code binds in a lane loop that is
# not a scalar, and per sign of it the rule reads: how the name is bound (a
# tensor constructor, a method that makes a fragment or a partition, a
# display), how it is used (an index, an attribute, an iteration), and which
# call takes it (``cute.gemm``, ``cute.size``).  The first is the universal
# MMA's own shape: the K loop fills the fragment, and the statements behind it
# copy the fragment to shared memory and read the thread's element back.
_NON_SCALARS = {
    "accumulator_fragment": SimpleNamespace(
        loop=_lane_loop(
            "acc_frag[0] = partial\ncute.gemm(tiled_mma, acc_frag, r_a, r_b, acc_frag)",
            setup=(
                "acc_frag = cute.make_rmem_tensor(4, cutlass.Float32)\n"
                "c_smem = cute.make_tensor(c_buffer, c_layout)"
            ),
            after=(
                "t_c = thr_mma.partition_C(c_smem)\n"
                "t_c[0] = acc_frag[0]\n"
                "mma_result = c_smem[lane]"
            ),
        ),
        name="acc_frag",
        kind="the accumulator fragment of a matrix product",
    ),
    "register_fragment": SimpleNamespace(
        loop=_lane_loop(
            "kept = cute.make_rmem_tensor(1, cutlass.Float32)\nkept[0] = partial",
            "kept[0]",
        ),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    "partition": SimpleNamespace(
        loop=_lane_loop(
            "kept = thr_mma.partition_C(c_smem)", "cutlass.Float32(cute.size(kept))"
        ),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    "sized": SimpleNamespace(
        loop=_lane_loop("kept = packet_of(partial)", "cute.size(kept)"),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    "tuple": SimpleNamespace(
        loop=_lane_loop("kept = (partial, step)", "kept[0]"),
        name="kept",
        kind="a Python sequence",
    ),
    "iterated": SimpleNamespace(
        loop=_lane_loop(
            "kept = values_of(partial)\nfor value in kept:\n    consume(value)",
            "total_of(kept)",
        ),
        name="kept",
        kind="a Python sequence",
    ),
    "unpacked": SimpleNamespace(
        loop=_lane_loop("kept = values_of(partial)\nhead, rest = kept", "last(kept)"),
        name="kept",
        kind="a Python sequence",
    ),
    "indexed": SimpleNamespace(
        loop=_lane_loop("kept = packet_of(partial)", "kept[0]"),
        name="kept",
        kind=r"a container \(the loop indexes it\)",
    ),
    "object": SimpleNamespace(
        loop=_lane_loop(
            "kept = tiled_mma.get_slice(lane + step)", "cutlass.Float32(kept.thr_idx)"
        ),
        name="kept",
        kind=r"an object \(the loop reads its attributes\)",
    ),
}


@pytest.mark.parametrize("case", sorted(_NON_SCALARS))
def test_register_stash_refuses_a_value_that_is_no_scalar(case: str) -> None:
    value = _NON_SCALARS[case]
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=rf"would keep '{value.name}' for every lane: '{value.name}' is "
        rf"{value.kind}, and a per-lane register stash holds one scalar per lane. "
        "Set num_threads so that the reduced dimension has one thread per element",
    ):
        _lower(value.loop)


def test_register_stash_keeps_the_scalars_of_the_collective_region() -> None:
    """The twin that compiles: a second value of the K loop that is a scalar
    takes a slot beside the accumulator's.  Its own conversion (``.to``) is
    an attribute a scalar has."""
    code = _lower(
        _lane_loop(
            "kept = cutlass.Float32(partial)",
            "cutlass.Float32(kept.to(cutlass.Float64))",
        )
    )
    assert "_helion_lane_reduce" not in code
    for name in ("acc", "kept"):
        (stash,) = {
            line.split(" = ")[0]
            for line in code.splitlines()
            if line.endswith(f"_{name} = cute.make_rmem_tensor(8, cutlass.Float32)")
        }
        assert stash.startswith("_lane_stash_")
        # One compute pass writes the slot; each of the two later sweeps (the
        # fold of the reduction and the store) reads it.
        assert code.count(f"{stash}[lane] = {name}\n") == 1
        assert code.count(f"{name} = {stash}[lane]\n") == 2
    assert code.count(_COLLECTIVE) == 1


def test_a_value_the_body_only_passes_on_is_taken_for_a_scalar() -> None:
    """What the rule cannot see: a value with no sign in the lane body."""
    body = ast.parse("kept = helper(lane)\nconsume(kept)").body
    assert _non_scalar_lane_value("kept", body) is None
    assert _non_scalar_lane_value("lane", body) is None


def _b200_mma_support() -> SimpleNamespace:
    """A B200's atoms: the suite's default record has no tf32 one, and with
    it an fp32 product on static tiles is planned for tcgen05 and lowered by
    the universal MMA, as on the device."""
    support = default_cute_mma_support()
    support.tcgen05_tf32 = True
    return support


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_minus_its_row_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.sum(1, keepdim=True) - acc
    return out


@pytest.mark.cpu_render(
    mma_support=_b200_mma_support(),
    fake_device_sm_count=148,
    reduction_smem_budget_bytes=232448,
)
def test_a_reduced_mma_product_is_refused_by_name() -> None:
    """The kernel of the report: with the default thread plan eight columns
    share a thread, the product is a universal MMA and the row sums reduce
    over those lanes.  The DSL raised ``ValueError: unsupported data type``
    at ``_lane_stash_0_acc_frag[lane_1] = acc_frag`` on a B200."""
    x = torch.randn([64, 64], dtype=torch.float32)
    y = torch.randn([64, 64], dtype=torch.float32)
    bound = _product_minus_its_row_sums.bind((x, y))
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="would keep 'acc_frag' for every lane: 'acc_frag' is the "
        "accumulator fragment of a matrix product",
    ):
        bound.to_code(helion.Config(block_sizes=[64, 64, 32]))
    # What the message advises: one thread per column, so that no lane loop
    # walks the reduced dimension.  The product is then a dot over K lanes.
    code = bound.to_code(
        helion.Config(block_sizes=[64, 64, 32], num_threads=[16, 64, 0])
    )
    assert re.search(r"_lane_stash_\d", code) is None
    assert "block=(16, 64, 1)" in code
