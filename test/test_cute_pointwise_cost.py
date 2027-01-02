"""What an untuned pointwise loop over several axes starts from (``pointwise_cost.py``)."""

from __future__ import annotations

import dataclasses
import math
import re
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._compiler.cute.autotune import pointwise_cost
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    POINTWISE_DEFAULT_CAPABILITIES,
)
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_kernel = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")


@_kernel
def _turned(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """One operand has its rows along the other axis."""
    m, n = x.size()
    out = torch.empty_like(x)
    for i, j in hl.tile([m, n]):
        out[i, j] = x[i, j] + y[j, i].T
    return out


@_kernel
def _four_axes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for a, b, c, d in hl.tile(x.size()):
        out[a, b, c, d] = x[a, b, c, d] * 2
    return out


@_kernel
def _beside_others(
    x: torch.Tensor,
    longer: torch.Tensor,
    of_columns: torch.Tensor,
    of_rows: torch.Tensor,
    planes: torch.Tensor,
) -> torch.Tensor:
    expanded = of_columns.expand(x.size(0), -1)
    out = torch.empty_like(x)
    for i, j in hl.tile(x.size()):
        first = x[i, j] + longer[i, j] * expanded[i, j]
        out[i, j] = first + of_rows[i, None] * planes[1, i, j]
    return out


@_kernel
def _reversed_axes(x: torch.Tensor) -> torch.Tensor:
    a, b, c = x.size()
    out = torch.empty([c, b, a], dtype=x.dtype, device=x.device)
    for k, j, i in hl.tile([c, b, a]):
        out[k, j, i] = torch.relu(x[i, j, k].permute(2, 1, 0))
    return out


@_kernel
def _in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    for i, j in hl.tile([m, n]):
        x[i, j] = x[i, j] + y[j, i].T + x[0, j]
    return x


@_kernel
def _tile_sizes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for i, j in hl.tile([m, n]):
        out[i, j] = x[i, j] + y[j, i].T + j.block_size
    return out


@_kernel
def _rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = x[i, :] * 2
    return out


@_kernel
def _joined_planes(x: torch.Tensor) -> torch.Tensor:
    """Three loads: of the first plane, and of an element of the second one and of the
    next row's.  The square loads once."""
    _planes, m, n = x.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([m - 1, n]):
        out[i, j] = x[0, i, j] * x[0, i, j] + x[1, i, j] - x[1, i.index + 1, j]
    return out


@_kernel
def _rows_of_planes(x: torch.Tensor) -> torch.Tensor:
    """A slice beside two tiles: the analysis has a second graph of the loop."""
    out = torch.empty_like(x)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j, :] = x[i, j, :] * 2
    return out


@_kernel
def _twice_turned(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    once = torch.empty_like(x)
    out = torch.empty_like(x)
    for i, j in hl.tile([m, n]):
        once[i, j] = x[i, j] + y[j, i].T
    for p, q in hl.tile([m, n]):
        out[p, q] = once[p, q] - y[q, p].T
    return out


def _bind(
    kernel: helion.Kernel[Any], *shapes: tuple[int, ...], **settings: object
) -> BoundKernel[Any]:
    with gb300_target(), forbid_cuda_work():
        own = helion.kernel(
            kernel.fn,
            **{"backend": "cute", "static_shapes": True, "autotune_effort": "none"}
            | settings,
        )
        return own._bind_isolated(tuple(map(torch.zeros, shapes)))


def _modelled(
    bound: BoundKernel[Any],
) -> tuple[pointwise_cost._Axes, list[pointwise_cost._Access]]:
    assert bound.host_function is not None
    with bound.env:
        axes = pointwise_cost._axes(bound.env)
    assert axes is not None
    accesses = pointwise_cost._accesses(bound.host_function.device_ir, axes)
    assert accesses is not None
    return axes, accesses


@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        (_turned, ((2048, 2048), (2048, 2048))),
        (_reversed_axes, ((256, 128, 64),)),
    ],
)
def test_the_choice_is_the_fastest_seed_of_the_model(
    kernel: helion.Kernel[Any], shapes: tuple[tuple[int, ...], ...]
) -> None:
    bound = _bind(kernel, *shapes)
    spec = bound.config_spec
    axes, accesses = _modelled(bound)

    def microseconds(config: helion.Config) -> float:
        return pointwise_cost.launch_microseconds(spec, config, axes, accesses)

    with gb300_target(), forbid_cuda_work():
        chosen = bound._unsearched_default_config()
        default = spec.default_config()
        assert bound.to_code(chosen) != bound.to_code(default)
    reference = spec.autotune_reference_config().config
    seeds = [
        spec.normalized_config({**reference, **seed.config})
        for seed in spec.compiler_seed_configs
    ]
    assert chosen in seeds
    modelled = [
        seed
        for seed in seeds
        if all(
            reference.get(key) == value
            for key, value in seed.config.items()
            if key not in pointwise_cost._MODELLED
        )
    ]
    assert microseconds(chosen) == min(map(microseconds, modelled))
    assert microseconds(chosen) * 1.5 < microseconds(default)


def test_lanes_follow_the_tile() -> None:
    bound = _bind(_turned, (1024, 1024), (1024, 1024))
    spec = bound.config_spec
    axes, accesses = _modelled(bound)

    def launch(**given: object) -> pointwise_cost._Launch:
        config = spec.normalized_config({**spec.default_config().config, **given})
        return pointwise_cost._launch(spec, config, axes)

    def lines(**given: object) -> list[float]:
        """Of ``x``, ``y`` and ``out`` for the steps of a warp."""
        return [pointwise_cost._lines(launch(**given), access) for access in accesses]

    # Thirty-two rows of ``x`` and ``out`` for one of ``y``, or the other way round.
    assert lines(block_sizes=[32, 32]) == [32, 1, 32]
    assert lines(block_sizes=[32, 32], loop_orders=[[1, 0]]) == [1, 32, 1]
    # Thirty-two lanes along the row: each has four elements, 512 bytes together.
    packets = {"num_threads": [1, 32], "cute_vector_widths": [1, 4]}
    assert lines(block_sizes=[1, 128], **packets) == [4, 128, 4]

    # A flattened tile has the threads of both axes, where no number is one for each
    # element of the axis.
    flat = {
        "block_sizes": [4, 512],
        "flatten_loops": [True],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, 4],
    }
    blocked = launch(**flat)
    assert (blocked.threads, blocked.steps, blocked.blocks) == (128, 16, 512)
    assert blocked.lanes[:3] == ((0, 0), (0, 16), (0, 32))
    strided = launch(**flat, cute_lane_layouts=["blocked", "strided"])
    assert strided.lanes[:3] == ((0, 0), (0, 4), (0, 8))
    # Packets of four along the rows of ``x`` and ``out``, but not across those of ``y``.
    loads = [pointwise_cost._loads(blocked, access) for access in accesses]
    assert loads == [(4, 4), (16, 1), (4, 4)]


def _threads_of_the_code(bound: BoundKernel[Any], config: helion.Config) -> int:
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(config)
    block = re.search(r"block=\((\d+), (\d+), (\d+)\)", code)
    assert block is not None
    return math.prod(map(int, block.groups()))


@pytest.mark.parametrize(
    ("kernel", "shape", "tiles"),
    [
        (_reversed_axes, (32, 16, 16), {(16, 16, 16): 1024}),
        # A block has three axes of threads: the last one of four gets none.
        (_four_axes, (16, 16, 16, 32), {(16, 16, 16, 16): 1024, (4, 4, 4, 16): 64}),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_the_axes_of_a_tile_share_the_threads_of_a_block(
    kernel: helion.Kernel[Any],
    shape: tuple[int, ...],
    tiles: dict[tuple[int, ...], int],
) -> None:
    """As the planner gives them."""
    bound = _bind(kernel, shape)
    spec = bound.config_spec
    axes, _accesses = _modelled(bound)
    for tile, threads in tiles.items():
        config = spec.normalized_config({"block_sizes": [*tile]})
        launch = pointwise_cost._launch(spec, config, axes)
        assert launch.threads == _threads_of_the_code(bound, config) == threads
        assert launch.steps == math.prod(tile) // threads


def test_packets_need_rows_that_start_at_one() -> None:
    launch = pointwise_cost._Launch(
        blocks=1, threads=128, steps=8, widths=(1, 4), unroll=1, lanes=((0, 0),)
    )
    whole, odd, gaps = (pointwise_cost._Access(4, (n, 1)) for n in (1000, 1001, 1003))
    assert pointwise_cost._loads(launch, whole) == (2, 4)
    assert pointwise_cost._loads(launch, odd) == (8, 1)
    # A flat offset goes on from one row to the next, if nothing lies between them.
    flat = dataclasses.replace(launch, flat=((0, 1001), (1, 1)))
    assert pointwise_cost._loads(flat, odd) == (2, 4)
    assert pointwise_cost._loads(flat, gaps) == (8, 1)
    # Code generation has packets for the axes of the loop in their order alone.
    longer = dataclasses.replace(odd, fits_loop=False)
    assert pointwise_cost._loads(flat, longer) == (8, 1)
    by_columns = pointwise_cost._Access(4, (1, 1001))
    turned = dataclasses.replace(launch, widths=(4, 1), flat=((1, 1001), (0, 1)))
    assert pointwise_cost._loads(turned, by_columns) == (8, 1)
    # Or it finds the row of a packet, if the rows have whole ones and the tensor has the
    # axes of the loop, one that is expanded among them.
    rows = dataclasses.replace(launch, flat=((0, 1000), (1, 1)))
    padded, expanded = (pointwise_cost._Access(4, (n, 1)) for n in (1008, 0))
    for access in (padded, expanded):
        assert pointwise_cost._loads(rows, access) == (2, 4)
        assert pointwise_cost._loads(flat, access) == (8, 1)
        other = dataclasses.replace(access, fits_loop=False)
        assert pointwise_cost._loads(rows, other) == (8, 1)
    # A value of each row serves a packet, which has one row if the tile is not flattened.
    of_rows = pointwise_cost._Access(4, (1, 0), fits_loop=False)
    assert pointwise_cost._loads(launch, of_rows) == (2, 1)
    assert pointwise_cost._loads(rows, of_rows) == (8, 1)


def test_which_tensors_have_the_axes_of_the_loop() -> None:
    """A flattened tile loads only these in packets."""
    bound = _bind(_beside_others, (64, 256), (128, 256), (256,), (64,), (2, 64, 256))
    spec = bound.config_spec
    axes, accesses = _modelled(bound)
    flat = {
        "block_sizes": [64, 64],
        "flatten_loops": [True],
        "num_threads": [1, 128],
        "cute_vector_widths": [1, 4],
    }
    config = spec.normalized_config({**spec.default_config().config, **flat})
    launch = pointwise_cost._launch(spec, config, axes)
    # The threads of the tile are 1 x 128, more than the 64 columns of its rows.
    assert launch.threads == _threads_of_the_code(bound, config) == 128
    packets, elements = (8, 4), (32, 1)
    assert [
        (access.strides, pointwise_cost._loads(launch, access)) for access in accesses
    ] == [
        ((256, 1), packets),
        # of a tensor with more rows
        ((256, 1), elements),
        # expanded
        ((0, 1), packets),
        ((1, 0), elements),
        # of one plane
        ((256, 1), elements),
        ((256, 1), packets),
    ]


def test_each_place_of_a_tensor_is_one_access() -> None:
    for kernel, shape, loads in (
        (_joined_planes, (2, 129, 512), 3),
        (_rows_of_planes, (64, 48, 100), 1),
    ):
        bound = _bind(kernel, shape)
        _axes, accesses = _modelled(bound)
        # (and the store)
        assert len(accesses) == loads + 1


@pytest.mark.parametrize(
    ("kernel", "shapes", "settings"),
    [
        # A tile of more rows would load the first one after its store.
        (_in_place, ((1024, 1024), (1024, 1024)), {}),
        (_tile_sizes, ((1024, 1024), (1024, 1024)), {}),
        (_rows, ((1024, 1000),), {}),
        # The seeds follow the shapes of the first call.
        (_turned, ((1024, 1024), (1024, 1024)), {"static_shapes": False}),
        (
            _turned,
            ((1024, 1024), (1024, 1024)),
            {"autotune_config_overrides": {"num_threads": [8, 8]}},
        ),
    ],
)
def test_kernels_that_keep_their_default(
    kernel: helion.Kernel[Any],
    shapes: tuple[tuple[int, ...], ...],
    settings: dict[str, object],
) -> None:
    bound = _bind(kernel, *shapes, **settings)
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with gb300_target(), forbid_cuda_work():
        assert pointwise_cost.unsearched_pointwise_default(bound.env, device_ir) is None


def test_a_search_starts_from_the_same_default() -> None:
    """The first seed of ``_turned`` is a bad one (4 by 64 in packets along the rows of
    ``x``, across those of ``y``), and no default."""
    for effort in ("none", "full"):
        bound = _bind(_turned, (2048, 2048), (2048, 2048), autotune_effort=effort)
        spec = bound.config_spec
        assert spec.compiler_seed_configs
        assert spec.compiler_default_config is None
        assert spec.default_config() == spec.autotune_reference_config()


def test_an_exported_kernel_starts_from_single_elements() -> None:
    """Its code is launched for inputs at any address.  A cache that exports it may take
    a binding whose default was asked for before."""
    bound = _bind(_turned, (2048, 2048), (2048, 2048))
    spec = bound.config_spec
    with gb300_target(), forbid_cuda_work():
        assert bound._unsearched_default_config() != spec.default_config()
        spec.unversioned_aot_owner = True
        bound._rank_compiler_seeds_again(())
        assert bound._unsearched_default_config() == spec.default_config()


@pytest.mark.parametrize(
    ("kernel", "settings", "held"),
    [
        (_turned, {}, True),
        # One of its loops, each of which launches on its own.  A search of it times what
        # the loops run with untuned.
        (_twice_turned, {}, True),
        (_twice_turned, {"autotune_effort": "full"}, True),
        (_turned, {"autotune_effort": "full"}, False),
        (_turned, {"static_shapes": False}, False),
    ],
)
def test_the_key_of_an_untuned_kernel_holds_the_number_of_sms(
    kernel: helion.Kernel[Any], settings: dict[str, object], held: bool
) -> None:
    bound = _bind(kernel, (1024, 1024), (1024, 1024), **settings)
    facts = bound._compiler_seed_specialization_extractors
    assert ("config_num_sm" in {fact.fact for fact in facts}) == held


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "shapes", "reference"),
    [
        (_turned, ((333, 128), (128, 333)), lambda x, y: x + y.T),
        (_reversed_axes, ((40, 24, 100),), lambda x: x.permute(2, 1, 0).relu()),
    ],
    ids=["turned", "reversed"],
)
def test_untuned_results(
    kernel: helion.Kernel[Any],
    shapes: tuple[tuple[int, ...], ...],
    reference: Callable[..., torch.Tensor],
) -> None:
    args = [torch.randn(shape, device=DEVICE) for shape in shapes]
    bound = kernel.bind(tuple(args))
    spec = bound.config_spec
    if spec.target_device_capability in POINTWISE_DEFAULT_CAPABILITIES:
        assert bound._unsearched_default_config() != spec.default_config()
    torch.testing.assert_close(kernel(*args), reference(*args))
