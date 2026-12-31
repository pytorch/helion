"""Tiles whose number of elements their vector lanes do not divide.

No packet divides ``[1021, 1021]`` elements.  A flattened tile of them loads and
stores whole packets, and only the last few elements one by one::

    if lane_base + 0 < 1042441 and ... and lane_base + 3 < 1042441:
        vec = cute.arch.load(x.iterator + lane_base, ...)
        ...
    else:
        for lane in cutlass.range_constexpr(4):
            ...

The ``cuda`` tests compare the results with eager.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import pairwise
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import load_generated_module
from helion.autotuner.aot_cache import AOTAutotuneCache
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only]


@pytest.fixture
def _cpu() -> Iterator[None]:
    with cpu_render_target():
        yield


def _scale(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x].to(torch.float32)


def _scale_line(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        out[tile] = 2 * x[tile].to(torch.float32)


def _sine_line(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        out[tile] = torch.sin(x[tile])


def _gelu(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        v = x[tile_y, tile_x].to(torch.float32)
        out[tile_y, tile_x] = torch.nn.functional.gelu(v) + torch.sin(v)


def _rows(
    rows: int,
    columns: int,
    pitch: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    flat = torch.arange(rows * pitch, device=device) % 251 - 125
    return flat.to(dtype).as_strided((rows, columns), (pitch, 1))


def _bind(
    function: Callable[..., None],
    *args: object,
    static: bool = True,
    index_dtype: torch.dtype = torch.int32,
    **settings: object,
) -> BoundKernel[object]:
    return helion.kernel(
        function,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
        index_dtype=index_dtype,
        **settings,
    ).bind(args)


def _config(bound: BoundKernel[object], lanes: int, **knobs: object) -> helion.Config:
    axes = len(bound.config_spec.block_sizes)
    config = {
        **bound.config_spec.autotune_reference_config().config,
        "block_sizes": [1] * (axes - 1) + [512 * lanes],
        "num_threads": [0] * (axes - 1) + [128],
        "cute_vector_widths": [1] * (axes - 1) + [lanes],
    }
    if bound.config_spec.flatten_loops:
        config["flatten_loops"] = [True]
    return helion.Config.from_dict(config | knobs)


def _accesses(code: str) -> tuple[set[str], set[str]]:
    """The tensors that the kernel loads, and those that it stores, in packets."""
    body = kernel_body(code)
    loads = re.findall(r"cute\.arch\.load\(\(?(\w+)\.iterator", body)
    return set(loads), set(re.findall(r"_cute_store_\w+\((\w+)\.iterator", body))


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_whole_packets_and_single_elements_at_the_end(lanes: int) -> None:
    x = _rows(1021, 1021, 1021)
    bound = _bind(_scale, x, torch.empty(1021, 1021))
    code = bound.to_triton_code(_config(bound, lanes))
    assert _accesses(code) == ({"x"}, {"out"})
    # A packet begins at the flat offset, across the ends of the rows, and the lanes
    # of the last one have a mask each.
    packets, last = kernel_body(code).split("        else:\n")[:2]
    assert f"cutlass.Int32({lanes - 1}) < 1042441" in packets
    assert "cute.arch.load(x.iterator + cutlass.Int32(lane_base_0_1" in packets
    assert "_vec(out.iterator + cutlass.Int32(lane_base_0_1" in packets
    assert ").load() if mask_" not in packets and ").load() if mask_" in last


def _scale_first_row(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([1, out.size(1)]):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x].to(torch.float32)


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize("rows", [1, 5])
def test_an_axis_of_one_element_has_any_stride(rows: int) -> None:
    # The address of ``x`` has a 0 for the row of ``[1, 1021]``, and ``indices_0`` for
    # that of ``[5, 1021]``.
    x = _rows(rows, 1021, 1024)
    bound = _bind(_scale_first_row, x, torch.empty(1, 1021))
    code = bound.to_triton_code(_config(bound, 4))
    assert _accesses(code) == ({"x"}, {"out"})


def _scale_layer(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x, 1]


def _layers(device: str = "cpu") -> torch.Tensor:
    return torch.arange(4 * 33 * 31.0, device=device).view(4, 33, 31).permute(1, 2, 0)


@pytest.mark.usefixtures("_cpu")
def test_a_tile_of_one_layer_stays_in_that_layer() -> None:
    # The flat offset is for the row and the column, not for all three terms.
    bound = _bind(_scale_layer, _layers(), torch.empty(33, 31))
    body = kernel_body(bound.to_triton_code(_config(bound, 4)))
    layer = "cutlass.Int32(1) * cutlass.Int32(x.layout.stride[2])"
    assert f"x.iterator + cutlass.Int32(offsets_0_1) + {layer}" in body


@pytest.mark.usefixtures("_cpu")
def test_rows_with_gaps_store_packets_of_single_loads() -> None:
    # ``x`` steps over the gap of 3 elements inside a packet of ``out``.
    bound = _bind(_scale, _rows(1021, 1021, 1024), torch.empty(1021, 1021))
    assert _accesses(bound.to_triton_code(_config(bound, 4))) == (set(), {"out"})


@pytest.mark.usefixtures("_cpu")
def test_even_lengths_keep_the_packets_of_the_tile() -> None:
    # 4 lanes divide 1020 * 1022 elements: one packet, whose mask covers all of it.
    bound = _bind(_scale, _rows(1020, 1022, 1022), torch.empty(1020, 1022))
    code = bound.to_triton_code(_config(bound, 4))
    assert "_helion_affine_" not in code
    assert _accesses(code) == ({"x"}, {"out"})
    assert "(out.iterator + cutlass.Int32(lane_base_0_1), " in code
    # A line whose length only the launch knows has a branch from each of two passes.
    args = (torch.empty(300000), torch.empty(300000))
    line = _bind(_scale_line, *args, static=False)
    body = kernel_body(line.to_triton_code(_config(line, 4)))
    assert len(re.findall(r"_cute_store_\w+\(", body)) == 2


def _convert(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = x[tile_y, tile_x].to(out.dtype)


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("loaded", "stored", "packed"),
    [
        (torch.bfloat16, torch.float32, True),
        (torch.int32, torch.float32, True),
        # The packets of bytes and of 8-byte elements have no single elements beside
        # them, and one such tensor keeps the others in elements.
        (torch.int8, torch.float32, False),
        (torch.float32, torch.int64, False),
    ],
)
def test_every_start_config_of_an_odd_length_has_packets(
    loaded: torch.dtype, stored: torch.dtype, packed: bool
) -> None:
    shape = (1021, 1019)
    bound = _bind(
        _convert, torch.empty(shape, dtype=loaded), torch.empty(shape, dtype=stored)
    )
    named = "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics
    assert named is packed
    if packed:
        seeds = bound.config_spec.compiler_seed_configs
        assert all(seed.config["cute_vector_widths"][1] > 1 for seed in seeds)
        flat = [seed for seed in seeds if seed.config.get("flatten_loops") == [True]]
        assert _accesses(bound.to_triton_code(flat[0]))[1] == {"out"}


def _print_line(x: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        hl.device_print("x", x[tile])


def _transpose(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_x, tile_y]


def _scale_into_a_plane(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(x.shape):
        out[0, tile_y, tile_x] = 2 * x[tile_y, tile_x]


def _scale_twice(x: torch.Tensor, out: torch.Tensor, rows: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        v = 2 * x[tile_y, tile_x]
        out[tile_y, tile_x] = v
        rows[tile_y, tile_x] = v


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("function", "args", "index_dtype"),
    [
        # ``out`` steps by two elements, so there is no packet to store.
        (_scale_line, (torch.empty(300001), torch.empty(600002)[::2]), torch.int32),
        # There is no store, and only one marks its tile.
        (_print_line, (torch.empty(300001),), torch.int32),
        # ``x`` steps by a row, and the axes do not flatten.
        (_transpose, (torch.empty(1019, 1021), torch.empty(1021, 1019)), torch.int32),
        # Over both axes a packet of ``rows`` would run into the gap behind a row, and
        # a loop stores all of its packets or none.
        (
            _scale_twice,
            (
                torch.empty(1021, 1021),
                torch.empty(1021, 1021),
                torch.empty(1021, 1024)[:, :1021],
            ),
            torch.int32,
        ),
        # The address of ``out[0, y, x]`` has three terms, and the flat offset is for
        # two.
        (
            _scale_into_a_plane,
            (torch.empty(1021, 1021), torch.empty(2, 1021, 1021)),
            torch.int32,
        ),
        # The packets need Int32 offsets.
        (_scale, (torch.empty(1021, 1021), torch.empty(1021, 1021)), torch.int64),
        (_scale, (torch.empty(1021, 1021), torch.empty(1021, 1021)), torch.uint32),
    ],
)
def test_an_odd_length_without_a_packet_has_no_seeds_of_one(
    function: Callable[..., None],
    args: tuple[torch.Tensor, ...],
    index_dtype: torch.dtype,
) -> None:
    bound = _bind(function, *args, index_dtype=index_dtype)
    assert "cute_pointwise_vec" not in bound.config_spec.autotuner_heuristics
    assert _accesses(bound.to_triton_code(_config(bound, 4)))[1] == set()


@pytest.mark.usefixtures("_cpu")
def test_a_line_has_one_branch_of_packets() -> None:
    # Both passes that pack a lane loop take this one.  The first checks an alignment
    # that the second proves, and would leave the second an element loop to pack again.
    bound = _bind(_scale_line, torch.empty(300001), torch.empty(300001))
    body = kernel_body(bound.to_triton_code(_config(bound, 4)))
    assert len(re.findall(r"_cute_store_\w+\(", body)) == 1
    # (The index of a line is its offset.)
    assert "x.iterator + cutlass.Int32(indices_0) * cutlass.Int32(x.layout" in body


@pytest.mark.usefixtures("_cpu")
def test_a_tile_that_walks_its_columns_first_has_no_flat_offset() -> None:
    # The lanes have ``x[at % 1021, at // 1021]``: the offset is another element's.
    bound = _bind(_scale, torch.empty(1021, 1021), torch.empty(1021, 1021))
    code = bound.to_triton_code(_config(bound, 4, loop_orders=[[1, 0]]))
    assert "indices_0 = offsets_0_1 % 1021" in code
    assert ".iterator + cutlass.Int32(offsets_0_1)" not in code
    assert _accesses(code) == (set(), set())


def _root(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        root = hl.inline_asm_elementwise(
            "sqrt.rp.f32 $0, $1;", "=f,f", [x[tile]], torch.float32, True, 1
        )
        out[tile] = root + 1


@pytest.mark.usefixtures("_cpu")
def test_a_line_with_assembly_keeps_its_packets() -> None:
    # Only the first of the two passes packs it.
    bound = _bind(_root, torch.empty(300001), torch.empty(300001))
    code = bound.to_triton_code(_config(bound, 4))
    assert "sqrt.rp.f32" in code
    assert _accesses(code) == ({"x"}, {"out"})


def _outer_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), y.size(0), dtype=x.dtype, device=x.device)
    for tile_x, tile_y in hl.tile(out.shape):
        out[tile_x, tile_y] = x[tile_x][:, None] + y[tile_y][None, :]
    return out


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("size", "index_dtype", "flat"),
    [
        (45999, torch.int32, True),
        # Nothing but the output, which the kernel allocates, has 2**31 elements, and
        # the indices are Int32.  46341 * 46341 is past it, and its last offset would
        # wrap.
        (46341, torch.int32, False),
        # Generated code can hold a Uint32 in the signed type of its width.
        (46341, torch.uint32, False),
        (45999, torch.uint32, False),
    ],
)
def test_an_offset_past_int32_stays_a_row_and_a_column(
    size: int, index_dtype: torch.dtype, flat: bool
) -> None:
    line = torch.empty(size, dtype=torch.float16)
    bound = _bind(_outer_sum, line, line, index_dtype=index_dtype)
    code = bound.to_triton_code(_config(bound, 4))
    assert _accesses(code)[1] == ({"out"} if flat else set())
    assert ("out.iterator + cutlass.Int32(offsets_0_1)" in code) is flat
    seeded = "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics
    assert seeded is flat


def _store_and_add(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x]
        hl.atomic_add(out, [tile_y, tile_x], x[tile_y, tile_x])


def _double_through_a_view(x: torch.Tensor, out: torch.Tensor) -> None:
    v = out.view(33, 31)
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * v[tile_y, tile_x] + x[tile_y, tile_x]


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize("function", [_store_and_add, _double_through_a_view])
def test_a_tensor_with_an_access_of_its_own_form_keeps_rows_and_columns(
    function: Callable[..., None],
) -> None:
    # The barrier pass compares the addresses of ``out`` index by index: it would refuse
    # a flat offset beside the row and the column of the atomic, or of the view, which a
    # launch may have at another address.
    bound = _bind(function, torch.empty(33, 31), torch.empty(33, 31))
    body = kernel_body(bound.to_triton_code(_config(bound, 4)))
    assert "cutlass.Int32(indices_0) * cutlass.Int32(out.layout" in body


def _double_with_an_axis(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        v = out[tile_y, tile_x, None] + x[tile_y, tile_x, None]
        out[tile_y, tile_x, None] = v


@pytest.mark.usefixtures("_cpu")
def test_a_subscript_that_adds_an_axis_has_packets_too() -> None:
    # The last index that is not ``None`` names the tile.
    bound = _bind(_double_with_an_axis, torch.empty(33, 31), torch.empty(33, 31))
    code = bound.to_triton_code(_config(bound, 4))
    assert _accesses(code) == ({"x", "out"}, {"out"})


def _double(x: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(x.shape):
        x[tile_z, tile_y, tile_x] = 2 * x[tile_z, tile_y, tile_x]


@pytest.mark.usefixtures("_cpu")
def test_an_update_in_place_over_three_axes_has_packets_too() -> None:
    # The lanes name ``x[at // 3063, at // 1021 % 3, at % 1021]``.  The barrier pass
    # refuses a start config unless it sees that each has an element of its own.
    bound = _bind(_double, torch.empty(5, 3, 1021))
    code = bound.to_triton_code(bound.config_spec.compiler_seed_configs[0])
    assert _accesses(code) == ({"x"}, {"x"})


@pytest.mark.usefixtures("_cpu")
def test_an_unversioned_aot_bundle_keeps_single_elements() -> None:
    # It launches the code for inputs at any address, and no packet can begin at one.
    # (``noise``: the pass that draws 4 numbers at once packs the accesses beside them.)
    tile = (_scale, _rows(1021, 1021, 1021), torch.empty(1021, 1021))
    line = (_sine_line, torch.empty(300001), torch.empty(300001))
    noise = (_noisy_sine, torch.empty(1023), torch.empty(1023), 7)
    for function, *args in (tile, line, noise):
        bound = _bind(function, *args, cute_rng_stream="philox4")
        knobs = {"cute_rng_packet": True} if function is _noisy_sine else {}
        config = _config(bound, 4, **knobs)
        assert _accesses(bound.to_triton_code(config)) == ({"x"}, {"out"})
        bound.config_spec.unversioned_aot_owner = True
        assert _accesses(bound.to_triton_code(config)) == (set(), set())


@pytest.mark.usefixtures("_cpu")
def test_the_seeds_of_an_unversioned_aot_bundle_have_no_packets() -> None:
    args = (torch.empty(300001), torch.empty(300001))
    bundle = _bind(_scale_line, *args, autotune_cache="AOTAutotuneCache")
    assert bundle.config_spec.unversioned_aot_bundle
    # A cache that takes a binding later ranks its seeds again.
    bound = _bind(_scale_line, *args)
    assert "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics
    cache = object.__new__(AOTAutotuneCache)
    cache.kernel = bound
    cache._hold_to_exported_code(bound, args)
    for spec in (bundle.config_spec, bound.config_spec):
        assert "cute_pointwise_vec" not in spec.autotuner_heuristics
    assert bound.config_spec.compiler_seed_configs == (
        bundle.config_spec.compiler_seed_configs
    )


def _scale_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    # The copy begins where ``x`` does in its storage.
    v = x.clone().as_strided((33, 31), (31, 1), x.storage_offset())
    for tile_y, tile_x in hl.tile([33, 31]):
        out[tile_y, tile_x] = 2 * v[tile_y, tile_x]


def _sine_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    v = x.clone().as_strided((1023,), (1,), x.storage_offset())
    for tile in hl.tile(1023):
        out[tile] = torch.sin(v[tile])


def _scale_view(x: torch.Tensor, out: torch.Tensor) -> None:
    # ``x`` itself begins somewhere in its storage.
    v = x.as_strided((33, 31), (31, 1), 1)
    for tile_y, tile_x in hl.tile([33, 31]):
        out[tile_y, tile_x] = 2 * v[tile_y, tile_x]


def _scale_into_new(x: torch.Tensor, out: torch.Tensor) -> None:
    v = x.new_empty(1024).as_strided((33, 31), (31, 1), x.storage_offset())
    for tile_y, tile_x in hl.tile([33, 31]):
        v[tile_y, tile_x] = 2 * out[tile_y, tile_x]


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("function", "shape"),
    [
        (_scale_copy, (33, 31)),
        (_sine_copy, (1023,)),
        (_scale_view, (33, 31)),
        (_scale_into_new, (33, 31)),
    ],
)
def test_a_tensor_that_a_launch_may_have_elsewhere_keeps_single_elements(
    function: Callable[..., None], shape: tuple[int, ...]
) -> None:
    # The trace has ``v`` at one offset, and a call may have it at another.
    bound = _bind(function, torch.empty(1024), torch.empty(shape))
    assert _accesses(bound.to_triton_code(_config(bound, 4))) == (set(), set())
    assert "cute_pointwise_vec" not in bound.config_spec.autotuner_heuristics


_ROWS = """
import types

import helion.language as hl
import torch

limits = types.ModuleType("limits")
limits.in_place = False


def scale(x: torch.Tensor, n: int) -> torch.Tensor:
    {}
    for tile_y, tile_x in hl.tile([33, 31]):
        rows[tile_y, tile_x] = 2 * x[tile_y, tile_x]
    return rows
"""


def _with_rows(allocation: str, path: Path) -> ModuleType:
    file = path / "rows_of_a_wrapper.py"
    file.write_text(_ROWS.format(allocation))
    return load_generated_module(file)


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("allocation", "has_packets"),
    [
        ("rows = x.new_empty((33, 31))", True),
        ("rows = torch.empty_like(x)", True),
        # The trace has 31 for each, and a call with n = 17 or 32 the same binding.
        # With 32 values in a row the offset ``y * 31 + x`` is another element's.
        ("rows = x.new_empty((33, 31 + (n > 31)))", False),
        ("m = 3 + (n == 16); rows = x.new_empty((33, n + 15))", False),
        # Another call can have x in the place of the new tensor.
        ("rows = x if limits.in_place else x.new_empty((33, 31))", False),
    ],
)
def test_rows_that_the_wrapper_makes(
    allocation: str, has_packets: bool, tmp_path: Path
) -> None:
    bound = _bind(_with_rows(allocation, tmp_path).scale, torch.empty(33, 31), 16)
    packets = ({"x"}, {"rows"}) if has_packets else (set(), set())
    assert _accesses(bound.to_triton_code(_config(bound, 4))) == packets
    seeds = bound.config_spec.autotuner_heuristics
    assert ("cute_pointwise_vec" in seeds) is has_packets


def _between(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        v = x[tile_y, tile_x]
        out[tile_y, tile_x] = torch.minimum(torch.maximum(v, 0.5 * v), 100 - v)


def _positive(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        v = x[tile_y, tile_x].to(torch.float32)
        out[tile_y, tile_x] = torch.where(v > 0, v, float("-inf"))


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("function", "knobs", "calls"),
    [
        (_gelu, {}, ["cute.math.sin("]),
        (
            _between,
            {"cute_fmnmx_extrema": True},
            ["cute.arch.fmax(", "cute.arch.fmin("],
        ),
        (_positive, {}, ["float('-inf')"]),
    ],
)
def test_functions_of_one_element_stay_in_the_lanes(
    function: Callable[..., None], knobs: dict[str, object], calls: list[str]
) -> None:
    # Neither reads memory.
    bound = _bind(function, torch.empty(1021, 1021), torch.empty(1021, 1021))
    code = bound.to_triton_code(_config(bound, 4, **knobs))
    assert all(call in code for call in calls)
    assert _accesses(code) == ({"x"}, {"out"})


def _noisy_sine(x: torch.Tensor, out: torch.Tensor, seed: int) -> None:
    for tile in hl.tile(out.size(0)):
        out[tile] = torch.sin(x[tile]) * hl.rand([tile], seed=seed)


@pytest.mark.usefixtures("_cpu")
def test_a_line_has_seeds_at_any_stride_of_its_loads() -> None:
    # The stride of ``x`` is a symbol.  A line needs no flat offset.
    bound = _bind(_sine_line, torch.empty(2042)[::2], torch.empty(1021), static=False)
    assert "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics
    code = bound.to_triton_code(bound.config_spec.compiler_seed_configs[0])
    assert _accesses(code) == (set(), {"out"})


def _add_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = out[tile_y, tile_x] + x[tile_y, tile_x]


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("function", "shape", "flattened"),
    [
        # A flattened tile over ``[1, 75]`` has ``offsets_0_1 % 75`` alone in its
        # addresses, and an update in place is refused: the lanes at 0 and at 75 seem
        # to update one element.
        (_add_in_place, (1, 75), False),
        (_add_in_place, (3, 75), True),
        (_scale, (1, 75), True),
    ],
)
def test_an_update_in_place_has_seeds_that_compile(
    function: Callable[..., None], shape: tuple[int, int], flattened: bool
) -> None:
    bound = _bind(function, torch.empty(shape), torch.empty(shape))
    spec = bound.config_spec
    assert ("cute_pointwise_vec" in spec.autotuner_heuristics) is flattened
    code = bound.to_triton_code(spec.compiler_seed_configs[0])
    assert _accesses(code)[1] == {"out"}


def _sum_of_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        total = hl.zeros([tile], dtype=torch.float32)
        for row in hl.static_range(x.size(0)):
            total = total + x[row, tile.index + row + 1]
        out[tile] = total


def _sine_of_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        total = hl.zeros([tile], dtype=torch.float32)
        for row in hl.static_range(x.size(0)):
            total = total + x[row, tile.index + row + 1]
        out[tile] = torch.sin(total)


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize(
    ("function", "rows", "packets"),
    [
        # Each load and the store have 16 lane bounds in the guard of the packets.
        (_sine_of_rows, 4, True),
        # The printer has no stack for 160 of them and nine alignments in one ``and``.
        (_sine_of_rows, 9, False),
        # This loop has its packets without the mark of an uneven tile.
        (_sum_of_rows, 7, True),
    ],
)
def test_a_guard_of_many_lane_bounds(
    function: Callable[..., None], rows: int, packets: bool
) -> None:
    bound = _bind(function, torch.empty(rows, 1040), torch.empty(1021))
    code = bound.to_triton_code(_config(bound, 16))
    assert _accesses(code) == (({"x"}, {"out"}) if packets else (set(), set()))


def _maximum_of_rows(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(out.size(0)):
        total = hl.zeros([tile], dtype=torch.float32)
        for row in hl.static_range(x.size(0)):
            total = total + x[row, tile.index + row + 1]
        out[tile] = torch.maximum(total, y[tile])


@pytest.mark.usefixtures("_cpu")
def test_a_guard_too_long_keeps_the_single_elements_of_an_extremum() -> None:
    # Lowered again without its mark, the loop of nine loads still calls an fp32 maximum,
    # which the vectorizer reads as a value in any lane loop.  The guard of its packets
    # has as many terms without the mark, so it keeps its single elements.
    args = (torch.empty(9, 1040), torch.empty(1021), torch.empty(1021))
    bound = _bind(_maximum_of_rows, *args)
    code = bound.to_triton_code(_config(bound, 16, cute_fmnmx_extrema=True))
    assert "cute.arch.fmax(" in code
    assert _accesses(code) == (set(), set())


def _maximum_in_place(x: torch.Tensor, y: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(x.shape):
        x[tile_y, tile_x] = torch.maximum(x[tile_y, tile_x], y[tile_y, tile_x])


def _maximum_of_a_view(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    rows = x[1:]
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = torch.maximum(rows[tile_y, tile_x], y[tile_y, tile_x])


@pytest.mark.usefixtures("_cpu")
def test_an_extremum_keeps_the_packets_of_a_marked_tile() -> None:
    # A lane loop that calls an fp32 extremum takes packets in any tile, but not where
    # it updates a tensor in place or loads a view that the wrapper makes.  A tile with
    # the mark had its packets before that rule, and keeps them in both.
    args = (torch.empty(1021, 1021), torch.empty(1021, 1021))
    bound = _bind(_maximum_in_place, *args)
    code = bound.to_triton_code(_config(bound, 4, cute_fmnmx_extrema=True))
    assert "cute.arch.fmax(" in code
    assert _accesses(code) == ({"x", "y"}, {"x"})
    bound = _bind(_maximum_of_a_view, torch.empty(1022, 1021), *args)
    code = bound.to_triton_code(_config(bound, 4, cute_fmnmx_extrema=True))
    assert "cute.arch.fmax(" in code
    assert _accesses(code) == ({"y"}, {"out"})


def _scale_of_fixed_sizes(x: torch.Tensor, out: torch.Tensor) -> None:
    hl.specialize(x.shape)
    hl.specialize(out.shape)
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x]


def _scale_of_fixed_strides(x: torch.Tensor, out: torch.Tensor) -> None:
    hl.specialize((*x.shape, *x.stride()))
    hl.specialize((*out.shape, *out.stride()))
    for tile_y, tile_x in hl.tile(out.shape):
        out[tile_y, tile_x] = 2 * x[tile_y, tile_x]


@pytest.mark.usefixtures("_cpu")
def test_the_flat_offset_takes_fixed_strides() -> None:
    args = (torch.empty(1021, 1021), torch.empty(1021, 1021))
    bound = _bind(_scale_of_fixed_strides, *args, static=False)
    assert "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics
    assert _accesses(bound.to_triton_code(_config(bound, 4))) == ({"x"}, {"out"})

    # So have the tensors of a graph with static shapes, as ``torch.compile`` marks them.
    marked = (torch.empty(1021, 1021), torch.empty(1021, 1021))
    for tensor in marked:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset({0, 1}))
    bound = _bind(_scale, *marked, static=False)
    assert "cute_pointwise_vec" in bound.config_spec.autotuner_heuristics

    # With fixed sizes alone, a call with rows of 1029 elements shares the binding.  The
    # seeds are those that pack a row at a time.
    bound = _bind(_scale_of_fixed_sizes, *args, static=False)
    rows = _rows(1021, 1021, 1029, dtype=torch.float32)
    assert bound.kernel.bind((rows, args[1])) is bound
    code = bound.to_triton_code(_config(bound, 4))
    assert _accesses(code) == (set(), set())
    assert "x.layout.stride[0]" in code
    spec = bound.config_spec
    assert "cute_pointwise_vec" not in spec.autotuner_heuristics
    code = bound.to_triton_code(spec.cute_tile_packet_seeds[0])
    assert _accesses(code) == ({"x"}, {"out"})


@pytest.mark.usefixtures("_cpu", "seeds_by_structure")
@pytest.mark.parametrize(
    ("shape", "static", "packets"),
    [
        ((1021, 1021), True, True),
        ((300001,), True, True),
        ((300001,), False, True),
        # The flat offset over several axes takes their static sizes.
        ((1021, 1021), False, False),
    ],
)
def test_an_odd_number_of_elements_has_seeds_with_packets(
    shape: tuple[int, ...], static: bool, packets: bool
) -> None:
    function = _scale if len(shape) == 2 else _sine_line
    bound = _bind(function, torch.empty(shape), torch.empty(shape), static=static)
    seeds = bound.config_spec.compiler_seed_configs
    assert bool(seeds) is packets
    if packets:
        assert _accesses(bound.to_triton_code(seeds[0]))[1] == {"out"}


# Every pair of: the elements behind the last whole packet (1019 rows leave 1 behind
# packets of 2, 3 behind packets of 4 and 7 behind packets of 8; 1021 rows leave 1
# behind each), an ``x`` with gaps between its rows, whose elements are loaded one by
# one for the packets of ``out``, functions beside the arithmetic, the lanes, and two
# packets for a thread.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("rows", "pitch", "function", "lanes", "unroll"),
    pairwise(
        rows=(1019, 1021),
        pitch=(1021, 1024),
        function=(_scale, _gelu, _between, _positive),
        lanes=(2, 4, 8),
        unroll=(1, 2),
    ),
)
def test_tiles_match_eager(
    rows: int, pitch: int, function: Callable[..., None], lanes: int, unroll: int
) -> None:
    # (``cute.arch.fmax`` and ``fmin`` are for fp32.)
    dtype = torch.float32 if function is _between else torch.bfloat16
    x = _rows(rows, 1021, pitch, str(DEVICE), dtype)
    whole = torch.full((rows * 1021 + 8,), 7.0, device=DEVICE)
    out = whole[:-8].view(rows, 1021)
    bound = _bind(function, x, out)
    knobs = {"cute_fmnmx_extrema": True} if function is _between else {}
    bound.set_config(_config(bound, lanes, cute_lane_unroll=unroll, **knobs))
    bound(x, out)
    v = x.float()
    expected = {
        _scale: lambda: 2 * v,
        _gelu: lambda: torch.nn.functional.gelu(v) + v.sin(),
        _between: lambda: torch.minimum(torch.maximum(v, 0.5 * v), 100 - v),
        _positive: lambda: torch.where(v > 0, v, -torch.inf),
    }[function]()
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
    # What lies behind the end of ``out`` stays.
    assert bool((whole[-8:] == 7).all())


@pytest.mark.cuda
def test_an_update_in_place_over_three_axes_matches_eager() -> None:
    x = torch.arange(5 * 3 * 1021.0, device=DEVICE).view(5, 3, 1021)
    expected = 2 * x
    bound = _bind(_double, x)
    bound.set_config(_config(bound, 4))
    bound(x)
    assert torch.equal(x, expected)


@pytest.mark.cuda
def test_the_first_row_matches_eager() -> None:
    x = _rows(5, 1021, 1024, str(DEVICE))
    out = torch.full((3, 1021), 7.0, device=DEVICE)
    bound = _bind(_scale_first_row, x, out)
    bound.set_config(_config(bound, 4))
    bound(x, out)
    assert torch.equal(out[0], 2 * x[0].float())
    assert bool((out[1:] == 7).all())


@pytest.mark.cuda
def test_one_layer_matches_eager() -> None:
    x, out = _layers(str(DEVICE)), torch.empty(33, 31, device=DEVICE)
    bound = _bind(_scale_layer, x, out)
    bound.set_config(_config(bound, 4))
    bound(x, out)
    assert torch.equal(out, 2 * x[:, :, 1])


@pytest.mark.cuda
def test_a_copy_at_another_offset_matches_eager() -> None:
    # A packet from the copy's address in the trace would be misaligned here.
    x = torch.arange(1026.0, device=DEVICE)[1:]
    out = torch.empty(33, 31, device=DEVICE)
    bound = _bind(_scale_copy, x, out)
    bound.set_config(_config(bound, 4))
    bound(x, out)
    assert torch.equal(out, 2 * x[1:1024].view(33, 31))


@pytest.mark.cuda
def test_rows_of_another_length_match_eager(tmp_path: Path) -> None:
    module = _with_rows("rows = x.new_empty((33, 31 + (n > 31)))", tmp_path)
    x = torch.arange(33 * 31.0, device=DEVICE).view(33, 31) % 113
    kernel = helion.kernel(module.scale, backend="cute", static_shapes=True)
    bound = kernel.bind((x, 16))
    run = bound.compile_config(_config(bound, 4))
    for n, columns in ((16, 31), (32, 32)):
        assert kernel.bind((x, n)) is bound
        rows = run(x, n)
        assert rows.shape == (33, columns)
        assert torch.equal(rows[:, :31], 2 * x)


# Every pair of: static shapes, or a length that only the launch knows; one element
# behind the last whole packet (300001), or 1, 3 or 7 of them (300007); a function that
# either pass can pack, or only the second; the lanes.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("static", "size", "function", "lanes"),
    pairwise(
        static=(False, True),
        size=(300001, 300007),
        function=(_scale_line, _sine_line),
        lanes=(2, 4, 8),
    ),
)
def test_lines_match_eager(
    static: bool, size: int, function: Callable[..., None], lanes: int
) -> None:
    # With dynamic shapes a line that is longer by whole packets has the same code.
    sizes = (size,) if static else (size, size + 1600)
    dtype = torch.bfloat16 if function is _scale_line else torch.float32
    x = _rows(1, sizes[-1], sizes[-1], str(DEVICE))[0].to(dtype)
    bound = _bind(function, x[:size], torch.empty(size, device=DEVICE), static=static)
    bound.set_config(_config(bound, lanes))
    for length in sizes:
        whole = torch.full((length + 8,), 7.0, device=DEVICE)
        v = x[:length]
        assert bound.kernel.bind((v, whole[:length])) is bound
        bound(v, whole[:length])
        expected = 2 * v.float() if function is _scale_line else v.sin()
        torch.testing.assert_close(whole[:length], expected, rtol=0, atol=1e-6)
        assert bool((whole[length:] == 7).all())
