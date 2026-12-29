"""``cute_merged_flat_packets``: a flattened tile's loads of a tensor it does
not cover (a part of a concatenation) take packets where a packet crosses
the tile's innermost dim, addressed by the remainder of the flat offset and
masked by a bound on it; the rewrite is an identity of the indices, masks
and addresses; the knob is offered by the binding's layout, changes a
config's code only where its lanes join coordinates, and absent or off it
leaves the code as it was.  ``test_cute_merged_flat_packets_cuda.py`` checks
the loaded values on a GPU.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import operator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import affine_vector_io
from helion._compiler.cute.autotune import search_surface
from helion._compiler.cute.flat_coordinates import FlatCoordinates
from helion._compiler.cute.flat_coordinates import FlatOffset
from helion._compiler.cute.lane_invariant_division import LaunchExtents
from helion._compiler.cute.lane_invariant_division import _Facts
from helion._compiler.cute.lane_invariant_division import uniform_load_predicates
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.flat_concat_kernels import KEY
from helion._testing.flat_concat_kernels import flat_config
from helion._testing.flat_concat_kernels import flat_config4
from helion._testing.flat_concat_kernels import relu_concat_of_a_cut_part
from helion._testing.flat_concat_kernels import relu_concat_of_a_placed_part
from helion._testing.flat_concat_kernels import relu_concat_planes
from helion._testing.flat_concat_kernels import relu_concat_rows_of_a_cut_part
from helion._testing.flat_concat_kernels import relu_concat_with_a_spare_channel
from helion._testing.realigned_load_kernels import concat3
from helion._testing.realigned_load_kernels import padded_planes
from helion._testing.realigned_load_kernels import relu_concat
from helion._testing.stored_row_kernels import doubled_rows_into

pytestmark = pytest.mark.cpu_only

PACKET = "_cute_load_v16b_if("


def _concat(
    channels: tuple[int, ...], plane: int, batch: int = 2, dtype=torch.bfloat16
):
    xs = [torch.zeros(batch, c, plane, dtype=dtype) for c in channels]
    out = torch.zeros(batch, sum(channels), plane, dtype=dtype)
    return cpu_bind(relu_concat if len(xs) == 2 else concat3, (*xs, out))


def _code(bound, config: dict[str, object]) -> str:
    return bound.to_code(bound.config_spec.normalized_config(helion.Config(**config)))


def test_a_packet_that_crosses_rows_loads_under_its_parts_bound() -> None:
    """Two parts of eight channels, rows of 101 bf16 elements, eight lanes:
    a packet crosses a row, the 1616 elements of an image's sixteen rows are
    a multiple of the lanes and so are the 808 of a part.  With the knob
    each part loads its packet at the offset's remainder by 1616, under
    that remainder's side of 808; without it the code is what it was."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _concat((8, 8), 101)
        on = _code(bound, flat_config(8, **{KEY: True}))
        off = _code(bound, flat_config(8, **{KEY: False}))
        assert off == _code(bound, flat_config(8))
    assert PACKET not in off and off.count(".load()") == 2
    assert ".load()" not in on
    assert on.count(PACKET + "x0.iterator") == on.count(PACKET + "x1.iterator") == 1
    assert "import load_v16b_if as _cute_load_v16b_if" in on
    first, second = (
        line for line in on.splitlines() if line.lstrip().startswith("_helion_affine")
    )
    # The first part at the remainder, the second 808 elements before it;
    # the tile's own bound stays in each predicate (the last tile is partial).
    assert "lane_base_0_1_2 % 1616 + 0) * cutlass.Int32(x0.layout.stride[2])" in first
    assert "lane_base_0_1_2 % 1616 < 808 and" in first and "< 3232" in first
    assert (
        "lane_base_0_1_2 % 1616 + 0 - 808) * cutlass.Int32(x1.layout.stride[2])"
        in second
    )
    assert "lane_base_0_1_2 % 1616 >= 808 and" in second and "< 3232" in second


def test_a_part_the_wrapper_places_gets_no_packet_on_the_traced_base() -> None:
    """The packets the knob adds rest on their tensor as the trace saw it:
    the base that aligns them, the strides they step by.  ``v0`` starts one
    bf16 element into its storage in this call and at offset 0 in the trace,
    and without the knob the loop loaded its elements one by one, which is
    right for any tensor.  So a loop with a tensor that the wrapper may
    have moved is the loop the config generates without the knob.  The
    same kernel over its inputs joins both parts."""
    x0 = torch.zeros(2 * 8 * 101 + 2, dtype=torch.bfloat16)[1:-1].view(2, 8, 101)
    x1 = torch.zeros(2, 8, 101, dtype=torch.bfloat16)
    out = torch.zeros(2, 16, 101, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat_of_a_placed_part, (x0, x1, out))
        on = _code(bound, flat_config(8, **{KEY: True}))
        assert on == _code(bound, flat_config(8))
        own = _code(_concat((8, 8), 101), flat_config(8, **{KEY: True}))
    assert PACKET not in on and on.count(".load()") == 2
    assert own.count(PACKET) == 2 and ".iterator.toint() %" not in own


def test_a_part_that_the_wrapper_cuts_from_an_argument_joins_nothing() -> None:
    """A view that the wrapper cuts by literals is launched with the layout
    of the trace, so the kernel is one the knob acts in
    (``launches_traced_tensors``), but it is not proven to start where the
    trace has it (``_moved_tensors``): the loop that loads it is the loop
    without the knob."""
    x0 = torch.zeros(3, 8, 101, dtype=torch.bfloat16)
    x1 = torch.zeros(2, 8, 101, dtype=torch.bfloat16)
    out = torch.zeros(2, 16, 101, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat_of_a_cut_part, (x0, x1, out))
        on = _code(bound, flat_config(8, **{KEY: True}))
        assert on == _code(bound, flat_config(8))
    assert PACKET not in on and on.count(".load()") == 2


def test_a_cut_part_joins_nothing_in_a_tile_that_its_lanes_do_not_divide() -> None:
    """A flat tile of 13 x 101 elements has origin/main's mark of an uneven
    tile, and the vectorizer emits the loop of such a tile from a copy of
    its own.  What it asks of a copy that joined coordinates it asks by the
    loop it was given: the part that the wrapper cuts is still a view the
    kernel makes, and the loop is the one without the knob."""
    x0 = torch.zeros(16, 101, dtype=torch.bfloat16)
    x1 = torch.zeros(5, 101, dtype=torch.bfloat16)
    out = torch.zeros(13, 101, dtype=torch.bfloat16)
    config = {
        "block_sizes": [1, 256],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, 8],
        "flatten_loops": [True],
    }
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat_rows_of_a_cut_part, (x0, x1, out))
        assert _code(bound, {**config, KEY: True}) == _code(bound, config)


def test_a_kernel_with_a_tensor_sized_by_a_number_of_the_call_joins_nothing() -> None:
    """The packets the knob adds rest on the strides of each tensor as the
    trace saw them, and the trace has as a literal what the wrapper reads
    at each call to make a tensor: here the channels of the output.  So a
    kernel with a tensor that not every launch has with the layout of the
    trace (``promote_output_axis.launches_traced_tensors``) has the loop
    without the knob, as for ``cute_realign_packet_loads``."""
    xs = [torch.zeros(2, 8, 101, dtype=torch.bfloat16) for _ in range(2)]
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat_with_a_spare_channel, (*xs, 0))
        on = _code(bound, flat_config(8, **{KEY: True}))
        assert on == _code(bound, flat_config(8))
    assert PACKET not in on and on.count(".load()") == 2


def test_sixteen_lanes_load_two_packets_a_part() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(_concat((64, 64), 3025), flat_config(16, **{KEY: True}))
    assert on.count(PACKET) == 4 and ".load()" not in on


def test_three_parts_and_a_conjunction_of_two_bounds() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        on = _code(_concat((8, 16, 8), 101), flat_config(8, **{KEY: True}))
    for name in ("x0", "x1", "x2"):
        assert on.count(f"{PACKET}{name}.iterator") == 1
    assert ".load()" not in on
    assert "% 3232 >= 808) & (" in on and "% 3232 < 2424)" in on


def test_a_packet_that_crosses_rows_and_planes_joins_three_coordinates() -> None:
    """``[N, C, 7, 7]`` tiled over its four dims: the lanes of a packet
    cross the rows of seven elements and the planes of 49; the tensor is
    contiguous across both, and 16 planes are a multiple of the lanes."""
    xs = [torch.zeros(2, 8, 7, 7, dtype=torch.bfloat16) for _ in range(2)]
    out = torch.zeros(2, 16, 7, 7, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), cpu_render_target():
        bound = cpu_bind(relu_concat_planes, (*xs, out))
        on = _code(bound, flat_config4(8, **{KEY: True}))
        assert _code(bound, flat_config4(8, **{KEY: False})) == _code(
            bound, flat_config4(8)
        )
    assert on.count(PACKET) == 2 and ".load()" not in on
    assert "% 784 + 0) * cutlass.Int32(x0.layout.stride[3])" in on
    assert "% 784 + 0 - 392) * cutlass.Int32(x1.layout.stride[3])" in on


@pytest.mark.parametrize(
    ("channels", "plane", "width"),
    [
        # An image's rows are no multiple of the lanes: 12 * 3025 % 8 == 4.
        ((5, 7), 3025, 8),
        # A part's rows are none: 8 * 101 % 16 == 8.
        ((8, 8), 101, 16),
        # No packet crosses a row: the lanes divide 104.
        ((8, 8), 104, 8),
    ],
)
def test_a_config_whose_lanes_join_nothing_renders_its_code(
    channels: tuple[int, ...], plane: int, width: int
) -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _concat(channels, plane)
        assert KEY in bound.config_spec._flat_fields()
        on = _code(bound, flat_config(width, **{KEY: True}))
        assert on == _code(bound, flat_config(width))


def test_an_unversioned_aot_bundle_joins_nothing() -> None:
    """A standalone export of an AOT bundle without versions does not take
    the predicated packet's import: in a binding whose code such a bundle
    may hold the knob moves nothing.  Nor does it in a stage of such a
    binding, which is rendered in an environment of its own while the
    kernel's waits (``CompileEnvironment.owners``: a companion root's code
    is the kernel's), as for ``cute_realign_packet_loads``."""
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _concat((8, 8), 101)
        on = _code(bound, flat_config(8, **{KEY: True}))
        assert PACKET in on
        stage = _concat((8, 8), 101)
        bound.config_spec.unversioned_aot_owner = True
        assert bound.config_spec.unversioned_aot_code
        held = _code(bound, flat_config(8, **{KEY: True}))
        assert PACKET not in held and held == _code(bound, flat_config(8))
        assert not stage.config_spec.unversioned_aot_code
        with bound.env, bound.env.suspend():
            assert CompileEnvironment.owners() == (bound.env,)
            staged = _code(stage, flat_config(8, **{KEY: True}))
            assert staged == _code(stage, flat_config(8))
        assert PACKET not in staged
        assert _code(stage, flat_config(8, **{KEY: True})) == on


def _lane_loop_accesses(code: str) -> list[tuple[int, int]]:
    """For each lane loop of ``code`` (a loop over ``vec_lane_*``): its
    element loads and its element stores."""
    return [
        (ast.unparse(loop).count(".load()"), ast.unparse(loop).count(").store("))
        for loop in ast.walk(ast.parse(code))
        if isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and loop.target.id.startswith("vec_lane")
    ]


@pytest.mark.parametrize(
    ("plane", "out_channels", "shift", "changes"),
    [
        # The tile's own output: one packet behind the lane loop without the
        # knob, and the parts' loads become packets.
        (101, 16, 0, True),
        # The same output off the packet boundary: elements stored between
        # element loads.
        (101, 16, 1, False),
        # An output of more channels than the tile walks, with rows that
        # the lanes divide: the parts' packets are loaded ahead of the lane
        # loop without the knob, and the elements stored behind them become
        # one packet (its prefix is a quotient of the lane's base).
        (104, 32, 0, True),
        # ... and with rows a packet crosses.
        (101, 32, 0, False),
    ],
)
def test_the_knob_leaves_a_fragments_loads_ahead_of_its_stores(
    plane: int, out_channels: int, shift: int, changes: bool
) -> None:
    """``cute_realign_packet_loads`` gives a fragment that ran the element
    loop the packets' order of accesses, every load ahead of its stores,
    and so takes a loop only where the tensors it stores through are
    proven apart for every call (``MemoryFacts.proven_apart``).  This knob
    asks that proof of a loop that both loads and stores
    (test_cute_affine_pointer_prefix.py, on the vectorizer's model), and
    the concatenation kernels give it no such loop: where the knob changes
    one, no lane loop of the code without it held an element store beside
    an element load (the store was one packet behind the lane loop, or the
    loads were packets ahead of it), and a loop that loads and stores
    element by element is left as it is.  So the knob changes the same
    loops in the code the binding generates for calls that nothing holds
    to the storage facts of its key, where the output is the caller's
    tensor."""
    with mock_cuda_unavailable(), cpu_render_target():
        xs = [torch.zeros(2, 8, plane, dtype=torch.bfloat16) for _ in range(2)]
        elements = 2 * out_channels * plane
        storage = torch.zeros(elements + 8, dtype=torch.bfloat16)
        out = storage[shift : shift + elements].view(2, out_channels, plane)
        bound = cpu_bind(relu_concat, (*xs, out))
        contexts = [contextlib.nullcontext]
        contexts.extend(codes_not_held_to_the_storage_facts(bound).values())
        for context in contexts:
            with context():
                off = _code(bound, flat_config(8))
                on = _code(bound, flat_config(8, **{KEY: True}))
            interleaved = any(
                loads and stores for loads, stores in _lane_loop_accesses(off)
            )
            assert (on != off) == changes
            assert interleaved != changes
            if changes:
                assert not any(stores for _loads, stores in _lane_loop_accesses(on))


def test_the_knob_gives_the_vectorizer_the_kernels_storage_facts() -> None:
    """The proof that a loop which loads and stores is held to
    (``MemoryFacts.proven_apart``) is read where the knob is on: the
    vectorizer gets the device function's facts, by which the output of a
    concatenation is apart from its parts in the binding's own code, and
    not in the code of calls that nothing holds to the storage facts."""
    # ``atomic_packets`` derives a class from the vectorizer when a pass first
    # imports it: ahead of the patch, which puts a function in its place.
    importlib.import_module("helion._compiler.cute.atomic_packets")
    seen: list[MemoryFacts | None] = []
    vectorizer = affine_vector_io._Vectorizer

    def spy(*args: object, **kwargs: object) -> object:
        memory = kwargs["memory"]
        assert memory is None or isinstance(memory, MemoryFacts)
        seen.append(memory)
        return vectorizer(*args, **kwargs)  # type: ignore[arg-type]

    with (
        mock_cuda_unavailable(),
        cpu_render_target(),
        patch.object(affine_vector_io, "_Vectorizer", spy),
    ):
        bound = _concat((8, 8), 101)
        _code(bound, flat_config(8))
        assert seen == [None]
        seen.clear()
        _code(bound, flat_config(8, **{KEY: True}))
        (memory,) = seen
        assert memory is not None and memory.proven_apart()
        for context in codes_not_held_to_the_storage_facts(bound).values():
            seen.clear()
            with context():
                _code(bound, flat_config(8, **{KEY: True}))
            (memory,) = seen
            assert memory is not None and not memory.proven_apart()


def test_the_knob_follows_the_structure_and_its_witnesses_the_layout() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        spec = _concat((8, 8), 101).config_spec
        assert KEY in spec._flat_fields()
        default = spec.default_config().config
        assert default.get(KEY, False) is False

        def carries(spec, config: dict[str, object]) -> bool:
            normalized = spec.normalized_config(
                helion.Config.from_dict(spec.default_config().config | config)
            ).config
            return search_surface._flattens_a_row_load(spec, normalized)

        on = spec.normalized_config(
            helion.Config.from_dict(default | flat_config(8) | {KEY: True})
        ).config
        assert on[KEY] is True
        assert carries(spec, flat_config(8))
        # Not where the tile is not flattened, or its lanes divide the rows
        # (101 elements: one lane only): no witness rides there.
        assert not carries(spec, flat_config(8) | {"flatten_loops": [False]})
        assert not carries(spec, flat_config(1))
        # Rows that are a multiple of the lanes: the knob is offered by the
        # kernel's structure at every shape, and changes nothing at this one.
        bound = _concat((8, 8), 112)
        assert KEY in bound.config_spec._flat_fields()
        assert not carries(bound.config_spec, flat_config(8))
        assert _code(bound, flat_config(8, **{KEY: True})) == _code(
            bound, flat_config(8)
        )
        # Rows with a gap behind each (inputs whose planes are padded): the
        # tensors are not contiguous across them.
        _storage, x0 = padded_planes(2, 8, 101, torch.bfloat16, "cpu")
        _storage, x1 = padded_planes(2, 8, 101, torch.bfloat16, "cpu")
        out = torch.zeros(2, 16, 101, dtype=torch.bfloat16)
        bound = cpu_bind(relu_concat, (x0, x1, out))
        assert KEY in bound.config_spec._flat_fields()
        assert not carries(bound.config_spec, flat_config(8))
        assert _code(bound, flat_config(8, **{KEY: True})) == _code(
            bound, flat_config(8)
        )
        # A kernel that loads no row of a packet dtype: rejected, and an
        # explicit False (a config tuned where the knob was offered) dropped.
        x = torch.zeros(64, 1021, dtype=torch.int64)
        rows = torch.zeros(64, 1024, dtype=torch.int64)[:, :1021]
        spec = cpu_bind(doubled_rows_into, (x, rows)).config_spec
        assert KEY not in spec._flat_fields()
        default = spec.default_config().config
        with pytest.raises(exc.InvalidConfig, match=f"{KEY} requires"):
            spec.normalized_config(helion.Config.from_dict(default | {KEY: True}))
        off = spec.normalized_config(helion.Config.from_dict(default | {KEY: False}))
        assert KEY not in off.config


def test_witnesses_ride_on_seeds_that_flatten_with_lanes_across_rows() -> None:
    with mock_cuda_unavailable(), cpu_render_target():
        bound = _concat((64, 64), 3025, batch=16)
        spec = bound.config_spec
        (group,) = (
            group for group in spec.compiler_coverage_groups if group.key == KEY
        )
        assert group.domain == (False, True)
        assert group.witnesses
        for witness in group.witnesses:
            assert witness.value is True
            carrier = witness.carrier.config
            assert carrier.get(KEY, False) is False
            assert search_surface._flattens_a_row_load(spec, carrier)
            on = bound.to_code(
                spec.normalized_config(helion.Config.from_dict(carrier | {KEY: True}))
            )
            assert PACKET in on
            assert PACKET not in bound.to_code(spec.normalized_config(witness.carrier))


# The lane loop of a flattened ``[16, 128, 3025]`` tile as the affine
# vectorizer receives it: a concatenation of two ``[16, 64, 3025]`` parts.
_FLAT_TILE = """
pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
offsets_base = pid_flat * _BLOCK + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
v_0 = 64
for lane_0 in range(1):
    lane_base = offsets_base + cutlass.Int32(lane_0) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = lane_base + cutlass.Int32(vec_lane)
        indices_2 = offsets % 3025
        indices_1 = offsets // 3025 % 128
        indices_0 = offsets // 387200
        v_1 = operator.lt(indices_1, v_0)
        v_3 = operator.ge(indices_1, v_0)
        load = (x0.iterator + cutlass.Int32(indices_0) * cutlass.Int32(x0.layout.stride[0]) + cutlass.Int32(indices_1) * cutlass.Int32(x0.layout.stride[1]) + cutlass.Int32(indices_2) * cutlass.Int32(x0.layout.stride[2])).load() if v_1 else None
        v_8 = indices_1 - v_0
        load_1 = (x1.iterator + cutlass.Int32(indices_0) * cutlass.Int32(x1.layout.stride[0]) + cutlass.Int32(cutlass.Int32(v_8)) * cutlass.Int32(x1.layout.stride[1]) + cutlass.Int32(indices_2) * cutlass.Int32(x1.layout.stride[2])).load() if v_3 and cutlass.Int32(v_8) < 64 else None
        log.append((offsets, load, load_1))
"""
_STRIDES = {
    (name, dim): stride
    for name in ("x0", "x1")
    for dim, stride in enumerate((193600, 3025, 1))
}
_LAUNCH = LaunchExtents(threads=(128, 1, 1), blocks=(6050, 1, 1))


def _joined(
    source: str = _FLAT_TILE,
    *,
    strides: dict[tuple[str, int], int] | None = None,
    launch: LaunchExtents | None = _LAUNCH,
) -> tuple[list[ast.stmt], str | None]:
    """``source`` with the copy of its vector loop that
    ``uniform_load_predicates`` returns in the loop's place, and the copy's
    text (None where the proof changed nothing)."""
    body = ast.parse(source).body
    copies = uniform_load_predicates(
        body,
        constexpr_values={"_BLOCK": 1024},
        launch=launch,
        merged_flat_strides=_STRIDES if strides is None else strides,
    )
    if not copies:
        return body, None
    (copy,) = copies.values()
    outer = body[-1]
    assert isinstance(outer, ast.For)
    assert id(outer.body[-1]) in copies
    outer.body[-1] = copy
    return body, ast.unparse(copy)


def test_the_copy_addresses_by_the_bases_remainder() -> None:
    _body, text = _joined()
    assert text is not None
    assert "v_1 = lane_base % 387200 < 193600" in text
    assert "v_3 = lane_base % 387200 >= 193600" in text
    assert (
        "(x0.iterator + cutlass.Int32(indices_0) * cutlass.Int32(x0.layout.stride[0])"
        " + cutlass.Int32(lane_base % 387200 + vec_lane)"
        " * cutlass.Int32(x0.layout.stride[2])).load() if v_1"
    ) in text
    assert (
        "+ cutlass.Int32(lane_base % 387200 + vec_lane - 193600)"
        " * cutlass.Int32(x1.layout.stride[2])).load()"
        " if v_3 and lane_base % 387200 < 387200"
    ) in text
    # The outer coordinate is one value a packet without the knob too.
    assert "indices_0 = lane_base // 387200" in text


def test_the_copies_that_joined_coordinates_are_named() -> None:
    """``joined`` takes the ``id`` of each copy whose coordinates were
    joined, which the vectorizer holds to the storage proof where the loop
    loads and stores (``_Vectorizer.joined``); not that of a copy that only
    divides the lane's quotients, as without the knob.  Each comes with the
    copy of its loop that only divides, which the vectorizer tries where it
    refuses the joined one."""
    texts = []
    for strides in (_STRIDES, None):
        joined: dict[int, ast.For | None] = {}
        copies = uniform_load_predicates(
            ast.parse(_FLAT_TILE).body,
            constexpr_values={"_BLOCK": 1024},
            launch=_LAUNCH,
            merged_flat_strides=strides,
            joined=joined,
        )
        (copy,) = copies.values()
        assert list(joined) == ([id(copy)] if strides else [])
        divided = joined.get(id(copy), copy)
        assert divided is not None
        texts.append(ast.unparse(divided))
    assert texts[0] == texts[1]
    assert "lane_base % 387200" not in texts[0]


# A third tensor that the tile covers, loaded coordinate by coordinate.
_WHOLE_TILE = _FLAT_TILE.replace(
    "        log.append((offsets, load, load_1))",
    "        load_2 = (y.iterator + cutlass.Int32(indices_0) * cutlass.Int32(y.layout.stride[0])"
    " + cutlass.Int32(indices_1) * cutlass.Int32(y.layout.stride[1])"
    " + cutlass.Int32(indices_2) * cutlass.Int32(y.layout.stride[2])).load()\n"
    "        log.append((offsets, load, load_1, load_2))",
)
_TILE_STRIDES = {("y", dim): stride for dim, stride in enumerate((387200, 3025, 1))}


def test_a_tensor_the_tile_covers_is_addressed_by_the_offset() -> None:
    """All three coordinates join: the outermost one does not wrap, so the
    remainder is the offset itself."""
    _body, text = _joined(_WHOLE_TILE, strides=_STRIDES | _TILE_STRIDES)
    assert text is not None
    assert (
        "(y.iterator + cutlass.Int32(lane_base + vec_lane)"
        " * cutlass.Int32(y.layout.stride[2])).load()"
    ) in text


class _Pointer:
    """A tensor's address: the element it points at; ``load`` names it."""

    def __init__(self, name: str, offset: int = 0) -> None:
        self.name = name
        self.offset = offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.name, self.offset + offset)

    def load(self) -> tuple[str, int]:
        return self.name, self.offset


def _run(body: list[ast.stmt], pid: int, tid: int) -> list[tuple[object, ...]]:
    log: list[tuple[object, ...]] = []
    strides = _STRIDES | _TILE_STRIDES
    namespace = {
        "cutlass": SimpleNamespace(Int32=int, range_constexpr=range),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: (pid, 0, 0), thread_idx=lambda: (tid, 0, 0)
            )
        ),
        "operator": operator,
        "_BLOCK": 1024,
        "log": log,
        **{
            name: SimpleNamespace(
                iterator=_Pointer(name),
                layout=SimpleNamespace(
                    stride=tuple(strides[name, dim] for dim in range(3))
                ),
            )
            for name in ("x0", "x1", "y")
        },
    }
    module = ast.fix_missing_locations(ast.Module(body, []))
    exec(compile(module, "tile", "exec"), namespace)
    return log


def _boundary_packets() -> list[int]:
    """The packets of eight elements around every boundary a coordinate
    crosses (a row, a part, an image) and the tile's last ones."""
    packets = set()
    for boundary in (0, 3025, 193600, 387200, 5 * 387200 + 193600, 16 * 387200):
        for packet in range(boundary // 8 - 2, boundary // 8 + 3):
            if 0 <= packet < 16 * 387200 // 8:
                packets.add(packet)
    return sorted(packets)


@pytest.mark.parametrize(
    ("source", "bound"),
    [
        (_FLAT_TILE, 64),
        # A tensor that the tile covers, beside the two parts.
        (_WHOLE_TILE, 64),
        # Parts of 63 and 65 rows: the pointers join, off a packet boundary,
        # and the bounds, which the lanes do not divide, stay per lane.
        (_FLAT_TILE.replace("v_0 = 64", "v_0 = 63"), 63),
    ],
)
def test_the_copy_loads_the_elements_the_loop_loads(source: str, bound: int) -> None:
    """Every index, mask and address is the loop's: both run on integers."""
    original = ast.parse(source).body
    joined, text = _joined(source, strides=_STRIDES | _TILE_STRIDES)
    assert text is not None and "% 387200 + vec_lane" in text
    for packet in _boundary_packets():
        pid, tid = divmod(packet, 128)
        expected = _run(original, pid, tid)
        assert _run(joined, pid, tid) == expected
        # (the model loads what a concatenation of the two parts reads)
        for offset, first, second, *whole in expected:
            image, element = divmod(offset, 387200)
            row = element // 3025
            if row < bound:
                assert first == ("x0", image * 193600 + element) and second is None
            elif row - bound < 64:
                part = image * 193600 + element - bound * 3025
                assert first is None and second == ("x1", part)
            else:
                assert first is None and second is None
            assert whole in ([], [("y", offset)])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # The second coordinate's stride is not the row's extent times the
        # first's: the tensor's rows do not follow one another.
        ({("x0", 1): 3026, ("x1", 1): 3026}, "strides"),
        ({("x0", 2): 2, ("x1", 2): 2}, "strides"),
    ],
)
def test_rows_with_a_gap_keep_their_coordinates(
    change: dict[tuple[str, int], int], reason: str
) -> None:
    _body, text = _joined(strides=_STRIDES | change)
    assert text is not None, reason
    assert "lane_base % 387200 + vec_lane" not in text
    assert "cutlass.Int32(indices_1) * cutlass.Int32(x0.layout.stride[1])" in text
    # A bound on a coordinate is a bound on the remainder whatever the
    # tensors' strides.
    assert "v_1 = lane_base % 387200 < 193600" in text


def test_an_offset_that_is_not_proven_nonnegative_keeps_its_coordinates() -> None:
    """Without the launch's extents the base has no bound: its quotients
    and remainders are not known to be those of a nonnegative integer."""
    _body, text = _joined(launch=None)
    assert text is not None
    assert "% 387200" not in text
    assert "v_1 = operator.lt(indices_1, v_0)" in text
    assert "indices_0 = lane_base // 387200" in text


def test_a_remainder_the_lanes_do_not_divide_is_not_compared() -> None:
    # 100 rows of 3025 elements are no multiple of the eight lanes: no
    # remainder by them is the base's plus the lane, and nothing changes.
    source = _FLAT_TILE.replace("% 128", "% 100").replace("387200", "302500")
    _body, text = _joined(source)
    assert text is None
    # A bound of 63 rows is none either: the comparison stays per lane.
    _body, text = _joined(_FLAT_TILE.replace("v_0 = 64", "v_0 = 63"))
    assert text is not None
    assert "v_1 = operator.lt(indices_1, v_0)" in text
    assert "v_3 = operator.ge(indices_1, v_0)" in text


def test_a_shift_that_can_wrap_int32_is_no_coordinate() -> None:
    """The kernel adds a shift in 32 bits.  ``indices_1 + 2147483640`` wraps
    from channel 8 on, where the kernel's comparison of it with 2147483640
    is true and the same comparison of integers is false: such a sum is no
    coordinate, and its comparison keeps its spelling.  The outermost
    quotient is bounded by the offset's upper bound."""

    def expr(source: str) -> ast.expr:
        return ast.parse(source, mode="eval").body

    # The pass's own facts: constants through casts and names, and the
    # names whose value holds an unsigned cast (``u_0 = cutlass.Uint32(64)``).
    facts = _Facts(set(), set(), {}, {"v_0": 64, "u_0": 64}, {}, False)
    facts.unsigned.add("u_0")
    # A flat [20, 128, 3025] tile: offsets up to 20 * 387200 - 1.
    offsets = {"offsets": FlatOffset(expr("lane_base"), 20 * 387200 - 1)}
    flat = FlatCoordinates({}, "vec_lane", 8, facts.constant_of, facts.holds_unsigned)
    channel = flat.coordinate(expr("offsets // 3025 % 128"), offsets)
    plane = flat.coordinate(expr("offsets // 387200"), offsets)
    assert channel is not None and plane is not None
    flat.bind("indices_1", channel)
    flat.bind("indices_0", plane)
    shifted = flat.coordinate(expr("indices_1 - 64"), offsets)
    assert shifted is not None and shifted.shift == -64
    # Channels 0 to 127, planes 0 to 19.
    limit = 2**31 - 1
    assert flat.coordinate(expr(f"indices_1 + {limit - 127}"), offsets) is not None
    assert flat.coordinate(expr(f"indices_1 + {limit - 126}"), offsets) is None
    assert flat.coordinate(expr(f"indices_0 + {limit - 19}"), offsets) is not None
    assert flat.coordinate(expr(f"indices_0 + {limit - 18}"), offsets) is None
    assert flat.coordinate(expr(f"indices_1 - {limit + 1}"), offsets) is not None
    assert flat.coordinate(expr(f"indices_1 - {limit + 2}"), offsets) is None
    wrapped = expr("operator.lt(cutlass.Int32(indices_1 + 2147483640), 2147483640)")
    assert ast.unparse(flat.rewrite(wrapped, offsets)) == ast.unparse(wrapped)
    assert flat.rewrites == 0
    # (the same comparison of a shift that fits is one of the remainder)
    fits = expr("operator.lt(cutlass.Int32(indices_1 + 64), 128)")
    assert ast.unparse(flat.rewrite(fits, offsets)) == "lane_base % 387200 < 193600"
    # Under an unsigned cast the kernel's arithmetic is unsigned:
    # ``Uint32(indices_1) - 64`` wraps below channel 64, where the kernel's
    # ``< 64`` is false and the integers' is true.  No shift below zero and
    # no negative bound there; a signed cast around it is signed again.
    assert flat.coordinate(expr("cutlass.Uint32(indices_1) - 64"), offsets) is None
    assert flat.coordinate(expr("cutlass.Uint32(indices_1) + 64"), offsets) is not None
    signed = flat.coordinate(
        expr("cutlass.Int32(cutlass.Uint32(indices_1)) - 64"), offsets
    )
    assert signed is not None and signed.shift == -64 and not signed.unsigned
    before = flat.rewrites
    for source in (
        "operator.lt(cutlass.Uint32(indices_1) - 64, 64)",
        "operator.ge(cutlass.Uint32(indices_1), -64)",
    ):
        kept = expr(source)
        assert ast.unparse(flat.rewrite(kept, offsets)) == ast.unparse(kept)
    assert flat.rewrites == before
    unsigned = expr("operator.lt(cutlass.Uint32(indices_1), 64)")
    assert ast.unparse(flat.rewrite(unsigned, offsets)) == "lane_base % 387200 < 193600"
    # The same where the unsigned operand is elsewhere: in the decode, in
    # the shift or in the bound, by a cast or by a name that holds one.
    decoded = flat.coordinate(expr("cutlass.Uint32(offsets) // 3025 % 128"), offsets)
    assert decoded is not None and decoded.unsigned
    flat.bind("u_1", decoded)
    for source in (
        "cutlass.Uint32(offsets) // 3025 % 128 - 64",
        "offsets // cutlass.Uint32(3025) % 128 - 64",
        "u_1 - 64",
        "indices_1 - cutlass.Uint32(64)",
        "indices_1 - u_0",
    ):
        assert flat.coordinate(expr(source), offsets) is None, source
    before = flat.rewrites
    for source in (
        "operator.lt(u_1 - 64, 64)",
        "operator.lt(indices_1 - cutlass.Uint32(64), 64)",
        "operator.lt(indices_1 - 64, cutlass.Uint32(64))",
        "operator.lt(indices_1 - v_0, u_0)",
    ):
        kept = expr(source)
        assert ast.unparse(flat.rewrite(kept, offsets)) == ast.unparse(kept), source
    assert flat.rewrites == before
    # (signed, the shifted comparison is one of the remainder, and an
    # unsigned bound on a coordinate that is never negative is too)
    signed_shift = expr("operator.lt(indices_1 - v_0, 64)")
    assert ast.unparse(flat.rewrite(signed_shift, offsets)) == (
        "lane_base % 387200 < 387200"
    )
    unsigned_bound = expr("operator.lt(indices_1, u_0)")
    assert ast.unparse(flat.rewrite(unsigned_bound, offsets)) == (
        "lane_base % 387200 < 193600"
    )


def test_a_rebound_base_ends_its_coordinates() -> None:
    """A coordinate is of the offset it was decoded from: once the base is
    another value, a name still bound to it joins nothing."""
    source = _FLAT_TILE.replace(
        "        v_1 = operator.lt",
        "        lane_base = lane_base + 8\n        v_1 = operator.lt",
    )
    _body, text = _joined(source)
    assert text is None or (
        "% 387200" not in text and "v_1 = operator.lt(indices_1, v_0)" in text
    )
