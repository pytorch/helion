"""A thread's sums of its atomic adds to the same elements (``cute_atomic_add_slots``,
``helion/_compiler/cute/atomic_add_slots.py``)."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.atomic_add_slots import _adds
from helion._compiler.cute.atomic_add_slots import _Bindings
from helion._compiler.cute.atomic_add_slots import _place
from helion._compiler.cute.backend import CuteBackend
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import multi_shape_fingerprint
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dsl_compile import compile_launches
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    # The tests read the generated code, which HELION_INTERPRET=1 bypasses.
    skipIfRefEagerMark("requires compiler IR"),
]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows(ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    for rows, cols in hl.tile(x.shape):
        hl.atomic_add(table, [ids[rows], cols], x[rows, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_whole_rows(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows], slice(None)], x[rows, :])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_twice(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """Into two tables, the second one at wrapped negative indices."""
    for rows, cols in hl.tile(x.shape):
        value = x[rows, cols]
        row = ids[rows]
        hl.atomic_add(table, [row, cols], value)
        below = row - other.size(0)
        hl.atomic_add(
            other, [torch.where(below < 0, below + other.size(0), below), cols], value
        )
    return other


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _histogram(ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], x[rows])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_rows_in_a_loop(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for rows in hl.tile(x.size(0)):
        target = ids[rows]
        for cols in hl.tile(x.size(1)):
            hl.atomic_add(table, [target, cols], x[rows, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_row_at_a_time(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for row in hl.tile(x.size(0), block_size=1):
        target = ids[row]
        for cols in hl.tile(x.size(1)):
            hl.atomic_add(table, [target, cols], x[row, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _histogram_and_copy(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """Two nests, of which one adds."""
    copy = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        copy[rows] = x[rows] * 2
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], x[rows])
    return copy


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sums(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """(The kernel knows the element of each add: no lookup.)"""
    for rows, cols in hl.tile(x.shape):
        hl.atomic_add(table, [0, cols], x[rows, cols].sum(0))
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_elements(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """``table.scatter_add(0, ids, x)``."""
    for rows, cols in hl.tile(x.shape):
        hl.atomic_add(table, [ids[rows, cols], cols.index[None, :]], x[rows, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _move_elements(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """Each element looks up how far it goes from its own row."""
    for rows, cols in hl.tile(x.shape):
        row = rows.index[:, None] + ids[rows, cols]
        hl.atomic_add(table, [row, cols.index[None, :]], x[rows, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_beside_a_half_table(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile(x.shape):
        value = x[rows, cols]
        hl.atomic_add(table, [ids[rows], cols], value)
        hl.atomic_add(half, [ids[rows], cols], value.to(torch.float16))
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_the_first_columns(
    ids: torch.Tensor, x: torch.Tensor, count: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([x.size(0), count]):
        hl.atomic_add(table, [ids[rows], cols], x[rows, cols])
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_and_look(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """(The second add sees the first one if a call passes one tensor for both.)"""
    seen = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], x[rows])
        seen[rows] = hl.atomic_add(other, [ids[rows]], 0)
    return seen


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_a_list(
    ids: torch.Tensor, x: torch.Tensor, tables: list[torch.Tensor]
) -> None:
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(tables[0], [ids[rows]], x[rows])
        hl.atomic_add(tables[1], [ids[rows]], x[rows])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tickets(ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    taken = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        taken[rows] = hl.atomic_add(table, [ids[rows]], x[rows])
    return taken


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_in_an_order(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor, sem: hl.constexpr
) -> torch.Tensor:
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], x[rows], sem=sem)
    return table


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_back(ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    seen = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], x[rows])
        seen[rows] = table[ids[rows]]
    return seen


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _behind_a_barrier(
    ids: torch.Tensor, x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    twice = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        twice[rows] = x[rows] * 2
    hl.barrier()
    for rows in hl.tile(x.size(0)):
        hl.atomic_add(table, [ids[rows]], twice[rows])
    return table


def _args(
    *shape: int, dtype: torch.dtype = torch.float32, table: int = 100
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(shape[0], dtype=torch.int64),
        torch.zeros(shape, dtype=dtype),
        torch.zeros(table, *shape[1:], dtype=dtype),
    )


def _element_args(rows: int, columns: int) -> tuple[torch.Tensor, ...]:
    """An index for each element."""
    _, x, table = _args(rows, columns, table=2 * rows)
    return torch.zeros(rows, columns, dtype=torch.int64), x, table


def _code(kernel: helion.Kernel, args: tuple[object, ...], **config: object) -> str:
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )


def _held(code: str) -> list[tuple[str, str]]:
    """The loops over which the kernel in ``code`` holds sums back, each with its source,
    by the slots that are cleared ahead of it and added to the table behind it."""
    (kernel,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    found = []
    for node in ast.walk(kernel):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for index, statement in enumerate(body):
            text = ast.unparse(statement)
            if isinstance(statement, ast.For) or not text.endswith(".clear()"):
                continue
            slots = text.removesuffix(".clear()")
            (loop,) = [s for s in body[index:] if isinstance(s, ast.For)][:1]
            behind = body[body.index(loop) + 1 :]
            assert f"{slots}.flush()" in [ast.unparse(s) for s in behind], code
            found.append((slots, ast.unparse(loop)))
    return found


_HELPER = "_cute_atomic_add_slots("
_ROWS = {"block_sizes": [256, 64], "num_threads": [4, 16], "cute_vector_widths": [1, 4]}


def test_a_thread_holds_its_sums_over_its_rows() -> None:
    code = _code(_add_rows, _args(4096, 64), **_ROWS, cute_atomic_add_slots=4)
    ((slots, loop),) = _held(code)
    assert loop.startswith("for lane_0 in range(64):")
    assert f"{slots} = _cute_atomic_add_slots(table, slots=4, copies=1, width=4)" in (
        code
    )
    # One add of a packet, and none that leaves the thread in the loop.
    assert loop.count(f"{slots}.add(0, cute.crd2idx((") == 1
    assert "_cute_red_add_f32_vec(" not in code
    assert "cute.arch.atomic_add(" not in code


def test_without_the_option_every_add_leaves_the_thread() -> None:
    config = {**_ROWS, "cute_lane_unroll": 4}
    plain = _code(_add_rows, _args(4096, 64), **config)
    assert _HELPER not in plain
    assert plain.count("_cute_red_add_f32_vec(") == 1
    assert _code(_add_rows, _args(4096, 64), **config, cute_atomic_add_slots=0) == plain


def test_each_unrolled_add_has_slots_of_its_own() -> None:
    # Single adds of four columns each: with slots in common, the first columns would
    # take them all.
    config = {"block_sizes": [256, 64], "num_threads": [4, 16], "cute_lane_unroll": 4}
    code = _code(_add_rows, _args(4096, 64), **config, cute_atomic_add_slots=2)
    ((slots, loop),) = _held(code)
    assert "slots=2, copies=4, width=1)" in code
    assert f"{slots}.add(lane_1, cute.crd2idx((" in loop


def test_a_thread_that_walks_the_columns_of_a_row_holds_nothing() -> None:
    # Each of its adds goes to another element than the one before it.
    config = {"block_sizes": [256], "num_threads": [32, 8], "reduction_loops": [None]}
    code = _code(_add_whole_rows, _args(4096, 64), **config, cute_atomic_add_slots=4)
    assert _HELPER not in code
    assert "cute.arch.atomic_add(" in code


def test_an_unrolled_loop_that_starts_at_one_keeps_single_adds() -> None:
    # Its index would take the last copy of the add past its slots. (No pass puts an
    # atomic add into such a loop so far.)
    def place(bounds: str) -> object:
        body = ast.parse(
            "for row in range(64):\n"
            "    i = (ids.iterator + row).load()\n"
            f"    for lane in cutlass.range_constexpr({bounds}):\n"
            "        cute.arch.atomic_add((table.iterator + cute.crd2idx((i, lane), "
            "table.layout)).llvm_ptr, val=v, sem='relaxed')"
        ).body
        (add,) = _adds(body, frozenset({"table"}), {})
        return _place(add, _Bindings(body))

    assert place("4") is not None
    assert place("1, 4") is None


def test_offsets_of_64_bits(tmp_path: Path) -> None:
    kernel, args = with_index_type(_add_rows, torch.int64), _args(4096, 64)
    code = _code(kernel, args, **_ROWS, cute_atomic_add_slots=4)
    assert len(_held(code)) == 1
    assert "copies=1, width=4, wide_offsets=True)" in code
    source = tmp_path / "generated.py"
    source.write_text(code)
    assert compile_launches(source, kernel.name, args)


@pytest.mark.parametrize(
    ("kernel", "one_list", "sums"),
    [(_add_and_look, False, 1), (_add_to_a_list, True, 2)],
)
def test_calls_that_may_share_memory_keep_single_adds(
    kernel: helion.Kernel, one_list: bool, sums: int
) -> None:
    # The binding holds its own calls to tensors that are apart. An Inductor graph and a
    # module exported without that fact can pass one tensor for two.
    ids, x, table = _args(4096, dtype=torch.int32)
    tables = [table, torch.zeros_like(table)]
    config = helion.Config(
        block_sizes=[2048], num_threads=[32], cute_atomic_add_slots=4
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (ids, x, *([tables] if one_list else tables)))
        assert len(_held(bound.to_code(config))) == sums
        for name, context in codes_not_held_to_the_storage_facts(bound).items():
            with context():
                assert _HELPER not in bound.to_code(config), name


def test_the_file_of_an_aot_cache_keeps_single_adds(tmp_path: Path) -> None:
    # It takes a fixed set of Helion's helpers.
    with cpu_render_target():
        args = _args(4096)
        bound = cpu_bind(_histogram, args)
        spec = bound.config_spec
        # As ``AOTAutotuneCache._hold_to_exported_code`` takes the binding:
        assert spec.seeds_rest_on_addresses
        spec.unversioned_aot_owner = True
        bound._rank_compiler_seeds_again(args)
        assert not any(
            "cute_atomic_add_slots" in seed.config
            for seed in spec.compiler_seed_configs
        )
        config = helion.Config(
            block_sizes=[2048], num_threads=[32], cute_atomic_add_slots=4
        )
        code = bound.to_code(config)
    assert _HELPER not in code
    assert generate_standalone_file(_histogram.name, [code], "", tmp_path).exists()


def test_more_sums_than_registers_are_refused() -> None:
    # Nine sums and nine offsets for each of 16 columns.
    config = {"block_sizes": [256, 64], "num_threads": [4, 4], "cute_lane_unroll": 4}
    with pytest.raises(helion.exc.InvalidConfig, match="take 288 registers"):
        _code(_add_rows, _args(4096, 64), **config, cute_atomic_add_slots=8)


@pytest.mark.parametrize(
    ("kernel", "args", "seed"),
    [
        pytest.param(
            _add_rows,
            _args(4096, 64),
            {
                "block_sizes": [128, 64],
                "num_threads": [2, 16],
                "cute_vector_widths": [1, 4],
                "cute_lane_layouts": ["strided", "blocked"],
            },
            id="a_packet_for_each_thread",
        ),
        pytest.param(
            _add_rows,
            _args(4096, 1024, dtype=torch.bfloat16),
            {
                "block_sizes": [64, 256],
                "num_threads": [1, 32],
                "cute_vector_widths": [1, 8],
                "cute_lane_layouts": ["strided", "blocked"],
            },
            id="a_warp_of_packets",
        ),
        pytest.param(
            _add_rows,
            _args(4096, 64, dtype=torch.int32),
            {
                "block_sizes": [64, 32],
                "num_threads": [1, 32],
                "cute_vector_widths": [1, 1],
                "cute_lane_layouts": ["strided", "blocked"],
            },
            id="no_packets_of_int32",
        ),
        # (``num_threads`` has the rows first, the other two lists the slice.)
        pytest.param(
            _add_whole_rows,
            _args(4096, 100),
            {
                "block_sizes": [64],
                "num_threads": [1, 32],
                "cute_vector_widths": [4, 1],
                "cute_lane_layouts": ["blocked", "strided"],
                "reduction_loops": [128],
            },
            id="a_row_padded_to_packets",
        ),
        pytest.param(
            _histogram,
            _args(4096),
            {
                "block_sizes": [2048],
                "num_threads": [32],
                "cute_lane_layouts": ["strided"],
            },
            id="no_columns",
        ),
        # (Neighbors go to different rows of the table.)
        pytest.param(
            _add_elements,
            _element_args(4096, 64),
            {
                "block_sizes": [64, 32],
                "num_threads": [1, 32],
                "cute_vector_widths": [1, 1],
                "cute_lane_layouts": ["strided", "blocked"],
            },
            id="a_lookup_for_each_element",
        ),
        # (16 bytes of the fp32 table, not of the one without slots.)
        pytest.param(
            _add_beside_a_half_table,
            (*_args(4096, 64), torch.zeros(100, 64, dtype=torch.float16)),
            {
                "block_sizes": [128, 64],
                "num_threads": [2, 16],
                "cute_vector_widths": [1, 4],
                "cute_lane_layouts": ["strided", "blocked"],
            },
            id="a_table_without_slots_beside_it",
        ),
    ],
)
def test_the_seed_gives_each_thread_64_rows(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    seed: dict[str, object],
    tmp_path: Path,
) -> None:
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        (found,) = [
            config
            for config in spec.compiler_seed_configs
            if "cute_atomic_add_slots" in config.config
        ]
        code = bound.to_code(spec.normalized_config(found))
    options = {"cute_atomic_add_slots": 4, "cute_lane_unroll": 4}
    assert found.config == seed | options
    # What a search times first is what it is without this seed.
    assert found not in spec.autotuner_lead_seeds
    assert spec.compiler_seed_configs[0] != found
    assert len(_held(code)) == 1, code
    # The CuTe DSL takes the kernel: its loops carry the registers.
    source = tmp_path / "generated.py"
    source.write_text(code)
    assert compile_launches(source, kernel.name, args)


def test_the_seed_leaves_the_other_nests_as_they_are() -> None:
    with cpu_render_target():
        spec = cpu_bind(_histogram_and_copy, _args(4096)).config_spec
    (seed,) = [
        config.config
        for config in spec.compiler_seed_configs
        if "cute_atomic_add_slots" in config.config
    ]
    default = spec.default_config().config
    assert seed["block_sizes"] == [default["block_sizes"][0], 2048]


def test_columns_up_to_a_loaded_number() -> None:
    # No tile has a known number of them: the kernel binds, and gets its seed.
    ids, x, table = _args(4096, 64)
    args = (ids, x, torch.tensor(50), table)
    with cpu_render_target():
        bound = cpu_bind(_add_the_first_columns, args)
        spec = bound.config_spec
        (seed,) = [
            config
            for config in spec.compiler_seed_configs
            if "cute_atomic_add_slots" in config.config
        ]
        assert len(_held(bound.to_code(spec.normalized_config(seed)))) == 1


def test_the_search_space_is_the_same_for_every_length_of_a_row() -> None:
    # ``autotune_multi`` takes shapes of one search space alone. Rows of 8192 fp32 take
    # 2048 threads in packets, more than a block has: they get no seed.
    with cpu_render_target():
        spaces = {}
        for columns in (2047, 4096, 8192):
            bound = cpu_bind(_add_whole_rows, _args(4096, columns))
            spaces[columns] = bound.config_spec.structural_fingerprint()
    assert spaces[2047] == spaces[4096] == spaces[8192]


def test_bindings_without_slots_share_a_search_with_those_that_have_them() -> None:
    # Whether a binding has slots depends on the memory of its tensors, their type and the
    # order of the adds. ``autotune_multi`` takes the bindings together as before.
    ids, x, table = _args(4096, dtype=torch.int64, table=4096)
    rows = torch.stack([x, table])
    with cpu_render_target():
        bound = cpu_bind(_add_in_an_order, (ids, x, table, "relaxed"))
        assert bound.config_spec.cute_atomic_add_slots_enabled
        for args in (
            (ids, rows[0], rows[1], "relaxed"),
            (*_args(4096, dtype=torch.float16, table=4096), "relaxed"),
            (ids, x, table, "acq_rel"),
        ):
            other = cpu_bind(_add_in_an_order, args)
            assert not other.config_spec.cute_atomic_add_slots_enabled
            mine = multi_shape_fingerprint(bound, other)
            assert multi_shape_fingerprint(other, bound) == mine


@pytest.mark.parametrize("first", ["relaxed", "acq_rel"])
def test_autotune_multi_takes_both_orders_of_the_adds(first: str) -> None:
    class ReachedSearch(Exception):
        pass

    args = _args(4096, dtype=torch.int64, table=4096)
    cases = [(*args, "relaxed"), (*args, "acq_rel")]
    if first == "acq_rel":
        cases.reverse()
    with (
        cpu_render_target(),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch.object(CuteBackend, "autotune", side_effect=ReachedSearch),
        pytest.raises(ReachedSearch),
    ):
        _add_in_an_order.autotune_multi(cases, cache_tag="orders-of-the-adds")


def test_a_kernel_without_another_seed_keeps_its_start() -> None:
    # A search starts from its default config.
    with cpu_render_target():
        args = _args(4096, 256, dtype=torch.int32)
        spec = cpu_bind(_add_rows_in_a_loop, args).config_spec
    assert spec.cute_atomic_add_slots_enabled
    assert spec.compiler_seed_configs == []


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        # Its threads never come back to an element.
        pytest.param(_one_row_at_a_time, _args(4096, 64), id="a_block_of_one_row"),
        # The kernel adds at ``[0, cols]`` and looks nothing up.
        pytest.param(_add_rows, _args(4096, 64, table=1), id="a_table_of_one_row"),
    ],
)
def test_the_option_without_a_seed(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...]
) -> None:
    with cpu_render_target():
        spec = cpu_bind(kernel, args).config_spec
    assert spec.cute_atomic_add_slots_enabled
    assert not any(
        "cute_atomic_add_slots" in seed.config for seed in spec.compiler_seed_configs
    )


_SHARED = torch.zeros(4096)


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        pytest.param(_column_sums, _args(4096, 64), id="no_lookup"),
        # A thread goes on to other elements with every row.
        pytest.param(_move_elements, _element_args(4096, 64), id="a_place_of_its_own"),
        pytest.param(_tickets, _args(4096, dtype=torch.int32), id="result_used"),
        pytest.param(_add_in_an_order, (*_args(4096), "acq_rel"), id="not_relaxed"),
        pytest.param(_read_back, _args(4096), id="read_back"),
        pytest.param(_behind_a_barrier, _args(4096), id="barrier"),
        pytest.param(
            _histogram, (_args(4096)[0], _SHARED, _SHARED), id="the_table_is_read"
        ),
        # A sum could pass 65504 where the single adds do not.
        pytest.param(_add_rows, _args(4096, 64, dtype=torch.float16), id="fp16"),
    ],
)
def test_kernels_without_the_option(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> None:
    with cpu_render_target():
        spec = cpu_bind(kernel, args).config_spec
    assert not spec.cute_atomic_add_slots_enabled
    assert not any(
        "cute_atomic_add_slots" in seed.config for seed in spec.compiler_seed_configs
    )
    default = spec.default_config().config
    with pytest.raises(helion.exc.InvalidConfig, match="cute_atomic_add_slots"):
        spec.normalize(default | {"cute_atomic_add_slots": 4})
    # (0 is the kernel without the option, which a saved config may spell out.)
    saved = default | {"cute_atomic_add_slots": 0}
    spec.normalize(saved)
    assert "cute_atomic_add_slots" not in saved


@pytest.mark.parametrize("value", [1, 3, 16, True, "4"])
def test_other_numbers_of_slots_are_refused(value: object) -> None:
    with pytest.raises(helion.exc.InvalidConfig, match="must be 0, 2, 4 or 8"):
        _code(_add_rows, _args(4096, 64), **_ROWS, cute_atomic_add_slots=value)


def _ids(rows: int, table: int) -> torch.Tensor:
    """Rows that go to row 3 of the table mostly, in runs to random ones, and to random
    ones."""
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(0, table, (rows,), generator=generator)
    third = rows // 3
    ids[:third] = torch.where(
        torch.rand(third, generator=generator) < 0.9, 3, ids[:third]
    )
    ids[third : 2 * third] = ids[torch.arange(third) // 5]
    return ids.to(DEVICE)


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestCuteAtomicAddSlots(TestCase):
    """Small whole numbers: every order of the adds has the same sums."""

    def _check(
        self,
        kernel: helion.Kernel,
        dtype: torch.dtype,
        columns: tuple[int, ...],
        **config: object,
    ) -> None:
        ids = _ids(5003, 40)
        x = torch.randint(-3, 4, (5003, *columns), device=DEVICE)
        # (Above 256 a bf16 table has no odd numbers: few rows have any.)
        x[torch.arange(5003, device=DEVICE) % 41 != 0] *= dtype != torch.bfloat16
        tables = [
            torch.randint(-3, 4, (40, *columns), device=DEVICE)
            for _ in range(2 if kernel is _add_twice else 1)
        ]
        expected = [table.index_add(0, ids, x) for table in tables]
        results = [table.to(dtype) for table in tables]
        code, _ = code_and_output(kernel, (ids, x.to(dtype), *results), **config)
        self.assertEqual(len(_held(code)), len(tables), code)
        for result, sums in zip(results, expected, strict=True):
            self.assertEqual(result.tolist(), sums.to(dtype).tolist())

    def test_sums_of_packets(self) -> None:
        # (100 columns: the last packets of a row are only partly in it.)
        self._check(_add_rows, torch.float32, (100,), **_ROWS, cute_atomic_add_slots=4)

    def test_sums_of_a_bf16_table(self) -> None:
        if torch.cuda.get_device_capability() < (9, 0):
            self.skipTest("PTX has adds of bf16 from sm_90 on")
        config = {**_ROWS, "cute_vector_widths": [1, 8], "num_threads": [4, 8]}
        self._check(_add_rows, torch.bfloat16, (64,), **config, cute_atomic_add_slots=2)

    def test_single_adds_of_an_unrolled_loop(self) -> None:
        config = {"block_sizes": [256, 64], "num_threads": [4, 32]}
        self._check(
            _add_rows,
            torch.int32,
            (100,),
            **config,
            cute_lane_unroll=2,
            cute_atomic_add_slots=8,
        )

    def test_sums_of_eight_bytes(self) -> None:
        config = {"block_sizes": [256, 64], "num_threads": [4, 64]}
        self._check(_add_rows, torch.int64, (64,), **config, cute_atomic_add_slots=4)

    def test_sums_for_two_tables(self) -> None:
        config = {**_ROWS, "cute_lane_unroll": 4}
        self._check(_add_twice, torch.float32, (64,), **config, cute_atomic_add_slots=4)

    def test_sums_of_whole_rows(self) -> None:
        self._check(
            _add_whole_rows,
            torch.float32,
            (100,),
            block_sizes=[256],
            num_threads=[4, 32],
            cute_vector_widths=[4, 1],
            reduction_loops=[128],
            cute_atomic_add_slots=4,
        )

    def test_an_export_without_helion(self) -> None:
        # (The module has a copy of the slots.)
        ids = _ids(5003, 40)
        x = torch.randint(-3, 4, (5003, 64), device=DEVICE)
        table = torch.zeros(40, 64, device=DEVICE)
        bound = _add_rows.bind((ids, x.float(), table))
        code = bound.to_code(
            helion.Config(**_ROWS, cute_atomic_add_slots=4),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )
        self.assertEqual(len(_held(code)), 1)
        self.assertNotIn("from helion", code)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generated.py"
            path.write_text(code)
            load_generated_module(path)._add_rows(ids, x.float(), table)
        sums = torch.zeros_like(table).index_add(0, ids, x.float())
        self.assertEqual(table.tolist(), sums.tolist())

    def test_a_sum_of_negative_zeros_is_negative_zero(self) -> None:
        # As with single adds: 0.0 + -0.0 would be 0.0.
        ids = _ids(4096, 40)
        table = torch.full((40,), -0.0, device=DEVICE)
        code_and_output(
            _histogram,
            (ids, torch.full((4096,), -0.0, device=DEVICE), table),
            block_sizes=[2048],
            num_threads=[32],
            cute_atomic_add_slots=4,
        )
        self.assertTrue(torch.signbit(table).all())


if __name__ == "__main__":
    pytest.main([__file__])
