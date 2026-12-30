"""The AST harness of the resident reduction tests.

``_source`` is a lane loop of the shape the resident reduction lowering
rewrites (``helion._compiler.cute.resident_reductions``): a carry per feature,
two row sums and a masked store. ``_rewrite`` runs the lowering on such a
loop, ``_namespace`` gives the names the rewritten loop runs with on the CPU
(``_Tensor`` counts its loads, the async copies publish at their waits), and
``_run_pipeline`` runs a rewrite, staged or not, against the loop's closed
form.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import math
import re
from types import SimpleNamespace
from typing import cast

import numpy as np

from .._compiler.cute.resident_reductions import ResidentPassContext
from .._compiler.cute.resident_reductions import ResidentReductionLayout
from .._compiler.cute.resident_reductions import ResidentReductionOptions
from .._compiler.cute.resident_reductions import feature_index_expression
from .._compiler.cute.resident_reductions import materialize_resident_reductions

_FEATURES = 16


def staged_tensors(code: str) -> set[str]:
    """The tensors that ``code`` copies into the stage."""
    return set(re.findall(r"_cute_resident_copy_async\((\w+),", code))


_TENSORS = ("x", "dy", "weight", "mean", "scale", "out", "partial")


_LAYOUT = ResidentReductionLayout(0, _FEATURES, 1, _FEATURES, 1, "column")


def _layout(
    features: int, width: int, lanes: int | None = None
) -> ResidentReductionLayout:
    """``features`` on one thread, in ``lanes`` lanes when some are masked."""
    return dataclasses.replace(
        _LAYOUT,
        feature_extent=features,
        lane_extent=lanes or features,
        vector_width=width,
    )


def _source(
    *, rows: int = 3, width: int = 1, bounded: bool = False, features: int = _FEATURES
) -> str:
    index = feature_index_expression(_layout(features, width), "lane")
    end = (
        "cutlass.Int32(cutlass.Int32(8) if cutlass.Int32(8) < cutlass.Int32(row_limit) else cutlass.Int32(row_limit))"
        if bounded
        else f"cutlass.Int32({rows})"
    )
    return f"""
for lane in range({features}):
    column = {index}
    carry = cutlass.Float32(initial)
    w = (weight.iterator + cutlass.Int32(column)).load()
    for row in range(cutlass.Int32(0), {end}):
        old_carry = carry
        x_value = (x.iterator + cutlass.Int32(row) * {features} + cutlass.Int32(column)).load()
        gradient = (dy.iterator + cutlass.Int32(row) * {features} + cutlass.Int32(column)).load()
        mean_value = (mean.iterator + cutlass.Int32(row)).load()
        scale_value = (scale.iterator + cutlass.Int32(row)).load()
        centered = x_value - mean_value
        normalized = centered * scale_value
        increment = gradient * normalized
        carry = old_carry + increment
        weighted = gradient * w
        product = weighted * normalized
        reduced_product = cutlass.Float32(_helion_lane_reduce(product, 'sum', cutlass.Float32(0), threads_in_group=1))
        reduced_gradient = cutlass.Float32(_helion_lane_reduce(weighted, 'sum', cutlass.Float32(0), threads_in_group=1))
        coefficient = reduced_product / {features}
        average = reduced_gradient / {features}
        first = normalized * coefficient
        both = first + average
        centered_gradient = weighted - both
        result = centered_gradient * scale_value
        if column < limit:
            (out.iterator + cutlass.Int32(row) * {features} + cutlass.Int32(column)).store(result)
    (partial.iterator + cutlass.Int32(column)).store(carry)
"""


def _rewrite(
    source: str,
    *,
    width: int = 1,
    disjoint: bool = True,
    alignment: int = 16,
    group_rows: int = 1,
    pipelined: bool = False,
    pipeline_depth: int = 2,
    row_values: str = "stage",
    # (not a config's default: these rows load their weight ahead themselves, and
    # a row that loads it takes the path with more to prove)
    repeated_loads: str = "block",
    local_tree: bool = False,
    row_schedule: str = "batched",
    pack_output: bool = False,
    shared_memory_budget: int = 232448,
    static_memory_limit: int | None = None,
    tensor_size_names: frozenset[str] = frozenset(),
    features: int = _FEATURES,
    lanes: int | None = None,
    tensor_strides: dict[tuple[str, int], int] | None = None,
    tensor_extents: dict[str, int] | None = None,
    reload: bool = False,
) -> str:
    counter = itertools.count()
    result = materialize_resident_reductions(
        cast("list[ast.AST]", ast.parse(source).body),
        layouts={"lane": _layout(features, width, lanes)},
        context=ResidentPassContext(
            tensor_dtypes=dict.fromkeys(_TENSORS, "cutlass.Float32"),
            rename_groups={},
            disjoint_pairs={
                frozenset(pair) for pair in itertools.combinations(_TENSORS, 2)
            }
            if disjoint
            else set(),
            uniform_names={*_TENSORS, "initial", "limit", "row_limit", "half"},
            new_var=lambda hint: f"{hint}_{next(counter)}",
            tensor_strides=tensor_strides or {},
            tensor_extents=tensor_extents or {},
            tensor_alignments=dict.fromkeys(_TENSORS, alignment),
            constexpr_values={},
            tensor_size_names=tensor_size_names,
            integer_parameters=frozenset({"limit", "row_limit"}),
        ),
        options=ResidentReductionOptions(
            group_rows=group_rows,
            pipelined=pipelined,
            pipeline_depth=pipeline_depth,
            row_values=row_values,
            repeated_loads=repeated_loads,
            row_schedule=row_schedule,
            pack_output=pack_output,
            local_tree=local_tree,
            shared_memory_budget=shared_memory_budget,
            static_memory_limit=static_memory_limit,
            reload_blocks=frozenset({_LAYOUT.block_id} if reload else ()),
        ),
    )
    return ast.unparse(ast.Module(body=cast("list[ast.stmt]", result), type_ignores=[]))


class _Pointer:
    def __init__(self, tensor: _Tensor, offset: int = 0) -> None:
        self.tensor = tensor
        self.offset = offset

    def __add__(self, offset: int) -> _Pointer:
        return _Pointer(self.tensor, self.offset + int(offset))

    def load(self) -> np.float32:
        assert 0 <= self.offset < self.tensor.values.size
        self.tensor.reads += 1
        return self.tensor.values.flat[self.offset]

    def store(self, value: np.float32) -> None:
        assert 0 <= self.offset < self.tensor.values.size
        self.tensor.values.flat[self.offset] = value


class _Tensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.reads = 0

    @property
    def iterator(self) -> _Pointer:
        return _Pointer(self)


def _namespace() -> dict[str, object]:
    pending: list[list[tuple[_Tensor, _Tensor, int, int, int]]] = []
    current: list[tuple[_Tensor, _Tensor, int, int, int]] = []

    def copy_async(
        source: _Tensor,
        destination: _Tensor,
        source_offset: int,
        destination_offset: int,
        width: int,
    ) -> None:
        current.append((source, destination, source_offset, destination_offset, width))

    def commit_group() -> None:
        pending.append(current.copy())
        current.clear()

    def wait_group(remaining: int) -> None:
        while len(pending) > remaining:
            for (
                source,
                destination,
                source_offset,
                destination_offset,
                width,
            ) in pending.pop(0):
                for lane in range(width):
                    (destination.iterator + destination_offset + lane).store(
                        (source.iterator + source_offset + lane).load()
                    )

    def load_vector(tensor: _Tensor, offset: int, width: int) -> np.ndarray:
        return np.array(
            [(tensor.iterator + offset + lane).load() for lane in range(width)],
            dtype=tensor.values.dtype,
        )

    def store_vector(
        tensor: _Tensor, offset: int, fragment: np.ndarray, width: int
    ) -> None:
        for lane in range(width):
            (tensor.iterator + offset + lane).store(fragment[lane])

    return {
        "_cute_resident_sums": lambda values, threads: values.copy(),
        "_cute_resident_sums_disjoint": lambda values, threads, scratch, slot: (
            values.copy()
        ),
        "_cute_resident_copy_async": copy_async,
        "_cute_resident_load_vector": load_vector,
        "_cute_resident_store_vector": store_vector,
        "cutlass": SimpleNamespace(
            Int32=np.int32,
            Int64=np.int64,
            Float32=np.float32,
            range_constexpr=range,
            const_expr=lambda value: value,
            utils=SimpleNamespace(
                SmemAllocator=lambda: SimpleNamespace(
                    allocate_tensor=lambda dtype, layout: _Tensor(
                        np.empty(layout, dtype=dtype)
                    )
                )
            ),
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                thread_idx=lambda: (0, 0, 0),
                alloc_smem=lambda dtype, size, alignment: (
                    _Tensor(np.empty(size, dtype=dtype)).iterator
                ),
                cp_async_commit_group=commit_group,
                cp_async_wait_group=wait_group,
                sync_threads=lambda: None,
            ),
            make_rmem_tensor=lambda extent, dtype: np.empty(extent, dtype=dtype),
            make_tensor=lambda pointer, layout: pointer.tensor,
            make_layout=lambda size: size,
        ),
        "pending_copies": pending,
        "uncommitted_copies": current,
    }


def _run_pipeline(
    source: str, rows: int, depth: int, group_rows: int, *, row_loads: int = 1
) -> None:
    """Run rewritten ``source`` on random rows and compare it with the loop's
    closed form: a staged rewrite of ``depth`` slots, or with ``depth`` 0 an
    unstaged one. ``row_loads`` is how often it loads a row from the tensors
    ``x`` and ``dy`` (a staged row's second pass reads the stage)."""
    rng = np.random.default_rng(9061)
    x = rng.normal(size=(rows, _FEATURES)).astype(np.float32)
    dy = rng.normal(size=x.shape).astype(np.float32)
    weight = rng.normal(size=_FEATURES).astype(np.float32)
    mean = rng.normal(size=rows).astype(np.float32)
    scale = rng.uniform(0.5, 2, size=rows).astype(np.float32)
    out = np.full(x.shape, 17, dtype=np.float32)
    partial = np.full(_FEATURES, 19, dtype=np.float32)
    values = (x, dy, weight, mean, scale, out, partial)
    tensors = dict(zip(_TENSORS, map(_Tensor, values), strict=True))
    namespace = _namespace() | tensors | {"initial": -0.0, "limit": 11}
    arch = cast("SimpleNamespace", namespace["cute"]).arch
    # No implicit zero initialization may hide a read before its async group
    # completes. Copies publish only when the emitted wait permits them.
    arch.alloc_smem = lambda dtype, size, alignment: (
        _Tensor(np.full(size, np.nan, dtype=dtype)).iterator
    )
    commit, wait = arch.cp_async_commit_group, arch.cp_async_wait_group
    ages: list[int] = []
    waits: list[int] = []

    def committed() -> None:
        commit()
        ages.append(len(cast("list[object]", namespace["pending_copies"])))

    def waited(remaining: int) -> None:
        waits.append(remaining)
        wait(remaining)

    arch.cp_async_commit_group = committed
    arch.cp_async_wait_group = waited
    exec(compile(source, "<resident ring>", "exec"), namespace)
    normalized = (x - mean[:, None]) * scale[:, None]
    weighted = dy * weight
    expected = (
        weighted
        - (
            normalized * (normalized * weighted).sum(-1, keepdims=True) / _FEATURES
            + weighted.sum(-1, keepdims=True) / _FEATURES
        )
    ) * scale[:, None]
    expected[:, 11:] = np.float32(17)
    expected_partial = np.full(_FEATURES, -0.0, dtype=np.float32)
    for row in range(rows):
        expected_partial = expected_partial + dy[row] * normalized[row]
    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(partial, expected_partial)
    np.testing.assert_array_equal(np.signbit(partial), np.signbit(expected_partial))
    assert tensors["x"].reads == tensors["dy"].reads == row_loads * rows * _FEATURES
    # The stage's one thread reads each row's values once.  Registers take the
    # values of a whole group each time, the last row's for the rows past it, and
    # none for a loop without a row.
    own = rows
    if "resident_row_ahead" in source and rows:
        own = (depth - 1 + math.ceil(rows / group_rows)) * group_rows
    assert tensors["mean"].reads == tensors["scale"].reads == own
    assert tensors["weight"].reads == _FEATURES
    assert len(ages) == len(waits) == (math.ceil(rows / group_rows) if depth else 0)
    assert max(ages, default=0) <= depth
    assert set(waits).issubset({depth - 1, 0})
    assert not namespace["pending_copies"]
    assert not namespace["uncommitted_copies"]
