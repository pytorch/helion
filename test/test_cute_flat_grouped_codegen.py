from __future__ import annotations

import ast
import dataclasses
import functools
import itertools
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

from helion._testing.cute_flat_grouped import bound_host_function as _host
from helion._testing.cute_flat_grouped import cuda_binding
from helion._testing.cute_flat_grouped import flat_rna_schedule as _schedule

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")

import helion
from helion._compiler.cute.tcgen05_flat_grouped_codegen import _bound_names
from helion._compiler.cute.tcgen05_flat_grouped_codegen import (
    flat_grouped_kernel_module,
)
from helion._compiler.cute.tcgen05_flat_grouped_codegen import (
    generate_flat_grouped_native_candidate,
)
from helion._compiler.cute.tcgen05_flat_grouped_ir import prove_flat_grouped_rna
from helion._compiler.cute.tcgen05_flat_grouped_plan import flat_grouped_rna_schedule
from helion._compiler.cute.tcgen05_grouped_descriptors import DYNAMIC
from helion._compiler.cute.tcgen05_grouped_descriptors import WRAPPED
from helion._compiler.cute.tcgen05_operand_transform import Tcgen05OperandRolePlan
from helion._compiler.cute.tensormap_fetch_window import window_overrun_expr

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


def _config() -> helion.Config:
    return helion.Config(
        block_sizes=[1, 128, 64, 16],
        num_threads=[0, 2, 64, 1],
        cute_vector_widths=[1, 1, 1, 1],
        cute_lane_layouts=["blocked", "strided", "strided", "strided"],
        cute_collective_mma=True,
        cute_collective_compute="tcgen05",
        cute_collective_stages=1,
        cute_collective_copy="scalar",
        cute_collective_recipe="vector_unrolled",
        cute_collective_epilogue="scalar",
    )


def _candidate(bound: BoundKernel, warps: int = 4, bk: int = 32) -> str:
    def generate(host, config, repro):
        return generate_flat_grouped_native_candidate(
            host,
            config,
            repro,
            converter_warps=warps,
            block_k=bk,
            ab_stages={32: 6, 64: 3}[bk],
            shared_capacity=232448,
        )

    with (
        bound.env.suspend(),
        patch("helion.runtime.kernel.generate_ast", side_effect=generate),
    ):
        return bound.to_code(_config())


def _ordinary(bound: BoundKernel) -> str:
    with bound.env.suspend():
        return bound.to_code(_config())


@pytest.mark.parametrize("warps", [1, 8])
@pytest.mark.parametrize("bk", [32, 64])
def test_work_record_release_joins_all_reader_lanes(warps: int, bk: int) -> None:
    with cuda_binding(
        static=True, original=True, groups=256, rows=30856, k=128, n=128
    ) as bound:
        schedule = _schedule(bound, warps, bk)
        assert schedule is not None
        tree = ast.parse(flat_grouped_kernel_module(schedule))

    def is_call(node: ast.AST, target: str) -> bool:
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == target
        )

    releases = 0
    for node in ast.walk(tree):
        for _, statements in ast.iter_fields(node):
            if not isinstance(statements, list):
                continue
            for index, statement in enumerate(statements):
                if not (
                    isinstance(statement, ast.If)
                    and len(statement.body) == 1
                    and is_call(
                        statement.body[0], "tcgen05_sched_pipeline.consumer_release"
                    )
                ):
                    continue
                # A single lane acknowledges the whole warp. Its arrival must
                # follow all lanes' shared loads, including the terminal flag.
                assert ast.unparse(statement.test) == (
                    "cute.arch.lane_idx() == cutlass.Int32(0)"
                )
                assert index > 0 and is_call(
                    statements[index - 1], "cute.arch.sync_warp"
                )
                releases += 1
    # TMA, conversion, MMA and epilogue each have work and terminal releases.
    assert releases == 8


@pytest.mark.parametrize("warps", [1, 2, 4, 8])
@pytest.mark.parametrize("bk", [32, 64])
def test_original_static_schedule_preserves_physical_budget_and_arrivals(
    warps: int, bk: int
) -> None:
    with cuda_binding(
        static=True, original=True, groups=256, rows=30856, k=128, n=128
    ) as bound:
        schedule = _schedule(bound, warps, bk)
        assert schedule is not None
        assert schedule.thread_block == (32, ((7 + warps + 3) // 4) * 4, 1)
        assert schedule.roles.scheduler_empty_warp_arrivals == 6 + warps
        assert schedule.roles.converted_full_lane_arrivals == 32 * warps
        assert schedule.storage.bytes + 1024 == (232060 if bk == 32 else 231988)
        assert len(schedule.storage.placements) == 13
        assert (
            json.loads(json.dumps(schedule.cache_identity()))[0]
            == "flat_grouped_rna_schedule_v1"
        )
        assert "quack" not in flat_grouped_kernel_module(schedule).lower()
        with bound.env.use_runtime_arg_values({}):
            assert _schedule(bound, warps, bk) == schedule
        for construct in (
            lambda: dataclasses.replace(schedule, reserved_shared=0),
            lambda: dataclasses.replace(
                schedule, shared_capacity=schedule.storage.bytes + 1023
            ),
            lambda: dataclasses.replace(
                schedule,
                roles=Tcgen05OperandRolePlan(warps, scheduler_self_consumer=True),
            ),
            lambda: dataclasses.replace(schedule, ab_stages=5),
            lambda: dataclasses.replace(schedule, block_k=16),
        ):
            with pytest.raises(ValueError):
                construct()


@pytest.mark.parametrize("pdl", [False, True])
def test_native_schedule_honors_cute_pdl(pdl: bool) -> None:
    with cuda_binding(static=True, original=True) as bound:
        bound.config_spec.target_device_capability = (10, 0)
        config = helion.Config.from_dict(_config().config | {"cute_pdl": pdl})

        def generate(host, config, repro):
            return generate_flat_grouped_native_candidate(
                host,
                config,
                repro,
                converter_warps=4,
                block_k=32,
                ab_stages=6,
                shared_capacity=232448,
            )

        with (
            bound.env.suspend(),
            patch("helion.runtime.kernel.generate_ast", side_effect=generate),
        ):
            source = bound.to_code(config)
    device = next(
        node.args[0].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and "def _helion_native_grouped_rna(" in node.args[0].value
    )
    kernel = next(
        node
        for node in ast.parse(device).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_helion_native_grouped_rna"
    )
    # The wait precedes the shared allocations, the descriptor prefetch and
    # the first offset load of every role; the launcher adds ``use_pdl``.
    assert (ast.unparse(kernel.body[0]) == "cute.arch.griddepcontrol_wait()") is pdl
    assert device.count("griddepcontrol") == (1 if pdl else 0)
    assert ("_helion_native_grouped_rna._helion_cute_use_pdl = True" in device) is pdl


@pytest.mark.parametrize(
    "case",
    [
        "dynamic",
        "misalign_a",
        "misalign_b",
        "misalign_bias",
        "offset_stride",
        "n_tail",
        "k_tail",
        "prefix_capacity",
        "ieee",
        "tf32x3",
    ],
)
def test_unsupported_bindings_retain_ordinary_schedule(case: str) -> None:
    with cuda_binding(
        static=case != "dynamic",
        original=True,
        groups=1024 if case == "prefix_capacity" else 3,
        rows=273,
        k=72 if case == "k_tail" else 128,
        n=130 if case == "n_tail" else 128,
        misalign={"misalign_a": 1, "misalign_b": 2, "misalign_bias": 3}.get(case),
        offsets_stride=2 if case == "offset_stride" else 1,
        dot_precision=case if case in ("ieee", "tf32x3") else "tf32",
    ) as bound:
        assert _schedule(bound) is None
        # These representative fallbacks compile through their actual binding,
        # including base-alignment specialization. No old aligned source is used.
        if case in (
            "misalign_a",
            "misalign_b",
            "misalign_bias",
            "offset_stride",
            "n_tail",
            "k_tail",
        ):
            ordinary = _ordinary(bound)
            assert _candidate(bound) == ordinary


def test_original_host_allocation_views_and_return_survive_launch_replacement() -> None:
    with cuda_binding(
        static=True, original=True, groups=256, rows=30856, k=128, n=128
    ) as bound:
        ordinary = ast.parse(_ordinary(bound))
        candidate = ast.parse(_candidate(bound))
        name = _host(bound).name
        old_host = next(
            n
            for n in ordinary.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        new_host = next(
            n
            for n in candidate.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        old_launch = next(
            n
            for n in old_host.body
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and ast.unparse(n.value.func) == "_launcher"
        )
        launch_index = next(
            i
            for i, n in enumerate(new_host.body)
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and ast.unparse(n.value.func) == "_launcher"
        )
        new_launch = new_host.body[launch_index]
        assert isinstance(new_launch, ast.Expr) and isinstance(
            new_launch.value, ast.Call
        )
        assert ast.unparse(new_launch.value.args[2]) == "seq_offsets"
        assert ast.unparse(new_launch.value.args[3]) == "jagged.view((30856, 128))"
        assert ast.unparse(new_launch.value.args[4]) == "dense.transpose(1, 2)"
        assert ast.unparse(new_launch.value.args[6]) == "output.view((30856, 128))"
        # Restore the one old launch in place of the three host scheduling and
        # workspace statements plus the new launch. Every original AST survives.
        new_host.body[launch_index - 3 : launch_index + 1] = [old_launch]
        assert ast.dump(new_host, include_attributes=False) == ast.dump(
            old_host, include_attributes=False
        )


def test_runtime_alignment_facts_rebind_before_reusing_a_native_schedule() -> None:
    with cuda_binding(
        static=True, original=True, groups=3, rows=273, k=128, n=128
    ) as bound:
        assert _schedule(bound) is not None
        names = tuple(bound.kernel.signature.parameters)
        values = []
        for name in names:
            value = bound._runtime_tensor_refs_by_name[name]()
            assert isinstance(value, torch.Tensor)
            values.append(value)
        with bound.env.suspend():
            fresh = tuple(
                value.clone().requires_grad_(value.requires_grad) for value in values
            )
            assert bound.kernel.bind(fresh) is bound
            left = fresh[1]
            shifted = torch.empty(left.numel() + 1, dtype=left.dtype)[1:].view(
                left.shape
            )
            shifted.requires_grad_(left.requires_grad)
            shifted_values = (fresh[0], shifted, *fresh[2:])
            other = bound.kernel.bind(shifted_values)
            assert other is not bound
            with other.env, _host(other):
                assert _schedule(other) is None
                assert "_helion_cute_native_grouped_plan" not in _candidate(other)
            assert bound.kernel.bind(fresh) is bound


def test_fresh_namespace_includes_arguments_and_non_name_bindings() -> None:
    tree = ast.parse("""
import torch as _helion_native_tensor_library
from helion.runtime import get_num_sm as _helion_native_get_num_sm
def owner(_helion_native_grouped_module, *, _helion_native_grid_z=0):
    global _helion_native_code_cache
    try:
        pass
    except Exception as _helion_native_tensormap_workspace:
        pass
""")
    assert {
        "_helion_native_tensor_library",
        "_helion_native_get_num_sm",
        "_helion_native_grouped_module",
        "_helion_native_grid_z",
        "_helion_native_code_cache",
        "_helion_native_tensormap_workspace",
    } <= _bound_names(tree)


def test_no_placeholder_survives_the_substitution() -> None:
    """Every ``__native_*`` name of the kernel template is a plan value the
    renderer substitutes or a branch selector it resolves, under every
    schedule variant: a leaked placeholder would otherwise surface only at
    the CuTe JIT on a GPU."""
    variants: list[dict[str, object]] = [
        {
            "converter_warps": warps,
            "block_k": bk,
            "ab_stages": {32: 6, 64: 3}[bk],
            "descriptor_policy": policy,
        }
        for warps, bk, policy in itertools.product(
            (1, 2, 4, 8), (32, 64), (DYNAMIC, WRAPPED)
        )
    ]
    variants += [
        {
            "converter_warps": 0,
            "block_k": 32,
            "ab_stages": 2,
            "tma_rn": True,
            "resident_ctas": ctas,
            "descriptor_policy": policy,
        }
        for ctas, policy in itertools.product((1, 2), (DYNAMIC, WRAPPED))
    ]
    variants += [
        {**variant, "prefix_scan": "block"} for variant in (variants[2], variants[-1])
    ]
    with cuda_binding(static=True, original=True) as bound:
        proof = prove_flat_grouped_rna(bound.env, _host(bound).device_ir)
        assert proof is not None
        rendered: list[dict[str, object]] = []
        for kwargs in variants:
            schedule = flat_grouped_rna_schedule(
                bound.env,
                proof,
                shared_capacity=232448,
                **kwargs,  # pyrefly: ignore[bad-argument-type]
            )
            if schedule is None:
                continue
            rendered.append(kwargs)
            leaked = sorted(
                {
                    node.id
                    for node in ast.walk(
                        ast.parse(flat_grouped_kernel_module(schedule))
                    )
                    if isinstance(node, ast.Name) and node.id.startswith("__native")
                }
            )
            assert not leaked, (kwargs, leaked)
    assert len(rendered) >= 8, rendered


# The dynamic policy's maps of a group's own rows and of its matrix (block_k
# 64), as the template wrote them before the row map took the fetch window.
_GROUP_ROW_MAP = {
    "tcgen05_grouped_tensormap_b_base": (
        "a_packed.iterator + cutlass.Int32(tcgen05_grouped_a_element_base)"
    ),
    "tcgen05_grouped_tensormap_real_b": (
        "cute.make_tensor(tcgen05_grouped_tensormap_b_base, cute.make_layout("
        "(tcgen05_grouped_problem_m, tcgen05_grouped_problem_k), "
        "stride=(a_packed.layout.stride[0], a_packed.layout.stride[1])))"
    ),
    "gB_tma": (
        "cute.local_tile(tma_tensor_b, (128, 64), "
        "(tcgen05_grouped_cta_tile_idx_m, None))"
    ),
}
_GROUP_WEIGHT_MAP = {
    "tcgen05_grouped_tensormap_a_base": (
        "b_grouped.iterator + cutlass.Int32(tcgen05_grouped_group_idx) * "
        "cutlass.Int32(b_grouped.layout.stride[0])"
    ),
    "tcgen05_grouped_tensormap_real_a": (
        "cute.make_tensor(tcgen05_grouped_tensormap_a_base, cute.make_layout("
        "(tcgen05_grouped_problem_n, tcgen05_grouped_problem_k), "
        "stride=(b_grouped.layout.stride[1], b_grouped.layout.stride[2])))"
    ),
    "gA_tma": (
        "cute.local_tile(tma_tensor_a, (128, 64), "
        "(tcgen05_grouped_cta_tile_idx_n, None))"
    ),
}
_ROW_SHIFT = "tcgen05_grouped_tensormap_row_shift"
_ROW_ELEMENTS = 256


@functools.cache
def _dynamic_kernel(
    rows: int,
    columns: int,
    row_elements: int = _ROW_ELEMENTS,
    groups: int = 5,
    bits: int = 64,
) -> ast.Module:
    """The dynamic-policy kernel over ``rows`` rows of ``row_elements``
    elements in ``groups`` groups, with offsets of ``bits`` bits."""
    with cuda_binding(
        static=True,
        original=True,
        bits=bits,
        groups=groups,
        rows=rows,
        k=row_elements,
        n=columns,
    ) as bound:
        schedule = _schedule(bound, 1, 64)
        assert schedule is not None and schedule.descriptors is None
        return ast.parse(flat_grouped_kernel_module(schedule))


@functools.cache
def _map_statements(
    rows: int,
    columns: int,
    row_elements: int = _ROW_ELEMENTS,
    groups: int = 5,
    bits: int = 64,
) -> dict[str, str]:
    """The map statements of that kernel, by target name."""
    tree = _dynamic_kernel(rows, columns, row_elements, groups, bits)
    names = (_ROW_SHIFT, *_GROUP_ROW_MAP, *_GROUP_WEIGHT_MAP)
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert not node.id.startswith("__native"), node.id
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name in names:
            # The kernel writes each of them once.
            assert name not in found
            found[name] = ast.unparse(node.value)
    return found


def _row_map(
    found: dict[str, str], start: int, group_rows: int
) -> tuple[int, int, int, int]:
    """The generated row-map statements, evaluated on the host for a group of
    ``group_rows`` rows whose first row is ``start``: the shift, the map's
    first row, the map's rows, and the row the tile's coordinate starts at."""
    scope: dict[str, Any] = {
        "cutlass": SimpleNamespace(Int32=int),
        "cute": SimpleNamespace(
            make_layout=lambda shape, stride: shape,
            make_tensor=lambda base, layout: (base, layout),
            domain_offset=lambda origin, tensor: origin,
            local_tile=lambda tensor, tiler, coord: tensor,
        ),
        # The operand's first element is offset 0.
        "a_packed": SimpleNamespace(
            iterator=0, layout=SimpleNamespace(stride=(_ROW_ELEMENTS, 1))
        ),
        "tma_tensor_b": None,
        "tcgen05_grouped_a_element_base": start * _ROW_ELEMENTS,
        "tcgen05_grouped_problem_m": group_rows,
        "tcgen05_grouped_problem_k": _ROW_ELEMENTS,
        "tcgen05_grouped_cta_tile_idx_m": 0,
    }
    for name in (_ROW_SHIFT, *_GROUP_ROW_MAP):
        scope[name] = eval(found[name], scope)
    base, (map_rows, _) = scope["tcgen05_grouped_tensormap_real_b"]
    origin, _ = scope["gB_tma"]
    first_row, off_row = divmod(base, _ROW_ELEMENTS)
    assert off_row == 0
    return scope[_ROW_SHIFT], first_row, map_rows, origin


# The weights' map is the group's matrix where its columns are whole 128-column
# tiles and where a box sticks out of them.
@pytest.mark.parametrize("columns", [68, 128])
def test_a_short_groups_row_map_holds_the_fetch_window(columns: int) -> None:
    rows = 2048
    found = _map_statements(rows, columns)
    # 2**17 bytes of four-byte elements are 128 rows of the operand; the shift
    # is those rows less the group's own, but at most the rows in front of the
    # group.
    window = (1 << 17) // (4 * _ROW_ELEMENTS)
    assert found[_ROW_SHIFT] == (
        f"min(max(cutlass.Int32({window}) - tcgen05_grouped_problem_m, "
        "cutlass.Int32(0)), "
        f"cutlass.Int32(tcgen05_grouped_a_element_base // {_ROW_ELEMENTS}))"
    )
    # The base moves back by the shift, in rows of the operand.
    assert found["tcgen05_grouped_tensormap_b_base"] == (
        "a_packed.iterator + (cutlass.Int32(tcgen05_grouped_a_element_base) - "
        f"{_ROW_SHIFT} * cutlass.Int32(a_packed.layout.stride[0]))"
    )
    # The map ends at the group's last row.
    assert found["tcgen05_grouped_tensormap_real_b"] == (
        "cute.make_tensor(tcgen05_grouped_tensormap_b_base, cute.make_layout("
        f"(tcgen05_grouped_problem_m + {_ROW_SHIFT}, tcgen05_grouped_problem_k), "
        "stride=(a_packed.layout.stride[0], a_packed.layout.stride[1])))"
    )
    # The tile's coordinate starts at the shift.
    assert found["gB_tma"] == (
        f"cute.local_tile(cute.domain_offset(({_ROW_SHIFT}, None), tma_tensor_b), "
        "(128, 64), (tcgen05_grouped_cta_tile_idx_m, None))"
    )
    assert {name: found[name] for name in _GROUP_WEIGHT_MAP} == _GROUP_WEIGHT_MAP
    for start, group_rows, expected in [
        (0, 68, 0),  # the first group: the map starts at the operand
        (30, 68, 30),  # fewer rows in front of the group than the window lacks
        (window - 68, 68, window - 68),  # the window ends at the group's last row
        (rows - 68, 68, window - 68),  # a short last group
        (rows - 1, 1, window - 1),
        (1024, window - 1, 1),
        (1024, window, 0),  # a group of the window's rows keeps its own map
        (1024, 512, 0),
    ]:
        shift, first_row, map_rows, origin = _row_map(found, start, group_rows)
        assert shift == expected
        # The map starts ``shift`` rows in front of the group, inside the
        # operand, and holds the window unless the operand starts first.
        assert 0 <= first_row == start - shift
        assert map_rows >= window or first_row == 0
        # It ends at the group's last row, and the tile's first row is the
        # group's first row.
        assert first_row + map_rows == start + group_rows
        assert first_row + origin == start


def test_a_row_operand_smaller_than_the_window_keeps_each_groups_map() -> None:
    # 127 rows of 256 four-byte elements are short of the window's 2**17 bytes.
    assert _map_statements(127, 68) == _GROUP_ROW_MAP | _GROUP_WEIGHT_MAP
    # 128 rows hold the window.
    assert _ROW_SHIFT in _map_statements(128, 68)


def _class_clears(tree: ast.Module) -> tuple[list[str], list[str]]:
    """The names a kernel's module imports from ``tensormap_alloc_class``
    and the names of its calls of them, both in the module's order."""
    imported = [
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "helion._compiler.cute.tensormap_alloc_class"
        for alias in node.names
    ]
    called = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in imported
    ]
    return imported, called


def test_a_kernel_imports_the_clears_it_calls() -> None:
    every_lane = "select_small_alloc_class_every_lane"
    # An operand below the window: the every-lane clear of the output's
    # template and of the row template, and no other name of the module.
    imported, called = _class_clears(_dynamic_kernel(127, 68))
    assert imported == [every_lane]
    assert called == [every_lane, every_lane]
    # A windowed row template adds the elected clear of its guarded branch
    # and keeps the output template's.
    imported, called = _class_clears(_dynamic_kernel(128, 68))
    assert imported == ["select_small_alloc_class", every_lane]
    assert sorted(called) == ["select_small_alloc_class", every_lane]


def _window_drops(tree: ast.Module) -> list[tuple[str, list[str], str]]:
    """The statements of a kernel that give a map template's large class, and
    with it the fetch window, up under a condition: the condition, the
    statements, and the statement that follows them in the kernel."""

    def clears_a_template(statement: ast.stmt) -> bool:
        # One elected lane of a warp clears the template's class selector
        # (``tensormap_alloc_class.select_small_alloc_class``).
        return (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value.func) == "select_small_alloc_class"
        )

    drops = []
    for node in ast.walk(tree):
        for field in ("body", "orelse"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for index, statement in enumerate(block):
                if isinstance(statement, ast.If) and clears_a_template(
                    statement.body[0]
                ):
                    drops.append(
                        (
                            ast.unparse(statement.test),
                            [ast.unparse(inner) for inner in statement.body],
                            ast.unparse(block[index + 1]),
                        )
                    )
    return drops


def test_a_map_the_window_does_not_fit_behind_gives_the_window_up() -> None:
    # A group's base is the product of its offset and the row length in the
    # offsets' width, and a product that wraps is admitted where its row lies
    # in bounds (``project_flat_interval``), so a base need not lie on a row.
    # Two rows of 20480 four-byte elements hold the window (2**17 bytes are
    # 32768 elements, two rows), and the int32 offsets (858993460, 858993461)
    # name one row at element 16384: no whole row lies in front of it, the
    # shift is 0, and the window behind element 16384 ends 8192 elements
    # behind the operand. The row template gives the window up before such a
    # group's map is published.
    rows, row_elements, columns = 2, 20480, 20
    tree = _dynamic_kernel(rows, columns, row_elements, 1, 32)
    found = _map_statements(rows, columns, row_elements, 1, 32)
    assert found[_ROW_SHIFT] == (
        "min(max(cutlass.Int32(2) - tcgen05_grouped_problem_m, cutlass.Int32(0)), "
        f"cutlass.Int32(tcgen05_grouped_a_element_base // {row_elements}))"
    )
    ((condition, statements, following),) = _window_drops(tree)
    assert condition == window_overrun_expr(
        4,
        f"tcgen05_grouped_a_element_base - {_ROW_SHIFT} * {row_elements}",
        rows * row_elements,
    )
    # The statements are the rule's, on the row operand's template and for
    # the warp that publishes the maps: the update follows them.
    assert following.startswith("tcgen05_grouped_tensormap_manager.update_tensormap(")
    (update,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func)
        == "tcgen05_grouped_tensormap_manager.update_tensormap"
    )
    warp = ast.literal_eval(update.args[3])
    assert ast.unparse(update.args[4]) == (
        "(tcgen05_grouped_tensormap_a_smem_ptr, tcgen05_grouped_tensormap_b_smem_ptr)"
    )
    assert statements == [
        f"select_small_alloc_class(tcgen05_grouped_tensormap_b_smem_ptr, {warp})"
    ]

    def overruns(base: int, group_rows: int) -> bool:
        scope: dict[str, Any] = {
            "cutlass": SimpleNamespace(Int32=int, Int64=int),
            "tcgen05_grouped_a_element_base": base,
            "tcgen05_grouped_problem_m": group_rows,
        }
        scope[_ROW_SHIFT] = eval(found[_ROW_SHIFT], scope)
        return eval(condition, scope)

    wrapped = (858993460 * row_elements) % (1 << 32)
    assert wrapped == 16384
    assert overruns(wrapped, 1)
    # The two rows as groups of their own: each map starts at the operand.
    assert not overruns(0, 1)
    assert not overruns(row_elements, 1)
    assert not overruns(0, 2)
    # The last base inside the first row that the window fits behind.
    assert not overruns(8192, 1)
    assert overruns(8193, 1)


def test_a_map_that_starts_at_a_row_keeps_the_window() -> None:
    # The kernel of test_a_short_groups_row_map_holds_the_fetch_window: 2048
    # rows of 256 elements.
    rows = 2048
    found = _map_statements(rows, 68)
    ((condition, _, _),) = _window_drops(
        _dynamic_kernel(rows, 68, _ROW_ELEMENTS, 5, 64)
    )
    window = (1 << 17) // (4 * _ROW_ELEMENTS)
    for start, group_rows in [
        (0, 68),
        (30, 68),
        (window - 68, 68),
        (rows - 68, 68),
        (rows - 1, 1),
        (1024, window),
        (0, rows),
    ]:
        scope: dict[str, Any] = {
            "cutlass": SimpleNamespace(Int32=int, Int64=int),
            "tcgen05_grouped_a_element_base": start * _ROW_ELEMENTS,
            "tcgen05_grouped_problem_m": group_rows,
        }
        scope[_ROW_SHIFT] = eval(found[_ROW_SHIFT], scope)
        assert not eval(condition, scope), (start, group_rows)
    # A kernel whose operand is smaller than the window guards no map: its
    # template takes the small class once, at its copy
    # (test_cute_grouped_descriptors.py).
    assert _window_drops(_dynamic_kernel(127, 68, _ROW_ELEMENTS, 5, 64)) == []
