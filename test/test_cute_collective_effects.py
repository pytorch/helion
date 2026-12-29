from __future__ import annotations

import ast
import itertools
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.collective_matmul import CollectiveMmaSite
from helion._compiler.cute.collective_matmul import _lower_site
from helion._compiler.cute.collective_matmul import _region_write_roots
from helion._compiler.cute.memory_ops import _cute_value_reaches_beyond_matmul_epilogue
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl
from helion.language import _tracing_ops

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion._compiler.device_function import DeviceFunction


@helion.kernel(backend="cute", static_shapes=True)
def _matmul_with_row_effect(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    bias: torch.Tensor,
    effect: hl.constexpr,
) -> torch.Tensor:
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=torch.float32)
    for m, n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[m, k], b[k, n])
        if effect == "bias":
            acc = acc + bias[n]
        out[m, n] = acc
        if effect == "asm":
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=f,f",
                [x[m, 0]],
                torch.float32,
                is_pure=False,
                pack=1,
            )
        elif effect == "block size":
            if m.block_size < 64:
                hl.device_print("row", x[m, 0])
        elif effect == "live block size":
            if m.block_size >= 64:
                hl.device_print("row", x[m, 0])
        elif effect == "while condition":
            rows = hl.zeros([m], dtype=torch.float32)
            i = hl.zeros([], dtype=torch.int32)
            while (hl.device_print("row", rows), i < 1)[1]:
                rows = x[m, 0]
                i = i + 1
        elif effect == "while" or effect == "metadata":
            rows = x[m, 0].to(torch.int32)
            counter = hl.zeros([], dtype=torch.int32)
            while counter < x[0, 0]:
                hl.prefetch(x, [rows, 0])
                if effect == "metadata":
                    if rows.size(0) < 1024:
                        hl.device_print("shape", counter)
                counter += 1
            hl.device_print("counter", counter)
        elif effect == "split operands":
            if m.block_size >= 64:
                left = x[m, 0]
                right = hl.zeros([m], dtype=torch.float32)
            else:
                left = hl.zeros([m], dtype=torch.float32)
                right = x[m, 1]
            hl.device_print("row", left, right)
        elif effect == "fixed branch":
            if m.block_size >= 64:
                selected = x[m, 0]
            else:
                selected = x[m, 1]
            hl.device_print("row", selected)
        elif effect == "branch":
            if x[0, 0] > 0:
                selected = x[m, 0]
            else:
                selected = x[m, 1]
            hl.device_print("row", selected)
        else:
            hl.device_print("row", x[m, 0])
    return out


def _bind_row_effect(effect: str):
    a = torch.empty((256, 512), dtype=torch.float16)
    b = torch.empty((512, 256), dtype=torch.float16)
    return cpu_bind(
        _matmul_with_row_effect, (a, b, torch.ones(256, 256), torch.ones(256), effect)
    )


@pytest.mark.parametrize("effect", ("asm", "print", "bias", "branch", "fixed branch"))
def test_per_element_effect_cannot_consume_a_collective_load_placeholder(
    effect: str,
) -> None:
    with cpu_target():
        bound = _bind_row_effect(effect)
        assert not bound.config_spec.tcgen05.search_enabled
        collective = helion.Config(
            block_sizes=[64, 64, 32],
            cute_collective_mma=True,
            cute_collective_compute="warp",
            cute_collective_copy="async_cached",
            cute_collective_stages=2,
        )
        for cfg in (bound.config_spec.default_config(), collective):
            tree = ast.parse(bound.to_code(cfg, output_origin_lines=False))
            reader = next(
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and ast.unparse(n.func)
                == (
                    "_cute_inline_asm_elementwise" if effect == "asm" else "cute.printf"
                )
            )
            if effect != "asm":
                operand = reader.args[1]
            else:
                inputs = reader.args[0]
                assert isinstance(inputs, (ast.Tuple, ast.List))
                operand = inputs.elts[0]
            assert isinstance(operand, ast.Name)

            def reaches_x(statements: list[ast.stmt], name: str) -> bool:
                values = {
                    n.targets[0].id: n.value
                    for n in ast.walk(ast.Module(body=statements, type_ignores=[]))
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                }
                expr = values[name]
                seen = set()
                while isinstance(expr, (ast.Name, ast.Call)):
                    if isinstance(expr, ast.Name):
                        if expr.id in seen or expr.id not in values:
                            return False
                        seen.add(expr.id)
                        expr = values[expr.id]
                    elif (
                        isinstance(expr.func, ast.Attribute)
                        and expr.func.attr == "load"
                    ):
                        return "x.iterator" in ast.unparse(expr.func.value)
                    elif (
                        ast.unparse(expr.func) == "cutlass.Float32"
                        and len(expr.args) == 1
                    ):
                        expr = expr.args[0]
                    else:
                        return False
                return False

            if effect == "branch":
                conditional = next(
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.If)
                    and any(
                        isinstance(q, ast.Name)
                        and q.id == operand.id
                        and isinstance(q.ctx, ast.Store)
                        for q in ast.walk(n)
                    )
                )
                assert reaches_x(conditional.body, operand.id) and reaches_x(
                    conditional.orelse, operand.id
                )
            else:
                assert reaches_x(tree.body, operand.id)


def test_default_reads_the_row_when_a_branch_swaps_the_print_operands() -> None:
    with cpu_target():
        bound = _bind_row_effect("split operands")
        assert not bound.config_spec.tcgen05.search_enabled
        source = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert "x.iterator" in source and "cute.printf('row{} {}'" in source


@pytest.mark.usefixtures("products_stay")
def test_a_selected_live_print_refuses_a_tile_without_row_coordinates() -> None:
    with cpu_target():
        bound = _bind_row_effect("live block size")
        assert bound.config_spec.tcgen05.search_enabled
        with pytest.raises(
            exc.BackendUnsupported, match="reads per-element tile coordinates"
        ):
            bound.to_code(bound.config_spec.default_config())


def test_a_while_condition_reads_the_carried_row_on_later_iterations() -> None:
    with cpu_target():
        bound = _bind_row_effect("while condition")
        assert not bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert "x.iterator" in code and "cute.printf(" in code


@pytest.mark.parametrize("effect", ("block size", "while", "metadata"))
def test_collective_keeps_a_dead_row_print_or_a_prefetch_only_while_capture(
    effect: str,
):
    with cpu_target():
        bound = _bind_row_effect(effect)
        assert bound.config_spec.tcgen05.search_enabled
        config = bound.config_spec.default_config()
        assert config.block_sizes[0] >= 64
        code = bound.to_code(config, output_origin_lines=False)
    assert "tcgen05" in code
    assert ("cute.printf(" in code) == (effect != "block size")
    if effect == "metadata":
        assert "cute.printf('shape{}', " in code


@pytest.mark.parametrize("observable", (False, True))
def test_while_capture_tracks_the_users_of_the_captured_load(observable: bool) -> None:
    root, cond, body = (torch.fx.Graph() for _ in range(3))
    value, counter = (root.placeholder(name) for name in ("value", "counter"))
    root.call_function(_tracing_ops._while_loop, (0, 1, [value, counter], None))
    cond.placeholder("value")
    cond_counter = cond.placeholder("counter")
    cond.output((cond_counter,))
    captured, body_counter = (body.placeholder(name) for name in ("value", "counter"))
    if observable:
        body.call_function(hl.device_print, ("row", captured))
    else:
        body.call_function(hl.prefetch, (captured, [0]))
    body.output((body_counter,))
    graphs = [SimpleNamespace(graph_id=i, graph=g) for i, g in enumerate((cond, body))]
    assert (
        _cute_value_reaches_beyond_matmul_epilogue(
            value,
            graphs=graphs,
            depends_on_matmul=lambda _: False,
            is_output_store=lambda _: False,
        )
        is observable
    )


@pytest.mark.parametrize(
    "iterator", ["range", "cutlass.range", "cutlass.range_constexpr"]
)
def test_region_effects_accept_scalar_dataflow_and_known_stores(iterator: str) -> None:
    body = ast.parse(
        f"""
row = cutlass.Int32(cute.arch.block_idx()[0])
stride = a.layout.stride[0]
for i in {iterator}(4):
    value = (a.iterator + row * stride + i).load() if i < size else cutlass.Float16(0)
    value = cute.math.exp2(value).to(cutlass.Float32)
    acc = _helion_pending_collective_mma(0, value, other, acc)
    if i < size:
        (out.iterator + i).store(cutlass.Float16(acc))
    else:
        pass
"""
    ).body
    assert _region_write_roots(body, 0) == {"out"}


@pytest.mark.parametrize(
    "source",
    [
        "cute.arch.atomic_add(ptr, val=value)",
        "cute.arch.atomic_exch(ptr, val=value)",
        "cute.arch.atomic_cas(ptr, cmp=old, val=value)",
        "result = cute.arch.atomic_add(ptr, val=value)",
        "opaque_effect(out)",
        "result = opaque_effect(out)",
        "(out.iterator + i).unknown_write(value)",
        "(out.iterator + i).store(opaque_effect(value))",
        "(out.iterator + i).store(value, unknown_flag=True)",
        "ptr.store(value)",
        "(a.iterator + b.iterator).store(value)",
        "out[i] = value",
        "out[i] += value",
        "out.field = value",
        "left, out[i] = values",
        "del out[i]",
        "cute.arch.sync_threads()",
        "cute.arch.cp_async_commit_group()",
        "if opaque_predicate():\n    pass",
        "for i in opaque_iterator():\n    pass",
        "while predicate:\n    pass",
        "acc = _helion_pending_collective_mma(1, left, right, acc)",
    ],
)
def test_region_effects_refuse_unclassified_effects(source: str) -> None:
    assert _region_write_roots(ast.parse(source).body, 0) is None


def _lower(
    prefix: str = "",
    *,
    root_prefix: str = "",
    outer_header: str | None = None,
    root_suffix: str = "",
) -> str:
    prefix = "\n".join(f"    {line}" for line in prefix.splitlines())
    source = f"""
n_offset = 0
for m_offset in range(0, m, 64):
{prefix}
    k_limit = (limits.iterator + cutlass.Int32(0)).load()
    for m_lane in range(16):
        m_index = m_offset + cutlass.Int32(cute.arch.thread_idx()[1]) * 16 + m_lane
        n_index = n_offset + cutlass.Int32(cute.arch.thread_idx()[0])
        acc = cutlass.Float32(0)
        for k_offset in range(0, k_limit, 16):
            k_index = k_offset
            left = (a.iterator + m_index * 64 + k_index).load()
            right = (b.iterator + k_index * 32 + n_index).load()
            acc = _helion_pending_collective_mma(0, left, right, acc)
        (out.iterator + m_index * 32 + n_index).store(cutlass.Float16(acc))
"""
    if outer_header is not None:
        source = f"{outer_header}:\n{textwrap.indent(source, '    ')}"
    body = ast.parse(f"{root_prefix}\n{source}\n{root_suffix}\n").body
    site = CollectiveMmaSite(
        identity=0,
        m_index="m_index",
        n_index="n_index",
        k_index="k_index",
        m_offset="m_offset",
        n_offset="n_offset",
        k_offset="k_offset",
        bm=64,
        bn=32,
        bk=16,
        m_axis=1,
        n_axis=0,
        dtype="cutlass.Float16",
        grid_row_lane=None,
    )
    counter = itertools.count()
    df = SimpleNamespace(
        # These AST fixtures use explicit pointer loads, not tensor subscripts.
        arguments=[],
        config={"cute_collective_copy": "scalar"},
        tile_strategy=SimpleNamespace(thread_block_dims=lambda: (32, 4, 1)),
        codegen=SimpleNamespace(max_thread_block_dims=(32, 4, 1)),
        new_var=lambda hint: f"{hint}_{next(counter)}",
        cute_state=SimpleNamespace(
            lanes=SimpleNamespace(
                collective_mma_sites=[site],
                collective_mma_emitted_stmt_ids=set(),
                collective_mma_shared_results=set(),
                collective_mma_pure_stmt_ids=set(),
            )
        ),
    )
    tensors = ("a", "b", "out", "limits", "flags", "rows")
    _lower_site(
        body,
        site,
        cast("DeviceFunction", df),
        {*tensors, "m", "active", "seed"},
        {frozenset(pair) for pair in itertools.combinations(tensors, 2)},
    )
    return ast.unparse(
        ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    )


def test_hoisting_preserves_disjoint_row_prefix_store() -> None:
    source = _lower("(out.iterator + cutlass.Int32(0)).store(cutlass.Float16(0))")
    assert "cute.gemm(" in source
    assert "_helion_pending_collective_mma" not in source
    assert "out.iterator" in source


def test_hoisting_checks_bound_reads_even_when_operands_do_not_read_them() -> None:
    # Neither operand's full-tile load uses limits. The reduction bound itself
    # must participate in the alias proof, independently of operand tail masks.
    with pytest.raises(exc.BackendUnsupported, match="may alias row-loop writes"):
        _lower("(limits.iterator + cutlass.Int32(0)).store(cutlass.Int32(16))")


@pytest.mark.parametrize(
    "prefix",
    [
        "cute.arch.atomic_exch((limits.iterator + 0).llvm_ptr, val=cutlass.Int32(16))",
        "opaque_effect(limits)",
        "limits[0] = cutlass.Int32(16)",
    ],
)
def test_hoisting_refuses_effects_hidden_from_pointer_store_scan(prefix: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="unclassified effects"):
        _lower(prefix)


@pytest.mark.parametrize(
    ("root_prefix", "outer_header"),
    [
        ("", "if active"),
        ("predicate = cutlass.Int32(cute.arch.block_idx()[0]) < 4", "if predicate"),
        ("predicate = (flags.iterator + 0).load() > 0", "if predicate"),
        (
            "row = (rows.iterator + 0).load()\npredicate = (flags.iterator + row).load() > 0",
            "if predicate",
        ),
        ("", "for repetition in range(4)"),
        ("count = (flags.iterator + 0).load()", "for repetition in range(count)"),
    ],
)
def test_uniform_enclosing_control_accepts_readonly_metadata(
    root_prefix: str, outer_header: str
) -> None:
    assert "cute.gemm(" in _lower(root_prefix=root_prefix, outer_header=outer_header)


@pytest.mark.parametrize(
    "expression",
    [
        "cutlass.Int32(cute.arch.thread_idx()[0]) < 16",
        "cute.arch.lane_idx() < 16",
        "cute.arch.warp_idx() < 2",
        "opaque_predicate(seed)",
        "_cute_inline_asm_elementwise((seed,), asm='mov.u32 $0, %tid.x;', constraints='=r,r', dtype=cutlass.Int32, is_pure=True) < 16",
    ],
)
def test_scalar_enclosing_predicate_requires_cta_uniformity(expression: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="enclosing control flow"):
        _lower(root_prefix=f"predicate = {expression}", outer_header="if predicate")


@pytest.mark.parametrize(
    "expression",
    [
        "cutlass.Int32(cute.arch.thread_idx()[0]) + 1",
        "cute.arch.lane_idx() + 1",
        "cute.arch.warp_idx() + 1",
        "opaque_count(seed)",
    ],
)
def test_enclosing_loop_trip_count_requires_cta_uniformity(expression: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match="enclosing control flow"):
        _lower(
            root_prefix=f"count = {expression}",
            outer_header="for repetition in range(count)",
        )


@pytest.mark.parametrize(
    "root_suffix",
    [
        "(flags.iterator + 0).store(cutlass.Int32(0))",
        "cute.arch.atomic_exch((flags.iterator + 0).llvm_ptr, val=cutlass.Int32(0))",
        "opaque_effect(flags)",
    ],
)
@pytest.mark.parametrize(
    "outer_header", ["if count > 0", "for repetition in range(count)"]
)
def test_load_derived_control_checks_writes_outside_row_loop(
    root_suffix: str, outer_header: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match="control.flow"):
        _lower(
            root_prefix="count = (flags.iterator + 0).load()",
            outer_header=outer_header,
            root_suffix=root_suffix,
        )


def test_indirect_predicate_checks_metadata_gather_source_writes() -> None:
    with pytest.raises(exc.BackendUnsupported, match="control.flow"):
        _lower(
            root_prefix="row = (rows.iterator + 0).load()\npredicate = (flags.iterator + row).load() > 0",
            outer_header="if predicate",
            root_suffix="(rows.iterator + 0).store(cutlass.Int32(0))",
        )


def test_reduction_bound_checks_writes_outside_row_loop() -> None:
    with pytest.raises(exc.BackendUnsupported, match="control.flow"):
        _lower(root_suffix="(limits.iterator + 0).store(cutlass.Int32(0))")


def test_enclosing_loop_induction_cannot_be_mutated_in_body() -> None:
    with pytest.raises(exc.BackendUnsupported, match="enclosing loop"):
        _lower(
            "repetition = cutlass.Int32(cute.arch.thread_idx()[0])",
            outer_header="for repetition in range(4)",
        )
