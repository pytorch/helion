from __future__ import annotations

from dataclasses import replace
import inspect
import operator
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.ast_extension import unparse
from helion._compiler.cute import block_scaled_mma
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_config import BLOCK_SCALED_CONFIG_KEYS
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_config import tile_walk_fits
from helion._compiler.cute.block_scaled_fused_layout import direct_or_transposed_mode
from helion._compiler.cute.block_scaled_mma import _plan_block_scaled
from helion._compiler.cute.block_scaled_mma import render_integer_recipe
from helion._compiler.cute.block_scaled_provenance import BLOCK_SCALED_PROVENANCE
from helion._compiler.cute.block_scaled_provenance import IntegerRecipe
from helion._compiler.cute.block_scaled_provenance import _plain_load
from helion._compiler.cute.block_scaled_provenance import integer_recipe
from helion._compiler.cute.block_scaled_provenance import operand_fingerprint
from helion._compiler.cute.pdl_release import generic_release_rendered
from helion._testing import cute_nvfp4
from helion._testing import import_example
from helion._testing import import_path
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind_in_outer_trace
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import whole_refusal
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan as _wrapper_plan
from helion._testing.cute_nvfp4 import bind_native as _bind_native
from helion._testing.cute_nvfp4 import inputs as _inputs
from helion._testing.cute_nvfp4 import native_config as _native_config
from helion._testing.cute_nvfp4 import plain_scales as _plain_scales
from helion.autotuner.config_generation import ConfigGeneration
from helion.language import creation_ops
from helion.language import memory_ops
from helion.runtime.cute.host_wrappers.block_scaled import emit_block_scaled
from helion.runtime.cute.host_wrappers.context import HostWrapperContext

_nvfp4_w4a4_matmul_kernel = import_example("nvfp4_gemm")._nvfp4_w4a4_matmul_kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion._compiler.device_ir import GraphInfo


@pytest.mark.parametrize(
    "shape", [(128, 16, 128), (512, 64, 512), (1024, 128, 1024), (73, 5, 41)]
)
@pytest.mark.parametrize("static", [False, True])
def test_original_and_dynamic_metadata_are_proved(
    shape: tuple[int, int, int], static: bool
) -> None:
    bound, _ = _bind_native(shape, static=static)
    with cpu_target():
        plan = _wrapper_plan(bound.to_code(_native_config()))
    assert (plan["m"], plan["k"], plan["n"]) == (shape[0], shape[1] * 16, shape[2])
    assert plan["lhs_row_fast"] is False and plan["rhs_row_fast"] is True
    assert "input_tensor_metadata" in bound.env.compiler_fact_specialization_facts


def test_cute_pdl_stays_out_of_the_replaced_kernel() -> None:
    """The plan's host entry replaces the generic kernel's launch (``passes.pdl.whole_root_host_call``):
    ``cute_pdl`` reaches the plan's ``pdl`` only, not a wait, a release or the PDL launch attribute of the
    generic kernel."""
    bound, _ = _bind_native()
    with cpu_target():
        source = bound.to_code(_native_config(cute_pdl=True))
    assert _wrapper_plan(source)["pdl"] is True
    assert "griddepcontrol" not in source
    assert "_helion_cute_use_pdl" not in source
    assert not generic_release_rendered(source)


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="this PyTorch build lacks Helion's Inductor template lowering",
)
def test_dynamic_inductor_render_runs_the_generic_contraction() -> None:
    """Inductor runs its render of a dynamic-shape graph at every size the
    graph accepts, without the binding's dispatch guards, so the exact sizes
    the native plan needs are no proof there.  The render takes the generic
    contraction, as without the knob, rather than refusing a config
    Inductor's tuner may have chosen; a static graph's keeps the native plan."""
    from helion._compiler._inductor.template_buffer import render_inductor_ast

    bound, _ = _bind_native((128, 16, 128), static=False)
    with cpu_target():

        def render(config: helion.Config, *, symbolic: bool) -> str:
            return unparse(
                render_inductor_ast(bound, config, symbolic_input_layouts=symbolic)
            )

        static = render(_native_config(), symbolic=False)
        dynamic = render(_native_config(), symbolic=True)
        generic = render(_native_config(cute_scaled_mma=False), symbolic=True)
    assert _wrapper_plan(static)["kind"] == "block_scaled_mma"
    assert "block_scaled_mma" not in dynamic
    assert dynamic == generic


def test_an_outer_trace_binding_refuses_a_declined_native_plan() -> None:
    """Only Inductor's render of a dynamic graph skips the binding's dispatch
    guards.  A binding from an outer trace's FakeTensors keeps them, but its
    hints are that trace's, so the native plan declines there: the pinned
    config is refused, as before, not replaced by the generic contraction."""
    _, args = _bind_native((128, 16, 128), static=False)
    kernel = helion.kernel(
        _nvfp4_w4a4_matmul_kernel.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
    )
    bound = cpu_bind_in_outer_trace(kernel, args)
    with (
        cpu_target(),
        pytest.raises(
            exc.BackendUnsupported,
            match="native block-scaled contraction proof declined",
        ),
    ):
        bound.to_code(_native_config())


@pytest.mark.parametrize("form", ["index", "shifted"])
def test_store_index_requires_an_unchanged_element_range(form: str) -> None:
    _, args = _bind_native(generic=True)
    with cpu_target():
        kernel = helion.kernel(_plain_scales.fn, backend="cute", static_shapes=True)
        bound = kernel._bind_isolated((*args, None, None, form))
        if form == "index":
            assert (
                _wrapper_plan(bound.to_code(_native_config()))["kind"]
                == "block_scaled_mma"
            )
        else:
            with pytest.raises(
                exc.BackendUnsupported, match="contraction proof declined"
            ):
                bound.to_code(_native_config())


@pytest.mark.parametrize("persistent", [True, False])
def test_the_walk_bound_takes_the_stride_of_the_schedule(persistent: bool) -> None:
    """A CTA's walk adds its stride to the last tile it takes, in 32 bits. A
    persistent worker strides by the workers of its launch; a launch of one
    cluster per tile strides by its tiles, which the bound is then asked
    with. A plan the bound does not fit is declined."""
    bound, _ = _bind_native()
    asked: list[tuple[int, int, int]] = []

    def record(tiles: int, cluster: int, stride: int) -> bool:
        asked.append((tiles, cluster, stride))
        return tile_walk_fits(tiles, cluster, stride)

    config = _native_config(cute_scaled_persistent=persistent)
    with cpu_target():
        with patch.object(block_scaled_mma, "tile_walk_fits", record):
            plan = _wrapper_plan(bound.to_code(config))
        ((tiles, cluster, stride),) = asked
        assert cluster == plan["cluster_m"]
        assert stride == (plan["num_sm"] if persistent else tiles)
        assert tiles != plan["num_sm"]
        with (
            patch.object(block_scaled_mma, "tile_walk_fits", lambda *_: False),
            pytest.raises(exc.BackendUnsupported, match="contraction proof declined"),
        ):
            bound.to_code(config)


@pytest.mark.parametrize("spelled", ["tile", "lhs_row"])
def test_one_product_holds_its_operands_to_the_bound_layouts(spelled: str) -> None:
    """The device code of one NVFP4 product reads its operands and scales and
    stores its output in the element types and layouts of the binding, also
    where the kernel has no row bound and no multiplier, written with the
    tile or with the tile's ``.index`` (which this lowering takes natively).
    The plan records them, and the wrapper, built for the layouts of a
    launch, refuses another: the scale bytes as integers, which the source
    would scale by and the preparation reads as E4M3."""
    _, args = _bind_native(generic=True)
    with cpu_target():
        kernel = helion.kernel(_plain_scales.fn, backend="cute", static_shapes=True)
        bound = kernel._bind_isolated((*args, None, None, "tile", spelled))
        plan = _wrapper_plan(bound.to_code(_native_config()))
    roles = ("lhs", "rhs", "lhs_scale", "rhs_scale", "out")
    held = dict(zip(roles, cast("tuple[torch.Tensor, ...]", args[:5]), strict=True))
    assert plan["operand_layouts"] == {
        role: (str(t.dtype), tuple(t.shape), t.stride()) for role, t in held.items()
    }

    def validate(p: dict[str, object], launched: dict[str, torch.Tensor]) -> None:
        schema: list[tuple[object, ...]] = [()] * 16
        for role, t in launched.items():
            schema[plan[role + "_idx"]] = (
                "tensor",
                str(t.dtype),
                t.ndim,
                tuple(t.shape),
                t.stride(),
                16,
            )
        emit_block_scaled(HostWrapperContext([], [], p, None, schema, None, None), p)

    validate(plan, held)
    for role, other in (
        ("lhs_scale", held["lhs_scale"].view(torch.uint8)),
        ("lhs", held["lhs"].view(torch.uint8)),
        ("out", torch.empty_like(held["out"], dtype=torch.float16)),
        ("rhs", torch.empty_like(held["rhs"])[..., :-1]),
    ):
        with pytest.raises(
            exc.BackendUnsupported,
            match=f"block-scaled {role} does not match the bound layout",
        ):
            validate(plan, held | {role: other})
    bare = {key: value for key, value in plan.items() if key != "operand_layouts"}
    with pytest.raises(exc.BackendUnsupported, match="needs the bound layouts"):
        validate(bare, held)


@pytest.mark.parametrize("load", ["", "_scale"], ids=["data", "scales"])
def test_an_operand_subscript_named_by_its_index_keeps_the_proof(load: str) -> None:
    """A load of an operand, of its packed data or of its scales, may name
    its rows, K groups or columns by the tile or by the tile's ``.index``.
    Lowering turns the second into the first after the rewrite has sealed
    the operands' arithmetic, and the seal reads both alike
    (``operand_fingerprint``): every spelling is the tile's binding, with
    its candidate status, default and whole seed list, the 18 block-scaled
    starts among them, and a start generates the kernel it generates for
    the tile. The first registered start stands for the 18: the seal that
    reads the spelling is the same under every config, and
    test_all_native_seeds_round_trip_and_emit renders every start of a
    kernel of one product."""
    _, args = _bind_native(generic=True)
    spellings = [
        f"{side}{load}_{dim}"
        for side, dims in (("lhs", ("row", "group")), ("rhs", ("group", "column")))
        for dim in dims
    ]
    with cpu_target():
        kernel = helion.kernel(_plain_scales.fn, backend="cute", static_shapes=True)
        facts = []
        for spelled in ("tile", *spellings):
            bound = kernel._bind_isolated((*args, None, None, "tile", spelled))
            spec = bound.config_spec
            seeds = list(spec.compiler_seed_configs)
            native = [
                seed for seed in seeds if seed.config.get("cute_scaled_mma") is True
            ]
            facts.append(
                (
                    spec.cute_scaled_mma_available,
                    spec.default_config(),
                    seeds,
                    len(native),
                    bound.to_code(native[0]),
                )
            )
        assert all(fact == facts[0] for fact in facts[1:])
        available, default, _, count, code = facts[0]
        assert available
        assert default.config.get("cute_scaled_mma", False) is False
        assert count == 18
        assert _wrapper_plan(code)["kind"] == "block_scaled_mma"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_generic_scale_layout_and_output_dtype(dtype: torch.dtype) -> None:
    bound, _ = _bind_native(generic=True, static=False, dtype=dtype)
    with cpu_target():
        plan = _wrapper_plan(
            bound.to_code(
                _native_config(
                    cute_scaled_cluster_m=1,
                    cute_scaled_tile_n=128,
                    cute_scaled_tile_k=64,
                    cute_scaled_stages=3,
                )
            )
        )
    assert plan["lhs_scale_span"] == 73 * 5
    assert plan["rhs_scale_span"] == 5 * 41
    assert plan["scale_value"] == 1.0


# The limit the plan names for an epilogue it does not run, as the whole of
# a refusal's reasons and to its end.
_EPILOGUE = whole_refusal(
    "the stored value is not the contraction's result under an epilogue the "
    "consumer runs: the result r, r * f or f * r for one float f (a finite "
    "literal or a host value), (r * row[m].unsqueeze(1)) * scalar[0] as "
    "written for FP32 tensors row and scalar and the store's row index m "
    "(then any conversions to FP16, BF16 or FP32), or a pure pointwise "
    "TensorSSA epilogue over the contraction accumulator(s)"
)
_ORDERED = "((acc * row_scale[row].unsqueeze(1)) * final_scale[0])"
# Stored values outside the specialized scalar/tensor-scale matcher:
# - ``swapped`` reads the two auxiliary scale tensors in the wrong order and
#   still declines with ``_EPILOGUE``;
# - ``integer_factor`` and ``infinite_factor`` are pure accumulator pointwise
#   epilogues and lower through ``PointwiseLowering`` (``epilogue_program``).
_OTHER_EPILOGUES = {
    "swapped": "((acc * final_scale[0]) * row_scale[row].unsqueeze(1))",
    "integer_factor": "(acc * 2)",
    "infinite_factor": "(acc * 1e309)",
}


@pytest.mark.parametrize(
    "case",
    ["valid", "scalar_extent", "row_stride", "output_alias", *_OTHER_EPILOGUES],
)
def test_ordered_tensor_scales(case: str, tmp_path: Path) -> None:
    # Natural scales, transposed weight data, and M/N/K tails: this exercises
    # the ordinary two-launch preparation path, independent of blocked atoms.
    m, groups, n = 73, 5, 41
    _, operands = _bind_native((m, groups, n), generic=True)
    row = torch.empty(m * 2)[::2] if case == "row_stride" else torch.empty(m)
    if case == "output_alias":
        out = cast("torch.Tensor", operands[4])
        row = out.view(-1)[: 2 * m].view(torch.float32)
    scalar = torch.empty(2) if case == "scalar_extent" else torch.empty(4)[1:2]
    fn = _plain_scales.fn
    if case in _OTHER_EPILOGUES:
        # The same kernel with another stored value: the plan names the
        # epilogues it runs. One module name a case: ``import_path`` keeps a
        # module by its file name.
        source = inspect.getsource(cute_nvfp4)
        assert source.count(_ORDERED) == 1
        path = tmp_path / f"plain_scales_{case}.py"
        path.write_text(source.replace(_ORDERED, _OTHER_EPILOGUES[case]))
        fn = import_path(path).plain_scales.fn
    with cpu_target():
        kernel = helion.kernel(fn, backend="cute", static_shapes=True)
        bound = kernel._bind_isolated((*operands, row, scalar))
        config = _native_config()
        if case == "valid":
            plan = _wrapper_plan(bound.to_code(config))
            assert plan["row_multiplier_idx"] != plan["post_multiplier_idx"]
            assert plan["prepare"] == "tiled"
            assert plan["round_dtypes"] == ("torch.bfloat16",)
        elif case in ("integer_factor", "infinite_factor"):
            # Pure accumulator pointwise epilogues now lower through
            # PointwiseLowering instead of requiring a finite float host alpha.
            plan = _wrapper_plan(bound.to_code(config))
            assert "epilogue_program" in plan
            assert plan["epilogue_program"][2] == 1
        else:
            with pytest.raises(
                exc.BackendUnsupported,
                match=_EPILOGUE
                if case in _OTHER_EPILOGUES
                else "contraction proof declined",
            ):
                bound.to_code(config)


def test_a_host_factor_is_not_judged() -> None:
    """Only a literal factor has to be finite. The plan binds a host value by
    its argument and never writes it, so the kernel plans whatever the value
    is when it is bound."""
    args = _inputs(73, 5, 41)
    with cpu_target():
        kernel = helion.kernel(
            _nvfp4_w4a4_matmul_kernel.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
        )
        bound = kernel._bind_isolated((*args[:5], float("inf")))
        plan = _wrapper_plan(bound.to_code(_native_config()))
    assert "scale_idx" in plan and "scale_value" not in plan


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_explicit_intermediate_rounding_is_retained(dtype: torch.dtype) -> None:
    bound, _ = _bind_native(dtype=dtype)
    with cpu_target():
        plan = _wrapper_plan(bound.to_code(_native_config()))
    assert plan["round_dtypes"] == ("torch.bfloat16", str(dtype))


@pytest.mark.parametrize("mask,other", [(True, None), (None, 1), (False, 0)])
def test_source_load_mask_and_fill_require_the_original_proof(
    mask: bool | None, other: int | None
) -> None:
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = torch.empty((8,), dtype=torch.float4_e2m1fn_x2)
    load = graph.call_function(memory_ops.load, (source, [0], mask, other))
    assert _plain_load(load, torch.float4_e2m1fn_x2) is None


@skipUnlessBackends(["cute"])
def test_output_aliasing_an_input_declines_native_reordering() -> None:
    args = list(_inputs(4, 3, 4))
    packed = cast("torch.Tensor", args[0])
    args[4] = packed.view(torch.bfloat16).reshape(-1)[:16].view(4, 4)
    with cpu_target():
        kernel = helion.kernel(
            _nvfp4_w4a4_matmul_kernel.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
        )
        bound = kernel._bind_isolated(tuple(args))
        with pytest.raises(
            exc.BackendUnsupported, match="block-scaled contraction proof declined"
        ):
            bound.to_code(_native_config())


@pytest.mark.parametrize("strides", [(0, 1), (1, 0), (1, 1)])
@skipUnlessBackends(["cute"])
def test_overlapping_output_elements_decline_native_reordering(
    strides: tuple[int, int],
) -> None:
    args = list(_inputs(4, 3, 4))
    args[4] = torch.empty_strided((4, 4), strides, dtype=torch.bfloat16)
    with cpu_target():
        kernel = helion.kernel(
            _nvfp4_w4a4_matmul_kernel.fn,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
        )
        bound = kernel._bind_isolated(tuple(args))
        with pytest.raises(
            exc.BackendUnsupported, match="block-scaled contraction proof declined"
        ):
            bound.to_code(_native_config())


@pytest.mark.parametrize("strides", [(1, 6), (7, 1), (11, 2)])
@skipUnlessBackends(["cute"])
def test_noncontiguous_disjoint_output_layout_is_supported(
    strides: tuple[int, int],
) -> None:
    args = list(_inputs(4, 3, 4))
    args[4] = torch.empty_strided((4, 4), strides, dtype=torch.bfloat16)
    with cpu_target():
        kernel = helion.kernel(
            _nvfp4_w4a4_matmul_kernel.fn,
            backend="cute",
            static_shapes=False,
            autotune_effort="none",
        )
        bound = kernel._bind_isolated(tuple(args))
        assert _wrapper_plan(bound.to_code(_native_config()))["m"] == 4


def test_all_native_seeds_round_trip_and_emit() -> None:
    bound, _ = _bind_native()
    assert bound.host_function is not None
    with bound.env, cpu_target():
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        generation = ConfigGeneration(bound.config_spec)
        assert len(seeds) == 18
        for seed in seeds:
            bound.config_spec.normalize(seed)
            restored = generation.unflatten(generation.flatten(seed))
            assert all(restored[key] == value for key, value in seed.items())
    with cpu_target():
        for seed in seeds:
            assert _wrapper_plan(bound.to_code(seed))["kind"] == "block_scaled_mma"


@pytest.mark.parametrize(
    "key,value",
    [
        ("cute_scaled_mma", 1),
        ("cute_scaled_cluster_m", True),
        ("cute_scaled_tile_k", 32),
        ("cute_scaled_tile_n", 32),
        ("cute_scaled_prepare_rows", 8),
        ("cute_scaled_epilogue_n", 16),
        ("cute_scaled_stages", 1),
        ("cute_scaled_persistent", 0),
    ],
)
def test_invalid_native_configuration_is_not_silently_accepted(
    key: str, value: object
) -> None:
    with pytest.raises(exc.InvalidConfig):
        normalize_block_scaled_config(
            {key: value}, available=True, capability=(10, 0), fix_invalid=False
        )


def test_native_configuration_requires_proven_format_and_hardware() -> None:
    for available, capability in ((False, (10, 0)), (True, (9, 0)), (True, None)):
        with pytest.raises(exc.InvalidConfig):
            normalize_block_scaled_config(
                {"cute_scaled_mma": True},
                available=available,
                capability=capability,
                fix_invalid=False,
            )
    config: dict[str, object] = dict.fromkeys(BLOCK_SCALED_CONFIG_KEYS, 123)
    normalize_block_scaled_config(
        config, available=False, capability=(10, 0), fix_invalid=True
    )
    assert not config


@pytest.mark.parametrize(
    "change",
    [
        "loop_effect",
        "root_effect",
        "carried_result",
        "negative_zero",
        "partial_output",
        "unknown_index",
        "unavailable_coordinate",
        "float_epilogue",
        "extra_loop_result",
        "changed_operand",
        "changed_scale_arithmetic",
    ],
)
def test_native_region_proof_rejects_changed_semantics(change: str) -> None:
    bound, _ = _bind_native()
    checked = False

    def probe(graphs: list[GraphInfo]) -> None:
        nonlocal checked
        assert _plan_block_scaled(graphs) is not None
        info, contraction = next(
            (info, node)
            for info in graphs
            for node in info.graph.nodes
            if BLOCK_SCALED_PROVENANCE in node.meta
        )
        root = next(
            info
            for info in graphs
            if any(node.target is memory_ops.store for node in info.graph.nodes)
        )
        store = next(
            node for node in root.graph.nodes if node.target is memory_ops.store
        )
        if change in ("loop_effect", "root_effect"):
            graph = info.graph if change == "loop_effect" else root.graph
            with graph.inserting_before(
                next(node for node in graph.nodes if node.op == "output")
            ):
                graph.call_function(memory_ops.store, store.args)
        elif change == "carried_result":
            contraction.args = (*contraction.args[:2], 0.0, contraction.args[3])
        elif change == "negative_zero":
            seed = next(
                node for node in root.graph.nodes if node.target is creation_ops.full
            )
            seed.args = (seed.args[0], -0.0, *seed.args[2:])
        elif change == "partial_output":
            store.args = (*store.args[:3], True)
        elif change in ("unknown_index", "unavailable_coordinate"):
            provenance = contraction.meta[BLOCK_SCALED_PROVENANCE]
            if change == "unknown_index":
                invalid = IntegerRecipe("opaque", value=0)
            else:
                invalid = IntegerRecipe("coordinate", value=99999)
            lhs = replace(provenance.lhs, scale_indices=(invalid,))
            contraction.meta[BLOCK_SCALED_PROVENANCE] = replace(provenance, lhs=lhs)
        elif change == "float_epilogue":
            multiply = next(
                node
                for node in root.graph.nodes
                if node.target is torch.ops.aten.mul.Tensor
            )
            multiply.meta["val"] = multiply.meta["val"].double()
        elif change == "extra_loop_result":
            output = next(node for node in info.graph.nodes if node.op == "output")
            output.args = ([contraction, contraction],)
        elif change == "changed_operand":
            contraction.args = (
                contraction.args[1],
                contraction.args[0],
                *contraction.args[2:],
            )
        elif change == "changed_scale_arithmetic":
            multiply = next(
                node
                for node in info.graph.nodes
                if node.target is torch.ops.aten.mul.Tensor
                and isinstance(node.meta.get("val"), torch.Tensor)
                and node.meta["val"].dtype == torch.float32
            )
            multiply.args = (multiply.args[0], 2.0)
        assert _plan_block_scaled(graphs) is None
        checked = True
        raise _StoppedProof

    with (
        cpu_target(),
        patch(
            "helion._compiler.cute.block_scaled_mma.plan_block_scaled",
            side_effect=probe,
        ),
        pytest.raises(_StoppedProof),
    ):
        bound.to_code(_native_config())
    assert checked


class _StoppedProof(Exception):
    pass


@pytest.mark.parametrize(
    "target", [operator.getitem, operator.neg, torch.ops.aten.item.default]
)
def test_integer_recipe_rejects_opaque_values_even_with_concrete_metadata(
    target: Callable[..., object],
) -> None:
    bound, _ = _bind_native()
    graph = torch.fx.Graph()
    node = graph.call_function(target, (0,))
    node.meta["val"] = 7
    with bound.env:
        assert integer_recipe(node, bound.env) is None


def test_integer_recipe_uses_strict_bounds_and_expansion_limit() -> None:
    row = IntegerRecipe("coordinate", value=0, bits=32)
    literal = IntegerRecipe("constant", value=1)

    def render(recipe: IntegerRecipe, extent: int = 17):
        return render_integer_recipe(
            recipe,
            coordinates={0: ("row", extent)},
            resolve=lambda value: value if type(value) is int else None,
        )

    rendered = render(row)
    assert rendered is not None and rendered.high == 16
    assert render(IntegerRecipe("add", (row, literal), bits=32), (1 << 31)) is None
    assert (
        render(IntegerRecipe("floordiv", (row, IntegerRecipe("constant", value=0))))
        is None
    )
    tree = row
    for _ in range(15):
        tree = IntegerRecipe(
            "mod",
            (
                IntegerRecipe("mul", (tree, tree), bits=32),
                IntegerRecipe("constant", value=17),
            ),
            bits=32,
        )
    assert render(tree) is None
    for _ in range(256):
        row = IntegerRecipe("cast", (row,), bits=32)
    assert render(row) is None


def test_source_proof_declines_deep_dags_without_python_recursion_failure() -> None:
    bound, _ = _bind_native()
    graph = torch.fx.Graph()
    node = graph.call_function(operator.add, (0, 1))
    node.meta["val"] = 1
    for _ in range(256):
        node = graph.call_function(operator.add, (node, 1))
        node.meta["val"] = 1
    with bound.env:
        assert integer_recipe(node, bound.env) is None
    assert operand_fingerprint((node, node)) is None


def test_signed_scale_normalization_preserves_every_finite_operand_and_zero_sign() -> (
    None
):
    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    encoded_scales = torch.arange(256, dtype=torch.int64).to(torch.uint8)
    scales = encoded_scales.view(torch.float8_e4m3fn).float()
    bytes_ = torch.arange(256, dtype=torch.int64).to(torch.uint8)
    normalized = bytes_[:, None] ^ ((encoded_scales[None, :] >> 7) * 136)
    positive_scales = (encoded_scales & 127).view(torch.float8_e4m3fn).float()
    for shift in (0, 4):
        original = values[((bytes_.to(torch.int64) >> shift) & 15)[:, None]] * scales
        prepared = values[(normalized.to(torch.int64) >> shift) & 15] * positive_scales
        finite = ~torch.isnan(original)
        assert torch.equal(
            original.view(torch.int32)[finite], prepared.view(torch.int32)[finite]
        )
        assert torch.equal(torch.isnan(original), torch.isnan(prepared))


def test_single_row_fused_operand_has_a_full_tma_pitch() -> None:
    addresses = tuple(f"row * 128 + group * 8 + {b}" for b in range(8))
    assert direct_or_transposed_mode(addresses, 1, 16) == ("direct", 128)
