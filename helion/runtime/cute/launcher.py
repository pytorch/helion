"""CuTe DSL (cutlass) runtime: launcher, wrapper codegen, and launch caching.

Extracted from ``helion/runtime/__init__.py``; the cutedsl-specific launch path
lives here so the package root stays backend-neutral. ``helion.runtime`` re-exports
the public entry points (``default_cute_launcher``, ``cute_cuda_graph``).
``cutlass`` is imported lazily inside the functions that need it, so importing this
module never requires a CuTe/cutlass install.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from dataclasses import field
import hashlib
import importlib
import linecache
import logging
import math
import os
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
import weakref

import torch
from torch._prims_common import compute_required_storage_length
from torch._subclasses import FakeTensor
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.utils.weak import WeakIdKeyDictionary

from ... import exc
from ..._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from ..._compiler.cute.dtypes import CUTLASS_DTYPE_NAME
from ..._compiler.cute.dtypes import cutlass_pointer_dtype
from ..._compiler.cute.grouped_balanced_workers import balanced_workers_index_domain
from ..._compiler.cute.grouped_d_shift import bounded_d_shift_index_domain
from ..._compiler.cute.grouped_full_coverage import full_coverage_index_domain
from ..._compiler.cute.grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from ..._compiler.cute.grouped_panel_raster import GROUPED_PANEL_RATIO_CHOICES
from ..._compiler.cute.grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from ..._compiler.cute.grouped_panel_raster import grouped_device_panel_index_domain
from ..._compiler.cute.grouped_panel_raster import grouped_panel_ratio_index_domain
from ..._compiler.cute.grouped_worklist import GroupedWorklistRows
from ..._compiler.cute.grouped_worklist import Tcgen05GroupedWorklistValidationError
from ..._compiler.cute.grouped_worklist import (
    _tcgen05_grouped_worklist_rows_from_flattened,
)
from ..._compiler.cute.grouped_worklist import (
    tcgen05_grouped_worklist_compatible_source_m_tiles,
)
from ..._compiler.cute.grouped_worklist import validate_tcgen05_grouped_worklist_rows
from ..._compiler.cute.strategies import TCGEN05_LEGAL_L2_SWIZZLE_SIZES
from ..._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL,
)
from ..._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS,
)
from ..._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT
from ..._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
from ..._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE,
)
from ..._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES,
)
from ..._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_WORKLIST_STORE_SHAPE
from ..._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE,
)
from ..._compiler.cute.tcgen05_constants import Tcgen05GroupedRuntimeTileField
from ..._compiler.cute.tensormap_fetch_window import fetch_window_elements
from ..._compiler.host_tensor_placeholders import module_globals
from ..._compiler.host_tensor_placeholders import raise_unloaded_host_tensor
from ..triton.launcher import get_num_sm
from .arg_signature import ArgSignature
from .arg_signature import FastpathTensorGuard
from .arg_signature import ScalarArgFact
from .arg_signature import TensorArgFact
from .arg_signature import _CuteLastScalarArgGuard
from .arg_signature import _CuteLastTensorArgGuard
from .arg_signature import kernel_param_is_constexpr as _cute_kernel_param_is_constexpr
from .arg_signature import pointer_alignment as _cute_pointer_alignment
from .arg_signature import scalar_annotation as _cute_scalar_annotation
from .arg_signature import schema_bakes_layout as _cute_schema_bakes_layout
from .arg_signature import schema_pointer_alignment as _cute_schema_pointer_alignment
from .arg_signature import (
    schema_with_pointer_alignment as _cute_schema_with_pointer_alignment,
)
from .arg_signature import validate_launcher_tensor as _validate_cute_launcher_tensor
from .capture_pdl_launch import has_capture_contract
from .capture_pdl_launch import prepare_capture_launch
from .capture_pdl_launch import side_launch_stream
from .compile_cache import CompiledCuteLauncher as _CompiledCuteLauncher
from .compile_cache import disk_cache_key as _cute_disk_cache_key
from .compile_cache import function_globals
from .compile_cache import (
    merge_default_compile_options as _merge_default_compile_options,
)
from .compile_cache import (
    patch_cutlass_jit_shutdown_unload as _patch_cutlass_jit_shutdown_unload,
)
from .exchange_workspace import ExchangeWorkspaceArg as _CuteExchangeWorkspaceArg
from .exchange_workspace import cached_exchange_workspace as _cached_exchange_workspace
from .exchange_workspace import hold_through_launch as _hold_through_launch
from .fast_relaunch import HOST_CELL_ADDRESS_FLOOR as _CUTE_HOST_CELL_ADDRESS_FLOOR
from .fast_relaunch import CuteFastRelaunch as _CuteFastRelaunch
from .fast_relaunch import ExchangeWorkspaces as _CuteExchangeWorkspaces
from .fast_relaunch import FastRelaunchTable as _CuteFastRelaunchTable
from .fast_relaunch import PackedLaunch as _CutePackedLaunch
from .fast_relaunch import cxx_tensor_guards as _cute_cxx_tensor_guards
from .fast_relaunch import launch_key as _cute_launch_key
from .fast_relaunch import packed_launch as _cute_packed_launch
from .fast_relaunch import shared_exchange_workspaces as _shared_exchange_workspaces
from .host_wrappers import HOST_WRAPPER_EMITTERS
from .host_wrappers import HostWrapperContext
from .host_wrappers import wrapped_grouped_descriptors
from .host_wrappers.grouped_static import grouped_static_active_clusters
from .host_wrappers.mma_dag import mma_dag_alias_guard as _mma_dag_alias_guard
from .host_wrappers.mma_dag import tensor_byte_span
from .host_wrappers.ragged_k_sm100 import validate_ragged_k_sm100_launch_args
from .host_wrappers.recurrences import build_chunk_prepare_tensor_maps
from .host_wrappers.recurrences import build_chunk_recurrence_tensor_maps
from .host_wrappers.recurrences import chunk_recurrence_tensor_map_specs
from .host_wrappers.recurrences import validate_gdn_recurrence_launch_args
from .launch_caches import (
    DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT as _TCGEN05_DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT,
)
from .launch_caches import FAST_RELAUNCH_STATE_LIMIT as _FAST_RELAUNCH_STATE_LIMIT
from .launch_caches import FASTPATH_ATTRIBUTE as _FASTPATH_ATTRIBUTE
from .launch_caches import FASTPATHS_ATTRIBUTE as _FASTPATHS_ATTRIBUTE
from .launch_caches import (
    GROUPED_STATIC_METADATA_CACHE_LIMIT as _TCGEN05_GROUPED_STATIC_METADATA_CACHE_LIMIT,
)
from .launch_caches import LAST_LAUNCH_CACHE_ATTRIBUTE as _LAST_LAUNCH_CACHE_ATTRIBUTE
from .launch_caches import LAUNCH_ARG_CACHE_LIMIT as _CUTE_LAUNCH_ARG_CACHE_LIMIT
from .launch_caches import (
    MMA_DAG_FIXUP_WORKSPACE_CACHE_LIMIT as _MMA_DAG_FIXUP_WORKSPACE_CACHE_LIMIT,
)
from .launch_caches import (
    SPLIT_K_WORKSPACE_CACHE_LIMIT as _TCGEN05_SPLIT_K_WORKSPACE_CACHE_LIMIT,
)
from .launch_caches import GroupedLaunchContext as _CuteGroupedLaunchContext
from .launch_caches import (
    GroupedStaticMetadataCacheEntry as _Tcgen05GroupedStaticMetadataCacheEntry,
)
from .launch_caches import (
    GroupedStaticMetadataResult as _Tcgen05GroupedStaticMetadataResult,
)
from .launch_caches import LaunchArgCacheEntry as _CuteLaunchArgCacheEntry
from .launch_caches import cuda_stream_capture_context as _cuda_stream_capture_context
from .launch_caches import cute_cuda_graph as cute_cuda_graph
from .launch_caches import drop_oldest
from .launch_caches import kept_for_launch
from .launch_caches import kernel_cache
from .launch_caches import mark_newest
from .launch_caches import (
    track_cuda_graph_cache_entry as _track_cute_cuda_graph_cache_entry,
)
from .launch_descriptor import (
    STAGED_OPERAND_ALIGNMENT as _CUTE_STAGED_OPERAND_ALIGNMENT,
)
from .launch_descriptor import bake_tensor_shapes as _cute_bake_tensor_shapes_guard
from .launch_descriptor import cluster_shape as _cute_cluster_shape
from .launch_descriptor import cooperative as _cute_cooperative
from .launch_descriptor import cute_launch_descriptor
from .launch_descriptor import min_blocks_per_mp as _cute_min_blocks_per_mp
from .launch_descriptor import preferred_smem_carveout as _cute_preferred_smem_carveout
from .launch_descriptor import use_pdl as _cute_use_pdl
from .occupancy import resident_clusters as _cute_resident_clusters
from .plan_facts import plan_int_value as _plan_int_value
from .plan_facts import plan_str_value as _plan_str_value
from .plan_facts import (
    tcgen05_grouped_dynamic_ab_tensormap_rank as _tcgen05_grouped_dynamic_ab_tensormap_rank,
)
from .plan_facts import (
    tcgen05_grouped_scheduler_mode as _tcgen05_grouped_scheduler_mode,
)
from .plan_facts import tcgen05_plan_orientation as _tcgen05_plan_orientation
from .strided_reads import read_prefix

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Hashable
    from collections.abc import Sequence


log: logging.Logger = logging.getLogger(__name__)

# The element type of a global-memory pointer to a torch dtype
# (``helion._compiler.cute.dtypes``); tests patch this name on the launcher.
_torch_dtype_to_cutlass = cutlass_pointer_dtype


def _append_cute_wrapper_plan(
    body: list[str],
    call_args: list[str],
    plan: dict[str, object],
    num_sm: int | None = None,
    schema_key: Sequence[tuple[object, ...]] | None = None,
    device: torch.device | None = None,
    kernel_plans: Sequence[dict[str, object]] = (),
) -> None:
    """Append one wrapper plan's host setup to the ``@cute.jit`` wrapper body.

    Dispatches to the :class:`HostWrapperEmitter` registered for the plan's
    kind (``helion.runtime.cute.host_wrappers``).  ``kernel_plans`` are all
    the wrapper plans of the kernel, ``plan`` among them.
    """
    context = HostWrapperContext(
        body=body,
        call_args=call_args,
        plan=plan,
        num_sm=num_sm,
        schema_key=schema_key,
        device=device,
        descriptors=wrapped_grouped_descriptors(plan),
        kernel_plans=kernel_plans,
    )
    kind = plan["kind"]
    emitter = HOST_WRAPPER_EMITTERS.get(cast("str", kind))
    if emitter is None:
        raise exc.BackendUnsupported("cute", f"wrapper plan kind: {kind}")
    emitter.emit(context, plan)


def _create_cute_wrapper(
    cute_kernel: object,
    schema_key: tuple[tuple[object, ...], ...],
    block: tuple[int, int, int],
    num_sm: int | None = None,
    device: torch.device | None = None,
) -> object:
    _patch_cutlass_jit_shutdown_unload()
    import cutlass
    import cutlass.cute as cute

    cuda_driver = importlib.import_module("cuda.bindings.driver")
    kernel_name = getattr(cast("Any", cute_kernel), "__name__", "cute_kernel")
    kernel_tag = f"{kernel_name}_{id(cute_kernel):x}"
    func_name = f"_helion_cute_launch_{kernel_tag}"
    params: list[str] = []
    body: list[str] = []
    call_args: list[str] = []
    # Values that the wrapper reads from its globals (see ``scalar_constexpr``).
    constants: dict[str, object] = {}

    for i, entry in enumerate(schema_key):
        kind = entry[0]
        if kind == "tensor":
            ptr_name = f"arg{i}_ptr"
            params.append(f"{ptr_name}: cute.Pointer")
            if len(entry) in (5, 6):
                # ("tensor", dtype, rank, sizes, strides[, alignment]) — baked
                # layout. An omitted alignment denotes the original 16-byte ABI.
                # Wrapper plans (matmul TMA) also reference
                # ``arg{i}_shape{d}`` / ``arg{i}_stride{d}`` names, so we
                # bind those names to their literal values in the wrapper
                # body before constructing the tensor.
                (_, _dtype, rank, sizes_t, strides_t) = entry[:5]
                assert isinstance(rank, int)
                assert isinstance(sizes_t, tuple) and len(sizes_t) == rank
                assert isinstance(strides_t, tuple) and len(strides_t) == rank
                shape_literals = [repr(int(s)) for s in sizes_t]
                stride_literals = [repr(int(s)) for s in strides_t]
                for d, lit in enumerate(shape_literals):
                    body.append(f"    arg{i}_shape{d} = {lit}")
                for d, lit in enumerate(stride_literals):
                    body.append(f"    arg{i}_stride{d} = {lit}")
                shape_tuple = (
                    f"({shape_literals[0]},)"
                    if rank == 1
                    else f"({', '.join(shape_literals)})"
                )
                stride_tuple = (
                    f"({stride_literals[0]},)"
                    if rank == 1
                    else f"({', '.join(stride_literals)})"
                )
                body.append(
                    f"    arg{i} = cute.make_tensor({ptr_name}, layout=cute.make_layout({shape_tuple}, stride={stride_tuple}))"
                )
                call_args.append(f"arg{i}")
                continue
            (_, _dtype, rank) = entry[:3]
            assert isinstance(rank, int)
            shape_names = [f"arg{i}_shape{d}" for d in range(rank)]
            stride_names = [f"arg{i}_stride{d}" for d in range(rank)]
            params.extend(f"{name}: cutlass.Int64" for name in shape_names)
            params.extend(f"{name}: cutlass.Int64" for name in stride_names)
            shape_tuple = (
                f"({shape_names[0]},)" if rank == 1 else f"({', '.join(shape_names)})"
            )
            stride_tuple = (
                f"({stride_names[0]},)" if rank == 1 else f"({', '.join(stride_names)})"
            )
            body.append(
                f"    arg{i} = cute.make_tensor({ptr_name}, layout=cute.make_layout({shape_tuple}, stride={stride_tuple}))"
            )
            call_args.append(f"arg{i}")
            continue

        if kind == "wrapper_tensor":
            (_, name, _dtype, rank, sizes_t, strides_t) = entry[:6]
            assert isinstance(name, str)
            assert isinstance(rank, int)
            assert isinstance(sizes_t, tuple) and len(sizes_t) == rank
            assert isinstance(strides_t, tuple) and len(strides_t) == rank
            ptr_name = f"{name}_ptr"
            params.append(f"{ptr_name}: cute.Pointer")
            shape_literals = [repr(int(s)) for s in sizes_t]
            stride_literals = [repr(int(s)) for s in strides_t]
            shape_tuple = (
                f"({shape_literals[0]},)"
                if rank == 1
                else f"({', '.join(shape_literals)})"
            )
            stride_tuple = (
                f"({stride_literals[0]},)"
                if rank == 1
                else f"({', '.join(stride_literals)})"
            )
            body.append(
                f"    {name} = cute.make_tensor({ptr_name}, layout=cute.make_layout({shape_tuple}, stride={stride_tuple}))"
            )
            call_args.append(name)
            continue

        if kind == "wrapper_tensor_runtime_leading_extent":
            (_, name, _dtype, rank, tail_sizes, strides) = entry[:6]
            assert isinstance(name, str)
            assert isinstance(rank, int)
            assert isinstance(tail_sizes, tuple) and len(tail_sizes) == rank - 1
            assert isinstance(strides, tuple) and len(strides) == rank
            ptr_name = f"{name}_ptr"
            leading_extent_name = f"{name}_shape0"
            params.extend(
                (
                    f"{ptr_name}: cute.Pointer",
                    f"{leading_extent_name}: cutlass.Int64",
                )
            )
            shape_values = [
                leading_extent_name,
                *(repr(int(size)) for size in tail_sizes),
            ]
            stride_values = [repr(int(stride)) for stride in strides]
            shape_tuple = (
                f"({shape_values[0]},)" if rank == 1 else f"({', '.join(shape_values)})"
            )
            stride_tuple = (
                f"({stride_values[0]},)"
                if rank == 1
                else f"({', '.join(stride_values)})"
            )
            body.append(
                f"    {name} = cute.make_tensor({ptr_name}, layout=cute.make_layout({shape_tuple}, stride={stride_tuple}))"
            )
            call_args.append(name)
            continue

        if kind == "wrapper_host_scalar":
            (_, name, scalar_kind) = entry
            assert isinstance(name, str)
            assert isinstance(scalar_kind, str)
            params.append(f"{name}: {_cute_scalar_annotation(scalar_kind)}")
            continue

        if kind == "scalar_constexpr":
            (_, scalar_kind, _scalar_key_value, scalar_value) = entry
            assert isinstance(scalar_kind, str)
            if type(scalar_value) is float and not math.isfinite(scalar_value):
                # ``repr`` spells an infinity and a NaN as names ("inf",
                # "nan") that the wrapper does not define, and no literal
                # has a NaN's sign and payload: the wrapper reads the value
                # itself.  (The schema's cache value keeps the wrappers of
                # two such values apart.)
                literal = f"_helion_cute_constexpr{i}"
                constants[literal] = scalar_value
            else:
                literal = repr(scalar_value)
            body.append(f"    arg{i} = {literal}")
            call_args.append(f"arg{i}")
            continue

        assert kind == "scalar"
        (_, scalar_kind) = entry
        assert isinstance(scalar_kind, str)
        scalar_name = f"arg{i}"
        params.append(f"{scalar_name}: {_cute_scalar_annotation(scalar_kind)}")
        call_args.append(scalar_name)

    params.extend(
        (
            "grid_x: cutlass.Int32",
            "grid_y: cutlass.Int32",
            "grid_z: cutlass.Int32",
            "stream: CUstream",
        )
    )
    wrapper_plans = [
        cast("dict[str, object]", plan)
        for plan in getattr(cast("Any", cute_kernel), "_helion_cute_wrapper_plans", [])
    ]
    wrapped = [plan.get("wrapped_grouped_descriptors") for plan in wrapper_plans]
    if any(identity is not None for identity in wrapped) and (
        len(wrapper_plans) != 2
        or [plan.get("kind") for plan in wrapper_plans]
        not in (
            ["tcgen05_grouped_rna", "tcgen05_d_tma"],
            ["tcgen05_grouped_tma_rn", "tcgen05_d_tma"],
        )
        or wrapped[0] is None
        or wrapped[0] != wrapped[1]
    ):
        raise exc.BackendUnsupported(
            "cute", "wrapped input and output descriptors require one shared proof"
        )
    if any(
        plan.get("kind") == "tcgen05_grouped_tma_rn" for plan in wrapper_plans
    ) and block != (32, 8, 1):
        raise exc.BackendUnsupported(
            "cute", "TF32 TMA RN requires its proved 256-thread block"
        )
    for plan in wrapper_plans:
        _append_cute_wrapper_plan(
            body,
            call_args,
            plan,
            num_sm=num_sm,
            schema_key=schema_key,
            device=device,
            kernel_plans=wrapper_plans,
        )
    gathered_plans = [
        plan for plan in wrapper_plans if plan.get("kind") == "gathered_mma_tma"
    ]
    if gathered_plans:
        if (
            len(wrapper_plans) != 1
            or tuple(cast("Sequence[int]", gathered_plans[0]["source_block"])) != block
        ):
            raise exc.BackendUnsupported(
                "cute", "gathered MMA requires its proved source launch"
            )
        block = (288, 1, 1)
    sm100_recurrence_plans = [
        plan for plan in wrapper_plans if plan.get("kind") == "chunk_recurrence_sm100"
    ]
    warp_dv4_recurrence_plans = [
        plan
        for plan in wrapper_plans
        if plan.get("kind") == "chunk_recurrence_warp_dv4"
    ]
    block_scaled_plans = [
        plan
        for plan in wrapper_plans
        if plan.get("kind") in ("block_scaled_mma", "block_scaled_warp_mma_sm120")
    ]
    gdn_recurrence_plans = [
        plan for plan in wrapper_plans if plan.get("kind") == "gdn_recurrence_sm100"
    ]
    if block_scaled_plans and (len(wrapper_plans) != 1 or block != (192, 1, 1)):
        raise exc.BackendUnsupported(
            "cute", "native block scaling must own the complete device root"
        )
    if len(gdn_recurrence_plans) > 1:
        raise exc.BackendUnsupported("cute", "multiple gdn recurrence plans")
    if gdn_recurrence_plans and len(wrapper_plans) != 1:
        raise exc.BackendUnsupported(
            "cute", "gdn recurrence must own the complete device root"
        )
    if len(sm100_recurrence_plans) > 1:
        raise exc.BackendUnsupported("cute", "multiple SM100 recurrence plans")
    if len(warp_dv4_recurrence_plans) > 1:
        raise exc.BackendUnsupported("cute", "multiple SM100 warp-DV4 plans")
    if (sm100_recurrence_plans or warp_dv4_recurrence_plans) and len(
        wrapper_plans
    ) != 1:
        raise exc.BackendUnsupported(
            "cute", "SM100 recurrence must own the complete device root"
        )
    launch_suffix = f", block={block!r}"
    # Every CTA must be able to reach a spinning grid barrier. Only the
    # driver can admit the complete grid under concurrent stream workloads.
    if _cute_cooperative(cute_kernel):
        launch_suffix += ", cooperative=True"

    cluster_shape = _cute_cluster_shape(cute_kernel, wrapper_plans)
    if cluster_shape is not None:
        launch_suffix += f", cluster={list(cluster_shape)!r}"
    fallback_cluster_shape = getattr(
        cast("Any", cute_kernel), "_helion_cute_fallback_cluster_shape", None
    )
    if fallback_cluster_shape is not None:
        # A preferred cluster with a fallback (cudaLaunchAttributePreferredClusterDimension):
        # the GPU forms the preferred cluster where it fits and the fallback one
        # elsewhere; the kernel holds one body per shape, whose shared memory
        # the two branches share:
        #     .launch(grid=..., cluster=[2, 2, 1], fallback_cluster=[2, 1, 1], smem_merge_branch_allocs=True)
        assert cluster_shape is not None
        launch_suffix += (
            f", fallback_cluster={list(fallback_cluster_shape)!r}"
            ", smem_merge_branch_allocs=True"
        )
    preferred_smem_carveout = _cute_preferred_smem_carveout(cute_kernel, wrapper_plans)
    if preferred_smem_carveout is not None:
        launch_suffix += f", preferred_smem_carveout={preferred_smem_carveout}"
    # G2-H (cute_plan.md, see plan: G2-H CLC): CLC kernels need PDL
    # enabled at the host launch so ``nvvm.clusterlaunchcontrol_try_cancel``
    # returns valid responses. ``use_pdl`` is set on the per-matmul
    # wrapper plan in ``cute_mma._codegen_cute_mma`` when
    # ``Tcgen05PersistenceModel.CLC_PERSISTENT`` is active. Reading
    # from the plan rather than a kernel-level side-channel attribute
    # mirrors how ``cluster_m``/``cluster_n`` flow through this layer.
    if any(plan.get("use_pdl") for plan in wrapper_plans) or _cute_use_pdl(cute_kernel):
        launch_suffix += ", use_pdl=True"
    # An emitter's count, else one CTA per SM for the fa4 flash topology, whose
    # setmaxnreg reallocation ptxas honors only then (``min_blocks_per_mp``).
    min_blocks = _cute_min_blocks_per_mp(cute_kernel, wrapper_plans)
    if min_blocks is not None:
        launch_suffix += f", min_blocks_per_mp={min_blocks}"
    # A whole-root plan (block-scaled GEMM, the recurrence schedules) replaces
    # the generic launch with its host entry call; the checks above leave at
    # most one such plan.
    whole_root = [
        (plan, emitter)
        for plan in wrapper_plans
        if (emitter := HOST_WRAPPER_EMITTERS[cast("str", plan["kind"])]).host_call
        is not None
    ]
    if whole_root:
        plan, emitter = whole_root[0]
        assert emitter.host_call is not None
        emitter.host_call(body, plan)
    else:
        body.extend(
            (
                f"    _helion_cute_kernel_tag = {kernel_tag!r}",
                "    _kernel("
                + ", ".join(call_args)
                + f").launch(grid=(grid_x, grid_y, grid_z){launch_suffix}, stream=stream)",
            )
        )

    source = "\n".join(
        [
            "@cute.jit",
            f"def {func_name}({', '.join(params)}) -> None:",
            *body,
        ]
    )

    namespace: dict[str, Any] = {
        "cutlass": cutlass,
        "cute": cute,
        "CUstream": cuda_driver.CUstream,
        "_kernel": cute_kernel,
        **constants,
    }
    for plan in wrapper_plans:
        emitter = HOST_WRAPPER_EMITTERS[cast("str", plan["kind"])]
        if emitter.namespace is not None:
            namespace.update(emitter.namespace(plan))
    # (the DSL reads the source back by this name, and one of another device can
    # differ in the grid that it caps to)
    symbol_key = hashlib.sha256(repr((source, schema_key)).encode()).hexdigest()
    filename = f"<helion_cute_launcher:{kernel_tag}:{symbol_key}>"
    linecache.cache[filename] = (
        len(source),
        None,
        [line + "\n" for line in source.splitlines()],
        filename,
    )
    try:
        exec(compile(source, filename, "exec"), namespace)
    except BaseException:
        linecache.cache.pop(filename, None)
        raise
    jit_func = namespace[func_name]
    # The SDK's default mangler includes runtime values such as "1e+16",
    # which are not valid in its unquoted TVM FFI symbols. Generic Pointer
    # annotations omit dtype and alignment, so include the full schema along
    # with the source's kernel identity and launch geometry.
    jit_func.set_name_prefix(
        f"_helion_cute_launch_{symbol_key}", keep_mangled_name=False
    )
    return jit_func


_CUTE_NUM_SM_CACHE: dict[tuple[str, int | None], int] = {}


def _cute_device_from_arch_args(
    arch_args: tuple[object, ...] | None,
) -> torch.device | None:
    """The CUDA device of the launch's first tensor argument (``None`` off GPU)."""
    if arch_args is None:
        return None
    for arg in arch_args:
        if isinstance(arg, torch.Tensor) and arg.device.type == "cuda":
            return arg.device
    return None


def _cute_other_device(args: tuple[object, ...]) -> torch.device | None:
    """The GPU that a launch has to run on where the current one holds none of its
    tensors: that of the first tensor."""
    devices = [arg.device for arg in args if isinstance(arg, torch.Tensor)]
    devices = [device for device in devices if device.type == "cuda"]
    if not devices:
        return None
    current = torch.cuda.current_device()
    return None if any(device.index == current for device in devices) else devices[0]


def _cute_num_sm_from_arch_args(arch_args: tuple[object, ...] | None) -> int | None:
    device = _cute_device_from_arch_args(arch_args)
    if device is None:
        return None
    cache_key = (device.type, device.index)
    cached = _CUTE_NUM_SM_CACHE.get(cache_key)
    if cached is None:
        cached = get_num_sm(device)
        _CUTE_NUM_SM_CACHE[cache_key] = cached
    return cached


def _cute_nan_schema_cache_key(
    schema_key: tuple[tuple[object, ...], ...],
) -> tuple[tuple[object, ...], ...] | None:
    """The form of a schema with a NaN Constexpr scalar under which its
    compiled wrapper is kept; None for every other schema, which is its own
    key.

    A NaN is equal to no NaN, so a key that holds one is found again only
    with the same float object: a launch with an equal NaN that is another
    object would compile the wrapper once more.  The form holds each
    Constexpr scalar by its cache value (a NaN's bits), without the value."""
    if not any(
        entry[0] == "scalar_constexpr" and entry[3] != entry[3] for entry in schema_key
    ):
        return None
    return tuple(
        entry[:3] if entry[0] == "scalar_constexpr" else entry for entry in schema_key
    )


def _cute_compiled_launcher_discriminator(
    schema_key: tuple[tuple[object, ...], ...],
    block: tuple[int, int, int],
    compile_options: str | None,
    arch_args: tuple[object, ...] | None,
    cluster_shape: object = None,
) -> tuple[tuple[object, ...], str, int | None]:
    merged_compile_options = _merge_default_compile_options(compile_options)
    num_sm = _cute_num_sm_from_arch_args(arch_args)
    resident_clusters = _cute_resident_clusters(
        cluster_shape, _cute_device_from_arch_args(arch_args)
    )
    return (
        (
            schema_key,
            block,
            merged_compile_options,
            num_sm,
            *(() if resident_clusters is None else (resident_clusters,)),
        ),
        merged_compile_options,
        num_sm,
    )


def _get_compiled_cute_launcher(
    cute_kernel: object,
    schema_key: tuple[tuple[object, ...], ...],
    block: tuple[int, int, int],
    compile_options: str | None = None,
    arch_args: tuple[object, ...] | None = None,
) -> object:
    cluster_shape = getattr(
        cast("Any", cute_kernel), "_helion_cute_cluster_shape", None
    )
    # Always ensure ``--enable-tvm-ffi`` is present on the generic launcher
    # path: the generated wrapper signature (``cute.Pointer`` + scalars) is
    # TVM-FFI compatible and the FFI bridge bypasses CUTLASS-DSL's per-arg
    # cast/pointer work in ``generate_execution_args``. We merge rather
    # than replace because other flags (e.g. ``--generate-line-info`` when
    # ``tcgen05_cubin_lineinfo`` is True) can already be in
    # ``compile_options``.  The division option is merged the same way
    # (``merge_default_compile_options``): ``div.full.f32`` unless the
    # kernel's launch chose the IEEE division.
    cache_key, compile_options, num_sm = _cute_compiled_launcher_discriminator(
        schema_key,
        block,
        compile_options,
        arch_args,
        cluster_shape,
    )
    cache = kernel_cache(cute_kernel, "_helion_cute_compiled_launchers")
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    # Only a lookup that misses pays for this: the launch tiers compare the
    # key above at every launch (``_cute_last_launch_cache_entry``).
    nan_schema_key = _cute_nan_schema_cache_key(schema_key)
    if nan_schema_key is not None:
        cache_key = (nan_schema_key, *cache_key[1:])
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    check_residency = getattr(
        cast("Any", cute_kernel), "_helion_cute_check_residency", False
    )
    if check_residency and (
        not _cute_cooperative(cute_kernel)
        or getattr(cast("Any", cute_kernel), "_helion_cute_wrapper_plans", ())
        or cluster_shape
        or _cute_use_pdl(cute_kernel)
    ):
        raise exc.InvalidConfig(
            "The cooperative residency check needs a single nonclustered "
            "cooperative kernel with the generic CUDA launcher"
        )

    expected_grid_x = None
    if check_residency:
        from .cooperative_residency import stride_from_schema

        expected_grid_x = stride_from_schema(
            schema_key,
            getattr(cast("Any", cute_kernel), "_helion_cute_grid_stride", None),
        )

    if arch_args is not None:
        _ensure_cute_dsl_arch_env(arch_args)
    wrapper_plans = tuple(
        repr(plan)
        for plan in getattr(cast("Any", cute_kernel), "_helion_cute_wrapper_plans", ())
    )
    device = _cute_device_from_arch_args(arch_args)
    jit_func = _create_cute_wrapper(
        cute_kernel,
        schema_key,
        block,
        num_sm=num_sm,
        device=device,
    )
    disk_cache_key = _cute_disk_cache_key(
        cute_kernel,
        schema_key,
        block,
        wrapper_plans,
        cluster_shape,
        compile_options,
        num_sm,
        resident_clusters=_cute_resident_clusters(cluster_shape, device),
        wrapper_globals=function_globals(jit_func),
    )
    launcher = _CompiledCuteLauncher(
        jit_func,
        compile_options,
        cache_key=disk_cache_key,
        sass_checks=tuple(
            getattr(cast("Any", cute_kernel), "_helion_cute_sass_checks", ())
        ),
        kernel_name=getattr(cast("Any", cute_kernel), "__name__", "cute_kernel"),
        expected_grid_x=expected_grid_x,
    )
    # Threads that make the first call of the kernel together share the launcher
    # that one of them made, and so its one compile.
    return cache.setdefault(cache_key, launcher)


_CUTE_LAUNCHER_IMPORTS: tuple[object, ...] | None = None


def _get_cute_launcher_imports() -> tuple[object, ...]:
    global _CUTE_LAUNCHER_IMPORTS
    cached = _CUTE_LAUNCHER_IMPORTS
    if cached is not None:
        return cached
    _patch_cutlass_jit_shutdown_unload()
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    import cutlass.torch as cutlass_torch

    cached = (cute.AddressSpace.gmem, make_ptr, cutlass_torch.current_stream)
    _CUTE_LAUNCHER_IMPORTS = cached
    return cached


def _cute_current_stream() -> object:
    """Sample the *current* CUDA stream for a cute kernel launch.

    Must be called fresh on every launch and never cached: under CUDA graph
    capture ``torch.cuda.current_stream()`` is redirected to a dedicated capture
    stream, so a stream baked into the cached launch args (during eager warmup)
    would make the kernel launch on the wrong, non-capturing stream — the graph
    then records no work and replays as a no-op (empty-graph capture). Sampling
    here keeps the launch on whatever stream is current at call time.
    """
    side = side_launch_stream()
    if side is not None:
        # A detached launch of a captured graph goes to its side stream
        # (``capture_pdl_launch.PendingCaptureLaunch.enqueuing``).
        cuda_driver = importlib.import_module("cuda.bindings.driver")
        return cuda_driver.CUstream(side)
    _gmem, _make_ptr, current_stream_obj = _get_cute_launcher_imports()
    return cast("Any", current_stream_obj)()


# ``standalone_launcher._standalone_ensure_cuda_context``, imported on the first
# launch after torch initializes CUDA: that module loads cutlass and
# ``cuda.bindings``, which a CPU-only process may not have.
_STANDALONE_ENSURE_CUDA_CONTEXT: Callable[[], int] | None = None
# That module's one-call probe of the current context and the cell it writes
# the context to (``_standalone_load_context_probe``), taken with the check: a
# launch on a thread with a current context, nearly every launch, asks the
# driver here and returns.
_STANDALONE_CONTEXT_PROBE: Callable[[int], int] | None = None
_STANDALONE_CONTEXT_PROBE_CELL: Any = None


def _ensure_cuda_context() -> int | None:
    """Make the current device's primary CUDA context current on this thread,
    before every launch (the fast relaunch included).

    Without a current context the compiled host code of a launch that sets
    function attributes (``cudaFuncSetAttribute``, ``cuKernelGetAttribute``)
    aborts the process (the CuTe DSL runtime's ``cuda_dialect_assert_success``:
    "invalid device context"), and a thread can lack one at any launch.  A new
    thread starts without one until a runtime-API call initializes it there,
    PyTorch's autograd device threads among them (c10 skips ``cudaSetDevice``
    for the device a thread already defaults to), and other code can clear
    the context, or pop one it pushed on a thread that had none, after one was
    made current.  The check is the exported launcher's
    (``standalone_launcher._standalone_ensure_cuda_context``, which keeps
    that module Helion-free), imported and run once torch has initialized
    CUDA; its probe, one ``cuCtxGetCurrent`` call through ctypes, answers
    here when a context is current.
    Returns the context that is current, or None before that.
    """
    global \
        _STANDALONE_ENSURE_CUDA_CONTEXT, \
        _STANDALONE_CONTEXT_PROBE, \
        _STANDALONE_CONTEXT_PROBE_CELL
    probe = _STANDALONE_CONTEXT_PROBE
    if probe is not None:
        cell = _STANDALONE_CONTEXT_PROBE_CELL
        if not probe(cell.address):
            handle = cell.pointer.value
            if handle:
                return handle
    check = _STANDALONE_ENSURE_CUDA_CONTEXT
    if check is None:
        if not torch.cuda.is_initialized():
            # No CUDA work in this process yet (a stub launch in a CPU-only
            # test): nothing to make current, and libcuda may not even be
            # installed.
            return None
        from . import standalone_launcher

        check = standalone_launcher._standalone_ensure_cuda_context
        # (the cell first: a thread that sees the probe has its argument)
        _STANDALONE_CONTEXT_PROBE_CELL = (
            standalone_launcher._STANDALONE_CONTEXT_PROBE_CELL
        )
        _STANDALONE_CONTEXT_PROBE = standalone_launcher._standalone_context_probe
        _STANDALONE_ENSURE_CUDA_CONTEXT = check
    return check()


@dataclass(frozen=True)
class _CuteLastLaunchCacheEntry:
    arg_guard: _CuteLastLaunchArgGuard
    compiled_discriminator: tuple[object, ...]
    launch: _CuteLaunchArgCacheEntry
    compiled: object


@dataclass(frozen=True)
class _CuteLastGroupedMutationGuard:
    index: int
    tensor_id: int
    mutation_key: tuple[object, ...]

    def matches(self, args: tuple[object, ...]) -> bool:
        if self.index >= len(args) or not isinstance(args[self.index], torch.Tensor):
            return False
        tensor = args[self.index]
        assert isinstance(tensor, torch.Tensor)
        return (
            id(tensor) == self.tensor_id
            and _tcgen05_grouped_tensor_mutation_key(tensor) == self.mutation_key
        )


@dataclass(frozen=True)
class _CuteLastLaunchArgGuard:
    arg_count: int
    grid: tuple[int, int, int]
    bake_tensor_shapes: bool
    arg_guards: tuple[_CuteLastTensorArgGuard | _CuteLastScalarArgGuard, ...]
    grouped_mutation_guards: tuple[_CuteLastGroupedMutationGuard, ...]
    grouped_launch_contexts: tuple[_CuteGroupedLaunchContext, ...]

    def matches(
        self,
        cute_kernel: object,
        args: tuple[object, ...],
        grid: tuple[int, int, int],
    ) -> bool:
        if (
            len(args) != self.arg_count
            or grid != self.grid
            or _cute_bake_tensor_shapes_guard(cute_kernel) != self.bake_tensor_shapes
            or _cute_grouped_launch_contexts(cute_kernel, args)
            != self.grouped_launch_contexts
        ):
            return False
        constexpr_flags = _cute_kernel_param_is_constexpr(cute_kernel)
        for guard in self.arg_guards:
            if isinstance(guard, _CuteLastTensorArgGuard):
                if not guard.matches(args):
                    return False
            elif not guard.matches(args, constexpr_flags):
                return False
        return all(guard.matches(args) for guard in self.grouped_mutation_guards)


def _cute_staged_plan_operands(
    cute_kernel: object,
) -> tuple[tuple[int, bool], ...]:
    """The (argument index, is_output) operands the kernel's plans stage."""
    return cute_launch_descriptor(cute_kernel).staged_operands


def _cute_refuse_negative_views(args: tuple[object, ...]) -> None:
    """Refuse a lazily negated view among the launch's tensors.

    ``Tensor.is_neg()``: ``torch._neg_view``, or the ``.imag`` of a
    conjugated complex view.  The launch passes each tensor's data pointer,
    so a kernel would read, or write, the unnegated storage; the binding and
    launch caches key on dtype, sizes and strides, which do not tell the two
    apart either.
    """
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_neg():
            raise exc.BackendUnsupported(
                "cute",
                f"a negative view (argument {index} of the kernel launch, "
                f"{arg.dtype} of shape {tuple(arg.shape)}): a CuTe "
                "launch passes the tensor's data pointer, which holds the unnegated "
                "values. Pass tensor.resolve_neg() (for a tensor the kernel writes, "
                "copy the result back into the view afterwards)",
            )


def _aligned_copy(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` in a fresh allocation (at least 16-byte aligned) with its
    strides, which the kernel may have been compiled for (a non-dense view's
    row stride, a broadcast's zero strides): a broadcast dimension is copied
    once and expanded again."""
    once = tensor[
        tuple(
            slice(0, 1) if stride == 0 and size > 1 else slice(None)
            for size, stride in zip(tensor.size(), tensor.stride(), strict=True)
        )
    ]
    copy = torch.empty_strided(
        once.size(), once.stride(), dtype=tensor.dtype, device=tensor.device
    )
    copy.copy_(once)
    return copy.expand(tensor.size())


def _copy_strided_reads(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy only elements in a read-only view, never a gap or racing spans."""
    if src.numel() == 0:
        return
    # Collapse each densely covered inner interval before considering a
    # split. Overlapping 16-byte windows at pitch 8 are one run of bytes,
    # even if the outer rows are widely separated. An as_strided view uses
    # the original storage offset and cannot cross an uncovered byte.
    span, tail = read_prefix(zip(src.stride(), src.shape, strict=True))
    shape = (span, *(size for step, size in tail))
    strides = (1, *(step for step, size in tail))
    src = src.as_strided(shape, strides)
    dst = dst.as_strided(shape, strides)
    split = None
    smallest = None
    for axis, (step, size) in enumerate(tail, 1):
        candidate = (size, axis)
        if smallest is None or candidate < smallest:
            smallest = candidate
        # A late axis may intersect the bounding interval of a much shorter
        # earlier axis. Split the shorter contributor in that case.
        if step < span and (split is None or smallest < split):
            split = smallest
        span += (size - 1) * step
    if split is None:
        dst.copy_(src)
    else:
        # Interlaced gapped views can have overlapping *bounds* even when
        # their elements are disjoint. Copy the actual subviews on the same
        # stream; any reused byte receives its identical source value.
        size, axis = split
        for i in range(size):
            _copy_strided_reads(dst.select(axis, i), src.select(axis, i))


def _aligned_strided_reads(tensor: torch.Tensor) -> torch.Tensor:
    """Preserve physical pitches even through an under-aligned input view."""
    copy = torch.empty_strided(
        tensor.size(), tensor.stride(), dtype=tensor.dtype, device=tensor.device
    )
    _copy_strided_reads(copy, tensor)
    return copy


def _cute_stage_under_aligned_operands(
    cute_kernel: object, args: tuple[object, ...]
) -> tuple[tuple[object, ...], list[tuple[torch.Tensor, torch.Tensor]]] | None:
    """Replace under-aligned staged operands by aligned copies.

    Returns the launch arguments with each such operand replaced by
    ``_aligned_copy`` (``_aligned_strided_reads`` for a physically indexed
    read) and the (destination, copy) pairs to write back after the launch,
    or None when every operand is aligned.
    """
    staged: list[object] | None = None
    copy_backs: list[tuple[torch.Tensor, torch.Tensor]] = []
    descriptor = cute_launch_descriptor(cute_kernel)
    for index, is_output in descriptor.staged_operands:
        tensor = args[index]
        alignment = (
            _CUTE_STAGED_OPERAND_ALIGNMENT
            if is_output
            else descriptor.staged_input_alignment
        )
        if not isinstance(tensor, torch.Tensor) or tensor.data_ptr() % alignment == 0:
            continue
        if index in descriptor.launch_written_inputs:
            raise exc.BackendUnsupported(
                "cute",
                "a companion pipeline writes the row operand in the launch that "
                f"reads it: the operand must be {alignment}-byte aligned",
            )
        if staged is None:
            # A new aligned allocation must never hide a forbidden alias
            # between any original read and the caller's writable result.
            guard = _mma_dag_alias_guard(cute_kernel, args)
            if guard is not None:
                guard.check(args)
            staged = list(args)
        if index in descriptor.staged_strided_reads and not is_output:
            copy = _aligned_strided_reads(tensor)
        else:
            copy = _aligned_copy(tensor)
        staged[index] = copy
        if is_output:
            copy_backs.append((tensor, copy))
    if staged is None:
        return None
    return tuple(staged), copy_backs


def _validate_tcgen05_grouped_tensor_devices(
    layout: torch.Tensor,
    args: tuple[object, ...],
) -> None:
    mismatched_indices = [
        index
        for index, arg in enumerate(args)
        if isinstance(arg, torch.Tensor) and arg.device != layout.device
    ]
    if mismatched_indices:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped scheduler requires every tensor argument to be on "
            f"{layout.device}; mismatched argument indices: {mismatched_indices}",
        )


def _tcgen05_grouped_static_plans(cute_kernel: object) -> list[dict[str, object]]:
    return list(cute_launch_descriptor(cute_kernel).grouped_static_plans)


def _cute_stream_workspace_plan_present(cute_kernel: object) -> bool:
    """Whether the launch arguments hold the pointer of an exchange workspace
    that is kept per (stream, capture): the split-K workspace
    (``_tcgen05_split_k_workspace``), the read-only side-K stats cache
    workspace (``_tcgen05_side_k_stats_workspace``), or the MMA DAG fix-up
    workspace (``_mma_dag_fixup_workspace``)."""
    descriptor = cute_launch_descriptor(cute_kernel)
    return (
        descriptor.split_k_plan is not None
        or descriptor.merged_sync_plan is not None
        or descriptor.side_k_stats_plan is not None
        or descriptor.fixup_plan is not None
    )


def _tcgen05_grouped_device_split_sizes(plan: dict[str, object]) -> bool:
    return bool(plan.get("device_split_sizes"))


def _tcgen05_grouped_device_layout_kind(
    plan: dict[str, object],
) -> str:
    kind = plan.get("device_layout_kind", "split_sizes")
    if kind not in ("split_sizes", "offsets"):
        raise exc.BackendUnsupported(
            "cute",
            f"unknown tcgen05 grouped device layout kind: {kind!r}",
        )
    assert isinstance(kind, str)
    return kind


def _tcgen05_grouped_host_metadata_plans(
    cute_kernel: object,
) -> list[dict[str, object]]:
    return [
        plan
        for plan in _tcgen05_grouped_static_plans(cute_kernel)
        if not _tcgen05_grouped_device_split_sizes(plan)
    ]


def _cute_grouped_static_metadata_matches(
    grouped_static_metadata: tuple[_Tcgen05GroupedStaticMetadataCacheEntry, ...],
    cute_kernel: object,
    args: tuple[object, ...],
) -> bool:
    plans = _tcgen05_grouped_host_metadata_plans(cute_kernel)
    if len(grouped_static_metadata) != len(plans):
        return False
    for plan, entry in zip(plans, grouped_static_metadata, strict=True):
        layout = _tcgen05_grouped_static_layout_arg(plan, args)
        n_sizes_arg = _tcgen05_grouped_static_size_arg(plan, args, "n_sizes")
        k_sizes_arg = _tcgen05_grouped_static_size_arg(plan, args, "k_sizes")
        if not entry.matches(layout, n_sizes_arg, k_sizes_arg):
            return False
        expected_has_m_tail = plan.get("grouped_static_has_m_tail")
        if isinstance(expected_has_m_tail, bool) and (
            entry.has_m_tail != expected_has_m_tail
        ):
            return False
        expected_has_n_tail = plan.get("grouped_static_has_n_tail")
        if isinstance(expected_has_n_tail, bool) and (
            entry.has_n_tail != expected_has_n_tail
        ):
            return False
    return True


def _tcgen05_split_k_workspace(
    cute_kernel: object,
    *,
    device: torch.device,
    tiles: int,
    splits: int,
    tile_elems: int,
    persistent: bool = False,
) -> torch.Tensor:
    """The exchange workspace of a ``tcgen05_split_k`` GEMM: per output tile
    (per CTA slot of a pair, for a persistent split: ``tiles`` counts both)
    the ``splits`` fp32 partial slabs of ``tile_elems`` elements, then one
    32-bit arrival counter per tile. The counters are zeroed once (the slabs
    are written before they are read) and the workspace is kept per
    (device, geometry, stream, capture): the flat split's counters only ever
    grow (a launch's CTAs derive their base from their ticket's period), so
    no launch resets them, and the cached pointer stays valid for a captured
    graph.  A persistent split's reducer resets its tile's counter
    instead (any split count), so the two kinds keep separate caches: a
    flat launch would leave the persistent counters at a multiple of the
    split rather than at zero.  A captured graph of either kind adopts a
    spare zeroed outside the capture where one waits
    (``exchange_workspace``)."""
    partial_bytes = tiles * splits * tile_elems * 4
    counter_bytes = -(-tiles * 4 // 256) * 256
    stream_handle, capture_id = _cuda_stream_capture_context(device)
    return _cached_exchange_workspace(
        cute_kernel,
        "_helion_tcgen05_persistent_split_k_workspace_cache"
        if persistent
        else "_helion_tcgen05_split_k_workspace_cache",
        (
            device.type,
            device.index,
            tiles,
            splits,
            tile_elems,
            stream_handle,
            capture_id,
        ),
        device=device,
        nbytes=partial_bytes + counter_bytes,
        zero_from=partial_bytes,
        limit=_TCGEN05_SPLIT_K_WORKSPACE_CACHE_LIMIT,
    )


def _tcgen05_merged_sync_workspace(
    cute_kernel: object,
    *,
    device: torch.device,
    num_slots: int,
) -> torch.Tensor:
    """Self-resetting int32 completion/reset counter workspace of a merged
    barrier-phase tcgen05 launch: zeroed once per ``(device, num_slots, stream,
    capture)`` and reset back to zero by the last consumer tile of every launch
    so captured CUDA graphs reuse the pointer with no per-launch memset."""
    nbytes = max(256, -(-num_slots * 4 // 256) * 256)
    stream_handle, capture_id = _cuda_stream_capture_context(device)
    return _cached_exchange_workspace(
        cute_kernel,
        "_helion_tcgen05_merged_sync_workspace_cache",
        (device.type, device.index, num_slots, stream_handle, capture_id),
        device=device,
        nbytes=nbytes,
        zero_from=0,
        limit=_TCGEN05_SPLIT_K_WORKSPACE_CACHE_LIMIT,
    )


def _tcgen05_side_k_stats_workspace(
    cute_kernel: object,
    *,
    device: torch.device,
    slots: int,
    rows_per_slot: int,
    n_posts: int,
    flags_byte_off: int | None = None,
) -> torch.Tensor:
    """Workspace for caching read-only side-K reduction post-stats across N
    tiles of each CTA M-row slot: ``slots * n_posts * rows_per_slot`` fp32
    stats (256-byte aligned at ``flags_byte_off``), followed by two u32 words
    per slot (``ready``, ``done_count``) zeroed once at allocation and
    self-reset by the last N-tile of each slot so CUDA graph replays require
    no memset."""
    min_stats_bytes = -(-(slots * rows_per_slot * n_posts * 4) // 256) * 256
    stats_bytes = min_stats_bytes if flags_byte_off is None else flags_byte_off
    if stats_bytes < min_stats_bytes or stats_bytes % 256 != 0:
        raise exc.BackendUnsupported(
            "cute", "invalid tcgen05 side-K stats flags_byte_off"
        )
    flag_bytes = -(-(slots * 2 * 4) // 256) * 256
    stream_handle, capture_id = _cuda_stream_capture_context(device)
    return _cached_exchange_workspace(
        cute_kernel,
        "_helion_tcgen05_side_k_stats_workspace_cache",
        (
            device.type,
            device.index,
            slots,
            rows_per_slot,
            n_posts,
            stats_bytes,
            stream_handle,
            capture_id,
        ),
        device=device,
        nbytes=stats_bytes + flag_bytes,
        zero_from=stats_bytes,
        limit=_TCGEN05_SPLIT_K_WORKSPACE_CACHE_LIMIT,
    )


def _mma_dag_fixup_workspace(
    cute_kernel: object,
    *,
    device: torch.device,
    row_tiles: int,
    tiles: int,
    rounds: int,
    slabs: int,
    rows: int,
    counters: int = 1,
) -> torch.Tensor:
    """The exchange workspace of a ``cute_mma_dag`` fixup split: per slab
    and row tile ``tiles x rows`` fp32 words of partials (a tagged record
    takes two slabs), then ``counters`` u32 counters per row tile (its
    tickets).  Zeroed once and kept per (device, geometry, stream,
    capture): the counters only ever grow (a launch's CTAs derive its
    generation from their tickets), so no launch resets them, and the
    cached pointer stays valid for a captured graph."""
    partial_bytes = slabs * tiles * row_tiles * rows * 4
    counter_bytes = -(-row_tiles * 4 * counters // 256) * 256
    stream_handle, capture_id = _cuda_stream_capture_context(device)
    return _cached_exchange_workspace(
        cute_kernel,
        "_helion_mma_dag_fixup_workspace_cache",
        (
            device.type,
            device.index,
            row_tiles,
            tiles,
            rounds,
            slabs,
            rows,
            counters,
            stream_handle,
            capture_id,
        ),
        device=device,
        nbytes=partial_bytes + counter_bytes,
        zero_from=0,
        limit=_MMA_DAG_FIXUP_WORKSPACE_CACHE_LIMIT,
    )


def _mma_dag_fixup_resident_ctas(cute_kernel: object, plan: dict[str, object]) -> int:
    """The CTAs that have to be on SMs together for the exchange round of
    the fixup ``plan``: the N tiles of a row tile wait for each other, and
    under the pair split each of them comes with the rest of its cluster."""
    tiles = int(cast("int", plan["tiles"]))
    cluster = _cute_cluster_shape(
        cute_kernel, cute_launch_descriptor(cute_kernel).plans
    )
    if cluster is None:
        return tiles
    return tiles * cluster[0] * cluster[1] * cluster[2]


def _tcgen05_grouped_dynamic_tensormap_workspace(
    cute_kernel: object,
    *,
    device: torch.device,
    tensormap_count: int,
    num_sm_multiplier: int = 1,
    min_workspace_rows: int | None = None,
) -> torch.Tensor:
    num_sm = get_num_sm(device)
    workspace_rows = grouped_static_active_clusters(
        num_sm=num_sm,
        cluster_m=1,
        reserved_sms=0,
        num_sm_multiplier=num_sm_multiplier,
    )
    if min_workspace_rows is not None and min_workspace_rows > workspace_rows:
        workspace_rows = min_workspace_rows
    stream_handle, capture_id = _cuda_stream_capture_context(device)
    cache_key = (
        device.type,
        device.index,
        workspace_rows,
        tensormap_count,
        stream_handle,
        capture_id,
    )
    # A captured graph embeds this raw pointer and can outlive the launch LRU.
    # cute_cuda_graph ties tracked entries to graph lifetime; raw captures stay
    # conservatively retained by this cache because their graph is unobservable.
    return kept_for_launch(
        cute_kernel,
        "_helion_tcgen05_dynamic_tensormap_workspace_cache",
        cache_key,
        lambda: torch.empty(
            (workspace_rows, tensormap_count, 128 // 8),
            dtype=torch.int64,
            device=device,
        ),
        _TCGEN05_DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT,
    )


def _tcgen05_grouped_static_layout_arg(
    plan: dict[str, object],
    args: tuple[object, ...],
) -> torch.Tensor:
    layout_idx = _plan_int_value(plan, "layout_idx")
    if layout_idx >= len(args) or not isinstance(args[layout_idx], torch.Tensor):
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped scheduler layout argument is not a tensor"
        )
    layout = args[layout_idx]
    assert isinstance(layout, torch.Tensor)
    if layout.device.type != "cuda":
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped scheduler layout must be a CUDA tensor"
        )
    worklist_metadata = bool(plan.get("worklist_metadata"))
    if _tcgen05_grouped_device_split_sizes(plan):
        if layout.ndim != 1:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped compact device layout must be rank 1",
            )
    elif worklist_metadata:
        if layout.ndim != 2 or layout.size(1) != 4:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped worklist scheduler metadata must have shape [W, 4]",
            )
    elif layout.ndim != 1:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped scheduler layout must be rank 1"
        )
    if layout.dtype not in (torch.int32, torch.int64):
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped scheduler layout must be int32 or int64"
        )
    return layout


def _tcgen05_grouped_device_source_m_tile_supported(plan: dict[str, object]) -> bool:
    """Admit compact ONE profiles and retain the proved source64 contract."""
    source_m_tile = plan.get("source_m_tile")
    if plan.get("orientation", "mn") == "mn":
        dual_b = plan.get("rhs2_idx") is not None
        return (
            plan.get("kind") == "tcgen05_grouped_static_persistent"
            and plan.get("scheduler_mode") == "device_group_search"
            and source_m_tile in (64, 128, 256)
            and plan.get("bm") == source_m_tile
            and (
                (
                    plan.get("bn") in (64, 128)
                    and (
                        (
                            plan.get("cluster_m") == 2
                            and source_m_tile == 256
                            and plan.get("cluster_n") in (1, 2)
                        )
                        or (
                            plan.get("cluster_m") == 1
                            and source_m_tile in (64, 128)
                            and plan.get("cluster_n") == 1
                        )
                    )
                )
                if dual_b
                else (
                    (
                        plan.get("bn") in (128, 192, 224, 256, 512)
                        and (plan.get("bn") != 512 or source_m_tile == 256)
                        and plan.get("cluster_m") == 2
                        and source_m_tile in (128, 256)
                        and plan.get("cluster_n") in (1, 2)
                    )
                    or (
                        plan.get("bn") in (128, 256)
                        and plan.get("cluster_m") == 1
                        and source_m_tile in (64, 128)
                        and plan.get("cluster_n") == 1
                    )
                )
            )
            and plan.get("device_split_sizes") is True
            and plan.get("device_layout_kind") in ("offsets", "split_sizes")
        )
    if (
        type(source_m_tile) is int
        and source_m_tile == TCGEN05_GROUPED_WORKLIST_MEDIUM_SOURCE_M_TILE
    ):
        cluster_m = plan.get("cluster_m")
        return (
            type(cluster_m) is int
            and cluster_m in (1, 2)
            and plan.get("kind") == "tcgen05_grouped_static_persistent"
            and plan.get("scheduler_mode") == "device_group_search"
            and plan.get("orientation") == "nm"
            and plan.get("bm") == 128 * cluster_m
            and plan.get("bn") == source_m_tile
            # Two CTA pairs per cluster take adjacent column tiles of one
            # source-row tile (``cute_mma._grouped_worklist_runs_column_lanes``).
            and plan.get("cluster_n") in ((1, 2) if cluster_m == 2 else (1,))
            and plan.get("device_split_sizes") is True
            and plan.get("device_layout_kind") in ("offsets", "split_sizes")
        )
    if type(source_m_tile) is int and source_m_tile in (8, 16):
        return (
            plan.get("kind") == "tcgen05_grouped_static_persistent"
            and plan.get("scheduler_mode") == "device_group_search"
            and plan.get("orientation") == "nm"
            and plan.get("bm") == 128
            and plan.get("bn") == source_m_tile
            and plan.get("cluster_m") == 1
            and plan.get("cluster_n") == 1
        )
    if source_m_tile in TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES:
        return True
    if (
        type(source_m_tile) is not int
        or source_m_tile != TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
    ):
        return False
    profile = plan.get("source64_profile")
    expected_profile = {
        "full_coverage_mode": TCGEN05_GROUPED_FULL_COVERAGE_DENSE_LOCAL,
        "consumer_local": True,
        "use_2cta_instrs": False,
        "ab_stage_count": 4,
        "acc_stage_count": 2,
        "c_stage_count": 2,
        "consumer_regs": 256,
        "input_dtype": "cutlass.BFloat16",
        "acc_dtype": "cutlass.Float32",
        "offset_dtype": "torch.int32",
    }
    if type(profile) is not dict or profile.keys() != expected_profile.keys():
        return False
    if any(
        type(profile[key]) is not type(value) or profile[key] != value
        for key, value in expected_profile.items()
    ):
        return False
    required_plan = {
        "kind": "tcgen05_grouped_static_persistent",
        "scheduler_mode": "device_group_search",
        "bm": 128,
        "bn": 64,
        "bk": 128,
        "cluster_m": 1,
        "cluster_n": 1,
        "orientation": "nm",
        "shared_rhs": True,
        "worklist_metadata": True,
        "device_split_sizes": True,
        "device_layout_kind": "offsets",
        "dynamic_ab_tensormaps": True,
        "dynamic_ab_tensormap_rank": 2,
        "dynamic_d_tensormap": True,
    }
    if any(
        type(plan.get(key)) is not type(value) or plan.get(key) != value
        for key, value in required_plan.items()
    ):
        return False
    if any(
        plan.get(key, False) is not False
        for key in (
            "fixed_tensormaps",
            "direct_pointer_metadata",
            "external_direct_pointer_metadata",
            "use_2cta_instrs",
        )
    ):
        return False
    return full_coverage_index_domain(
        cast("int", plan.get("group_count")),
        cast("int", plan.get("m_size")),
        cast("int", plan.get("n_size")),
        cast("int", plan.get("k_total_size")),
        source_m_tile,
        128,
        128,
    )


def _validate_tcgen05_grouped_device_split_sizes(
    plan: dict[str, object],
    split_sizes: torch.Tensor,
) -> None:
    group_count = _plan_int_value(plan, "group_count")
    layout_kind = _tcgen05_grouped_device_layout_kind(plan)
    offsets_implicit_zero = bool(plan.get("offsets_implicit_zero"))
    expected_values = group_count + (
        layout_kind == "offsets" and not offsets_implicit_zero
    )
    if int(split_sizes.numel()) != expected_values:
        expected_shape = (
            "[G + 1]"
            if layout_kind == "offsets" and not offsets_implicit_zero
            else "[G]"
        )
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped device {layout_kind} must have shape {expected_shape}",
        )
    if _tcgen05_plan_orientation(
        plan
    ) != "nm" and not _tcgen05_grouped_device_source_m_tile_supported(plan):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes requires N,M orientation",
        )
    bk = _plan_int_value(plan, "bk")
    source_m_tile = _plan_int_value(plan, "source_m_tile")
    m_size = _plan_int_value(plan, "m_size")
    n_size = _plan_int_value(plan, "n_size")
    k_total_size = _plan_int_value(plan, "k_total_size")
    int32_max = torch.iinfo(torch.int32).max
    if any(
        extent <= 0 or extent > int32_max
        for extent in (group_count, m_size, n_size, k_total_size)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes requires G, M, N, and K "
            "dimensions to be positive signed Int32 values",
        )
    if (
        bk not in TCGEN05_GROUPED_WORKLIST_BLOCK_K_CHOICES
        or not _tcgen05_grouped_device_source_m_tile_supported(plan)
        or n_size % TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[2] != 0
        or k_total_size % bk != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes requires block_k 64 or 128, "
            "a validated source M tile, output N divisible by 32, and K "
            "divisible by the CTA K tile",
        )
    if (
        _tcgen05_plan_orientation(plan) == "nm"
        and source_m_tile == TCGEN05_GROUPED_WORKLIST_WIDE_SOURCE_M_TILE
        and split_sizes.dtype != torch.int32
    ):
        raise exc.BackendUnsupported(
            "cute", "source64 device offsets require the proved Int32 layout dtype"
        )
    if (
        not bool(plan.get("dynamic_ab_tensormaps"))
        or _tcgen05_grouped_dynamic_ab_tensormap_rank(plan) != 2
        or not (
            bool(plan.get("dynamic_d_tensormap"))
            or plan.get("bounded_output_shift") is True
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes requires rank-2 dynamic A/B "
            "TensorMaps and a dynamic D TensorMap",
        )
    if plan.get("bounded_output_shift") is True and not (
        plan.get("immutable_ab_tensormaps") is True
        and not plan.get("dynamic_d_tensormap")
        and not plan.get("fixed_tensormaps")
        and not plan.get("direct_pointer_metadata")
        and _tcgen05_grouped_scheduler_mode(plan)
        is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
        and bounded_d_shift_index_domain(m_size, n_size, source_m_tile)
    ):
        raise exc.BackendUnsupported(
            "cute", "bounded output shift requires immutable pure device-worklist maps"
        )
    retire_idle = plan.get("balanced_workers") == "retire_idle"
    if (retire_idle or plan.get("balanced_workers") is True) and not (
        (
            (not retire_idle and _tcgen05_plan_orientation(plan) == "mn")
            or (
                retire_idle
                and _tcgen05_plan_orientation(plan) == "nm"
                and plan.get("borrowed_d_dtype") is not None
                and not plan.get("immutable_ab_tensormaps")
                and not plan.get("full_allocation_b")
                and plan.get("device_layout_kind") == "offsets"
                and plan.get("cluster_n", 1) == 1
                and plan.get("l2_swizzle_size", 1) == 1
            )
        )
        and plan.get("cluster_m") == 2
        and plan.get("cluster_n", 1) in (1, 2)
        and (
            plan.get("cluster_n", 1) == 1
            or n_size
            % (_plan_int_value(plan, "bn") * _plan_int_value(plan, "cluster_n"))
            == 0
        )
        and plan.get("num_sm_multiplier", 1) == 1
        and not plan.get("fixed_tensormaps")
        and not plan.get("direct_pointer_metadata")
        and _tcgen05_grouped_scheduler_mode(plan)
        is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
        and balanced_workers_index_domain(
            group_count,
            n_size if retire_idle else m_size,
            m_size if retire_idle else n_size,
            _plan_int_value(plan, "bm"),
            _plan_int_value(plan, "bn") * _plan_int_value(plan, "cluster_n"),
        )
    ):
        raise exc.BackendUnsupported(
            "cute", "balanced output workers require the proved device M,N profile"
        )
    if (
        plan.get("l2_swizzle_size", 1) != 1
        or plan.get("device_panel_swizzle") is True
        or plan.get(GROUPED_PANEL_ALTERNATE_KEY) is not None
        or plan.get(GROUPED_PANEL_RATIO_KEY) is not None
    ):
        bm, bn = _plan_int_value(plan, "bm"), _plan_int_value(plan, "bn")
        cluster_n = _plan_int_value(plan, "cluster_n")
        if not (
            plan.get("device_panel_swizzle") is True
            and (
                _plan_int_value(plan, "l2_swizzle_size") > 1
                or plan.get(GROUPED_PANEL_ALTERNATE_KEY) is not None
            )
            and _tcgen05_plan_orientation(plan) == "mn"
            and plan.get("device_layout_kind") == "offsets"
            and _tcgen05_grouped_scheduler_mode(plan)
            is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
            and (cluster_n == 1 or n_size % (bn * cluster_n) == 0)
            and grouped_device_panel_index_domain(
                group_count, m_size, n_size, bm, bn, cluster_n
            )
        ):
            raise exc.BackendUnsupported(
                "cute",
                "device panel raster requires the bounded complete-cluster MN plan",
            )
        if (
            plan.get(GROUPED_PANEL_ALTERNATE_KEY) is not None
            or plan.get(GROUPED_PANEL_RATIO_KEY) is not None
        ):
            alternate = plan.get(GROUPED_PANEL_ALTERNATE_KEY)
            ratio = plan.get(GROUPED_PANEL_RATIO_KEY)
            if not (
                type(alternate) is int
                and alternate in TCGEN05_LEGAL_L2_SWIZZLE_SIZES
                and type(ratio) is int
                and ratio in GROUPED_PANEL_RATIO_CHOICES
                and grouped_panel_ratio_index_domain(n_size, bn, cluster_n, ratio)
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "adaptive panel requires a legal alternate width and bounded positive integer ratio",
                )


def _tcgen05_grouped_device_split_total_clusters(
    plan: dict[str, object],
) -> int:
    """Return the cluster grid extent for device split-size metadata.

    For static-persistent schedules, the kernel clips every raw group interval
    to ``[0, M)``, so each group exposes at most ``ceil(M / source_m_tile)``
    row tiles regardless of split signs or overlaps; multiplying by ``G`` and
    by the output-column cluster count gives a value-independent logical bound
    while the wrapper caps the physical grid at the active-cluster limit.

    For ``grouped_mailbox_clc``, the grid launches one cluster per ``z`` entry,
    so we size ``z`` to the tight pigeonhole bound for monotonic offsets
    ``floor((M + G * (source_m_tile - 1)) / source_m_tile) * n_clusters``.
    The device CLC scheduler strides each ``bidz`` by ``grid_dim.z``, so even
    non-monotonic or overlapping offsets whose total tiles exceed that grid
    still visit every real tile exactly once without a host sync.
    """
    group_count = _plan_int_value(plan, "group_count")
    m_size = _plan_int_value(plan, "m_size")
    n_size = _plan_int_value(plan, "n_size")
    source_m_tile = _plan_int_value(plan, "source_m_tile")
    physical_mma_m = _plan_int_value(plan, "bm")
    if (
        group_count <= 0
        or m_size <= 0
        or n_size <= 0
        or physical_mma_m <= 0
        or not _tcgen05_grouped_device_source_m_tile_supported(plan)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes requires positive G, M, and N "
            "and a validated source M tile",
        )
    physical_columns = (
        _plan_int_value(plan, "bn") * _plan_int_value(plan, "cluster_n")
        if _tcgen05_plan_orientation(plan) == "mn"
        else physical_mma_m
    )
    n_clusters = (n_size + physical_columns - 1) // physical_columns
    if plan.get("grouped_mailbox_clc"):
        # Tight pigeonhole bound for monotonic device offsets:
        # sum_e ceil(m_e / B) <= floor((M + E * (B - 1)) / B).
        # The device CLC scheduler strides each bidz by grid_dim.z so even
        # non-monotonic/overlapping offsets visit every real tile exactly once.
        packed_m_tiles = (m_size + group_count * (source_m_tile - 1)) // source_m_tile
        total_clusters = n_clusters * packed_m_tiles
    else:
        packed_m_clusters = (m_size + source_m_tile - 1) // source_m_tile
        total_clusters = n_clusters * group_count * packed_m_clusters
    if total_clusters > torch.iinfo(torch.int32).max:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped device split_sizes cluster bound must fit signed Int32",
        )
    return total_clusters


def _cute_dynamic_tensormap_contexts(
    cute_kernel: object,
    args: tuple[object, ...],
) -> tuple[_CuteGroupedLaunchContext, ...]:
    """Return stream/capture contexts that isolate mutable TensorMaps."""
    contexts: list[_CuteGroupedLaunchContext] = []
    for plan in _tcgen05_grouped_static_plans(cute_kernel):
        if not (
            (
                bool(plan.get("dynamic_ab_tensormaps"))
                and not bool(plan.get("immutable_ab_tensormaps"))
            )
            or bool(plan.get("dynamic_d_tensormap"))
        ):
            continue
        layout = _tcgen05_grouped_static_layout_arg(plan, args)
        stream_handle, capture_id = _cuda_stream_capture_context(layout.device)
        contexts.append(
            (layout.device.type, layout.device.index, stream_handle, capture_id)
        )
    return tuple(contexts)


def _cute_grouped_launch_contexts(
    cute_kernel: object,
    args: tuple[object, ...],
    *,
    dynamic_tensormap_contexts: tuple[_CuteGroupedLaunchContext, ...] | None = None,
) -> tuple[_CuteGroupedLaunchContext, ...]:
    """Return contexts that isolate mutable or capture-owned launch tensors."""
    if dynamic_tensormap_contexts is None:
        dynamic_tensormap_contexts = _cute_dynamic_tensormap_contexts(cute_kernel, args)
    contexts = list(dynamic_tensormap_contexts)
    contexts_by_device = {
        (context[0], context[1]): context for context in dynamic_tensormap_contexts
    }
    for plan in _tcgen05_grouped_static_plans(cute_kernel):
        if plan.get("dynamic_ab_tensormaps") or plan.get("dynamic_d_tensormap"):
            continue
        layout = _tcgen05_grouped_static_layout_arg(plan, args)
        device_key = (layout.device.type, layout.device.index)
        context = contexts_by_device.get(device_key)
        if context is None:
            stream_handle, capture_id = _cuda_stream_capture_context(layout.device)
            context = (*device_key, stream_handle, capture_id)
            contexts_by_device[device_key] = context
        if context[3] is None:
            # Static grouped metadata is read-only across eager streams, so
            # keep the existing bounded shared cache on the eager hot path.
            continue
        if context not in contexts:
            contexts.append(context)
    if _cute_stream_workspace_plan_present(cute_kernel):
        # The split-K, side-K stats cache, and MMA DAG fix-up workspaces are
        # cached per (stream, capture) (``_tcgen05_split_k_workspace``,
        # ``_tcgen05_side_k_stats_workspace``, ``_mma_dag_fixup_workspace``):
        # the same pointers relaunched on another stream or under capture must
        # miss the last-launch cache too, or they would reuse the earlier
        # launch's workspace pointer.
        device = next(
            (arg.device for arg in args if isinstance(arg, torch.Tensor)), None
        )
        if device is not None:
            context = (
                device.type,
                device.index,
                *_cuda_stream_capture_context(device),
            )
            if context not in contexts:
                contexts.append(context)
    return tuple(contexts)


def _tcgen05_grouped_static_size_arg(
    plan: dict[str, object],
    args: tuple[object, ...],
    name: Literal["n_sizes", "k_sizes"],
) -> torch.Tensor | None:
    index = plan.get(f"{name}_idx")
    if index is None:
        return None
    assert isinstance(index, int)
    if index >= len(args) or not isinstance(args[index], torch.Tensor):
        raise exc.BackendUnsupported(
            "cute", f"tcgen05 grouped scheduler {name} argument is not a tensor"
        )
    tensor = args[index]
    assert isinstance(tensor, torch.Tensor)
    if tensor.device.type != "cuda":
        raise exc.BackendUnsupported(
            "cute", f"tcgen05 grouped scheduler {name} must be a CUDA tensor"
        )
    if tensor.ndim != 1:
        raise exc.BackendUnsupported(
            "cute", f"tcgen05 grouped scheduler {name} must be rank 1"
        )
    if tensor.dtype not in (torch.int32, torch.int64):
        raise exc.BackendUnsupported(
            "cute", f"tcgen05 grouped scheduler {name} must be int32 or int64"
        )
    return tensor


def _tcgen05_grouped_dynamic_ab_tensor_arg(
    plan: dict[str, object],
    args: tuple[object, ...],
    key: str,
    operand: str,
) -> torch.Tensor:
    idx = plan.get(key)
    if (
        not isinstance(idx, int)
        or idx >= len(args)
        or not isinstance(args[idx], torch.Tensor)
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped dynamic A/B TensorMaps require tensor operand {operand}",
        )
    tensor = args[idx]
    assert isinstance(tensor, torch.Tensor)
    if tensor.device.type != "cuda":
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped dynamic A/B TensorMap operand {operand} must be CUDA",
        )
    return tensor


def _tcgen05_grouped_external_direct_tensor_arg(
    plan: dict[str, object],
    args: tuple[object, ...],
    *,
    key: str,
    tensor_name: str,
    dtype: torch.dtype,
    ndim: int,
) -> torch.Tensor:
    idx = plan.get(key)
    if (
        not isinstance(idx, int)
        or idx >= len(args)
        or not isinstance(args[idx], torch.Tensor)
    ):
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped external direct metadata requires {tensor_name} tensor",
        )
    tensor = args[idx]
    assert isinstance(tensor, torch.Tensor)
    if tensor.device.type != "cuda":
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped external direct metadata {tensor_name} must be CUDA",
        )
    if tensor.dtype != dtype:
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped external direct metadata {tensor_name} dtype must be "
            f"{dtype}",
        )
    if tensor.ndim != ndim:
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05 grouped external direct metadata {tensor_name} must be "
            f"rank {ndim}",
        )
    return tensor


def _tcgen05_grouped_external_direct_metadata_args(
    plan: dict[str, object],
    args: tuple[object, ...],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not bool(plan.get("external_direct_pointer_metadata")):
        return None
    pointers = _tcgen05_grouped_external_direct_tensor_arg(
        plan,
        args,
        key="direct_pointers_idx",
        tensor_name="direct_pointers",
        dtype=torch.int64,
        ndim=2,
    )
    strides = _tcgen05_grouped_external_direct_tensor_arg(
        plan,
        args,
        key="direct_strides_idx",
        tensor_name="direct_strides",
        dtype=torch.int32,
        ndim=3,
    )
    if strides.device != pointers.device:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped external direct metadata pointers and strides "
            "must be on the same CUDA device",
        )
    return pointers, strides


def _tcgen05_grouped_external_direct_cache_key(
    plan: dict[str, object],
    args: tuple[object, ...] | None,
) -> tuple[object, ...]:
    if args is None or not bool(plan.get("external_direct_pointer_metadata")):
        return ()
    metadata_args = _tcgen05_grouped_external_direct_metadata_args(plan, args)
    assert metadata_args is not None
    pointers, strides = metadata_args
    return (
        *_tcgen05_grouped_tensor_cache_key(
            "direct_pointers", pointers, include_version=True
        ),
        *_tcgen05_grouped_tensor_cache_key(
            "direct_strides", strides, include_version=True
        ),
    )


def _tcgen05_d_tma_plans(cute_kernel: object) -> list[dict[str, object]]:
    """The kernel's D TensorMap wrapper plans."""
    return [
        plan
        for plan in cute_launch_descriptor(cute_kernel).plans
        if plan.get("kind") == "tcgen05_d_tma"
    ]


def _tcgen05_ab_tma_plans(cute_kernel: object) -> list[dict[str, object]]:
    """The kernel's A and B TensorMap wrapper plans."""
    return [
        plan
        for plan in cute_launch_descriptor(cute_kernel).plans
        if plan.get("kind") == "tcgen05_ab_tma"
    ]


def _tcgen05_grouped_direct_d_idx(
    cute_kernel: object,
    _plan: dict[str, object],
) -> int:
    d_plans = [
        d_plan
        for d_plan in _tcgen05_d_tma_plans(cute_kernel)
        if bool(d_plan.get("rank3_mnl_tensor"))
    ]
    if len(d_plans) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires exactly one "
            "rank-3 grouped D TensorMap wrapper plan",
        )
    d_idx = d_plans[0].get("d_idx")
    if not isinstance(d_idx, int):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata D TensorMap plan is missing "
            "the output tensor index",
        )
    return d_idx


def _tcgen05_grouped_direct_d_tensor_arg(
    cute_kernel: object,
    plan: dict[str, object],
    args: tuple[object, ...],
) -> torch.Tensor:
    d_idx = _tcgen05_grouped_direct_d_idx(cute_kernel, plan)
    if d_idx >= len(args) or not isinstance(args[d_idx], torch.Tensor):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires tensor operand D",
        )
    tensor = args[d_idx]
    assert isinstance(tensor, torch.Tensor)
    if tensor.device.type != "cuda":
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata operand D must be CUDA",
        )
    return tensor


def _tcgen05_grouped_tensor_cache_key(
    label: str,
    tensor: torch.Tensor,
    *,
    include_version: bool = False,
) -> tuple[object, ...]:
    return (
        label,
        id(tensor),
        int(tensor.data_ptr()),
        tuple(int(size) for size in tensor.shape),
        tuple(int(stride) for stride in tensor.stride()),
        int(tensor.storage_offset()),
        tensor.device.type,
        tensor.device.index,
        str(tensor.dtype),
        *(_tcgen05_grouped_tensor_mutation_key(tensor) if include_version else ()),
    )


def _tcgen05_grouped_tensor_mutation_key(
    tensor: torch.Tensor,
) -> tuple[object, ...]:
    if not torch.is_inference(tensor):
        return ("version", int(tensor._version))
    if (
        tensor.device.type == "cuda"
        and _cuda_stream_capture_context(tensor.device)[1] is not None
    ):
        raise exc.BackendUnsupported(
            "cute",
            "inference tensor grouped metadata is unsupported during CUDA graph "
            "capture; use ordinary tensors with stable version counters",
        )
    return ("values", tuple(tensor.detach().reshape(-1).cpu().tolist()))


@dataclass(frozen=True)
class _Tcgen05GroupedWorklistCompatibilityClassifier:
    """Project packed worklist values onto compatible source-M tile families."""

    static_group_count: int | None
    static_packed_m: int | None
    reviewed_rows: frozenset[GroupedWorklistRows] = frozenset()
    cache: WeakIdKeyDictionary = field(
        default_factory=WeakIdKeyDictionary,
        compare=False,
        repr=False,
    )

    def __call__(self, values: Sequence[object]) -> Hashable:
        tensor = values[0]
        if not isinstance(tensor, torch.Tensor):
            return (
                "not_tensor",
                type(tensor).__module__,
                type(tensor).__name__,
            )
        if isinstance(tensor, FakeTensor):
            if not isinstance(tensor.constant, torch.Tensor):
                return ()
            tensor = tensor.constant

        value_index = 1
        group_count = self.static_group_count
        if group_count is None:
            group_count = cast("int", values[value_index])
            value_index += 1
        packed_m = self.static_packed_m
        if packed_m is None:
            packed_m = cast("int", values[value_index])

        inference_values: tuple[int, ...] | None = None
        is_inference = torch.is_inference(tensor)
        with unset_fake_temporarily():
            tensor_key = _tcgen05_grouped_tensor_cache_key(
                "worklist",
                tensor,
                include_version=not is_inference,
            )
            if is_inference:
                mutation_key = _tcgen05_grouped_tensor_mutation_key(tensor)
                inference_values = cast("tuple[int, ...]", mutation_key[1])
        input_key = (tensor_key, inference_values, group_count, packed_m)
        try:
            cached_input_key, cached_result = self.cache[tensor]
        except KeyError:
            pass
        else:
            if cached_input_key == input_key:
                return cast("Hashable", cached_result)
        if tensor.ndim != 2 or tensor.shape[1] != 4:
            rows: GroupedWorklistRows = ()
        elif inference_values is not None:
            rows = _tcgen05_grouped_worklist_rows_from_flattened(inference_values)
        else:
            with unset_fake_temporarily():
                copied_rows = cast("list[list[int]]", tensor.detach().cpu().tolist())
            rows = tuple(
                cast(
                    "tuple[int, int, int, int]",
                    tuple(int(item) for item in row),
                )
                for row in copied_rows
            )
        compatible = tcgen05_grouped_worklist_compatible_source_m_tiles(
            rows,
            group_count=group_count,
            packed_m=packed_m,
        )
        result: Hashable = (
            compatible
            if not self.reviewed_rows
            else (compatible, rows if rows in self.reviewed_rows else None)
        )
        self.cache[tensor] = (input_key, result)
        return result


def _validate_tcgen05_grouped_direct_d_tensormap(
    tensor: torch.Tensor,
) -> None:
    """Check the destination that the host builds direct pointer metadata
    from.

    The host takes each group's base and both strides of its table from
    this tensor, and checks the groups' extents beside the tables
    (``_build_tcgen05_grouped_static_metadata``). Tables that a caller
    supplies (``external_direct_pointer_metadata``) are the caller's
    contract: the device reads their pointers and strides, this tensor is
    then a placeholder, and the launcher checks the tables' device, shapes,
    dtypes and ranks, not their entries.
    """
    if tensor.ndim != 2:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires rank-2 D",
        )
    if any(
        int(stride) < 0 or int(stride) > torch.iinfo(torch.int32).max
        for stride in tensor.stride()
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires non-negative "
            "int32 D strides",
        )
    # The device builds each group's map from the two strides of the table:
    # columns that lie apart would be mapped as contiguous ones.
    if int(tensor.stride(1)) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires N-contiguous D",
        )
    alignment = 16
    if int(tensor.data_ptr()) % alignment != 0:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires 16-byte-aligned D",
        )
    if int(tensor.stride(0)) * tensor.element_size() % alignment != 0:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped direct pointer metadata requires 16-byte-aligned "
            "D row starts",
        )


def _validate_tcgen05_grouped_placed_rows(
    plan: dict[str, object],
    args: tuple[object, ...],
    lhs: torch.Tensor,
    dtype: object,
) -> None:
    """Refuse tensors a placed worklist would address outside their memory.

    With or without the launch guard, the kernel reads ``routes[group, row]``
    for every group and the rows below the compiled tag stride, and
    ``owners[peer, slot]`` below the compiled slot count, and stores rows of
    the compiled byte count at ``slot`` of either destination, as elements of
    the compiled ``dtype``.
    The launch tensors keep what the bind proved of the bound ones
    (``match_row_placement``, and the worklist's output-store analysis for
    the destinations' dtype and width): contiguous int32 tables, ``routes``
    with a row for every group, and two contiguous destinations of one dtype
    and shape.
    """
    routes = _tcgen05_grouped_dynamic_ab_tensor_arg(
        plan, args, "route_index_idx", "routes"
    )
    owners = _tcgen05_grouped_dynamic_ab_tensor_arg(
        plan, args, "inverse_owner_idx", "owners"
    )
    first = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "d_idx", "D")
    other = _tcgen05_grouped_dynamic_ab_tensor_arg(
        plan, args, "other_out_idx", "second D"
    )
    groups = _plan_int_value(plan, "group_count")
    n = _plan_int_value(plan, "n_size")
    slots = _plan_int_value(plan, "row_placement_slots")
    tag_stride = _plan_int_value(plan, "row_placement_tag_stride")
    if (
        any(t.device != lhs.device for t in (routes, owners, first, other))
        or any(t.dtype != torch.int32 for t in (routes, owners))
        or routes.ndim != 2
        or routes.shape[0] < groups
        or routes.shape[1] != tag_stride
        or owners.shape != (2, slots)
        or any(str(t.dtype) != dtype or t.shape != (slots, n) for t in (first, other))
        or not all(t.is_contiguous() for t in (routes, owners, first, other))
    ):
        raise exc.BackendUnsupported(
            "cute",
            "placed grouped rows need their bound route and owner tables "
            "and two destinations of one dtype and layout",
        )


def _tcgen05_grouped_descriptor_plan(cute_kernel: object) -> dict[str, object] | None:
    """The plan of the one output descriptor of a kernel with one matmul, or
    ``None``: a kernel whose lanes store its values has no such descriptor,
    one that names its output in several has no one plan (a static layout
    with a tail in one direction alone names it in two), and in a kernel
    with several matmuls a descriptor is not known to be this worklist's.

    One matmul may have several operand plans, which name the same two
    operands: a prefix-adaptive worklist holds a second set of operand
    descriptors beside the first. A second matmul names others."""
    plans = getattr(cast("Any", cute_kernel), "_helion_cute_wrapper_plans", ())
    descriptors = [other for other in plans if other.get("kind") == "tcgen05_d_tma"]
    operands = {
        (other.get("lhs_idx"), other.get("rhs_idx"))
        for other in plans
        if other.get("kind") == "tcgen05_ab_tma"
    }
    if len(descriptors) != 1 or len(operands) != 1:
        return None
    return descriptors[0]


def _tcgen05_grouped_descriptor_output(
    cute_kernel: object, args: tuple[object, ...]
) -> torch.Tensor | None:
    """The tensor behind the output descriptor of a kernel with one matmul
    (``_tcgen05_grouped_descriptor_plan``), or ``None``."""
    descriptor = _tcgen05_grouped_descriptor_plan(cute_kernel)
    index = None if descriptor is None else descriptor.get("d_idx")
    if not isinstance(index, int) or index >= len(args):
        return None
    output = args[index]
    return output if isinstance(output, torch.Tensor) else None


def _tcgen05_grouped_row_span_fits_index_type(
    cute_kernel: object, rows: int, row_stride: int
) -> bool:
    """Whether the kernel's index type holds the offset of the last of
    ``rows`` rows that lie ``row_stride`` elements apart.

    A grouped store reaches a group's rows at ``tensor.iterator + start *
    tensor.layout.stride[0]``, a product in the type that the kernel
    computes its indices in: the caller passes the rows up to the last row
    at which a group may start. The bind chooses that type from the sizes
    and strides of its own arguments unless ``index_dtype`` is explicit.
    A launch with
    another tensor can pass it: a group that starts at row 128 of rows
    2**25 elements apart wraps a 32-bit product to zero. The device adds
    the product to the pointer as a signed number whatever the sign of the
    type, so an unsigned index type holds the same offsets as the signed
    type of its width: half its range. The generated module states the
    width of the type on the kernel object (``_helion_cute_index_bits``,
    ``host_metadata.post_kernel_metadata_statements``), for every kernel
    with a plan whose D TensorMap the device builds or whose A and B maps
    the device rewrites, and in every render: the module that the bound
    kernel compiles, the text of ``to_code`` that a caller executes, and the
    module that the Inductor lowering renders. A kernel without the record
    is not judged.
    """
    bits = getattr(cast("Any", cute_kernel), "_helion_cute_index_bits", None)
    if not isinstance(bits, int):
        return True
    return (rows - 1) * row_stride < 1 << (bits - 1)


def _validate_tcgen05_grouped_dynamic_ab_base_offsets(
    cute_kernel: object,
    plan: dict[str, object],
    args: tuple[object, ...],
    last_start: int,
    last_group: int,
) -> None:
    """Hold the bases of the A and weight maps that the device builds to the
    kernel's index type.

    A kernel that rewrites its maps starts each group's A map at
    ``A.iterator + start * A.layout.stride[0]`` and its weight map at
    ``weights.iterator + group * weights.layout.stride[0]``: two products in
    the type that the kernel computes its indices in, as the base of the
    group's D map is (``_tcgen05_grouped_row_span_fits_index_type``, which
    says how a launch passes that type). Rows of A that lie 2**26 elements
    apart wrap a 32-bit product to zero for a group that starts at row 64,
    and the kernel reads row 0; weights whose groups lie 2**31 elements
    apart wrap the same way. ``last_start`` is the first row of the last
    group that has rows and ``last_group`` the largest index of such a group
    among the weights' groups, of a schedule that the host builds; a device
    layout is not read here, its groups may start at any of the plan's rows
    and be any of its groups, and the caller passes the last of each. A
    ragged-K plan (``ragged_k_rows``) names no group here: its kernel forms
    neither product, and the base of its maps is the same for every group
    and lies in an operand's first row. Its launch passes the last row of
    the left operand as ``last_start`` and the last row of the right
    operand as ``last_group``. For an operand that is a matrix the product
    asked about is then the start of that row, which the operands' own
    check bounds more tightly (``_validate_tcgen05_ragged_k_operands``:
    rows times the row stride below ``2**31``). A flat buffer has a
    storage stride of one element: for it the product is the row's number,
    and the buffer's pitch and elements are held by that check.

    Not asked, because the device forms no product for them: tables of
    direct pointers (each base is a 64-bit address that the host writes),
    the immutable maps of the bounded output shift, and an operand of which
    the plans say that it keeps the one descriptor that the host builds.
    They say it of the device's first map where the weights are shared (the
    grouped plan's ``shared_rhs``) or the map covers its allocation (the
    A/B plan's ``full_allocation_a``), and of its second by the A/B plan's
    ``full_allocation_b``; under the N,M orientation the first map is the
    weights' and the second A's.

    The plans do not say it of every map that is kept: an A/B plan records
    ``full_allocation_b`` under the M,N orientation alone. So no N,M plan
    says that A keeps its map, and some keep it: the one-CTA device
    worklist and the two-CTA profiles that take its proof reach A through
    one map of its allocation (``cute.domain_offset``), as a worklist with
    a full-allocation A does, whose two maps both stay. A is asked for
    these plans all the same, and the question refuses no launch that the
    checks before this one admit. A keeps its map only under a proof that
    takes maps of rank 2 over a device layout and bounds rows times K by
    ``2**31 - 1`` (``_tcgen05_full_allocation_b_index_domain`` in
    ``cute_mma.py``); a plan with maps of rank 2 launches on a compact A
    alone and a device worklist on an A of the shape it was compiled for
    (``_validate_tcgen05_grouped_dynamic_ab_tensormaps``), so the product
    asked about is at most ``(rows - 1) * K``."""
    if (
        not bool(plan.get("dynamic_ab_tensormaps"))
        or bool(plan.get("direct_pointer_metadata"))
        or plan.get("bounded_output_shift") is True
    ):
        return
    ab_plans = _tcgen05_ab_tma_plans(cute_kernel)
    first_kept = bool(plan.get("shared_rhs")) or any(
        bool(ab_plan.get("full_allocation_a")) for ab_plan in ab_plans
    )
    second_kept = any(bool(ab_plan.get("full_allocation_b")) for ab_plan in ab_plans)
    weights_first = _tcgen05_plan_orientation(plan) == "nm"
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    a_kept, weights_kept = (
        (second_kept, first_kept) if weights_first else (first_kept, second_kept)
    )
    if plan.get("gathered_lhs_rows") is not None:
        a_kept = True
    if (
        not a_kept
        and not _tcgen05_grouped_row_span_fits_index_type(
            cute_kernel, last_start + 1, int(lhs.stride(0))
        )
    ) or (
        not weights_kept
        and not _tcgen05_grouped_row_span_fits_index_type(
            cute_kernel, last_group + 1, int(rhs.stride(0))
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require row and group "
            "offsets that the kernel's index type holds",
        )


def _validate_tcgen05_grouped_dynamic_d_tensormap(
    cute_kernel: object,
    plan: dict[str, object],
    args: tuple[object, ...],
    schedule: tuple[int, int, int] | None = None,
) -> None:
    """Hold the destination of a device-built D TensorMap to what the
    compiled kernel addresses.

    A grouped plan with ``dynamic_d_tensormap`` builds each group's D
    TensorMap on the device, from the destination's pointer and the strides
    of the layout that the launch passes. A TensorMap addresses a base on a
    16-byte boundary, outer strides that are multiples of 16 bytes and an
    innermost dimension that is contiguous, and the device builds the
    descriptor without asking. The bind judges the destination it traced
    by what it knows of it, and a bind that is not held keeps the worklist
    configs that it had. So every launch is held to the requirements here,
    the kernel's own destination and any other that its guards do not cover
    (the launcher of a compiled config called with another destination, a
    kernel that the Inductor lowering renders for a graph that keeps a
    stride of the destination symbolic), beside the validation of A and the
    weights (``_validate_tcgen05_grouped_dynamic_ab_tensormaps``):

    - the columns are contiguous, and the row stride and the base are
      multiples of 16 bytes. A D plan that stages the destination
      column-major (``d_column_major``) is refused as not validated: each
      group's map starts at a row of the destination, and rows one element
      apart put it off a boundary;
    - the destination has the rows and columns that the schedule reaches:
      the device sizes each group's map by the schedule, not by the
      destination. ``schedule`` is that reach where the host builds the
      schedule (the largest ``start + size`` of its groups, its widest
      group and the first row of its last group that has rows,
      ``_build_tcgen05_grouped_static_metadata``). A device layout is not
      read here: the plan's ``m_size`` and ``n_size`` stand for its reach;
    - the kernel's index type holds the offset of the first row of every
      group, the product that the device forms
      (``_tcgen05_grouped_row_span_fits_index_type``): of the last start of
      a schedule that the host builds, and of the last of the plan's rows
      under a device layout, whose groups may start at any of them.

    The refusal comes before the grouped kernel launches and before any
    write to the destination (the tensors of a host-built schedule are made
    first).

    A plan with direct pointer metadata takes each group's base and strides
    from tables. Tables that the host builds are checked where they are
    built (``_validate_tcgen05_grouped_direct_d_tensormap``, the groups'
    extents beside the tables); tables that the caller supplies
    (``external_direct_pointer_metadata``) are the caller's contract, and
    the launcher checks their device, shapes, dtypes and ranks, not their
    entries. The D plans of one kernel may be several maps of one
    destination (the full tiles' and the edge tiles'); D plans of more than
    one destination do not say which of them the grouped plan stores
    through, and are left as they are, as is a destination that is no
    tensor argument.

    A destination of another rank than two is refused. The device builds
    the map from the first two dimensions of whatever tensor the launch
    passes, their sizes and strides (``host_wrappers/tcgen05.py``), and
    starts each group's map at the group's first row times the stride of
    the first: launched with ``backing[:128].unsqueeze(-1)``, a kernel
    compiled for 256 rows would store behind the view as it does for
    ``backing[:128]``, and a ``[1, N, 1]`` tensor would be stored far past
    its end.
    """
    if not bool(plan.get("dynamic_d_tensormap")) or bool(
        plan.get("direct_pointer_metadata")
    ):
        return
    d_plans = _tcgen05_d_tma_plans(cute_kernel)
    indices = {d_plan.get("d_idx") for d_plan in d_plans}
    if len(indices) != 1:
        return
    (d_idx,) = indices
    if not isinstance(d_idx, int) or d_idx >= len(args):
        return
    output = args[d_idx]
    if not isinstance(output, torch.Tensor):
        return
    if output.ndim != 2:
        raise exc.BackendUnsupported(
            "cute",
            "a grouped kernel starts each group's descriptor at a row of its "
            "output: it launches on an output of two dimensions",
        )
    if any(bool(d_plan.get("d_column_major")) for d_plan in d_plans):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic D TensorMap is not validated for a "
            "column-major D plan",
        )
    if int(output.stride(1)) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic D TensorMap requires N-contiguous D",
        )
    alignment = 16
    if (
        int(output.data_ptr()) % alignment != 0
        or int(output.stride(0)) * output.element_size() % alignment != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic D TensorMap requires a 16-byte-aligned D "
            "base and row stride",
        )
    if schedule is None:
        m_size, n_size = plan.get("m_size"), plan.get("n_size")
        rows = m_size if isinstance(m_size, int) else None
        columns = n_size if isinstance(n_size, int) else None
        # (a group of a device layout may start at any of the rows)
        last_start = (int(output.size(0)) if rows is None else rows) - 1
        reach = "the kernel was compiled for"
    else:
        rows, columns, last_start = schedule
        reach = "the schedule of this launch reaches"
    if (rows is not None and int(output.size(0)) < rows) or (
        columns is not None and int(output.size(1)) < columns
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic D TensorMap requires a D of at least the "
            f"rows and columns that {reach}",
        )
    if not _tcgen05_grouped_row_span_fits_index_type(
        cute_kernel, last_start + 1, int(output.stride(0))
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic D TensorMap requires row offsets that the "
            "kernel's index type holds",
        )


def _validate_compiled_dtypes(cute_kernel: object, args: tuple[object, ...]) -> None:
    """Compare a launch's tensors with the element types its kernel names.

    A raw launch takes new tensors without a rebind, and the launcher builds
    their pointers from their own element types. The MMA of a kernel, its
    staged tiles and the boxes of its TensorMaps are of the compiled types
    all the same, as are the copies and the shared memory of the raw warp
    TF32 kernel, whatever the tensors of a launch hold, and the launcher's
    other validations compare the operands' element types with each other at
    most.

    Every argument for which the kernel names a type is compared with it: a
    type that a plan names, and one that a native module without a plan for
    its tensors states (``_helion_cute_compiled_dtypes``). The kernel's
    launch descriptor holds them, read once from the plans and the module
    (``CuteLaunchDescriptor.compiled_dtypes``). Where two plans name one
    argument in two types, a tensor of either is taken: it is the tensor of
    one of them.

    A tensor whose type neither a plan nor its module's
    ``_helion_cute_compiled_dtypes`` names is not compared: among them an
    output that a tcgen05 kernel stores without a descriptor, and the
    tensors of the kernel families whose plans name no type for them.
    ``KNOWN_GAPS.md`` lists them under
    cute-launch-takes-another-element-type."""
    for index, dtypes in cute_launch_descriptor(cute_kernel).compiled_dtypes:
        if not 0 <= index < len(args):
            continue
        tensor = args[index]
        if not isinstance(tensor, torch.Tensor):
            continue
        launched = CUTLASS_DTYPE_NAME.get(tensor.dtype)
        if launched not in dtypes:
            raise exc.BackendUnsupported(
                "cute",
                "a kernel launches on tensors of the element types it was "
                f"compiled for: argument {index} is "
                f"{launched or tensor.dtype}, and the kernel was compiled for "
                f"{' or '.join(dtypes)}",
            )


def _validate_held_layouts(cute_kernel: object, args: tuple[object, ...]) -> None:
    """Hold a launch to what its kernel's plans name of the layout of
    integers that the kernel reads its groups from on the device.

    A raw launch takes new tensors without a rebind, and the kernel reads
    the layout as its bind compiled it: the prologue of a worklist loads
    each entry by the width of the launch's type and converts it to the type
    of the bind, and a row union loads the entries at the positions of the
    bind's offsets. A plan that names what it compiled is held to it
    (``CuteLaunchDescriptor``), by the tensor's metadata alone: no entry is
    read, so the launch is judged the same whatever the tensor holds, under
    CUDA graph capture as outside it.

    - ``held_layouts``: a worklist whose plan names the element type of its
      layout (``device_layout_dtype``). A layout of any other element type
      is refused. A narrower signed one is refused with the rest: its
      entries are read right, but the kernel computes them in the bind's
      type, without the wrap that the source's arithmetic has in the
      launch's, so such a worklist runs on the one type in which the
      kernel's arithmetic is the source's.
    - ``held_offsets``: a row union into an output that is proved fresh,
      which no guard holds. Its plan names the sizes of the offsets, one
      entry more than the groups, and, where the kernel compiled it (the
      register-MMA row union), their stride.
    - ``held_strides``: the tensors of a register-MMA GEMM, whose body
      walks the tiles of its bind's extents and addresses its operands, its
      outputs and the tensors of its epilogue by the strides of its bind.
      A tensor that the body loads is refused with other sizes (one of
      fewer rows would be read past its end; A stored in place with
      more rows would keep rows that the source computes, and every
      tensor that the body both loads and stores is held with it, an
      epilogue input stored in place too). A tensor that it stores
      into and does not load is refused with less of a dimension than the
      bind's had, and launched with more: the body stores the bind's
      extents alone, and an output with rows to spare holds them where
      the kernel addresses them (``_check_compiled_layout`` of the alias
      guard lets a stored tensor have more elements too). A tensor of
      other strides is
      refused: a transposed contiguous operand of the same sizes would be
      read in the bind's order. A stride that addresses nothing is not
      compared: that of a dimension of which the bind had fewer than two
      elements (the alias guard has the same rule).

    A plan that names neither is compared with nothing here, and the checks
    that follow hold its layout as they did: a worklist's own check takes an
    int32 or an int64 layout, whichever its bind had, and a worklist into a
    guarded caller's output is held to the bound type of every read
    (``borrowed_read_layouts``). (KNOWN_GAPS.md,
    ``cute-grouped-launch-reads-offsets-of-another-integer-type``.)"""
    descriptor = cute_launch_descriptor(cute_kernel)
    for position, compiled in descriptor.held_layouts:
        if (
            position < len(args)
            and isinstance(layout := args[position], torch.Tensor)
            and str(layout.dtype) != compiled
        ):
            raise exc.BackendUnsupported(
                "cute",
                "the layout of this grouped launch has the element type "
                f"{layout.dtype}, and its kernel was compiled for {compiled}, "
                "the type of its bind: the kernel loads each entry by the "
                f"launch's width and converts it to {compiled}, and this "
                "worklist is launched on a layout of that type alone",
            )
    for position, sizes, strides in descriptor.held_offsets:
        if position >= len(args) or not isinstance(args[position], torch.Tensor):
            continue
        offsets = cast("torch.Tensor", args[position])
        if tuple(offsets.shape) != sizes:
            raise exc.BackendUnsupported(
                "cute",
                "a row union launches on offsets of the shape it was compiled "
                f"for: argument {position} is {tuple(offsets.shape)}, and the "
                f"kernel was compiled for {sizes}, one entry more than its "
                "groups, which it loads whatever the tensor of a launch holds",
            )
        if strides is not None and offsets.stride() != strides:
            raise exc.BackendUnsupported(
                "cute",
                "a row union launches on offsets of the strides it was "
                f"compiled for: argument {position} has {offsets.stride()}, "
                f"and the kernel was compiled for {strides}, by which it "
                "reaches each entry",
            )
    for position, sizes, strides, stored in descriptor.held_strides:
        if position >= len(args) or not isinstance(args[position], torch.Tensor):
            continue
        tensor = cast("torch.Tensor", args[position])
        if tensor.ndim != len(sizes) or any(
            compiled is not None and (size < compiled if stored else size != compiled)
            for size, compiled in zip(tensor.shape, sizes, strict=True)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a register-MMA GEMM launches on tensors of the sizes it was "
                f"compiled for: argument {position} is {tuple(tensor.shape)}, "
                f"and the kernel was compiled for {sizes}, whose tiles it "
                "walks whatever the tensor of a launch holds"
                + (" (an output may hold more)" if stored else ""),
            )
        if any(
            (size if compiled_size is None else compiled_size) > 1
            and stride != compiled
            for size, compiled_size, stride, compiled in zip(
                tensor.shape, sizes, tensor.stride(), strides, strict=True
            )
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a register-MMA GEMM launches on tensors of the strides it "
                f"was compiled for: argument {position} has {tensor.stride()}, "
                f"and the kernel was compiled for {strides}, by which it "
                "addresses each element",
            )


def _validate_index_reach(cute_kernel: object, args: tuple[object, ...]) -> None:
    """Hold a launch to the reach that its kernel states
    (``_helion_cute_index_reach``: the furthest offset of an element from
    the first element of its tensor that the kernel's index type addresses,
    and the positions of the kernel's tensors).

    The generic lowering addresses an element by products of an index and a
    stride in the type of its row indices, and a tensor whose last element
    lies past that type's signed range is addressed outside its storage. A
    kernel states the limit where its bind does not prove its tensors within
    it and gave up a schedule whose launch checked them
    (``cute_mma.launch_index_reach``): a launch with a tensor that lies
    past the limit is refused, by its sizes and strides alone."""
    stated = getattr(cast("Any", cute_kernel), "_helion_cute_index_reach", None)
    if stated is None:
        return
    limit, positions = stated
    for position in positions:
        if position >= len(args) or not isinstance(args[position], torch.Tensor):
            continue
        tensor = cast("torch.Tensor", args[position])
        span = compute_required_storage_length(tensor.shape, tensor.stride(), 0) - 1
        if span > limit:
            raise exc.BackendUnsupported(
                "cute",
                f"argument {position} of this launch has its last element "
                f"{span} elements from its first, and the kernel addresses "
                f"at most {limit} with the index type of its bind: bind the "
                "kernel with index_dtype=torch.int64 for such a tensor",
            )


def _tcgen05_grouped_b_staged_along_k(
    plan: dict[str, object], kernel_plans: Sequence[dict[str, object]]
) -> bool | None:
    """Whether the kernel's wrapper stages the worklist's B along K; None
    where no plan of ``kernel_plans`` builds A/B TensorMaps that take that
    tensor for the MMA's A (an N,M worklist) or, with the worklist's A for
    the MMA's A, for its B (an M,N one).

    The N,M orientation computes ``C.T = B @ A.T``: the worklist's B (the
    grouped ``(G, N, K)`` tensor, or the one shared ``(K, N)`` matrix) is the
    MMA's A.  The bind takes it stored along K or along N, stages its tiles
    along that axis and records the axis in the kernel's A/B plan
    (``a_k_major``: K unless the plan says otherwise).  A tensor of the same
    sizes stored along the other axis is another layout, which the wrapper
    would stage along the plan's axis all the same.  Under the M,N
    orientation the MMA's A is the worklist's A and its B the worklist's B,
    whose axis the plan records the other way round (``b_k_major``: N
    unless the plan says otherwise): the MMA's major mode, its stages of
    the weights and the descriptors that a device worklist rewrites per
    group are that layout's, so a launch with new weights keeps it.
    """
    for candidate in kernel_plans:
        if candidate.get("kind") != "tcgen05_ab_tma":
            continue
        if candidate.get("lhs_idx") == plan.get("rhs_idx"):
            return bool(candidate.get("a_k_major", True))
        if (
            _tcgen05_plan_orientation(plan) != "nm"
            and candidate.get("lhs_idx") == plan.get("lhs_idx")
            and candidate.get("rhs_idx") == plan.get("rhs_idx")
        ):
            return candidate.get("b_k_major") is True
    return None


def _validate_tcgen05_grouped_descriptor_output(
    plan: dict[str, object], output: torch.Tensor | None
) -> None:
    """What a grouped launch asks of the output that the kernel stores
    through its descriptors, beside the descriptors' own validation.
    ``output`` is the tensor behind the one descriptor of a kernel with one
    matmul (``_tcgen05_grouped_descriptor_output``), or ``None``. (A
    worklist with placed rows has no descriptor of an output: its lanes
    store, at two destinations that ``_validate_tcgen05_grouped_placed_rows``
    holds to their shape.)

    Where the device builds each group's descriptor
    (``dynamic_d_tensormap`` without direct pointer metadata),
    ``_validate_tcgen05_grouped_dynamic_d_tensormap`` has held the output to
    what the kernel addresses: two dimensions, contiguous columns, a base
    and a row stride on the 16-byte grid, the rows and columns that the
    kernel reaches, and row offsets that its index type holds. One fact is
    left to this check, which runs after it, so that the output it reads is
    a matrix.

    Rows that overlap (a row stride below the kernel's columns: an
    expanded row, rows 16 bytes apart), of a device worklist: each would be
    stored over the others. A kernel whose schedule the host builds is not
    asked: it keeps the launches it had over such rows, as its bind keeps
    its configs (``tcgen05_tma_store_destination_problems``).

    A worklist with a bounded output shift stores through one fixed
    descriptor over the whole output, which that validation is not for, so
    the whole is asked here: the compiled shape, by whose rows the kernel
    places the tiles of each group (``bounded_d_shift_index_domain``),
    contiguous columns in rows that do not overlap, a 16-byte-aligned base
    and a row stride that is a 16-byte multiple, which a TensorMap needs.

    The bind judges the same layout of the tensor it sees where its layout
    facts show it (``tcgen05_tma_store_destination_problems`` for the rows
    each group's descriptor starts at, in either orientation, asked with
    ``worklist_rows`` in a bind that is held), and the dispatch binds again
    when the layout changes: there this is the check of a launch with new
    tensors. A traced row stride of one element in a kernel without static
    shapes may stand for a symbolic stride and is not judged, and a bind
    that is not held keeps the configs it had: such a bind keeps its
    worklist, and its launches meet this check on the output it was bound
    for as on any other. (The output's element type is compared with the
    compiled one where the operands' are, in
    ``_validate_tcgen05_grouped_compiled_dtypes``.)"""
    device_worklist = _tcgen05_grouped_device_split_sizes(plan)
    shifted = plan.get("bounded_output_shift") is True
    if output is None or not device_worklist:
        return
    m, n = _plan_int_value(plan, "m_size"), _plan_int_value(plan, "n_size")
    if not shifted:
        if m > 1 and output.stride(0) < n:
            raise exc.BackendUnsupported(
                "cute",
                "a device worklist stores each group at a row of its output: "
                "rows that overlap would be stored over each other",
            )
        return
    if output.shape != (m, n):
        raise exc.BackendUnsupported(
            "cute",
            "a device worklist with a bounded output shift launches on an "
            "output of the shape it was compiled for",
        )
    if (
        output.stride(1) != 1
        or (m > 1 and output.stride(0) < n)
        or int(output.data_ptr()) % 16
        or int(output.stride(0)) * output.element_size() % 16
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a device worklist stores through its descriptor an output of "
            "contiguous columns in rows that do not overlap, a 16-byte-aligned "
            "base and a 16-byte row stride",
        )


def _tcgen05_grouped_program_tensor_span(tensor: torch.Tensor) -> int:
    """The bytes from a tensor's first element to one past its last
    (``tensor_byte_span``).  Of a compact tensor they are its own bytes,
    read without a walk of its dimensions: the check that asks runs on every
    launch of a program."""
    return tensor.nbytes if tensor.is_contiguous() else tensor_byte_span(tensor)


def _tcgen05_grouped_program_guard_is_kept(
    plan: dict[str, object],
    guard: dict[str, object] | None,
    indices: list[object],
    roles: list[object],
) -> bool:
    """Whether a launch keeps every tensor that the launch guard of a
    worklist's program names: ``guard`` is the launch's alias plan (``None``
    without one), ``indices`` and ``roles`` are the tensors its lanes
    address (``_validate_tcgen05_grouped_program_tensors``).

    The guard measures the bytes of the tensors a launch passes, and the
    kernel addresses them from sizes it was compiled with: a span says what
    the kernel touches only for a tensor whose layout the launch has
    compared with the bound one.  A launch does that for the contraction's
    operands and the worklist's layout, as for every device worklist, and
    for the tensors the lanes address.  A guard that stores into a tensor
    the lanes are not recorded to store, or that loads a tensor which is
    none of these, would pass a launch on a span that nothing has checked."""
    if guard is None:
        return True
    named = guard.get("tensor_idx")
    stored = guard.get("stored")
    if (
        not isinstance(named, list)
        or not isinstance(stored, list)
        or len(named) != len(stored)
    ):
        return False
    lanes = list(zip(indices, roles, strict=True))
    operands = [plan.get(key) for key in ("lhs_idx", "rhs_idx", "layout_idx")]
    return all(
        (index, "store") in lanes
        if is_store
        else index in operands or (index, "load") in lanes
        for index, is_store in zip(named, stored, strict=True)
    )


def _validate_tcgen05_grouped_program_tensors(
    plan: dict[str, object],
    args: tuple[object, ...],
    layout: torch.Tensor,
    guard: dict[str, object] | None,
) -> None:
    """The tensors the lanes of a worklist's program address
    (``program_tensor_idx``: the destinations they store and the fields of
    its windows they load, ``tcgen05/worklist_program_store.py``).

    No descriptor of the launch knows them.  The lanes store rows at the
    sizes the code was compiled with: the rows and columns of a
    destination, the elements a window is bounded by, the consecutive columns
    a packet spans.  A launch with new tensors therefore keeps each one's
    device (the ``layout``'s), element type, shape and strides, with the
    launch guard or without it: a narrower destination would be stored past
    its end.

    The launch guard of such a worklist (``guard``: the launch's alias plan,
    ``None`` without one) measures the tensors of the launch, and runs
    behind this check.  A plan whose guard names a tensor that no check of
    the launch keeps is refused
    (``_tcgen05_grouped_program_guard_is_kept``).

    The program was planned on proofs about the tensors the kernel was bound
    with, which a launch with new ones keeps as well: a tensor the lanes
    store shares no memory with another tensor they store or load, nor with
    the worklist's ``layout``, which the prologue of every CTA loads between
    the stores of the others (a store into it could give two work items of
    one tile two readings of their group), nor with the contraction's two
    operands (``lhs_idx`` and ``rhs_idx``: the packed rows and the weights),
    which a work item loads between the stores of the others (a store into
    them could have one work item of a tile contract what another has
    stored).  Every grouped plan passes here on every launch that marshals
    its arguments, whatever descriptors it makes; a launch that does not
    marshal them has the tensors of one that did."""
    indices = plan.get("program_tensor_idx")
    if indices is None:
        return
    names = plan.get("program_tensor_names")
    layouts = plan.get("program_tensor_layouts")
    roles = plan.get("program_tensor_roles")
    if (
        not isinstance(indices, list)
        or not isinstance(names, list)
        or not isinstance(layouts, list)
        or not isinstance(roles, list)
        or not len(indices) == len(names) == len(layouts) == len(roles)
        or not all(role in ("store", "load") for role in roles)
        or not _tcgen05_grouped_program_guard_is_kept(plan, guard, indices, roles)
    ):
        raise exc.BackendUnsupported("cute", "invalid worklist program plan")
    # (how a refusal names it, whether the lanes store it, its first byte,
    # the byte behind its last) of every tensor.
    spans: list[tuple[str, bool, int, int]] = []
    for index, name, bound, role in zip(indices, names, layouts, roles, strict=True):
        dtype, shape, strides = bound
        tensor = args[index] if type(index) is int and 0 <= index < len(args) else None
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != layout.device
            or str(tensor.dtype) != dtype
            or tuple(tensor.shape) != tuple(shape)
            or tuple(tensor.stride()) != tuple(strides)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a worklist's program launches on tensors of the device, element "
                f"type, shape and strides it was compiled for; {name!r} is not one",
            )
        if size := _tcgen05_grouped_program_tensor_span(tensor):
            first = int(tensor.data_ptr())
            spans.append((repr(name), role == "store", first, first + size))
    # The layout and the contraction's operands are tensors the worklist
    # loads, though no lane does.
    lhs, rhs = plan.get("lhs_idx"), plan.get("rhs_idx")
    if (
        type(lhs) is not int
        or type(rhs) is not int
        or not 0 <= min(lhs, rhs) <= max(lhs, rhs) < len(args)
    ):
        raise exc.BackendUnsupported("cute", "invalid worklist program plan")
    for what, read in (
        ("the worklist's layout", layout),
        ("the contraction's packed rows", args[lhs]),
        ("the contraction's weights", args[rhs]),
    ):
        if not isinstance(read, torch.Tensor):
            raise exc.BackendUnsupported("cute", "invalid worklist program plan")
        if size := _tcgen05_grouped_program_tensor_span(read):
            first = int(read.data_ptr())
            spans.append((what, False, first, first + size))
    for position, (name, is_store, first, behind) in enumerate(spans):
        if not is_store:
            continue
        for other, _stored, other_first, other_behind in (
            spans[:position] + spans[position + 1 :]
        ):
            if first < other_behind and other_first < behind:
                raise exc.BackendUnsupported(
                    "cute",
                    "a worklist's program stores into tensors that share no "
                    f"memory with its other tensors; {name} overlaps {other}",
                )


def _tcgen05_grouped_program_stores_output(plan: dict[str, object]) -> bool:
    """Whether the output of the worklist of ``plan`` (``d_idx``) is a
    tensor that the lanes of its program store: False for a worklist without
    a program.

    A program's destination is one of the tensors its plan records with
    their layouts, the ones with the role ``store``
    (``_validate_tcgen05_grouped_program_tensors`` keeps them at every
    launch).  The plan of a program whose output is not among them names no
    layout for it and is refused."""
    indices = plan.get("program_tensor_idx")
    if indices is None:
        return False
    roles = plan.get("program_tensor_roles")
    if (
        not isinstance(indices, list)
        or not isinstance(roles, list)
        or len(indices) != len(roles)
        or (plan.get("d_idx"), "store") not in zip(indices, roles, strict=True)
    ):
        raise exc.BackendUnsupported("cute", "invalid worklist program plan")
    return True


def _tcgen05_ragged_k_window(
    plan: dict[str, object], args: tuple[object, ...], key: str
) -> tuple[torch.Tensor, int, int, int] | None:
    """``(position tensor, index, pitch, elements)`` of an operand the plan
    stores as rows of a flat buffer; ``None`` for a matrix operand.

    The plan names the position vector's integer type: the kernel computes
    the position in it, as the source does (a 32-bit product wraps, a
    64-bit one does not), so a launch on a vector of the other width would
    read other elements than the source.  The kernel loads the position at
    the vector's own stride, so a view of every other element is taken as
    it is."""
    window = plan.get(key)
    if window is None:
        return None
    if (
        not isinstance(window, (list, tuple))
        or len(window) != 5
        or any(type(item) is not int for item in window[:4])
        or window[4] not in ("torch.int32", "torch.int64")
    ):
        raise exc.BackendUnsupported("cute", f"invalid ragged-K window plan: {key}")
    field_idx, index, pitch, elements, dtype = cast(
        "tuple[int, int, int, int, str]", window
    )
    field = args[field_idx] if 0 <= field_idx < len(args) else None
    if (
        not isinstance(field, torch.Tensor)
        or field.ndim != 1
        or str(field.dtype) != dtype
        or not 0 <= index < field.numel()
        or pitch <= 0
        or elements <= 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped operands in a flat buffer are positioned by a "
            f"rank-1 {dtype.removeprefix('torch.')} vector, the type the "
            "kernel was compiled to compute the position in",
        )
    return field, index, pitch, elements


def _validate_tcgen05_ragged_k_operands(
    plan: dict[str, object],
    args: tuple[object, ...],
) -> None:
    """The in-place operands of a ragged-K grouped GEMM (``ragged_k_rows`` on
    the grouped plan: the rows each operand was bound with, left and right,
    which are the rows of a matrix the kernel's descriptors cover): an
    operand is a feature-contiguous ``[rows, features]`` matrix of rows at
    least their features apart, as the bind admits it, whose rows the
    per-group TensorMaps address as the K axis, or a contiguous rank-1
    buffer holding such rows at a device-read position
    (``ragged_k_{lhs,rhs}_window``: at least the elements the kernel was
    compiled to stay inside, and a position vector of the integer type the
    kernel computes the position in), and D is the dense ``[G * m, n]``
    view of the output planes.  The three tensors have the element type the
    kernel was compiled for (``ragged_k_dtype``): its MMA, staged tiles and
    descriptors are of that type."""
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    output = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "ragged_k_d_idx", "D")
    operand_rows = plan.get("ragged_k_rows")
    if (
        not isinstance(operand_rows, (list, tuple))
        or len(operand_rows) != 2
        or any(type(rows) is not int or rows < 1 for rows in operand_rows)
    ):
        raise exc.BackendUnsupported("cute", "invalid ragged-K row plan")
    groups = _plan_int_value(plan, "group_count")
    m_total = _plan_int_value(plan, "m_size")
    n = _plan_int_value(plan, "n_size")
    lhs_window = _tcgen05_ragged_k_window(plan, args, "ragged_k_lhs_window")
    rhs_window = _tcgen05_ragged_k_window(plan, args, "ragged_k_rhs_window")
    if (
        _tcgen05_plan_orientation(plan) != "nm"
        or not bool(plan.get("dynamic_ab_tensormaps"))
        or not bool(plan.get("dynamic_d_tensormap"))
        or _tcgen05_grouped_dynamic_ab_tensormap_rank(plan) != 2
        or not _tcgen05_grouped_device_split_sizes(plan)
        or groups <= 0
        or m_total % groups
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped operands require the device N,M worklist with "
            "rank-2 dynamic A/B and D TensorMaps",
        )
    pitches = []
    fits = lhs.dtype in (torch.float16, torch.bfloat16) and str(lhs.dtype) == plan.get(
        "ragged_k_dtype"
    )
    for tensor, features, window, rows in (
        (lhs, m_total // groups, lhs_window, operand_rows[0]),
        (rhs, n, rhs_window, operand_rows[1]),
    ):
        if window is None:
            fits = (
                fits
                and tensor.ndim == 2
                and tensor.size(1) == features
                and tensor.size(0) >= rows
                and tensor.stride(1) == 1
                # Separate rows, as the bind admits them.
                and int(tensor.stride(0)) >= features
                # The elements in front of the last row the kernel reads,
                # at the row stride, are counted in 32 bits (the bind's
                # bound).
                and rows * int(tensor.stride(0)) < 1 << 31
            )
            pitches.append(int(tensor.stride(0)) if tensor.ndim == 2 else 0)
        else:
            _field, _index, pitch, elements = window
            fits = (
                fits
                and tensor.ndim == 1
                and tensor.stride(0) == 1
                and features <= pitch < 1 << 31
                and tensor.numel() >= elements >= features
            )
            pitches.append(pitch)
    if (
        not fits
        or rhs.dtype != lhs.dtype
        or output.dtype != lhs.dtype
        or output.shape != (m_total, n)
        or output.stride() != (n, 1)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped operands must be feature-contiguous [rows, m] and "
            "[rows, n] matrices of separate rows (or flat buffers of such rows) "
            "with 32-bit row starts and a dense [G * m, n] output, in the "
            "FP16/BF16 element type the kernel was compiled for",
        )
    if any(
        int(tensor.data_ptr()) % 16 or int(stride) * tensor.element_size() % 16
        for tensor, stride in zip((lhs, rhs, output), (*pitches, n), strict=True)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "ragged-K grouped operands require 16-byte-aligned bases and row strides",
        )
    # A matrix's descriptor is built for the tensor of this launch and starts
    # at its first element for every group.  One built for rows that span the
    # device's fetch window reads inside that window behind the matrix's
    # first element (``tensormap_fetch_window``; the span decides, not the
    # elements held): a matrix of rows that lie apart may span the window and
    # end before the window does, and is refused, as the bind refuses it.  A
    # flat buffer's descriptor is the plan's own.
    window_bytes = fetch_window_elements(lhs.element_size()) * lhs.element_size()
    for name, tensor, features, window in (
        ("A", lhs, m_total // groups, lhs_window),
        ("B", rhs, n, rhs_window),
    ):
        if window is not None:
            continue
        stride, itemsize = int(tensor.stride(0)), tensor.element_size()
        ends = ((tensor.size(0) - 1) * stride + features) * itemsize
        if tensor.size(0) * stride * itemsize >= window_bytes > ends:
            raise exc.BackendUnsupported(
                "cute",
                f"ragged-K grouped operand {name} spans the device's fetch window "
                f"of {window_bytes} bytes by the distance of its rows and ends "
                f"{ends} bytes behind its first element",
            )


def _validate_tcgen05_grouped_dynamic_ab_tensormaps(
    plan: dict[str, object],
    args: tuple[object, ...],
    kernel_plans: Sequence[dict[str, object]] = (),
) -> None:
    """Hold a grouped worklist's A and B to the layouts its A/B TensorMaps
    take.  ``kernel_plans`` are all the wrapper plans of the kernel, ``plan``
    among them: the A/B plan says along which axis the wrapper stages B
    (``_tcgen05_grouped_b_staged_along_k``).

    A worklist that places its rows is held here to its two tables and its
    two destinations as well (``_validate_tcgen05_grouped_placed_rows``),
    behind the launch guard and without it. The output that the lanes of a
    program store has no descriptor: the launch keeps the layout the plan
    records for it, behind the guard as without it
    (``_validate_tcgen05_grouped_program_tensors``)."""
    if plan.get("ragged_k_rows") is not None:
        _validate_tcgen05_ragged_k_operands(plan, args)
        return
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    rank = _tcgen05_grouped_dynamic_ab_tensormap_rank(plan)
    if (dtype := plan.get("borrowed_d_dtype")) is not None:
        # Raw launchers can receive new tensors without a DSL rebind. A span
        # is meaningful only if it covers every address the compiled A/B/D
        # descriptors and fixed group scheduler can issue.
        layout = _tcgen05_grouped_static_layout_arg(plan, args)
        output = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "d_idx", "D")
        groups = _plan_int_value(plan, "group_count")
        m = _plan_int_value(plan, "m_size")
        n = _plan_int_value(plan, "n_size")
        k = _plan_int_value(plan, "k_total_size")
        length = groups + (
            _tcgen05_grouped_device_layout_kind(plan) == "offsets"
            and not bool(plan.get("offsets_implicit_zero"))
        )
        tensors = (lhs, rhs, layout)
        bound = plan.get("borrowed_read_layouts")
        actual = tuple((str(t.dtype), t.stride()) for t in tensors)
        # A placed worklist stores rows of ``slots`` destination rows in two
        # tensors, through two int32 tables; its lanes address the rows
        # themselves, so the destinations need no TensorMap alignment, and
        # the first one is contiguous as the bind asked of it
        # (``_validate_tcgen05_grouped_placed_rows``), which a single row is
        # under any row stride.
        placed = plan.get("row_placement_slots") is not None
        output_rows = _plan_int_value(plan, "row_placement_slots") if placed else m
        # The lanes of a program store the output themselves as well, and it
        # is not the contraction's [M, N]: a program's destination has
        # columns and strides of its own (the gate of paired columns has
        # half the contraction's), which the plan records and every launch
        # keeps (``_validate_tcgen05_grouped_program_tensors``).  The guard
        # keeps its device and element type, and what it keeps of the
        # operands.
        program = _tcgen05_grouped_program_stores_output(plan)
        if (
            actual != bound
            or (lhs.shape, rhs.shape, layout.shape)
            != ((m, k), (groups, n, k), (length,))
            or any(t.device != lhs.device for t in (rhs, layout, output))
            or str(output.dtype) != dtype
            or (not program and output.shape != (output_rows, n))
            or (not placed and not program and output.stride() != (n, 1))
        ):
            raise exc.BackendUnsupported(
                "cute",
                "grouped borrowed A/B/layout/D must match their bound device, dtype and layout",
            )
        if placed:
            _validate_tcgen05_grouped_placed_rows(plan, args, lhs, dtype)
        layout_alignment = _plan_int_value(plan, "borrowed_layout_alignment")
        if (
            layout_alignment not in (4, 8, 16)
            or layout.data_ptr() % layout_alignment
            or (not placed and not program and output.data_ptr() % 16)
            or (not placed and not program and n * output.element_size() % 16)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "grouped borrowed D needs a 16-byte-aligned base and row stride "
                "and the layout must keep its proven alignment",
            )
    elif plan.get("row_placement_slots") is not None:
        # A placed worklist without the guard addresses its tables and
        # destinations with the same compiled sizes.
        _validate_tcgen05_grouped_placed_rows(
            plan, args, lhs, plan.get("row_placement_dtype")
        )
    a_slice_count = (
        _plan_int_value(plan, "a_prologue_slice_count")
        if plan.get("a_prologue_slice_count") is not None
        else 1
    )
    if a_slice_count > 1:
        if lhs.ndim != 3 or lhs.shape[2] != a_slice_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped pointwise A prologue slice count mismatch",
            )
    elif lhs.ndim != 2:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require rank-2 A",
        )
    if bool(plan.get("shared_rhs")):
        if (
            rank != 2
            or _tcgen05_plan_orientation(plan) != "nm"
            or rhs.ndim != 2
            or lhs.dtype not in (torch.float16, torch.bfloat16)
            or rhs.dtype != lhs.dtype
            or lhs.shape
            != (_plan_int_value(plan, "m_size"), _plan_int_value(plan, "k_total_size"))
            or rhs.shape
            != (_plan_int_value(plan, "k_total_size"), _plan_int_value(plan, "n_size"))
        ):
            raise exc.BackendUnsupported(
                "cute",
                "shared RHS worklist requires matching rank-2 FP16/BF16 matrices",
            )
        rhs_k_contiguous = rhs.stride(0) == 1 and rhs.stride(1) == rhs.size(0)
        rhs_n_contiguous = rhs.stride(1) == 1 and rhs.stride(0) == rhs.size(1)
        if lhs.stride() != (lhs.size(1), 1) or not (
            rhs_k_contiguous or rhs_n_contiguous
        ):
            raise exc.BackendUnsupported(
                "cute", "shared RHS worklist requires contiguous matrix storage"
            )
        staged_along_k = _tcgen05_grouped_b_staged_along_k(plan, kernel_plans)
        if staged_along_k is not None and rhs.stride(0 if staged_along_k else 1) != 1:
            raise exc.BackendUnsupported(
                "cute",
                "shared RHS worklist requires the shared matrix stored along "
                f"{'K' if staged_along_k else 'N'}, the axis its binding stages",
            )
        rhs_outer_stride = rhs.stride(1) if rhs_k_contiguous else rhs.stride(0)
        if (
            int(lhs.data_ptr()) % 16
            or int(rhs.data_ptr()) % 16
            or int(lhs.stride(0)) * lhs.element_size() % 16
            or int(rhs_outer_stride) * rhs.element_size() % 16
        ):
            raise exc.BackendUnsupported(
                "cute",
                "shared RHS worklist requires 16-byte-aligned bases and outer strides",
            )
        return
    if rhs.ndim != 3:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require rank-3 grouped B",
        )
    if _tcgen05_grouped_device_split_sizes(plan):
        k = _plan_int_value(plan, "k_total_size")
        expected_lhs_rows = (
            _plan_int_value(plan, "gathered_lhs_rows")
            if plan.get("gathered_lhs_rows") is not None
            else _plan_int_value(plan, "m_size")
        )
        expected_lhs_shape = (
            (expected_lhs_rows, k, a_slice_count)
            if a_slice_count > 1
            else (expected_lhs_rows, k)
        )
        if (lhs.shape, rhs.shape) != (
            expected_lhs_shape,
            (
                _plan_int_value(plan, "group_count"),
                _plan_int_value(plan, "n_size"),
                k,
            ),
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a device worklist launches on A and weights of the shapes it "
                "was compiled for",
            )
    if a_slice_count > 1:
        if lhs.stride(2) != 1 or lhs.stride(1) != a_slice_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped pointwise A prologue requires packed inner slice layout",
            )
    elif lhs.stride(1) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require K-contiguous A",
        )
    rhs_k_contiguous = rhs.stride(2) == 1
    rhs_mn_contiguous = (
        rhs.stride(1) == 1
        and rhs.stride(2) == rhs.size(1)
        and rhs.stride(0) == rhs.size(1) * rhs.size(2)
    )
    # Weights whose output dimension is the contiguous one (the transposed
    # view of stored weights).  The N,M worklist reads them as its physical
    # A; the M,N device worklist as its physical B, through the descriptors
    # it rewrites per group, where it was compiled for them (the staged
    # axis below; a kernel without an A/B plan of them was not).  No other
    # M,N schedule has been run on that layout.
    if (
        rhs_mn_contiguous
        and not rhs_k_contiguous
        and _tcgen05_plan_orientation(plan) != "nm"
    ):
        if not _tcgen05_grouped_device_source_m_tile_supported(plan):
            raise exc.BackendUnsupported(
                "cute",
                "MN-major grouped B is validated only for the N,M worklist path "
                "and the M,N device worklist",
            )
        if _tcgen05_grouped_b_staged_along_k(plan, kernel_plans) is not False:
            raise exc.BackendUnsupported(
                "cute",
                "MN-major grouped B at the launch of an M,N worklist that was "
                "not compiled for it",
            )
    if not (rhs_k_contiguous or rhs_mn_contiguous):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require contiguous K-major "
            "or MN-major grouped B",
        )
    # A kernel that rewrites its maps builds each group's maps with the
    # extents of the schedule (of either rank), at the strides of the launch.
    # A device worklist is held to its four sizes above: its layout is on the
    # device, where the host does not read it, so that a launch on fewer rows
    # of A under a layout that ends inside them, or on more rows or groups,
    # which computed the right rows, is refused with the launches that read
    # behind a view, from which the host cannot tell it. The fixed
    # full-allocation maps hold their own. This holds the schedules the host
    # builds. Where such a schedule gives every group the N or the K the
    # kernel was compiled for (a caller's worklist, whose schedule takes no
    # sizes a group; a static layout without ``n_sizes``), the launch is held
    # to that N or K, in both directions: rows of a smaller K are read past
    # their end and weights of fewer rows a group into the next group, the
    # last of either past its operand; larger operands are read to the
    # compiled N and K, the bind's part of them, which is not the product of
    # the operands that were passed. Where the schedule sizes each group (a
    # static layout's ``k_sizes``, and its ``n_sizes``), the kernel reads a
    # group's own N and K: operands of another K or N that every group fits
    # compute each group's product, and the launch is held to the schedule's
    # largest K and N where the schedule is known
    # (``_validate_tcgen05_grouped_static_layout_operands``; a table of
    # direct pointers segment by segment, where it is built). An ordinary
    # call binds anew for operands of other sizes: only a compiled function,
    # or a binding made outside the kernel's cache, is handed them.
    if bool(plan.get("dynamic_ab_tensormaps")):
        k = _plan_int_value(plan, "k_total_size")
        other_k = plan.get("k_sizes_idx") is None and (
            int(lhs.size(1)) != k or int(rhs.size(2)) != k
        )
        other_n = plan.get("n_sizes_idx") is None and int(
            rhs.size(1)
        ) != _plan_int_value(plan, "n_size")
        if other_k or other_n:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped dynamic A/B TensorMaps require A[M,K] and "
                "B[G,N,K] of the N and K the kernel was compiled for",
            )
    staged_along_k = _tcgen05_grouped_b_staged_along_k(plan, kernel_plans)
    if staged_along_k is not None and rhs.stride(2 if staged_along_k else 1) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require grouped B stored "
            f"along {'K' if staged_along_k else 'N'}, the axis its binding stages",
        )
    if rank == 2:
        if lhs.stride(0) != lhs.size(1) * a_slice_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped rank-2 dynamic A/B TensorMaps require "
                "contiguous A[M,K] outer stride",
            )
        if not (
            (
                rhs_k_contiguous
                and rhs.stride(1) == rhs.size(2)
                and rhs.stride(0) == rhs.size(1) * rhs.size(2)
            )
            or rhs_mn_contiguous
        ):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped rank-2 dynamic A/B TensorMaps require "
                "contiguous B[G,N,K] outer strides",
            )
    alignment = 16
    lhs_stride0_bytes = int(lhs.stride(0)) * lhs.element_size()
    rhs_stride0_bytes = int(rhs.stride(0)) * rhs.element_size()
    rhs_outer_matrix_stride_bytes = (
        int(rhs.stride(1) if rhs_k_contiguous else rhs.stride(2)) * rhs.element_size()
    )
    if (
        int(lhs.data_ptr()) % alignment != 0
        or int(rhs.data_ptr()) % alignment != 0
        or lhs_stride0_bytes % alignment != 0
        or rhs_stride0_bytes % alignment != 0
        or rhs_outer_matrix_stride_bytes % alignment != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require 16-byte-aligned "
            "A/B bases and outer strides",
        )
    rhs2_idx = plan.get("rhs2_idx")
    if rhs2_idx is not None:
        if (
            not isinstance(rhs2_idx, int)
            or not (0 <= rhs2_idx < len(args))
            or not isinstance(args[rhs2_idx], torch.Tensor)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "invalid grouped dual-B second weights tensor metadata",
            )
        rhs2 = args[rhs2_idx]
        assert isinstance(rhs2, torch.Tensor)
        if (
            rhs2.device != rhs.device
            or rhs2.dtype != rhs.dtype
            or rhs2.shape != rhs.shape
            or rhs2.stride() != rhs.stride()
            or int(rhs2.data_ptr()) % alignment != 0
        ):
            raise exc.BackendUnsupported(
                "cute",
                "grouped dual-B second weights tensor must match primary weights "
                "device, dtype, shape, strides, and 16-byte base alignment",
            )
    aux_idxs = plan.get("a_prologue_aux_idxs")
    aux_aligns = plan.get("a_prologue_aux_aligns")
    if isinstance(aux_idxs, list) and isinstance(aux_aligns, list):
        for aux_idx, req_align in zip(aux_idxs, aux_aligns, strict=True):
            if (
                not isinstance(aux_idx, int)
                or not isinstance(req_align, int)
                or not (0 <= aux_idx < len(args))
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "invalid grouped pointwise A prologue alignment metadata",
                )
            aux_t = args[aux_idx]
            if (
                not isinstance(aux_t, torch.Tensor)
                or aux_t.ndim < 2
                or int(aux_t.data_ptr()) % req_align != 0
                or (int(aux_t.stride(0)) * aux_t.element_size()) % req_align != 0
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"grouped pointwise A prologue tensor argument {aux_idx} "
                    f"requires {req_align}-byte aligned base and outer stride",
                )


def _validate_tcgen05_grouped_fixed_tensormaps(
    cute_kernel: object,
    plan: dict[str, object],
    args: tuple[object, ...],
) -> None:
    """Validate the immutable full-allocation worklist TensorMap envelope."""
    if not bool(plan.get("fixed_tensormaps")):
        return
    if (
        _tcgen05_plan_orientation(plan) != "nm"
        or not bool(plan.get("worklist_metadata"))
        or _tcgen05_grouped_device_split_sizes(plan)
        or bool(plan.get("dynamic_ab_tensormaps"))
        or bool(plan.get("dynamic_d_tensormap"))
        or _tcgen05_grouped_dynamic_ab_tensormap_rank(plan) != 2
    ):
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation TensorMaps require a host N,M worklist with "
            "rank-2 immutable A/B/D descriptors",
        )
    _validate_tcgen05_grouped_dynamic_ab_tensormaps(
        plan, args, cute_launch_descriptor(cute_kernel).plans
    )
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    n_size = _plan_int_value(plan, "n_size")
    k_total_size = _plan_int_value(plan, "k_total_size")
    bk = _plan_int_value(plan, "bk")
    physical_mma_m = _plan_int_value(plan, "bm")
    if (
        lhs.dtype not in (torch.float16, torch.bfloat16)
        or rhs.dtype != lhs.dtype
        or int(lhs.size(1)) != k_total_size
        or int(rhs.size(1)) != n_size
        or int(rhs.size(2)) != k_total_size
        or physical_mma_m not in (128, 256)
        or n_size % physical_mma_m != 0
        or k_total_size % bk != 0
    ):
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation TensorMaps require matching contiguous FP16/BF16 "
            "A[Mtotal,K] and B[G,N,K], N divisible by the physical MMA-M "
            "tile, and K divisible by block_k",
        )

    d_plans = [
        d_plan
        for d_plan in _tcgen05_d_tma_plans(cute_kernel)
        if bool(d_plan.get("fixed_tensormap"))
    ]
    if len(d_plans) != 1:
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation TensorMaps require exactly one packed D "
            "TensorMap wrapper plan",
        )
    d_idx = d_plans[0].get("d_idx")
    if not isinstance(d_idx, int) or d_idx >= len(args):
        raise exc.BackendUnsupported(
            "cute", "fixed full-allocation D TensorMap argument is missing"
        )
    output = args[d_idx]
    if not isinstance(output, torch.Tensor):
        raise exc.BackendUnsupported(
            "cute", "fixed full-allocation D TensorMap argument must be a tensor"
        )
    if (
        output.device.type != "cuda"
        or output.dtype != lhs.dtype
        or output.ndim != 2
        or tuple(int(size) for size in output.shape) != (int(lhs.size(0)), n_size)
        or tuple(int(stride) for stride in output.stride()) != (n_size, 1)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation TensorMaps require matching contiguous FP16/BF16 "
            "D[Mtotal,N] matching packed A and grouped B",
        )
    alignment = 16
    if int(output.data_ptr()) % alignment != 0:
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation TensorMaps require a 16-byte-aligned D base",
        )


def _validate_tcgen05_grouped_worklist_nm(
    plan: dict[str, object],
    args: tuple[object, ...],
    rows: list[list[int]],
) -> None:
    if _tcgen05_plan_orientation(plan) != "nm":
        return
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    source_m_tile = _plan_int_value(plan, "source_m_tile")
    try:
        validate_tcgen05_grouped_worklist_rows(
            rows,
            group_count=int(rhs.size(0)),
            packed_m=int(lhs.size(0)),
            source_m_tile=source_m_tile,
        )
    except Tcgen05GroupedWorklistValidationError as error:
        raise exc.BackendUnsupported(
            "cute",
            str(error),
        ) from None


def _validate_tcgen05_grouped_static_layout_operands(
    plan: dict[str, object],
    args: tuple[object, ...],
    rows: int,
    columns: int,
    reduction: int,
) -> None:
    """Hold A and the weights of a launch to the reach of a static layout.

    A kernel that builds each group's maps itself starts them at the
    group's first row of A and at the group's weights, with the extents of
    the schedule that the host builds from the layout and the sizes of the
    launch: an A of fewer rows than that schedule reaches (``rows``, the
    largest ``start + size`` of its groups) or of a smaller K than its
    largest group's (``reduction``), or weights of fewer groups than the
    layout names (the plan's count), of fewer rows a group than its widest
    group (``columns``) or of a smaller K, would be read behind their view.
    The schedule is cached by the layout tensors alone, so every launch is
    asked, as its destination is
    (``_validate_tcgen05_grouped_dynamic_d_tensormap``). More rows, groups,
    columns or K than the schedule reaches are launched and not read: each
    group's maps have the group's own extents, so the launch computes each
    group's product whatever lies beyond them.

    A caller's worklist is held row by row where its schedule is built
    (``_build_tcgen05_grouped_static_metadata``) and cached with A's rows
    and the weights' groups; a table of direct pointers is held segment by
    segment there, and cached with the operands that it points into."""
    if (
        not bool(plan.get("dynamic_ab_tensormaps"))
        or bool(plan.get("worklist_metadata"))
        or bool(plan.get("direct_pointer_metadata"))
    ):
        return
    lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
    rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
    if (
        int(lhs.size(0)) < rows
        or int(lhs.size(1)) < reduction
        or int(rhs.size(0)) < _plan_int_value(plan, "group_count")
        or int(rhs.size(1)) < columns
        or int(rhs.size(2)) < reduction
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a static layout launches on an A of the rows and K, and on "
            "weights of the groups, N and K, that the schedule of this "
            "launch reaches",
        )


def _validate_tcgen05_grouped_runtime_direct_clc_grid(total_clusters: int) -> None:
    if total_clusters > TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped runtime-direct CLC requires at most "
            f"{TCGEN05_GROUPED_RUNTIME_DIRECT_CLC_MAX_CLUSTERS} exact tile "
            "records because CUDA grid.z has the same limit",
        )


def _tcgen05_grouped_runtime_nm_tile_records(
    worklist_rows: list[list[int]],
    problem_sizes: list[tuple[int, int, int, int]],
    *,
    source_tile_m: int,
    source_tile_n: int,
    l2_swizzle_size: int,
) -> torch.Tensor:
    """Expand runtime per-group worklist rows into logical N,M tile records.

    On the host, whatever the default device is: the caller moves the table
    to the device with a blocking copy and keeps it for every eager stream,
    which may read it at once.  A factory without a device follows
    ``torch.set_default_device``; a table built on a GPU that way would be
    filled by work queued on the building stream alone.
    """
    metadata: list[tuple[int, ...]] = []
    tile_counts: list[int] = []
    for row, problem_size in zip(worklist_rows, problem_sizes, strict=True):
        real_group, global_m_start, actual_m, aligned_m = (int(value) for value in row)
        problem_n, problem_m, problem_k, batch = problem_size
        if batch != 1 or problem_m != aligned_m:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped runtime N,M tile records require batch 1 and "
                "problem M matching the aligned worklist extent",
            )
        m_tiles = aligned_m // source_tile_m
        n_tiles = (problem_n + source_tile_n - 1) // source_tile_n
        metadata.append(
            (
                real_group,
                global_m_start,
                actual_m,
                aligned_m,
                problem_n,
                problem_k,
                m_tiles,
                n_tiles,
            )
        )
        tile_counts.append(m_tiles * n_tiles)

    total_tiles = sum(tile_counts)
    metadata_tensor = torch.tensor(metadata, dtype=torch.int32, device="cpu")
    counts = torch.tensor(tile_counts, dtype=torch.int64, device="cpu")
    metadata_idx = torch.repeat_interleave(
        torch.arange(len(metadata), dtype=torch.int64, device="cpu"), counts
    )
    group_starts = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    local_idx = (
        torch.arange(total_tiles, dtype=torch.int64, device="cpu") - group_starts
    )
    selected = metadata_tensor[metadata_idx]
    (
        real_group,
        global_m_start,
        actual_m,
        aligned_m,
        problem_n,
        problem_k,
        m_tiles,
        n_tiles,
    ) = (selected[:, field] for field in range(8))
    # CUTLASS scheduling excludes zero-tile groups: repeat_interleave omits their
    # zero-count rows, so every source-M raster divisor below is strictly positive.
    if l2_swizzle_size > 1:
        panel_size = torch.minimum(torch.full_like(n_tiles, l2_swizzle_size), n_tiles)
        panel_span = panel_size * m_tiles
        panel_idx = torch.div(local_idx, panel_span, rounding_mode="floor")
        panel_linear = local_idx % panel_span
        panel_width = torch.minimum(panel_size, n_tiles - panel_idx * panel_size)
        cta_tile_idx_m = torch.div(panel_linear, panel_width, rounding_mode="floor")
        cta_tile_idx_n = panel_idx * panel_size + panel_linear % panel_width
        cta_tile_idx_m = torch.where(
            panel_idx % 2 == 1,
            m_tiles - 1 - cta_tile_idx_m,
            cta_tile_idx_m,
        )
    else:
        m_first = m_tiles <= n_tiles
        cta_tile_idx_m = torch.where(
            m_first,
            local_idx % m_tiles,
            torch.div(local_idx, n_tiles, rounding_mode="floor"),
        )
        cta_tile_idx_n = torch.where(
            m_first,
            torch.div(local_idx, m_tiles, rounding_mode="floor"),
            local_idx % n_tiles,
        )
    tile_start = cta_tile_idx_m * source_tile_m
    # STORE_M remains explicit for parity with the mailbox/device schema.
    # Host-expanded rows always reserve one full physical source tile.
    columns = {
        Tcgen05GroupedRuntimeTileField.CTA_M: cta_tile_idx_m,
        Tcgen05GroupedRuntimeTileField.CTA_N: cta_tile_idx_n,
        Tcgen05GroupedRuntimeTileField.METADATA_IDX: metadata_idx,
        Tcgen05GroupedRuntimeTileField.GROUP_IDX: real_group,
        Tcgen05GroupedRuntimeTileField.PROBLEM_M: aligned_m,
        Tcgen05GroupedRuntimeTileField.PROBLEM_N: problem_n,
        Tcgen05GroupedRuntimeTileField.PROBLEM_K: problem_k,
        Tcgen05GroupedRuntimeTileField.GLOBAL_M_START: global_m_start,
        Tcgen05GroupedRuntimeTileField.VALID_M: (actual_m - tile_start).clamp(
            0, source_tile_m
        ),
        Tcgen05GroupedRuntimeTileField.STORE_M: torch.full_like(
            cta_tile_idx_m, source_tile_m
        ),
    }
    return torch.stack(
        tuple(columns[field] for field in Tcgen05GroupedRuntimeTileField),
        dim=1,
    ).to(torch.int32)


def _tcgen05_grouped_static_metadata_cache_key(
    cute_kernel: object,
    plan: dict[str, object],
    layout: torch.Tensor,
    n_sizes: torch.Tensor | None,
    k_sizes: torch.Tensor | None,
    args: tuple[object, ...],
) -> tuple[object, ...]:
    """Cache key for scheduler metadata copied from grouped-static tensors.

    The hot path guards ordinary layout/n_sizes/k_sizes tensors by identity,
    metadata, and ``_version``. Inference tensors have no version counter, so
    their exact values form the mutation key instead. Inference metadata is
    unsupported during CUDA graph capture because its current values cannot be
    safely copied to the host there. Version-bypassing writes to ordinary tensors
    remain unsupported; users must rewarm with the final metadata values.
    During CUDA graph capture/replay these metadata tensors must match the exact
    prewarmed values and remain immutable. Frozen wrapper plans supply the static
    dependencies; source extents are included only when worklist validation reads
    them, and full source tensor metadata only when generated pointer tables embed
    it.
    """
    wrapper_plans = getattr(cast("Any", cute_kernel), "_helion_cute_wrapper_plans", ())
    plan_index = next(
        (index for index, candidate in enumerate(wrapper_plans) if candidate is plan),
        None,
    )
    if plan_index is None:
        raise exc.BackendUnsupported(
            "cute", "grouped scheduler plan is not registered on the CuTe kernel"
        )

    worklist_source_extents: list[object] = []
    if bool(plan.get("worklist_metadata")):
        lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
        rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
        worklist_source_extents = [
            "worklist_source_extents",
            int(lhs.size(0)),
            int(rhs.size(0)),
        ]

    return (
        "tcgen05_grouped_static_metadata",
        plan_index,
        *_tcgen05_grouped_tensor_cache_key("layout", layout, include_version=True),
        *worklist_source_extents,
        *(
            (
                *_tcgen05_grouped_tensor_cache_key(
                    "direct_lhs",
                    _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A"),
                ),
                *_tcgen05_grouped_tensor_cache_key(
                    "direct_rhs",
                    _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B"),
                ),
                *_tcgen05_grouped_tensor_cache_key(
                    "direct_d",
                    _tcgen05_grouped_direct_d_tensor_arg(cute_kernel, plan, args),
                ),
            )
            if bool(plan.get("direct_pointer_metadata"))
            else ()
        ),
        *_tcgen05_grouped_external_direct_cache_key(plan, args),
        *(
            _tcgen05_grouped_tensor_cache_key("n_sizes", n_sizes, include_version=True)
            if n_sizes is not None
            else ()
        ),
        *(
            _tcgen05_grouped_tensor_cache_key("k_sizes", k_sizes, include_version=True)
            if k_sizes is not None
            else ()
        ),
    )


def _append_tcgen05_grouped_static_mutation_guards(
    key: list[object],
    cute_kernel: object,
    args: tuple[object, ...],
) -> None:
    for plan in _tcgen05_grouped_static_plans(cute_kernel):
        if _tcgen05_grouped_device_split_sizes(plan):
            continue
        for label, index in (
            ("layout", _plan_int_value(plan, "layout_idx")),
            ("n_sizes", plan.get("n_sizes_idx")),
            ("k_sizes", plan.get("k_sizes_idx")),
        ):
            if not (
                isinstance(index, int)
                and index < len(args)
                and isinstance(args[index], torch.Tensor)
            ):
                continue
            tensor = args[index]
            assert isinstance(tensor, torch.Tensor)
            key.append(
                (
                    f"tcgen05_grouped_static_{label}",
                    index,
                    id(tensor),
                    *_tcgen05_grouped_tensor_mutation_key(tensor),
                )
            )


def _tcgen05_grouped_static_metadata_cache_entry(
    cute_kernel: object,
    cache_key: tuple[object, ...],
    layout: torch.Tensor,
    n_sizes: torch.Tensor | None,
    k_sizes: torch.Tensor | None = None,
) -> _Tcgen05GroupedStaticMetadataCacheEntry | None:
    cache = kernel_cache(cute_kernel, "_helion_tcgen05_grouped_static_metadata_cache")
    cached = cache.get(cache_key)
    if cached is None or not cached.matches(layout, n_sizes, k_sizes):
        return None
    mark_newest(cache, cache_key)
    return cached


def _build_tcgen05_grouped_static_metadata(
    cute_kernel: object,
    plan: dict[str, object],
    args: tuple[object, ...],
) -> _Tcgen05GroupedStaticMetadataCacheEntry:
    layout = _tcgen05_grouped_static_layout_arg(plan, args)
    _validate_tcgen05_grouped_tensor_devices(layout, args)
    _validate_tcgen05_grouped_fixed_tensormaps(cute_kernel, plan, args)
    n_sizes_arg = _tcgen05_grouped_static_size_arg(plan, args, "n_sizes")
    k_sizes_arg = _tcgen05_grouped_static_size_arg(plan, args, "k_sizes")
    cache_key = _tcgen05_grouped_static_metadata_cache_key(
        cute_kernel,
        plan,
        layout,
        n_sizes_arg,
        k_sizes_arg,
        args,
    )
    cache = kernel_cache(cute_kernel, "_helion_tcgen05_grouped_static_metadata_cache")
    cached = _tcgen05_grouped_static_metadata_cache_entry(
        cute_kernel,
        cache_key,
        layout,
        n_sizes_arg,
        k_sizes_arg,
    )
    if cached is not None:
        return cached
    if _cuda_stream_capture_context(layout.device)[1] is not None:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped scheduler metadata is not cached for this layout; "
            "call the kernel once with the final grouped metadata values before "
            "CUDA graph capture",
        )

    group_count = _plan_int_value(plan, "group_count")
    bm = _plan_int_value(plan, "bm")
    bn = _plan_int_value(plan, "bn")
    bk = _plan_int_value(plan, "bk")
    worklist_nm = _tcgen05_plan_orientation(plan) == "nm"
    n_size = _plan_int_value(plan, "n_size")
    k_total_size = _plan_int_value(plan, "k_total_size")
    if worklist_nm:
        worklist_m_tile = _plan_int_value(plan, "source_m_tile")
        if worklist_m_tile not in TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 N,M worklist scheduler requires a validated source M tile",
            )
        scheduler_bm = bm
        scheduler_bn = worklist_m_tile
    else:
        worklist_m_tile = scheduler_bm = bm
        scheduler_bn = bn
    scheduler_mode = _tcgen05_grouped_scheduler_mode(plan)
    runtime_direct_tile_table = scheduler_mode in (
        Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
        Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
    )
    dynamic_ab_tensormaps = bool(plan.get("dynamic_ab_tensormaps"))
    dynamic_d_tensormap = bool(plan.get("dynamic_d_tensormap"))
    fixed_tensormaps = bool(plan.get("fixed_tensormaps"))
    direct_pointer_metadata = bool(plan.get("direct_pointer_metadata"))
    external_direct_metadata = _tcgen05_grouped_external_direct_metadata_args(
        plan,
        args,
    )
    worklist_metadata = bool(plan.get("worklist_metadata"))
    m_tail_preserve = bool(plan.get("m_tail_preserve"))
    n_tail_preserve = bool(plan.get("n_tail_preserve"))
    if worklist_nm and not worklist_metadata:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 N,M orientation requires grouped worklist metadata"
        )
    if dynamic_ab_tensormaps and bk != 64 and not (worklist_nm and bk == 128):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps are validated only for "
            "BK64, or BK128 on the N,M worklist path",
        )
    direct_lhs: torch.Tensor | None = None
    direct_rhs: torch.Tensor | None = None
    direct_d: torch.Tensor | None = None
    if direct_pointer_metadata:
        if not dynamic_ab_tensormaps or not bool(plan.get("dynamic_d_tensormap")):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped direct pointer metadata requires dynamic A/B "
                "and D TensorMaps",
            )
        if worklist_nm:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped direct pointer metadata supports only the "
                "default M,N TensorMap orientation",
            )
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, args)
        direct_lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
        direct_rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
        direct_d = _tcgen05_grouped_direct_d_tensor_arg(cute_kernel, plan, args)
        _validate_tcgen05_grouped_direct_d_tensormap(direct_d)
    if worklist_nm:
        if (
            n_size <= 0
            or n_size % TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[2] != 0
            or k_total_size % bk != 0
        ):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 N,M worklist scheduler requires output N "
                "divisible by 32 and K divisible by the CTA K tile",
            )
    elif n_size % bn != 0 or k_total_size % bk != 0:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped scheduler requires common N/K dimensions divisible "
            "by the CTA tile",
        )
    if worklist_nm and not (
        (
            dynamic_ab_tensormaps
            and _tcgen05_grouped_dynamic_ab_tensormap_rank(plan) == 2
            and dynamic_d_tensormap
            and not fixed_tensormaps
        )
        or (
            fixed_tensormaps
            and not dynamic_ab_tensormaps
            and not dynamic_d_tensormap
            and _tcgen05_grouped_dynamic_ab_tensormap_rank(plan) == 2
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 N,M worklist metadata requires either rank-2 dynamic "
            "per-group A/B/D TensorMaps or fixed full-allocation A/B/D "
            "TensorMaps",
        )
    n_sizes_values: list[int] | None = None
    if n_sizes_arg is not None:
        if int(n_sizes_arg.numel()) != group_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler n_sizes length must match group count",
            )
        n_sizes_values = [int(value) for value in n_sizes_arg.detach().cpu().tolist()]
    k_sizes_values: list[int] | None = None
    if k_sizes_arg is not None:
        if int(k_sizes_arg.numel()) != group_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler k_sizes length must match group count",
            )
        k_sizes_values = [int(value) for value in k_sizes_arg.detach().cpu().tolist()]
    if dynamic_ab_tensormaps and k_sizes_values is None and not worklist_metadata:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped dynamic A/B TensorMaps require exact per-group k_sizes",
        )

    starts: list[int] = []
    sizes: list[int] = []
    has_m_tail = False
    real_groups: list[int] | None = [] if worklist_metadata else None
    worklist_rows: list[list[int]] | None = None
    if worklist_metadata:
        if int(layout.size(0)) != group_count:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped worklist scheduler row count must match group count",
            )
        if n_sizes_values is not None or k_sizes_values is not None:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped worklist scheduler uses common N/K sizes",
            )
        lhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "lhs_idx", "A")
        rhs = _tcgen05_grouped_dynamic_ab_tensor_arg(plan, args, "rhs_idx", "B")
        worklist_rows = cast("list[list[int]]", layout.detach().cpu().tolist())
        _validate_tcgen05_grouped_worklist_nm(plan, args, worklist_rows)
        for row in worklist_rows:
            real_group, start, valid_m, reserved_or_store_m = (
                int(value) for value in row
            )
            if worklist_nm:
                aligned_m = reserved_or_store_m
                starts.append(start)
                sizes.append(aligned_m)
                assert real_groups is not None
                real_groups.append(real_group)
                continue
            if reserved_or_store_m != 0:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped worklist scheduler requires reserved "
                    "metadata column to be zero",
                )
            if real_group < 0 or real_group >= int(rhs.size(0)):
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped worklist scheduler real group id is "
                    "outside B_grouped",
                )
            if start < 0 or valid_m <= 0 or valid_m > worklist_m_tile:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped worklist scheduler requires each row to "
                    "describe one CTA-M tile",
                )
            if start + valid_m > int(lhs.size(0)):
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped worklist scheduler row exceeds A extent",
                )
            starts.append(start)
            sizes.append(valid_m)
            assert real_groups is not None
            real_groups.append(real_group)
    else:
        layout_values = [int(value) for value in layout.detach().cpu().tolist()]
        cursor = 0
        for expected_group in range(group_count):
            if m_tail_preserve and expected_group > 0:
                next_m_boundary = ((cursor + bm - 1) // bm) * bm
                while (
                    cursor < len(layout_values)
                    and cursor < next_m_boundary
                    and layout_values[cursor] < 0
                ):
                    cursor += 1
                if cursor != next_m_boundary or (
                    cursor < len(layout_values) and layout_values[cursor] < 0
                ):
                    raise exc.BackendUnsupported(
                        "cute",
                        "tcgen05 grouped scheduler requires interior M-tail padding "
                        "to end at the next CTA M tile boundary",
                    )
            if cursor >= len(layout_values) or layout_values[cursor] != expected_group:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped scheduler requires ordered complete groups "
                    "without row holes or skipped group indices",
                )
            start = cursor
            while (
                cursor < len(layout_values) and layout_values[cursor] == expected_group
            ):
                cursor += 1
            actual_m = cursor - start
            if start % bm != 0:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped scheduler requires each group start to be "
                    "divisible by the CTA M tile",
                )
            if actual_m % bm != 0 and not m_tail_preserve:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped scheduler requires each group M size to be "
                    "divisible by the CTA M tile unless the source store proves "
                    "grouped M-tail preservation",
                )
            has_m_tail = has_m_tail or actual_m % bm != 0
            starts.append(start)
            sizes.append(actual_m)
        if cursor != len(layout_values):
            if m_tail_preserve and all(value < 0 for value in layout_values[cursor:]):
                cursor = len(layout_values)
        if cursor != len(layout_values):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler requires layout rows to end after the "
                "last ordered group",
            )

    if not any(sizes):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped scheduler does not launch an all-empty worklist; "
            "all groups are empty, so the caller must skip the GEMM invocation",
        )

    problem_sizes = []
    total_clusters = 0
    has_n_tail = False
    # The largest index, among the weights' groups, of the groups that have
    # rows (the device multiplies it by the weights' group stride).
    source_last_group = 0
    # The rows and columns of D that the schedule reaches (the device sizes
    # each group's D TensorMap by the group, not by the destination), and
    # the last row at which a group starts (the device multiplies a group's
    # first row by D's row stride).
    destination_rows = destination_columns = destination_last_start = 0
    # The largest K of those groups: with the widest group, what the
    # schedule reaches of each row of A and of each group's weights.
    source_k = 0
    for group_idx, actual_m in enumerate(sizes):
        group_n = n_size if n_sizes_values is None else n_sizes_values[group_idx]
        group_k = k_total_size if k_sizes_values is None else k_sizes_values[group_idx]
        if group_n <= 0 or group_n > n_size:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler requires each per-group N size to be "
                "positive and within the output N extent",
            )
        if group_k <= 0 or group_k > k_total_size:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler requires each per-group K size to be "
                "positive and within the padded K extent",
            )
        if worklist_nm:
            if group_n % TCGEN05_GROUPED_WORKLIST_STORE_SHAPE[2] != 0:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 N,M worklist scheduler requires each "
                    "per-group output N size to be divisible by 32",
                )
            has_n_tail = has_n_tail or group_n % scheduler_bm != 0
        else:
            if group_n % bn != 0 and not n_tail_preserve:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped scheduler requires each per-group N size to be "
                    "divisible by the CTA N tile unless the source store proves "
                    "grouped N-tail preservation",
                )
            has_n_tail = has_n_tail or group_n % bn != 0
        if group_k % bk != 0 and not (dynamic_ab_tensormaps and group_k % 16 == 0):
            if dynamic_ab_tensormaps:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped dynamic A/B TensorMaps require each "
                    "per-group K size to be a multiple of 16",
                )
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped scheduler requires each per-group K size to be "
                "divisible by the CTA K tile",
            )
        if actual_m > 0:
            source_last_group = max(
                source_last_group,
                group_idx if real_groups is None else real_groups[group_idx],
            )
            destination_rows = max(destination_rows, starts[group_idx] + actual_m)
            destination_columns = max(destination_columns, group_n)
            destination_last_start = max(destination_last_start, starts[group_idx])
            source_k = max(source_k, group_k)
        if worklist_nm:
            problem_sizes.append((group_n, actual_m, group_k, 1))
            total_clusters += ((group_n + scheduler_bm - 1) // scheduler_bm) * (
                (actual_m + scheduler_bn - 1) // scheduler_bn
            )
        else:
            problem_sizes.append((actual_m, group_n, group_k, 1))
            total_clusters += ((actual_m + bm - 1) // bm) * ((group_n + bn - 1) // bn)
    if total_clusters <= 0:
        raise exc.BackendUnsupported(
            "cute", "tcgen05 grouped scheduler found zero work clusters"
        )
    if scheduler_mode is Tcgen05GroupedSchedulerMode.RUNTIME_CLC:
        _validate_tcgen05_grouped_runtime_direct_clc_grid(total_clusters)
    expected_has_m_tail = plan.get("grouped_static_has_m_tail")
    if isinstance(expected_has_m_tail, bool) and has_m_tail != expected_has_m_tail:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped M-tail specialization does not match the current "
            "layout metadata; rebind and prewarm the grouped kernel with the "
            "final metadata before launch or CUDA graph capture",
        )
    expected_has_n_tail = plan.get("grouped_static_has_n_tail")
    if isinstance(expected_has_n_tail, bool) and has_n_tail != expected_has_n_tail:
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 grouped N-tail specialization does not match the current "
            "n_sizes metadata; rebind and prewarm the grouped kernel with the "
            "final metadata before launch or CUDA graph capture",
        )
    if (expected_shapes := plan.get("static_problem_shapes")) is not None:
        actual_shapes = tuple(
            (problem_m, problem_n, problem_k)
            for problem_m, problem_n, problem_k, _batch in problem_sizes
        )
        if actual_shapes != expected_shapes:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped static problem-shape specialization does not "
                "match the current layout/n_sizes/k_sizes metadata; expected "
                f"{expected_shapes!r}, got {actual_shapes!r}; rebind and prewarm "
                "with the final grouped shapes before launch or CUDA graph capture",
            )

    device = layout.device
    direct_pointers_tensor: torch.Tensor | None = None
    direct_strides_tensor: torch.Tensor | None = None
    if direct_pointer_metadata:
        assert direct_lhs is not None
        assert direct_rhs is not None
        assert direct_d is not None
        if external_direct_metadata is not None:
            direct_pointers_tensor, direct_strides_tensor = external_direct_metadata
            if direct_pointers_tensor.device != device:
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped external direct metadata must be on the "
                    "grouped scheduler metadata device",
                )
            if tuple(int(size) for size in direct_pointers_tensor.shape) != (
                len(sizes),
                3,
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped external direct pointer metadata must have "
                    "shape [metadata_rows, 3]",
                )
            if tuple(int(size) for size in direct_strides_tensor.shape) != (
                len(sizes),
                3,
                2,
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    "tcgen05 grouped external direct stride metadata must have "
                    "shape [metadata_rows, 3, 2]",
                )
        else:
            direct_pointer_rows: list[tuple[int, int, int]] = []
            direct_stride_rows: list[
                tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
            ] = []
            for metadata_idx, (start, actual_m) in enumerate(
                zip(starts, sizes, strict=True)
            ):
                real_group = (
                    real_groups[metadata_idx]
                    if real_groups is not None
                    else metadata_idx
                )
                group_n = (
                    n_size if n_sizes_values is None else n_sizes_values[metadata_idx]
                )
                group_k = (
                    k_total_size
                    if k_sizes_values is None
                    else k_sizes_values[metadata_idx]
                )
                if start + actual_m > int(direct_lhs.size(0)) or group_k > int(
                    direct_lhs.size(1)
                ):
                    raise exc.BackendUnsupported(
                        "cute",
                        "tcgen05 grouped direct pointer metadata A segment exceeds "
                        "the source extent",
                    )
                if start + actual_m > int(direct_d.size(0)) or group_n > int(
                    direct_d.size(1)
                ):
                    raise exc.BackendUnsupported(
                        "cute",
                        "tcgen05 grouped direct pointer metadata D segment exceeds "
                        "the output extent",
                    )
                if real_group < 0 or real_group >= int(direct_rhs.size(0)):
                    raise exc.BackendUnsupported(
                        "cute",
                        "tcgen05 grouped direct pointer metadata B group is out "
                        "of range",
                    )
                if group_n > int(direct_rhs.size(1)) or group_k > int(
                    direct_rhs.size(2)
                ):
                    raise exc.BackendUnsupported(
                        "cute",
                        "tcgen05 grouped direct pointer metadata B segment exceeds "
                        "the grouped B extent",
                    )
                direct_pointer_rows.append(
                    (
                        int(direct_lhs.data_ptr())
                        + start * int(direct_lhs.stride(0)) * direct_lhs.element_size(),
                        int(direct_rhs.data_ptr())
                        + real_group
                        * int(direct_rhs.stride(0))
                        * direct_rhs.element_size(),
                        int(direct_d.data_ptr())
                        + start * int(direct_d.stride(0)) * direct_d.element_size(),
                    )
                )
                direct_stride_rows.append(
                    (
                        (int(direct_lhs.stride(0)), int(direct_lhs.stride(1))),
                        (int(direct_rhs.stride(1)), int(direct_rhs.stride(2))),
                        (int(direct_d.stride(0)), int(direct_d.stride(1))),
                    )
                )
            direct_pointers_tensor = torch.tensor(
                direct_pointer_rows, dtype=torch.int64, device=device
            )
            direct_strides_tensor = torch.tensor(
                direct_stride_rows, dtype=torch.int32, device=device
            )
    problem_tensor: torch.Tensor | None = None
    starts_tensor: torch.Tensor | None = None
    real_groups_tensor: torch.Tensor | None = None
    if not runtime_direct_tile_table:
        problem_tensor = torch.tensor(problem_sizes, dtype=torch.int32, device=device)
        starts_tensor = torch.tensor(starts, dtype=torch.int32, device=device)
        if real_groups is not None:
            real_groups_tensor = torch.tensor(
                real_groups, dtype=torch.int32, device=device
            )
    runtime_tile_records_tensor: torch.Tensor | None = None
    if runtime_direct_tile_table:
        if not worklist_nm or worklist_rows is None:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped runtime tile tables require N,M worklist metadata",
            )
        l2_swizzle_size = _plan_int_value(plan, "l2_swizzle_size")
        runtime_tile_records = _tcgen05_grouped_runtime_nm_tile_records(
            worklist_rows,
            problem_sizes,
            source_tile_m=worklist_m_tile,
            source_tile_n=scheduler_bm,
            l2_swizzle_size=l2_swizzle_size,
        )
        if len(runtime_tile_records) != total_clusters:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 runtime N,M tile table row count does not match "
                "the grouped launch cluster count",
            )
        if (
            runtime_tile_records.ndim != 2
            or runtime_tile_records.size(1) != TCGEN05_GROUPED_RUNTIME_TILE_FIELD_COUNT
        ):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 runtime N,M tile table does not match the shared field schema",
            )
        runtime_tile_records_tensor = runtime_tile_records.to(device=device)
    result = _Tcgen05GroupedStaticMetadataResult(
        problem_sizes=problem_tensor,
        starts=starts_tensor,
        total_clusters=total_clusters,
        real_groups=real_groups_tensor,
        runtime_tile_records=runtime_tile_records_tensor,
        direct_pointers=direct_pointers_tensor,
        direct_strides=direct_strides_tensor,
        source_last_group=source_last_group,
        destination_rows=destination_rows,
        destination_columns=destination_columns,
        destination_last_start=destination_last_start,
        source_k=source_k,
    )
    entry = _Tcgen05GroupedStaticMetadataCacheEntry(
        layout_ref=weakref.ref(layout),
        n_sizes_ref=weakref.ref(n_sizes_arg) if n_sizes_arg is not None else None,
        k_sizes_ref=weakref.ref(k_sizes_arg) if k_sizes_arg is not None else None,
        has_m_tail=has_m_tail,
        has_n_tail=has_n_tail,
        result=result,
    )
    cache[cache_key] = entry
    mark_newest(cache, cache_key)
    drop_oldest(cache, _TCGEN05_GROUPED_STATIC_METADATA_CACHE_LIMIT)
    return entry


def _cute_arg_signature(
    cute_kernel: object, args: tuple[object, ...], *, validate: bool = True
) -> ArgSignature:
    """The per-argument facts of a launch (``arg_signature.ArgSignature``),
    built through the launcher's seams: the kernel's Constexpr flags and the
    CUDA-tensor check tests patch on this module.  The fast relaunch probe
    declines non-CUDA tensors itself (``validate=False``)."""
    return ArgSignature.build(
        args,
        _cute_kernel_param_is_constexpr(cute_kernel),
        _validate_cute_launcher_tensor if validate else _accept_launcher_tensor,
        cute_kernel,
    )


def _accept_launcher_tensor(tensor: torch.Tensor) -> None:
    """The no-op tensor check of callers that decline non-CUDA tensors."""


def _cute_launch_arg_cache_key(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    *,
    dynamic_tensormap_contexts: tuple[_CuteGroupedLaunchContext, ...] | None = None,
    signature: ArgSignature | None = None,
) -> tuple[object, ...]:
    if signature is None:
        signature = _cute_arg_signature(cute_kernel, args)
    key: list[object] = [len(args), grid, _cute_bake_tensor_shapes_guard(cute_kernel)]
    if _cute_stream_workspace_plan_present(cute_kernel):
        # The workspace pointer in the launch arguments is cached per
        # (stream, capture) (``_tcgen05_split_k_workspace``,
        # ``_tcgen05_side_k_stats_workspace``, ``_mma_dag_fixup_workspace``):
        # a launch on another stream must not reuse the arguments that hold
        # this stream's workspace, where its partials and counters would mix
        # with this stream's, nor a captured graph the arguments of an eager
        # launch.
        device = next(
            (arg.device for arg in args if isinstance(arg, torch.Tensor)), None
        )
        if device is not None:
            key.append(("workspace_context", *_cuda_stream_capture_context(device)))
    if dynamic_tensormap_contexts is None:
        dynamic_tensormap_contexts = _cute_dynamic_tensormap_contexts(cute_kernel, args)
    if dynamic_tensormap_contexts:
        key.append(("dynamic_tensormap_contexts", dynamic_tensormap_contexts))
    key.extend(signature.cache_key_entries())
    _append_tcgen05_grouped_static_mutation_guards(key, cute_kernel, args)
    return tuple(key)


def _retain_cute_capture_owned_launch_tensors(
    cute_kernel: object,
    *,
    grouped_launch_contexts: tuple[_CuteGroupedLaunchContext, ...],
    owned_tensors: tuple[torch.Tensor, ...],
) -> None:
    """Keep raw-pointer launch tensors alive for captured graph replays."""
    if not owned_tensors:
        return
    contexts = list(grouped_launch_contexts)
    contexts_by_device = {
        (context[0], context[1]): context for context in grouped_launch_contexts
    }
    # Grouped tcgen05 plans already contribute their stream/capture context.
    # Other launcher-owned allocations (notably KDA's raw TensorMap descriptor
    # storage) have no grouped plan, so derive the missing contexts from the
    # tensors whose pointers the captured launch embeds.
    for tensor in owned_tensors:
        device_key = (tensor.device.type, tensor.device.index)
        if device_key in contexts_by_device:
            continue
        stream_handle, capture_id = _cuda_stream_capture_context(tensor.device)
        context = (*device_key, stream_handle, capture_id)
        contexts_by_device[device_key] = context
        contexts.append(context)
    capture_contexts = tuple(context for context in contexts if context[3] is not None)
    if not capture_contexts:
        return
    cache = cast(
        "dict[tuple[_CuteGroupedLaunchContext, ...], dict[int, torch.Tensor]]",
        cast("Any", cute_kernel).__dict__.setdefault(
            "_helion_cute_capture_owned_launch_tensors", {}
        ),
    )
    capture_tensors = cache.setdefault(capture_contexts, {})
    for tensor in owned_tensors:
        capture_tensors[id(tensor)] = tensor
    _track_cute_cuda_graph_cache_entry(
        cute_kernel,
        "_helion_cute_capture_owned_launch_tensors",
        capture_contexts,
        capture_tensors,
        owned_tensors,
        cast("int", capture_contexts[0][3]),
    )


def _record_cute_owned_launch_tensors(
    owned_tensors: tuple[torch.Tensor, ...],
) -> None:
    """Associate raw-pointer launch tensors with their current CUDA streams."""
    streams: dict[tuple[str, int | None], torch.cuda.Stream] = {}
    for tensor in owned_tensors:
        device_key = (tensor.device.type, tensor.device.index)
        stream = streams.get(device_key)
        if stream is None:
            stream = torch.cuda.current_stream(tensor.device)
            streams[device_key] = stream
        tensor.record_stream(stream)


def _build_cached_cute_schema_and_args(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    *,
    signature: ArgSignature | None = None,
) -> _CuteLaunchArgCacheEntry:
    if signature is None:
        signature = _cute_arg_signature(cute_kernel, args)
    dynamic_tensormap_contexts = _cute_dynamic_tensormap_contexts(cute_kernel, args)
    grouped_launch_contexts = _cute_grouped_launch_contexts(
        cute_kernel,
        args,
        dynamic_tensormap_contexts=dynamic_tensormap_contexts,
    )
    cache_key = _cute_launch_arg_cache_key(
        cute_kernel,
        args,
        grid,
        dynamic_tensormap_contexts=dynamic_tensormap_contexts,
        signature=signature,
    )
    cache = kernel_cache(cute_kernel, "_helion_cute_launch_arg_cache")
    cached = cache.get(cache_key)
    if cached is not None:
        if isinstance(
            cached, _CuteLaunchArgCacheEntry
        ) and _cute_grouped_static_metadata_matches(
            cached.grouped_static_metadata, cute_kernel, args
        ):
            mark_newest(cache, cache_key)
            _retain_cute_capture_owned_launch_tensors(
                cute_kernel,
                grouped_launch_contexts=grouped_launch_contexts,
                owned_tensors=cached.owned_tensors,
            )
            return cached
        cache.pop(cache_key, None)

    built = _build_cute_schema_and_args(cute_kernel, args, grid, signature=signature)
    cache[cache_key] = built
    if built.owned_tensors:
        _retain_cute_capture_owned_launch_tensors(
            cute_kernel,
            grouped_launch_contexts=grouped_launch_contexts,
            owned_tensors=built.owned_tensors,
        )
    drop_oldest(cache, _CUTE_LAUNCH_ARG_CACHE_LIMIT)
    return built


def _build_cute_schema_and_args(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    bake_tensor_shapes: bool = True,
    *,
    signature: ArgSignature | None = None,
    runtime_layouts: Collection[int] = (),
) -> _CuteLaunchArgCacheEntry:
    # ``runtime_layouts``: the positions of tensor arguments whose layouts the
    # schema keeps runtime values whatever the kernel bakes, for a launch
    # compiled once for many sizes of them (the ahead-of-time C export of a
    # kernel with a runtime size, ``_c_export_dynamic``).
    # NOTE: the returned launch args deliberately EXCLUDE the CUDA stream. The
    # stream is the only launch arg that is not a pure function of
    # (grid, tensor metadata, scalars), so it must not be baked into the cached
    # args — the caller appends a freshly sampled ``_cute_current_stream()`` on
    # every launch (see ``default_cute_launcher``). Caching the stream would
    # break CUDA graph capture (empty-graph / no-op replay).
    gmem_space, make_ptr_obj, _current_stream_obj = _get_cute_launcher_imports()
    make_ptr = cast("Any", make_ptr_obj)
    if signature is None:
        signature = _cute_arg_signature(cute_kernel, args)
    descriptor = cute_launch_descriptor(cute_kernel)
    # Every launch that is marshalled, in front of the validations that this
    # function makes of its plans: a kernel's MMA, its shared-memory tiles
    # and its TensorMaps, and the raw warp TF32 kernel's copies, are of the
    # element types they were compiled for, whatever the tensors of the
    # launch hold. The layout of a grouped plan with a dynamic, non-immutable
    # A/B TensorMap, a dynamic D TensorMap, or neither is validated earlier,
    # where the launch's cache key is built. That of a plan with immutable
    # A/B TensorMaps and no dynamic D TensorMap, such as the bounded output
    # shift, is validated in this function, after the comparison.
    _validate_compiled_dtypes(cute_kernel, args)
    # Universal MMA needs runtime tensor layouts for its SMEM-load guards.
    # Full-tile and TMA-clipped partial-tile tcgen05 wrapper schemas are
    # specialized by problem shape and stride, while hybrid TMA+SIMT-fringe and
    # other unbaked partial-tile paths keep runtime tensor layouts.
    if bake_tensor_shapes:
        if not _cute_bake_tensor_shapes_guard(cute_kernel):
            bake_tensor_shapes = False
    schema: list[tuple[object, ...]] = []
    launch_args: list[object] = []
    for fact in signature.entries:
        if isinstance(fact, ScalarArgFact):
            schema.append(fact.schema_entry())
            if not fact.is_constexpr:
                launch_args.append(fact.value)
            continue
        launch_args.append(
            make_ptr(
                cast("Any", _torch_dtype_to_cutlass(fact.dtype)),
                fact.data_ptr,
                gmem_space,
                assumed_align=fact.alignment,
            )
        )
        # Bake the shape / stride tuple into the schema key.  The generated
        # wrapper substitutes literal Int values for each dimension, so the
        # CuTe DSL sees a fully static tensor layout and the per-load offset
        # arithmetic collapses to constant strides — typically a 2-3x
        # reduction in ``smsp__inst_executed`` for reduction kernels where
        # the inner loop is dominated by stride multiplies.  Zero-sized
        # tensors keep the runtime-shape path (``TensorArgFact.bakes``).
        bake = bake_tensor_shapes and fact.bakes() and fact.index not in runtime_layouts
        schema.append(fact.schema_entry(bake))
        if not bake:
            _ndim, sizes_t, strides_t = fact.layout()
            launch_args.extend(sizes_t)
            launch_args.extend(strides_t)

    # The static TensorMaps of the dense tcgen05 plans.  A key that bakes a
    # tensor's layout is asked by the wrapper's emitter, once for the launches
    # it serves; a wrapper whose key keeps the layout a runtime value serves
    # every layout, so the live tensors are asked here: once for each set of
    # tensors, since the launch-argument cache and the relaunch tiers reuse
    # only what passed, under guards that hold every fact the rule reads.
    # Here each stride reaches the wrapper as given, a dimension of one
    # element's too, so every stride is asked, as the bind's proof asks it.
    for tensor_map in descriptor.static_tensor_maps:
        if not _cute_schema_bakes_layout(schema[tensor_map.index]):
            fact = signature.entries[tensor_map.index]
            assert isinstance(fact, TensorArgFact)
            tensor_map.refuse_unless_described(
                fact.alignment, fact.layout_facts(), baked=False
            )

    owned_tensors: list[torch.Tensor] = []
    exchange_workspaces: list[_CuteExchangeWorkspaceArg] = []
    grouped_static_metadata: list[_Tcgen05GroupedStaticMetadataCacheEntry] = []

    def append_wrapper_tensor(
        name: str,
        tensor: torch.Tensor,
        *,
        owned: bool = False,
        runtime_leading_extent: bool = False,
    ) -> None:
        _validate_cute_launcher_tensor(tensor)
        sizes = tuple(int(tensor.size(d)) for d in range(tensor.ndim))
        strides = tuple(int(tensor.stride(d)) for d in range(tensor.ndim))
        data_ptr = int(tensor.data_ptr())
        alignment = _cute_pointer_alignment(data_ptr)
        launch_args.append(
            make_ptr(
                cast("Any", _torch_dtype_to_cutlass(tensor.dtype)),
                data_ptr,
                gmem_space,
                assumed_align=alignment,
            )
        )
        if runtime_leading_extent:
            schema.append(
                _cute_schema_with_pointer_alignment(
                    (
                        "wrapper_tensor_runtime_leading_extent",
                        name,
                        str(tensor.dtype),
                        tensor.ndim,
                        sizes[1:],
                        strides,
                    ),
                    alignment,
                )
            )
            launch_args.append(sizes[0])
        else:
            schema.append(
                _cute_schema_with_pointer_alignment(
                    (
                        "wrapper_tensor",
                        name,
                        str(tensor.dtype),
                        tensor.ndim,
                        sizes,
                        strides,
                    ),
                    alignment,
                )
            )
        if owned:
            owned_tensors.append(tensor)

    def append_grouped_tensormap_workspace(
        plan: dict[str, object],
        layout: torch.Tensor,
        schedule: tuple[int, int, int] | None = None,
    ) -> None:
        workspace_name: str | None = None
        tensormap_count = 0
        # The output behind the kernel's one descriptor: a device worklist is
        # asked more of it than its descriptor's validation asks, behind the
        # validations that were there, so that their refusals keep their texts.
        descriptor_output = _tcgen05_grouped_descriptor_output(cute_kernel, args)
        if plan.get("bounded_output_shift") is True:
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(
                plan, args, descriptor.plans
            )
            _validate_tcgen05_grouped_descriptor_output(plan, descriptor_output)
            return
        if bool(plan.get("dynamic_ab_tensormaps")):
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(
                plan, args, descriptor.plans
            )
            workspace_name = _plan_str_value(plan, "ab_tensormaps_arg")
            tensormap_count = (
                (4 if bool(plan.get("dynamic_d_tensormap")) else 3)
                if bool(plan.get("grouped_dual_b_1cta"))
                else (3 if bool(plan.get("dynamic_d_tensormap")) else 2)
            )
        elif bool(plan.get("dynamic_d_tensormap")):
            workspace_name = _plan_str_value(plan, "d_tensormaps_arg")
            tensormap_count = 1
        _validate_tcgen05_grouped_dynamic_d_tensormap(cute_kernel, plan, args, schedule)
        _validate_tcgen05_grouped_descriptor_output(plan, descriptor_output)
        if workspace_name is not None:
            min_rows: int | None = None
            if plan.get("grouped_mailbox_clc"):
                min_rows = (
                    _plan_int_value(plan, "cluster_m")
                    * _plan_int_value(plan, "cluster_n")
                    * _tcgen05_grouped_device_split_total_clusters(plan)
                )
            workspace = _tcgen05_grouped_dynamic_tensormap_workspace(
                cute_kernel,
                device=layout.device,
                tensormap_count=tensormap_count,
                num_sm_multiplier=cast("int", plan.get("num_sm_multiplier", 1)),
                min_workspace_rows=min_rows,
            )
            append_wrapper_tensor(workspace_name, workspace, owned=True)

    for plan in _tcgen05_grouped_static_plans(cute_kernel):
        layout = _tcgen05_grouped_static_layout_arg(plan, args)
        _validate_tcgen05_grouped_program_tensors(
            plan, args, layout, descriptor.alias_plan
        )
        if _tcgen05_grouped_device_split_sizes(plan):
            _validate_tcgen05_grouped_tensor_devices(layout, args)
            _validate_tcgen05_grouped_device_split_sizes(plan, layout)
            append_grouped_tensormap_workspace(plan, layout)
            # (a group of a device layout may start at any of the plan's rows
            # and be any of its groups; a ragged-K plan's are the packed
            # template's, and the base of its kernel's maps, the same for
            # every group, lies in an operand's first row, from where the
            # kernel reaches the operand's last one: the rows the plan names
            # for each operand, left and right)
            ragged_k_rows = cast("tuple[int, int] | None", plan.get("ragged_k_rows"))
            _validate_tcgen05_grouped_dynamic_ab_base_offsets(
                cute_kernel,
                plan,
                args,
                _plan_int_value(plan, "m_size") - 1
                if ragged_k_rows is None
                else ragged_k_rows[0] - 1,
                _plan_int_value(plan, "group_count") - 1
                if ragged_k_rows is None
                else ragged_k_rows[1] - 1,
            )
            total_name = _plan_str_value(plan, "total_clusters_arg")
            schema.append(("wrapper_host_scalar", total_name, "int"))
            launch_args.append(_tcgen05_grouped_device_split_total_clusters(plan))
            continue

        metadata_entry = _build_tcgen05_grouped_static_metadata(cute_kernel, plan, args)
        metadata_result = metadata_entry.result
        problem_tensor = metadata_result.problem_sizes
        starts_tensor = metadata_result.starts
        real_groups_tensor = metadata_result.real_groups
        runtime_tile_records_tensor = metadata_result.runtime_tile_records
        direct_pointers_tensor = metadata_result.direct_pointers
        direct_strides_tensor = metadata_result.direct_strides
        total_clusters = metadata_result.total_clusters
        grouped_static_metadata.append(metadata_entry)
        if problem_tensor is not None and starts_tensor is not None:
            append_wrapper_tensor(
                _plan_str_value(plan, "problem_sizes_arg"), problem_tensor
            )
            append_wrapper_tensor(_plan_str_value(plan, "starts_arg"), starts_tensor)
        if real_groups_tensor is not None:
            append_wrapper_tensor(
                _plan_str_value(plan, "real_groups_arg"), real_groups_tensor
            )
        if runtime_tile_records_tensor is not None:
            append_wrapper_tensor(
                _plan_str_value(plan, "runtime_tile_records_arg"),
                runtime_tile_records_tensor,
                runtime_leading_extent=True,
            )
        # The metadata is cached by the layout tensors, D is not part of its
        # key: every launch's D is held to the rows and columns it reaches.
        append_grouped_tensormap_workspace(
            plan,
            layout,
            (
                metadata_result.destination_rows,
                metadata_result.destination_columns,
                metadata_result.destination_last_start,
            ),
        )
        # Nor are A and the weights of a static layout part of that key.
        _validate_tcgen05_grouped_static_layout_operands(
            plan,
            args,
            metadata_result.destination_rows,
            metadata_result.destination_columns,
            metadata_result.source_k,
        )
        if direct_pointers_tensor is not None and direct_strides_tensor is not None:
            append_wrapper_tensor(
                _plan_str_value(plan, "direct_pointers_arg"),
                direct_pointers_tensor,
            )
            append_wrapper_tensor(
                _plan_str_value(plan, "direct_strides_arg"),
                direct_strides_tensor,
            )
        _validate_tcgen05_grouped_dynamic_ab_base_offsets(
            cute_kernel,
            plan,
            args,
            metadata_result.destination_last_start,
            metadata_result.source_last_group,
        )
        total_name = _plan_str_value(plan, "total_clusters_arg")
        schema.append(("wrapper_host_scalar", total_name, "int"))
        launch_args.append(total_clusters)
        owned_tensors.extend(metadata_result.tensors())

    if descriptor.split_k_plan is not None:
        plan = descriptor.split_k_plan
        splits, tile_elems = (
            int(cast("int", plan["splits"])),
            int(cast("int", plan["tile_elems"])),
        )
        param = _plan_str_value(plan, "param")
        tiles = int(cast("int", plan["tiles"]))
        persistent = plan.get("persistent") is True
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        # The kernel baked the counter offset from its tile count: the flat
        # grid must be exactly that many tiles times the split (a persistent
        # grid walks the (tile, split) units through its scheduler).
        if (
            not tensor_args
            or splits <= 1
            or tile_elems <= 0
            or tiles <= 0
            or (not persistent and grid[0] != tiles * splits)
        ):
            raise exc.BackendUnsupported("cute", "invalid tcgen05 split-K launch")
        workspace = _tcgen05_split_k_workspace(
            cute_kernel,
            device=tensor_args[0].device,
            tiles=tiles,
            splits=splits,
            tile_elems=tile_elems,
            persistent=persistent,
        )
        schema.append(("wrapper_host_scalar", param, "int"))
        exchange_workspaces.append(
            _CuteExchangeWorkspaceArg(
                position=len(launch_args),
                tensor=workspace,
                zero_from=tiles * splits * tile_elems * 4,
            )
        )
        launch_args.append(int(workspace.data_ptr()))
        owned_tensors.append(workspace)

    if descriptor.merged_sync_plan is not None:
        plan = descriptor.merged_sync_plan
        param = _plan_str_value(plan, "param")
        num_slots = int(cast("int", plan["num_slots"]))
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        if not tensor_args or num_slots <= 0:
            raise exc.BackendUnsupported("cute", "invalid tcgen05 merged-sync launch")
        workspace = _tcgen05_merged_sync_workspace(
            cute_kernel,
            device=tensor_args[0].device,
            num_slots=num_slots,
        )
        schema.append(("wrapper_host_scalar", param, "int"))
        launch_args.append(int(workspace.data_ptr()))
        owned_tensors.append(workspace)

    if descriptor.side_k_stats_plan is not None:
        plan = descriptor.side_k_stats_plan
        slots = int(cast("int", plan["slots"]))
        rows_per_slot = int(cast("int", plan["rows_per_slot"]))
        n_posts = int(cast("int", plan["n_posts"]))
        raw_flags_off = plan.get("flags_byte_off")
        flags_byte_off = (
            int(cast("int", raw_flags_off)) if raw_flags_off is not None else None
        )
        param = _plan_str_value(plan, "param")
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        if not tensor_args or slots <= 0 or rows_per_slot <= 0 or n_posts <= 0:
            raise exc.BackendUnsupported("cute", "invalid tcgen05 side-K stats launch")
        workspace = _tcgen05_side_k_stats_workspace(
            cute_kernel,
            device=tensor_args[0].device,
            slots=slots,
            rows_per_slot=rows_per_slot,
            n_posts=n_posts,
            flags_byte_off=flags_byte_off,
        )
        schema.append(("wrapper_host_scalar", param, "int"))
        launch_args.append(int(workspace.data_ptr()))
        owned_tensors.append(workspace)

    if descriptor.fixup_plan is not None:
        plan = descriptor.fixup_plan
        tiles, rounds, slabs, rows = (
            int(cast("int", plan["tiles"])),
            int(cast("int", plan["rounds"])),
            int(cast("int", plan["slabs"])),
            int(cast("int", plan["rows"])),
        )
        param = _plan_str_value(plan, "param")
        tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
        if not tensor_args or tiles <= 0 or grid[0] % tiles:
            raise exc.BackendUnsupported("cute", "invalid mma_dag fixup launch")
        workspace = _mma_dag_fixup_workspace(
            cute_kernel,
            device=tensor_args[0].device,
            row_tiles=grid[0] // tiles,
            tiles=tiles,
            rounds=rounds,
            slabs=slabs,
            rows=rows,
            counters=int(cast("int", plan.get("counters", 1))),
        )
        schema.append(("wrapper_host_scalar", param, "int"))
        exchange_workspaces.append(
            _CuteExchangeWorkspaceArg(
                position=len(launch_args), tensor=workspace, zero_from=0
            )
        )
        launch_args.append(int(workspace.data_ptr()))
        owned_tensors.append(workspace)

    if descriptor.chunk_prepare_plan is not None:
        plan = descriptor.chunk_prepare_plan
        storage, descriptors = build_chunk_prepare_tensor_maps(plan, args)
        desc_args = plan.get("desc_args")
        if not isinstance(desc_args, (list, tuple)) or len(desc_args) != len(
            descriptors
        ):
            raise exc.BackendUnsupported(
                "cute", "invalid chunk-prepare descriptor arguments"
            )
        for name, address in zip(desc_args, descriptors, strict=True):
            if not isinstance(name, str):
                raise exc.BackendUnsupported(
                    "cute", "invalid chunk-prepare descriptor argument name"
                )
            schema.append(("wrapper_host_scalar", name, "int"))
            launch_args.append(address)
        owned_tensors.append(storage)

    if descriptor.chunk_recurrence_plan is not None:
        plan = descriptor.chunk_recurrence_plan
        storage, descriptors = build_chunk_recurrence_tensor_maps(plan, args)
        desc_args = plan.get("desc_args")
        if not isinstance(desc_args, (list, tuple)) or len(desc_args) != len(
            descriptors
        ):
            raise exc.BackendUnsupported(
                "cute", "invalid chunk-recurrence descriptor arguments"
            )
        for name, address in zip(desc_args, descriptors, strict=True):
            if not isinstance(name, str):
                raise exc.BackendUnsupported(
                    "cute", "invalid chunk-recurrence descriptor argument name"
                )
            schema.append(("wrapper_host_scalar", name, "int"))
            launch_args.append(address)
        owned_tensors.append(storage)

    if descriptor.sm100_recurrence_plan is not None:
        # Reuse the strict packed-workspace and alias checks while the SM100
        # path is brought up.  It constructs no raw descriptor storage here;
        # the nested CuTe host creates TensorMaps from the validated views.
        chunk_recurrence_tensor_map_specs(
            descriptor.sm100_recurrence_plan, args, validate_only=True
        )

    if descriptor.gdn_recurrence_plan is not None:
        # The nested CuTe host builds its TMA descriptors from the baked tensor
        # views, so the runtime tensors must match the compiled geometry.
        validate_gdn_recurrence_launch_args(descriptor.gdn_recurrence_plan, args)

    if descriptor.ragged_k_sm100_plan is not None:
        # The wrapped 4-D TMA descriptors require operands spanning the 128 KiB
        # large-allocation fetch window on every launch, not only at bind time.
        validate_ragged_k_sm100_launch_args(descriptor.ragged_k_sm100_plan, args)

    alias_guard = _mma_dag_alias_guard(cute_kernel, args)
    if alias_guard is not None:
        alias_guard.check(args)

    launch_args.extend(grid)
    # The stream is intentionally NOT appended here; it is sampled fresh per
    # launch by the caller so CUDA graph capture sees the capture stream.
    return _CuteLaunchArgCacheEntry(
        schema=tuple(schema),
        launch_args=tuple(launch_args),
        grouped_static_metadata=tuple(grouped_static_metadata),
        owned_tensors=tuple(owned_tensors),
        exchange_workspaces=tuple(exchange_workspaces),
    )


_CUTE_DSL_ARCH_CACHE: dict[int, str] = {}
_CUTE_MIN_CUDA_VERSION = "13"


def _require_cuda13_for_cute() -> None:
    from ..._compat import requires_cuda_version

    if not requires_cuda_version(_CUTE_MIN_CUDA_VERSION):
        raise exc.BackendUnsupported(
            "cute",
            f"requires CUDA >= {_CUTE_MIN_CUDA_VERSION} "
            f"(found torch.version.cuda={torch.version.cuda!r})",
        )


def _ensure_cute_dsl_arch_env(args: tuple[object, ...]) -> None:
    tensor_args = [arg for arg in args if isinstance(arg, torch.Tensor)]
    if tensor_args:
        device = tensor_args[0].device
        if device.type != "cuda":
            return
        device_index = device.index if device.index is not None else 0
    elif not torch.cuda.is_available():
        return
    else:
        device_index = torch.cuda.current_device()
    _require_cuda13_for_cute()
    desired = _CUTE_DSL_ARCH_CACHE.get(device_index)
    if desired is None:
        if tensor_args:
            major, minor = torch.cuda.get_device_capability(tensor_args[0].device)
        else:
            major, minor = torch.cuda.get_device_capability()
        # CUTLASS DSL distinguishes post-Hopper arch variants such as
        # sm_90a/sm_100a, while torch.cuda.get_device_capability() only
        # returns major/minor.
        suffix = "a" if major >= 9 else ""
        desired = f"sm_{major}{minor}{suffix}"
        _CUTE_DSL_ARCH_CACHE[device_index] = desired
    if os.environ.get("CUTE_DSL_ARCH") != desired:
        os.environ["CUTE_DSL_ARCH"] = desired


def _cute_last_launch_arg_guard(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    *,
    signature: ArgSignature | None = None,
) -> _CuteLastLaunchArgGuard:
    if signature is None:
        signature = _cute_arg_signature(cute_kernel, args)
    grouped_mutation_guards: list[_CuteLastGroupedMutationGuard] = []
    for plan in _tcgen05_grouped_static_plans(cute_kernel):
        if _tcgen05_grouped_device_split_sizes(plan):
            continue
        for index in (
            _plan_int_value(plan, "layout_idx"),
            plan.get("n_sizes_idx"),
            plan.get("k_sizes_idx"),
        ):
            if (
                isinstance(index, int)
                and index < len(args)
                and isinstance(args[index], torch.Tensor)
            ):
                tensor = args[index]
                assert isinstance(tensor, torch.Tensor)
                grouped_mutation_guards.append(
                    _CuteLastGroupedMutationGuard(
                        index=index,
                        tensor_id=id(tensor),
                        mutation_key=_tcgen05_grouped_tensor_mutation_key(tensor),
                    )
                )
    return _CuteLastLaunchArgGuard(
        arg_count=len(args),
        grid=grid,
        bake_tensor_shapes=_cute_bake_tensor_shapes_guard(cute_kernel),
        arg_guards=signature.guards(),
        grouped_mutation_guards=tuple(grouped_mutation_guards),
        grouped_launch_contexts=_cute_grouped_launch_contexts(cute_kernel, args),
    )


def _cute_maybe_build_fastpath(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
    launch: _CuteLaunchArgCacheEntry,
    compiled: object,
    *,
    signature: ArgSignature | None = None,
) -> None:
    """Build (once per kernel) the fast relaunch state after a successful
    slow-path launch, and start the kernel's table of states
    (``fast_relaunch.FastRelaunchTable``) with it.  ``False`` marks a
    permanent probe failure so the slow path is not re-probed on every call.
    The states of the kernel's other launch metadata are built by
    ``_cute_offer_marshalled``.

    Not under CUDA-graph capture: a fresh compile's first launch there would
    JIT the C-API twin (``capi_function``, tens of milliseconds) and load its
    library inside the capture.  The graph keeps the marshalled launch just
    issued and the state stays unset; the next eager launch that misses the
    last-launch cache (same-pointer calls keep hitting it) builds it.
    """
    if getattr(cast("Any", cute_kernel), _FASTPATH_ATTRIBUTE, None) is not None:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    state = _cute_build_fast_relaunch(
        cute_kernel,
        args,
        grid,
        block,
        compile_options,
        launch,
        compiled,
        signature=signature,
    )
    if state is None:
        devices = {arg.device for arg in args if isinstance(arg, torch.Tensor)}
        if len(devices) <= 1:
            setattr(cute_kernel, _FASTPATH_ATTRIBUTE, False)
        # (Else a later launch, with its tensors on one GPU, may have one.)
        return
    setattr(
        cute_kernel,
        _FASTPATHS_ATTRIBUTE,
        _CuteFastRelaunchTable(
            _FAST_RELAUNCH_STATE_LIMIT,
            _cute_launch_key(args, grid, block, compile_options),
            state,
        ),
    )
    setattr(cute_kernel, _FASTPATH_ATTRIBUTE, state)


def _cute_jits_capi_function(compiled: object) -> bool:
    """Whether a fast relaunch build for ``compiled`` would JIT its C-API
    twin (``CompiledCuteLauncher.capi_function``)."""
    return isinstance(compiled, _CompiledCuteLauncher) and compiled.jits_capi_function()


def _cute_offer_marshalled(
    cute_kernel: object,
    table: _CuteFastRelaunchTable,
    key: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
    weight: int,
) -> None:
    """Count a marshalled launch of metadata ``key`` that weighs ``weight``
    in the kernel's table of states, and build the metadata's state once its
    launches weigh ``BUILD_AFTER``, or ``BUILD_AFTER_JIT`` when the build
    would JIT the compiled wrapper's C-API twin (``FastRelaunchTable``).  The
    new state is kept, not made the kernel's current one: the launch it
    first serves finds it by its key.

    The state is built from the last-launch cache entry, which this launch
    set or was served by: one of another launch (another thread's) leaves
    the build to a later launch, as does a CUDA-graph capture (a build may
    JIT the C-API twin and load its library).  A metadata with a state, or
    one being built, builds none (``FastRelaunchTable.claim``); a build that
    raises gives its claim up (``FastRelaunchTable.settle``)."""
    count = table.count(key, weight)
    if count < table.BUILD_AFTER:
        return
    last = getattr(cast("Any", cute_kernel), _LAST_LAUNCH_CACHE_ATTRIBUTE, None)
    if last is None:
        return
    if count < table.BUILD_AFTER_JIT and _cute_jits_capi_function(last.compiled):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    entry = _cute_last_launch_cache_entry(
        cute_kernel, args, grid, block, compile_options
    )
    if entry is None or not table.claim(key):
        return
    state = None
    try:
        state = _cute_build_fast_relaunch(
            cute_kernel,
            args,
            grid,
            block,
            compile_options,
            entry.launch,
            entry.compiled,
            signature=_cute_arg_signature(cute_kernel, args, validate=False),
        )
    finally:
        table.settle(
            key, state, getattr(cast("Any", cute_kernel), _FASTPATH_ATTRIBUTE, None)
        )


def _cute_build_fast_relaunch(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
    launch: _CuteLaunchArgCacheEntry,
    compiled: object,
    *,
    signature: ArgSignature | None = None,
) -> _CuteFastRelaunch | None:
    if not isinstance(compiled, _CompiledCuteLauncher):
        return None
    if compiled._proven_grids is not None:
        # The packed executor may use a separately JIT-loaded C-API twin
        # (capi_function). Its CUfunction is not the one we probed. Keep
        # the original executable, including in warm CUDA graph capture.
        return None
    if cast("Any", compiled)._compiled is None:
        return None
    # Kernels with grouped-scheduler plans, dynamic tensormaps, or launcher-
    # owned side tensors have per-call state beyond (pointers, stream);
    # leave them on the full path.  An exchange workspace is the exception:
    # its address is a function of the stream, which the relaunch tracks
    # (``ExchangeWorkspaces``).
    workspace_args = launch.exchange_workspaces
    if launch.grouped_static_metadata or len(launch.owned_tensors) != len(
        workspace_args
    ):
        return None
    descriptor = cute_launch_descriptor(cute_kernel)
    if descriptor.grouped_static_plans:
        return None
    if _cute_dynamic_tensormap_contexts(cute_kernel, args):
        return None
    # The whole-root plans that pass host-encoded TensorMap descriptors stay
    # on the pointer-keyed launch cache (``FASTPATH_EXCLUDED_KINDS``).
    if descriptor.fastpath_excluded:
        return None
    if signature is None:
        signature = _cute_arg_signature(cute_kernel, args, validate=False)
    device_index: int | None = None
    tensors: list[tuple[int, torch.Tensor, int]] = []
    for fact in signature.tensors:
        if fact.device_type != "cuda":
            return None
        if device_index is None:
            device_index = fact.device_index
        alignment = _cute_schema_pointer_alignment(launch.schema[fact.index])
        if fact.data_ptr % alignment != 0:
            return None
        tensors.append((fact.index, cast("torch.Tensor", args[fact.index]), alignment))
    if device_index is None or device_index != torch.cuda.current_device():
        # The next launch without a tensor may run on another current device. (And of
        # tensors on two GPUs the launch runs on the current one.)
        return None
    try:
        # Resolved after the structural checks: a fresh TVM-FFI compile JITs
        # its C-API twin here, which is wasted on kernels that cannot relaunch.
        dsl_fn = cast("Any", compiled).capi_function()
        if dsl_fn is None:
            return None
        execution_args = getattr(dsl_fn, "execution_args", None)
        executor = getattr(dsl_fn, "_default_executor", None)
        if execution_args is None or not hasattr(
            execution_args, "generate_execution_args"
        ):
            return None
        if executor is None:
            executor = dsl_fn.to(None)
        if not hasattr(executor, "run_compiled_program"):
            return None
        cuda_driver = importlib.import_module("cuda.bindings.driver")
        gmem_space, make_ptr_obj, _current_stream_obj = _get_cute_launcher_imports()
        make_ptr = cast("Any", make_ptr_obj)
        raw0 = int(torch._C._cuda_getCurrentRawStream(device_index))
        # Clone the pointer entries into fastpath-owned objects: pointer
        # args marshal by reference into per-object cached ctypes cells,
        # and the per-call patch pokes those cells — they must not be
        # shared with the slow path's ``launch.launch_args`` objects.
        orig_base = tuple(launch.launch_args)
        base_ptr_positions = [
            i
            for i, entry in enumerate(orig_base)
            if not isinstance(entry, (int, float, bool))
        ]
        if len(base_ptr_positions) != len(tensors):
            return None
        own_base = list(orig_base)
        for k, (_arg_index, tensor, alignment) in enumerate(tensors):
            own_base[base_ptr_positions[k]] = make_ptr(
                cast("Any", _torch_dtype_to_cutlass(tensor.dtype)),
                int(tensor.data_ptr()),
                gmem_space,
                assumed_align=alignment,
            )
        base = tuple(own_base)
        stream_a = cuda_driver.CUstream(raw0)
        exe1, adapted1 = execution_args.generate_execution_args((*base, stream_a), {})
        exe2, _adapted2 = execution_args.generate_execution_args((*base, stream_a), {})

        def norm(value: object) -> object:
            return value.value if isinstance(value, ctypes.c_void_p) else value

        n1 = [norm(v) for v in exe1]
        n2 = [norm(v) for v in exe2]
        if len(n2) != len(n1):
            return None
        # Scalar args (eps, grid dims, ...) marshal into FRESH ctypes cells
        # on every call, so their exe_args entries are unstable addresses
        # while their contents are fixed (the metadata guard pins every
        # scalar value).  Restrict slot detection to the slots that are
        # stable across two identical marshals; unstable slots are reused
        # from ``exe1`` (their storage stays alive via ``adapted1``).
        stable = [a == b for a, b in zip(n1, n2, strict=True)]

        def deref(addr: object) -> int | None:
            # Only dereference values that plausibly ARE host heap
            # addresses (ctypes cell storage): 8-aligned and above the
            # low canonical range.  Large by-value integers (e.g. tensor
            # extents) must never be dereferenced — from_address on a
            # non-address segfaults uncatchably.
            if (
                isinstance(addr, int)
                and addr > _CUTE_HOST_CELL_ADDRESS_FLOOR
                and addr % 8 == 0
            ):
                return int(ctypes.c_uint64.from_address(addr).value)
            return None

        # --- Tensor-pointer slots: re-marshal with per-tensor shifted
        # pointer clones and locate each tensor's slot by its shifted
        # value.  Handles both marshalling conventions: by value (the slot
        # holds the device pointer itself) and by reference (the slot holds
        # the address of a per-object ctypes cell containing it).
        alt_base = list(base)
        shifts: list[int] = []
        for k, (_arg_index, tensor, alignment) in enumerate(tensors):
            shift = 512 * (k + 1)
            shifts.append(shift)
            alt_base[base_ptr_positions[k]] = make_ptr(
                cast("Any", _torch_dtype_to_cutlass(tensor.dtype)),
                int(tensor.data_ptr()) + shift,
                gmem_space,
                assumed_align=alignment,
            )
        # The exchange workspaces' addresses travel as integer scalars: shift
        # each by its own amount in the same probe.
        workspace_shifts = [
            512 * (len(tensors) + j + 1) for j in range(len(workspace_args))
        ]
        for workspace, shift in zip(workspace_args, workspace_shifts, strict=True):
            if base[workspace.position] != int(workspace.tensor.data_ptr()):
                return None
            alt_base[workspace.position] = int(workspace.tensor.data_ptr()) + shift
        exe4, _adapted4 = execution_args.generate_execution_args(
            (*tuple(alt_base), stream_a), {}
        )
        n4 = [norm(v) for v in exe4]
        if len(n4) != len(n1):
            return None
        tensor_slots: list[tuple[int, int | None, object | None]] = []
        for k, (arg_index, tensor, _alignment) in enumerate(tensors):
            ptr = int(tensor.data_ptr())
            want = ptr + shifts[k]
            by_val = [
                i for i, v in enumerate(n4) if stable[i] and v == want and n1[i] == ptr
            ]
            if len(by_val) == 1:
                tensor_slots.append((arg_index, by_val[0], None))
                continue
            by_ref = [
                i
                for i in range(len(n4))
                if stable[i] and deref(n1[i]) == ptr and deref(n4[i]) == want
            ]
            if len(by_ref) == 1:
                tensor_slots.append(
                    (
                        arg_index,
                        None,
                        ctypes.c_uint64.from_address(cast("int", n1[by_ref[0]])),
                    )
                )
                continue
            return None

        # --- Exchange-workspace slots: a scalar marshals into a fresh cell
        # on every call, so its slot is one of the unstable ones, which hold
        # host addresses (identical arguments marshalled to different
        # values); only those are dereferenced.  A by-value slot is matched
        # without a dereference.
        workspace_slots: list[tuple[int | None, object | None]] = []
        for workspace, shift in zip(workspace_args, workspace_shifts, strict=True):
            ptr = int(workspace.tensor.data_ptr())
            want = ptr + shift
            by_val = [
                i for i, v in enumerate(n4) if stable[i] and v == want and n1[i] == ptr
            ]
            by_ref = [
                i
                for i in range(len(n4))
                if not stable[i] and deref(n1[i]) == ptr and deref(n4[i]) == want
            ]
            if len(by_val) + len(by_ref) != 1:
                return None
            if by_val:
                workspace_slots.append((by_val[0], None))
            else:
                workspace_slots.append(
                    (None, ctypes.c_uint64.from_address(cast("int", n1[by_ref[0]])))
                )

        # --- Stream slot(s): re-marshal with a different (never-launched)
        # handle.
        alt_raw = raw0 + 0x40
        stream_b = cuda_driver.CUstream(alt_raw)
        exe3, _adapted3 = execution_args.generate_execution_args((*base, stream_b), {})
        n3 = [norm(v) for v in exe3]
        if len(n3) != len(n1):
            return None
        slots = [
            i
            for i, (a, b) in enumerate(zip(n1, n3, strict=True))
            if stable[i] and a != b
        ]
        # The wrapper takes ONE stream parameter; its handle can surface in
        # at most a couple of exe slots (a by-value copy plus a by-ref
        # cell).  More differing slots means the marshalling isn't the
        # shape we probe-verified — fall back.
        if not slots or len(slots) > 2:
            return None
        by_ref_writers: list[object] = []
        by_val_slots: list[int] = []
        for i in slots:
            a, b = n1[i], n3[i]
            if a == raw0 and b == alt_raw:
                by_val_slots.append(i)
                continue
            # By-reference: the slot holds the address of an 8-byte cell
            # containing the handle.  Verify BOTH probes' cells before
            # trusting the address.
            if deref(a) == raw0 and deref(b) == alt_raw:
                by_ref_writers.append(ctypes.c_uint64.from_address(cast("int", a)))
                continue
            return None

        # --- Metadata guards (no pointer equality).
        constexpr_flags = _cute_kernel_param_is_constexpr(cute_kernel)
        tensor_guards: list[FastpathTensorGuard] = [
            fact.fastpath_guard(
                _cute_schema_pointer_alignment(launch.schema[fact.index])
            )
            for fact in signature.tensors
        ]
        scalar_guards: list[_CuteLastScalarArgGuard] = [
            fact.guard() for fact in signature.scalars
        ]
        exe_args = list(exe1)
        return _CuteFastRelaunch(
            executor=executor,
            exe_args=exe_args,
            tensor_guards=tuple(tensor_guards),
            scalar_guards=tuple(scalar_guards),
            constexpr_flags=tuple(constexpr_flags),
            tensor_slots=tuple(tensor_slots),
            by_ref_writers=by_ref_writers,
            by_val_slots=by_val_slots,
            arg_count=len(args),
            grid=grid,
            block=block,
            compile_options=compile_options,
            device_index=device_index,
            last_raw=raw0,
            keepalive=(base, stream_a, adapted1, exe1),
            capture_contract=has_capture_contract(cute_kernel),
            packed_launch=cast(
                "_CutePackedLaunch | None", _cute_packed_launch(executor, exe_args)
            ),
            launch_lock=compiled._launch_lock,
            context=_ensure_cuda_context(),
            # The metadata guards above pin the spans the alias guard
            # computed from this launch's tensors.
            alias_guard=_mma_dag_alias_guard(cute_kernel, args),
            cxx_guards=_cute_cxx_tensor_guards(args, tensor_guards),
            wrapper_ready=_cute_relaunch_wrapper_ready(
                cute_kernel,
                launch.schema,
                block,
                compile_options,
                args,
                tuple(index for index, _tensor, _alignment in tensors),
            ),
            workspaces=(
                _CuteExchangeWorkspaces(
                    args=workspace_args,
                    slots=tuple(workspace_slots),
                    device_index=device_index,
                    raw=raw0,
                    shared=_shared_exchange_workspaces(cute_kernel),
                    resident=(
                        _mma_dag_fixup_resident_ctas(cute_kernel, descriptor.fixup_plan)
                        if descriptor.fixup_plan is not None
                        else 0
                    ),
                )
                if workspace_args
                else None
            ),
        )
    except Exception:
        return None


def _cute_relaunch_wrapper_ready(
    cute_kernel: object,
    schema: tuple[tuple[object, ...], ...],
    block: tuple[int, int, int],
    compile_options: str | None,
    args: tuple[object, ...],
    indices: tuple[int, ...],
) -> Callable[[tuple[int, ...]], bool]:
    """``CuteFastRelaunch.wrapper_ready`` of the state built from a launch
    of ``schema`` whose tensors are the arguments at ``indices``: whether
    the marshalled path would launch the state's metadata with the pointer
    alignments it is given (one per tensor) through a compiled wrapper that
    this kernel holds, compiled or loaded, with its C-API function, so that
    a state of its own costs a build and no compile, disk load or C-API twin
    JIT.  That wrapper's schema is the state's with those alignments
    (``schema_with_pointer_alignment``); the rest of its key is the state's
    (``_cute_compiled_launcher_discriminator``).  The function holds the
    kernel's dict of compiled wrappers, which holds no state, so a state
    that is dropped is still freed by its reference count."""
    launchers = getattr(cast("Any", cute_kernel), "_helion_cute_compiled_launchers", {})
    rest = _cute_compiled_launcher_discriminator(
        schema,
        block,
        compile_options,
        args,
        getattr(cast("Any", cute_kernel), "_helion_cute_cluster_shape", None),
    )[0][1:]
    bases = [
        entry if _cute_schema_pointer_alignment(entry) == 16 else entry[:-1]
        for entry in (schema[index] for index in indices)
    ]

    def ready(alignments: tuple[int, ...]) -> bool:
        entries = list(schema)
        for index, base, alignment in zip(indices, bases, alignments, strict=True):
            entries[index] = _cute_schema_with_pointer_alignment(base, alignment)
        key = tuple(entries)
        compiled = launchers.get((key, *rest))
        if (
            compiled is None
            and (nan_key := _cute_nan_schema_cache_key(key)) is not None
        ):
            compiled = launchers.get((nan_key, *rest))
        return (
            isinstance(compiled, _CompiledCuteLauncher)
            and cast("Any", compiled)._compiled is not None
            and not compiled.jits_capi_function()
        )

    return ready


def _cute_last_launch_cache_entry(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
) -> _CuteLastLaunchCacheEntry | None:
    entry = getattr(cast("Any", cute_kernel), _LAST_LAUNCH_CACHE_ATTRIBUTE, None)
    if not isinstance(entry, _CuteLastLaunchCacheEntry):
        return None
    if not entry.arg_guard.matches(cute_kernel, args, grid):
        return None
    discriminator = _cute_compiled_launcher_discriminator(
        entry.launch.schema,
        block,
        compile_options,
        args,
        getattr(cast("Any", cute_kernel), "_helion_cute_cluster_shape", None),
    )[0]
    if discriminator != entry.compiled_discriminator:
        return None
    if not _cute_grouped_static_metadata_matches(
        entry.launch.grouped_static_metadata, cute_kernel, args
    ):
        return None
    return entry


def _set_cute_last_launch_cache_entry(
    cute_kernel: object,
    args: tuple[object, ...],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    compile_options: str | None,
    launch: _CuteLaunchArgCacheEntry,
    compiled: object,
    *,
    signature: ArgSignature | None = None,
) -> None:
    arg_guard = _cute_last_launch_arg_guard(
        cute_kernel, args, grid, signature=signature
    )
    compiled_discriminator = _cute_compiled_launcher_discriminator(
        launch.schema,
        block,
        compile_options,
        args,
        getattr(cast("Any", cute_kernel), "_helion_cute_cluster_shape", None),
    )[0]
    setattr(
        cute_kernel,
        _LAST_LAUNCH_CACHE_ATTRIBUTE,
        _CuteLastLaunchCacheEntry(
            arg_guard=arg_guard,
            compiled_discriminator=compiled_discriminator,
            launch=launch,
            compiled=compiled,
        ),
    )


def default_cute_launcher(
    cute_kernel: object,
    grid: tuple[int, ...],
    *args: object,
    **kwargs: object,
) -> object:
    context = _ensure_cuda_context()
    # The relaunch of a kernel launched before, compared as the host code
    # spells the launch (every tensor and scalar argument still guarded).  It
    # is tried here, not in a function of its own: a call that passes the
    # launch's arguments on packs them again, at every launch.
    fastpath = getattr(cute_kernel, _FASTPATH_ATTRIBUTE, None)
    relaunch: _CuteFastRelaunch | None = None
    tried = None
    if fastpath.__class__ is _CuteFastRelaunch and fastpath.context == context:
        tried = fastpath
        if fastpath.capture_contract:
            relaunch = fastpath
        else:
            # No launch of this kernel can enter the capture PDL guard
            # (``has_capture_contract``), so its relaunch leaves from here,
            # without that guard's preparation: host time a short kernel
            # waits for.  A miss is the relaunch's answer for this launch,
            # which is not asked a second time below.
            hit, result = fastpath.try_launch_raw(args, grid, kwargs)
            if hit:
                return result
    # A kernel with the capture PDL contract prepares its guard ahead of
    # every launch, the relaunch included.
    pending = prepare_capture_launch(cute_kernel, args, grid)
    # (a detached launch of a captured graph is enqueued on its side stream,
    # the relaunch included: ``PendingCaptureLaunch.enqueuing``)
    with contextlib.nullcontext() if pending is None else pending.enqueuing():
        hit = False
        result = None
        if relaunch is not None:
            hit, result = relaunch.try_launch_raw(args, grid, kwargs)
        if not hit:
            try:
                result = _default_cute_launcher_normalized(
                    cute_kernel, grid, args, kwargs, dict(kwargs), tried, context
                )
            except Exception as error:
                # The CuTe DSL traces the kernel here: a use of an unloaded
                # host tensor that it compiles fails on the placeholder
                # naming it.
                raise_unloaded_host_tensor(error, lambda: module_globals(cute_kernel))
                raise
    if pending is not None:
        pending.finish()
    return result


def _cute_record_raw_launch(
    cute_kernel: object,
    grid: tuple[int, ...],
    raw_kwargs: dict[str, object],
    grid_xyz: tuple[int, int, int],
    block_xyz: tuple[int, int, int],
    compile_options: str | None,
) -> None:
    """Record how the host code spells the launch the fast relaunch just
    served or was built for (``try_launch_raw`` compares against it) -- only
    when this call's normalized grid, block and options are the fastpath's:
    a concurrent first launch with another grid must not leave its spelling
    on a fastpath pinned to a different one."""
    fastpath = getattr(cast("Any", cute_kernel), _FASTPATH_ATTRIBUTE, None)
    if (
        fastpath.__class__ is _CuteFastRelaunch
        and fastpath.raw_grid is None
        and fastpath.grid == grid_xyz
        and fastpath.block == block_xyz
        and fastpath.compile_options == compile_options
    ):
        # kwargs first: a raw check that sees the grid must see them too.
        fastpath.raw_kwargs = raw_kwargs
        fastpath.raw_grid = grid


def _launch_extents(
    grid: tuple[int, ...], kwargs: dict[str, object]
) -> tuple[tuple[int, int, int], tuple[int, int, int], str | None]:
    """The grid and block of a launch in three dims, and its compile options,
    which this takes out of the launch's ``kwargs``."""
    block = kwargs.pop("block", (256, 1, 1))
    cute_compile_options = kwargs.pop("cute_compile_options", None)
    if cute_compile_options is not None and not isinstance(cute_compile_options, str):
        raise ValueError(f"Invalid CuTe compile options: {cute_compile_options!r}")
    if not isinstance(block, tuple) or len(block) < 1:
        raise ValueError(f"Invalid block specification: {block}")
    if not isinstance(grid, tuple) or len(grid) < 1:
        raise ValueError(f"Invalid grid specification: {grid}")
    if kwargs:
        raise exc.BackendUnsupported("cute", f"launcher kwargs: {sorted(kwargs)}")

    grid_xyz = (
        int(grid[0]),
        int(grid[1]) if len(grid) > 1 else 1,
        int(grid[2]) if len(grid) > 2 else 1,
    )
    block_xyz = (
        int(block[0]),
        int(block[1]) if len(block) > 1 else 1,
        int(block[2]) if len(block) > 2 else 1,
    )
    return grid_xyz, block_xyz, cute_compile_options


def compile_only_launcher(stream: object) -> Callable[..., None]:
    """A ``_launcher`` for a generated kernel that compiles what its launch would
    compile into the disk cache, and launches nothing.

    For a process that must not call the driver (``compile_ahead``).  ``stream``
    stands for the launch's stream, of which the compile takes the type.  A launch
    whose operands are copied to aligned ones first is left out: it compiles for
    the copies.
    """

    def compile_launch(
        cute_kernel: object, grid: tuple[int, ...], *args: object, **kwargs: object
    ) -> None:
        grid_xyz, block_xyz, compile_options = _launch_extents(grid, dict(kwargs))
        if min(grid_xyz) <= 0:
            return
        _cute_refuse_negative_views(args)
        if _cute_stage_under_aligned_operands(cute_kernel, args) is not None:
            return
        _validate_held_layouts(cute_kernel, args)
        _validate_index_reach(cute_kernel, args)
        signature = _cute_arg_signature(cute_kernel, args)
        launch = _build_cached_cute_schema_and_args(
            cute_kernel, args, grid_xyz, signature=signature
        )
        compiled = _get_compiled_cute_launcher(
            cute_kernel,
            launch.schema,
            block_xyz,
            compile_options=compile_options,
            arch_args=args,
        )
        cast("Any", compiled).compile_to_disk((*launch.launch_args, stream))

    return compile_launch


def _default_cute_launcher_normalized(
    cute_kernel: object,
    grid: tuple[int, ...],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    raw_kwargs: dict[str, object],
    tried: object = None,
    context: int | None = None,
) -> object:
    """The launch after the entry's relaunch of ``tried`` (the kernel's
    current fast relaunch state when the entry ran) missed: the current
    state on the normalized launch, the kernel's other states, else the
    marshalled path.  ``context`` is the current CUDA context: a state of
    another one is not tried."""
    grid_xyz, block_xyz, cute_compile_options = _launch_extents(grid, kwargs)
    if grid_xyz[0] <= 0 or grid_xyz[1] <= 0 or grid_xyz[2] <= 0:
        return None

    args_tuple = tuple(args)
    # Metadata-guarded fast relaunch: skips the pointer-keyed caches AND the
    # DSL's per-call marshalling entirely (fresh output allocations change
    # tensor pointers on every call in real workloads, so pointer-keyed
    # caching alone still pays the full marshalling cost each time).
    fastpath = getattr(cast("Any", cute_kernel), _FASTPATH_ATTRIBUTE, None)
    table = None
    key = None
    if isinstance(fastpath, _CuteFastRelaunch):
        hit = False
        result = None
        # The entry asked ``tried`` with the launch as the host code spells
        # it; when that is the spelling the state recorded, its guards have
        # answered for this launch.
        if (
            fastpath is not tried
            or fastpath.raw_grid != grid
            or fastpath.raw_kwargs != raw_kwargs
        ) and fastpath.context == context:
            hit, result = fastpath.try_launch(
                args_tuple, grid_xyz, block_xyz, cute_compile_options
            )
        if not hit:
            # The state of another launch metadata (a batch of another
            # size), kept under the launch's key; the marshalled launch's
            # bookkeeping below reuses the key.
            table = getattr(cast("Any", cute_kernel), _FASTPATHS_ATTRIBUTE, None)
            if table.__class__ is _CuteFastRelaunchTable:
                key = _cute_launch_key(
                    args_tuple, grid_xyz, block_xyz, cute_compile_options
                )
                if key is not None:
                    hit, result, state = table.try_launch(
                        fastpath,
                        key,
                        args_tuple,
                        grid_xyz,
                        block_xyz,
                        cute_compile_options,
                        context,
                    )
                    # (Not once ``drop_relaunch_state`` has dropped the table:
                    # a state of the dropped table stays dropped.)
                    if (
                        hit
                        and state is not fastpath
                        and getattr(cute_kernel, _FASTPATHS_ATTRIBUTE, None) is table
                    ):
                        setattr(cute_kernel, _FASTPATH_ATTRIBUTE, state)
        if hit:
            _cute_record_raw_launch(
                cute_kernel, grid, raw_kwargs, grid_xyz, block_xyz, cute_compile_options
            )
            return result
    device = None if context is None else _cute_other_device(args_tuple)
    if device is not None:
        # A kernel faults on the memory of another GPU, and so does a launch from the
        # context of one.
        with torch.cuda.device(device):
            return _default_cute_launcher_normalized(
                cute_kernel,
                grid,
                args,
                dict(raw_kwargs),
                raw_kwargs,
                None,
                _ensure_cuda_context(),
            )
    # Negative views never reach the compiled wrapper either: the fast path's
    # tensor guard rejected them above (``compile_fastpath_tensor_guard``).
    _cute_refuse_negative_views(args_tuple)
    # Under-aligned TMA/vector operands of the staged plan kinds never reach
    # the compiled wrapper: the fast path's alignment guard rejected them
    # above, and the copies below are what the slower paths see and cache.
    staging = _cute_stage_under_aligned_operands(cute_kernel, args_tuple)
    if staging is None:
        # The last-launch entry before the launch: the full marshalled path
        # replaces it, a launch that it serves leaves it.
        last = (
            None
            if key is None
            else getattr(cast("Any", cute_kernel), _LAST_LAUNCH_CACHE_ATTRIBUTE, None)
        )
        result = _launch_cute_marshalled(
            cute_kernel, args_tuple, grid_xyz, block_xyz, cute_compile_options
        )
        # A staged launch is not counted: its copies have another alignment
        # class than its own operands, whose launches no state serves.
        if key is not None:
            table = cast("_CuteFastRelaunchTable", table)
            _cute_offer_marshalled(
                cute_kernel,
                table,
                key,
                args_tuple,
                grid_xyz,
                block_xyz,
                cute_compile_options,
                table.REPEAT_LAUNCH
                if last is not None
                and getattr(cute_kernel, _LAST_LAUNCH_CACHE_ATTRIBUTE, None) is last
                else table.FULL_LAUNCH,
            )
    else:
        staged_args, copy_backs = staging
        result = _launch_cute_marshalled(
            cute_kernel, staged_args, grid_xyz, block_xyz, cute_compile_options
        )
        for destination, copy in copy_backs:
            destination.copy_(copy)
    # The marshalled launch may have built the fastpath for this launch.
    _cute_record_raw_launch(
        cute_kernel, grid, raw_kwargs, grid_xyz, block_xyz, cute_compile_options
    )
    return result


def _launch_cute_marshalled(
    cute_kernel: object,
    args_tuple: tuple[object, ...],
    grid_xyz: tuple[int, int, int],
    block_xyz: tuple[int, int, int],
    cute_compile_options: str | None,
) -> object:
    """Launch through the last-launch cache or the schema-cached build path."""
    fixup_plan = cute_launch_descriptor(cute_kernel).fixup_plan
    if fixup_plan is not None:
        # The round's CTAs spin until their row tile's peers have arrived:
        # the launch's stream has to hold them together. Asked on every
        # marshalled launch, ahead of the caches below: they are keyed by
        # the stream's handle, which is the same for the default stream of
        # another context (a green context, on fewer SMs).
        from .cooperative_residency import require_waiting_grid_residency

        require_waiting_grid_residency(
            _cute_current_stream(),
            _mma_dag_fixup_resident_ctas(cute_kernel, fixup_plan),
        )
    last_launch = _cute_last_launch_cache_entry(
        cute_kernel,
        args_tuple,
        grid_xyz,
        block_xyz,
        cute_compile_options,
    )
    if last_launch is not None:
        _retain_cute_capture_owned_launch_tensors(
            cute_kernel,
            grouped_launch_contexts=last_launch.arg_guard.grouped_launch_contexts,
            owned_tensors=last_launch.launch.owned_tensors,
        )
        _record_cute_owned_launch_tensors(last_launch.launch.owned_tensors)
        result = cast("Any", last_launch.compiled)(
            *last_launch.launch.launch_args,
            _cute_current_stream(),
        )
        # (the per-thread default stream: the launch holds what it owns)
        _hold_through_launch(last_launch.launch.owned_tensors)
        return result

    # A grouped schedule that reads its groups on the device is held to
    # what its plans name of the layout: its element type, or the sizes and
    # the stride of a row union's offsets. Asked of every launch that
    # neither the fast relaunch nor the last launch serves: their guards
    # compare each tensor's element type, sizes and strides, so a launch
    # that they serve has the layout of one that passed here.
    _validate_held_layouts(cute_kernel, args_tuple)
    # A kernel that states the reach of its index type is held to it, on
    # the same launches: the caches' guards compare sizes and strides.
    _validate_index_reach(cute_kernel, args_tuple)
    signature = _cute_arg_signature(cute_kernel, args_tuple)
    launch = _build_cached_cute_schema_and_args(
        cute_kernel, args_tuple, grid_xyz, signature=signature
    )
    compiled = _get_compiled_cute_launcher(
        cute_kernel,
        launch.schema,
        block_xyz,
        compile_options=cute_compile_options,
        arch_args=args_tuple,
    )
    _record_cute_owned_launch_tensors(launch.owned_tensors)
    # Append the CUDA stream fresh on every launch (never cached): under CUDA
    # graph capture the current stream is the capture stream, so the kernel must
    # be issued there and not on a stale stream baked into the cached args.
    result = cast("Any", compiled)(*launch.launch_args, _cute_current_stream())
    # (the per-thread default stream: the launch holds what it owns)
    _hold_through_launch(launch.owned_tensors)
    _set_cute_last_launch_cache_entry(
        cute_kernel,
        args_tuple,
        grid_xyz,
        block_xyz,
        cute_compile_options,
        launch,
        compiled,
        signature=signature,
    )
    # Build the metadata-guarded fast relaunch once the compiled artifact
    # exists (first successful launch); later calls with fresh output
    # allocations then skip the marshalling path entirely.
    _cute_maybe_build_fastpath(
        cute_kernel,
        args_tuple,
        grid_xyz,
        block_xyz,
        cute_compile_options,
        launch,
        compiled,
        signature=signature,
    )
    return result
