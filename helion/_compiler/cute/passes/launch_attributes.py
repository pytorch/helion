"""Module-level statements after a CuTe kernel definition, and the launch-block
projection (``CuteBackend.finalize_kernel_def``).

The statements set the attributes ``helion.runtime.cute.launcher`` reads off
the kernel function before its first launch: the device-helper kinds whose
imports are absent from the generated source, the thread-block cluster
shape, cooperative launch for spinning grid joins, programmatic dependent
launch (``cute_pdl``), SASS checks and ptxas's ``minnctapersm``.
``project_launch_block`` updates the host launch block after device lowering,
and ``cap_pipelined_row_packets`` its compile options.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...ast_extension import iter_statements
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ...source_location import SyntheticLocation
from .._ast_pass_utils import phase_barrier_call
from ..active_phase_joins import apply_active_joins
from ..autotune.config_keys import PHASE_PARTICIPATION_KEY
from ..autotune.config_keys import PIPELINE_ROW_PACKETS_KEY
from ..autotune.config_keys import STAGED_GRID_KEY
from ..compile_options import config_compile_options
from ..pdl_ops import has_explicit_pdl
from ..state import cute_env_state
from ..thread_block_projection import update_launch_block
from ..thread_block_projection import update_launch_keyword
from .pdl import pdl_applies

if TYPE_CHECKING:
    import ast

    from ...device_function import DeviceFunction


def module_statements(fn: DeviceFunction, fn_def: ast.FunctionDef) -> list[ast.stmt]:
    """The statements that follow ``fn``'s kernel definition in the module."""
    result: list[ast.stmt] = []
    # A peer join or a merged inter-phase barrier poll spins on CTAs across the
    # whole grid, so the driver must guarantee full-grid residency via a
    # cooperative launch.
    if (
        any(
            phase_barrier_call(stmt) is not None
            for stmt in iter_statements(fn_def.body)
        )
        or cute_env_state(CompileEnvironment.current()).active_merged_phase_sync
        is not None
    ):
        result.append(
            statement_from_string(f"{fn.name}._helion_cute_cooperative = True")
        )
    joins: dict[ast.stmt, ast.Call] = {}

    if fn.config.get(STAGED_GRID_KEY, 1) != 1:
        from ..staged_projection_grid import validate_staged_grid

        stride, joins = validate_staged_grid(fn, fn_def)
        result.extend(
            (
                statement_from_string(f"{fn.name}._helion_cute_check_residency = True"),
                statement_from_string(f"{fn.name}._helion_cute_grid_stride = {stride}"),
            )
        )
    if fn.config.get(PHASE_PARTICIPATION_KEY):
        apply_active_joins(fn, fn_def, joins)
    if fn.cute_state.lanes.resident_reduction_layouts:
        # These imported device helpers are absent from generated source.
        # Persist their dependency with this kernel through source reload.
        result.append(
            statement_from_string(
                f"{fn.name}._helion_cute_helper_kinds = ('resident_reduction',)"
            )
        )
    simt_cluster_n = max(
        fn.cute_state.lanes.simt_cluster_n, fn.cute_state.lanes.grid_cluster_n
    )
    if simt_cluster_n > 1:
        # The CuTe launcher reads this attribute to launch the kernel
        # with a (1, cluster_n, 1) thread-block cluster.
        result.append(
            statement_from_string(
                f"{fn.name}._helion_cute_cluster_shape = (1, {simt_cluster_n}, 1)"
            )
        )
    if has_explicit_pdl() or pdl_applies(fn):
        # The CuTe launcher reads this attribute to launch the kernel
        # with programmatic dependent launch (``use_pdl``).
        with SyntheticLocation():
            result.append(
                statement_from_string(f"{fn.name}._helion_cute_use_pdl = True")
            )
    sass_checks = fn.cute_state.lanes.sass_checks
    if sass_checks:
        # The CuTe launcher verifies the compiled kernel's SASS against
        # these checks before its first launch
        # (``helion.runtime.cute.sass_check``).
        with SyntheticLocation():
            result.append(
                statement_from_string(
                    f"{fn.name}._helion_cute_sass_checks = {tuple(sass_checks)!r}"
                )
            )
    min_blocks = fn.config.config.get("cute_min_blocks_per_mp", 0)
    if fn.cute_state.tcgen05.min_blocks_per_mp is not None:
        # The tcgen05 role launch's own requirement wins over the
        # tunable: the epilogue-group block is one CTA per SM by SMEM
        # anyway, and a higher count would only cap its registers.
        min_blocks = fn.cute_state.tcgen05.min_blocks_per_mp
    if type(min_blocks) is int and min_blocks > 0:
        # ptxas ``minnctapersm``: caps registers so ``min_blocks`` CTAs
        # stay resident per SM (occupancy over spills).  Past one CTA the
        # launcher also passes a shared-memory carveout preference
        # (``launch_descriptor.preferred_smem_carveout``).
        result.append(
            statement_from_string(
                f"{fn.name}._helion_cute_min_blocks_per_mp = {min_blocks}"
            )
        )
    return result


def cap_pipelined_row_packets(fn: DeviceFunction) -> None:
    """Under ``cute_pipeline_row_packets`` at a register count, cap ptxas at
    it when ``pipeline_inner_loads`` issued a looped sweep's other row packets
    ahead: the launcher call's compile options, emitted ahead of the device
    passes (``CuteBackend.launcher_keyword_args``), get the cap then.  A
    kernel whose sweeps have no other packet to issue (rows without a looped
    sweep, element loads) keeps the knob-off launch, so every value of the
    knob renders its code."""
    registers = fn.config.config.get(PIPELINE_ROW_PACKETS_KEY)
    lanes = fn.cute_state.lanes
    if type(registers) is not int or not lanes.pipelined_row_packets:
        return
    options = config_compile_options(
        fn.config,
        ptxas_options=(
            *lanes.launch_ptxas_options,
            f"--override-directive-values --maxrregcount={registers}",
        ),
    )
    assert (
        update_launch_keyword(
            fn.codegen.host_statements, fn.name, "cute_compile_options", options
        )
        > 0
    )


def project_launch_block(fn: DeviceFunction) -> None:
    """Refresh the host launch call's ``block=`` with the CTA shape a late
    device lowering fixed (the collective register chain or an owned root)."""
    block_dims = (
        fn.cute_state.lanes.collective_register_chain_block_dims
        or fn.cute_state.lanes.owned_root_block_dims
    )
    if block_dims is not None:
        assert update_launch_block(fn.codegen.host_statements, fn.name, block_dims) > 0
