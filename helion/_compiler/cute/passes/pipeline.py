"""CuTe device-body pass pipeline: the ordered pass tables and their context.

Role: device-body pass (the pipeline tables).  This module owns the ORDER in which the CuTe AST passes run
over a rendered device body and the facts each one receives; the pass bodies
live in their own modules (``fuse_two_pass_loads``, ``hoist_warp_reduce``,
``scalar_epilogue``, ...) and are imported at call time, so a test patching a
pass through its module (``patch.object(scalar_epilogue,
"lower_scalar_epilogue", ...)``) still intercepts the render, and the
``device_function`` <-> cute import cycle stays where it is today.

``DeviceFunction.codegen_function_def`` reaches the two stages through
``Backend.finalize_device_body`` (pre-rename, over the kernel body) and
``Backend.finalize_kernel_def`` (post-rename, over the ``FunctionDef``);
``CuteBackend`` forwards them to ``run_device_body_passes`` and
``run_kernel_def_passes``.

Facts.  ``PassContext`` is the frozen record of everything the passes read
besides the body: the kernel's names (arguments, the kernel signature, the
tensor arguments), the static constexpr values, the tensor dtypes, the
proofs (disjoint tensor pairs, strides, sizes), the rename map, the
autotuner's reload modes, the settings and the launch shape.  It is built
ONCE per render (``build_pass_context``) from the exact expressions the
inline code once spelled at each call site; the divergent same-named facts
keep distinct names (``tensor_dtypes_str_skip`` is the dtype map that skips
tensors without a CuTe spelling; ``tensor_arg_names`` / ``argument_names`` /
``signature_names`` / ``boundary_names`` / ``param_uniform_names`` are the
five different name sets the inline code built from ``fn.arguments``, the
signature and the parameter lists).  ``exact_thread_block_dims`` is the proven
static launch shape or ``None`` (never a ``(1, 1, 1)`` placeholder): the
passes that need a shape are gated on it, ``lower_scalar_epilogue`` and
``simplify_proven_bounds`` return early on ``None``, and the register-row
tensor copy declines without a shape.

Stages.  ``DEVICE_BODY_PROLOGUE`` runs over the context built from the
rendered body (the launch shape still the strategies' raw inference); its
first entry refuses a kernel with a reduction over a vectorized lane loop's
block that stands outside that loop (``refuse_reductions_outside_their_lanes``,
first because the emitter's record tells its reduces apart by their inputs,
which the passes rewrite), the next issues each atomic on the leader thread
of the launch axes claimed after it (``guard_atomics_on_later_thread_axes``),
and the others lower the collective matmuls and decide the launch shape (the
gathered-MMA extension of the signature, the owned block dims, the bounded
cache plan's block).  ``freeze_pass_context`` then seals the launch shape, the
block grid (after the collective lowering, which may hand the launch to a host
wrapper with its own grid) and the final signature into the context every
``DEVICE_BODY_PASSES`` entry reads; ``KERNEL_DEF_PASSES`` reads the same
context after ``ast_rename`` (``DeviceBodyContext.pass_context`` carries it
across).  The last ``DEVICE_BODY_PASSES`` entry rewrites nothing: it takes a
bounded-cache variant back whose finished body keeps a reduction once a lane
(``bounded_cache_decline_lane_partials``).

Every entry is ``(name, gate, run, requires, provides)``: ``gate`` reads the
per-render state and decides whether ``run`` executes; ``run`` rewrites the
body (and the stage scratch: the lane-unroll plan, the private fragments).
``requires`` / ``provides`` are static ordering tags: an entry may only
require a tag an earlier entry provides, checked once at import
(``_check_pass_order``).  They record the data-carrying edges and the
orderings that used to live in comments (state-load pipelining before fp32
packing before BF16 packing, the FMA contraction before packet prefetching,
the register-row lowering before the rolled cluster pair, the sweep matchers
before the exact-division redo, the cluster pairs before the placement
validation, the late memory cuts before the scalar-policy loads).  The order
itself is a compatibility invariant: several passes recognize the shapes
earlier passes leave behind and the autotune cache key covers the rendered
source, so nothing here may be reordered without a render check.

Locations.  The passes print statements through ``ast.unparse``, which needs
a location on some of them, so both stages give the statements an entry built
without one a location before the next entry runs (``_locate_statements``).
"""

from __future__ import annotations

import ast
from collections import Counter
import dataclasses
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from ...ast_extension import create_arg
from ...ast_extension import iter_statements
from ...ast_read_writes import binding_names
from ...compile_environment import CompileEnvironment
from ...device_function import ConstExprArg
from ...device_function import NumericArgument
from ...device_function import TensorArg
from ...device_function import TensorDescriptorArg
from ...device_function import TensorPropertyArg
from ...host_function import HostFunction
from ..autotune.config_keys import PIPELINE_ROW_PACKETS_KEY
from ..autotune.config_keys import ROW_LOOKAHEAD_KEY
from ..autotune.search_surface import cute_fragment_mma_fact
from ..dtypes import CUTLASS_INTEGER_TYPE_NAMES
from ..fragment_mma_dot import FRAGMENT_MMA_KEY
from ..ring_mma_dot import RING_MMA_KEY
from ..state import cute_codegen_state
from ..state import cute_env_state
from ..state import lane_reduce_lists
from ..state import rendered_lane_reduces

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable

    from ....runtime.config import Config
    from ...device_function import DeviceBodyContext
    from ...device_function import DeviceFunction
    from ..bounded_loop_cache import OwnedFragment
    from ..lane_invariant_division import LaunchExtents
    from ..lane_memory_order import MemoryFacts


@dataclasses.dataclass(frozen=True, eq=False)
class PassContext:
    """The frozen facts of one device-body render (see the module docstring).
    One context per render, compared by identity (``eq=False``).

    Built once by ``build_pass_context``; ``with_launch_shape`` seals the
    launch shape and block grid the prologue decided.  The containers are the
    objects the inline code built (``constexpr_values`` is
    ``DeviceBodyContext``'s dict, filled here and read by the post-rename
    stage); no pass writes to them.
    """

    fn: DeviceFunction
    env: CompileEnvironment
    config: Config
    fast_math: bool
    # ``Settings.fp_contraction``: off, no pass contracts a multiply and an
    # add into ``cute.math.fma`` (``fuse_fma``).
    fp_contraction: bool
    exact_division: bool
    target_device_capability: tuple[int, int] | None
    # ``env.config_spec.matmul_facts`` is set: the tcgen05 scheduling passes
    # pin exact statement sequences, so the scalar contractions stay off.
    matmul_kernel: bool
    # The kernel offers ``cute_pair_lane_math``, its search surface has the
    # field (``cute_flat_fields``): a config that leaves the knob out has it
    # on.  A kernel with lanes to pair on another surface (a top-k kernel's)
    # has it off unless its config sets it.
    pair_lane_math_offered: bool
    # Float scalar kernel parameters (``SymFloat`` expression arguments and
    # host floats passed as numeric arguments).
    float_scalar_names: frozenset[str]
    # Static integer value of the constexpr names that have one: literal
    # inlined constexpr args, and the constexpr parameters whose host
    # variable is bound once, to a literal (``_collect_constexpr_values``).
    constexpr_values: dict[str, int]
    # Tensor argument -> CuTe dtype spelling, SKIPPING the tensors the backend
    # has no canonical spelling for (uint32 barrier flags): such tensors do
    # not take part in load fusion.
    tensor_dtypes_str_skip: dict[str, str]
    # The five name sets of the inline code: every tensor argument, every
    # argument, every parameter of the kernel signature (``ast.arg`` names,
    # after the gathered-MMA extension), the sorted arguments ahead of the
    # constexpr split (collective-matmul boundary), and the numeric /
    # tensor-property parameters (uniform across the launch).
    tensor_arg_names: frozenset[str]
    argument_names: frozenset[str]
    signature_names: frozenset[str]
    boundary_names: frozenset[str]
    param_uniform_names: frozenset[str]
    proven_disjoint_tensor_pairs: set[frozenset[str]]
    proven_tensor_stride_values: dict[tuple[str, int], int]
    proven_tensor_size_values: dict[tuple[str, int], tuple[str, int]]
    # Pre-rename name -> the canonical name ``ast_rename`` collapses it to.
    rename_groups: dict[str, str]
    # Autotuner-selected reload mode per rolled or persistent reduction
    # block ("auto" / "register" / "gmem").  A block whose sweeps are staged
    # in shared memory (``stage_modes``) is a "gmem" one here: its sweeps
    # keep their global loads until ``stage_sweep_packets`` stages them.
    reload_modes: dict[int, str]
    # The blocks whose ``cute_reduction_reloads`` entry stages the sweeps'
    # packets in shared memory ("smem" / "smem_prefetch").
    stage_modes: dict[int, str]
    dynamic_trip_counts: dict[str, tuple[int, str]]
    new_var: Callable[[str], str]
    # Launch shape and block grid (final after ``freeze_pass_context``).
    exact_thread_block_dims: tuple[int, int, int] | None
    # Whether ``block_grid_dims`` is the launch's block grid (``xyz`` program
    # ids without a cluster, or a static flat launch, and no host wrapper plan
    # launching a grid of its own), with its per-axis extents proven from
    # exact runtime sizes (``None`` where unproven; unproven everywhere until
    # the prologue is done).
    exact_grid: bool
    block_grid_dims: tuple[int | None, int | None, int | None]

    def with_launch_shape(
        self,
        exact_thread_block_dims: tuple[int, int, int] | None,
        signature_names: frozenset[str],
        exact_grid: bool,
        block_grid_dims: tuple[int | None, int | None, int | None],
    ) -> PassContext:
        return dataclasses.replace(
            self,
            exact_thread_block_dims=exact_thread_block_dims,
            signature_names=signature_names,
            exact_grid=exact_grid,
            block_grid_dims=block_grid_dims,
        )


def _float_scalar_names(fn: DeviceFunction) -> frozenset[str]:
    return frozenset(
        argument.name
        for expression, argument in fn._expr_args.items()
        if isinstance(expression, sympy.Symbol)
        and (
            symbol_is_type(expression, SymT.FLOAT)
            or symbol_is_type(expression, SymT.UNBACKED_FLOAT)
        )
    ) | frozenset(
        argument.name
        for argument in fn.arguments
        if isinstance(argument, NumericArgument)
        and isinstance(
            HostFunction.current().params.arguments.get(argument.host_str()),
            (float, torch.SymFloat),
        )
    )


def _collect_constexpr_values(ctx: DeviceBodyContext) -> dict[str, int]:
    # Static integer values for constexpr names so the fusion pass can
    # resolve range(..., step=cutlass.Int32(NAME)) trip counts.  Three
    # sources: literal constexpr inlined args, host-side literal
    # assignments to the variables constexpr parameters take, and the
    # inlined module-level constexpr decls.
    constexpr_values = ctx.constexpr_values
    for arg in ctx.constexpr_to_inline:
        try:
            value = int(arg.host_str())
        except (TypeError, ValueError):
            continue
        constexpr_values[arg.name] = value
    # A ``cutlass.Constexpr`` parameter takes the host's variable of its
    # ``host_str()`` at the launch (a tunable's choice, which the host binds
    # as a literal), under a name of its own (``id_1`` for a variable
    # ``id``).  That literal is the parameter's value where it is the one
    # binding of the variable in the host's statements, generated ones
    # included (``_NUM_SM = helion.runtime.get_num_sm(...)``), and the
    # kernel's source binds the variable at most once (a name that only
    # generated code binds, not at all): bound again behind the loop, the
    # variable holds its last literal here and another value at the launch.
    # No other name of the host has a value in the kernel (a runtime
    # parameter takes the caller's), whatever it is spelled like.
    host = ctx.device_function.codegen.host_statements
    literals = {
        stmt.targets[0].id: stmt.value.value
        for stmt in host
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, int)
    }
    # (a statement counts once for a name: a literal is one of its own)
    bound = Counter(name for stmt in host for name in binding_names(stmt))
    source = HostFunction.current().binding_counts
    for arg in ctx.param_args:
        if not isinstance(arg, ConstExprArg):
            continue
        variable = arg.host_str()
        if variable in literals and bound[variable] == 1 and source[variable] <= 1:
            constexpr_values[arg.name] = literals[variable]
    return constexpr_values


def _tensor_dtypes_str_skip(fn: DeviceFunction, env: CompileEnvironment) -> dict:
    # ``dtype_str`` raises for dtypes the cute backend has no canonical
    # spelling for.  Such a tensor's plain ``(PTR).load()`` does not
    # participate in load fusion; a scalar ``cute.arch.load`` names its dtype
    # and a masked load's default gives one, so those still do.
    tensor_dtypes: dict[str, str] = {}
    for arg in fn.arguments:
        if isinstance(arg, TensorArg):
            try:
                tensor_dtypes[arg.name] = env.backend.dtype_str(arg.fake_value.dtype)
            except ValueError:
                continue
    return tensor_dtypes


def _configured_reload_modes(
    fn: DeviceFunction, env: CompileEnvironment
) -> dict[int, str]:
    reload_cfg = cast(
        "list[str]", fn.config.config.get("cute_reduction_reloads", []) or []
    )
    return {
        block_id: env.config_spec.cute_reduction_reloads.config_get(
            reload_cfg, block_id, "auto"
        )
        for block_id in env.config_spec.cute_reduction_reloads.valid_block_ids()
    }


def _stage_modes(fn: DeviceFunction, env: CompileEnvironment) -> dict[int, str]:
    """The reduction blocks whose sweeps ``stage_sweep_packets`` stages in
    shared memory, with their mode."""
    from ..stage_sweep_packets import STAGE_MODES

    return {
        block_id: mode
        for block_id, mode in _configured_reload_modes(fn, env).items()
        if mode in STAGE_MODES
    }


def _reload_modes(fn: DeviceFunction, env: CompileEnvironment) -> dict[int, str]:
    """The reload mode of each reduction block as the register passes read
    it: a block staged in shared memory reloads from global memory
    (``"gmem"``) for them, and ``stage_sweep_packets`` then replaces those
    loads."""
    from ..stage_sweep_packets import STAGE_MODES

    return {
        block_id: "gmem" if mode in STAGE_MODES else mode
        for block_id, mode in _configured_reload_modes(fn, env).items()
    }


def _block_grid_dims(
    fn: DeviceFunction, env: CompileEnvironment, constexpr_values: dict[str, int]
) -> tuple[bool, tuple[int | None, int | None, int | None]]:
    # For an exact in-place vector state-update pattern the state-load
    # pipeliner may stage future rows through a private-per-thread cp.async
    # ring; its matcher (and the proven-bounds simplifier) consume the exact
    # grid extents proved from cache-keyed runtime size facts: the
    # ``input_tensor_metadata`` fact keys the bound kernel on exact input
    # sizes, so each traced size hint is the size every call it serves has
    # (``CompileEnvironment.keyed_hint``).
    from ...program_id import XYZProgramIDs

    flat_grid = _exact_flat_grid(fn)
    if flat_grid is not None:
        return True, (flat_grid, 1, 1)
    xyz_pid = (
        fn.pid
        if isinstance(fn.pid, XYZProgramIDs)
        and fn.cute_state.lanes.simt_cluster_n == 1
        and len(fn.pid.pid_info) <= 3
        # A host wrapper plan may launch a grid of its own.
        and not cute_codegen_state(fn.codegen).wrapper_plans
        else None
    )
    exact_grid_extent_values: dict[sympy.Expr, int] = {}
    if (
        xyz_pid is not None
        and "input_tensor_metadata" in env.compiler_fact_specialization_facts
    ):
        for argument in fn.arguments:
            if not isinstance(argument, TensorArg) or isinstance(
                argument, TensorDescriptorArg
            ):
                continue
            fake_tensor = argument.fake_value
            if env.tensor_input_source(fake_tensor) is None:
                continue
            for size in fake_tensor.shape:
                if isinstance(size, int):
                    continue
                value = env.keyed_hint(size)
                if value is not None:
                    expression = env.shape_env.replace(size._sympy_())
                    exact_grid_extent_values[expression] = value
    block_grid_dims: list[int | None] = [None, None, None]
    if xyz_pid is not None:
        for axis, pid_info in enumerate(xyz_pid.pid_info):
            numel = pid_info.numel
            if isinstance(numel, (int, sympy.Integer)):
                extent = int(numel)
            elif isinstance(numel, sympy.Expr):
                try:
                    normalized_numel = env.shape_env.replace(numel)
                except (RuntimeError, TypeError, ValueError):
                    continue
                if normalized_numel not in exact_grid_extent_values:
                    continue
                extent = exact_grid_extent_values[normalized_numel]
            else:
                continue
            try:
                block_size = int(pid_info.block_size_var)
            except (TypeError, ValueError):
                block_size = constexpr_values.get(pid_info.block_size_var, 0)
            if block_size > 0 and extent >= 0:
                block_grid_dims[axis] = (extent + block_size - 1) // block_size
        for axis in range(len(xyz_pid.pid_info), 3):
            block_grid_dims[axis] = 1
    return xyz_pid is not None, (
        block_grid_dims[0],
        block_grid_dims[1],
        block_grid_dims[2],
    )


def _exact_flat_grid(fn: DeviceFunction) -> int | None:
    """The CTA count of a flat launch whose extents are all static: the grid
    is ``(count, 1, 1)`` and ``block_idx[0]`` is the virtual pid itself (no
    XCD remap, no shared pid, no mixed tile order), so the per-axis pids it
    decomposes into are the ``//`` / ``%`` arithmetic the proven-bounds pass
    evaluates.  A host wrapper plan launches its own grid (``grid_x``), so
    none is proven."""
    from ...program_id import FlatProgramIDs

    pid = fn.pid
    if (
        type(pid) is not FlatProgramIDs
        or fn.cute_state.lanes.simt_cluster_n != 1
        or pid.shared_pid_var is not None
        or fn.config.get("xcd_remap", False)
        or fn.config.cute_mixed_tile_order
        or cute_codegen_state(fn.codegen).wrapper_plans
    ):
        return None
    return pid.static_grid_size()


def build_pass_context(ctx: DeviceBodyContext) -> PassContext:
    """The facts of the render handed to ``Backend.finalize_device_body``.

    The launch shape is the strategies' raw inference here; the prologue
    passes decide the final one (``freeze_pass_context``).
    """
    # Looked up through its module at call time: a test patches it there.
    from ...device_function import _exact_thread_block_dims

    fn = ctx.device_function
    env = CompileEnvironment.current()
    constexpr_values = _collect_constexpr_values(ctx)
    return PassContext(
        fn=fn,
        env=env,
        config=fn.config,
        fast_math=env.settings.fast_math,
        fp_contraction=env.settings.fp_contraction,
        exact_division=env.settings.cute_exact_division,
        target_device_capability=env.config_spec.target_device_capability,
        matmul_kernel=bool(env.config_spec.matmul_facts),
        pair_lane_math_offered="cute_pair_lane_math" in env.config_spec._flat_fields(),
        float_scalar_names=_float_scalar_names(fn),
        constexpr_values=constexpr_values,
        tensor_dtypes_str_skip=_tensor_dtypes_str_skip(fn, env),
        tensor_arg_names=frozenset(
            arg.name for arg in fn.arguments if isinstance(arg, TensorArg)
        ),
        argument_names=frozenset(arg.name for arg in fn.arguments),
        signature_names=frozenset(arg.arg for arg in ctx.args),
        boundary_names=frozenset(arg.name for arg in ctx.sorted_arguments),
        param_uniform_names=frozenset(
            arg.name
            for arg in ctx.param_args
            if isinstance(arg, (NumericArgument, TensorPropertyArg))
        ),
        proven_disjoint_tensor_pairs=fn.proven_disjoint_tensor_pairs(),
        proven_tensor_stride_values=fn.proven_tensor_stride_values(),
        proven_tensor_size_values=fn.proven_tensor_size_values(),
        rename_groups={k: v[0] for k, v in fn._variable_renames.items()},
        reload_modes=_reload_modes(fn, env),
        stage_modes=_stage_modes(fn, env),
        dynamic_trip_counts=fn.cute_state.lanes.dynamic_reduction_trips,
        new_var=lambda name: fn.new_var(name, dce=False),
        exact_thread_block_dims=_exact_thread_block_dims(fn.tile_strategy),
        # Sealed by ``freeze_pass_context``: the prologue's collective
        # lowering may hand the launch to a host wrapper.
        exact_grid=False,
        block_grid_dims=(None, None, None),
    )


class _DeviceBodyState:
    """Mutable per-render state of the pre-rename stage.

    ``ctx`` is the frozen facts (the prologue's context until
    ``freeze_pass_context`` seals the launch shape); the rest is the body,
    the signature and the scratch the stage steps hand to one another.
    """

    def __init__(self, body: list[ast.stmt], ctx: DeviceBodyContext) -> None:
        self.ctx = build_pass_context(ctx)
        self.fn = self.ctx.fn
        self.kernel_body = body
        # The kernel signature so far; a prologue step may append parameters.
        self.args: list[ast.arg] = list(ctx.args)
        self.param_args = ctx.param_args
        self.wrapper_only_params = ctx.wrapper_only_params
        self.bounded_cache_request = ctx.bounded_cache_request
        # The launch shape the prologue settles on.
        self.launch_shape = self.ctx.exact_thread_block_dims
        # Scratch the stage steps share.
        self.private_fragments: tuple[OwnedFragment, ...] = ()
        self.knob_unroll = 1
        self.sinking = False
        self.fold_sites: dict[str, set[str]] = {}
        self.folded_lanes: frozenset[str] = frozenset()
        # The refusals that ``hoist_warp_reduce``'s loops of their own stand
        # in for, asked again by ``refuse_reductions_left_in_their_lanes``.
        self.lifted_refusals: list[str] = []
        # ``_scratch_tensor_names``, once a step asked for them.
        self.scratch_tensor_names: frozenset[str] | None = None


class _KernelDefState:
    """Mutable per-render state threaded through ``KERNEL_DEF_PASSES``."""

    def __init__(
        self,
        definition: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> None:
        self.ctx = cast("PassContext", ctx.pass_context)
        self.fn = self.ctx.fn
        self.definition = definition
        self.prefix = prefix
        self.param_args = ctx.param_args
        # The lanes' names for what ``hoist_vector_broadcast_loads`` loads ahead of
        # them, for ``pair_lane_math``.
        self.hoisted_lane_values: set[str] = set()


class DeviceBodyPass(NamedTuple):
    name: str
    gate: Callable[[_DeviceBodyState], bool]
    run: Callable[[_DeviceBodyState], None]
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()


class KernelDefPass(NamedTuple):
    name: str
    gate: Callable[[_KernelDefState], bool]
    run: Callable[[_KernelDefState], None]
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()


def _always(state: object) -> bool:
    return True


def _config_flag(key: str) -> Callable[[_DeviceBodyState | _KernelDefState], bool]:
    """Gate on a boolean config knob, as the inline ``if self.config.get(key, False):``."""

    def gate(s: _DeviceBodyState | _KernelDefState) -> bool:
        return bool(s.ctx.config.get(key, False))

    return gate


def _stages_or_guards_lanes(s: _KernelDefState) -> bool:
    """Whether the config stages loads or stores in shared memory or moves lanes under a
    guard: by the options of the passes between the two places of
    ``hoist_vector_broadcast_loads``.  Those match a packet's own hoists and the plain
    loads and stores, so the broadcast loads leave the lane loop after them."""
    get = s.ctx.config.get
    return any(
        get(key, False)
        for key in (
            "cute_staged_indexed_rows",
            "cute_staged_load",
            "cute_staged_store",
            "cute_guarded_lanes",
        )
    )


def _fixed_point_flag(key: str) -> Callable[[_KernelDefState], bool]:
    """Gate on ``cute_fixed_point_sums`` or ``cute_fixed_point_fold``
    (``key``), but not in code that an unversioned AOT bundle may hold
    (``_unversioned_aot_holds_the_code``): the integer sums and their
    fold are calls of ``fixed_point_sums_runtime``, imports that a
    standalone export of such a bundle does not take (as for
    ``cute_masked_packets``, ``_vectorize_affine_tile_lanes``).  The kernel
    keeps its fp64 statements there, whatever the config names."""

    def gate(s: _KernelDefState) -> bool:
        return bool(
            s.ctx.config.get(key, False)
        ) and not _unversioned_aot_holds_the_code(s)

    return gate


def _pair_lane_math_on(s: _DeviceBodyState | _KernelDefState) -> bool:
    """``cute_pair_lane_math``, which a kernel that offers it has on unless
    its config says otherwise (``PassContext.pair_lane_math_offered``); any
    other kernel has it where its config sets it, which the normalization
    allows where the kernel has lanes to pair.  Not under
    ``cute_guarded_lanes``: that pass moves a region's statements under the
    stores' guard and leaves a packed pair's where it is, so the lanes it is
    to move stay scalar.  Nor for a kernel whose host function has the name
    of a helper the two passes call, or of another of the module's names
    they read: the module defines that function, by the user's name for
    it, after its imports."""
    from ..pair_lane_math import binds_module_name

    config = s.ctx.config
    if config.get("cute_guarded_lanes", False):
        return False
    if binds_module_name((HostFunction.current().name,)):
        return False
    return bool(config.get("cute_pair_lane_math", s.ctx.pair_lane_math_offered))


def _names_no_helper(s: _KernelDefState, helpers: Iterable[str]) -> bool:
    """Whether the kernel has no name of its own for one of ``helpers``, the
    device helpers a pass calls: the generated module defines the host
    function, by the user's name for it, after its imports, and a parameter
    or a local of the device function hides the module's name, so the calls
    the pass writes would reach the kernel's object."""
    names = {HostFunction.current().name}
    for node in ast.walk(s.definition):
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names.isdisjoint(helpers)


def _unversioned_aot_holds_the_code(s: _DeviceBodyState | _KernelDefState) -> bool:
    """Whether an unversioned AOT bundle may hold the code being generated
    (``lane_memory_order.unversioned_aot_holds_the_code``, asked of the
    pass's environment): the binding's own, or the code of a kernel whose
    stage this is (a companion root's code is the kernel's).  A standalone
    export of such a
    bundle takes a fixed set of Helion imports, so a pass whose calls need
    another one leaves the kernel as it is there.  No exported stage
    carries a knob of such a pass today (a bundle refuses the companion
    pipeline, and the stages of a split-K and a ragged-K GEMM, which a
    bundle does export, are rendered at configs that name none, and
    compute no extremum whose type the lane pairs, which need no knob,
    could read): a stage is asked so that it generates what its kernel
    generates, as the gate of ``cute_realign_packet_loads`` asks it."""
    from ..lane_memory_order import unversioned_aot_holds_the_code

    return unversioned_aot_holds_the_code(s.ctx.env)


def _fixed_point_sums_on(s: _KernelDefState) -> bool:
    """``cute_fixed_point_sums`` (``_fixed_point_flag``), but not for a kernel
    with a name of its own for one of the helpers the pass calls
    (``fixed_point_sums.HELPER_IMPORTS``, ``_names_no_helper``).  Such a
    kernel keeps its fp64 statements."""
    from ..fixed_point_sums import HELPER_IMPORTS

    if not _fixed_point_flag("cute_fixed_point_sums")(s):
        return False
    return _names_no_helper(s, HELPER_IMPORTS)


def _lane_quotients_on(s: _KernelDefState) -> bool:
    """``cute_lane_quotients``, but not in code that an unversioned AOT
    bundle may hold (``_unversioned_aot_holds_the_code``: the pair is a call
    of ``lane_quotients_runtime``, an import that a standalone export of
    such a bundle does not take, where it took the kernel's code with its
    two divisions), nor for a kernel with a name of its own for the helper
    the pass calls (``lane_quotients.HELPER_IMPORTS``,
    ``_names_no_helper``).  Such a kernel keeps its two divisions."""
    from ..lane_quotients import HELPER_IMPORTS

    if not s.ctx.config.get("cute_lane_quotients", False):
        return False
    if _unversioned_aot_holds_the_code(s):
        return False
    return _names_no_helper(s, HELPER_IMPORTS)


def _fixed_point_fold_on(s: _KernelDefState) -> bool:
    """``cute_fixed_point_fold`` (``_fixed_point_flag``), but not for a kernel
    with a name of its own for one of the helpers the fold calls
    (``fixed_point_fold.HELPER_IMPORTS``, ``_names_no_helper``).  Such a
    kernel keeps the conversion of its limb sums and its folds."""
    from ..fixed_point_fold import HELPER_IMPORTS

    if not _fixed_point_flag("cute_fixed_point_fold")(s):
        return False
    return _names_no_helper(s, HELPER_IMPORTS)


def _compensated_sums_on(s: _KernelDefState) -> bool:
    """``cute_compensated_sums``, but not in code that an unversioned AOT
    bundle may hold (``_unversioned_aot_holds_the_code``: the sums are calls
    of ``compensated_sums_runtime``, imports that a standalone export of
    such a bundle does not take), nor for a kernel with a name of its own
    for one of the helpers the pass calls (``compensated_sums.HELPER_IMPORTS``,
    ``_names_no_helper``).  Such a kernel keeps its fp64 statements."""
    from ..compensated_sums import HELPER_IMPORTS

    if not s.ctx.config.get("cute_compensated_sums", False):
        return False
    if _unversioned_aot_holds_the_code(s):
        return False
    return _names_no_helper(s, HELPER_IMPORTS)


def _widen_lane_words_on(s: _KernelDefState) -> bool:
    """Where the pairs are on (``_pair_lane_math_on``: the widened lanes are
    the pairs'), but not where ``share_row_invariant_operands`` is to stage
    an operand: under its knob, in a CTA of several row groups of a kernel
    it takes (the tests it starts with).  That pass stages an operand's
    packets of 16-bit carriers and leaves a packet of words its loads in
    every group; the knob asks for the image, so the operand's packets keep
    their carriers there, and with them every other packet of the kernel."""
    from ..share_row_invariant_operands import stores_a_row_before_its_reductions

    if not _pair_lane_math_on(s):
        return False
    dims = s.ctx.exact_thread_block_dims
    return not (
        s.ctx.config.get("cute_share_invariant_operands", False)
        and dims is not None
        and dims[1] * dims[2] >= 2
        and stores_a_row_before_its_reductions(HostFunction.current().device_ir)
    )


def _fast_math(s: _DeviceBodyState) -> bool:
    return s.ctx.fast_math


def _has_bounded_cache_request(s: _DeviceBodyState) -> bool:
    return s.bounded_cache_request is not None


def _has_indexed_rows(s: _DeviceBodyState) -> bool:
    return bool(_indexed_lanes(s))


def _has_exact_thread_block_dims(s: _DeviceBodyState) -> bool:
    return s.ctx.exact_thread_block_dims is not None


# ---------------------------------------------------------------------------
# Prologue: the atomics' leader guards, the collective lowerings and the
# launch shape
# ---------------------------------------------------------------------------


def _has_lane_fold_sites(s: _DeviceBodyState) -> bool:
    return bool(s.fn.cute_state.lanes.lane_fold_site_identities)


def _refuse_reductions_outside_their_lanes(s: _DeviceBodyState) -> None:
    from ..fold_lane_reductions import refuse_reductions_outside_their_lanes

    refuse_reductions_outside_their_lanes(
        s.kernel_body, s.fn.cute_state.lanes.lane_fold_site_identities
    )


def _guard_atomics_on_later_thread_axes(s: _DeviceBodyState) -> None:
    from ..atomic_ops import guard_atomics_on_later_thread_axes

    guard_atomics_on_later_thread_axes(s.kernel_body, s.fn)


def _lower_uniform_comparisons(s: _DeviceBodyState) -> None:
    from ..uniform_comparison import lower_uniform_comparisons

    s.kernel_body = lower_uniform_comparisons(
        s.kernel_body, s.fn, float_scalar_names=set(s.ctx.float_scalar_names)
    )


def _lower_collective_matmul(s: _DeviceBodyState) -> None:
    from ..collective_matmul import lower_collective_matmul

    s.kernel_body = lower_collective_matmul(
        s.kernel_body,
        s.fn,
        boundary_names=set(s.ctx.boundary_names),
        disjoint_pairs=s.ctx.proven_disjoint_tensor_pairs,
        rename_groups=s.ctx.rename_groups,
    )


def _lower_simt_gemm(s: _DeviceBodyState) -> None:
    from ..simt_gemm import lower_simt_gemm

    s.kernel_body = lower_simt_gemm(
        s.kernel_body, s.fn, rename_groups=s.ctx.rename_groups
    )


def _has_gathered_mma_tma_plan(s: _DeviceBodyState) -> bool:
    return any(
        plan.get("kind") == "gathered_mma_tma"
        for plan in cute_codegen_state(s.fn.codegen).wrapper_plans
    )


def _extend_gathered_mma_tma_launch(s: _DeviceBodyState) -> None:
    # A proved late region may introduce TMA objects supplied by
    # the wrapper and an explicit producer/consumer launch shape.
    s.args.extend(
        create_arg(name)
        for name in s.fn.wrapper_only_params
        if name not in s.wrapper_only_params
    )
    s.launch_shape = (288, 1, 1)


def _owned_block_dims(s: _DeviceBodyState) -> tuple[int, int, int] | None:
    return (
        s.fn.cute_state.lanes.collective_register_chain_block_dims
        or s.fn.cute_state.lanes.owned_root_block_dims
    )


def _has_owned_block_dims(s: _DeviceBodyState) -> bool:
    return _owned_block_dims(s) is not None


def _adopt_owned_block_dims(s: _DeviceBodyState) -> None:
    s.launch_shape = _owned_block_dims(s)


def _bounded_cache_prepare(s: _DeviceBodyState) -> None:
    request = s.bounded_cache_request
    assert request is not None
    ctx = s.ctx
    s.kernel_body = request.prepare(
        s.kernel_body,
        s.fn,
        s.param_args,
        ctx.constexpr_values,
        ctx.tensor_dtypes_str_skip,
        ctx.proven_disjoint_tensor_pairs,
    )
    if request.plan is not None:
        s.launch_shape = request.plan.launch_block


def freeze_pass_context(s: _DeviceBodyState) -> None:
    """Seal the launch shape, the block grid and the final signature into the
    context."""
    ctx = s.ctx
    exact_grid, block_grid_dims = _block_grid_dims(
        ctx.fn, ctx.env, ctx.constexpr_values
    )
    s.ctx = ctx.with_launch_shape(
        s.launch_shape,
        frozenset(arg.arg for arg in s.args),
        exact_grid,
        block_grid_dims,
    )


# ---------------------------------------------------------------------------
# Pre-rename stage: ``finalize_device_body``
# ---------------------------------------------------------------------------


def _has_packet_scan_rows(s: _DeviceBodyState) -> bool:
    return bool(s.fn.cute_state.lanes.packet_scan_rows)


def _expand_packet_scans(s: _DeviceBodyState) -> None:
    from ..packet_scans import expand_packet_scans

    lanes = s.fn.cute_state.lanes
    s.kernel_body = expand_packet_scans(
        s.kernel_body, lanes.packet_scan_rows, lanes.packet_scans, s.ctx.new_var
    )


def _finalize_shared_reduce_groups(s: _DeviceBodyState) -> None:
    # The strategies' launch shape is final here: size the
    # cross-warp shared reductions for the threads that launch
    # instead of the 1024-thread budget they were emitted against.
    # Declined when the body claimed a wider axis (a free
    # ``hl.arange`` thread axis the launcher adds to ``block=``);
    # the launcher checks the recorded shape against its launch.
    from ..finalize_reduce_groups import finalize_shared_reduce_groups_for_launch

    exact_thread_block_dims = s.ctx.exact_thread_block_dims
    assert exact_thread_block_dims is not None
    s.kernel_body, sized_for = finalize_shared_reduce_groups_for_launch(
        s.kernel_body,
        thread_block_dims=exact_thread_block_dims,
        claimed_axis_sizes=s.fn.codegen.launch_thread_axis_sizes(),
    )
    if sized_for is not None:
        s.fn.cute_state.lanes.shared_reduce_launch_block = sized_for


def _fuse_two_pass_loads(s: _DeviceBodyState) -> None:
    from ..early_sweep_loads import copy_early_sweep_loads
    from ..early_sweep_loads import drop_unused_early_loads
    from ..fuse_rolled_sweeps import fuse_independent_rolled_sweeps
    from ..fuse_two_pass_loads import fuse_two_pass_loads
    from ..memory_ops import note_proven_packet

    ctx = s.ctx
    exact_thread_block_dims = ctx.exact_thread_block_dims
    assert exact_thread_block_dims is not None
    # Skip fusion when ``cute_independent_reduction`` is enabled:
    # ``split_rolled_vector_sums`` splits a single-accumulator sweep whose
    # zero initializer sits immediately before the loop.
    if not _independent_reduction(s):
        s.kernel_body = fuse_independent_rolled_sweeps(
            s.kernel_body, rename_groups=ctx.rename_groups
        )
    # A later sweep's load of an operand no reduction reads goes in the first
    # sweep too, where the fuser below caches it; a copy it does not cache is
    # removed again after it.
    early = ctx.config.get("cute_early_sweep_loads", False) is True
    if early:
        s.kernel_body = copy_early_sweep_loads(
            s.kernel_body, ctx.tensor_dtypes_str_skip
        )
    if _zero_filled_packets(s):
        # A later sweep of a row reads such a packet from registers.
        note_proven_packet()
    s.kernel_body = fuse_two_pass_loads(
        s.kernel_body,
        ctx.constexpr_values,
        thread_block_dims=exact_thread_block_dims,
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        reload_modes=ctx.reload_modes,
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=ctx.proven_tensor_stride_values,
        dynamic_trip_counts=ctx.dynamic_trip_counts,
        binding_dtypes=s.fn.cute_state.uniform_cutoff_dtypes,
        rename_groups=ctx.rename_groups,
        forwardable_tensors=(
            _scratch_tensor_names(s)
            if ctx.config.get("cute_scratch_forwarding", False)
            else frozenset()
        ),
        # Not where a later pass needs a sweep's own values: the split of
        # rolled vector sums and the rolled cluster online pair.
        carry_vector_values=not (_independent_reduction(s) or _cluster_warp_online(s)),
        cache_gathers=ctx.config.get("cute_cached_gathers", False) is True,
        predicated_tensors=_only_loaded(s).keys(),
    )
    if early:
        s.kernel_body = drop_unused_early_loads(s.kernel_body)


def _unroll_proved_warp_rows(s: _DeviceBodyState) -> None:
    from ..warp_row_unroll import unroll_proved_sweeps

    unroll_proved_sweeps(s.fn, s.kernel_body)


def _scratch_tensor_names(s: _DeviceBodyState) -> frozenset[str]:
    """The kernel arguments that are kernel-local scratch tensors (found
    once; the forwarding and the store drop both ask).  Not a placeholder
    argument: the kernel also reaches its memory through objects the host
    wrapper builds (TMA descriptors), under other names."""
    if s.scratch_tensor_names is None:
        from ...scratch_tensors import kernel_local_scratch

        scratch = kernel_local_scratch(HostFunction.current())
        s.scratch_tensor_names = frozenset(
            arg.name
            for arg in s.fn.arguments
            if isinstance(arg, TensorArg)
            and arg.name not in s.fn.placeholder_args
            and scratch.holds(arg.fake_value)
        )
    return s.scratch_tensor_names


def _drop_scratch_stores(s: _DeviceBodyState) -> None:
    # After the reloads ``fuse_two_pass_loads`` serves from registers: a
    # kernel-local scratch tensor no load reads any more has dead stores.
    from ..drop_scratch_stores import drop_scratch_stores

    if names := _scratch_tensor_names(s):
        s.kernel_body = drop_scratch_stores(s.kernel_body, names)


def _integer_parameter_names(ctx: PassContext) -> frozenset[str]:
    return frozenset(ctx.constexpr_values) | (
        ctx.param_uniform_names - ctx.float_scalar_names
    )


def _vectorize_branch_local_persistent_fragments(s: _DeviceBodyState) -> None:
    # Some exact persistent fragments have addresses defined only
    # inside a runtime branch (for example a loaded state-slot index),
    # so the normal root-wrapper hoist cannot legally reference them.
    # Their lowering markers survive the reduction split and load
    # fuser; place one vector transaction beside the earliest surviving
    # constexpr sweep and erase every unhandled marker here.
    from .._ast_pass_utils import call_path_str
    from .._ast_pass_utils import names_read
    from ..cache_policy_loads import hint_wide_packets
    from ..hoist_lane_invariant_loads import integral_bound_names
    from ..hoist_lane_invariant_reductions import _rmem_declaration
    from ..memory_ops import _cute_address_is_traced
    from ..memory_ops import note_proven_packet
    from ..memory_ops import picks_rows_in_packets
    from ..packet_access import PERSISTENT_BRANCH_VEC_LOAD
    from ..persistent_branch_vec import vectorize_branch_local_persistent_fragments

    ctx = s.ctx
    indexed_lanes = _indexed_lanes(s)
    lanes = s.fn.cute_state.lanes
    predicated_lanes = {**lanes.vector_row_lanes, **lanes.unrolled_masked_row_lanes}
    integer_tensors = frozenset(
        name
        for name, dtype in ctx.tensor_dtypes_str_skip.items()
        if dtype in CUTLASS_INTEGER_TYPE_NAMES
    )
    # A loaded base that the load fuser keeps for the next sweep of the row.
    integer_caches = {
        declaration[0]
        for statement in iter_statements(s.kernel_body)
        if (declaration := _rmem_declaration(statement)) is not None
        and declaration[1].dtype in CUTLASS_INTEGER_TYPE_NAMES
    }
    integers = (
        integral_bound_names(
            s.kernel_body,
            integer_names=_integer_parameter_names(ctx),
            noninteger_names=ctx.float_scalar_names,
            integer_tensors=set(integer_tensors),
            rename_groups=ctx.rename_groups,
            integer_tables=integer_caches,
            comparisons=True,
        )
        if predicated_lanes or indexed_lanes or lanes.picked_row_lanes
        else ()
    )
    only_loaded = _only_loaded(s)
    # (Which of the marked loads a tensor that the kernel writes would get as packets
    # is not asked: the refusals behind this pass are few.)
    if any(
        isinstance(node, ast.Call)
        and call_path_str(node.func) == PERSISTENT_BRANCH_VEC_LOAD
        and names_read(node) & only_loaded.keys()
        for statement in s.kernel_body
        for node in ast.walk(statement)
    ):
        note_proven_packet()
    s.kernel_body = vectorize_branch_local_persistent_fragments(
        s.kernel_body,
        proven_disjoint_tensor_pairs=s.ctx.proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=s.ctx.proven_tensor_stride_values,
        wide_packet_hints=hint_wide_packets(s.ctx.config.cute_wide_packet_hints),
        rename_groups=s.ctx.rename_groups,
        chunked_lanes=s.fn.cute_state.lanes.chunked_reduction_lanes,
        predicated_lanes=predicated_lanes,
        integers=frozenset(integers),
        integer_tensors=integer_tensors,
        only_loaded={
            name: _cute_address_is_traced(ctx.env, tensor)
            for name, tensor in only_loaded.items()
        },
        indexed_lanes=indexed_lanes,
        picked_lanes=lanes.picked_row_lanes,
        picked_tensors=frozenset(
            name
            for name, tensor in only_loaded.items()
            if lanes.picked_row_lanes and picks_rows_in_packets(s.fn.codegen, tensor)
        ),
    )


def _only_loaded(s: _DeviceBodyState) -> dict[str, torch.Tensor]:
    """The tensor arguments that the kernel never writes, by name
    (``memory_ops._cute_only_loaded``)."""
    from ..memory_ops import _cute_only_loaded

    return {
        argument.name: argument.fake_value
        for argument in s.fn.arguments
        if isinstance(argument, TensorArg)
        and _cute_only_loaded(s.fn.codegen, argument.fake_value)
    }


def _lane_memory_facts(s: _DeviceBodyState) -> MemoryFacts:
    """The device function's tensor arguments, all of them, the pairs
    proven disjoint and the arguments the kernel may store through, for the
    passes that change the order of accesses between threads
    (``MemoryFacts.proven_apart``): the loops of their own behind a lane
    loop's reductions, the shared cache of jammed grid lanes."""
    from ..lane_memory_order import device_memory_facts

    return device_memory_facts(s.fn, s.ctx.proven_disjoint_tensor_pairs, s.kernel_body)


def _hoist_warp_reduce_from_vloop(s: _DeviceBodyState) -> None:
    # Hoist warp reductions out of constexpr V-loops to collapse
    # 4 per-V-lane warp reductions into 1 V-fold + 1 warp reduce.
    # For online softmax style kernels this drops per-row reductions
    # from ~396 to ~99 (4x fewer SHFL trees).  The collapse stage needs
    # the post-rename canonical map to see through loop-carried alias
    # vars (``v_1`` renaming to ``mi``).
    from ..hoist_warp_reduce import KernelTensors
    from ..hoist_warp_reduce import hoist_warp_reduce_from_vloop

    s.kernel_body = hoist_warp_reduce_from_vloop(
        s.kernel_body,
        reduce_input_dtypes=s.fn.cute_state.lanes.reduce_input_dtypes,
        running_sum_accumulators=s.fn.cute_state.lanes.matmul_running_sums,
        rename_groups=s.ctx.rename_groups,
        unfoldable_vec_lanes=s.fn.cute_state.lanes.unfoldable_vec_lanes,
        tensors=KernelTensors(
            s.ctx.tensor_arg_names, frozenset(s.ctx.proven_disjoint_tensor_pairs)
        ),
        own_block_sites=s.fn.cute_state.lanes.lane_fold_site_identities,
        memory=_lane_memory_facts(s),
        lifted=s.lifted_refusals,
    )


def _refuse_reductions_left_in_their_lanes(s: _DeviceBodyState) -> None:
    from ..hoist_warp_reduce import refuse_reductions_left_in_their_lanes

    # The kernel's device functions so far (a launch of ordered phases, a
    # root of the companion pipeline, the kernel beside its bounded variant)
    # and this one for those behind it: ``refuse_reductions_left_in_a_kernel``.
    left = refuse_reductions_left_in_their_lanes(
        s.kernel_body,
        s.fn.cute_state.lanes.lane_fold_reduce_sites,
        s.lifted_refusals,
        s.fn.cute_state.lanes.unfoldable_vec_lanes,
        earlier=rendered_lane_reduces(),
    )
    lane_reduce_lists()[-1].append((tuple(s.lifted_refusals), left))


def _insert_deferred_barriers(s: _DeviceBodyState) -> None:
    from ..lane_loops.barriers import insert_deferred_barriers

    s.kernel_body = insert_deferred_barriers(s.kernel_body)


def _has_simt_cluster(s: _DeviceBodyState) -> bool:
    return s.fn.cute_state.lanes.simt_cluster_n > 1


def _eliminate_duplicate_cluster_maxima(s: _DeviceBodyState) -> None:
    from ..duplicate_reduction_carries import eliminate_duplicate_cluster_maxima

    s.kernel_body = eliminate_duplicate_cluster_maxima(
        s.kernel_body, s.ctx.constexpr_values, s.ctx.rename_groups
    )


def _bounded_cache_cache(s: _DeviceBodyState) -> None:
    request = s.bounded_cache_request
    assert request is not None
    s.kernel_body, s.private_fragments = request.cache(
        s.kernel_body, s.ctx.constexpr_values, s.ctx.rename_groups
    )


def _peel_vector_tails(s: _DeviceBodyState) -> None:
    from ..peel_vector_tails import peel_vector_tails
    from ..peel_vector_tails import tensor_facts
    from ..smem_footprint import persistent_loop

    grid = s.ctx.block_grid_dims
    s.kernel_body = peel_vector_tails(
        s.kernel_body,
        s.ctx.constexpr_values,
        thread_block_dims=s.ctx.exact_thread_block_dims,
        tensor_facts=tensor_facts(s.fn),
        new_var=s.ctx.new_var,
        persistent_loop=persistent_loop(s.fn.pid),
        rename_groups=s.ctx.rename_groups,
        # The launch's block grid where every extent is proven: a static
        # flat launch's, or an XYZ launch's, whose extents are static or
        # input sizes the cache key fixes (``_block_grid_dims``).
        block_grid_dims=(
            cast("tuple[int, int, int]", grid)
            if s.ctx.exact_grid and None not in grid
            else None
        ),
    )


def _copied_rows(s: _DeviceBodyState) -> frozenset[str]:
    """The lanes of the full slices that nothing reduces, scans or contracts.

    None in code that an unversioned AOT bundle may hold
    (``unversioned_aot_holds_the_code``: the binding's own, or a stage of a
    kernel that such a bundle holds): the bundle launches the code for
    inputs at any base residue, and its export has no import of the packet
    stores."""
    from ..lane_memory_order import unversioned_aot_holds_the_code
    from ..reduction_coordinates import combined_block_ids

    env = s.ctx.env
    if unversioned_aot_holds_the_code(env):
        return frozenset()
    combined = combined_block_ids(s.fn.codegen)
    return frozenset(
        lane
        for lane, block_id in s.fn.cute_state.lanes.full_slice_lanes.items()
        if env.canonical_block_id(block_id) not in combined
    )


def _indexed_lanes(s: _DeviceBodyState) -> dict[str, str]:
    """The lanes of the rows whose packets ``cute_indexed_packets`` adds, each with
    the lane's index.  The affine packet pass takes the copies that an index places
    (``rows_stored_by_index``), their stores too."""
    lanes = s.fn.cute_state.lanes
    rows = {
        **lanes.vector_row_lanes,
        **lanes.indexed_row_lanes,
        **lanes.unrolled_masked_row_lanes,
    }
    if (
        not rows
        or not _config_flag("cute_indexed_packets")(s)
        or _unversioned_aot_holds_the_code(s)
    ):
        return {}
    from ..reduction_coordinates import rows_stored_by_index

    env = s.ctx.env
    placed = rows_stored_by_index(s.fn.codegen)
    return {
        lane: index
        for lane, index in rows.items()
        if (block := lanes.full_slice_lanes.get(lane)) is None
        or env.canonical_block_id(block) not in placed
    }


def _vectorize_affine_tile_lanes(s: _DeviceBodyState) -> None:
    from ..affine_vector_io import _moved_tensors
    from ..affine_vector_io import vectorize_affine_tile_lanes
    from ..lane_memory_order import unversioned_aot_holds_the_code
    from ..promote_output_axis import launches_traced_tensors

    copied_rows = _copied_rows(s)
    # The rows of ``cute_indexed_packets`` load packets with a predicate, and store
    # as they do without the option.
    predicated_tensors = _only_loaded(s).keys() if _indexed_lanes(s) else frozenset()
    moved = _moved_tensors(s.ctx.env, s.fn)
    # Only then the root loops behind the first one, the updates in place and the loops
    # with ``mul.rn`` take packets.  The wrapper of
    #     rows = x.new_empty((8, max(limits.n, 64)))
    # reads limits.n at each call, and the trace has 64 as a literal: with 65 values in a
    # row, the second one starts off a packet's boundary, and a packet of it stops the GPU
    # (cudaErrorMisalignedAddress).  And in the place of
    #     rows = (x.new_empty((8, 64)), x)[limits.which]
    # a call can have x: a packet that is loaded ahead of the stores of the lanes has the
    # values from before them.
    fixed_bases = launches_traced_tensors(s.fn)
    uneven_tiles = s.fn.cute_state.lanes.uneven_tiles if fixed_bases else {}
    store_tiers = bool(s.ctx.config.get("cute_store_packet_tiers", False))
    # ``cute_pointer_packets`` acts in a kernel with static shapes and
    # ``index_dtype=torch.int32`` only (``register_search_surface`` offers
    # it to no other): elsewhere the lanes of a stack tensor stay single
    # elements whatever a config names.  The index type is the one the
    # kernel is bound with (``env.index_dtype``): a narrower one, which the
    # backend widens to 32 bits in generated code, does not get the knob.
    device_pointers = (
        s.ctx.config.cute_pointer_packets
        and s.ctx.env.settings.static_shapes
        and s.ctx.env.index_dtype == torch.int32
    )
    # Not in code that an unversioned AOT bundle may hold
    # (``unversioned_aot_holds_the_code``: the binding's own, or a stage of
    # a kernel that such a bundle holds): the bundle launches the code for
    # inputs at any base residue, where a lane loop with assembly stored
    # single elements, at any address, before the knob.
    held = unversioned_aot_holds_the_code(s.ctx.env)
    inline_asm = s.ctx.config.cute_asm_packets and not held
    # Nor is a packet conditioned on its own mask there: its predicated load
    # is a helper of ``masked_packet_load``, an import that a standalone
    # export of such a bundle does not take, where the same loop's packets
    # were plain loads before the knob.
    masked_packets = s.ctx.config.cute_masked_packets and not held
    # Nor is a load realigned there: its packets are a helper of
    # ``realigned_packet_load``, such an import too, and rest on the tensor's
    # base residue for rows that ran the scalar loop before the knob.  Nor
    # in a kernel with a tensor that not every launch has with the layout
    # of the trace (``launches_traced_tensors``): ``fixed_bases`` holds
    # both.  The knob takes the guard of the loaded rows away, the loop's
    # other packets rest on the traced strides, and a realigned load reads
    # up to the traced end of its tensor, where the trace has as a literal
    # what the wrapper reads at each call to make a tensor by a value that
    # the key does not hold, to pick one or to resize one (KNOWN_GAPS.md,
    # dispatch-does-not-key-guarded-values).
    realign_loads = (
        bool(s.ctx.config.get("cute_realign_packet_loads", False)) and fixed_bases
    )
    # Nor are a flat tile's coordinates joined there: the packets of a part
    # of a concatenation load under their part's mask, through that helper
    # too, where the same loop loaded single elements before the knob.  As
    # for the realigned loads, the binding is the one whose code this is
    # (``_unversioned_aot_holds_the_code``), and every tensor of the kernel
    # one that each launch has with the layout of the trace
    # (``launches_traced_tensors``): ``fixed_bases`` holds both.
    merged_flat = (
        bool(s.ctx.config.get("cute_merged_flat_packets", False)) and fixed_bases
    )
    # The lane loops ``fold_lane_reductions`` folds (planned behind this
    # pass, from these sites) keep the lanes of an extremum as they are,
    # and their loads the one guard they have.
    fold_sites = s.fn.cute_state.lanes.lane_fold_reduce_sites
    # Nor does a loop that loaded single elements there take packets: the
    # narrower tiers of a load under ``cute_store_packet_tiers`` and the
    # lanes of an extremum rest on the tensor's base residue, as a
    # realigned load does.
    unversioned_aot = _unversioned_aot_holds_the_code(s)
    if s.bounded_cache_request is not None:
        s.kernel_body = vectorize_affine_tile_lanes(
            s.kernel_body,
            s.fn,
            s.ctx.constexpr_values,
            private_fragments=s.private_fragments,
            float_names=s.ctx.float_scalar_names,
            store_tiers=store_tiers,
            launch=_launch_extents(s),
            device_pointers=device_pointers,
            inline_asm=inline_asm,
            masked_packets=masked_packets,
            copied_rows=copied_rows,
            predicated_tensors=predicated_tensors,
            moved=moved,
            fixed_bases=fixed_bases,
            # As the packets above: a loop with ``mul.rn`` loaded single elements, at
            # any address.
            rounded_products=fixed_bases,
            uneven_tiles=uneven_tiles,
            realign_loads=realign_loads,
            merged_flat=merged_flat,
            fold_sites=fold_sites,
            unversioned_aot=unversioned_aot,
        )
    else:
        s.kernel_body = vectorize_affine_tile_lanes(
            s.kernel_body,
            s.fn,
            s.ctx.constexpr_values,
            float_names=s.ctx.float_scalar_names,
            store_tiers=store_tiers,
            launch=_launch_extents(s),
            device_pointers=device_pointers,
            inline_asm=inline_asm,
            masked_packets=masked_packets,
            copied_rows=copied_rows,
            predicated_tensors=predicated_tensors,
            moved=moved,
            fixed_bases=fixed_bases,
            # As the packets above: a loop with ``mul.rn`` loaded single elements, at
            # any address.
            rounded_products=fixed_bases,
            uneven_tiles=uneven_tiles,
            realign_loads=realign_loads,
            merged_flat=merged_flat,
            fold_sites=fold_sites,
            unversioned_aot=unversioned_aot,
        )


def _pack_lane_adds(s: _DeviceBodyState) -> None:
    from ..atomic_packets import pack_lane_adds

    s.kernel_body = pack_lane_adds(s.kernel_body, s.fn, s.ctx.constexpr_values)


def _merge_literal_offset_loads(s: _DeviceBodyState) -> None:
    from ..literal_offset_loads import merge_literal_offset_loads

    s.kernel_body = merge_literal_offset_loads(s.kernel_body, s.fn)


def _fuse_fp4_pair_dot(s: _DeviceBodyState) -> None:
    # Replace a byte-by-byte fp4 x fp4 decode-multiply-add chain over
    # two merged 8-byte vectors with the exact f16x2 group dot
    # (``quantized_helpers.float4_e2m1fn_x16_dot_float32``).
    from ..fuse_fp4_pair_dot import fuse_fp4_pair_dot

    s.kernel_body = fuse_fp4_pair_dot(s.kernel_body, rename_groups=s.ctx.rename_groups)


def _merge_sibling_v_loops(s: _DeviceBodyState) -> None:
    # Merge adjacent constexpr V-loops that share an identical
    # statement prefix.  Caches the last common per-V-lane value
    # into a register fragment so V-loop 2's bitcast/cast chain
    # disappears and the SASS scheduler can issue V-loop 2's
    # arithmetic without waiting for V-loop 1's results.
    from ..merge_sibling_v_loops import merge_sibling_v_loops

    s.kernel_body = merge_sibling_v_loops(s.kernel_body)


def _optimize_vector_reductions(s: _DeviceBodyState) -> None:
    from ..vector_reduction_packets import optimize_vector_reductions

    config = s.ctx.config
    s.kernel_body = optimize_vector_reductions(
        s.kernel_body,
        s.ctx.constexpr_values,
        thread_block_dims=s.ctx.exact_thread_block_dims,
        independent_accumulators=config.get("cute_independent_reduction", False)
        is True,
        replicated_single_use=config.get("cute_replicated_reduction", False) is True,
        unroll_packets=config.get("cute_vector_packet_unroll", False) is True,
    )


def _hoist_lane_invariant_reductions(s: _DeviceBodyState) -> None:
    # A persistent row tile may repeat a row-invariant Q/K norm (and
    # its warp reduction) once for every compile-time row lane.  Wide
    # row tiles are useful only if that setup is shared.  Unswitch a
    # proven-uniform terminal guard and move complete, pure invariant
    # reduction slices before the row loop.  Runtime storage facts are
    # required before a load may cross any loop write.
    from ..hoist_lane_invariant_reductions import hoist_lane_invariant_reductions

    ctx = s.ctx
    s.kernel_body = hoist_lane_invariant_reductions(
        s.kernel_body,
        tensor_names=set(ctx.tensor_dtypes_str_skip),
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        rename_groups=ctx.rename_groups,
        uniform_names=set(ctx.signature_names),
        float_scalar_names=set(ctx.float_scalar_names),
        thread_block_dims=ctx.exact_thread_block_dims,
    )


def _hoist_indexed_row_bases(s: _DeviceBodyState) -> None:
    # A row at a gathered base (``x[1024 * idx[tile_y][:, None] + r]``): each
    # sweep loads the base once per lane.  Its packets read it in front of the
    # lane loop, and sweeps that read one base share their packets.
    _hoist_lane_invariant_loads(s, indexed_lanes=_indexed_lanes(s))


def _hoist_lane_invariant_loads(
    s: _DeviceBodyState, *, indexed_lanes: Collection[str] | None = None
) -> None:
    # A lane-invariant scalar load (a dropout seed read from a tensor) that
    # a lane split left in its sweep is issued once per lane, and LLVM keeps
    # the integer arithmetic on it (the Philox key schedule) in the loop as
    # well.  Integer loads only, so no float operand moves.
    from ..hoist_lane_invariant_loads import hoist_lane_invariant_loads

    ctx = s.ctx
    s.kernel_body = hoist_lane_invariant_loads(
        s.kernel_body,
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        rename_groups=ctx.rename_groups,
        integer_names=_integer_parameter_names(ctx),
        float_names=ctx.float_scalar_names,
        indexed_lanes=indexed_lanes,
        only_loaded=() if indexed_lanes is None else _only_loaded(s),
    )


def _hoist_factored_reductions(s: _DeviceBodyState) -> None:
    from ..factor_affine_reductions import hoist_factored_reductions

    s.kernel_body = hoist_factored_reductions(
        s.kernel_body,
        fast_math=True,
    )


def _fuse_fp8_pair_decode(s: _DeviceBodyState) -> None:
    # Fuse adjacent per-lane fp8 decodes in the SIMT matmul V-loop
    # into one ``cvt.rn.f16x2.e4m3x2`` (decode 2 e4m3 bytes per
    # instruction) — halves the decode instruction count on the
    # skinny-M fp8 GEMV path.
    from ..fuse_fp8_pair_decode import fuse_fp8_pair_decode

    s.kernel_body = fuse_fp8_pair_decode(s.kernel_body)


def _hoist_loop_invariant_recips(s: _DeviceBodyState) -> None:
    # Under fast_math, hoist loop-invariant floating-point
    # divisions out of inner tile loops, replacing each
    # ``x / scalar`` with a hoisted ``inv = 1.0 / scalar`` +
    # ``x * inv`` in the loop body.  B200 div is ~22 cycles vs ~2
    # for multiply, so the softmax consume sweep (~12672 divides
    # per row) sees a measured +20% bench gain on (4096, 12672)
    # fp16.  The rewrite rounds differently and fires only in the
    # loops a config creates, so it needs the setting.  The rename map
    # lets the invariance analysis treat ``v_1_0`` (renamed to ``mi``
    # by ast_rename below) as an assignment to ``mi``; without it the
    # FMA hoist would classify ``mi`` as loop-invariant in the reduce
    # loop and capture its stale initial value.
    from ..hoist_loop_invariant_recip import hoist_loop_invariant_recips

    s.kernel_body = hoist_loop_invariant_recips(
        s.kernel_body,
        rename_groups=s.ctx.rename_groups,
        fast_math=s.ctx.fast_math,
        # In a guarded online softmax the denominator used a changing
        # center before the three-sweep rewrite. Multiplying a large
        # invariant maximum by log2(e) first can overflow, even for x - x.
        distribute_scale=not cute_env_state(s.ctx.env).guarded_online_softmax,
    )


def _not_matmul_kernel(s: _DeviceBodyState) -> bool:
    return not s.ctx.matmul_kernel


def _contracts_products(s: _DeviceBodyState) -> bool:
    """``fuse_fma``'s gate: not a matmul kernel, and ``Settings.fp_contraction``
    on.  Off, ``t = a * b; w = t + c`` keeps its multiply and add, which
    libNVVM's ``-fma=0`` (``config_compile_options``) emits as ``mul.rn.f32``
    and ``add.rn.f32``; the contraction ``w = cute.math.fma(a, b, c)`` is an
    explicit FMA, which ``-fma=0`` keeps."""
    return not s.ctx.matmul_kernel and s.ctx.fp_contraction


def _may_contract(s: _DeviceBodyState) -> bool:
    """The gate of the fast-math packings that contract as they pack: a pair
    of ``acc = acc + a * b`` lanes becomes one ``cute.arch.fma_packed_f32x2``
    (``pack_fp32_constexpr_loops``, and ``hoist_packed_factored_reductions``
    over its loops) and a bf16 recurrence's update a BF16x2 FMA
    (``pack_bf16_recurrences``), explicit FMAs that ``-fma=0`` keeps.
    Without ``Settings.fp_contraction`` they skip the kernel, as without
    ``fast_math``."""
    return s.ctx.fp_contraction


def _fuse_fma(s: _DeviceBodyState) -> None:
    # Contract single-use fp32 ``t = a*b; w = t + c`` chains into
    # ``cute.math.fma``.  libNVVM contracts some multiply-adds itself
    # (``out = x * y + z`` compiles to fma.rn.f32,
    # ``test_fp_contraction.py``) but not every chain the backend emits
    # (a bf16 gelu kept FMUL + FADD chains, ``fuse_fma.py``).  Triton
    # contracts by default, so this brings cute numerics closer to the
    # triton backend.
    from ..fuse_fma import fuse_fma

    s.kernel_body = fuse_fma(
        s.kernel_body,
        rename_groups=s.ctx.rename_groups,
        fp32_extrema=bool(s.ctx.config.get("cute_fmnmx_extrema", False)),
    )


def _ring_mma_dot(s: _DeviceBodyState) -> None:
    # ``cute_dot_ring_mma``: the GEMV dot on a ``(T, 1, 1)`` block streams the
    # row tile through a cp.async ring in shared memory and multiplies on
    # ``mma.sync`` fragments (``cute/ring_mma_dot.py``).  The knob-off code is
    # regenerated when no dot takes the rewrite.
    from ..memory_ops import cute_tensor_base_is_aligned
    from ..memory_ops import cute_tensor_is_empty
    from ..ring_mma_dot import RING_DEFAULT_SPLIT
    from ..ring_mma_dot import RING_DEFAULT_STAGES
    from ..ring_mma_dot import RING_SPLIT_KEY
    from ..ring_mma_dot import RING_STAGES_KEY
    from ..ring_mma_dot import RingMmaNotApplied
    from ..ring_mma_dot import ring_mma_dot
    from ..ring_mma_dot import ring_mma_smem_budget

    fn = s.fn
    env = s.ctx.env
    config = s.ctx.config.config
    ring_fact = cute_fragment_mma_fact(env.config_spec)
    ring_rows: object = None
    ring_chunk: object = None
    ring_k_var: str | None = None
    ring_rows_var: str | None = None
    if (
        ring_fact is not None
        and ring_fact.m_block_id is not None
        and ring_fact.k_block_id is not None
    ):
        ring_rows = env.block_sizes[ring_fact.m_block_id].from_config(fn.config)
        ring_chunk = env.block_sizes[ring_fact.k_block_id].from_config(fn.config)
        # A cache read only: ``block_size_var`` would lift a new constexpr
        # argument after the host call was emitted.
        ring_k_var = fn.block_size_var_cache.get((ring_fact.k_block_id,))
        ring_rows_var = fn.block_size_var_cache.get((ring_fact.m_block_id,))
    s.kernel_body, ring_fired = ring_mma_dot(
        s.kernel_body,
        thread_block_dims=s.ctx.exact_thread_block_dims,
        rows=ring_rows if isinstance(ring_rows, int) else None,
        chunk=ring_chunk if isinstance(ring_chunk, int) else None,
        stages=cast("int", config.get(RING_STAGES_KEY, RING_DEFAULT_STAGES)),
        split=cast("str", config.get(RING_SPLIT_KEY, RING_DEFAULT_SPLIT)),
        k_block_var=ring_k_var,
        tensors={
            arg.name: arg.fake_value
            for arg in fn.arguments
            if isinstance(arg, TensorArg)
        },
        aligned={
            arg.name
            for arg in fn.arguments
            if isinstance(arg, TensorArg)
            and cute_tensor_base_is_aligned(env, arg.fake_value, 16)
        },
        nonempty={
            arg.name
            for arg in fn.arguments
            if isinstance(arg, TensorArg)
            and cute_tensor_is_empty(env, arg.fake_value) is False
        },
        new_var=s.ctx.new_var,
        rows_block_var=ring_rows_var,
        rename_groups=s.ctx.rename_groups,
        smem_budget=ring_mma_smem_budget(env.device, s.ctx.target_device_capability),
        target_device_capability=s.ctx.target_device_capability,
    )
    if not ring_fired:
        raise RingMmaNotApplied


def _fragment_mma_dot(s: _DeviceBodyState) -> None:
    # ``cute_dot_fragment_mma``: a GEMV's scalar dot fallback (16-bit
    # packets, fp32 per-element FMAs, a grouped shuffle sum over the K
    # threads) on an (8, 4, 1) thread block runs on ``mma.sync`` fragments
    # instead (``cute/fragment_mma_dot.py``); the lane unroll then hoists the
    # fragment packets like any other packet loads.  The knob-off code is
    # regenerated when no dot takes the rewrite.
    from ..fragment_mma_dot import FragmentMmaNotApplied
    from ..fragment_mma_dot import fragment_mma_dot

    s.kernel_body, fragment_fired = fragment_mma_dot(
        s.kernel_body,
        thread_block_dims=s.ctx.exact_thread_block_dims,
        new_var=s.ctx.new_var,
        target_device_capability=s.ctx.target_device_capability,
    )
    if not fragment_fired:
        raise FragmentMmaNotApplied


def _plan_lane_unroll(s: _DeviceBodyState) -> None:
    # ``cute_lane_unroll`` without vector-loop sinking, or with a sunk
    # nest whose lane loops the sinking pass left rolled (their loads
    # were persistent markers, now packets, or none could go first): unroll
    # the lane loops (of a grid or device-loop tile axis, of a looped
    # reduction's chunk, of a persistent reduction row) at trace time with
    # every unrolled lane's loads (packets and scalars alike) issued before
    # the first lane's compute.  The knob-off code is regenerated when no
    # loop takes the unroll.
    from ..fold_lane_reductions import lanes_with_sites

    fn = s.fn
    lane_unroll = cast("int", s.ctx.config.config.get("cute_lane_unroll", 1))
    s.sinking = bool(s.ctx.config.config.get("cute_vloop_sink"))
    s.knob_unroll = (
        lane_unroll
        if lane_unroll > 1
        and not (s.sinking and fn.cute_state.lanes.vloop_sink_unrolled)
        # (There it is the packets of a round.)
        and not fn.cute_state.lanes.packet_scan_rows
        else 1
    )
    # The vectorized lane loops of a reduced block whose per-lane
    # cross-thread reductions are still inside them unroll completely
    # whatever the knob says, and those reductions are folded across
    # the trace-time lanes below.  A lane loop an earlier pass already
    # reduces once after (the combine moved out of it) keeps its code.
    s.fold_sites = fn.cute_state.lanes.lane_fold_reduce_sites
    s.folded_lanes = lanes_with_sites(s.kernel_body, s.fold_sites)


def _wants_lane_unroll(s: _DeviceBodyState) -> bool:
    return s.knob_unroll > 1 or bool(s.folded_lanes)


def _named_like_a_packet_load_helper() -> bool:
    """Whether the kernel's host function has the name of a packet load
    helper (``cache_policy_loads.PACKET_LOAD_HELPERS``) or of the module a
    packet reads its vector type from (``ir``).  The generated
    module defines the host function, by the user's name for it, after its
    imports, so a call of the helper that a pass writes into such a kernel
    reaches the kernel's function, and so does ``ir.VectorType``.  (A
    parameter of that name is no such case: the device function has
    another name for it.)"""
    from ..cache_policy_loads import PACKET_LOAD_HELPERS

    name = HostFunction.current().name
    return name == "ir" or any(name == helper.name for helper in PACKET_LOAD_HELPERS)


def _guarded_packets_lead(s: _DeviceBodyState) -> bool:
    """Whether the lane unroll issues the packets that lead a guarded branch
    in its load phase, predicated on the branch's guard
    (``unroll_lane_loads.GuardedPackets``).  Not

    - in code that an unversioned AOT bundle may hold
      (``_unversioned_aot_holds_the_code``: the binding's own, or a stage of
      a kernel that such a bundle holds): the predicated load is a helper of
      ``masked_packet_load``, an import that a standalone export of such a
      bundle does not take (as for ``cute_masked_packets``,
      ``_vectorize_affine_tile_lanes``);
    - for a kernel whose host function has that helper's name
      (``_named_like_a_packet_load_helper``);
    - where a tensor the kernel stores through is not proven apart, for
      every call the code serves, from every other tensor of the device
      function (``MemoryFacts.proven_apart``): a later lane's packet then
      loads ahead of an earlier lane's stores, and a call that hands the
      kernel one memory under two names (an Inductor graph's buffers, a
      module exported without its storage facts) would read what the
      rolled lanes had stored over.

    There the guarded packets stay in their branch, and the unroll takes
    what else it can (a load ahead of the branch, another loop); the
    knob-off code is generated when nothing takes it."""
    return (
        not _unversioned_aot_holds_the_code(s)
        and not _named_like_a_packet_load_helper()
        and _lane_memory_facts(s).proven_apart()
    )


def _unroll_lane_loads(s: _DeviceBodyState) -> None:
    # Issue all of a lane loop's loads before its first store (ptxas
    # cannot prove the store doesn't alias the next iteration's load,
    # so unsplit loops keep only ONE load in flight per thread; the
    # triton backend and handwritten CuTe kernels both load the whole
    # tile fragment first).
    from ..unroll_lane_loads import GuardedPackets
    from ..unroll_lane_loads import LaneUnrollNotApplied
    from ..unroll_lane_loads import unroll_lane_loads

    s.kernel_body, unrolled = unroll_lane_loads(
        s.kernel_body,
        s.knob_unroll,
        s.ctx.new_var,
        forced_full=s.folded_lanes,
        constexpr_values=s.ctx.constexpr_values,
        rename_groups=s.ctx.rename_groups,
        guarded_packets=GuardedPackets(s.ctx.tensor_arg_names, s.ctx.rename_groups)
        if s.knob_unroll > 1 and _guarded_packets_lead(s)
        else None,
    )
    # With sinking the knob belongs to the sunk nest's lane loops
    # (``_normalize_cute_lane_knobs``); a nest that offers none
    # keeps its code rather than regenerating knob-off.
    if s.knob_unroll > 1 and not unrolled and not s.sinking:
        raise LaneUnrollNotApplied


def _has_folded_lanes(s: _DeviceBodyState) -> bool:
    return bool(s.folded_lanes)


def _fold_lane_reductions(s: _DeviceBodyState) -> None:
    from ..fold_lane_reductions import fold_lane_reductions

    s.kernel_body = fold_lane_reductions(
        s.kernel_body,
        {lane: keys for lane, keys in s.fold_sites.items() if lane in s.folded_lanes},
        s.ctx.new_var,
        s.ctx.rename_groups,
        _lane_memory_facts(s),
    )


def _stash_sibling_lane_loads(s: _DeviceBodyState) -> None:
    from ..stash_lane_loads import stash_sibling_lane_loads

    s.kernel_body = stash_sibling_lane_loads(
        s.kernel_body,
        s.ctx.new_var,
        rename_groups=s.ctx.rename_groups,
        kernel_tensors=s.ctx.tensor_arg_names,
    )


def _split_lane_loads(s: _DeviceBodyState) -> None:
    from ..split_lane_loads import split_lane_loads

    s.kernel_body = split_lane_loads(s.kernel_body, s.ctx.constexpr_values)


def _has_carried_folds(s: _DeviceBodyState) -> bool:
    return bool(cute_codegen_state(s.fn.codegen).carried_folds)


def _complete_carried_folds(s: _DeviceBodyState) -> None:
    # Behind the lane unroll: the trace-time copies of a lane loop are the
    # groups whose lanes the fold combines in a tree.
    from ..carried_fold_lowering import complete_carried_folds

    s.kernel_body = complete_carried_folds(
        s.kernel_body,
        [*cute_codegen_state(s.fn.codegen).carried_folds.values()],
        s.ctx.new_var,
        fold_valid_groups=bool(s.ctx.config.config.get("cute_fold_valid_groups")),
    )


def _wants_guarded_valid_copies(s: _DeviceBodyState) -> bool:
    return _has_carried_folds(s) and bool(
        s.ctx.config.config.get("cute_fold_valid_groups")
    )


def _guard_valid_copies(s: _DeviceBodyState) -> None:
    from ..carried_fold_lowering import guard_valid_copies

    s.kernel_body = guard_valid_copies(s.kernel_body)


def _prefetch_reduction_packets(s: _DeviceBodyState) -> None:
    # Preserve the global FMA decisions above. This optional pass
    # moves only raw packet loads/cache writes across a proven
    # single-trip reduction; arithmetic and PDL waits stay in place.
    from ..prefetch_reduction_packets import prefetch_reduction_packets

    ctx = s.ctx
    exact_thread_block_dims = ctx.exact_thread_block_dims
    assert exact_thread_block_dims is not None
    s.kernel_body = prefetch_reduction_packets(
        s.kernel_body,
        constexpr_values=ctx.constexpr_values,
        thread_block_dims=exact_thread_block_dims,
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        reload_modes=ctx.reload_modes,
        argument_names=set(ctx.argument_names),
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        rename_groups=ctx.rename_groups,
    )


def _wants_staged_sweeps(s: _DeviceBodyState) -> bool:
    return bool(s.ctx.stage_modes) and s.ctx.exact_thread_block_dims is not None


def _stage_sweep_packets(s: _DeviceBodyState) -> None:
    # The sweeps of a staged block still hold the global packet loads the
    # emitters gave them (a "gmem" block for the register passes), in the
    # lane loops ``fuse_two_pass_loads`` reads.
    from .. import target_facts
    from ..stage_sweep_packets import stage_sweep_packets

    ctx = s.ctx
    exact_thread_block_dims = ctx.exact_thread_block_dims
    assert exact_thread_block_dims is not None
    s.kernel_body = stage_sweep_packets(
        s.kernel_body,
        constexpr_values=ctx.constexpr_values,
        thread_block_dims=exact_thread_block_dims,
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        stage_modes=ctx.stage_modes,
        argument_names=set(ctx.argument_names),
        scalar_argument_names={
            argument.name
            for argument in s.fn.arguments
            if isinstance(argument, (NumericArgument, TensorPropertyArg))
        },
        parameter_names=set(ctx.signature_names),
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        smem_capacity_bytes=target_facts.max_smem_per_block(
            ctx.env.device, ctx.target_device_capability
        ),
        rename_groups=ctx.rename_groups,
    )


def _pipeline_inner_loads(s: _DeviceBodyState) -> None:
    # P18: software-pipeline the per-iteration vec load by one
    # stage.  Pre-issue iter 0's load above the loop and, inside
    # the body, issue iter N+1's load BEFORE iter N's compute
    # runs.  The B200 SASS scheduler can then keep multiple
    # ld.global instructions in flight, hiding HBM round-trip
    # latency on softmax/online-reduction inner loops where the
    # ``load -> compute(mi, di) -> next iter`` sequential
    # dependency chain dominates the per-iter stall budget.  The
    # rename map lets the loop-carried-write gate identify writes
    # whose pre-rename target is an alias (``v_1_0 = v_1`` renamed to
    # ``mi = v_1``); without it the softmax reduce sweep would look
    # free of loop-carried writes and skip pipelining.
    from ..pipeline_inner_loads import pipeline_inner_loads

    issued: list[str] = []
    s.kernel_body = pipeline_inner_loads(
        s.kernel_body,
        s.ctx.constexpr_values,
        rename_groups=s.ctx.rename_groups,
        dynamic_trip_counts=s.ctx.dynamic_trip_counts,
        # ``cute_pipeline_row_packets``: the sweep's other row packets ride
        # the pipeline too (``_other_packets``), which the pass withholds
        # without the kernel's tensor arguments.
        tensor_names=(
            set(s.ctx.tensor_arg_names)
            if s.ctx.config.get(PIPELINE_ROW_PACKETS_KEY, False) is not False
            else None
        ),
        disjoint_pairs=s.ctx.proven_disjoint_tensor_pairs,
        predicated=(
            _only_loaded(s).keys()
            if s.ctx.config.get("cute_guarded_lanes", False)
            else frozenset()
        ),
        issued=issued,
    )
    if issued:
        s.ctx.fn.cute_state.lanes.pipelined_row_packets = True


def _async_load_stages(s: _DeviceBodyState) -> int:
    return cast("int", s.ctx.config.config.get("cute_async_load_stages", 0))


def _wants_pipelined_state_loads(s: _DeviceBodyState) -> bool:
    return bool(_async_load_stages(s)) and s.ctx.exact_thread_block_dims is not None


def _pipeline_state_loads(s: _DeviceBodyState) -> None:
    from ..memory_ops import tensor_has_specialized_base_alignment
    from ..pipeline_state_loads import TensorMetadata
    from ..pipeline_state_loads import pipeline_state_loads

    ctx = s.ctx
    fn = ctx.fn
    env = ctx.env
    exact_thread_block_dims = ctx.exact_thread_block_dims
    assert exact_thread_block_dims is not None
    tensor_metadata: dict[str, TensorMetadata] = {}
    for arg in fn.arguments:
        if not isinstance(arg, TensorArg):
            continue
        try:
            shape = tuple(env.size_hint(dim) for dim in arg.fake_value.shape)
        except (RuntimeError, TypeError, ValueError):
            continue
        tensor_metadata[arg.name] = TensorMetadata(
            ctx.tensor_dtypes_str_skip.get(arg.name, ""), shape
        )
    config = ctx.config.config
    s.kernel_body = pipeline_state_loads(
        s.kernel_body,
        stages=_async_load_stages(s),
        lookahead=cast("int", config.get("cute_async_load_lookahead", 4)),
        group_rows=cast("int", config.get("cute_async_load_group_rows", 2)),
        cache_policy=cast("str", config.get("cute_async_load_cache", "cg")),
        store_policy=cast("str", config.get("cute_async_store_policy", "default")),
        thread_block_dims=exact_thread_block_dims,
        tensor_metadata=tensor_metadata,
        tensor_names=ctx.tensor_arg_names,
        proven_tensor_base_alignments=frozenset(
            arg.name
            for arg in fn.arguments
            if isinstance(arg, TensorArg)
            and tensor_has_specialized_base_alignment(env, arg.fake_value, 4)
        ),
        proven_tensor_size_values=ctx.proven_tensor_size_values,
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        proven_tensor_stride_values=ctx.proven_tensor_stride_values,
        block_grid_dims=ctx.block_grid_dims,
        constexpr_values=ctx.constexpr_values,
        uniform_names=ctx.param_uniform_names | frozenset(ctx.constexpr_values),
        target_device_capability=ctx.target_device_capability,
    )


def _pack_fp32_constexpr_loops(s: _DeviceBodyState) -> None:
    # Pair eligible fp32 constexpr-loop lanes only after state-load
    # pipelining has recognized and staged the original scalar update
    # loop.  Packing first obscures that matcher and forfeits cp.async.
    from ..factor_affine_reductions import pack_fp32_constexpr_loops

    s.kernel_body = pack_fp32_constexpr_loops(
        s.kernel_body,
        fast_math=s.ctx.fast_math,
        target_device_capability=s.ctx.target_device_capability,
        float_scalar_names=set(s.ctx.float_scalar_names),
        rename_groups=s.ctx.rename_groups,
    )


def _hoist_packed_factored_reductions(s: _DeviceBodyState) -> None:
    from ..factor_affine_reductions import hoist_packed_factored_reductions

    s.kernel_body = hoist_packed_factored_reductions(
        s.kernel_body,
        fast_math=s.ctx.fast_math,
        rename_groups=s.ctx.rename_groups,
    )


def _pack_bf16_recurrences(s: _DeviceBodyState) -> None:
    # Once the async state pass has proved a private aligned BF16
    # recurrence, an opt-in late transform can retain the state and
    # both reductions as native BF16x2 words.  Running after the
    # generic fp32 pair/LICM passes gives the matcher the complete
    # recurrence graph while keeping all earlier passes reusable.
    from ..pack_bf16_recurrence import pack_bf16_recurrences

    ctx = s.ctx
    s.kernel_body = pack_bf16_recurrences(
        s.kernel_body,
        enabled=cast("bool", ctx.config.config.get("cute_bf16x2_recurrence", False)),
        fast_math=ctx.fast_math,
        target_device_capability=ctx.target_device_capability,
        uniform_names=ctx.signature_names | frozenset(ctx.constexpr_values),
        thread_block_dims=ctx.exact_thread_block_dims,
        rename_groups=ctx.rename_groups,
    )


# The gate of ``split_rolled_vector_sums``, which matches a rolled sum's loop
# whole: ``peel_partial_chunks`` leaves the loops it would split to it.
_independent_reduction = _config_flag("cute_independent_reduction")
# ``fuse_rolled_cluster_online_pair``'s knob: the pair moves a rolled sweep's
# exponentials into the frame of a CTA's or warp's own maximum.
_cluster_warp_online = _config_flag("cute_cluster_warp_online")


def _peel_partial_chunks(s: _DeviceBodyState) -> None:
    from .._ast_pass_utils import nontrivial_rename_names
    from ..peel_partial_chunks import peel_partial_chunks
    from ..vector_reduction_packets import rolled_sums_split_after

    body = s.kernel_body
    s.kernel_body = peel_partial_chunks(
        body,
        s.ctx.constexpr_values,
        opaque_names=nontrivial_rename_names(s.ctx.rename_groups),
        # The rolled sums ``split_rolled_vector_sums`` splits, which it
        # finds in the body the bounds proofs leave.
        keep_whole=rolled_sums_split_after(
            body, lambda copy: _proven_bounds(s, _proven_loop_bounds(s, copy))
        )
        if _independent_reduction(s)
        else None,
    )


def _simplify_proven_loop_bounds(s: _DeviceBodyState) -> None:
    s.kernel_body = _proven_loop_bounds(s, s.kernel_body)


def _proven_loop_bounds(s: _DeviceBodyState, body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` after ``simplify_proven_loop_bounds`` with the kernel's facts."""
    from ...program_id import FlatProgramIDs
    from ...program_id import XYZProgramIDs
    from .._ast_pass_utils import nontrivial_rename_names
    from ..proven_loop_bounds import exact_static_grid
    from ..proven_loop_bounds import simplify_proven_loop_bounds

    ctx = s.ctx
    fn = ctx.fn
    # Ordinary collective launches use the PID strategy's grid
    # unchanged. Other launch schedulers retain architectural bounds.
    collective_grid = None
    if fn.cute_state.lanes.collective_mma_sites:
        if type(fn.pid) is FlatProgramIDs:
            # The grid ``_exact_flat_grid`` proved, if any.
            if ctx.exact_grid:
                collective_grid = cast("tuple[int, int, int]", ctx.block_grid_dims)
        elif (
            type(fn.pid) is XYZProgramIDs
            and fn.cute_state.lanes.simt_cluster_n == 1
            and not cute_codegen_state(fn.codegen).wrapper_plans
        ):
            collective_grid = exact_static_grid(
                fn.pid.codegen_grid(), ctx.constexpr_values
            )
    return simplify_proven_loop_bounds(
        body,
        enabled=bool(ctx.config.config.get("cute_proven_bounds", False)),
        thread_block_dims=ctx.exact_thread_block_dims,
        constexpr_values=ctx.constexpr_values,
        block_grid_dims=collective_grid,
        opaque_names=nontrivial_rename_names(ctx.rename_groups),
    )


def _merge_unproven_peels(s: _DeviceBodyState) -> None:
    from ..peel_partial_chunks import merge_unproven_peels

    s.kernel_body = merge_unproven_peels(s.kernel_body)


def _launch_extents(s: _DeviceBodyState | _KernelDefState) -> LaunchExtents:
    """The launch's thread block and block grid where proven, which bound
    its coordinates for ``lane_invariant_division``'s sign proofs."""
    from ..lane_invariant_division import LaunchExtents

    grid = s.ctx.block_grid_dims
    return LaunchExtents(
        threads=s.ctx.exact_thread_block_dims,
        blocks=(
            cast("tuple[int, int, int]", grid)
            if s.ctx.exact_grid and None not in grid
            else None
        ),
    )


def _wants_unrolled_lane_packets(s: _DeviceBodyState) -> bool:
    # Not in code that an unversioned AOT bundle may hold
    # (``_unversioned_aot_holds_the_code``: the binding's own, or a stage of
    # a kernel that such a bundle holds): the packets rest on the tensors'
    # base residues and may load predicated, a helper of
    # ``masked_packet_load`` that a standalone export of such a bundle does
    # not take (as for ``cute_masked_packets``, ``_vectorize_affine_tile_lanes``).
    # Nor for a kernel whose host function has the name of a packet load
    # helper, which the packets call (``_named_like_a_packet_load_helper``).
    if _unversioned_aot_holds_the_code(s) or _named_like_a_packet_load_helper():
        return False
    return s.ctx.config.config.get("cute_unrolled_lane_packets") is True


def _pack_unrolled_lane_loads(s: _DeviceBodyState) -> None:
    from ..affine_vector_io import packet_tensor_facts
    from ..unrolled_lane_packets import PacketTensors
    from ..unrolled_lane_packets import pack_unrolled_lane_loads

    strides, alignments, dtypes = packet_tensor_facts(s.fn)
    s.kernel_body = pack_unrolled_lane_loads(
        s.kernel_body,
        s.ctx.new_var,
        PacketTensors(
            strides, alignments, dtypes, s.fn.cute_state.element_packet_policies
        ),
        # The module constants alone: the pass reads no parameter's value,
        # a constexpr one's included.
        constexpr_values={
            name: value
            for name, value in s.ctx.constexpr_values.items()
            if name not in s.ctx.signature_names
        },
        rename_groups=s.ctx.rename_groups,
        launch=_launch_extents(s),
    )


def _divide_vector_bases(s: _DeviceBodyState) -> None:
    from ..lane_invariant_division import divide_vector_bases

    s.kernel_body = divide_vector_bases(
        s.kernel_body,
        constexpr_values=s.ctx.constexpr_values,
        rename_groups=s.ctx.rename_groups,
        compare_bases=s.ctx.config.config.get("cute_uniform_lane_compares") is True,
        launch=_launch_extents(s),
    )


def _simplify_proven_bounds(s: _DeviceBodyState) -> None:
    s.kernel_body = _proven_bounds(s, s.kernel_body)


def _proven_bounds(s: _DeviceBodyState, body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` after ``simplify_proven_bounds`` with the kernel's facts."""
    from ..simplify_proven_bounds import simplify_proven_bounds

    ctx = s.ctx
    return simplify_proven_bounds(
        body,
        enabled=cast("bool", ctx.config.config.get("cute_proven_bounds", False)),
        exact_grid=ctx.exact_grid,
        thread_block_dims=ctx.exact_thread_block_dims,
        block_grid_dims=ctx.block_grid_dims,
        constexpr_values=ctx.constexpr_values,
        proven_tensor_size_values=ctx.proven_tensor_size_values,
        rename_groups=ctx.rename_groups,
    )


def _fuse_cluster_online_pair(s: _DeviceBodyState) -> None:
    # Fuse an online-softmax (max, sum) pair of cluster reduces into
    # ONE packed DSM exchange: the max reduce relocalizes to a
    # CTA-local block reduce, and the sum site exchanges the
    # ``(local_max, local_sum)`` pair once and folds with the
    # online-softmax rescale.  Under fast_math the write sweep also
    # reuses the sum sweep's cached exp values; otherwise it keeps
    # computing them exactly.  Saves a full cluster round-trip per
    # row (+5..9% at cluster_n 2..16 on B200 softmax).
    from ..cluster_online_pair import fuse_cluster_online_pair

    s.kernel_body = fuse_cluster_online_pair(
        s.kernel_body,
        s.ctx.constexpr_values,
        rename_groups=s.ctx.rename_groups,
        fast_math=s.ctx.fast_math,
    )


def _lower_register_row_reduction(s: _DeviceBodyState) -> None:
    from ..register_row_reduction import lower_register_row_reduction

    ctx = s.ctx
    if ctx.config.get("cute_register_row_tensor_copy", False):
        from ..register_row_tensor_copy import context_from_device_function

        s.kernel_body = lower_register_row_reduction(
            s.kernel_body,
            ctx.constexpr_values,
            rename_groups=ctx.rename_groups,
            tensor_copy_context=context_from_device_function(
                ctx.fn, ctx.exact_thread_block_dims, ctx.tensor_dtypes_str_skip
            ),
        )
    else:
        s.kernel_body = lower_register_row_reduction(
            s.kernel_body, ctx.constexpr_values, rename_groups=ctx.rename_groups
        )


def _fuse_rolled_cluster_online_pair(s: _DeviceBodyState) -> None:
    # The rolled (``reduction_loops``) form's online pair: tried after
    # the register-row lowering, which consumes the cluster sites when
    # it fires, so the knob is honoured whatever ``cute_register_row``
    # says.  Under fast_math the CTA-level pair caches sweep B's
    # exponentials for the write sweep; otherwise the exact warp pair.
    from ..rolled_cluster_online_pair import fuse_rolled_cluster_online_pair

    s.kernel_body = fuse_rolled_cluster_online_pair(
        s.kernel_body,
        s.ctx.constexpr_values,
        rename_groups=s.ctx.rename_groups,
        fast_math=s.ctx.fast_math,
    )


def _split_rolled_vector_sums(s: _DeviceBodyState) -> None:
    from ..vector_reduction_packets import split_rolled_vector_sums

    s.kernel_body = split_rolled_vector_sums(s.kernel_body)


def _apply_exp2_fastmath(s: _DeviceBodyState) -> None:
    # ``ex2.approx.ftz`` is a numerics change (denormal exp outputs
    # flush to zero), so it is gated on the fast_math SETTING —
    # tuned configs must never change numerics.
    from ..exp2_fastmath import apply_exp2_fastmath

    s.kernel_body = apply_exp2_fastmath(s.kernel_body)


def _validate_cluster_reduce_placement(s: _DeviceBodyState) -> None:
    # The DSM cluster reduce uses a single-phase mbarrier, so each
    # call site must execute exactly ONCE per kernel.  The
    # lane-reduce collapse normally hoists it out of the (staged,
    # multi-trip) lane loop; when the collapse bails for a config,
    # the call would run once per lane iteration and DEADLOCK in
    # ``mbarrier_wait`` (an unkillable kernel that wedges the
    # autotuner's benchmark worker).  Reject such configs loudly so
    # the autotuner skips them.
    from ..hoist_warp_reduce import validate_cluster_reduce_placement

    validate_cluster_reduce_placement(s.kernel_body, s.ctx.constexpr_values)


def _bounded_cache_finalize(s: _DeviceBodyState) -> None:
    request = s.bounded_cache_request
    assert request is not None
    s.kernel_body = request.finalize(s.kernel_body)


def _bounded_cache_decline_lane_partials(s: _DeviceBodyState) -> None:
    request = s.bounded_cache_request
    assert request is not None
    request.decline_lane_partials(
        s.kernel_body, s.fn.cute_state.lanes.lane_fold_reduce_sites
    )


def _lower_full_tile_bounds(s: _DeviceBodyState) -> None:
    from ..full_tile_bounds import lower_full_tile_bounds

    s.kernel_body = lower_full_tile_bounds(
        s.kernel_body,
        s.fn,
        s.param_args,
        s.ctx.constexpr_values,
        s.ctx.rename_groups,
    )


def _enable_fp32_warp_redux(s: _DeviceBodyState) -> None:
    from ..native_warp_reduction import enable_fp32_warp_redux

    s.kernel_body = enable_fp32_warp_redux(s.kernel_body)


def _lower_scalar_epilogue(s: _DeviceBodyState) -> None:
    from ..scalar_epilogue import lower_scalar_epilogue

    s.kernel_body = lower_scalar_epilogue(
        s.kernel_body,
        s.fn,
        s.ctx.constexpr_values,
        s.ctx.exact_thread_block_dims,
        s.ctx.proven_disjoint_tensor_pairs,
    )


def _lower_philox_packets(s: _DeviceBodyState) -> None:
    from ..affine_vector_io import _moved_tensors
    from ..affine_vector_io import vectorize_affine_tile_lanes
    from ..philox_packets import lower_philox_packets
    from ..promote_output_axis import launches_traced_tensors

    fn = s.fn
    constexpr_values = s.ctx.constexpr_values
    # A packet's stores are packed by this call of the affine vectorizer
    # (the ``vectorize_affine_tile_lanes`` pass declines a lane loop with a
    # random call), so it takes ``cute_store_packet_tiers`` as that pass
    # does, with what that pass says of the code: the tensors the wrapper
    # may have moved, and whether an unversioned AOT bundle may hold it.
    # (It hands the vectorizer one loop, behind ``fold_lane_reductions``:
    # no folded lane loop encloses it.)
    store_tiers = bool(s.ctx.config.get("cute_store_packet_tiers", False))
    uneven_tiles = fn.cute_state.lanes.uneven_tiles
    if uneven_tiles and not launches_traced_tensors(fn):
        uneven_tiles = {}
    moved = _moved_tensors(s.ctx.env, fn)
    unversioned_aot = _unversioned_aot_holds_the_code(s)
    s.kernel_body = lower_philox_packets(
        s.kernel_body,
        seed_exprs=fn.cute_state.explicit_rng_seed_exprs,
        integer_names=set(constexpr_values),
        rename_groups=s.ctx.rename_groups,
        new_name=fn.unique_name,
        vectorize_packet=lambda loop, read, known: vectorize_affine_tile_lanes(
            [loop],
            fn,
            constexpr_values,
            register_accesses=frozenset({ast.dump(read, include_attributes=False)}),
            integer_names=known,
            float_names=s.ctx.float_scalar_names,
            numeric_scope=s.kernel_body,
            store_tiers=store_tiers,
            uneven_tiles=uneven_tiles,
            moved=moved,
            unversioned_aot=unversioned_aot,
        ),
    )


def _wants_exact_division_redo(s: _DeviceBodyState) -> bool:
    ctx = s.ctx
    return (
        ctx.exact_division
        and not ctx.fast_math
        and ctx.config.cute_exact_div_form == "redo"
        and not ctx.matmul_kernel
    )


def _cut_carried_values(s: _DeviceBodyState) -> None:
    # ``fuse_two_pass_loads`` left each later sweep computing the V-loop
    # values it carries; the passes since saw and rewrote those statements,
    # and the exact division's redo copies recompute from them.  Elsewhere
    # the sweep now reads the fragment, and what only fed the value goes.
    from ..cut_carried_values import cut_carried_values

    s.kernel_body = cut_carried_values(
        s.kernel_body, s.ctx.rename_groups, _only_loaded(s).keys()
    )


def _hoist_exact_invariant_divisions(s: _DeviceBodyState) -> None:
    # Without fast_math, hoist the divisor-only work of an fp32
    # ``x / d`` with a loop-invariant divisor as the Markstein
    # sequence, speculated over the loop and redone with div.rn
    # when a dividend left the admitted window: the IEEE quotient
    # bit for bit (exact_division.py), at three FMA-pipe
    # instructions and two FMNMX per element.  Last among the
    # structural passes: the sweep matchers above (independent
    # partial accumulators, pipelined and packed loads, the cluster
    # pairs, the scalar epilogue) recognize the plain ``v = x / d``
    # sweeps, so the redo render keeps the plain render's structure
    # and summation order.  ``cute_exact_div_form="plain"`` keeps
    # the plain division.  Not for matmul kernels, whose tcgen05
    # scheduling passes pin exact statement sequences (as fuse_fma).
    from ..hoist_loop_invariant_recip import hoist_exact_invariant_divisions

    ctx = s.ctx
    s.kernel_body = hoist_exact_invariant_divisions(
        s.kernel_body,
        ctx.rename_groups,
        float_scalar_names=set(ctx.float_scalar_names),
        tensor_dtypes=ctx.tensor_dtypes_str_skip,
        argument_names=set(ctx.signature_names),
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        unselected_packets=(
            ctx.fn.cute_state.lanes.unselected_packets | _zero_filled_packets(s)
        ),
    )


def _zero_filled_packets(s: _DeviceBodyState) -> set[str]:
    """The packets of tensors that the kernel never writes that hold zeros where
    their predicate fails, as the masked select of a lane would leave."""
    from .._ast_pass_utils import assigned_name
    from .._ast_pass_utils import names_read
    from ..packet_access import match_packet_access

    only_loaded = _only_loaded(s)
    found = set()
    for statement in iter_statements(s.kernel_body):
        name = assigned_name(statement)
        if name is None:
            continue
        access = match_packet_access(cast("ast.Assign", statement).value)
        if access is not None and access.kind == "masked_packet":
            if names_read(access.pointer) & only_loaded.keys():
                found.add(name)
    return found


def _issue_packets_first(s: _DeviceBodyState) -> None:
    # Last of the structural passes: it inlines the one-trip tile loops whose
    # lane loops share packets, so the passes that match tile loops ran.
    from ..one_trip_packets import issue_packets_first

    ctx = s.ctx
    s.kernel_body = issue_packets_first(
        s.kernel_body,
        constexpr_values=ctx.constexpr_values,
        tensor_names=ctx.tensor_arg_names,
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        rename_groups=ctx.rename_groups,
        thread_block_dims=ctx.exact_thread_block_dims,
    )


def _no_grid_lane_jam(s: _DeviceBodyState) -> bool:
    return not s.ctx.config.get("cute_grid_lane_jam", False)


def _jam_grid_lanes(s: _DeviceBodyState) -> None:
    # After every structural pass: the jam copies each lane's finished
    # statements, so the lanes compute exactly what the rolled loop did.
    from ..jam_grid_lanes import jam_grid_lanes

    ctx = s.ctx
    s.kernel_body = jam_grid_lanes(
        s.kernel_body,
        rename_groups=ctx.rename_groups,
        tensors={
            arg.name: arg.fake_value
            for arg in ctx.fn.arguments
            if isinstance(arg, TensorArg)
        },
        proven_disjoint_tensor_pairs=ctx.proven_disjoint_tensor_pairs,
        constexpr_values=ctx.constexpr_values,
        env=ctx.env,
        new_var=ctx.new_var,
        memory=_lane_memory_facts(s),
    )


# ---------------------------------------------------------------------------
# Post-rename stage: ``finalize_kernel_def``
# ---------------------------------------------------------------------------


def _lower_online_chunk_reduction(s: _KernelDefState) -> None:
    from ..online_chunk_reduction import lower_online_chunk_reduction

    s.definition.body = lower_online_chunk_reduction(
        s.definition.body, s.ctx.constexpr_values
    )


def _reassociate_boolean_guards(s: _KernelDefState) -> None:
    from ..boolean_guards import reassociate_boolean_guards

    # Type facts must see the final binding names, including every
    # loop-carried alias, before changing the SDK's Boolean tree shape.
    s.definition.body = reassociate_boolean_guards(s.definition.body)


def _lower_published_scalars(s: _KernelDefState) -> None:
    for request in s.fn.cute_state.published_scalar_requests:
        request.lower(s.definition.body, s.ctx.rename_groups, s.fn.new_var)


def _lower_register_producers(s: _KernelDefState) -> None:
    for request in s.fn.cute_state.register_producer_requests:
        request.lower(s.definition.body, s.ctx.rename_groups, s.fn.new_var)


def _validate_thread_axis_accesses(s: _KernelDefState) -> None:
    from ..autotune.config_keys import ORDERED_COLUMN_PAIRS_KEY
    from ..backend import validate_thread_axis_accesses

    if s.ctx.config.get(ORDERED_COLUMN_PAIRS_KEY):
        from ..ordered_column_sum import validate_column_launch

        validate_column_launch(s.fn, s.ctx.exact_thread_block_dims)

    if s.ctx.config.get("cute_warp_row_reductions"):
        from ..warp_row_partition import validate_row_launch

        validate_row_launch(s.fn, s.ctx.exact_thread_block_dims)
    if s.ctx.config.get("cute_single_row_publication"):
        from ..single_row_publication import validate_publication_launch

        validate_publication_launch(s.fn, s.ctx.exact_thread_block_dims)
    validate_thread_axis_accesses([*s.prefix, s.definition])


def _lower_scalar_policy_loads(s: _KernelDefState) -> None:
    from ..scalar_policy_loads import lower_scalar_policy_loads

    # Keep ordinary load/effect recognition intact through all memory
    # scheduling, including the late published/register-producer cuts.
    s.definition.body = lower_scalar_policy_loads(s.definition.body)


def _element_tensor_properties(
    s: _KernelDefState,
) -> tuple[dict[str, torch.dtype], dict[str, int]]:
    # Merge the two proofs independently. Rank-disagreeing tensors may
    # still have the same element dtype; a descriptor/scalar proves neither.
    renamed = s.ctx.rename_groups
    seen: dict[str, tuple[torch.dtype | None, int | None]] = {}
    for argument in s.param_args:
        name = renamed.get(argument.name, argument.name)
        if isinstance(argument, TensorArg) and not isinstance(
            argument, TensorDescriptorArg
        ):
            dtype, rank = argument.fake_value.dtype, argument.fake_value.ndim
        else:
            dtype, rank = None, None
        known_dtype, known_rank = seen.setdefault(name, (dtype, rank))
        seen[name] = (
            known_dtype if known_dtype == dtype else None,
            known_rank if known_rank == rank else None,
        )
    return (
        {n: dtype for n, (dtype, _) in seen.items() if dtype is not None},
        {n: rank for n, (_, rank) in seen.items() if rank is not None},
    )


def _hint_element_loads(s: _KernelDefState) -> None:
    from ..scalar_integer import integer_address_parameter_kinds
    from ..scalar_policy_loads import hint_element_loads
    from ..scalar_policy_loads import integer_tensor_names

    integers, nonboolean = integer_address_parameter_kinds(
        s.fn, s.param_args, s.ctx.constexpr_values, renames=s.ctx.rename_groups
    )

    tensors, ranks = _element_tensor_properties(s)
    s.definition.body = hint_element_loads(
        s.definition,
        s.fn.cute_state.element_load_hints,
        predicate_lowered=s.ctx.config.cute_scalar_load_hints,
        integer_parameters=integers,
        nonboolean_parameters=nonboolean,
        constexpr_names=frozenset(
            s.ctx.rename_groups.get(name, name) for name in s.ctx.constexpr_values
        ),
        constexpr_values={
            name: value
            for name, value in s.ctx.constexpr_values.items()
            if name not in s.ctx.rename_groups
            and name not in s.ctx.rename_groups.values()
        },
        flat_tensors=frozenset(tensors),
        tensor_ranks=ranks,
        integer_tensors=integer_tensor_names(tensors),
        nonboolean_tensors=frozenset(
            name for name, dtype in tensors.items() if dtype != torch.bool
        ),
    )


def _element_load_hints(s: _KernelDefState) -> bool:
    return s.ctx.config.cute_scalar_load_hints or s.ctx.config.cute_narrow_load_hints


def _check_mixed_tile_order(s: _KernelDefState) -> None:
    """``cute_mixed_tile_order`` changes the tile a block runs through the
    coordinates of one flat grid: refuse a kernel with another grid, with a
    launch a host wrapper plans, or with code or inline assembly that reads
    the block index itself."""
    from ..mixed_tile_order import assembly_names_block_register
    from ..mixed_tile_order import check_mixed_tile_order

    check_mixed_tile_order(
        s.fn.pid,
        s.definition,
        planned_launch=bool(cute_codegen_state(s.fn.codegen).wrapper_plans),
        dependent_launch=bool(s.ctx.config.get("cute_pdl", False)),
        block_register_assembly=assembly_names_block_register(
            HostFunction.current().device_ir
        ),
    )


def _lower_half_atomics(s: _KernelDefState) -> None:
    from ..half_atomics import lower_half_atomics

    lower_half_atomics(
        s.definition.body,
        _renamed_tensors_and_disjoint(s)[0],
        s.ctx.target_device_capability,
    )


def _share_sincos(s: _KernelDefState) -> None:
    from ..share_sincos import share_sincos

    share_sincos(s.definition.body)


def _predicate_element_loads(s: _KernelDefState) -> None:
    from ..predicated_element_loads import predicate_element_loads
    from ..scalar_integer import integer_address_parameter_kinds

    integers, nonboolean = integer_address_parameter_kinds(
        s.fn, s.param_args, s.ctx.constexpr_values, renames=s.ctx.rename_groups
    )

    tensors, ranks = _element_tensor_properties(s)
    s.definition.body = predicate_element_loads(
        s.definition,
        tensors,
        s.fn.cute_state.element_load_hints,
        integer_parameters=integers,
        tensor_ranks=ranks,
        nonboolean_parameters=nonboolean,
        constexpr_names=frozenset(
            s.ctx.rename_groups.get(name, name) for name in s.ctx.constexpr_values
        ),
        constexpr_values={
            name: value
            for name, value in s.ctx.constexpr_values.items()
            if name not in s.ctx.rename_groups
            and name not in s.ctx.rename_groups.values()
        },
    )


def _pack_half_extremum_folds(s: _KernelDefState) -> None:
    from ..half_extremum_folds import pack_half_extremum_folds

    s.definition.body = pack_half_extremum_folds(
        s.definition.body,
        target_device_capability=s.ctx.target_device_capability,
    )


def _hoist_reload_barriers(s: _KernelDefState) -> None:
    from ..hoist_reload_barriers import hoist_reload_barriers
    from ..lane_memory_order import pairs_proven_for_the_calls

    # The pass takes a barrier that was placed out of a loop, so the pairs it
    # goes by are those proven for every call the code serves
    # (``pairs_proven_for_the_calls``): the bind's own pairs say nothing of
    # an Inductor graph's buffers or of a module exported without its
    # storage facts, where a tensor of the caller's may be the reloaded one.
    renamed = s.ctx.rename_groups
    tensors = {
        argument.name: argument.fake_value
        for argument in s.param_args
        if isinstance(argument, TensorArg)
        and not isinstance(argument, TensorDescriptorArg)
    }
    disjoint = pairs_proven_for_the_calls(
        s.ctx.env, tensors, s.ctx.proven_disjoint_tensor_pairs
    )
    s.definition.body = hoist_reload_barriers(
        s.definition.body,
        tensor_names={renamed.get(name, name) for name in tensors},
        proven_disjoint_tensor_pairs={
            frozenset(renamed.get(name, name) for name in pair) for pair in disjoint
        },
        renames=renamed,
    )


def _split_lanes_at_barriers(s: _KernelDefState) -> None:
    from ..lane_memory_order import device_memory_facts
    from ..split_lanes_at_barriers import split_lanes_at_barriers

    split_lanes_at_barriers(
        s.definition.body,
        _global_tensor_names(s),
        stores_are_apart=lambda: device_memory_facts(
            s.fn, s.ctx.proven_disjoint_tensor_pairs, s.definition.body
        ).elements_proven_apart(),
        new_var=s.ctx.new_var,
    )


def _owner_epilogue(s: _KernelDefState) -> None:
    from ..owner_epilogue import owner_epilogue

    s.definition.body = owner_epilogue(
        s.definition.body,
        parameters={argument.arg for argument in s.definition.args.args},
        thread_block_dims=s.ctx.exact_thread_block_dims,
    )


def _fixed_point_fold(s: _KernelDefState) -> None:
    from ..fixed_point_fold import fold_fixed_point_sums

    s.definition.body = fold_fixed_point_sums(s.definition.body)


def _fixed_point_sums(s: _KernelDefState) -> None:
    from ..fixed_point_sums import fixed_point_sums

    renames = s.ctx.rename_groups
    s.definition.body = fixed_point_sums(
        s.definition.body,
        tensor_dtypes={
            renames.get(name, name): dtype
            for name, dtype in s.ctx.tensor_dtypes_str_skip.items()
        },
    )


def _compensated_sums(s: _KernelDefState) -> None:
    from ..compensated_sums import compensated_sums

    renames = s.ctx.rename_groups
    s.definition.body = compensated_sums(
        s.definition.body,
        tensor_dtypes={
            renames.get(name, name): dtype
            for name, dtype in s.ctx.tensor_dtypes_str_skip.items()
        },
    )


def _unswitch_selects(s: _KernelDefState) -> None:
    from ..unswitch_selects import unswitch_selects

    s.definition.body = unswitch_selects(
        s.definition.body,
        frozenset(argument.arg for argument in s.definition.args.args),
    )


def _whole_chunk_arms(s: _KernelDefState) -> None:
    from ..whole_chunk_arms import whole_chunk_arms

    s.definition.body = whole_chunk_arms(s.definition.body)


def _lane_quotients(s: _KernelDefState) -> None:
    from ..lane_quotients import lane_quotients

    s.definition.body = lane_quotients(s.definition.body)


def _widen_lane_words(s: _KernelDefState) -> None:
    from ..widen_lane_words import widen_lane_words

    s.definition.body = widen_lane_words(
        s.definition.body,
        target_device_capability=s.ctx.target_device_capability,
    )


def _pair_lane_math(s: _KernelDefState) -> None:
    from .._ast_pass_utils import call_path_str
    from ..pair_lane_math import pair_lane_math

    # After the renames: each running value is one name, so the pairing sees
    # which lane statements are ordered by it.
    renames = s.ctx.rename_groups
    arguments = (
        *s.definition.args.posonlyargs,
        *s.definition.args.args,
        *s.definition.args.kwonlyargs,
    )
    constexpr = s.ctx.env.backend.constexpr_type
    s.definition.body = pair_lane_math(
        s.definition.body,
        fast_math=s.ctx.fast_math,
        target_device_capability=s.ctx.target_device_capability,
        tensor_dtypes={
            renames.get(name, name): dtype
            for name, dtype in s.ctx.tensor_dtypes_str_skip.items()
        },
        constants=s.ctx.constexpr_values,
        parameters=frozenset(argument.arg for argument in arguments),
        # ``ConstExprArg.arg_def_node`` annotates these.
        constexpr_parameters=frozenset(
            argument.arg
            for argument in arguments
            if argument.annotation is not None
            and call_path_str(argument.annotation) == constexpr
        ),
        hoisted=frozenset(s.hoisted_lane_values),
        # Code that an unversioned AOT bundle may hold keeps the pairs it
        # had: each pair of a log1p, an erf or a tanh is a helper that the
        # bundle's standalone export does not take.
        typed_extrema=not _unversioned_aot_holds_the_code(s),
        exact_division=s.ctx.exact_division,
    )


def _lower_indexed_rows(s: _KernelDefState) -> None:
    from ...host_function import HostFunction
    from ..analysis.indexed_row_phases import indexed_row_phases
    from ..indexed_row_tiles import lower_indexed_row_tiles

    ir = HostFunction.current().device_ir
    lower_indexed_row_tiles(
        s.definition,
        s.prefix,
        s.ctx,
        indexed_row_phases(s.ctx.env, ir),
        ir,
    )


def _validate_parallel_row_sum(s: _KernelDefState) -> None:
    from ..parallel_row_sum import validate_parallel_sum

    validate_parallel_sum(s.definition, s.fn.cute_state.lanes.parallel_row_sum_anchors)


def _select_native_warp_reductions(s: _KernelDefState) -> None:
    from ..native_warp_reduction import select_native_warp_reductions

    s.definition.body = select_native_warp_reductions(s.definition.body)


def _global_tensor_names(s: _KernelDefState) -> frozenset[str]:
    """The renamed tensor parameters: the global store targets (shared and
    register pointers are not)."""
    variable_renames = s.ctx.rename_groups
    return frozenset(
        variable_renames.get(argument.name, argument.name)
        for argument in s.param_args
        if isinstance(argument, TensorArg)
        and not isinstance(argument, TensorDescriptorArg)
    )


def _lower_packet_store_policy(s: _KernelDefState) -> None:
    from ..packet_store_policy import lower_packet_store_policy

    s.definition.body = lower_packet_store_policy(
        s.definition.body,
        policy=s.ctx.config.cute_store_policy,
        global_tensor_names=_global_tensor_names(s),
        target_device_capability=s.ctx.target_device_capability,
        cuda_version=torch.version.cuda,
    )


def run_scalar_store_policy(
    definition: ast.FunctionDef, ctx: DeviceBodyContext
) -> None:
    """``cute_scalar_store_policy`` over the finished kernel, in place.

    ``CuteBackend.finalize_kernel_def`` calls this after
    ``KERNEL_DEF_PASSES`` and the installers that follow them, so after
    every step that recognizes a plain ``.store`` statement or rewrites
    one (``pair_lane_math``, ``stage_cta_loads`` / ``stage_cta_stores``,
    ``guard_lanes``, the element-load passes, and the cooperative row
    normalization, early indexed input, selection hand-off and spare-row
    prefetch installers): none of them sees a policy helper in a store's
    place.  ``default`` changes nothing."""
    policy = ctx.device_function.config.cute_scalar_store_policy
    if policy == "default":
        return
    from ..scalar_store_policy import lower_scalar_store_policy

    state = _KernelDefState(definition, [], ctx)
    definition.body = lower_scalar_store_policy(
        definition.body,
        policy=policy,
        global_tensor_names=_global_tensor_names(state),
        target_device_capability=state.ctx.target_device_capability,
        cuda_version=torch.version.cuda,
    )


def hold_atomic_adds(definition: ast.FunctionDef, ctx: DeviceBodyContext) -> None:
    """``cute_atomic_add_slots`` over the finished kernel, in place.

    ``CuteBackend.finalize_kernel_def`` calls this last: a pass that moves, guards or
    counts the kernel's atomic adds would have to know the sums that a thread holds
    back, and where it adds them to the tensor."""
    state = _KernelDefState(definition, [], ctx)
    if (
        not state.fn.config.cute_atomic_add_slots
        # (``generate_standalone_file`` refuses the import of the slots.)
        or _unversioned_aot_holds_the_code(state)
    ):
        return
    from .. import atomic_add_slots

    tensors, _ = _renamed_tensors_and_disjoint(state)
    atomic_add_slots.hold_atomic_adds(
        state.fn, definition.body, tensors, ctx.constexpr_values
    )


def _guard_lanes(s: _KernelDefState) -> None:
    from ..guarded_lanes import guard_lanes

    s.definition.body = guard_lanes(
        s.definition.body, s.fn.cute_state.lanes.zero_filled_packets
    )


def _renamed_tensors_and_disjoint(
    s: _KernelDefState,
) -> tuple[dict[str, torch.Tensor], set[frozenset[str]]]:
    """Renamed kernel tensor arguments and proven-disjoint tensor pairs."""
    ctx = s.ctx
    renamed = ctx.rename_groups
    tensors = {
        renamed.get(argument.name, argument.name): argument.fake_value
        for argument in s.param_args
        if isinstance(argument, TensorArg)
        and not isinstance(argument, TensorDescriptorArg)
    }
    disjoint = {
        frozenset(renamed.get(name, name) for name in pair)
        for pair in ctx.proven_disjoint_tensor_pairs
    }
    return tensors, disjoint


def _hoist_transposed_vector_loads(s: _KernelDefState) -> None:
    from ..cache_policy_loads import hint_wide_packets
    from ..hoist_transposed_vector_loads import hoist_transposed_vector_loads
    from ..memory_ops import cute_tensor_base_is_aligned
    from ..target_facts import widest_packet_bytes

    ctx = s.ctx
    renamed = ctx.rename_groups
    tensors, disjoint = _renamed_tensors_and_disjoint(s)
    s.definition.body = hoist_transposed_vector_loads(
        s.definition.body,
        tensors=tensors,
        base_aligned=lambda tensor, nbytes: cute_tensor_base_is_aligned(
            ctx.env, tensor, nbytes
        ),
        proven_disjoint_tensor_pairs=disjoint,
        proven_tensor_stride_values={
            (renamed.get(name, name), dim): value
            for (name, dim), value in ctx.proven_tensor_stride_values.items()
        },
        constexpr_values=ctx.constexpr_values,
        packet_policies={
            renamed.get(name, name): policy
            for name, policy in s.fn.cute_state.element_packet_policies.items()
        },
        max_packet_bytes=widest_packet_bytes(
            ctx.env.config_spec.target_device_capability
        ),
        wide_packets=hint_wide_packets(ctx.config.cute_wide_packet_hints),
        integer_names=_integer_parameter_names(ctx),
        float_names=ctx.float_scalar_names,
        rename_groups=renamed,
        new_var=ctx.new_var,
    )


def _hoist_vector_broadcast_loads(s: _KernelDefState) -> None:
    from ..hoist_vector_broadcast_loads import hoist_vector_broadcast_loads

    ctx = s.ctx
    tensors, disjoint = _renamed_tensors_and_disjoint(s)
    s.definition.body = hoist_vector_broadcast_loads(
        s.definition.body,
        tensors=tensors,
        proven_disjoint_tensor_pairs=disjoint,
        constexpr_values=ctx.constexpr_values,
        launch=_launch_extents(s),
        new_var=ctx.new_var,
        hoisted=s.hoisted_lane_values,
    )


def _staged_pass_arguments(s: _KernelDefState) -> dict[str, Any]:
    """The keyword arguments ``stage_cta_loads`` and ``stage_cta_stores``
    share: the kernel's tensors and what codegen proved of them."""
    from ..memory_ops import cute_tensor_base_is_aligned
    from ..staged_stores import PACKET_BYTES
    from ..target_facts import static_smem_budget

    ctx = s.ctx
    renamed = ctx.rename_groups
    tensors, disjoint = _renamed_tensors_and_disjoint(s)
    return {
        "tensors": tensors,
        # Every parameter of the definition: the two passes take the packed
        # calls of ``pair_lane_math`` where that pass takes the body, whose
        # parameters it is given too (``staged_stores.lane_pair_packets``).
        "parameters": frozenset(
            node.arg
            for node in ast.walk(s.definition.args)
            if isinstance(node, ast.arg)
        ),
        "base_aligned": lambda tensor: cute_tensor_base_is_aligned(
            ctx.env, tensor, PACKET_BYTES
        ),
        "proven_disjoint_tensor_pairs": disjoint,
        "proven_tensor_stride_values": {
            (renamed.get(name, name), dim): value
            for (name, dim), value in ctx.proven_tensor_stride_values.items()
        },
        "constexpr_values": ctx.constexpr_values,
        "thread_block_dims": ctx.exact_thread_block_dims,
        # The launch's block grid, when every extent of it is proven.
        "block_grid_dims": _launch_extents(s).blocks,
        "index_type": ctx.env.index_type(),
        "dtype_str": ctx.env.backend.dtype_str,
        "smem_budget": static_smem_budget(),
        "new_var": ctx.new_var,
    }


def _stage_cta_loads(s: _KernelDefState) -> None:
    from ..promote_output_axis import traced_base_test
    from ..staged_loads import stage_cta_loads
    from ..staged_span_loads import stage_cta_span_loads

    renamed = s.ctx.rename_groups
    env = s.ctx.env
    policies = {
        renamed.get(name, name): policy
        for name, policy in s.fn.cute_state.element_packet_policies.items()
    }
    arguments = _staged_pass_arguments(s)
    # (An unversioned AOT bundle launches the code for inputs at any address, a
    # stage's with its kernel's.)
    unversioned = _unversioned_aot_holds_the_code(s)
    addresses_are_traced = not unversioned and all(
        map(traced_base_test(env), arguments["tensors"].values())
    )
    reductions = env.config_spec.cute_transposed_sum_sites
    if reductions:
        from ..smem_footprint import kernel_smem_footprint

        if unversioned:
            return

        def reduction_smem() -> int | None:
            # A sum over several warps keeps its partials in shared memory, too.
            used = kernel_smem_footprint(s.definition, s.ctx.constexpr_values, s.fn.pid)
            return None if used.high is None else used.high + used.padding

        arguments["reduction_smem"] = reduction_smem
    # The box of a transposed load first; where that stages nothing, the span
    # of overlapping loads (a window's taps).  No span in code that an
    # unversioned AOT bundle may hold (``_unversioned_aot_holds_the_code``):
    # the bundle launches the code for inputs at any base residue, and the
    # span's fill loads packets from the base the binding proved aligned
    # where a config with ``cute_staged_load`` and no box loaded every tap
    # by element.
    if stage_cta_loads(
        s.definition.body,
        addresses_are_traced=addresses_are_traced,
        reductions=reductions,
        packet_policies=policies,
        **arguments,
    ):
        return
    # Nor in a kernel with a transposed sum (``cute_transposed_sum_sites``):
    # its staging counts the shared memory that the reductions take
    # (``reduction_smem``), which the span's does not.
    if unversioned or reductions:
        return
    # Nor the span of a tensor that the wrapper may have moved since the
    # trace, whose base that proof is not for (``_moved_tensors``), or of
    # a tensor that not every launch has with the layout of the trace
    # (``_untraced_tensors``): the fill addresses the span by the traced
    # strides, where the taps load by the launched ones.
    from ..affine_vector_io import _moved_tensors
    from ..affine_vector_io import _untraced_tensors

    stage_cta_span_loads(
        s.definition.body,
        packet_policies=policies,
        moved=frozenset(
            renamed.get(name, name)
            for name in (
                *_moved_tensors(s.ctx.env, s.fn),
                *_untraced_tensors(s.fn),
            )
        ),
        **arguments,
    )


def _stage_cta_stores(s: _KernelDefState) -> None:
    from ..lane_memory_order import stores_keep_apart_in_every_call
    from ..staged_stores import stage_cta_stores

    stage_cta_stores(
        s.definition.body,
        apart_in_every_call=lambda stored: stores_keep_apart_in_every_call(
            s.ctx.env, stored
        ),
        **_staged_pass_arguments(s),
    )


def _share_row_invariant_operands(s: _KernelDefState) -> None:
    # A CTA of several row groups (``num_threads [R, T]``) reads an operand
    # indexed by the reduction lanes alone (a LayerNorm's weight and bias)
    # once per group; stage it through shared memory once per CTA.
    from .. import target_facts
    from ..share_row_invariant_operands import share_row_invariant_operands
    from ..share_row_invariant_operands import stores_a_row_before_its_reductions
    from ..smem_footprint import kernel_smem_footprint

    # Only a kernel that stores a row before its reductions (a residual sum)
    # stages: without one the staging measured slower.  The knob's gate reads
    # the same predicate (``staging_declines``).
    if not stores_a_row_before_its_reductions(HostFunction.current().device_ir):
        return
    ctx = s.ctx
    env = ctx.env
    arguments = _staged_pass_arguments(s)

    def footprint(definition: ast.FunctionDef) -> tuple[int | None, int]:
        bounds = kernel_smem_footprint(definition, ctx.constexpr_values, s.fn.pid)
        return bounds.high, bounds.padding

    share_row_invariant_operands(
        s.definition,
        thread_block_dims=ctx.exact_thread_block_dims,
        constexpr_values=ctx.constexpr_values,
        uniform_names=frozenset(
            ctx.rename_groups.get(name, name) for name in ctx.param_uniform_names
        ),
        tensor_element_bytes={
            name: tensor.element_size() for name, tensor in arguments["tensors"].items()
        },
        proven_tensor_stride_values=arguments["proven_tensor_stride_values"],
        proven_disjoint_tensor_pairs=arguments["proven_disjoint_tensor_pairs"],
        footprint=footprint,
        # The limit of the backend's final check (``check_smem_budget``): the
        # target's per-block maximum, static allocations capped below sm_90.
        smem_budget=lambda: target_facts.max_smem_per_block(
            env.device, env.config_spec.target_device_capability
        ),
    )


def _stage_row_lookahead(s: _KernelDefState) -> None:
    # ``cute_row_lookahead_stages``: a top-level row loop's read-only packets
    # copied one trip ahead into each thread's own shared-memory slots.
    from .. import target_facts
    from ..cute_mma_dag import MMA_DAG_HINTED_CP_ASYNC_CHECK
    from ..cutedsl_compat import fixed_l2_evict_last_store_policy_supported
    from ..cutedsl_compat import hinted_cp_async_available
    from ..row_lookahead import stage_row_lookahead
    from ..smem_footprint import kernel_smem_footprint
    from .pdl import _smem_per_sm

    ctx = s.ctx
    env = ctx.env
    renamed = ctx.rename_groups
    tensors, disjoint = _renamed_tensors_and_disjoint(s)

    def footprint(definition: ast.FunctionDef) -> tuple[int | None, int]:
        bounds = kernel_smem_footprint(definition, ctx.constexpr_values, s.fn.pid)
        return bounds.high, bounds.padding

    blocks = ctx.config.get("cute_min_blocks_per_mp", 0)
    hinted = stage_row_lookahead(
        s.definition,
        thread_block_dims=ctx.exact_thread_block_dims,
        tensors=frozenset(tensors),
        proven_disjoint_tensor_pairs=disjoint,
        constexpr_values=ctx.constexpr_values,
        uniform_names=frozenset(
            renamed.get(name, name) for name in ctx.param_uniform_names
        ),
        footprint=footprint,
        # The limit of the backend's final check (``check_smem_budget``).
        smem_budget=target_facts.max_smem_per_block(
            env.device, env.config_spec.target_device_capability
        ),
        smem_per_sm=_smem_per_sm(env.device),
        declared_blocks=blocks if type(blocks) is int else 0,
        # A copy keeps its load's L2 policy where the fixed descriptors are
        # validated and the launcher can verify the hinted ``cp.async``
        # encoding (``helion.runtime.cute.sass_check``).
        hinted_copies=fixed_l2_evict_last_store_policy_supported(
            ctx.target_device_capability, torch.version.cuda
        )
        and hinted_cp_async_available(),
    )
    lanes = s.fn.cute_state.lanes
    if hinted and MMA_DAG_HINTED_CP_ASYNC_CHECK not in lanes.sass_checks:
        lanes.sass_checks = (*lanes.sass_checks, MMA_DAG_HINTED_CP_ASYNC_CHECK)


def _validate_shared_arenas(s: _KernelDefState) -> None:
    for request in s.fn.cute_state.shared_arena_requests:
        request.validate(s.definition.body, s.ctx.rename_groups)


# ---------------------------------------------------------------------------
# The ordered tables (the call sequence of ``codegen_function_def``, verbatim)
# ---------------------------------------------------------------------------

# Tags every table starts with: the facts the context carries.
CONTEXT_FACTS = "pass_context"
# Provided by ``freeze_pass_context``: the launch shape and signature are final.
LAUNCH_SHAPE = "launch_shape"
# Provided by the kernel-def stage's entry: ``ast_rename`` has run.
RENAMED = "renamed"

DEVICE_BODY_PROLOGUE: tuple[DeviceBodyPass, ...] = (
    # First: the emitter tells its reduces apart by their inputs, which the
    # passes rewrite.
    DeviceBodyPass(
        "refuse_reductions_outside_their_lanes",
        _has_lane_fold_sites,
        _refuse_reductions_outside_their_lanes,
    ),
    DeviceBodyPass(
        "guard_atomics_on_later_thread_axes",
        _always,
        _guard_atomics_on_later_thread_axes,
    ),
    DeviceBodyPass(
        "lower_uniform_comparisons",
        _always,
        _lower_uniform_comparisons,
        requires=(CONTEXT_FACTS,),
    ),
    DeviceBodyPass(
        "lower_collective_matmul",
        _always,
        _lower_collective_matmul,
        requires=(CONTEXT_FACTS,),
        provides=("collective_matmul_lowered",),
    ),
    DeviceBodyPass(
        "lower_simt_gemm", _always, _lower_simt_gemm, requires=(CONTEXT_FACTS,)
    ),
    DeviceBodyPass(
        "extend_gathered_mma_tma_launch",
        _has_gathered_mma_tma_plan,
        _extend_gathered_mma_tma_launch,
        # Reads the wrapper-only parameters the collective lowering added.
        requires=("collective_matmul_lowered",),
        provides=("gathered_mma_launch",),
    ),
    DeviceBodyPass(
        "adopt_owned_block_dims",
        _has_owned_block_dims,
        _adopt_owned_block_dims,
        provides=("owned_block_dims",),
    ),
    DeviceBodyPass(
        "bounded_cache_prepare",
        _has_bounded_cache_request,
        _bounded_cache_prepare,
        requires=(CONTEXT_FACTS,),
        provides=("bounded_cache_prepared",),
    ),
    DeviceBodyPass(
        "freeze_pass_context",
        _always,
        freeze_pass_context,
        requires=("gathered_mma_launch", "owned_block_dims", "bounded_cache_prepared"),
        provides=(LAUNCH_SHAPE,),
    ),
)

DEVICE_BODY_PASSES: tuple[DeviceBodyPass, ...] = (
    # A row scanned in packets has its rounds before a pass looks at its loops.
    DeviceBodyPass(
        "expand_packet_scans",
        _has_packet_scan_rows,
        _expand_packet_scans,
    ),
    # Next: the CTA barriers the barrier pass deferred past a persistent
    # nest's lane reductions (lane_loops/barriers.py), before any pass moves
    # the expanded nest's statements.
    DeviceBodyPass(
        "insert_deferred_barriers",
        _always,
        _insert_deferred_barriers,
    ),
    DeviceBodyPass(
        "finalize_shared_reduce_groups",
        _has_exact_thread_block_dims,
        _finalize_shared_reduce_groups,
        requires=(LAUNCH_SHAPE,),
    ),
    DeviceBodyPass(
        "hoist_indexed_row_bases",
        _has_indexed_rows,
        _hoist_indexed_row_bases,
        # Ahead of the load fuser, which caches a base in registers, and of
        # the vectorizer, whose packets read it in front of the lane loop.
    ),
    DeviceBodyPass(
        "fuse_two_pass_loads",
        _has_exact_thread_block_dims,
        _fuse_two_pass_loads,
        requires=(LAUNCH_SHAPE,),
        provides=("two_pass_loads_fused",),
    ),
    DeviceBodyPass(
        "unroll_proved_warp_rows",
        _config_flag("cute_unroll_warp_row_sweeps"),
        _unroll_proved_warp_rows,
        requires=("two_pass_loads_fused",),
    ),
    DeviceBodyPass(
        "drop_scratch_stores",
        _config_flag("cute_scratch_forwarding"),
        _drop_scratch_stores,
        requires=("two_pass_loads_fused",),
    ),
    DeviceBodyPass(
        "vectorize_branch_local_persistent_fragments",
        _always,
        _vectorize_branch_local_persistent_fragments,
        # Its markers must survive the reduction split and the load fuser.
        requires=("two_pass_loads_fused",),
    ),
    DeviceBodyPass(
        "hoist_warp_reduce_from_vloop",
        _always,
        _hoist_warp_reduce_from_vloop,
        provides=("warp_reduces_hoisted",),
    ),
    DeviceBodyPass(
        "eliminate_duplicate_cluster_maxima",
        _has_simt_cluster,
        _eliminate_duplicate_cluster_maxima,
    ),
    DeviceBodyPass(
        "bounded_cache_cache",
        _has_bounded_cache_request,
        _bounded_cache_cache,
        requires=("bounded_cache_prepared",),
        provides=("bounded_cache_cached", "private_fragments"),
    ),
    DeviceBodyPass(
        "peel_vector_tails", _config_flag("cute_tail_peel"), _peel_vector_tails
    ),
    DeviceBodyPass(
        "vectorize_affine_tile_lanes",
        _always,
        _vectorize_affine_tile_lanes,
        requires=("private_fragments", LAUNCH_SHAPE),
    ),
    DeviceBodyPass("pack_lane_adds", _always, _pack_lane_adds),
    DeviceBodyPass("merge_literal_offset_loads", _always, _merge_literal_offset_loads),
    DeviceBodyPass("fuse_fp4_pair_dot", _always, _fuse_fp4_pair_dot),
    DeviceBodyPass("merge_sibling_v_loops", _always, _merge_sibling_v_loops),
    DeviceBodyPass(
        "optimize_vector_reductions",
        _always,
        _optimize_vector_reductions,
        requires=(LAUNCH_SHAPE,),
    ),
    DeviceBodyPass(
        "hoist_lane_invariant_reductions",
        _always,
        _hoist_lane_invariant_reductions,
        requires=(LAUNCH_SHAPE,),
    ),
    DeviceBodyPass("hoist_lane_invariant_loads", _always, _hoist_lane_invariant_loads),
    DeviceBodyPass("hoist_factored_reductions", _fast_math, _hoist_factored_reductions),
    DeviceBodyPass("fuse_fp8_pair_decode", _always, _fuse_fp8_pair_decode),
    DeviceBodyPass(
        "hoist_loop_invariant_recips", _always, _hoist_loop_invariant_recips
    ),
    DeviceBodyPass("fuse_fma", _contracts_products, _fuse_fma, provides=("fma_fused",)),
    DeviceBodyPass(
        "ring_mma_dot",
        _config_flag(RING_MMA_KEY),
        _ring_mma_dot,
        requires=(LAUNCH_SHAPE, "fma_fused"),
        provides=("ring_mma_rewritten",),
    ),
    DeviceBodyPass(
        "fragment_mma_dot",
        _config_flag(FRAGMENT_MMA_KEY),
        _fragment_mma_dot,
        requires=(LAUNCH_SHAPE, "ring_mma_rewritten"),
        provides=("fragment_mma_rewritten",),
    ),
    DeviceBodyPass(
        "stage_sweep_packets",
        _wants_staged_sweeps,
        _stage_sweep_packets,
        # Ahead of the lane unroll, which then groups the stage's loads as
        # it groups global ones; packets move, arithmetic stays.
        requires=(LAUNCH_SHAPE, "fma_fused", "fragment_mma_rewritten"),
    ),
    DeviceBodyPass(
        "plan_lane_unroll",
        _always,
        _plan_lane_unroll,
        requires=("fragment_mma_rewritten",),
        provides=("lane_unroll_plan",),
    ),
    DeviceBodyPass(
        "unroll_lane_loads",
        _wants_lane_unroll,
        _unroll_lane_loads,
        requires=("lane_unroll_plan",),
        provides=("lane_loads_unrolled",),
    ),
    DeviceBodyPass(
        "fold_lane_reductions",
        _has_folded_lanes,
        _fold_lane_reductions,
        requires=("lane_unroll_plan", "lane_loads_unrolled"),
    ),
    DeviceBodyPass(
        "stash_sibling_lane_loads",
        # Only after the lane unroll: the passes over a split lane loop are
        # trace-time loops by now.
        _wants_lane_unroll,
        _stash_sibling_lane_loads,
        requires=("lane_loads_unrolled",),
    ),
    DeviceBodyPass(
        "split_lane_loads",
        _always,
        _split_lane_loads,
        requires=("lane_loads_unrolled",),
    ),
    DeviceBodyPass(
        "complete_carried_folds",
        _has_carried_folds,
        _complete_carried_folds,
        requires=("lane_loads_unrolled",),
    ),
    DeviceBodyPass(
        "prefetch_reduction_packets",
        _has_exact_thread_block_dims,
        _prefetch_reduction_packets,
        # Preserves the global FMA decisions: packets move, arithmetic stays.
        requires=(LAUNCH_SHAPE, "fma_fused"),
    ),
    DeviceBodyPass("pipeline_inner_loads", _always, _pipeline_inner_loads),
    DeviceBodyPass(
        "pipeline_state_loads",
        _wants_pipelined_state_loads,
        _pipeline_state_loads,
        requires=(LAUNCH_SHAPE,),
        provides=("state_loads_pipelined",),
    ),
    DeviceBodyPass(
        "pack_fp32_constexpr_loops",
        _may_contract,
        _pack_fp32_constexpr_loops,
        # Packing first would obscure the state-load matcher.
        requires=("state_loads_pipelined",),
        provides=("fp32_loops_packed",),
    ),
    DeviceBodyPass(
        "hoist_packed_factored_reductions",
        _may_contract,
        _hoist_packed_factored_reductions,
        requires=("fp32_loops_packed",),
    ),
    DeviceBodyPass(
        "pack_bf16_recurrences",
        _may_contract,
        _pack_bf16_recurrences,
        # Needs the proved private recurrence and the generic fp32 pairs.
        requires=(LAUNCH_SHAPE, "state_loads_pipelined", "fp32_loops_packed"),
    ),
    DeviceBodyPass(
        "pack_unrolled_lane_loads",
        _wants_unrolled_lane_packets,
        _pack_unrolled_lane_loads,
        # Behind every pass that reads or rewrites a load phase of the lane
        # unroll as the unroll wrote it (the folds, the stashes and splits
        # of lane loads, the pipelined loads), and ahead of
        # ``divide_vector_bases`` and the bounds proofs, which then see a
        # run's first lane where they saw every lane.
        requires=(LAUNCH_SHAPE, "lane_loads_unrolled", "fp32_loops_packed"),
    ),
    DeviceBodyPass(
        "divide_vector_bases",
        _always,
        _divide_vector_bases,
        requires=(LAUNCH_SHAPE,),
    ),
    DeviceBodyPass(
        "peel_partial_chunks",
        _config_flag("cute_proven_bounds"),
        _peel_partial_chunks,
        provides=("partial_chunks_peeled",),
    ),
    DeviceBodyPass(
        "simplify_proven_loop_bounds",
        _always,
        _simplify_proven_loop_bounds,
        requires=(LAUNCH_SHAPE,),
        provides=("loop_bounds_proven",),
    ),
    DeviceBodyPass(
        "merge_unproven_peels",
        _config_flag("cute_proven_bounds"),
        _merge_unproven_peels,
        # Rejoins the peeled loops whose complete chunks the proof left alone.
        requires=("partial_chunks_peeled", "loop_bounds_proven"),
    ),
    DeviceBodyPass(
        "simplify_proven_bounds",
        _always,
        _simplify_proven_bounds,
        requires=(LAUNCH_SHAPE,),
    ),
    DeviceBodyPass(
        "fuse_cluster_online_pair",
        _always,
        _fuse_cluster_online_pair,
        provides=("cluster_pairs_fused",),
    ),
    DeviceBodyPass(
        "lower_register_row_reduction",
        _config_flag("cute_register_row"),
        _lower_register_row_reduction,
        requires=(LAUNCH_SHAPE,),
        provides=("register_rows_lowered",),
    ),
    DeviceBodyPass(
        "fuse_rolled_cluster_online_pair",
        _config_flag("cute_cluster_warp_online"),
        _fuse_rolled_cluster_online_pair,
        # The register-row lowering consumes the cluster sites when it fires.
        requires=("register_rows_lowered",),
        provides=("rolled_cluster_pairs_fused",),
    ),
    DeviceBodyPass(
        "split_rolled_vector_sums",
        _independent_reduction,
        _split_rolled_vector_sums,
        provides=("independent_sums_split",),
    ),
    DeviceBodyPass("apply_exp2_fastmath", _fast_math, _apply_exp2_fastmath),
    DeviceBodyPass(
        "validate_cluster_reduce_placement",
        _always,
        _validate_cluster_reduce_placement,
        # A check row: every pass that moves a cluster reduce ran.
        requires=(
            "warp_reduces_hoisted",
            "cluster_pairs_fused",
            "rolled_cluster_pairs_fused",
        ),
    ),
    DeviceBodyPass(
        "bounded_cache_finalize",
        _has_bounded_cache_request,
        _bounded_cache_finalize,
        requires=("bounded_cache_cached",),
    ),
    DeviceBodyPass("lower_full_tile_bounds", _always, _lower_full_tile_bounds),
    DeviceBodyPass(
        "enable_fp32_warp_redux",
        _config_flag("cute_warp_fp32_redux"),
        _enable_fp32_warp_redux,
    ),
    DeviceBodyPass(
        "lower_scalar_epilogue",
        _config_flag("cute_scalar_epilogue"),
        _lower_scalar_epilogue,
        requires=(LAUNCH_SHAPE,),
        provides=("scalar_epilogue_lowered",),
    ),
    DeviceBodyPass(
        "lower_philox_packets", _config_flag("cute_rng_packet"), _lower_philox_packets
    ),
    DeviceBodyPass(
        "hoist_exact_invariant_divisions",
        _wants_exact_division_redo,
        _hoist_exact_invariant_divisions,
        # Last among the structural passes: the sweep matchers above must
        # see the plain ``v = x / d`` sweeps.
        requires=(
            "independent_sums_split",
            "state_loads_pipelined",
            "fp32_loops_packed",
            "cluster_pairs_fused",
            "rolled_cluster_pairs_fused",
            "scalar_epilogue_lowered",
        ),
        provides=("exact_divisions_hoisted",),
    ),
    DeviceBodyPass(
        "cut_carried_values",
        _always,
        _cut_carried_values,
        requires=("exact_divisions_hoisted",),
        provides=("carried_values_cut",),
    ),
    DeviceBodyPass(
        "jam_grid_lanes",
        _config_flag("cute_grid_lane_jam"),
        _jam_grid_lanes,
        requires=("exact_divisions_hoisted", "carried_values_cut"),
    ),
    DeviceBodyPass(
        "issue_packets_first",
        # The lane jam copies each lane's statements; the two do not compose.
        _no_grid_lane_jam,
        _issue_packets_first,
        requires=("exact_divisions_hoisted", "carried_values_cut"),
    ),
    DeviceBodyPass(
        "guard_valid_copies",
        _wants_guarded_valid_copies,
        _guard_valid_copies,
        # The last pass that rewrites the body: every pass above reads the
        # group's condition and its two copies as the plain statements
        # ``complete_carried_folds`` wrote.
        # ``issue_packets_first`` leaves them that: it shares packets
        # between the lane loops a tile loop holds directly, inlines that
        # loop, and hoists only a scalar load that both copies run.
        requires=("carried_values_cut",),
    ),
    DeviceBodyPass(
        "refuse_reductions_left_in_their_lanes",
        _always,
        _refuse_reductions_left_in_their_lanes,
        # A check row, behind every pass that folds a lane into a reduce or
        # rewrites a lane loop: of the statements they leave.  Ahead of the
        # final rename and ``KERNEL_DEF_PASSES``, which take no reduce into
        # a loop and rewrite a vector lane loop that keeps one into forms
        # this check does not read (``pair_lane_math``'s loop of lane
        # pairs, ``select_native_warp_reductions``' helpers).
        requires=("warp_reduces_hoisted", "bounded_cache_cached"),
    ),
    DeviceBodyPass(
        "bounded_cache_decline_lane_partials",
        _has_bounded_cache_request,
        _bounded_cache_decline_lane_partials,
        # A check row, of the device body as its passes leave it: behind
        # the passes that fold a lane into a reduce and the one that
        # rewrites the cached lane loops.  The final rename and
        # ``KERNEL_DEF_PASSES`` run behind it.
        requires=("warp_reduces_hoisted", "bounded_cache_cached"),
    ),
)

KERNEL_DEF_PASSES: tuple[KernelDefPass, ...] = (
    KernelDefPass(
        "lower_online_chunk_reduction",
        _config_flag("cute_register_row"),
        _lower_online_chunk_reduction,
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "reassociate_boolean_guards",
        _always,
        _reassociate_boolean_guards,
        # Type facts must see the final binding names.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "lower_published_scalars",
        _config_flag("cute_fragment_published_scalars"),
        _lower_published_scalars,
        requires=(RENAMED,),
        provides=("published_scalars_lowered",),
    ),
    KernelDefPass(
        "lower_register_producers",
        _config_flag("cute_fragment_register_producers"),
        _lower_register_producers,
        requires=(RENAMED,),
        provides=("register_producers_lowered",),
    ),
    KernelDefPass(
        "validate_thread_axis_accesses",
        _always,
        _validate_thread_axis_accesses,
        # A check row over the renamed definition after the late cuts.
        requires=(RENAMED, "published_scalars_lowered", "register_producers_lowered"),
    ),
    KernelDefPass(
        "lower_scalar_policy_loads",
        _always,
        _lower_scalar_policy_loads,
        # Load/effect recognition stays intact through the late memory cuts.
        requires=("published_scalars_lowered", "register_producers_lowered"),
    ),
    KernelDefPass(
        "lower_packet_store_policy",
        _always,
        _lower_packet_store_policy,
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "validate_shared_arenas",
        _always,
        _validate_shared_arenas,
        requires=(RENAMED, "published_scalars_lowered", "register_producers_lowered"),
    ),
    KernelDefPass(
        "fixed_point_sums",
        _fixed_point_sums_on,
        _fixed_point_sums,
        # After the renames: an accumulator is one name, written by its
        # lane block alone.  Ahead of every pass that rewrites an element
        # load (the guards, the predicated and hinted loads): it types an
        # element by the plain load it is bound to, and the calls it leaves
        # are no statements any of them moves.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "compensated_sums",
        _compensated_sums_on,
        _compensated_sums,
        # Behind ``fixed_point_sums``, which takes the sums it can take in
        # integers: the accumulations left are still ``acc = acc + term``.
        # Ahead of every pass that rewrites an element load, like it: the
        # loop is copied for the threads whose fp32 sums are not finite, and
        # those passes then see each copy's loads under names of its own.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "lane_quotients",
        _lane_quotients_on,
        _lane_quotients,
        # After the renames: a quotient and the sums it divides are one name
        # each.  Ahead of ``select_native_warp_reductions``: it tells a
        # group-uniform value by the shuffle fold that made it.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "hoist_vector_broadcast_loads",
        lambda s: not _stages_or_guards_lanes(s),
        _hoist_vector_broadcast_loads,
        # Before ``pair_lane_math``: it numbers the lanes ``2 * pair`` and
        # ``2 * pair + 1``, which the hoist does not match, and would leave the
        # broadcast loads and their divisions in the lane loop.  The paired lanes select
        # the hoisted values, and what reads those stays scalar.  Before the two
        # element-load passes, as below, and before ``hoist_transposed_vector_loads``,
        # which gives up on a load between its two vector loops: a flattened tile, the
        # only one this pass matches, has one such loop.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "pack_half_extremum_folds",
        _pair_lane_math_on,
        _pack_half_extremum_folds,
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "pair_lane_math",
        _pair_lane_math_on,
        _pair_lane_math,
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "stage_indexed_row_tiles",
        _config_flag("cute_staged_indexed_rows"),
        _lower_indexed_rows,
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "select_native_warp_reductions",
        _config_flag("cute_warp_fp32_redux"),
        _select_native_warp_reductions,
        # Last of the lowerings: every earlier pass recognizes the shuffle
        # reductions by name.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "stage_cta_loads",
        _config_flag("cute_staged_load"),
        _stage_cta_loads,
        # Where ``stage_cta_stores`` runs, and before it: its effects proof
        # takes no barrier or shared memory, so a kernel staged here keeps
        # its direct stores.  Both run after ``pair_lane_math``, and their
        # effects proofs take its packed calls
        # (``staged_stores.effect_free_call``).
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "stage_cta_stores",
        _config_flag("cute_staged_store"),
        _stage_cta_stores,
        # After every pass that rewrites the kernel's stores: its proof runs
        # the body they left, and the image's stores name no tensor.  Before
        # ``guard_lanes``: the proof takes a store alone under its mask, and
        # would leave a kernel whose lanes moved under that mask unstaged.
        # Before ``hint_element_loads``: the proof takes plain loads, not the
        # hinted helper calls, and would leave a hinted kernel unstaged.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "hoist_transposed_vector_loads",
        _always,
        _hoist_transposed_vector_loads,
        # After ``stage_cta_loads``/``stage_cta_stores`` (so explicit SMEM
        # staging takes priority when enabled) and before ``guard_lanes`` /
        # ``predicate_element_loads`` / ``hint_element_loads``.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "guard_lanes",
        _config_flag("cute_guarded_lanes"),
        _guard_lanes,
        # After every pass that matches a packet's hoists directly above its
        # V-loop and its flushes directly after it, or a store alone under
        # its mask (``stage_cta_stores``): this one nests them under the
        # stores' guard.  A staged store is a store under the same mask, so
        # its lanes move under it too; a store the staged form split by CTA
        # (a partial last tile) is no group of stores and keeps its lanes.
        # Before ``hint_element_loads``: the run ahead of a store ends at a
        # call the relocation proofs do not know, the hinted helpers among
        # them.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "hoist_vector_broadcast_loads",
        _stages_or_guards_lanes,
        _hoist_vector_broadcast_loads,
        # After ``guard_lanes`` so packet hoists and store staging stay intact;
        # before ``predicate_element_loads`` and ``hint_element_loads`` so the
        # hoisted plain/conditional scalar loads still receive cache policies.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "predicate_element_loads",
        _config_flag("cute_predicated_element_loads"),
        _predicate_element_loads,
        # After ``guard_lanes``: a masked element load's test is then the
        # mask the program gave it wherever its store's guard implies the
        # tile masks and bounds, which is the test of the select the load's
        # fill comes from.  Before ``hint_element_loads``, whose predicated
        # form has no fill: a load taken here carries the policy that pass
        # would give it.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "hint_element_loads",
        _element_load_hints,
        _hint_element_loads,
        # Last, after every pass that reads, moves or merges an element load
        # (the staged store's proof reads them, ``guard_lanes`` moves them,
        # ``predicate_element_loads`` takes the masked ones it can prove):
        # the loads still plain here are the ones that take a hint.  A hint
        # changes no value and no store, and the staged image's loads name
        # no tensor parameter.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "widen_lane_words",
        _widen_lane_words_on,
        _widen_lane_words,
        # Last of the passes that match a packet's lanes: the lanes it
        # widens from their packet's words are no longer the 16-bit carriers
        # every pass above matches, and it takes the packed pairs as
        # ``pair_lane_math`` left them.  ``share_row_invariant_operands``
        # behind it matches no lane: it reads whole packet calls, and where
        # it is to stage them this pass does not run.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "share_row_invariant_operands",
        # The pass declines a CTA of one row group itself.
        _config_flag("cute_share_invariant_operands"),
        _share_row_invariant_operands,
        # After every pass that rewrites a load (the policy lowerings, the
        # staged images, the element-load hints, the packets that
        # ``widen_lane_words`` loads as words): it reads the final packet
        # calls and copies them verbatim into the lead group's staging.  A
        # packet of words is no carrier as wide as its tensor's elements,
        # and the pass would leave that operand its loads in every group,
        # which is why the widening stays out of the CTAs this pass stages
        # in (``_widen_lane_words_on``).
        # Before ``insert_spread_pad`` and ``check_smem_budget`` (the
        # backend's finalize step), which count its images.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "unswitch_selects",
        _config_flag("cute_unswitch_selects"),
        _unswitch_selects,
        # Behind the passes above that rewrite a loop's statements: the
        # copies it makes bind one name in both, each with its own side's
        # value, and those passes read a name by its one binding.  It reads
        # the finished statements (the hinted and predicated loads, the
        # packed pairs), which its effect proofs know.  The lookahead
        # behind it finds its loop as this pass left it, and refuses one
        # that was copied (a second loop, a loop in a branch, a name bound
        # twice).
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "whole_chunk_arms",
        _config_flag("cute_realign_reduction_rows"),
        _whole_chunk_arms,
        # Behind ``unswitch_selects``, which reads a name by its one binding:
        # the two statement lists this pass makes bind one name in both.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "stage_row_lookahead",
        _config_flag(ROW_LOOKAHEAD_KEY),
        _stage_row_lookahead,
        # After every pass that rewrites a load (the policy lowerings, the
        # staged images, the element-load hints, the shared operand
        # staging): its packets are the loop's final loads, and its effects
        # proof reads every write.  Before ``insert_spread_pad`` and
        # ``check_smem_budget``, which count its buffer, and before
        # ``module_statements``, which emits its SASS check.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "validate_parallel_row_sum",
        _config_flag("cute_parallel_row_sum"),
        _validate_parallel_row_sum,
        # Validate shared-memory order and CTA convergence on the final AST.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "check_mixed_tile_order",
        _config_flag("cute_mixed_tile_order"),
        _check_mixed_tile_order,
        # A check of the finished kernel: after every pass that could add a
        # reader of the block index.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "hoist_reload_barriers",
        _always,
        _hoist_reload_barriers,
        # Behind every pass that reads a reload behind its barrier (the
        # forwarding of a sweep's stores, the guards, the predicated and
        # hinted loads, the word widening): each has given the load its
        # form, and only the barrier moves.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "owner_epilogue",
        _config_flag("cute_owner_epilogue"),
        _owner_epilogue,
        # After every pass that reads or rewrites the statements behind a
        # fold where the lowering left them, in the kernel's own statement
        # list (the fixed-point sums, the quotient pairs, the lane math),
        # and after the barriers have left the loops behind them, so that a
        # section holds the barrier it replaces (``fixed_point_fold``
        # follows, for the folds this pass has marked).  The statements keep
        # their form: the pass puts them under the fold's owner test, hands
        # over what later statements read of them and marks the folds whose
        # results only the owners read.  Ahead of ``share_sincos``: a sine
        # and a cosine of one value go under the owner test as two calls
        # and are shared there, where this pass would decline the tuple
        # assignment that ``share_sincos`` writes.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "fixed_point_fold",
        _fixed_point_fold_on,
        _fixed_point_fold,
        # Behind ``owner_epilogue``, which reads the kernel's folds where
        # the lowering left them and marks the ones only the owners read:
        # this pass replaces a conversion of ``fixed_point_sums`` and the
        # two folds behind it by one call that keeps their names, their
        # place and that mark.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "lower_half_atomics",
        _always,
        _lower_half_atomics,
        # Behind every pass that knows ``cute.arch.atomic_add`` by name: the lane
        # splits, the packets of adds and the stores that it orders.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "split_lanes_at_barriers",
        _always,
        _split_lanes_at_barriers,
        # Behind every pass that reads the lanes of a packet as one loop.
        requires=(RENAMED,),
    ),
    KernelDefPass(
        "share_sincos",
        _always,
        _share_sincos,
        # Last: every pass before it reads a sine and a cosine as two ordinary
        # calls, and names are variables only after the renames.
        requires=(RENAMED,),
    ),
)


def _check_pass_order(
    stages: tuple[tuple[str, tuple[DeviceBodyPass | KernelDefPass, ...]], ...],
    provided: set[str],
) -> None:
    """Every ``requires`` tag names a tag an earlier entry (or the stage's
    inputs) provides, and no tag is provided twice: the tables form a DAG."""
    provided = set(provided)
    for stage, entries in stages:
        for entry in entries:
            missing = set(entry.requires) - provided
            if missing:
                raise AssertionError(
                    f"{stage}: {entry.name} requires {sorted(missing)} before any "
                    "entry provides them"
                )
            repeated = set(entry.provides) & provided
            if repeated:
                raise AssertionError(
                    f"{stage}: {entry.name} provides {sorted(repeated)} twice"
                )
            provided |= set(entry.provides)


_check_pass_order(
    (
        ("DEVICE_BODY_PROLOGUE", DEVICE_BODY_PROLOGUE),
        ("DEVICE_BODY_PASSES", DEVICE_BODY_PASSES),
        ("KERNEL_DEF_PASSES", KERNEL_DEF_PASSES),
    ),
    {CONTEXT_FACTS, RENAMED},
)


def _locate_statements(statements: Iterable[ast.AST]) -> None:
    """Give the statements an entry built without a location one.

    The passes clone and compare statements through ``ast.unparse``, which
    reads the location of an assignment, a ``for`` loop, a ``with`` block and
    a function definition (it looks for their type comment) and raises
    ``AttributeError`` on one that has none.  A statement that a pass builds
    with an ``ast`` constructor has none, so both stages run this after every
    entry instead of relying on each pass to fix up what it hands on.  It
    looks at statements only: ``ast.unparse`` reads no expression's location,
    and a walk of the statements costs under one percent of a render, where
    ``ast.fix_missing_locations`` over the whole body after every entry costs
    about a sixth of it.
    """
    for statement in iter_statements(statements):
        if not hasattr(statement, "lineno"):
            ast.fix_missing_locations(statement)


def run_device_body_passes(
    body: list[ast.stmt], ctx: DeviceBodyContext
) -> tuple[list[ast.stmt], list[ast.arg]]:
    """``CuteBackend.finalize_device_body``: the pre-rename stage.

    Returns the rewritten body and the kernel parameters the stage appended
    to ``ctx.args``.  ``ctx.constexpr_values`` is filled and
    ``ctx.pass_context`` set for the post-rename stage (the proven launch
    shape is ``ctx.pass_context.exact_thread_block_dims``).
    ``LaneUnrollNotApplied``, ``BackendUnsupported`` and ``InvalidConfig``
    propagate unchanged: ``generate_ast`` and the autotuner act on them.
    """
    state = _DeviceBodyState(body, ctx)
    for entry in DEVICE_BODY_PROLOGUE:
        if entry.gate(state):
            entry.run(state)
            _locate_statements(state.kernel_body)
    for entry in DEVICE_BODY_PASSES:
        if entry.gate(state):
            entry.run(state)
            _locate_statements(state.kernel_body)
    ctx.pass_context = state.ctx
    return state.kernel_body, state.args[len(ctx.args) :]


def run_kernel_def_passes(
    definition: ast.FunctionDef, prefix: list[ast.stmt], ctx: DeviceBodyContext
) -> None:
    """``CuteBackend.finalize_kernel_def``: the post-rename stage, in place."""
    state = _KernelDefState(definition, prefix, ctx)
    for entry in KERNEL_DEF_PASSES:
        if entry.gate(state):
            entry.run(state)
            _locate_statements((state.definition, *state.prefix))
