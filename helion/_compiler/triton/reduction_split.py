"""A row reduction split across programs (``Config.reduction_splits``).

A kernel such as ``examples/sum.py``'s ``sum_kernel``::

    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)

gives each program whole rows, so with few rows (a ``[1, n]`` row, or
``[4, n]``) a handful of programs read the whole tensor on a handful of the
GPU's compute units, however long the rows are.  With
``reduction_splits=[S]`` the row is cut into chunks of about ``n / S``
elements (of whole loop blocks for a looped reduction), and the launch grid
gets a second axis of a program per chunk (at most ``S``, a program per
element at most); the program ``s`` reduces the ``s``-th chunk of the
reduced dim, and stores its partial result, in the reduction's accumulator
dtype (fp32 for fp16 or bf16 sums), to a workspace ``[m, chunks]`` that the
generated host code allocates (no more elements than the ``[m, n]`` input
whose rows the kernel loads).  After the launch the host code combines the
partials of each row with ``torch.sum`` (or ``torch.amax`` /
``torch.amin``) and stores the result into ``out``, through the casts the
kernel applied to the reduction's result.

Only one plain pattern takes the option (:func:`analyze_reduction_split`);
every other kernel keeps its code, and so does every config that leaves the
option out or sets every entry to 1.  The pattern is a kernel with one root
loop over one ``hl.tile`` (from 0, unit step) whose body only loads tiles of
rows of a static length (``x[tile, :]``, no extra mask), combines them
elementwise, reduces them over the row once (sum, amax or amin) and stores
the result, through casts, into a 1-D output covered by the tile's range
(``out[tile] = ...``).  Each element of a row then contributes to the
result through the reduction alone, so the rows can be reduced in chunks in
any order: integer sums give the same bits, float sums are rounded in
another order (from fp32 or fp64 partials, never from half precision), and
max and min the same values.  Code generated with Inductor's load or store
transforms (a fused prologue or epilogue) does not split
(:func:`unsplit_under_transforms`).
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2

from ... import exc
from ...language import _tracing_ops
from ...language import memory_ops
from ...runtime.config import Config
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import TensorArg
from ..emitter_protocols import KernelGenerator
from ..emitter_protocols import TransformPolicy
from ..host_function import HostFunction
from ..indexing_strategy import SubscriptIndexing
from ..indexing_strategy import is_block_size_index
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering
from ..program_id import typed_program_id
from ..reduction_strategy import LoopedReductionStrategy
from ..reduction_strategy import PersistentReductionStrategy
from ..reduction_strategy import reduction_acc_dtype

if TYPE_CHECKING:
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..emitter_protocols import KernelTransforms
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceLoopState

# The reductions whose partial results combine with the same reduction.
_SPLIT_REDUCTIONS = {"sum": "torch.sum", "max": "torch.amax", "min": "torch.amin"}
# The dtypes the reduction's result passes through on its way to the output
# (the reduction's own, casts, the output's), all of one kind, whose casts
# PyTorch applies after the launch as Triton does in the kernel: floats
# round to nearest even, integers wrap.  The workspace dtype is the
# accumulator's, which the combining PyTorch reduction takes for these.
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


@dataclasses.dataclass(frozen=True)
class ReductionSplitPlan:
    """What :func:`analyze_reduction_split` proved about a kernel."""

    rdim: int
    """The block id of the reduced dim."""
    length: int
    """The reduced dim's extent (its size hint where it is symbolic)."""
    root_block: int
    """The block id of the root loop's tile."""
    reduction_type: str
    """``sum``, ``max`` or ``min``."""
    acc_dtype: torch.dtype
    """The reduction's accumulator dtype: the partials' and the workspace's."""
    casts: tuple[torch.dtype, ...]
    """The dtypes the kernel casts the reduction's result to before it is
    stored, in order: the reduction's own result dtype, those of the casts
    applied to it, and the output's (the store's cast)."""
    out: torch.Tensor
    """The fake tensor of the output the kernel stores the result into."""
    row_bytes: int
    """The bytes the loads feeding the reduction read for one row: what one
    program of the unsplit kernel reads per row of its tile."""
    splittable: bool
    """Whether the extents and dtypes of this binding let the split apply;
    the kernel's structure alone decides that a plan exists, so that the
    ``reduction_splits`` field is the same at every shape
    (``structural_fingerprint``, which ``autotune_multi`` compares), and a
    binding that is not splittable ignores the option."""


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _symnode_block_id(node: object, env: CompileEnvironment) -> int | None:
    """The block id of a tile's ``block_size`` node, else None."""
    if not isinstance(node, torch.fx.Node) or node.target is not (
        _tracing_ops._get_symnode
    ):
        return None
    value = node.meta.get("val")
    if not isinstance(value, torch.SymInt) or not is_block_size_index(value):
        return None
    return env.get_block_id(value)


def _is_host_tensor(node: object) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.target is _tracing_ops._host_tensor
        and isinstance(node.meta.get("val"), torch.Tensor)
    )


def _row_load(node: torch.fx.Node, root_block: int, env: CompileEnvironment) -> bool:
    """A load ``x[tile, :]`` without an extra mask: indexed only by the root
    tile, full slices and ``None``."""
    tensor, subscript, *rest = node.args
    if node.kwargs or not _is_host_tensor(tensor) or any(x is not None for x in rest):
        return False
    if not isinstance(subscript, (list, tuple)):
        return False
    for index in subscript:
        if index is None or index == slice(None):
            continue
        if _symnode_block_id(index, env) != root_block:
            return False
    return True


def _loads_whole_rows(
    node: torch.fx.Node,
    root_size: int | torch.SymInt,
    length: int,
    env: CompileEnvironment,
) -> bool:
    """Whether the row load ``node`` indexes a dim of its tensor as long as
    the tile's extent with the tile and a dim as long as the row with a full
    slice (not a dim of 1 that broadcasts): its tensor then holds at least
    ``m * n`` elements."""
    tensor = cast("torch.fx.Node", node.args[0]).meta["val"]
    subscript = cast("list[object]", node.args[1])
    dim = 0
    tile_dim = row_dim = False
    for index in subscript:
        if index is None:
            continue
        size = tensor.size(dim)
        if index == slice(None):
            # A dim the binding specializes (mark_static) by its value.
            row_dim |= env.static_kernel_tensor_extent(size) == length
        else:
            tile_dim |= env.known_equal(size, root_size)
        dim += 1
    return tile_dim and row_dim


def _cast_kind(dtype: torch.dtype) -> str | None:
    if dtype in _FLOAT_DTYPES:
        return "float"
    if dtype in _INT_DTYPES or dtype == torch.bool:
        return "int"
    return None


def analyze_reduction_split(device_ir: DeviceIR) -> ReductionSplitPlan | None:
    """The plan of a kernel whose row reduction ``reduction_splits`` can
    split across programs, or None when the kernel's structure is not
    exactly the pattern of this module's docstring.  The conditions on
    extents and dtypes (below: the reduced dim's extent a nonzero constant,
    the output as long as the tile's extent, the dtypes, the load of whole
    rows) decide only ``ReductionSplitPlan.splittable``.

    It holds when, with ``tile`` the only root loop's only tile:

    - the kernel has one root loop (and one phase), over a single
      ``hl.tile`` that starts at 0 with unit step, and no other device loops
      or branches (the reduction roller's loop graphs aside);
    - one reduction, a sum, an amax or an amin over a reduction dim whose
      extent is a nonzero constant (``static_shapes``, or a specialized
      size), reduces a ``[tile, n]`` value to ``[tile]``;
    - every other node of the loop body is a tensor or a tile size, a load
      ``x[tile, :]`` (subscripted by the tile, full slices and ``None``,
      without an extra mask), an elementwise op or a reduction mask on the
      way from those loads to the reduction, or one store
      ``out[tile] = value`` without an extra mask, whose value is the
      reduction's result or casts of it, into a 1-D ``out`` whose size is
      the tile's extent;
    - the reduction's result dtype, the casts' and the output's are all
      fp16, bf16, fp32 or fp64, or all signed integer, uint8 or bool types,
      so that PyTorch's casts after the launch round and wrap as Triton's
      do, and the accumulator's dtype is fp32, fp64 or one of those integer
      types (not bool: an amax of bools);
    - at least one load reads whole rows: it indexes a dim of its tensor as
      long as the tile's extent with the tile and a dim as long as the row
      with a full slice (``x[tile, :]`` of an ``[m, n]`` ``x``, not only
      broadcasts of ``[tile]`` and ``[n]`` loads or of dims of 1), so its
      tensor has at least ``m * n`` elements and the workspace of ``m * S``
      partials (``S <= n``) is no larger than that tensor.
    """
    from ..device_ir import ReductionLoopGraphInfo
    from ..device_ir import RootGraphInfo

    env = CompileEnvironment.current()
    if len(device_ir.root_ids) != 1 or len(device_ir.phases) > 1:
        return None
    if len(device_ir.grid_block_ids) != 1 or len(device_ir.grid_block_ids[0]) != 1:
        return None
    (root_block,) = device_ir.grid_block_ids[0]
    if root_block in device_ir.noncanonical_task_origin_block_ids:
        return None
    root_info = device_ir.graphs[device_ir.root_ids[0]]
    if not isinstance(root_info, RootGraphInfo):
        return None

    reductions: list[torch.fx.Node] = []
    stores: list[torch.fx.Node] = []
    for node in root_info.graph.nodes:
        if node.op != "call_function":
            continue
        lowering = node.meta.get("lowering")
        if isinstance(lowering, ReductionLowering):
            reductions.append(node)
        elif node.target is memory_ops.store:
            stores.append(node)
    if len(reductions) != 1 or len(stores) != 1:
        return None
    (reduction,) = reductions
    (store,) = stores
    lowering = reduction.meta["lowering"]
    assert isinstance(lowering, ReductionLowering)
    rdim = lowering.block_index
    reduction_type = lowering.reduction_type
    if reduction_type not in _SPLIT_REDUCTIONS:
        return None
    rdim_info = env.block_sizes[rdim]
    if not rdim_info.reduction:
        return None
    numel = env.specialize_expr(rdim_info.numel)
    # A row length that the binding fixes (static_shapes, hl.specialize,
    # torch._dynamo.mark_static), nonzero; another binding of the kernel
    # may leave it symbolic.
    static_length = isinstance(numel, (int, sympy.Integer))
    length = int(numel) if static_length else rdim_info.size_hint()
    splittable = static_length and length > 0
    for graph_info in device_ir.graphs:
        if graph_info is root_info:
            continue
        if not (
            isinstance(graph_info, ReductionLoopGraphInfo)
            and graph_info.block_ids == [rdim]
        ):
            return None

    # The reduction reduces ``[tile, n]`` to ``[tile]``.
    inputs = [n for n in reduction.all_input_nodes if "val" in n.meta]
    if len(inputs) != 1:
        return None
    fake_input = inputs[0].meta["val"]
    fake_output = reduction.meta.get("val")
    if (
        not isinstance(fake_input, torch.Tensor)
        or not isinstance(fake_output, torch.Tensor)
        or fake_input.ndim != 2
        or fake_output.ndim != 1
        or env.get_block_id(fake_output.size(0)) != root_block
        or env.get_block_id(fake_input.size(0)) != root_block
    ):
        return None

    # The store ``out[tile] = value`` of the reduction's result, through
    # casts (the store's own cast to the output's dtype among them).
    out_node, subscript, value, *store_rest = store.args
    if store.kwargs or any(x is not None for x in store_rest):
        return None
    if not _is_host_tensor(out_node):
        return None
    assert isinstance(out_node, torch.fx.Node)
    out = out_node.meta["val"]
    root_size = env.block_sizes[root_block].size
    if (
        not isinstance(subscript, (list, tuple))
        or len(subscript) != 1
        or _symnode_block_id(subscript[0], env) != root_block
        or out.ndim != 1
        or not isinstance(root_size, (int, torch.SymInt))
    ):
        return None
    splittable &= env.known_equal(out.size(0), root_size)
    converts: list[torch.fx.Node] = []
    while value is not reduction:
        if not (
            isinstance(value, torch.fx.Node)
            and value.target is torch.ops.prims.convert_element_type.default
            and len(value.users) == 1
        ):
            return None
        converts.append(value)
        value = value.args[0]
    if len(reduction.users) != 1:
        return None
    casts = [
        fake_output.dtype,
        *(cast("torch.dtype", node.args[1]) for node in reversed(converts)),
        out.dtype,
    ]
    kinds = {_cast_kind(dtype) for dtype in casts}
    acc_dtype = reduction_acc_dtype(reduction_type, fake_input, fake_output)
    splittable &= (
        len(kinds) == 1
        and None not in kinds
        and acc_dtype in (torch.float32, torch.float64, *_INT_DTYPES)
    )

    # Every node feeding the reduction loads rows or combines them
    # elementwise; nothing else is computed.
    allowed = {store, reduction, *converts}
    pending = [reduction]
    while pending:
        node = pending.pop()
        for arg in node.all_input_nodes:
            if arg in allowed:
                continue
            if not _feeds_row_reduction(arg, root_block, env):
                return None
            allowed.add(arg)
            pending.append(arg)
    row_bytes = 0
    loads_rows = False
    for node in root_info.graph.nodes:
        if node.op == "call_function" and node not in allowed:
            if not (_is_host_tensor(node) or node.target is _tracing_ops._get_symnode):
                return None
        if node.target is memory_ops.load and node in allowed:
            # A row of the reduced dim, or one element per row.
            loaded = node.meta["val"]
            assert isinstance(loaded, torch.Tensor)
            covers_row = any(env.get_block_id(size) == rdim for size in loaded.shape)
            loads_rows |= _loads_whole_rows(node, root_size, length, env)
            row_bytes += loaded.dtype.itemsize * (length if covers_row else 1)
    splittable &= loads_rows
    for graph_info in device_ir.graphs:
        if graph_info is root_info:
            continue
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            if isinstance(node.meta.get("lowering"), ReductionLowering):
                if node.meta["lowering"].reduction_type != reduction_type:
                    return None
            elif not _feeds_row_reduction(node, root_block, env):
                return None

    return ReductionSplitPlan(
        rdim=rdim,
        length=length,
        root_block=root_block,
        reduction_type=reduction_type,
        acc_dtype=acc_dtype,
        casts=tuple(casts),
        out=out,
        row_bytes=row_bytes,
        splittable=splittable,
    )


def _feeds_row_reduction(
    node: torch.fx.Node, root_block: int, env: CompileEnvironment
) -> bool:
    """Whether ``node`` may feed the split reduction: a tensor, a tile size,
    a row load, a reduction mask or an elementwise op."""
    if node.op != "call_function":
        return False
    if _is_host_tensor(node) or node.target is _tracing_ops._get_symnode:
        return True
    if node.target is memory_ops.load:
        return _row_load(node, root_block, env)
    if node.target is _tracing_ops._mask_to:
        return True
    return isinstance(node.meta.get("lowering"), PointwiseLowering) and isinstance(
        node.meta.get("val"), torch.Tensor
    )


def reduction_split_plan() -> ReductionSplitPlan | None:
    """The plan :func:`analyze_reduction_split` recorded for the kernel
    being compiled (``TritonBackend.register_search_surface``)."""
    from .backend import TritonSearchFacts

    facts = CompileEnvironment.current().config_spec.backend_facts
    if not isinstance(facts, TritonSearchFacts):
        return None
    return facts.reduction_split_plan


def _config_split(config: Config, plan: ReductionSplitPlan) -> int:
    """The config's ``reduction_splits`` entry for ``plan``'s reduction (1
    for a binding that is not splittable, which ignores it)."""
    spec = CompileEnvironment.current().config_spec
    if (
        not plan.splittable
        or not spec.reduction_splits
        or not spec.supports_config_key("reduction_splits")
    ):
        return 1
    return spec.reduction_splits.config_get(config.reduction_splits, plan.rdim, 1)


def configured_reduction_split(fn: DeviceFunction, plan: ReductionSplitPlan) -> int:
    """The number of programs ``fn``'s config splits ``plan``'s reduction
    across at most: the config's entry, but no more than the row's elements
    (the strategies launch a program per chunk of the row they cut)."""
    return min(_config_split(fn.config, plan), plan.length)


def _persistent_chunk(plan: ReductionSplitPlan, split: int) -> int:
    """The elements of the row a persistent split's program reduces."""
    return next_power_of_2(_cdiv(plan.length, split))


def _splits_under_transforms(
    func: HostFunction, config: Config, transforms: KernelTransforms
) -> bool:
    plan = reduction_split_plan()
    return (
        plan is not None
        and _config_split(config, plan) > 1
        and (
            transforms.store_transform is not None
            or transforms.load_transform is not None
        )
    )


def _unsplit_config(config: Config) -> Config:
    """``config`` without its split, normalized, for a pass under Inductor's
    load or store transforms: a fused epilogue stores the kernel's own
    results, which the split leaves to the host.  A reduction the config
    keeps persistent, of which the split gave each program a chunk, rolls
    into loops of that chunk, of two elements at least (a loop's smallest
    block; the whole row may pass the elements a tile holds), unless its
    slot is pinned persistent.  A tile of the root block and that loop (or
    the whole row) past ``Backend.max_tensor_numel``, which only a chunk of
    one element can leave, refuses the config (``InvalidConfig``, as a
    render refuses a config)."""
    env = CompileEnvironment.current()
    plan = reduction_split_plan()
    assert plan is not None
    values = {k: v for k, v in config.config.items() if k != "reduction_splits"}
    loops = env.config_spec.reduction_loops
    if plan.rdim in loops.valid_block_ids():
        index = loops.block_id_to_index(plan.rdim)
        current = list(cast("list[int | None]", config.reduction_loops))
        if index < len(current) and current[index] is None and not loops[index].pinned:
            split = min(_config_split(config, plan), plan.length)
            chunk = max(_persistent_chunk(plan, split), 2)
            if chunk < plan.length:
                current[index] = chunk
                values["reduction_loops"] = current
            else:
                chunk = next_power_of_2(plan.length)
            max_numel = env.backend.max_tensor_numel
            # The root tile's rows as codegen takes them (a dim of 1 tiles
            # by 1, a fixed block size has no config slot, a tunable's
            # takes its value); a size without a value at compile time is
            # left to the render.
            try:
                rows: int | None = env.block_sizes[plan.root_block].from_config_int(
                    config, key=False
                )
            except exc.InvalidConfig:
                rows = None
            if max_numel is not None and rows is not None and rows * chunk > max_numel:
                raise exc.InvalidConfig(
                    f"reduction_splits: the unsplit kernel of a fused prologue "
                    f"or epilogue has no tile of {rows} rows within the "
                    f"{max_numel} elements a tile holds"
                )
    unsplit = Config(**values)  # pyrefly: ignore[bad-argument-type]
    env.config_spec.normalize(unsplit)
    return unsplit


def unsplit_under_transforms() -> KernelGenerator:
    """The kernel generator that declines a split under Inductor's load or
    store transforms (``TritonBackend.kernel_generators``): it applies to
    such a pass of a config that splits, honors none, and continues the
    ordinary pass with :func:`_unsplit_config`."""

    def generate(
        func: HostFunction, config: Config, emit: bool, transforms: KernelTransforms
    ) -> ast.Module:
        raise AssertionError("a split declines every pass it applies to")

    return KernelGenerator(
        name="unsplit_reduction_under_transforms",
        applies=_splits_under_transforms,
        generate=generate,
        transform_policy=TransformPolicy(
            excluded=frozenset({"store_transform", "load_transform"}),
            decline=_unsplit_config,
        ),
    )


def _narrow_index_limit(env: CompileEnvironment) -> int | None:
    """The largest value the split's index arithmetic holds without int64:
    the index dtype's largest and, below 64 bits, the int32 program id's
    (``program_id._program_id_type``); None for a 64-bit index dtype."""
    if torch.iinfo(env.index_dtype).bits == 64:
        return None
    return min(torch.iinfo(env.index_dtype).max, torch.iinfo(torch.int32).max)


class _SplitReduction:
    """What the split reduction strategies share: the split's program id,
    the partial result and the workspace."""

    split: int
    plan: ReductionSplitPlan
    pid_var: str
    partial_var: str | None
    workspace: str | None
    fn: DeviceFunction

    def _init_split(
        self, fn: DeviceFunction, split: int, chunk: int, plan: ReductionSplitPlan
    ) -> None:
        env = CompileEnvironment.current()
        self.split = split
        self.plan = plan
        self.partial_var = None
        self.workspace = None
        self.pid_var = fn.new_var("pid_rsplit", dce=True)
        pid = typed_program_id(1)
        limit = _narrow_index_limit(env)
        if limit is not None and plan.length + chunk > limit:
            # A row past the index arithmetic (one the host code expands;
            # the arguments chose the dtype): the chunks' starts and bounds
            # in int64.  (An index dtype narrower than 32 bits wraps its
            # lanes' offsets past its range split or not.)
            pid = f"{pid}.to(tl.int64)"
        fn.preamble.append(statement_from_string(f"{self.pid_var} = {pid}"))

    def _record_partial(self, expr: str, target: list[ast.AST] | None) -> str:
        """Assign the reduction's result before its cast to the result dtype
        (``ReductionLowering`` and the looped strategy cast it) to a
        variable, which the workspace store reads.  ``target`` is where the
        assignment goes (a loop's ``outer_suffix``), None for the statements
        being generated."""
        assert self.partial_var is None, "a split reduction is reduced once"
        self.partial_var = self.fn.new_var("rsplit_partial", dce=True)
        statement = statement_from_string(f"{self.partial_var} = {expr}")
        if target is None:
            self.fn.codegen.add_statement(statement)
        else:
            target.append(statement)
        return self.partial_var

    def base_index_expr(self, chunk: str) -> str:
        """The first index of this program's chunk of ``chunk`` elements (the
        program id has the index's width: ``typed_program_id``)."""
        return f"{self.pid_var} * {chunk}"

    def store_partial(self, state: CodegenState) -> ast.AST:
        """The store of this program's partial results into the workspace in
        place of ``out[tile] = value``: ``workspace[tile, s] = partial``."""
        env = CompileEnvironment.current()
        fn = state.device_function
        assert self.partial_var is not None, "the reduction precedes its store"
        assert self.workspace is None, "a split reduction is stored once"
        out = state.proxy_arg(0)
        assert out is self.plan.out
        subscript = state.proxy_arg(1)
        assert isinstance(subscript, (list, tuple))
        indexing = SubscriptIndexing.compute_per_dim_indexing(
            state, out, [*subscript], None, for_store=True, dtype=env.index_type()
        )
        (row,) = indexing.dim_index_exprs
        host = HostFunction.current()
        out_host = host.tensor_to_origin[out].host_str()
        rows = out.size(0)
        static_rows = (
            int(rows)
            if isinstance(rows, int) or isinstance(rows._sympy_(), sympy.Integer)
            else None
        )
        rows_host = f"{out_host}.size(0)" if static_rows is None else str(static_rows)
        # The host name is free of the host function's own names (as in
        # ``DeviceFunction.host_grid_arg``).
        code = host.fn.__code__
        host_names = {
            *code.co_names,
            *code.co_varnames,
            *code.co_freevars,
            *code.co_cellvars,
        }
        name = fn.new_var("rsplit_workspace")
        while f"_{name}" in host_names:
            name = fn.new_var("rsplit_workspace")
        host_name = f"_{name}"
        fn.host_constexpr_def(
            host_name,
            f"torch.empty(({rows_host}, {self.split}), dtype={self.plan.acc_dtype!r}, "
            f"device={out_host}.device)",
        )
        fn.arguments.append(
            TensorArg(
                name,
                torch.empty(
                    (int(env.size_hint(rows)), self.split),
                    dtype=self.plan.acc_dtype,
                    device="meta",
                ),
                host_name,
            )
        )
        self.workspace = host_name
        mask = ast.unparse(indexing.mask_expr)
        # The workspace's offsets in int64 unless they provably fit the
        # index dtype: a row tensor the host code builds (an expand) can
        # reach more than the arguments that chose the index dtype.
        offset_row = row
        limit = _narrow_index_limit(env)
        if limit is not None and not (
            static_rows is not None and static_rows * self.split <= limit
        ):
            offset_row = f"{row}.to(tl.int64)"
        return expr_from_string(
            f"tl.store({name} + ({offset_row} * {self.split} + {self.pid_var}), "
            f"{self.partial_var}, {mask})"
        )

    def finish_statements(self) -> list[ast.AST]:
        """The host statements after the launch that combine the partials and
        store them into the output through the kernel's casts.  They write
        ``out`` through ``out.detach()``, as the kernel's own store writes it
        whether or not it requires grad (an ``out=`` argument or an in-place
        copy of a tensor that requires grad raises under grad mode)."""
        assert self.workspace is not None
        out = HostFunction.current().tensor_to_origin[self.plan.out].host_str()
        out_host = f"{out}.detach()"
        combine = f"{_SPLIT_REDUCTIONS[self.plan.reduction_type]}({self.workspace}, -1"
        steps: list[torch.dtype] = []
        dtype = self.plan.acc_dtype
        for cast_dtype in self.plan.casts:
            if cast_dtype != dtype:
                steps.append(cast_dtype)
                dtype = cast_dtype
        if not steps:
            return [statement_from_string(f"{combine}, out={out_host})")]
        casts = "".join(f".to({dtype!r})" for dtype in steps[:-1])
        return [statement_from_string(f"{out_host}.copy_({combine}){casts})")]


class SplitPersistentReductionStrategy(_SplitReduction, PersistentReductionStrategy):
    """A persistent reduction over one chunk of the reduced dim per program:
    the chunk is the reduction's block, ``next_power_of_2(cdiv(n, split))``
    elements, and ``cdiv(n, chunk)`` programs (``split`` at most) reduce one
    each, program ``s`` the ``s``-th (the last one may be partly past
    ``n``)."""

    def __init__(
        self,
        fn: DeviceFunction,
        block_index: int,
        split: int,
        plan: ReductionSplitPlan,
    ) -> None:
        super().__init__(fn, block_index)
        self._chunk = _persistent_chunk(plan, split)
        self._init_split(fn, _cdiv(plan.length, self._chunk), self._chunk, plan)
        # The chunks reach past the row unless they tile it exactly.
        if self._chunk * self.split != plan.length and self._mask_var is None:
            self._mask_var = fn.new_var(f"mask_{block_index}", dce=True)
        self.offset_vars[block_index] = fn.new_var(
            f"rsplit_offset_{block_index}", dce=True
        )

    def offset_var(self, block_idx: int) -> str:
        assert block_idx == self.block_index
        return self.offset_vars[block_idx]

    def codegen_preamble(self, state: CodegenState) -> None:
        # The block is the chunk; the base defines it no more once it exists.
        block_size_var = self.block_size_var(self.block_index)
        assert block_size_var is not None
        if state.device_function.constexpr_arg(block_size_var):
            state.codegen.host_statements.append(
                statement_from_string(f"{block_size_var} = {self._chunk}")
            )
        super().codegen_preamble(state)

    def _codegen_index(
        self, state: CodegenState, block_size_var: str, numel: sympy.Expr
    ) -> None:
        env = CompileEnvironment.current()
        offset = self.offset_vars[self.block_index]
        state.add_statement(f"{offset} = {self.base_index_expr(block_size_var)}")
        index_var = self.index_var(self.block_index)
        arange = self._index_init_expr(
            block_size_var, env.index_type(), self.block_index
        )
        state.add_statement(f"{index_var} = {offset} + {arange}")
        if self._mask_var is not None:
            state.add_statement(
                f"{self._mask_var} = {index_var} < {self.fn.sympy_expr(numel)}"
            )

    def call_reduction_function(
        self,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> str:
        expr = super().call_reduction_function(
            input_name, reduction_type, dim, fake_input, fake_output
        )
        return self._record_partial(expr, None)


class SplitLoopedReductionStrategy(_SplitReduction, LoopedReductionStrategy):
    """A looped reduction over one chunk of the reduced dim per program:
    chunks of ``cdiv(cdiv(n, split), block) * block`` elements, a whole
    number of the loop's blocks, and ``cdiv(n, chunk)`` programs (``split``
    at most), so every program starts inside the row, only the last block of
    the dim is partial, as without the split, and the unsplit loop's mask
    covers it."""

    def __init__(
        self,
        fn: DeviceFunction,
        block_index: int,
        block_size: int,
        split: int,
        plan: ReductionSplitPlan,
    ) -> None:
        super().__init__(fn, block_index, block_size)
        step = self._loop_block_size
        self._chunk = _cdiv(_cdiv(plan.length, split), step) * step
        self._init_split(fn, _cdiv(plan.length, self._chunk), self._chunk, plan)

    def codegen_device_loop(self, state: CodegenState) -> DeviceLoopState:
        device_loop = super().codegen_device_loop(state)
        block_index = self.block_index
        block_size_var = self.block_size_var(block_index)
        assert block_size_var is not None
        length = self.plan.length
        chunk = self._chunk
        begin = self.fn.new_var(f"rsplit_begin_{block_index}", dce=True)
        device_loop.outer_prefix.insert(
            0, statement_from_string(f"{begin} = {self.base_index_expr(str(chunk))}")
        )
        device_loop.for_node.iter = cast(
            "ast.expr",
            expr_from_string(
                self.get_range_call_str(
                    state.config,
                    [block_index],
                    begin=begin,
                    # The row's end at most, without computing begin +
                    # chunk, which can pass the index dtype: every begin is
                    # inside the row.
                    end=f"{begin} + tl.minimum({chunk}, {length} - {begin})",
                    step=block_size_var,
                )
            ),
        )
        return device_loop

    def call_reduction_function(
        self,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> str:
        expr = super().call_reduction_function(
            input_name, reduction_type, dim, fake_input, fake_output
        )
        device_loop = self.fn.codegen.active_device_loops[self.block_index][-1]
        return self._record_partial(
            expr, cast("DeviceLoopState", device_loop).outer_suffix
        )


def split_reduction_strategy(fn: DeviceFunction) -> _SplitReduction | None:
    """The split reduction strategy of ``fn``, if its config splits one."""
    for strategy in fn.tile_strategy.strategies:
        if isinstance(strategy, _SplitReduction):
            return strategy
    return None


def split_launch_grid(fn: DeviceFunction, grid_expr: ast.AST) -> ast.AST:
    """``grid_expr`` with the split's axis, when ``fn`` splits a reduction."""
    strategy = split_reduction_strategy(fn)
    if strategy is None:
        return grid_expr
    assert isinstance(grid_expr, ast.Tuple) and len(grid_expr.elts) == 1, (
        "a split reduction's root loop launches a one-dimensional grid"
    )
    (programs,) = grid_expr.elts
    return expr_from_string(f"({{programs}}, {strategy.split})", programs=programs)


def finish_split_reduction(
    codegen: GenerateAST, statements: list[ast.AST]
) -> list[ast.AST]:
    """The host statements with the combination of the partials right after
    the kernel's launch, when the kernel splits a reduction."""
    strategy = split_reduction_strategy(codegen.device_function)
    if strategy is None:
        return statements
    launches = [
        i
        for i, stmt in enumerate(statements)
        if getattr(stmt, "_is_kernel_call", False)
    ]
    assert len(launches) == 1 and strategy.workspace is not None, (
        "a split reduction's kernel is launched once and stores its partials"
    )
    (launch,) = launches
    return [
        *statements[: launch + 1],
        *strategy.finish_statements(),
        *statements[launch + 1 :],
    ]
