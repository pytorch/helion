from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch

from ....._utils import next_power_of_2
from .....exc import InvalidConfig
from .....language._tracing_ops import _mask_to
from .....language.memory_ops import load as language_load
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import _symint_sympy_expr
from ....inductor_lowering import ReductionLowering
from ....loop_dependency_checker import memory_write_target
from ....loop_nesting import tile_loop_paths
from ...thread_budget import MAX_THREADS_PER_BLOCK
from .cute import _device_num_sm
from .cute import _load_operands
from .cute import _seq_config_list

if TYPE_CHECKING:
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


_CASTS = (
    torch.ops.aten._to_copy.default,
    torch.ops.prims.convert_element_type.default,
)


def _rescales(store: torch.fx.Node, matrices: set[torch.fx.Node]) -> bool:
    """Whether a store writes values computed from a sum and from the elements
    of ``matrices``, as a norm of the rows of w does."""
    pending, seen = [store], set()
    summed = elements = False
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if isinstance(node.meta.get("lowering"), ReductionLowering):
            summed = True
        elif node in matrices:
            elements = True
        else:
            pending.extend(node.all_input_nodes)
    return summed and elements


def _sums_products(
    device_ir: DeviceIR, vectors: set[torch.fx.Node], matrices: set[torch.fx.Node]
) -> bool:
    """Whether every reduction of the kernel is a sum of products of a value
    of x and one of w. The reads of these do not set the time::

        torch.sum(x[:] + w[tile_n, :], -1)  # 2 outputs: 1.9 to 3.5 us
        torch.logsumexp(w[tile_n, :] + b[:], -1)
    """

    def reads(node: torch.fx.Node) -> set[torch.fx.Node]:
        pending, seen = [node], set()
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(node.all_input_nodes)
        return seen

    sums = False
    for info in device_ir.graphs:
        if info.graph_id not in device_ir.root_ids:
            # The rolled form of a reduction repeats its statements.
            continue
        for node in info.graph.nodes:
            if not isinstance(node.meta.get("lowering"), ReductionLowering):
                continue
            term = node.args[0]
            while (
                isinstance(term, torch.fx.Node)
                and term.op == "call_function"
                and (term.target is _mask_to or term.target in _CASTS)
            ):
                term = term.args[0]
            if not (
                node.target is torch.ops.aten.sum.dim_IntList
                and isinstance(term, torch.fx.Node)
                and term.target is torch.ops.aten.mul.Tensor
            ):
                return False
            a, b = (
                reads(factor) if isinstance(factor, torch.fx.Node) else set()
                for factor in term.args[:2]
            )
            if a & matrices:
                a, b = b, a
            if a & matrices or not (a & vectors and b & matrices):
                return False
            sums = True
    return sums


class CuteVectorProductHeuristic(AutotunerHeuristic):
    """Default and seeds of x @ w for one row x[K], written as a sum over K.

        for tile_x in hl.tile(1200):
            tmp0 = in0[:].to(torch.float32)
            tmp1 = in1[:, tile_x].to(torch.float32)
            out0[tile_x] = torch.sum(tmp0[:, None] * tmp1, 0)

    The time is that of reading w. All SMs read at the same time, and each
    keeps many loads in flight:

    - w stored [K, N], as above: a CTA for each SM, of 8 to 32 columns, or 64
      where those take more than two waves. A thread reads packets of four
      columns, or eight (``cute_vloop_sink``).
    - w stored [N, K]: two rows for each CTA, read in packets along K.

    A chunk of K has up to eight rows for each thread. The last one may leave an
    eighth of its rows empty: 1152 rows are five chunks of 256, not two of 1024
    (3.7 us instead of 5.1 on GB300, for 4608 columns).

    GB300, bf16 w[K, N], us: the best of 130 configs, this default, and the
    default without this heuristic.

        N x K           best    default    without
        512 x 2048       2.8        2.9        7.0
        2048 x 2048      3.4        3.5       22.1
        4096 x 1024      3.0        3.2       35.0
        1200 x 7312      6.1        6.4       32.4
        14336 x 4096    18.8       19.7      225.6
    """

    name = "cute_vector_product"
    backend = "cute"
    priority = 117
    promote_seed_to_default = True
    # The width of a tile is the outputs over the SM count.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    PACKETS = (4, 8)
    LANES = 8
    MIN_CHUNK = 256
    # A warp reads a packet of four from every shorter row of w[N, K]. Two rows
    # for each CTA are too many CTAs then: 17.8 us for 65536 x 32, and 5.5 with
    # the default without this heuristic.
    MIN_ROW = 128

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, int, bool] | None:
        """The block of the outputs, that of K, the number of outputs and
        whether the rows of w lie along the outputs. None for a kernel that
        sums other terms than products, that scales the rows of w by its
        sums, as a norm does, or that reads w again for other rows of x.

        The kernels of a training step may store matrices beside the sums: w
        in another dtype, or the gradient of the weight before it:

            out1[tile_x, :] = w[tile_x, :].to(torch.bfloat16)
            out1[:, tile_x] = sums * x[:].reshape([rdim, 1])
        """
        spec = env.config_spec
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if (
            spec.matmul_facts
            or len(spec.reduction_loops) != 1
            or len(device_ir.root_ids) != 1
            or len(paths) != 1
            or len(paths[0]) != 1
        ):
            return None
        grid = paths[0][0]
        k_block = cast("ReductionLoopSpec", spec.reduction_loops[0]).block_id
        sizes = [env.block_sizes[block] for block in (*grid, k_block)]
        if not all(
            isinstance(size.size, (int, torch.SymInt))
            and isinstance(size.numel, (int, sympy.Integer))
            for size in sizes
        ):
            return None
        tiles = [_symint_sympy_expr(env.block_sizes[block].var) for block in grid]
        k = env.block_sizes[k_block].numel
        along = None
        vectors: set[torch.fx.Node] = set()
        matrices: set[torch.fx.Node] = set()
        rows: list[torch.fx.Node] = []
        for info in device_ir.graphs:
            for node in info.graph.nodes:
                if node.op != "call_function":
                    continue
                if memory_write_target(node) is not None:
                    if not isinstance(node.args[1], (list, tuple)):
                        return None
                    if any(isinstance(index, slice) for index in node.args[1]):
                        rows.append(node)
                    continue
                if node.target is not language_load:
                    continue
                tensor, subscript = _load_operands(node)
                if tensor is None or not isinstance(subscript, (list, tuple)):
                    return None
                values = [
                    index.meta.get("val") if isinstance(index, torch.fx.Node) else index
                    for index in subscript
                ]
                if len(values) != tensor.ndim or slice(None) not in values:
                    continue
                k_dim = values.index(slice(None))
                # Comparing a symbolic size would specialize the kernel on it.
                if not (
                    all(isinstance(n, int) for n in (*tensor.shape, *tensor.stride()))
                    and tensor.shape[k_dim] == k
                    and tensor.dtype.is_floating_point
                ):
                    return None
                dims = {
                    _symint_sympy_expr(value): dim
                    for dim, value in enumerate(values)
                    if isinstance(value, torch.SymInt)
                }
                if tiles[-1] not in dims:
                    vectors.add(node)
                    continue
                matrices.add(node)
                if dims.keys() != set(tiles):
                    return None
                if tensor.stride(k_dim) == 1:
                    along = along or False
                elif tensor.stride(dims[tiles[-1]]) == 1:
                    along = True
                else:
                    return None
        if (
            along is None
            or not (along or int(k) >= cls.MIN_ROW)
            or not _sums_products(device_ir, vectors, matrices)
            or any(_rescales(store, matrices) for store in rows)
        ):
            return None
        outputs = math.prod(int(size.numel) for size in sizes[:-1])
        return grid[-1], k_block, outputs, along

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, which the default depends on."""
        if (
            env.settings.disable_autotuner_heuristics
            or cls._match(env, device_ir) is None
        ):
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        match = cls._match(env, device_ir)
        num_sm = _device_num_sm(env)
        if match is None or not num_sm:
            return []
        tile_block, k_block, outputs, along = match
        if along and not spec.supports_config_key("cute_vloop_sink"):
            return []
        k = int(env.block_sizes[k_block].numel)
        whole = next_power_of_2(k)
        width = next_power_of_2(int(env.block_sizes[tile_block].numel))
        if along:
            share = max(8, next_power_of_2(-(-outputs // num_sm)))
            width = min(width, share, 32 if outputs <= 2 * 32 * num_sm else 64)
        else:
            width = min(width, 2)
        seeds = []
        for packet in cls.PACKETS:
            tile_packet, k_packet = (min(packet, width), 4) if along else (1, packet)
            tile_threads = width // tile_packet
            k_threads = min(
                max(32, whole // cls.LANES),
                512 if along else 128,
                MAX_THREADS_PER_BLOCK // tile_threads,
            )
            chunk = min(whole, k_threads * cls.LANES)
            while chunk > cls.MIN_CHUNK and -(-k // chunk) * chunk > k + k // 8:
                chunk //= 2
            k_threads = min(k_threads, chunk)
            k_packet = min(k_packet, chunk // k_threads)
            others = {
                item.block_id: 1
                for item in spec.block_sizes
                if item.block_id != tile_block
            }
            config: dict[str, Any] = {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {**others, tile_block: width}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {**others, tile_block: tile_threads, k_block: k_threads},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    {**others, tile_block: tile_packet, k_block: k_packet},
                ),
                "reduction_loops": [chunk],
            }
            if along:
                config["cute_vloop_sink"] = True
                config["cute_lane_unroll"] = cls.LANES
            # hl.tile([32, 7], block_size=[None, 8]) fixes the last tile, and
            # its threads. A default that does not normalize fails the bind.
            with contextlib.suppress(InvalidConfig):
                spec.normalize(dict(config), _fix_invalid=False)
                seeds.append(Config.from_dict(config))
        return dedupe_configs(seeds)
