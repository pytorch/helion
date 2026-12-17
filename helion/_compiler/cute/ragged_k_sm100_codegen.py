"""Code generation for the SM100 persistent CLC / K-gather ragged-K grouped GEMM.

Replaces the single device grid loop of a proved per-group row contraction
(``ragged_k_gemm.prove_ragged_k_gemm``) with one launch of the whole-root
``ragged_k_sm100`` wrapper plan (``_ragged_k_sm100_runtime.Sm100RaggedKGemm``).
All host statements around the grid loop (including fresh ``torch.empty``
output allocations, shape derivations, assertions, and return statements) are
preserved verbatim.
"""

from __future__ import annotations

import ast
import hashlib
import math
import symtable
from typing import TYPE_CHECKING

from ... import exc
from ...runtime.cute.source_dependencies import wrapper_source_dependencies
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from .compile_options import compile_options_keyword
from .compile_options import config_compile_options
from .materialized_fission_codegen import _empty_graph
from .materialized_fission_codegen import prepend_missing_imports
from .memory_ops import tensor_has_specialized_tma_alignment
from .ragged_k_gemm import RaggedKGemmProof
from .ragged_k_gemm import prove_ragged_k_gemm
from .ragged_k_gemm import ragged_k_sm100_facts
from .ragged_k_gemm import sm100_fetch_window_refusal
from .ragged_k_gemm_config import RAGGED_K_SM100_MODE_KEY
from .ragged_k_gemm_config import RAGGED_K_SM100_RASTER_M_KEY
from .ragged_k_gemm_config import RAGGED_K_SM100_SCHEDULER_KEY
from .ragged_k_gemm_config import RAGGED_K_SM100_SWIZZLE_KEY
from .ragged_k_gemm_config import RAGGED_K_SM100_TILE_KEY
from .ragged_k_gemm_config import RAGGED_K_SM100_TILE_SHAPES
from .state import cute_env_state

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..host_function import HostFunction


def _clamp_clc_geometry(
    *,
    groups: int,
    m: int,
    n: int,
    tile_m: int,
    tile_n: int,
    use_clc: bool,
    swizzle_size: int,
    raster_along_m: bool,
) -> tuple[bool, int, bool]:
    """Ensure the CLC grid respects CUDA's 65535 limit on grid.y / grid.z and
    keeps swizzle_size dividing the outer tile dimension when CLC is active."""
    if not use_clc:
        return False, 1, True
    m_clusters = math.ceil(m / tile_m)
    n_tiles = math.ceil(n / tile_n)
    total_clusters = m_clusters * n_tiles * groups
    outer = n_tiles if raster_along_m else m_clusters
    clamped_swizzle = max(
        s for s in (1, 2, 4, 8) if s <= swizzle_size and outer % s == 0
    )
    if (clamped_swizzle > 1 or not raster_along_m) and total_clusters > 65535:
        if n_tiles <= 65535 and groups <= 65535:
            return True, 1, True
        return False, 1, True
    if n_tiles > 65535 or groups > 65535:
        return False, 1, True
    return True, clamped_swizzle, raster_along_m


def _stub_kernel_source(
    kernel_name: str, a_mode: str, wrapper_plans: tuple[dict[str, object], ...]
) -> str:
    params = (
        "mat_a, mat_b, out, offsets"
        if a_mode == "tma"
        else "mat_a, idx, mat_b, out, offsets"
    )
    return "\n".join(
        (
            "from __future__ import annotations",
            "",
            "import cutlass.cute as cute",
            "",
            "",
            "@cute.kernel",
            f"def {kernel_name}({params}):",
            "    pass",
            "",
            "",
            f"{kernel_name}._helion_cute_wrapper_plans = {wrapper_plans!r}",
            "",
        )
    )


def generate_ragged_k_sm100(
    func: HostFunction, config: Config, emit_repro_caller: bool
) -> ast.Module:
    from ..generate_ast import GenerateAST
    from ..generate_ast import emit_main_def

    env = CompileEnvironment.current()
    with func:
        proved = prove_ragged_k_gemm(env, func.device_ir)
    if not isinstance(proved, RaggedKGemmProof):
        raise exc.BackendUnsupported(
            "cute", "SM100 ragged-K grouped GEMM requires a proved row contraction"
        )
    proof = proved
    window_refusal = sm100_fetch_window_refusal(proof)
    if window_refusal is not None:
        raise exc.BackendUnsupported("cute", window_refusal)
    facts = ragged_k_sm100_facts(proof)
    if facts is None:
        raise exc.BackendUnsupported(
            "cute",
            "SM100 ragged-K grouped GEMM requires 16-byte aligned bf16/fp16 operands",
        )
    a_mode = config.get(RAGGED_K_SM100_MODE_KEY, "off")
    if type(a_mode) is not str or a_mode == "off" or a_mode not in facts.modes:
        raise exc.BackendUnsupported(
            "cute", f"invalid SM100 ragged-K mode {a_mode!r} for this kernel"
        )
    tile_name = config.get(RAGGED_K_SM100_TILE_KEY, "256x256")
    if type(tile_name) is not str or tile_name not in RAGGED_K_SM100_TILE_SHAPES:
        raise exc.BackendUnsupported(
            "cute", f"invalid SM100 ragged-K tile {tile_name!r}"
        )
    tile_m, tile_n = RAGGED_K_SM100_TILE_SHAPES[tile_name]
    scheduler = config.get(RAGGED_K_SM100_SCHEDULER_KEY, "clc")
    swizzle_req = config.get(RAGGED_K_SM100_SWIZZLE_KEY, 1)
    raster_req = config.get(RAGGED_K_SM100_RASTER_M_KEY, True)
    assert type(swizzle_req) is int and type(raster_req) is bool

    aligned_tensors = [proof.lhs, proof.rhs]
    if not proof.output_is_allocated:
        aligned_tensors.append(proof.output)
    if not all(
        tensor_has_specialized_tma_alignment(env, tensor) for tensor in aligned_tensors
    ):
        raise exc.BackendUnsupported(
            "cute",
            "SM100 ragged-K grouped GEMM operands lack 16-byte TensorMap alignment proof",
        )

    use_clc, swizzle_size, raster_along_m = _clamp_clc_geometry(
        groups=proof.groups,
        m=proof.m,
        n=proof.n,
        tile_m=tile_m,
        tile_n=tile_n,
        use_clc=(scheduler == "clc"),
        swizzle_size=swizzle_req,
        raster_along_m=raster_req,
    )
    use_pdl = use_clc or bool(config.get("cute_pdl", False))
    num_sm = env.config_spec.num_sm

    shell = GenerateAST(
        func,
        config,
        codegen_graphs=[_empty_graph(info.graph_id) for info in func.device_ir.graphs],
    )
    launch_marker = ast.Pass()
    roots = 0
    with shell.device_function:
        for statement in func.body:
            if (
                isinstance(statement, ExtendedAST)
                and statement._loop_type is LoopType.GRID
            ):
                shell.add_statement(launch_marker)
                roots += 1
            else:
                shell.add_statement(shell.visit(statement))
    host = func.codegen_function_def(shell.host_statements)
    if roots != 1:
        raise exc.BackendUnsupported(
            "cute", "SM100 ragged-K grouped GEMM requires one ordered host launch"
        )

    plan: dict[str, object] = {
        "kind": "ragged_k_sm100",
        "dtype_name": facts.dtype_name,
        "groups": proof.groups,
        "m": proof.m,
        "n": proof.n,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "a_mode": a_mode,
        "use_clc": use_clc,
        "use_pdl": use_pdl,
        "swizzle_size": swizzle_size,
        "raster_along_m": raster_along_m,
        "offsets_has_zero": proof.offsets_has_zero,
        "num_sm": num_sm,
        "rk_a_idx": 0,
    }
    if a_mode == "tma":
        plan["rk_b_idx"] = 1
        plan["rk_out_idx"] = 2
        plan["rk_offsets_idx"] = 3
        launch_args = (
            f"{proof.lhs_expression}, {proof.rhs_expression}, "
            f"{proof.output_expression}, {proof.offsets_expression}"
        )
        alias_names = [
            proof.lhs_expression,
            proof.rhs_expression,
            proof.output_expression,
            proof.offsets_expression,
        ]
        alias_indices = [0, 1, 2, 3]
        alias_stored = [False, False, True, False]
    else:
        assert proof.gather_indices_expression is not None
        plan["rk_idx_idx"] = 1
        plan["rk_b_idx"] = 2
        plan["rk_out_idx"] = 3
        plan["rk_offsets_idx"] = 4
        launch_args = (
            f"{proof.lhs_expression}, {proof.gather_indices_expression}, "
            f"{proof.rhs_expression}, {proof.output_expression}, "
            f"{proof.offsets_expression}"
        )
        alias_names = [
            proof.lhs_expression,
            proof.gather_indices_expression,
            proof.rhs_expression,
            proof.output_expression,
            proof.offsets_expression,
        ]
        alias_indices = [0, 1, 2, 3, 4]
        alias_stored = [False, False, False, True, False]

    wrapper_plans_list: list[dict[str, object]] = [plan]
    if not proof.output_is_allocated:
        wrapper_plans_list.append(
            {
                "kind": "helion_mma_dag_alias",
                "family": "SM100 ragged-K grouped GEMM",
                "tensor_idx": alias_indices,
                "tensor_names": alias_names,
                "stored": alias_stored,
            }
        )
    wrapper_plans = tuple(wrapper_plans_list)

    tables = [
        symtable.symtable(ast.unparse(host), "<helion ragged-K sm100 host>", "exec")
    ]
    used: set[str] = set()
    while tables:
        table = tables.pop()
        used.update(table.get_identifiers())
        tables.extend(table.get_children())
    module_name = "_helion_ragged_k_sm100_mod"
    while module_name in used:
        module_name += "_"
    kernel_name = f"_helion_{func.name}"
    source = _stub_kernel_source(kernel_name, a_mode, wrapper_plans)
    kernel = f"{module_name}.{kernel_name}"
    options = compile_options_keyword(config_compile_options(config))
    index = host.body.index(launch_marker)
    host.body[index : index + 1] = ast.parse(
        f"_launcher({kernel}, (1, 1, 1), {launch_args}, block=(1, 1, 1){options})\n"
    ).body

    dependencies = wrapper_source_dependencies(("ragged_k_sm100",))
    source_hash = (
        hashlib.sha256(repr((source, wrapper_plans, dependencies)).encode()).hexdigest()
        if dependencies is not None
        else None
    )
    result = ast.Module(
        body=[
            *func.codegen_imports(),
            statement_from_string("from torch._inductor.codecache import PyCodeCache"),
            statement_from_string(f"{module_name} = PyCodeCache.load({source!r})"),
            statement_from_string(
                f"{kernel}._helion_cute_source_hash = {source_hash!r}"
            ),
            host,
            statement_from_string(f"{func.name}._helion_cute_kernels = ({kernel},)"),
            *(
                [func.codegen_call_function(), emit_main_def()]
                if emit_repro_caller
                else []
            ),
        ],
        type_ignores=[],
    )
    prepend_missing_imports(result)
    cute_env_state(env).resolved_wrapper_plans = wrapper_plans_list
    return result
