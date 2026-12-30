from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import replace
from itertools import count
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion._compiler.ast_extension import ExtendedAST
from helion._compiler.cute.autotune.heuristics.cute_epilogue_fanout import (
    _fits_one_wave,
)
from helion._compiler.cute.device_state import CuteDeviceFunctionState
from helion._compiler.cute.epilogue_fanout import FANOUT_CONFIG_KEY
from helion._compiler.cute.epilogue_fanout import PairedFanoutPlan
from helion._compiler.cute.epilogue_fanout import _fresh_returned_tensors
from helion._compiler.cute.epilogue_fanout import combine_stores
from helion._compiler.cute.epilogue_fanout import prove_paired_fanout
from helion._compiler.cute.epilogue_fanout import render_chain
from helion._compiler.cute.epilogue_fanout import render_shared_suffix
from helion._compiler.cute.epilogue_fanout import schedule_supported
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from helion._compiler.type_info import LiteralType
from helion._testing import import_example
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_epilogue_fanout import fanout_store_records as _store_records
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
import helion.runtime.cute.launcher as launcher

pytestmark = pytest.mark.cpu_only

squeeze_and_excitation_net_fwd = import_example(
    "squeeze_and_excitation_net"
).squeeze_and_excitation_net_fwd

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from typing import Any

    from torch.fx.node import Argument

    from helion._compiler.cute.cute_epilogue import _AuxiliaryTensorLoadExpr
    from helion._compiler.host_function import HostFunction
    from helion.runtime.kernel import BoundKernel


def paired(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    gate_out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    product_out = torch.empty_like(gate_out)
    for row, column in hl.tile((rows, columns)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator).to(left.dtype)
        gate_out[row, column] = gate
        product_out[row, column] = residual[row, column] * gate
    return gate_out, product_out


def rounded_sigmoid(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    gate_out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    product_out = torch.empty_like(gate_out)
    for row, column in hl.tile((rows, columns)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator.to(left.dtype))
        gate_out[row, column] = gate
        product_out[row, column] = residual[row, column] * gate
    return gate_out, product_out


def renamed_relu(
    a: torch.Tensor, b: torch.Tensor, extra: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    height, inner = a.shape
    width = b.size(1)
    first = torch.empty((height, width), dtype=a.dtype, device=a.device)
    second = torch.empty_like(first)
    for i, j in hl.tile((height, width)):
        value = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(inner):
            value = torch.addmm(value, a[i, r], b[r, j])
        intermediate = torch.relu(value + 0.25).to(a.dtype)
        first[i, j] = intermediate
        second[i, j] = intermediate + extra[i, j]
    return first, second


def duplicate(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    first = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    second = torch.empty_like(first)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        gate = torch.sigmoid(accumulator)
        first[i, j] = gate
        second[i, j] = gate
    return first, second


def unrounded(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    first = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    second = torch.empty_like(first)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        gate = torch.sigmoid(accumulator)
        first[i, j] = gate
        second[i, j] = residual[i, j] * gate
    return first, second


def bias_gelu_aux_rounded(
    left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    aux = torch.empty_like(out)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        pre = accumulator.to(left.dtype) + bias[j]
        aux[i, j] = pre
        out[i, j] = torch.nn.functional.gelu(pre.float()).to(left.dtype)
    return out, aux


def bias_gelu_aux(
    left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    aux = torch.empty_like(out)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        pre = accumulator * 1.25
        pre = pre + bias[j]
        aux[i, j] = pre.to(left.dtype)
        out[i, j] = torch.nn.functional.gelu(pre).to(left.dtype)
    return out, aux


def bias_gelu_aux_single(
    left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # One-step prefix ``acc + bias[j]``: a 16-bit row the FP32 root promotes.
    rows, reduction = left.shape
    columns = right.size(1)
    out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    aux = torch.empty_like(out)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        pre = accumulator + bias[j]
        aux[i, j] = pre.to(left.dtype)
        out[i, j] = torch.nn.functional.gelu(pre).to(left.dtype)
    return out, aux


def bias_gelu_aux_single_cast(
    left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Inductor's spelling of ``bias_gelu_aux_single``: the row is converted to
    # FP32 explicitly, which the FP32 root reads unrounded like the bare load.
    rows, reduction = left.shape
    columns = right.size(1)
    out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    aux = torch.empty_like(out)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        pre = bias[j].to(torch.float32) + accumulator
        aux[i, j] = pre.to(left.dtype)
        out[i, j] = torch.nn.functional.gelu(pre).to(left.dtype)
    return out, aux


def gelu_aux_scaled(
    left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor, out_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # A rank-0 device scalar in the second chain only.
    rows, reduction = left.shape
    columns = right.size(1)
    out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    aux = torch.empty_like(out)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        pre = accumulator * 1.25
        pre = pre + bias[j]
        aux[i, j] = pre.to(left.dtype)
        out[i, j] = (torch.nn.functional.gelu(pre) * out_scale[()]).to(left.dtype)
    return out, aux


def aliased_outputs(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    first = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    second = first
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        gate = torch.sigmoid(accumulator).to(left.dtype)
        first[i, j] = gate
        second[i, j] = residual[i, j] * gate
    return first, second


def output_reload(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    first = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    second = torch.empty_like(first)
    for i, j in hl.tile((rows, columns)):
        accumulator = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[i, k], right[k, j])
        first[i, j] = torch.sigmoid(accumulator)
        second[i, j] = residual[i, j] * first[i, j]
    return first, second


_mutate_output_storage = False


def _opaque_metadata(first: torch.Tensor, second: torch.Tensor) -> int:
    if _mutate_output_storage:
        # Installed Torch stubs omit the supported Tensor overload of set_.
        first.set_(cast("Any", second))
    return 0


def opaque_scalar(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    gate_out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    product_out = torch.empty_like(gate_out)
    token = _opaque_metadata(gate_out, product_out)
    for row, column in hl.tile((rows, columns + token)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator).to(left.dtype)
        gate_out[row, column] = gate
        product_out[row, column] = residual[row, column] * gate
    return gate_out, product_out


class _MetadataProvider(ModuleType):
    reads = 0

    @property
    def zero(self) -> int:
        self.reads += 1
        return 0

    @property
    def empty(self) -> Callable[..., torch.Tensor]:
        self.reads += 1
        return torch.empty


# Modules use the ordinary frontend's actual attribute lookup. A subclass can
# expose effectful descriptors even when the sampled result is an integer.
_metadata_provider = _MetadataProvider("_epilogue_metadata")


def opaque_property(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1) + _metadata_provider.zero
    gate_out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    product_out = torch.empty_like(gate_out)
    for row, column in hl.tile((rows, columns)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator).to(left.dtype)
        gate_out[row, column] = gate
        product_out[row, column] = residual[row, column] * gate
    return gate_out, product_out


def opaque_factory(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, reduction = left.shape
    columns = right.size(1)
    gate_out = _metadata_provider.empty(
        (rows, columns), dtype=left.dtype, device=left.device
    )
    product_out = torch.empty_like(gate_out)
    for row, column in hl.tile((rows, columns)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator).to(left.dtype)
        gate_out[row, column] = gate
        product_out[row, column] = residual[row, column] * gate
    return gate_out, product_out


def known_metadata(
    left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = (left.shape[0] + 1) - 1
    reduction = left.size(1)
    columns = right.size(1)
    gate_out = torch.empty((rows, columns), dtype=torch.float32, device=left.device)
    product_out = torch.empty_like(gate_out)
    for row, column in hl.tile((rows, columns)):
        accumulator = hl.zeros([row, column], dtype=torch.float32)
        for k in hl.tile(reduction):
            accumulator = torch.addmm(accumulator, left[row, k], right[k, column])
        gate = torch.sigmoid(accumulator)
        gate_out[row, column] = gate
        product_out[row, column] = gate
    return gate_out, product_out


@pytest.fixture(autouse=True)
def cuda_trace() -> Generator[None, None, None]:
    with cuda_metadata_trace():
        yield


def bind(
    fn: Callable[..., object] = paired,
    *,
    dtype: torch.dtype = torch.float16,
    rows: int = 256,
    columns: int = 128,
    k: int = 64,
    **settings: Any,
) -> BoundKernel[Any]:
    args = (
        torch.empty((rows, k), dtype=dtype),
        torch.empty((k, columns), dtype=dtype),
        torch.empty(
            (columns,) if fn is bias_gelu_aux else (rows, columns), dtype=dtype
        ),
    )
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="full", **settings
    )
    return kernel._bind_isolated(args)


def config(bound: BoundKernel[Any], mode: str = "shared") -> helion.Config:
    requested = helion.Config(
        block_sizes=[128, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=4,
        tcgen05_num_epi_warps=4,
    )
    requested.config[FANOUT_CONFIG_KEY] = mode
    return bound.config_spec.normalized_config(requested)


def plan_for(bound: BoundKernel[Any]) -> PairedFanoutPlan:
    (plan,) = bound.config_spec._cute_tcgen05_config.epilogue_fanout_plans
    return plan


@pytest.mark.parametrize(
    "fn", (paired, rounded_sigmoid, renamed_relu, duplicate, unrounded, bias_gelu_aux)
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_typed_public_fanout_and_default_source(
    fn: Callable[..., object], dtype: torch.dtype
) -> None:
    bound = bind(fn, dtype=dtype)
    plan = plan_for(bound)
    assert plan.output_dtype is dtype
    off, shared = config(bound, "off"), config(bound)
    assert FANOUT_CONFIG_KEY not in off.config
    assert bound.to_code(off) != bound.to_code(shared)
    off.config[FANOUT_CONFIG_KEY] = "off"
    assert bound.to_code(off) == bound.to_code(config(bound, "off"))
    assert plan.rounded_suffix is (fn is not duplicate)
    # ``unrounded`` / ``bias_gelu_aux``: the second chain continues from the
    # shared prefix's FP32 value (sigmoid(acc); acc * 1.25 + bias), the value
    # the first store rounds, as the FX graph does.
    assert plan.unrounded_prefix is (fn in (unrounded, bias_gelu_aux))


def test_bias_gelu_aux_shares_one_tmem_read_and_the_fp32_prefix() -> None:
    # The cuBLASLt GELU_AUX pattern: ``aux = pre.to(dt); out = gelu(pre)`` with a
    # row-vector bias in the shared prefix. One subtile loop reads TMEM once,
    # the gelu consumes the FP32 prefix local (not the rounded aux value), and
    # both TMA stores issue from the same traversal.
    bound = bind(bias_gelu_aux)
    plan = plan_for(bound)
    assert plan.prefix_steps == 2 and plan.rounded_suffix and plan.unrounded_prefix
    assert plan.chains[0].auxiliary_tensor_loads[0].broadcast_axis == 1
    code = bound.to_code(config(bound))
    body = code[code.index("@cute.kernel") : code.index("_helion_cute_wrapper_plans")]
    assert body.count("for _tcgen05_subtile in") == 1
    assert body.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
    assert body.count("cute.copy(tcgen05_tma_store_atom") == 2
    lines = [line.strip() for line in body.splitlines()]
    (gelu,) = [line for line in lines if "_cute_gelu_erf_exact_f32x2(" in line]
    prefix = gelu[gelu.index("(") + 1 : -1]
    assert prefix.startswith("tcgen05_chain_step")
    # the prefix local is the FP32 value the first output rounds
    assert any(
        line.startswith("tcgen05_acc_vec = ")
        and line.endswith(f"{prefix}.to(cutlass.Float16)")
        for line in lines
    )
    plain = bound.to_code(config(bound, "off"))
    plain_body = plain[
        plain.index("@cute.kernel") : plain.index("_helion_cute_wrapper_plans")
    ]
    assert plain_body.count("for _tcgen05_subtile in") == 2
    assert plain_body.count("cute.copy(tcgen05_tiled_copy_t2r") == 2


def _bind_args(fn: Callable[..., object], *args: torch.Tensor) -> BoundKernel[Any]:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="full"
    )
    return kernel._bind_isolated(args)


def _pre_wait_shared(bn: int) -> helion.Config:
    requested = helion.Config(
        block_sizes=[128, bn, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=4,
        tcgen05_num_epi_warps=4,
        tcgen05_aux_load_placement="pre_acc_wait",
    )
    requested.config[FANOUT_CONFIG_KEY] = "shared"
    return requested


@pytest.mark.parametrize(
    ("fn", "bias_dtype", "bn", "staged"),
    (
        # 16-bit row consumed by the FP32 root alone: the promoted shared stage.
        (bias_gelu_aux_single, torch.float16, 128, True),
        (bias_gelu_aux_single, torch.float16, 64, True),
        # Inductor's explicit FP32 conversion of that row promotes the same way.
        (bias_gelu_aux_single_cast, torch.float16, 128, True),
        # 32-bit row on bn=128: the warp-private stage; bn=64 does not split
        # into whole 32-lane copies of four, so it stays a per-subtile read.
        (bias_gelu_aux, torch.float32, 128, True),
        (bias_gelu_aux, torch.float32, 64, False),
        # 16-bit row behind a scaling step: still read as FP32, so it stages.
        (bias_gelu_aux, torch.float16, 128, True),
        # 16-bit row in a rounded 16-bit op: stays a per-subtile read, no stage.
        (bias_gelu_aux_rounded, torch.float16, 128, False),
    ),
)
def test_pre_wait_shared_fanout_decides_smem_staged_rowvec_leaves_at_normalization(
    fn: Callable[..., object], bias_dtype: torch.dtype, bn: int, staged: bool
) -> None:
    # The splice declines SMEM-staged row-vector leaves under fan-out (a
    # per-store stage and barrier do not compose); the config gate mirrors
    # the staging decision so such a config is invalid (repaired to no
    # fan-out) instead of normalizing and failing at codegen.
    bound = _bind_args(
        fn,
        torch.empty((256, 64), dtype=torch.float16),
        torch.empty((64, 128), dtype=torch.float16),
        torch.empty((128,), dtype=bias_dtype),
    )
    spec = bound.config_spec
    assert spec._cute_tcgen05_config.epilogue_fanout_plans
    requested = _pre_wait_shared(bn)
    if staged:
        with pytest.raises(InvalidConfig, match=FANOUT_CONFIG_KEY):
            spec.normalized_config(requested)
        repaired = dict(requested.config)
        spec.normalize(repaired, _fix_invalid=True)
        assert FANOUT_CONFIG_KEY not in repaired
        assert repaired["tcgen05_aux_load_placement"] == "pre_acc_wait"
        # The single-output traversal stages the row.
        source = bound.to_code(helion.Config(**repaired))
        assert "tcgen05_aux_rowvec_tiled_copy" in source
    else:
        normalized = spec.normalized_config(requested)
        assert normalized.config[FANOUT_CONFIG_KEY] == "shared"
        source = bound.to_code(normalized)
        assert "tcgen05_aux_rowvec_tiled_copy" not in source
        assert source.count("cute.copy(tcgen05_tma_store_atom") == 2
    # Without ``pre_acc_wait`` the same kernels share the traversal.
    requested.config.pop("tcgen05_aux_load_placement")
    assert spec.normalized_config(requested).config[FANOUT_CONFIG_KEY] == "shared"


def test_shared_fanout_second_chain_binds_rank0_scalars_once() -> None:
    # ``out = (gelu(pre) * out_scale[()])``: the scalar belongs to the second
    # chain's suffix.  The shared traversal renders that suffix against the
    # per-tile scalar binding of the second store's setup, not an inline
    # global read inside the subtile loop.
    bound = _bind_args(
        gelu_aux_scaled,
        torch.empty((256, 64), dtype=torch.float16),
        torch.empty((64, 128), dtype=torch.float16),
        torch.empty((128,), dtype=torch.float16),
        torch.empty((), dtype=torch.float32),
    )
    code = bound.to_code(config(bound))
    body = code[code.index("@cute.kernel") : code.index("_helion_cute_wrapper_plans")]
    lines = [line.strip() for line in body.splitlines()]
    reads = [line for line in lines if "out_scale.iterator.load()" in line]
    assert len(reads) == 1 and reads[0].startswith("tcgen05_scalar"), reads
    (binding,) = reads
    local = binding.split(" = ")[0]
    (scaled,) = [
        line
        for line in lines
        if line.startswith("tcgen05_chain_step") and f" * {local}" in line
    ]
    subtile = next(
        i for i, line in enumerate(lines) if "for _tcgen05_subtile in" in line
    )
    assert lines.index(binding) < subtile < lines.index(scaled)
    assert body.count("cute.copy(tcgen05_tiled_copy_t2r") == 1


def test_c_stages_gate_charges_every_output_store_ring() -> None:
    # Two 16-bit outputs with four-stage TMA-store rings on a 128x64 tile:
    # 4 AB stages of 48 KiB plus 2 x 4 x 8 KiB of rings overflow the 227 KiB
    # SMEM, which used to surface as an NVVM failure at compile time because
    # the one-CTA C-stages gate priced a single ring. The gate now charges a
    # ring per output store and demotes the sampled c=4 to 2; the c=2 twin and
    # the narrower 64x64 tiles (whose two rings fit) keep their depths.
    kernel = helion.kernel(
        bias_gelu_aux, backend="cute", static_shapes=True, autotune_effort="full"
    )
    args = (
        torch.empty((1024, 1024), dtype=torch.float16),
        torch.empty((1024, 1024), dtype=torch.float16),
        torch.empty((1024,), dtype=torch.float16),
    )
    bound = kernel._bind_isolated(args)
    spec = bound.config_spec
    constraints = spec._cute_tcgen05_config.ab_stages_three_search_constraints
    assert constraints is not None
    assert constraints.output_dtype_bytes == 2 and constraints.output_stores == 2

    def projected(block_sizes: list[int], ab: int, c: int) -> tuple[int, int]:
        config = helion.Config(
            block_sizes=block_sizes,
            loop_orders=[[0, 1]],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=ab,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=c,
        )
        spec.normalize(config, _fix_invalid=True)
        return config.config["tcgen05_ab_stages"], config.config["tcgen05_c_stages"]

    assert projected([128, 64, 128], 4, 4) == (4, 2)
    assert projected([128, 64, 128], 4, 2) == (4, 2)
    assert projected([64, 64, 128], 4, 4) == (4, 4)
    assert projected([64, 64, 128], 6, 4) == (6, 4)


def test_a_reload_of_the_first_output_keeps_the_thread_loops() -> None:
    # The epilogue has not stored ``first`` when ``second`` loads it. Beside a
    # collective matmul no code can load it, and every tcgen05 config was
    # refused, the default among them.
    bound = bind(output_reload)
    assert not bound.config_spec.tcgen05.search_enabled
    code = bound.to_code(bound.config_spec.default_config())
    assert "cute.gemm(" not in code


def test_unproved_alias_declines() -> None:
    bound = bind(aliased_outputs)
    assert not bound.config_spec._cute_tcgen05_config.epilogue_fanout_plans
    with pytest.raises(InvalidConfig, match=FANOUT_CONFIG_KEY):
        config(bound)
    requested = helion.Config.from_dict(
        deepcopy(config(bound, "off").config) | {FANOUT_CONFIG_KEY: "shared"}
    )
    bound.config_spec.normalize(requested, _fix_invalid=True)
    assert FANOUT_CONFIG_KEY not in requested.config


@pytest.mark.parametrize("rows,columns", ((257, 128), (256, 129), (130, 65)))
def test_partial_tiles_retain_separate_fallback(rows: int, columns: int) -> None:
    bound = bind(rows=rows, columns=columns)
    assert plan_for(bound)
    with pytest.raises(InvalidConfig, match=FANOUT_CONFIG_KEY):
        config(bound)
    if rows == 130:
        # The inherited C1 implementation also declines this double-edge tile.
        with pytest.raises(BackendUnsupported, match="double-edge"):
            bound.to_code(config(bound, "off"))
    else:
        assert bound.to_code(config(bound, "off"))


@pytest.mark.parametrize("value", (None, True, False, 0, 1, "invalid"))
def test_mode_is_typed_and_normalized(value: object) -> None:
    bound = bind()
    raw = deepcopy(config(bound, "off").config)
    raw[FANOUT_CONFIG_KEY] = value
    with pytest.raises(InvalidConfig, match=FANOUT_CONFIG_KEY):
        bound.config_spec.normalize(helion.Config.from_dict(raw))


@pytest.mark.parametrize(
    "key,value",
    (
        ("tcgen05_cluster_n", 4),
        ("tcgen05_c_stages", 3),
        ("tcgen05_num_epi_warps", 2),
        ("tcgen05_aux_load_mode", "tma"),
        ("tcgen05_warp_spec_store_warps", 1),
        ("tcgen05_warp_spec_c_input_warps", 1),
        ("tcgen05_c_acquire_placement", "first_in_loop"),
        ("tcgen05_acc_wait_placement", "before_subtile_loop"),
        ("tcgen05_epilogue_layout", "split_first_t2r"),
        ("tcgen05_layout_overrides_epi_tile_n", 32),
    ),
)
def test_unproved_protocol_compositions_decline(key: str, value: object) -> None:
    assert not schedule_supported({key: value})


def original_bound() -> BoundKernel[Any]:
    args = tuple(
        torch.empty(shape, dtype=torch.float16, requires_grad=True)
        for shape in (
            (4096, 1024),
            (1024, 512),
            (512, 1024),
        )
    )
    kernel = helion.kernel(
        squeeze_and_excitation_net_fwd.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        cute_region_fission=True,
        cute_full_slice_matmul_tiling=True,
    )
    return kernel._bind_isolated(args)


def test_original_cuda_traced_two_region_binding() -> None:
    bound = original_bound()
    plan = plan_for(bound)
    assert plan.shape == (4096, 1024)
    assert plan.prefix_steps == 2 and plan.rounded_suffix
    assert bound.host_function is not None
    assert len(bound.host_function.device_ir.root_ids) == 2
    selected = helion.Config(
        block_sizes=[128] * 6,
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=4,
        tcgen05_num_epi_warps=4,
    )
    selected.config[FANOUT_CONFIG_KEY] = "shared"
    assert bound.to_code(selected)


@pytest.mark.parametrize(
    "statement",
    (
        "gate_out.set_(left)",
        "opaque(gate_out)",
        "alias = gate_out.view(-1)",
        "gate_out = left",
        "left = gate_out",
        "gate_out[0] = 1",
    ),
)
def test_typed_host_freshness_rejects_effects_and_rebinding(statement: str) -> None:
    bound = bind()
    host = bound.host_function
    assert host is not None
    root = next(i for i, stmt in enumerate(host.body) if isinstance(stmt, ast.For))
    altered = cast(
        "HostFunction",
        SimpleNamespace(
            params=host.params,
            body=[*host.body[:root], *ast.parse(statement).body, *host.body[root:]],
        ),
    )
    with bound.env, host:
        assert len(_fresh_returned_tensors(host)) == 2
        assert not _fresh_returned_tensors(altered)


@pytest.mark.parametrize("fn", (opaque_scalar, opaque_property, opaque_factory))
def test_actual_typed_opaque_metadata_declines(fn: Callable[..., object]) -> None:
    reads = _metadata_provider.reads
    bound = bind(fn)
    if fn is not opaque_scalar:
        assert _metadata_provider.reads > reads
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        assert not _fresh_returned_tensors(host)
    assert not bound.config_spec._cute_tcgen05_config.epilogue_fanout_plans
    assert not any(
        group.key == FANOUT_CONFIG_KEY
        for group in bound.config_spec.compiler_coverage_groups
    )
    with pytest.raises(InvalidConfig, match=FANOUT_CONFIG_KEY):
        config(bound)
    # The opaque scalar/properties really propagate through the installed
    # frontend; this is not an artificial untyped AST inserted after binding.
    literals = [
        node
        for statement in host.body
        for node in ast.walk(statement)
        if isinstance(node, (ast.Call, ast.Attribute))
        and isinstance(node, ExtendedAST)
        and isinstance(node._type_info, LiteralType)
        and node._type_info.value == 0
    ]
    if fn is not opaque_factory:
        assert literals


def test_opaque_scalar_fallback_preserves_actual_allocating_host_effect() -> None:
    global _mutate_output_storage
    values = (
        torch.empty((256, 64), dtype=torch.float16),
        torch.empty((64, 128), dtype=torch.float16),
        torch.empty((256, 128), dtype=torch.float16),
    )
    kernel = helion.kernel(
        opaque_scalar, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel.bind(values)
    bound.set_config(config(bound, "off"))
    host = bound._run
    assert host is not None
    defaults = host.__kwdefaults__
    assert defaults is not None
    assert defaults["_launcher"] is launcher.default_cute_launcher
    calls = []

    def hold(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    defaults["_launcher"] = hold
    try:
        before = bound(*values)
        assert before[0].untyped_storage()._cdata != before[1].untyped_storage()._cdata
        _mutate_output_storage = True
        assert kernel.bind(values) is bound
        after = bound(*values)
        assert bound._run is host
        assert after[0].untyped_storage()._cdata == after[1].untyped_storage()._cdata
        assert len(calls) == 2
    finally:
        _mutate_output_storage = False
        defaults["_launcher"] = launcher.default_cute_launcher


def test_known_metadata_constants_and_fp32_outputs_remain_supported() -> None:
    bound = bind(known_metadata)
    assert plan_for(bound).output_dtype is torch.float32
    assert bound.to_code(config(bound))


def test_carrierless_binding_keeps_old_search_registry() -> None:
    # A 256x128 output has fewer 128x128 tiles than SMs, so the tcgen05 seeds
    # include one-CTA small-grid tiles (128x{16,32,64}x64), and those carry
    # the fanout. Carrierless bindings therefore need a geometry no small
    # tile divides: odd rows, or a column count off the 16/32/64 tile widths.
    # (The register-MMA family's 8-column seeds may still tile 120 columns;
    # they never carry the fanout.)
    for bound in (bind(rows=257), bind(columns=120)):
        assert plan_for(bound)
        assert all(
            FANOUT_CONFIG_KEY not in seed.config
            and seed.config.get("cute_matmul_family") == "warp_mma"
            for seed in bound.config_spec.compiler_seed_configs
        )
        state = bound.config_spec._cute_tcgen05_config
        assert not state.epilogue_fanout_search_enabled
        assert not any(
            group.key == FANOUT_CONFIG_KEY
            for group in bound.config_spec.compiler_coverage_groups
        )
    seeded = bind()
    assert plan_for(seeded)
    assert seeded.config_spec.compiler_seed_configs
    assert seeded.config_spec._cute_tcgen05_config.epilogue_fanout_search_enabled


@pytest.mark.parametrize(
    "change", ("mask", "indices", "third_store", "wrong_graph", "dtype")
)
def test_live_typed_store_proof_negatives(change: str) -> None:
    bound = bind()
    plan = plan_for(bound)
    first, second = plan.stores
    original = second.args
    host = bound.host_function
    assert host is not None
    graphs = host.device_ir.graphs
    anchor = next(
        node
        for info in graphs
        for node in info.graph.nodes
        if node.target is torch.ops.aten.addmm.default
    )
    stores = list(plan.stores)
    target = second.args[0]
    assert isinstance(target, torch.fx.Node)
    target_value = target.meta["val"]
    try:
        if change == "mask":
            second.args = (*second.args[:3], True)
        elif change == "indices":
            second.args = (
                second.args[0],
                list(reversed(cast("list[Argument]", second.args[1]))),
                *second.args[2:],
            )
        elif change == "third_store":
            stores.append(first)
        elif change == "wrong_graph":
            foreign = torch.fx.Graph()
            stores[1] = foreign.placeholder("other")
        elif change == "dtype":
            target.meta["val"] = target_value.to(torch.float32)
        with bound.env, host:
            assert (
                prove_paired_fanout(bound.env, host, graphs, stores, {anchor}) is None
            )
    finally:
        second.args = original
        target.meta["val"] = target_value


def test_store_mode_field_survives_the_fanout_registration() -> None:
    # The fan-out carriers are normalized before the heuristic flips
    # ``epilogue_fanout_search_enabled``; a store-mode field that left the
    # search surface with that flip stranded the carriers' ``normal`` on a
    # key the flat schema no longer had (coverage transfer failed).  The field
    # stays on the surface and only the TMA store is sampled.
    bound = original_bound()
    spec = bound.config_spec
    assert spec._cute_tcgen05_config.epilogue_fanout_search_enabled
    fragment = spec._flat_fields()[TCGEN05_C_STORE_MODE_CONFIG_KEY]
    assert fragment.choices == ("normal", "direct")
    assert fragment.search_choices == ("normal",)
    (group,) = [g for g in spec.compiler_coverage_groups if g.key == FANOUT_CONFIG_KEY]
    assert all(
        witness.carrier.config[TCGEN05_C_STORE_MODE_CONFIG_KEY] == "normal"
        for witness in group.witnesses
    )
    # ``direct`` is the plain store protocol: with the fan-out epilogue on it
    # is repaired back to the TMA store (search) or rejected (explicit).
    carrier = group.witnesses[0].carrier
    carrier.config[FANOUT_CONFIG_KEY] = "shared"
    carrier.config[TCGEN05_C_STORE_MODE_CONFIG_KEY] = "direct"
    with bound.env:
        repaired = dict(carrier.config)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired[TCGEN05_C_STORE_MODE_CONFIG_KEY] == "normal"
        assert repaired[FANOUT_CONFIG_KEY] == "shared"
        with pytest.raises(InvalidConfig, match="owns the output store"):
            spec.normalize(dict(carrier.config))


def test_registered_witnesses_are_independent_and_cache_visible() -> None:
    bound = original_bound()
    spec = bound.config_spec
    (group,) = [g for g in spec.compiler_coverage_groups if g.key == FANOUT_CONFIG_KEY]
    assert len(group.witnesses) == 4
    payload = [w.carrier.config for w in group.witnesses]
    assert [row["tcgen05_c_stages"] for row in payload] == [4, 4, 2, 2]
    identities = [
        {key: value for key, value in row.items() if key != "tcgen05_c_stages"}
        for row in payload
    ]
    assert all(row == identities[0] for row in identities)
    first = group.witnesses[0].carrier
    first.block_sizes[0] = 999
    assert [w.carrier.config for w in group.witnesses] == payload
    assert all(FANOUT_CONFIG_KEY not in c.config for c in spec.compiler_seed_configs)
    assert spec.compiler_default_config is not None
    assert FANOUT_CONFIG_KEY not in spec.compiler_default_config.config
    old_fingerprint = spec.cache_fingerprint_hash()
    old_groups = spec._compiler_coverage_groups
    try:
        spec._compiler_coverage_groups = tuple(
            replace(g, version=2) if g.key == FANOUT_CONFIG_KEY else g
            for g in old_groups
        )
        assert spec.cache_fingerprint_hash() != old_fingerprint
    finally:
        spec._compiler_coverage_groups = old_groups
    with bound.env:
        gen = spec.create_config_generation()
        for witness in group.witnesses:
            requested = witness.carrier
            requested.config[FANOUT_CONFIG_KEY] = witness.value
            flat, effective = gen.strict_config_pair(requested)
            assert effective.config.get(FANOUT_CONFIG_KEY, "off") == witness.value
            assert gen.unflatten(flat) == effective
            assert gen.strict_config_pair(effective) == (flat, effective)


def _fanout_witnesses(
    bound: BoundKernel[Any],
) -> list[tuple[object, tuple[int, ...], int]]:
    (group,) = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.key == FANOUT_CONFIG_KEY
    ]
    return [
        (w.value, tuple(w.carrier.block_sizes), w.carrier.config["tcgen05_c_stages"])
        for w in group.witnesses
    ]


def _hoist_geometries(bound: BoundKernel[Any]) -> list[tuple[int, ...]]:
    groups = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.key == TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
    ]
    if not groups:
        return []
    seen: list[tuple[int, ...]] = []
    for witness in groups[0].witnesses:
        blocks = tuple(witness.carrier.block_sizes)
        if blocks not in seen:
            seen.append(blocks)
    return seen


def test_one_wave_geometry_fills_a_free_fanout_witness_slot() -> None:
    # 1024x512 has 32 standard tiles, so the small-grid seeds spread the
    # output over 64x64 (128 tiles: one wave on 148 SMs) and 128x{16,32,64}.
    # The largest tile's C-ring twins witness the fanout. With K = 64 both
    # twins fit SMEM and take the whole four-witness budget: the C ring
    # pipelines the epilogue sub-tile stores inside one tile, so the deep
    # twin is never displaced, even on a one-wave grid.
    assert _fanout_witnesses(bind(rows=1024, columns=512)) == [
        ("off", (128, 64, 64), 4),
        ("shared", (128, 64, 64), 4),
        ("off", (128, 64, 64), 2),
        ("shared", (128, 64, 64), 2),
    ]
    # With K = 512 the seeds take a 128-deep K tile and the deep twin
    # overflows SMEM: the free slot goes to the finest one-wave tile, 64x64
    # (128x32 also walks 128 tiles; the squarer tile reads fewer operand
    # rows). The second geometry's ``off`` control is the seed itself.
    bound = bind(rows=1024, columns=512, k=512)
    assert _fanout_witnesses(bound) == [
        ("off", (128, 64, 128), 2),
        ("shared", (128, 64, 128), 2),
        ("off", (64, 64, 128), 2),
        ("shared", (64, 64, 128), 2),
    ]
    (group,) = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.key == FANOUT_CONFIG_KEY
    ]
    with bound.env:
        seeds = []
        for seed in bound.config_spec.compiler_seed_configs:
            candidate = helion.Config.from_dict(deepcopy(seed.config))
            try:
                bound.config_spec.normalize(candidate)
            except InvalidConfig:
                continue
            seeds.append(candidate)
    assert group.witnesses[2].carrier in seeds
    # The hoist (and the swizzle riding it) witness both geometries, so the
    # complete small-grid recipe -- fanout, pre-wait aux, hoist -- is seeded.
    assert _hoist_geometries(bound) == [(128, 64, 128), (64, 64, 128)]
    # 2048x256: 64x64 and 128x32 both walk 128 tiles; the squarer tile wins.
    assert _fanout_witnesses(bind(rows=2048, columns=256, k=512))[2:] == [
        ("off", (64, 64, 128), 2),
        ("shared", (64, 64, 128), 2),
    ]
    # 4096x512 walks 256 tiles of 128x64 (two waves) and every smaller seed
    # tile needs more: the free slot stays empty rather than taking a
    # multi-wave tile.
    assert _fanout_witnesses(bind(rows=4096, columns=512, k=512)) == [
        ("off", (128, 64, 128), 2),
        ("shared", (128, 64, 128), 2),
    ]
    # A geometry no ordinary seed carries (4096x4096: the machine-filling
    # pairs only) keeps the synthesized 128x128 twins and nothing else.
    assert _fanout_witnesses(bind(rows=4096, columns=4096)) == [
        ("off", (128, 128, 64), 4),
        ("shared", (128, 128, 64), 4),
        ("off", (128, 128, 64), 2),
        ("shared", (128, 128, 64), 2),
    ]


def test_an_admitted_pair_seed_leaves_the_fanout_group_one_cta() -> None:
    # 4096x4096 at K = 64 is seeded with the machine-filling 256x256x64 CTA
    # pairs alone, and the pair fanout admits that seed by budget (three AB
    # stages beside two (128, 64) C rings; its four-stage twin overflows).
    # The seed-derived carriers are one-CTA tiles, so the pair does not take
    # the fanout group with its shallow twin alone: the group keeps the
    # synthesized 128x128 twins, and the hoist group keeps its one-CTA slot
    # beside the pair carrier it builds itself (256x128: the 256-wide
    # fragment is over the hoist's budget).
    bound = bind(rows=4096, columns=4096)
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    with bound.env:
        seeds = []
        for seed in spec.compiler_seed_configs:
            candidate = helion.Config.from_dict(deepcopy(seed.config))
            try:
                spec.normalize(candidate)
            except InvalidConfig:
                continue
            seeds.append(candidate)
    assert seeds and all(
        tuple(seed.block_sizes) == (256, 256, 64)
        and seed.config["tcgen05_cluster_m"] == 2
        for seed in seeds
    )
    admitted = [
        seed
        for seed in seeds
        if schedule_supported(seed.config)
        and repair.epilogue_fanout_refusal(
            state, dict(seed.config) | {FANOUT_CONFIG_KEY: "shared"}
        )
        is None
    ]
    assert admitted
    assert _fanout_witnesses(bound) == [
        ("off", (128, 128, 64), 4),
        ("shared", (128, 128, 64), 4),
        ("off", (128, 128, 64), 2),
        ("shared", (128, 128, 64), 2),
    ]
    assert _hoist_geometries(bound) == [(256, 128, 64), (128, 128, 64)]


def test_one_wave_counts_the_cluster_footprint() -> None:
    # 2048x2048 in 256x128 pair tiles is 128 tiles -- within the 148 SMs as
    # tiles, but each pair occupies two SMs. The hoist group's synthesized
    # pair carrier is the admitted ``tcgen05_cluster_m=2`` fanout geometry.
    bound = bind(rows=2048, columns=2048, k=512)
    state = bound.config_spec._cute_tcgen05_config
    (hoist,) = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.key == TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
    ]
    pair = hoist.witnesses[0].carrier
    assert tuple(pair.block_sizes) == (256, 128, 128)
    assert pair.config["tcgen05_cluster_m"] == 2
    assert not _fits_one_wave(state, pair)
    single = helion.Config.from_dict(deepcopy(pair.config) | {"tcgen05_cluster_m": 1})
    assert _fits_one_wave(state, single)
    # Half the rows: 64 pairs on 128 SMs fit one wave.
    bound = bind(rows=1024, columns=2048, k=512)
    (hoist,) = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.key == TCGEN05_AUX_FRAGMENT_HOIST_CONFIG_KEY
    ]
    pair = hoist.witnesses[0].carrier
    assert pair.config["tcgen05_cluster_m"] == 2
    assert _fits_one_wave(bound.config_spec._cute_tcgen05_config, pair)


def _rendered_plan(
    dtype: torch.dtype,
    fn: Callable[..., object] = paired,
) -> tuple[PairedFanoutPlan, dict[_AuxiliaryTensorLoadExpr, str]]:
    bound = bind(fn, dtype=dtype)
    plan = plan_for(bound)
    leaves = plan.chains[1].auxiliary_tensor_loads
    assert len(leaves) == 1
    return plan, {leaves[0]: "aux"}


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("fn", (paired, rounded_sigmoid))
def test_actual_typed_suffix_ieee_bits_and_required_rounding(
    dtype: torch.dtype,
    fn: Callable[..., object],
) -> None:
    """Test arbitrary FP32 prefix results; do not emulate CUDA's approximate exp."""
    plan, auxiliary = _rendered_plan(dtype, fn)
    names = count()
    rendered = render_chain(
        plan.chains[1], "prefix", lambda name: f"{name}_{next(names)}", "", auxiliary
    )
    source, result = render_shared_suffix(plan, rendered, "rounded", "", auxiliary)
    generator = torch.Generator().manual_seed(9013)
    # Exhaust the low-precision bit domain and finite FP32 midpoint perturbations.
    aux = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(dtype).float()
    prefix = torch.randn(1 << 16, generator=generator) * 4
    prefix[:8] = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            2**-24,
            -(2**-24),
            1.0001,
        ]
    )
    rounded = prefix.to(dtype)
    namespace = {
        "rounded": rounded,
        "aux": aux,
        "_cute_bf16_roundtrip_f32x2": lambda v: v.to(torch.bfloat16).to(torch.float32),
        "cutlass": SimpleNamespace(
            Float16=torch.float16, BFloat16=torch.bfloat16, Float32=torch.float32
        ),
    }
    exec(compile(source, "typed-shared-suffix", "exec"), namespace)
    actual = namespace[result].to(dtype)
    expected = (aux * prefix.to(dtype).float()).to(dtype)
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )
    unrounded_value = (aux * prefix).to(dtype)
    finite = torch.isfinite(actual) & torch.isfinite(unrounded_value)
    assert torch.any(
        actual.view(torch.int16)[finite] != unrounded_value.view(torch.int16)[finite]
    )


@pytest.mark.parametrize(
    "fault",
    (
        "reversed",
        "stage",
        "early_release",
        "missing_release",
        "early_advance",
        "missing_advance",
    ),
)
def test_pair_lifetime_negatives(fault: str) -> None:
    first, second = _store_records()
    if fault == "reversed":
        first, second = second, first
    elif fault == "stage":
        second = replace(second, c_stages=2)
    elif fault == "early_release":
        first = replace(first, iteration=replace(first.iteration, release="release()"))
    elif fault == "missing_release":
        second = replace(second, iteration=replace(second.iteration, release=""))
    elif fault == "early_advance":
        first = replace(first, advance="advance()")
    elif fault == "missing_advance":
        second = replace(second, advance="")
    with pytest.raises(BackendUnsupported, match="lifetime"):
        combine_stores(first, second)


def test_complete_store_registration_and_shared_ring_commits() -> None:
    first, second = _store_records()
    state = CuteDeviceFunctionState()
    for store in (first, second):
        state.register_tcgen05_per_tile_stmts([store.main])
        state.register_tcgen05_epi_role_stmts([store.main])
    assert not state.register_paired_fanout_store(first, [])
    with pytest.raises(BackendUnsupported, match="incomplete"):
        state.finalize_tcgen05_paired_fanout_stores()
    assert state.register_paired_fanout_store(second, [])
    state.finalize_tcgen05_paired_fanout_stores()
    emitted = ast.unparse(first.main)
    # Single shared C-ring: each output commits its own slot on the single
    # shared pipeline and uses only store 0's named barrier, with leader-only
    # SMEM proxy fence, TMA store, and commit after the barrier.
    assert emitted.count("commit()") == 2
    assert emitted.count("acquire()") == 2
    assert emitted.count("fence_view_async_shared()") == 2
    assert emitted.count("barrier0.arrive_and_wait()") == 4
    assert "barrier1.arrive_and_wait()" not in emitted
    assert (
        emitted.index("read0()") < emitted.index("release()") < emitted.index("r2s0()")
    )
    assert (
        emitted.index("r2s0()")
        < emitted.index("fence_view_async_shared()")
        < emitted.index("tma0()")
        < emitted.index("r2s1()")
        < emitted.index("tma1()")
    )
    assert (
        "        if warp0:\n            cute.arch.fence_view_async_shared()\n"
        in emitted
    )
    assert state.is_tcgen05_epi_role(first.main)
    assert not state.is_tcgen05_epi_role(second.main)
    assert not state.is_tcgen05_per_tile(second.main)


@helion.kernel(backend="cute", static_shapes=True)
def _three_output_raw_pre_gelu(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    raw = torch.empty([m, n], dtype=x.dtype, device=x.device)
    pre = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(x.dtype)
        g = (y.to(torch.float32) + b[tile_n].to(torch.float32)).to(x.dtype)
        raw[tile_m, tile_n] = y
        pre[tile_m, tile_n] = g
        out[tile_m, tile_n] = torch.nn.functional.gelu(g.to(torch.float32)).to(x.dtype)
    return raw, pre, out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_bool_fanout(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    mask = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu((acc + b[tile_n].to(torch.float32)).to(x.dtype))
        out[tile_m, tile_n] = r
        mask[tile_m, tile_n] = r.to(torch.bool)
    return out, mask


@helion.kernel(backend="cute", static_shapes=True)
def _bool_bf16_fanout(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    mask = torch.empty([m, n], dtype=torch.bool, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu((acc + b[tile_n].to(torch.float32)).to(x.dtype))
        mask[tile_m, tile_n] = r.to(torch.bool)
        out[tile_m, tile_n] = r
    return mask, out


def test_three_output_shared_fanout_reuses_one_c_ring_and_avoids_dead_bias_reloads() -> (
    None
):
    x = torch.empty((1024, 512), dtype=torch.bfloat16)
    wt = torch.empty((1024, 512), dtype=torch.bfloat16).t()
    b = torch.empty((1024,), dtype=torch.bfloat16)
    bound = _three_output_raw_pre_gelu._bind_isolated((x, wt, b))
    plan = plan_for(bound)
    assert len(plan.stores) == 3
    assert plan.parent_indices == (None, 0, 1)
    cfg = {
        **bound.config_spec.default_config().config,
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_d_store_box_n": None,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 2,
        "tcgen05_persistent_grid_cap": "resident_clusters",
        "tcgen05_ab_stages": 6,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_epi_subtile_n": 32,
        "tcgen05_epi_warp_groups": 2,
        "tcgen05_aux_load_placement": "post_acc_wait",
        FANOUT_CONFIG_KEY: "shared",
    }
    bound.config_spec.normalize(cfg, _fix_invalid=False)
    code = bound.to_code(helion.Config(**cfg))
    assert code.count("PipelineTmaStore.create(") == 1
    assert code.count("alloc_smem(cutlass.BFloat16, cute.cosize(tcgen05_sD") == 1
    assert code.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
    assert code.count("cute.autovec_copy(") == 1
    assert "tcgen05_tma_store_atom_2" in code
    # All three TMA stores commit on the single shared pipeline inside the
    # leader-warp branch (never an unguarded cross-warp fence).
    assert code.count("tcgen05_c_pipeline.producer_commit()") == 3
    assert code.count("cute.arch.fence_view_async_shared()") == 3


def test_mixed_bf16_bool_shared_fanout_recasts_shared_c_ring() -> None:
    x = torch.empty((1024, 512), dtype=torch.bfloat16)
    wt = torch.empty((1024, 512), dtype=torch.bfloat16).t()
    b = torch.empty((1024,), dtype=torch.bfloat16)
    for kernel in (_bf16_bool_fanout, _bool_bf16_fanout):
        bound = kernel._bind_isolated((x, wt, b))
        plan = plan_for(bound)
        assert set(plan.output_dtypes) == {torch.bfloat16, torch.bool}
        assert plan.max_output_itemsize == 2
        cfg = {
            **bound.config_spec.default_config().config,
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            "tcgen05_flat_role_coordinates": False,
            "tcgen05_layout_overrides_d_store_box_n": None,
            "tcgen05_layout_overrides_epi_tile_m": None,
            "tcgen05_layout_overrides_epi_tile_n": None,
            "tcgen05_layout_overrides_smem_swizzle_a": None,
            "tcgen05_layout_overrides_smem_swizzle_b": None,
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_epi_subtile_n": 32,
            "tcgen05_epi_warp_groups": 2,
            "tcgen05_aux_load_placement": "post_acc_wait",
            FANOUT_CONFIG_KEY: "shared",
        }
        bound.config_spec.normalize(cfg, _fix_invalid=False)
        code = bound.to_code(helion.Config(**cfg))
        assert code.count("PipelineTmaStore.create(") == 1
        assert code.count("alloc_smem(cutlass.Uint8") == 0
        assert "cute.recast_ptr(tcgen05_sD_ptr, " in code
        assert "'d_bool_storage': True" in code
        assert "cutlass.Uint8" in code
        assert "* cutlass.Int32(2)" in code


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_fp32_same_chain(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_bf16 = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    out_fp32 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out_bf16[tile_m, tile_n] = acc.to(torch.bfloat16)
        out_fp32[tile_m, tile_n] = acc
    return out_bf16, out_fp32


@helion.kernel(backend="cute", static_shapes=True)
def _fp16_bf16_same_chain(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_fp16 = torch.empty([m, n], dtype=torch.float16, device=x.device)
    out_bf16 = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out_fp16[tile_m, tile_n] = acc.to(torch.float16)
        out_bf16[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out_fp16, out_bf16


@helion.kernel(backend="cute", static_shapes=True)
def _fp16_bool_underflow_chain(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_fp16 = torch.empty([m, n], dtype=torch.float16, device=x.device)
    out_bool = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc * (2.0**-40)
        out_fp16[tile_m, tile_n] = y.to(torch.float16)
        out_bool[tile_m, tile_n] = y.to(torch.bool)
    return out_fp16, out_bool


@helion.kernel(backend="cute", static_shapes=True)
def _two_identical_bool_outputs(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    mask0 = torch.empty([m, n], dtype=torch.bool, device=x.device)
    mask1 = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu(acc).to(torch.bool)
        mask0[tile_m, tile_n] = r
        mask1[tile_m, tile_n] = r
    return mask0, mask1


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_bf16_fp32_same_chain(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    a = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    b = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    c = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        a[tile_m, tile_n] = acc.to(torch.bfloat16)
        b[tile_m, tile_n] = acc.to(torch.bfloat16)
        c[tile_m, tile_n] = acc
    return a, b, c


def test_mixed_dtype_same_chain_uses_unrounded_fp32_and_bool_pair_converts() -> None:
    x_bf16 = torch.empty((512, 256), dtype=torch.bfloat16)
    wt_bf16 = torch.empty((512, 256), dtype=torch.bfloat16).t()
    x_fp16 = torch.empty((512, 256), dtype=torch.float16)
    wt_fp16 = torch.empty((512, 256), dtype=torch.float16).t()
    base_1cta = {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_d_store_box_n": None,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        FANOUT_CONFIG_KEY: "shared",
    }
    for kernel, args, expected_cast in (
        (_bf16_fp32_same_chain, (x_bf16, wt_bf16), ".to(cutlass.Float32)"),
        (_fp16_bf16_same_chain, (x_fp16, wt_fp16), ".to(cutlass.BFloat16)"),
        (_fp16_bool_underflow_chain, (x_fp16, wt_fp16), "!= 0.0).to(cutlass.Uint8)"),
        (_two_identical_bool_outputs, (x_bf16, wt_bf16), "!= 0.0).to(cutlass.Uint8)"),
    ):
        bound = kernel._bind_isolated(args)
        plan = plan_for(bound)
        # Equal-length chains with differing output dtypes (or a bool parent)
        # continue from the unrounded FP32 value, never store 0's rounded output.
        assert plan.unrounded_prefixes == (False, True), kernel.__name__
        cfg = dict(bound.config_spec.default_config().config) | base_1cta
        bound.config_spec.normalize(cfg, _fix_invalid=False)
        code = bound.to_code(helion.Config(**cfg))
        assert code.count("PipelineTmaStore.create(") == 1
        assert "tcgen05_acc_vec_1 = tcgen05_acc_vec\n" not in code
        assert "tcgen05_acc_vec_1 = (tcgen05_acc_vec)" not in code
        assert expected_cast in code
    # Three outputs where store 1 copies store 0's bf16 value and store 2 writes
    # fp32: store 2 must still read store 0's unrounded FP32 value, never the
    # bf16 copy recorded by store 1.
    bound3 = _bf16_bf16_fp32_same_chain._bind_isolated((x_bf16, wt_bf16))
    plan3 = plan_for(bound3)
    assert plan3.rounded_suffixes == (False, False, False)
    assert plan3.unrounded_prefixes == (False, False, True)
    cfg3 = dict(bound3.config_spec.default_config().config) | base_1cta
    bound3.config_spec.normalize(cfg3, _fix_invalid=False)
    code3 = bound3.to_code(helion.Config(**cfg3))
    assert "tcgen05_acc_vec_1 = tcgen05_acc_vec\n" in code3
    assert "tcgen05_acc_vec_2 = tcgen05_acc_loaded.to(cutlass.Float32)" in code3
    assert "tcgen05_acc_vec_2 = tcgen05_acc_vec" not in code3


def test_mixed_dtype_fanout_refuses_one_cta_bm64() -> None:
    x = torch.empty((512, 256), dtype=torch.bfloat16)
    wt = torch.empty((512, 256), dtype=torch.bfloat16).t()
    b = torch.empty((512,), dtype=torch.bfloat16)
    bound = _bf16_bool_fanout._bind_isolated((x, wt, b))
    cfg = dict(bound.config_spec.default_config().config) | {
        "block_sizes": [64, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        FANOUT_CONFIG_KEY: "shared",
    }
    with pytest.raises(InvalidConfig, match="at least 128 M rows per CTA"):
        bound.config_spec.normalize(cfg, _fix_invalid=False)


def test_fanout_schedule_admits_and_renders_persistent_blocked() -> None:
    assert not schedule_supported({"pid_type": "persistent_blocked"})
    assert schedule_supported(
        {"pid_type": "persistent_blocked"}, allow_extra_schedules=True
    )
    x = torch.empty((512, 256), dtype=torch.bfloat16)
    wt = torch.empty((512, 256), dtype=torch.bfloat16).t()
    b = torch.empty((512,), dtype=torch.bfloat16)
    bound = _three_output_raw_pre_gelu._bind_isolated((x, wt, b))
    cfg = dict(bound.config_spec.default_config().config) | {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_d_store_box_n": None,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        FANOUT_CONFIG_KEY: "shared",
    }
    bound.config_spec.normalize(cfg, _fix_invalid=False)
    code = bound.to_code(helion.Config(**cfg))
    assert code.count("PipelineTmaStore.create(") == 1
    assert code.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
    assert "tcgen05_tma_store_atom_2" in code


@helion.kernel(backend="cute", static_shapes=True)
def _two_output_large_gelu(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    pre = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        g = acc.to(x.dtype)
        pre[tile_m, tile_n] = g
        out[tile_m, tile_n] = torch.nn.functional.gelu(g.to(torch.float32)).to(x.dtype)
    return pre, out


def test_pair_fanout_clc_coverage_witness() -> None:
    """Large multi-output GEMMs witness a 2x2 CLC shared-fanout pair at deepest AB."""
    with tcgen05_target(), patch_target_facts(num_sm=152):
        bound = _two_output_large_gelu._bind_isolated(
            (
                torch.empty((16384, 4096), dtype=torch.bfloat16),
                torch.empty((14336, 4096), dtype=torch.bfloat16).t(),
            )
        )
        pair_groups = [
            g
            for g in bound.config_spec.compiler_coverage_groups
            if g.mechanism == "cute.epilogue_fanout_pair_clc"
        ]
        assert len(pair_groups) == 1
        witness = pair_groups[0].witnesses[0]
        assert witness.carrier.config.get("tcgen05_cluster_n") == 2
        assert witness.carrier.config.get("tcgen05_fallback_cluster") is False
        assert witness.carrier.config.get("tcgen05_persistence_model") == (
            "clc_persistent"
        )
        assert witness.carrier.config.get("tcgen05_ab_stages") == 6
        assert witness.carrier.config.get(FANOUT_CONFIG_KEY) == "shared"
        code = bound.to_code(
            helion.Config.from_dict(
                dict(witness.carrier.config) | {pair_groups[0].key: witness.value}
            )
        )
        assert code.count("PipelineTmaStore.create(") == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_bias_gelu(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    pre = torch.empty([m, n], dtype=x.dtype, device=x.device)
    act = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        v = acc + b[tile_n].to(torch.float32)
        pre[tile_m, tile_n] = v.to(x.dtype)
        act[tile_m, tile_n] = torch.nn.functional.gelu(v).to(x.dtype)
    return pre, act


def test_shared_fanout_aligned_n_and_m_pair_codegen() -> None:
    """Two-output shared fanout admits aligned-N (256x224) and M-paired
    (512x224 / 512x256) tiles through shared fanout."""
    x = torch.empty((4096, 4096), dtype=torch.bfloat16)
    wt = torch.empty((4096, 4096), dtype=torch.bfloat16).t()
    b = torch.empty((4096,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound = _two_output_bias_gelu._bind_isolated((x, wt, b))
        state = bound.config_spec._cute_tcgen05_config
        dense = state.dense_gemm_facts
        assert dense is not None and dense.output_count == 2
        search_seeds = seeds.dense_aligned_n_search_seed_configs(state)
        seed_256 = next(
            s
            for s in search_seeds
            if s.config.get("tcgen05_tile_n") == 224
            and s.config.get("block_sizes", [0])[0] == 256
        )
        seed_512 = next(
            s
            for s in search_seeds
            if s.config.get("tcgen05_tile_n") == 224
            and s.config.get("block_sizes", [0])[0] == 512
        )
        assert seed_256.config.get(FANOUT_CONFIG_KEY) == "shared"
        assert seed_512.config.get(FANOUT_CONFIG_KEY) == "shared"
        code_256 = bound.to_code(seed_256)
        assert code_256.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
        assert "CtaGroup.TWO, (256, 224)" in code_256
        code_512 = bound.to_code(seed_512)
        assert code_512.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
        assert "CtaGroup.TWO, (256, 224)" in code_512
        assert "_tcgen05_msub" in code_512


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_secondary_rowvec(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    o0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    o1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        o0[tile_m, tile_n] = acc.to(x.dtype)
        o1[tile_m, tile_n] = (acc + b[tile_n].to(torch.float32)).to(x.dtype)
    return o0, o1


def test_shared_fanout_secondary_rowvec_stays_outside_dense_aligned_n() -> None:
    """Secondary shared-fanout stores that introduce their own 1-D rowvec load
    cannot use partial-N SMEM row staging, so dense aligned-N excludes them."""
    x = torch.empty((4096, 4096), dtype=torch.bfloat16)
    wt = torch.empty((4096, 4096), dtype=torch.bfloat16).t()
    b = torch.empty((4096,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound = _two_output_secondary_rowvec._bind_isolated((x, wt, b))
        state = bound.config_spec._cute_tcgen05_config
        assert state.dense_gemm_facts is None


def test_shared_fanout_aligned_n_non_256_multiple_normalizes_strictly() -> None:
    """Shared fanout at physical N=224 on N=4032 (4032 % 256 != 0, 4032 % 224
    == 0) passes strict normalization and renders both 256x224 and 512x224."""
    x = torch.empty((4096, 4096), dtype=torch.bfloat16)
    wt = torch.empty((4032, 4096), dtype=torch.bfloat16).t()
    b = torch.empty((4032,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound = _two_output_bias_gelu._bind_isolated((x, wt, b))
        state = bound.config_spec._cute_tcgen05_config
        assert state.dense_gemm_facts is not None
        assert state.dense_gemm_facts.output_count == 2
        all_aligned = [
            *seeds.dense_aligned_n_seed_configs(state),
            *seeds.dense_aligned_n_search_seed_configs(state),
        ]
        seed_256 = next(
            s
            for s in all_aligned
            if s.config.get("tcgen05_tile_n") == 224
            and s.config.get("block_sizes", [0])[0] == 256
        )
        cfg_256 = dict(seed_256.config)
        bound.config_spec.normalize(cfg_256, _fix_invalid=False)
        code_256 = bound.to_code(helion.Config(**cfg_256))
        assert "CtaGroup.TWO, (256, 224)" in code_256
        assert code_256.count("cute.copy(tcgen05_tiled_copy_t2r") == 1
        cfg_512 = dict(seed_256.config) | {
            "block_sizes": [512, 256, 64],
            "tcgen05_ab_stages": 4,
        }
        bound.config_spec.normalize(cfg_512, _fix_invalid=False)
        code_512 = bound.to_code(helion.Config(**cfg_512))
        assert "_tcgen05_msub" in code_512
        assert "CtaGroup.TWO, (256, 224)" in code_512

    # Physical N=160 fits ab=6 beside both C rings even though the
    # 256-wide public carrier would overflow SMEM; strict normalization keeps
    # ab=6 without overcharging against the carrier.
    wt160 = torch.empty((3200, 4096), dtype=torch.bfloat16).t()
    b160 = torch.empty((3200,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound160 = _two_output_bias_gelu._bind_isolated((x, wt160, b160))
        cfg160 = dict(bound160.config_spec.default_config().config) | {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "l2_groupings": [1],
            "loop_orders": [[0, 1]],
            "num_sm_multiplier": 1,
            "tcgen05_tile_n": 160,
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_c_store_mode": "normal",
            "tcgen05_l2_swizzle_size": 1,
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            "tcgen05_epilogue_layout": "normal",
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_load_placement": "post_acc_wait",
            "tcgen05_tvm_ffi_launch": False,
            "tcgen05_flat_role_coordinates": False,
            "tcgen05_layout_overrides_d_store_box_n": None,
            "tcgen05_layout_overrides_epi_tile_m": None,
            "tcgen05_layout_overrides_epi_tile_n": None,
            "tcgen05_layout_overrides_smem_swizzle_a": None,
            "tcgen05_layout_overrides_smem_swizzle_b": None,
            FANOUT_CONFIG_KEY: "shared",
        }
        bound160.config_spec.normalize(cfg160, _fix_invalid=False)
        assert cfg160["tcgen05_ab_stages"] == 6
        repaired160 = dict(cfg160)
        bound160.config_spec.normalize(repaired160, _fix_invalid=True)
        assert repaired160["tcgen05_ab_stages"] == 6


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_divergent_relu_sigmoid(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    o0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    o1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        v = acc + b[tile_n].to(torch.float32)
        o0[tile_m, tile_n] = torch.relu(v).to(x.dtype)
        o1[tile_m, tile_n] = torch.sigmoid(v).to(x.dtype)
    return o0, o1


def test_unshared_multi_output_demotes_m_pair_block_m_to_256() -> None:
    """Divergent multi-output kernels without a proved shared fanout plan do
    not admit block_m=512, and dropping a rejected shared fanout demotes
    block_m=512 back to 256 so rendering never hits BackendUnsupported."""
    x = torch.empty((4096, 4096), dtype=torch.bfloat16)
    wt = torch.empty((4096, 4096), dtype=torch.bfloat16).t()
    b = torch.empty((4096,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound_div = _two_output_divergent_relu_sigmoid._bind_isolated((x, wt, b))
        state_div = bound_div.config_spec._cute_tcgen05_config
        assert not state_div.epilogue_fanout_plans
        assert not repair._m_pair_block_m_is_valid(state_div)
        assert not seeds._m_pair_deep_seed_configs(state_div)
        cfg_div = dict(bound_div.config_spec.default_config().config) | {
            "block_sizes": [512, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
        }
        bound_div.config_spec.normalize(cfg_div, _fix_invalid=True)
        assert cfg_div["block_sizes"][0] == 256
        code_div = bound_div.to_code(helion.Config(**cfg_div))
        assert "_tcgen05_msub" not in code_div

        # Even on a shared-fanout-capable kernel, dropping an invalid shared
        # fanout (e.g. with c_store_mode='direct') demotes block_m=512 to 256.
        bound_sh = _two_output_bias_gelu._bind_isolated((x, wt, b))
        cfg_sh = dict(bound_sh.config_spec.default_config().config) | {
            "block_sizes": [512, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_c_store_mode": "direct",
            FANOUT_CONFIG_KEY: "shared",
        }
        bound_sh.config_spec.normalize(cfg_sh, _fix_invalid=True)
        assert cfg_sh.get(FANOUT_CONFIG_KEY, "off") == "off"
        assert cfg_sh["block_sizes"][0] == 256


def test_two_output_aligned_n_prices_both_c_rings_and_rejects_fanout_off() -> None:
    """Two-output aligned-N plans price both outputs' C rings and decline
    ``tcgen05_epilogue_fanout='off'``."""
    x = torch.empty((4096, 4096), dtype=torch.bfloat16)
    wt160 = torch.empty((3200, 4096), dtype=torch.bfloat16).t()
    b160 = torch.empty((3200,), dtype=torch.bfloat16)
    with patch_target_facts(num_sm=152):
        bound = _two_output_bias_gelu._bind_isolated((x, wt160, b160))
        st = bound.config_spec._cute_tcgen05_config
        base_cfg = dict(bound.config_spec.default_config().config) | {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "l2_groupings": [1],
            "loop_orders": [[0, 1]],
            "num_sm_multiplier": 1,
            "tcgen05_tile_n": 160,
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_c_store_mode": "normal",
            "tcgen05_l2_swizzle_size": 1,
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_layout_strategy": "default",
            "tcgen05_epilogue_layout": "normal",
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_load_placement": "post_acc_wait",
            "tcgen05_tvm_ffi_launch": False,
            "tcgen05_flat_role_coordinates": False,
            "tcgen05_layout_overrides_d_store_box_n": None,
            "tcgen05_layout_overrides_epi_tile_m": None,
            "tcgen05_layout_overrides_epi_tile_n": None,
            "tcgen05_layout_overrides_smem_swizzle_a": None,
            "tcgen05_layout_overrides_smem_swizzle_b": None,
        }
        assert (
            facts._dense_aligned_n_plan(st, base_cfg | {FANOUT_CONFIG_KEY: "off"})
            is None
        )
        plan = facts._dense_aligned_n_plan(st, base_cfg | {FANOUT_CONFIG_KEY: "shared"})
        assert plan is not None
        assert plan.max_ab_stages <= 7


@helion.kernel(backend="cute", static_shapes=True)
def _bias_silu_kernel(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = (acc + b[tile_n].to(torch.float32)).to(x.dtype)
        out[tile_m, tile_n] = torch.nn.functional.silu(y.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bias_gelu_tanh_kernel(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = (acc + b[tile_n].to(torch.float32)).to(x.dtype)
        out[tile_m, tile_n] = torch.nn.functional.gelu(
            y.to(torch.float32), approximate="tanh"
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _residual_mm_kernel(
    x: torch.Tensor, wt: torch.Tensor, res: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(x.dtype).to(torch.float32)
        out[tile_m, tile_n] = (y + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
    return out


def test_one_cta_bm64_rowvec_pre_acc_wait_hoist_seed_preserves_default() -> None:
    """1-CTA bm=64 aligned-N seeds pre_acc_wait hoist after plain without changing default."""
    with tcgen05_target(), patch_target_facts(num_sm=152):
        bound = _bias_silu_kernel._bind_isolated(
            (
                torch.empty((64, 4096), dtype=torch.bfloat16),
                torch.empty((14336, 4096), dtype=torch.bfloat16).t(),
                torch.empty((14336,), dtype=torch.bfloat16),
            )
        )
        # Verify the plain aligned-N seed comes before the pre_acc_wait copy,
        # and that the promoted default keeps the plain placement.
        aligned_seeds = seeds.one_cta_aligned_n_seed_configs(
            bound.config_spec._cute_tcgen05_config, limit=1
        )
        assert len(aligned_seeds) >= 2
        assert (
            aligned_seeds[0].config.get("tcgen05_aux_load_placement", "post_acc_wait")
            != "pre_acc_wait"
        )
        assert aligned_seeds[1].config.get("tcgen05_aux_load_placement") == (
            "pre_acc_wait"
        )
        default_cfg = bound.config_spec.default_config()
        assert default_cfg.config.get("tcgen05_tile_n") is not None
        assert (
            default_cfg.config.get("tcgen05_aux_load_placement", "post_acc_wait")
            != "pre_acc_wait"
        )
        seed_pairs = (
            bound.config_spec.create_config_generation().seed_flat_config_pairs()
        )
        hoist_seed = next(
            cfg
            for _, cfg in seed_pairs
            if cfg.config.get("tcgen05_tile_n") == 112
            and cfg.config.get("tcgen05_aux_load_placement") == "pre_acc_wait"
        )
        code = bound.to_code(hoist_seed)
        assert "tcgen05_aux_rmem_full_0" in code


def test_heavy_epilogue_subtile_unroll_gate() -> None:
    """2-subtile heavy epilogues unroll while 4-subtile 2-CTA and 1-CTA tiles stay rolled."""
    with patch_target_facts(num_sm=152):
        bound_2cta = _bias_gelu_tanh_kernel._bind_isolated(
            (
                torch.empty((128, 4096), dtype=torch.bfloat16),
                torch.empty((16384, 4096), dtype=torch.bfloat16).t(),
                torch.empty((16384,), dtype=torch.bfloat16),
            )
        )
        # 2-CTA 128x128: (64, 64) no-source subtiles -> 2 subtiles -> unroll_full.
        cfg_2sub = dict(bound_2cta.config_spec.default_config().config) | {
            "block_sizes": [128, 128, 64],
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 13,
            "tcgen05_c_stages": 2,
        }
        bound_2cta.config_spec.normalize(cfg_2sub, _fix_invalid=True)
        code_2sub = bound_2cta.to_code(helion.Config(**cfg_2sub))
        assert "cutlass.range(tcgen05_subtile_count, unroll_full=True)" in code_2sub
        # 2-CTA 128x128 pre_acc_wait rowvec hoist keeps direct .load() (no subtile relayout).
        cfg_2cta_hoist = dict(cfg_2sub) | {"tcgen05_aux_load_placement": "pre_acc_wait"}
        bound_2cta.config_spec.normalize(cfg_2cta_hoist, _fix_invalid=True)
        code_2cta_hoist = bound_2cta.to_code(helion.Config(**cfg_2cta_hoist))
        assert "tcgen05_aux_rmem_full_0" in code_2cta_hoist
        assert "tcgen05_tTR_gAux_subtile_" not in code_2cta_hoist
        # 2-CTA 128x256: (64, 64) subtiles -> 4 subtiles -> rolled (unroll=1).
        cfg_4sub_2cta = dict(bound_2cta.config_spec.default_config().config) | {
            "block_sizes": [128, 256, 64],
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 8,
            "tcgen05_c_stages": 4,
        }
        bound_2cta.config_spec.normalize(cfg_4sub_2cta, _fix_invalid=True)
        code_4sub_2cta = bound_2cta.to_code(helion.Config(**cfg_4sub_2cta))
        assert "cutlass.range(tcgen05_subtile_count, unroll=1)" in code_4sub_2cta
        # 1-CTA 64x128 bf16: with-source (64, 32) subtiles -> 4 subtiles -> rolled.
        bound_1cta = _bias_gelu_tanh_kernel._bind_isolated(
            (
                torch.empty((64, 4096), dtype=torch.bfloat16),
                torch.empty((16384, 4096), dtype=torch.bfloat16).t(),
                torch.empty((16384,), dtype=torch.bfloat16),
            )
        )
        cfg_4sub_1cta = dict(bound_1cta.config_spec.default_config().config) | {
            "block_sizes": [64, 128, 64],
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 8,
            "tcgen05_c_stages": 2,
        }
        cfg_4sub_1cta.pop("tcgen05_tile_n", None)
        bound_1cta.config_spec.normalize(cfg_4sub_1cta, _fix_invalid=True)
        code_4sub_1cta = bound_1cta.to_code(helion.Config(**cfg_4sub_1cta))
        assert "cutlass.range(tcgen05_subtile_count, unroll=1)" in code_4sub_1cta


def test_mpair_clc_fallback_seeds_precede_bulk_paired_pipeline_seeds() -> None:
    """High-priority M-pair / CLC / fallback-cluster seeds stay before the 100-seed cap."""
    with patch_target_facts(num_sm=152):
        bound = _residual_mm_kernel._bind_isolated(
            (
                torch.empty((8192, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=torch.bfloat16),
            )
        )
        seed_pairs = (
            bound.config_spec.create_config_generation().seed_flat_config_pairs()
        )
        idx_mpair_clc = next(
            i
            for i, (_, cfg) in enumerate(seed_pairs)
            if cfg.config["block_sizes"] == [512, 256, 64]
            and cfg.config.get("tcgen05_cluster_n") == 2
            and cfg.config.get("tcgen05_fallback_cluster") is True
            and cfg.config.get("tcgen05_persistence_model") == "clc_persistent"
            and cfg.config.get("tcgen05_aux_load_mode") == "epi_tma"
        )
        assert idx_mpair_clc < 50


@helion.kernel(backend="cute", static_shapes=True)
def _mm_row_col_scale(
    x: torch.Tensor, wt: torch.Tensor, sc: torch.Tensor, sr: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * sc[tile_n] * sr[tile_m][:, None]).to(x.dtype)
    return out


def test_multi_aux_epilogue_subtile_and_m_pair_pre_acc_wait_seeding() -> None:
    """Multi-aux 16-bit two-CTA epilogues price (128, 32) matching codegen's
    tcgen05_multi_aux_subtile so 512x256x64 ab=4 c=2 stages its rowvec under
    pre_acc_wait while c=4 stays refused and M-pair seeds carry pre_acc_wait."""
    with patch_target_facts(num_sm=152):
        bound = _mm_row_col_scale._bind_isolated(
            (
                torch.empty((8192, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=torch.bfloat16).t(),
                torch.empty((8192,), dtype=torch.float32),
                torch.empty((8192,), dtype=torch.float32),
            )
        )
        st = bound.config_spec._cute_tcgen05_config
        assert st.rowvec_aux_facts is not None
        assert st.rowvec_aux_facts.multi_aux_operands is True
        assert smem.epilogue_subtile(
            st, bm=512, bn=256, cluster_m=2, c_stages=2, stage_rows=True
        ) == (128, 32)
        assert smem.epilogue_subtile(
            st,
            bm=512,
            bn=256,
            cluster_m=2,
            c_stages=2,
            stage_rows=True,
            aux_load_mode="tma",
        ) == (128, 64)
        assert smem.rowvec_aux_stage_fits(
            st, bm=512, bn=256, bk=64, cluster_m=2, ab_stages=4, c_stages=2
        )
        assert not smem.rowvec_aux_stage_fits(
            st, bm=512, bn=256, bk=64, cluster_m=2, ab_stages=4, c_stages=4
        )
        mpair_clc = [
            s
            for s in bound.config_spec.autotune_seed_configs()
            if s.config.get("block_sizes") == [512, 256, 64]
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert mpair_clc
        for seed in mpair_clc:
            assert seed.config.get("tcgen05_aux_load_placement") == "pre_acc_wait"
            cfg = dict(seed.config)
            bound.config_spec.normalize(cfg, _fix_invalid=True)
            assert cfg.get("tcgen05_aux_load_placement") == "pre_acc_wait"
            code = bound.to_code(helion.Config.from_dict(cfg))
            assert "tcgen05_aux_rowvec_smem_0" in code
            assert (
                "tcgen05_store_epi_tile = (cute.make_layout(128), cute.make_layout(32))"
                in code
            )


@helion.kernel(backend="cute", static_shapes=True)
def _mm_f32_relu_oneshot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_f32_out_oneshot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def test_one_shot_single_c_stage_stages_fp32_subtiles_in_drained_a_ring() -> None:
    """One-shot 1-wave 256x128 c_stages=1 fp32 GEMMs (identity and register-only
    unary chains) pipeline each subtile's TMA store into its own disjoint slot
    of the drained A ring immediately after R2S (both cluster_n=1 and
    cluster_n=2, without an unused scheduler lookahead branch), and refuse
    staging when the A ring is smaller than the fp32 C tile in bytes."""
    with patch_target_facts(num_sm=152):
        bound = _mm_f32_out_oneshot._bind_isolated(
            (
                torch.empty((16384, 768), dtype=torch.bfloat16).t(),
                torch.empty((16384, 3072), dtype=torch.bfloat16),
            )
        )
        base_cfg = dict(bound.config_spec.default_config().config) | {
            "block_sizes": [256, 128, 64],
            "pid_type": "persistent_blocked",
            "l2_groupings": [1],
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
            "tcgen05_ab_stages": 9,
            "tcgen05_c_stages": 1,
            "tcgen05_acc_stages": 2,
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "cute_pdl": True,
            "tcgen05_layout_strategy": "default",
        }
        for cluster_n in (1, 2):
            cfg = dict(base_cfg) | {"tcgen05_cluster_n": cluster_n}
            bound.config_spec.normalize(cfg, _fix_invalid=False)
            code = bound.to_code(helion.Config.from_dict(cfg))
            assert "tcgen05_last_sD" in code, f"cluster_n={cluster_n}"
            assert "is_valid_tile:" not in code, f"cluster_n={cluster_n}"
            assert "num_stages=1," in code, f"cluster_n={cluster_n}"
            assert "PipelineUserType.Consumer, 1)" in code, f"cluster_n={cluster_n}"
            # Pipelined per-subtile TMA store inside the subtile loop (no second loop).
            assert code.count("for _tcgen05_subtile in cutlass.range(") == 1, (
                f"cluster_n={cluster_n}"
            )

        # ab_stages=3 -> A ring is 3 * 64 * 2 B = 384 B/row < 128 * 4 B = 512 B/row
        # needed for the fp32 C tile: must keep the default C-ring loop.
        cfg_small_ab = dict(base_cfg) | {
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 3,
        }
        bound.config_spec.normalize(cfg_small_ab, _fix_invalid=False)
        code_small_ab = bound.to_code(helion.Config.from_dict(cfg_small_ab))
        assert "tcgen05_last_sD" not in code_small_ab

        # Register-only unary epilogue (relu) also takes the pipelined one-shot
        # drained-A-ring path and splices its prelude before R2S inside the
        # single subtile loop.
        bound_relu = _mm_f32_relu_oneshot._bind_isolated(
            (
                torch.empty((16384, 768), dtype=torch.bfloat16).t(),
                torch.empty((16384, 3072), dtype=torch.bfloat16),
            )
        )
        for cluster_n in (1, 2):
            cfg_relu = dict(bound_relu.config_spec.default_config().config) | {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_blocked",
                "l2_groupings": [1],
                "tcgen05_cta_group": "two",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": cluster_n,
                "tcgen05_ab_stages": 9,
                "tcgen05_c_stages": 1,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "cute_pdl": True,
                "tcgen05_layout_strategy": "default",
            }
            bound_relu.config_spec.normalize(cfg_relu, _fix_invalid=False)
            code_relu = bound_relu.to_code(helion.Config.from_dict(cfg_relu))
            assert "tcgen05_last_sD" in code_relu, f"relu cluster_n={cluster_n}"
            assert "is_valid_tile:" not in code_relu, f"relu cluster_n={cluster_n}"
            assert code_relu.count("for _tcgen05_subtile in cutlass.range(") == 1
            where_idx = code_relu.index("cute.where(")
            r2s_idx = code_relu.index("tcgen05_last_tRS_sD[None")
            assert where_idx < r2s_idx


@helion.kernel(backend="cute", static_shapes=True)
def _scale_bias_partial_n_mm(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (
            acc * scale[tile_n].to(torch.float32) + bias[tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


def test_partial_output_row_lookahead_drops_f32_promotion_when_smem_tight() -> None:
    """When two-slot row lookahead fits only without extra FP32 promotion
    buffers (2048x3000x128 scale+bias on 256x256x64 ab=6 c=2: 192+32+2 KiB
    raw fits 227 KiB, +2 KiB _f32 exceeds it), keep ``row_lookahead_sched``
    with raw 16-bit staging instead of dropping lookahead."""
    with patch_target_facts(num_sm=148):
        m, n, k = 2048, 3000, 128
        a = torch.empty((m, k), dtype=torch.bfloat16)
        b = torch.empty((k, n), dtype=torch.bfloat16)
        scale = torch.empty((n,), dtype=torch.bfloat16)
        bias = torch.empty((n,), dtype=torch.bfloat16)
        bound = _scale_bias_partial_n_mm._bind_isolated((a, b, scale, bias))
        cfg = bound.config_spec.default_config()
        cfg.config["tcgen05_l2_swizzle_size"] = 1
        bound.config_spec.normalize(cfg, _fix_invalid=True)
        code = bound.to_code(cfg)
        assert "row_lookahead_sched" in code
        assert "cute.arch.cp_async_wait_group(1)" in code
        assert "_f32_ptr" not in code
