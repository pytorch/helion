"""Whole-root SM120 block-scaled GEMM plans (wrapper kind ``block_scaled_warp_mma_sm120``): what every format shares.

SM120 (RTX 50xx / RTX PRO Blackwell) has no tcgen05 / TMEM; its block-scaled tensor-core instructions are the
warp-level ``mma.sync.aligned.*.block_scale`` family (SASS ``QMMA.SF``), which the warp-MMA GEMM
``sm120_block_scaled_runtime`` runs: a 128x128 CTA tile (CTA tile K 128 elements, or the ``nvfp4`` plan's
``cute_scaled_tile_k``), one TMA producer warp and two ping-pong math warpgroups, TMA A/B and blocked scale factors
into an mbarrier ring, an epilogue mode, TMA store.  A format's planner (``mxfp8_sm120``, ``nvfp4_sm120``,
``w4a8_sm120``) proves a contraction and returns an ``Sm120BlockScaledPlan``; ``block_scaled_mma`` replaces the
device root with ``pass`` and records the plan's wrapper dict, and the host wrapper
(``runtime/cute/host_wrappers/block_scaled_sm120``) calls the format's host entry (``sm120_block_scaled_entry``)
in place of the launch.

A new plan kind (``format``):

* subclass ``Sm120BlockScaledPlan``: set ``FORMAT``, give ``workspace_bytes``, and return the extra tensor operands
  of its host entry from ``extra_tensors`` (role -> tensor, passed after ``out``; each ``<role>_name`` must be
  listed in ``host_metadata._PLAN_TENSOR_NAME_KEYS``) and its own wrapper-dict keys from ``wrapper_options``, among
  them ``aligned_inputs``: the index keys (``<role>_idx``) of inputs its entry reads with an alignment assumption
  beyond A's and B's, whose under-aligned base the launcher stages through an aligned copy
  (``launch_descriptor._staged_operands``);
* prove the operands with ``row_major_output``, ``scale_operand`` and ``bindable_tensors``;
* register its host entry builder in ``sm120_block_scaled_entry.ENTRY_BUILDERS`` and its planner in
  ``block_scaled_mma.plan_block_scaled``, and set ``ConfigSpec.cute_sm120_block_scaled_available`` from its
  expose step (the same proof), which makes ``cute_scaled_mma`` default to the native plan on SM120 (and
  ``cute_sm120_block_scaled_native_only`` where the generic lowering cannot compile the proved kernel);
* add its planner module to the ``block_scaled_warp_mma_sm120`` emitter's ``source_dependencies``
  (``runtime/cute/host_wrappers/block_scaled_sm120``) and to ``_HOST_PLANNERS`` in
  ``test/test_cute_helper_cache_dependencies.py``, so that an edit of the planner invalidates the helper cache.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..host_function import HostFunction
from ..runtime_tensor_guards import register_tensor_alias_specializations
from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from .mxfp8_prepare import scale_byte_offset
from .promote_output_axis import _fresh_tensors

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

SM120_KIND = "block_scaled_warp_mma_sm120"
# The output dtypes the epilogue converts the fp32 accumulators to.  Its C partition follows a 16-bit stmatrix
# atom, which places 32-bit values in the wrong columns, and a 32-bit epilogue
# staging leaves a single A/B stage in 99 KiB: fp32 outputs are not planned.
SM120_OUTPUT_DTYPES = (torch.float16, torch.bfloat16)


@dataclasses.dataclass(frozen=True)
class Sm120Operand:
    """A GEMM operand, its block scales and the scale preparation's address of a (``row``, ``group``) scale (None:
    the GEMM reads the scales in place, pre-blocked, and no preparation reads them; the wrapper plan omits the
    key)."""

    tensor: torch.Tensor
    scale: torch.Tensor
    scale_address: str | None


@dataclasses.dataclass(frozen=True)
class Sm120BlockScaledPlan:
    """A whole-root SM120 block-scaled GEMM (``block_scaled_mma.NativeBlockScaledPlan``); one subclass per format."""

    FORMAT: ClassVar[str]

    root_graph_id: int
    lhs: Sm120Operand
    rhs: Sm120Operand
    output: torch.Tensor
    m: int
    n: int
    k: int
    # the persistent grid: the target's SM count less ``persistent_reserved_sms`` (``ConfigSpec.num_sm``); the
    # GEMM takes all of an SM's shared memory, so one CTA per SM
    num_sm: int
    # tile-scheduler swizzle (``Sm120Schedule.swizzle_size``)
    swizzle: int = 1

    @property
    def alpha(self) -> float:
        """The scale literal ``codegen_block_scaled`` binds: 1, as the SM120 epilogues apply their scales to the
        accumulators themselves."""
        return 1.0

    @property
    def workspace_bytes(self) -> int:
        """Bytes of the per-call workspace the host entry prepares (blocked scale factors, ...)."""
        raise NotImplementedError(type(self).__name__)

    def argument_tensors(self) -> tuple[torch.Tensor, ...]:
        """The lhs, rhs, lhs scale, rhs scale and output tensors (``NativeBlockScaledPlan``)."""
        return (
            self.lhs.tensor,
            self.rhs.tensor,
            self.lhs.scale,
            self.rhs.scale,
            self.output,
        )

    def extra_tensors(self) -> dict[str, torch.Tensor]:
        """The host entry's tensor operands after ``out``, by role."""
        return {}

    def wrapper_options(self) -> dict[str, object]:
        """The format's own wrapper-dict entries (read by its host entry builder)."""
        return {}

    def to_wrapper_dict(
        self,
        *,
        names: tuple[str, ...],
        workspace_name: str,
        alpha: str,
        keyed_hint: Callable[[int | torch.SymInt], int | None],
    ) -> dict[str, object]:
        """The wrapper plan: ``names`` are the lhs / rhs / lhs scale / rhs scale / output argument names, ``alpha``
        the scale's literal expression (an identifier binds ``scale_name``, a float literal ``scale_value``).
        ``operands`` lists the host entry's tensor arguments in order; each ``<role>_name`` becomes the
        launcher's ``<role>_idx``."""
        df = DeviceFunction.current()
        extra = {
            role: df.tensor_arg(tensor).name
            for role, tensor in self.extra_tensors().items()
        }
        df.placeholder_args.update(extra.values())
        plan: dict[str, object] = {
            "kind": SM120_KIND,
            "format": self.FORMAT,
            "lhs_name": names[0],
            "rhs_name": names[1],
            "lhs_scale_name": names[2],
            "rhs_scale_name": names[3],
            "out_name": names[4],
            "workspace_name": workspace_name,
            **{f"{role}_name": name for role, name in extra.items()},
            "operands": (
                "lhs",
                "rhs",
                "lhs_scale",
                "rhs_scale",
                "workspace",
                "out",
                *extra,
            ),
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "num_sm": self.num_sm,
            "workspace_bytes": self.workspace_bytes,
            **{
                f"{side}_scale_address": operand.scale_address
                for side, operand in (("lhs", self.lhs), ("rhs", self.rhs))
                if operand.scale_address is not None
            },
            "swizzle": self.swizzle,
            **self.wrapper_options(),
        }
        if alpha.isidentifier():
            plan["scale_name"] = alpha
        else:
            plan["scale_value"] = self.alpha
        return plan


def row_major_output(output: torch.Tensor, n: int) -> bool:
    """``output`` is an [M, N] tensor the epilogue's TMA store writes: unit column stride, 16-byte aligned rows
    that do not overlap (the launcher stages an under-aligned base through an aligned copy)."""
    env = CompileEnvironment.current()
    if output.ndim != 2 or output.dtype not in SM120_OUTPUT_DTYPES:
        return False
    row_stride, column_stride = (env.keyed_hint(s) for s in output.stride())
    return (
        column_stride == 1
        and row_stride is not None
        and row_stride >= n
        and (row_stride * output.element_size()) % 16 == 0
    )


def scale_operand(tensor: torch.Tensor, scale: torch.Tensor) -> Sm120Operand | None:
    """The ``Sm120Operand`` of ``tensor`` and its block ``scale``; None when a scale stride is not keyed.

    Its ``scale_address`` is the byte offset of the scale of (``row``, ``group``) (``mxfp8_prepare.scale_byte_offset``):
    in a [rows, groups] byte tensor (E8M0 ``uint8`` / ``float8_e8m0fnu``, or NVFP4's E4M3 ``float8_e4m3fn``), or in
    packed int32 words [rows, ceil(groups / 4)] (four groups per word, low byte first)."""
    env = CompileEnvironment.current()
    row_stride, group_stride = (env.keyed_hint(s) for s in scale.stride())
    if row_stride is None or group_stride is None:
        return None
    address = scale_byte_offset(
        row_stride, group_stride, packed_words=scale.dtype == torch.int32
    )
    return Sm120Operand(tensor, scale, address)


def bindable_tensors(
    inputs: Sequence[torch.Tensor], output: torch.Tensor, *, bound: bool = True
) -> bool:
    """Every tensor is a kernel argument or a fresh host allocation, and no input shares storage with ``output``
    (the host entry reads the inputs while the GEMM writes the output, and its operands are not views the
    launcher could rebind).  ``bound=False`` is the expose step, before the binding records its storage facts:
    it registers the storage-overlap fact the bound kernel keys (as every matmul kernel does later) and reads
    its live value."""
    env, host = CompileEnvironment.current(), HostFunction.current()
    fresh = _fresh_tensors(host)
    if any(
        env.tensor_input_source(tensor) is None and tensor not in fresh
        for tensor in (*inputs, output)
    ):
        return False
    if not bound:
        register_tensor_alias_specializations(env)
    keyed: dict[object, torch.Tensor] = dict(enumerate(inputs))
    keyed["output"] = output
    disjoint = tensor_pairs_with_proven_disjoint_storage(
        env, keyed, allow_unbound=not bound
    )
    return all(frozenset((index, "output")) in disjoint for index in range(len(inputs)))
