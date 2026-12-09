"""HelionTritonOverrides -- subclass of Inductor's TritonOverrides."""

from __future__ import annotations

import torch
from torch._inductor.codegen.triton import TritonOverrides
from torch._inductor.codegen.triton import maybe_upcast_float32
from torch._inductor.codegen.triton import triton_compute_type
from torch._inductor.virtualized import V
from torch._prims_common import is_integer_dtype

from ..._utils import next_power_of_2
from ...language._decorators import is_api_func
from ...language._tracing_ops import _get_symnode
from ...language._tracing_ops import symnode_value
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..host_function import HostFunction
from ..inductor_lowering_extra import keeps_negative_nan_literal

# Tile coordinates and metadata of a canonical, zero-origin traversal.
_NON_NEGATIVE_TILE_FUNCS = frozenset(
    {
        "tile_index",
        "tile_begin",
        "tile_end",
        "tile_id",
        "tile_count",
        "tile_block_size",
    }
)


def _static_integer(value: object) -> int | None:
    if isinstance(value, torch.fx.Node):
        if value.target is not _get_symnode:
            return None
        value = symnode_value(value)
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        return CompileEnvironment.current().config_value(
            value, DeviceFunction.current().config
        )
    return None


def _is_provably_non_negative(
    node: torch.fx.Node,
    _visited: frozenset[torch.fx.Node] = frozenset(),
) -> bool:
    """Check if an FX node produces a provably non-negative integer value.

    Recognized non-negative sources:
    - Tile API calls on a canonical traversal from zero
    - ``prims.iota`` whose emitted lanes are nonnegative in its output dtype
    - ``aten.div.Tensor_mode`` (floordiv) with non-negative dividend AND
      positive divisor: result >= 0
    - ``aten.remainder`` with non-negative dividend AND positive divisor:
      result >= 0

    Uses a visited set to guard against cycles in the FX graph.
    """
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return False
    if node in _visited:
        return False
    visited = _visited | {node}

    target = node.target
    name = getattr(target, "__name__", "")

    # An index in a tile starting at a negative offset can itself be negative.
    if is_api_func(target) and name in _NON_NEGATIVE_TILE_FUNCS:
        tile = node.args[0]
        size = tile.meta.get("val") if isinstance(tile, torch.fx.Node) else tile
        if not isinstance(size, (int, torch.SymInt)):
            return False
        block_id = CompileEnvironment.current().get_block_id(size)
        return (
            block_id is not None
            and block_id
            not in HostFunction.current().device_ir.noncanonical_task_origin_block_ids
        )

    # Iota also supports signed offsets and increments.
    if target is torch.ops.prims.iota.default:
        length_arg = node.args[0]
        logical_length = (
            length_arg.meta.get("val")
            if isinstance(length_arg, torch.fx.Node)
            else length_arg
        )
        if isinstance(logical_length, torch.SymInt):
            env = CompileEnvironment.current()
            block_id = env.resolve_block_id(logical_length)
            if block_id is not None and env.block_sizes[block_id].reduction:
                # A rolled iota reuses the absolute reduction index. The
                # configured chunk does not bound later iterations.
                return False
        length = _static_integer(length_arg)
        start = _static_integer(node.kwargs.get("start", 0))
        step = _static_integer(node.kwargs.get("step", 1))
        result = node.meta.get("val")
        if (
            length is None
            or length < 1
            or start is None
            or step is None
            or not isinstance(result, torch.Tensor)
            or not is_integer_dtype(result.dtype)
        ):
            return False
        last = start + step * (next_power_of_2(length) - 1)
        return (
            min(start, last) >= 0 and max(start, last) <= torch.iinfo(result.dtype).max
        )

    # floordiv / remainder: non-negative when dividend >= 0 AND divisor > 0
    if target in (torch.ops.aten.div.Tensor_mode, torch.ops.aten.remainder.Scalar):
        if len(node.args) >= 2:
            dividend, divisor = node.args[0], node.args[1]
            result = node.meta.get("val")
            if (
                isinstance(dividend, torch.fx.Node)
                and isinstance(result, torch.Tensor)
                and _is_provably_non_negative(dividend, visited)
                and _is_provably_positive_divisor(divisor, result.dtype)
            ):
                return True

    return False


def _is_provably_positive_divisor(node: object, dtype: torch.dtype) -> bool:
    """Prove the sign of the integer that the division actually consumes."""
    value = _static_integer(node)
    return (
        value is not None
        and is_integer_dtype(dtype)
        and 0 < value <= torch.iinfo(dtype).max
    )


# The dtypes whose exp is computed in fp32 (fp16 and bf16 are upcast for it).
_FAST_EXP_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})


def _fast_expf_function() -> str:
    """The function a ``fast_math`` fp32 exp calls: libdevice's ``fast_expf``,
    under that name unless the kernel's host or device function or its
    inline Triton code can take it.

    On the Triton backend it is a module-level ``@triton.jit`` wrapper whose
    constexpr branch runs ``tl.exp`` (Inductor's ``tl_math.exp``) under
    Triton's interpreter, where libdevice's functions are stubs that return
    None, so that a module rendered for the GPU also runs interpreted (the
    bf16 combine helpers of ``TritonHandlerOpOverrides`` test for an
    interpreter tensor the same way); compiled, the branch folds away and
    the call inlines to libdevice's ``fast_expf``.  Gluon imports the
    function itself (``libdevice_import``).
    """
    from ..inductor_lowering import libdevice_import
    from .inline_triton_ops import inline_module_names
    from .reduce_ops import interpreter_hasattr

    if CompileEnvironment.current().backend_name != "triton":
        return libdevice_import("fast_expf", "_helion_libdevice_fast_expf")
    fn = DeviceFunction.current()
    # ``fast_expf`` is one of the library names that the device namespace
    # reserves, but an ``hl.triton_kernel`` source's functions after the first
    # keep their names, and a raw ``hl.inline_triton`` snippet's locals can
    # take it; another name is reserved against the inline Triton code's
    # names (a marker under raw snippets), as ``interpreter_hasattr``
    # reserves its helper.
    names = inline_module_names(fn)
    name = "fast_expf"
    if (
        name in names
        or fn.codegen.device_function._has_raw_inline
        or fn.module_helper_name(name, "_helion_fast_expf") != name
    ):
        name = fn.reserve_module_helper_name(
            "_helion_fast_expf",
            "_helion_fast_expf_",
            _fast_expf_function,
            source_names=names,
            libdevice="fast_expf",
        )
    # The wrapper reads no module that a kernel could be named after but
    # ``tl``: libdevice's function under a name of its own (the one
    # ``libdevice_import`` gives it), and ``tl.exp``, which is Inductor's
    # ``tl_math.exp``.
    native = fn.reserve_module_helper_name(
        "_helion_libdevice_fast_expf",
        "_helion_libdevice_fast_expf_",
        libdevice_import,
        source_names=names,
        libdevice="fast_expf",
    )
    check = interpreter_hasattr(fn)
    fn.codegen.ensure_module_statements(
        f"from triton.language.extra.libdevice import fast_expf as {native}\n"
        f"@triton.jit\ndef {name}(x):\n"
        f"    if tl.constexpr({check}(x, 'handle') and {check}(x.handle, 'data')):\n"
        "        return tl.exp(x)\n"
        f"    return {native}(x)",
        generated_helpers=True,
    )
    return name


# The bit pattern of -nan in each float compute type.
_NEGATIVE_NAN_BITS = {
    "tl.float32": ("tl.uint32", 0xFFC00000),
    "tl.float64": ("tl.uint64", 0xFFF8000000000000),
}


class HelionTritonOverrides(TritonOverrides):
    """Helion Triton op overrides.

    Inherits all expression generation from Inductor's TritonOverrides.
    """

    @staticmethod
    def _shaped_constant(
        value: bool | float, dtype: torch.dtype, shape: list[int]
    ) -> str:
        # Like -0.0 (handled by Inductor), a negative NaN reaches Triton
        # unsigned, and copysign(x, -nan) reads the sign.
        triton_type = triton_compute_type(dtype)
        if keeps_negative_nan_literal(value) and triton_type in _NEGATIVE_NAN_BITS:
            bits_type, bits = _NEGATIVE_NAN_BITS[triton_type]
            return (
                f"tl.full({shape}, {bits:#x}, {bits_type})"
                f".to({triton_type}, bitcast=True)"
            )
        return TritonOverrides._shaped_constant(value, dtype, shape)

    @staticmethod
    def exp(x: str) -> str:
        """Inductor's exp, except that under ``fast_math`` fp32 math on the
        Triton compiler takes ``fast_expf``: the hardware exponential of
        ``x * log2(e)`` (``ex2.approx.ftz`` on NVIDIA GPUs, ``v_exp_f32`` on
        AMD GPUs), whose results below the normal range are 0 there (Intel
        XPU's ``fast_expf`` can keep the subnormal).

        Inductor's ``tl_math.exp`` is that exponential on NVIDIA GPUs
        (``ex2.approx.f32``, without the flush), but on AMD GPUs LLVM expands
        it with an extended-precision range reduction and a denormal rescale:
        seven vector instructions per element on gfx950, against two.  fp16
        and bf16 values reach the exp as fp32; fp64 keeps Inductor's.
        """
        # The kernel's own setting, as Inductor's use_fast_math is while
        # Helion lowers (``_patched_inductor_config``).
        env = CompileEnvironment.current()
        node = V.current_node
        val = node.meta.get("val") if node is not None else None
        if (
            env.settings.fast_math
            and isinstance(val, torch.Tensor)
            and val.dtype in _FAST_EXP_DTYPES
            and env.backend.uses_triton_compiler
        ):
            return f"{_fast_expf_function()}({x})"
        return TritonOverrides.exp(x)

    @staticmethod
    @maybe_upcast_float32()
    def exp2(x: str) -> str:
        """``libdevice.exp2``; under ``fast_math``, the hardware ``tl.exp2``.

        Inductor's ``exp2`` keeps libdevice under ``use_fast_math`` (its
        ``exp`` switches to ``tl_math.exp``).  On fp32, ``tl.exp2`` (which
        Gluon's namespace has too) is a bare ``v_exp_f32`` on AMD GPUs and
        ``ex2.approx`` on NVIDIA GPUs; libdevice wraps the instruction in a
        rescaling that keeps results below the normal range (``x < -126``).
        On those GPUs the hardware form flushes them to zero; on MI350 it
        matches libdevice bit for bit on every other fp32 input.  fp64 calls
        libdevice either way.
        """
        # The kernel's own setting, as for exp.
        if CompileEnvironment.current().settings.fast_math:
            return f"tl.exp2({x})"
        return f"libdevice.exp2({x})"

    @staticmethod
    def maximum(a: str, b: str) -> str:
        """``tl.maximum`` without NaN propagation under the kernel's
        ``fast_math``, as the max/min reductions (``reduction_expr``);
        Inductor's NaN-propagating form otherwise."""
        if CompileEnvironment.current().settings.fast_math:
            return f"tl.maximum({a}, {b})"
        return TritonOverrides.maximum(a, b)

    @staticmethod
    def minimum(a: str, b: str) -> str:
        """``tl.minimum`` under the kernel's ``fast_math``, as ``maximum``."""
        if CompileEnvironment.current().settings.fast_math:
            return f"tl.minimum({a}, {b})"
        return TritonOverrides.minimum(a, b)

    @staticmethod
    def _can_simplify_div() -> bool:
        """Check if the current floordiv/remainder can use simple ``//``/``%``.

        Returns True when the dividend is provably non-negative (derived from
        tile indices or prior non-negative arithmetic) AND the divisor is
        positive in the selected integer dtype.

        When both conditions hold, Triton's truncation ``//`` equals Python's
        floor ``//``, and Triton's ``%`` equals Python's ``%``.
        """
        node = V.current_node
        if node is None or len(node.args) < 2:
            return False
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype.is_floating_point:
            return False
        dividend, divisor = node.args[0], node.args[1]
        return (
            isinstance(dividend, torch.fx.Node)
            and _is_provably_non_negative(dividend)
            and _is_provably_positive_divisor(divisor, val.dtype)
        )

    @staticmethod
    def floordiv(a: str, b: str) -> str:
        """Simplified floor division for non-negative integer operands.

        Triton's ``//`` is truncation division, which equals floor division
        when both operands are non-negative.  Emits ``a // b`` directly
        instead of Inductor's defensive sequence that handles negative
        operands and division-by-zero.
        """
        if HelionTritonOverrides._can_simplify_div():
            return f"{a} // {b}"
        return TritonOverrides.floordiv(a, b)

    @staticmethod
    def mod(x: str, y: str) -> str:
        """C remainder; IEEE ``fmod`` for floats.

        Triton's float ``%`` rounds an exact multiple to +0 where ``fmod``
        (and eager) keep the dividend's sign, e.g. ``-1.5 % 0.5``.
        """
        node = V.current_node
        val = node.meta.get("val") if node is not None else None
        if isinstance(val, torch.Tensor) and val.dtype.is_floating_point:
            return f"libdevice.fmod({x}, {y})"
        return TritonOverrides.mod(x, y)

    @staticmethod
    def remainder(a: str, b: str) -> str:
        """Simplified remainder for non-negative integer operands.

        For non-negative operands, Triton's ``%`` matches Python's ``%``.
        Emits ``a % b`` directly instead of Inductor's defensive sequence
        that handles negative operands.
        """
        if HelionTritonOverrides._can_simplify_div():
            return f"{a} % {b}"
        return TritonOverrides.remainder(a, b)
