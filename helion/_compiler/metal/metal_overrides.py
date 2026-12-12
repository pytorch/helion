"""MetalOverrides — thin subclass of Inductor's MPS MetalOverrides.

Reuses Inductor's MetalOverrides for all expression generation (math ops,
casts, comparisons, etc.).  Its results are MSL text, which
``MetalBackend.parse_op_expression`` parses (``msl_expr``) into device-code
AST, so no op needs rewriting into Python syntax.

Overrides:
- ``_special_unary`` / ``_special_binary``: skip the ``V.kernel.headers``
  dependency (a kernel that calls a c10 special function takes the c10/metal
  headers, ``c10_helpers``).
- ``exp`` / ``truediv``: under the kernel's ``fast_math`` setting, take
  ``metal::fast::exp`` and ``metal::fast::divide``, the operations the Triton
  backend makes approximate under the same setting.
- ``exp2``: Metal's own ``exp2`` (``metal::fast::exp2`` under ``fast_math``).
  Inductor's MPS overrides have none, so it fell back to
  ``exp(x * log(2))``: a multiply more per element (online-softmax
  attention takes one per score), and the rounding of ``x * log(2)``
  scaled by ``x`` into the result.
- ``log2``: under ``fast_math``, ``metal::fast::log2`` (otherwise
  Inductor's precise ``log(x)`` times ``1 / log(2)``).  ``log`` stays
  precise: ``expm1``'s formula below needs an accurate log.
- ``log1p`` / ``expm1``: Inductor's MPS overrides before pytorch#201580 have
  neither, so they would fall back to ``log(1 + x)`` and ``exp(x) - 1``, which
  lose every digit of a small ``x`` (``log1p(1e-8)`` is 0); later ones still
  take ``exp(x) - 1`` for ``|x| >= 0.1``.  log1p takes c10's accurate
  function, as torch's MPS kernels do; expm1 Kahan's formula.
- ``copysign``: the shading language's own ``metal::copysign``, in the text
  that Inductor's MPS overrides have for it.  Those of PyTorch 2.13 and 2.14
  have none, and the float floor division's Metal form
  (``inductor_lowering_extra``, eager's ``c10::metal::div_floor``) calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.codegen.mps import MetalOverrides as _InductorMetalOverrides
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from ..compile_environment import CompileEnvironment
from ..inductor_lowering import _is_plain_true_division

if TYPE_CHECKING:
    from torch._inductor.codegen.common import CSEVariable


class MetalOverrides(_InductorMetalOverrides):
    """Helion Metal op overrides.

    Inherits all expression generation from Inductor's MetalOverrides.
    """

    def _special_unary(self, a: object, name: str) -> str:
        # Skip V.kernel.headers.add(): the kernel takes the c10/metal headers
        # for the call (``c10_helpers``).
        return f"c10::metal::{name}({a})"

    def _special_binary(self, a: object, b: object, name: str) -> str:
        return f"c10::metal::{name}({a}, {b})"

    @staticmethod
    def exp(x: CSEVariable) -> str:
        if CompileEnvironment.current().settings.fast_math:
            return f"metal::fast::exp({x})"
        return _InductorMetalOverrides.exp(x)

    # log2 takes str, as Inductor's decomposition it overrides declares.
    @staticmethod
    def log2(x: str) -> str:
        if CompileEnvironment.current().settings.fast_math:
            return f"metal::fast::log2({x})"
        return _InductorMetalOverrides.log2(x)

    @staticmethod
    def exp2(x: CSEVariable | str) -> str:
        if CompileEnvironment.current().settings.fast_math:
            return f"metal::fast::exp2({x})"
        return f"metal::precise::exp2({x})"

    # log1p and expm1 take str | CSEVariable: Inductor's MetalOverrides declares
    # them on CSEVariable from pytorch#201580 on; before that, they come from
    # the base class, whose argument type is str.  The override accepts both.
    @staticmethod
    def log1p(x: CSEVariable | str) -> str:
        return f"c10::metal::log1p(static_cast<float>({x}))"

    @staticmethod
    def expm1(x: CSEVariable | str) -> str:
        # Kahan's expm1: (e^x - 1) * (x / log(e^x)) cancels the rounding error
        # of e^x, to a few ulp; x / log(e^x) is near 1, so the product only
        # overflows where e^x - 1 does.  Not c10::metal::expm1f, whose
        # argument reduction drops the low half of log(2): about 50-70 ulp off
        # at |x| > log(2) / 2.
        xf = ops.to_dtype(x, torch.float32)
        one = ops.constant(1.0, torch.float32)
        u = ops.exp(xf)
        um1 = ops.sub(u, one)
        result = ops.mul(um1, ops.truediv(xf, ops.log(u)))
        result = ops.where(ops.isinf(u), u, result)
        minus_one = ops.constant(-1.0, torch.float32)
        result = ops.where(ops.eq(um1, minus_one), um1, result)
        return ops.where(ops.eq(u, one), xf, result)

    @staticmethod
    def copysign(a: CSEVariable | str, b: CSEVariable | str) -> str:
        # A builtin of the Metal shading language.  The operands take their
        # common type, as in the text of the overrides that have the op.
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"metal::copysign({typecast_a}, {typecast_b})"

    @staticmethod
    def truediv(a: object, b: object) -> str:
        env = CompileEnvironment.current()
        node = V.current_node
        if not env.settings.fast_math or not _is_plain_true_division(node):
            return _InductorMetalOverrides.truediv(a, b)
        quotient = (
            f"metal::fast::divide(static_cast<float>({a}), static_cast<float>({b}))"
        )
        dtype = node.meta["val"].dtype
        if dtype == torch.float32:
            return quotient
        # MSL never converts float to bfloat implicitly, so a 16-bit quotient
        # is rounded back to its dtype here, as torch rounds it.
        return f"static_cast<{env.backend.dtype_str(dtype)}>({quotient})"


# Inductor binds erf, lgamma, the Bessel functions, ... to its own
# ``_special_unary`` / ``_special_binary`` with ``functools.partialmethod`` when
# its module loads, so the overrides above take effect only once the ops are
# bound again on this class.
MetalOverrides._initialize_special_ops()
