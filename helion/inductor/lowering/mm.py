"""helion.inductor's lowerings of aten.mm and aten.bmm, which follow the
backend's plan (HelionChoices.transpose_matmul() and the other matmul questions):
a transposed product and aligned copies of operands."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import make_pointwise
from torch._inductor.lowering import user_lowerings
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from .. import config as helion_config
from ..choices import PADDED_PRODUCT
from ..choices import HelionChoices
from ..choices import align_matrix_rows
from ..choices import realize_repeated_vector
from ..support import HALF_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

aten = torch.ops.aten

ADDMM = (aten.addmm.default, aten.baddbmm.default)


def _rounded_to_dtype(value: ir.IRNode, dtype: torch.dtype) -> Any:  # noqa: ANN401
    return make_pointwise(
        lambda x: ops.to_dtype(ops.to_dtype(x, dtype, use_compute_types=False), dtype),
        override_return_dtype=dtype,
    )(value)


def _sum_over_k(mat1: ir.IRNode, mat2: ir.IRNode, dtype: torch.dtype) -> Any:  # noqa: ANN401
    """Lower the product of one row or one column as the reduction it is.

        torch.mm(x, w.T)  # [1, 2048] and [1000, 2048], bf16

        for tile_x in hl.tile(1000):
            tmp0 = in0[:].to(torch.float32)
            tmp1 = in1[tile_x, :].to(torch.float32)
            tmp2 = tmp0 * tmp1
            tmp3 = torch.sum(tmp2, -1)
            out0[tile_x] = tmp3.to(torch.bfloat16)

    A dot would run on tensor core tiles with one row of 64 in use. Those tiles
    have 128 columns, so that eight SMs read all of w. Here each SM reads a part.
    The sum also takes any transform of x and w and a bias. With two of these a dot
    of one row has no tensor core tile.
    """
    k = len(mat1.get_size()) - 1
    m, n = mat1.get_size()[-2], mat2.get_size()[-1]
    if m == 1:
        realize_repeated_vector(mat1, int(n))
    else:
        realize_repeated_vector(mat2, int(m))
    half = mat1.get_dtype()
    if half != torch.float32:
        # Round both operands, as eager and a dot do. Under BF16 autocast,
        # F.linear(x, w) of [[1.00390625, 1.0]] and [[1.0, -1.0]] is 0. Without
        # this the kernel sums the fp32 values,
        #     tmp0 = in0[:]
        #     tmp1 = in1[tile_x, :]
        #     tmp2 = tmp0 * tmp1
        # and gives 0.00390625. A load in bf16 is not rounded again
        # (HelionCSEProxy.to_dtype()).
        mat1, mat2 = _rounded_to_dtype(mat1, half), _rounded_to_dtype(mat2, half)
    a = lowerings[aten.unsqueeze](mat1, -1)
    b = lowerings[aten.unsqueeze](mat2, k - 1)
    if half != torch.float32:
        convert = lowerings[torch.ops.prims.convert_element_type]
        a, b = convert(a, torch.float32), convert(b, torch.float32)
    out = lowerings[aten.sum](lowerings[aten.mul](a, b), [k])
    if k == 2:
        # In bmm(q, k.view(196, 48, 64).transpose(0, 1).mT).softmax(-1) the
        # columns of k are farther apart than its batches. Inductor would write
        # the sums in that order, and softmax would read a row with a stride:
        #     buf0 = empty_strided_cuda((48, 1, 196), (1, 9408, 48), ...)
        out = ir.ExternKernel.require_stride_order(out, [2, 1, 0])
    return out if dtype == torch.float32 else _rounded_to_dtype(out, dtype)


def _register_product(
    packet: torch._ops.OpOverloadPacket,
    lower_default: Callable[..., Any],
) -> None:
    """Keep the output rounding of mm and bmm when K=1. Inductor drops
    the reduction, so a consumer may inline the FP32 multiply. With FP16
    inputs of 400, torch.isinf(a @ b) needs

        tmp = (x * y).to(torch.float16).to(torch.float32)
        out = torch.isinf(tmp)

    since torch.isinf(x * y) sees the finite FP32 product 160000. Ask
    the lowering for the result dtype, including explicit out_dtype.
    """

    def wrap(
        op: torch._ops.OpOverload, previous: Callable[..., Any] | None
    ) -> Callable[..., Any]:
        def lower(mat1: ir.IRNode, mat2: ir.IRNode, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if (
                isinstance(V.choices, HelionChoices)
                and inductor_config.cuda_backend == "helion"
                and mat1.get_device_or_error().type == "cuda"
                and V.choices.sums_matmul(mat1, mat2)
            ):
                dtype = args[0] if args else kwargs.get("out_dtype")
                return _sum_over_k(mat1, mat2, dtype or mat1.get_dtype())
            if previous is not None:
                result = previous(mat1, mat2, *args, **kwargs)
                if result is not None:
                    return result
            rounds = mat1.get_size()[-1] == 1 and mat1.get_dtype() in (
                torch.float16,
                torch.bfloat16,
            )
            if (
                isinstance(V.choices, HelionChoices)
                and inductor_config.cuda_backend == "helion"
                and mat1.get_device_or_error().type == "cuda"
                and helion_config.backend == "cute"
                and rounds
                and V.choices.use_native_matmul(mat1, mat2)
            ):
                product = lowerings[op](mat1, mat2, *args, **kwargs)
                if product.get_dtype() == mat1.get_dtype():
                    return _rounded_to_dtype(product, product.get_dtype())
                return product
            return None

        lower._helion_matmul = True  # pyrefly: ignore [missing-attribute]
        return lower

    user_lowerings[packet.default] = wrap(packet.default, lower_default)
    user_lowerings[packet.dtype] = wrap(packet.dtype, user_lowerings.get(packet.dtype))


def register_mm() -> None:
    """Lower mat1 @ mat2 as the backend's plan asks (HelionChoices), else as
    before: the user_lowerings entry this replaces, a user's, or Inductor's
    own lowering. The transposed product writes an N-contiguous inner buffer,
    whose transpose is the row-major result itself:

        buf0 = empty_strided_cuda((1024, 16384), (1, 1024), torch.bfloat16)
        helion_fused_mm_0(reinterpret_tensor(arg1_1, (1024, 4096), (4096, 1), 0),
                          reinterpret_tensor(arg0_1, (4096, 16384), (1, 4096), 0),
                          buf0)  # permute(mm(b.T, a.T))
        return (reinterpret_tensor(buf0, (16384, 1024), (1024, 1), 0), )
    """
    previous: Callable[..., Any] | None = user_lowerings.get(aten.mm.default)
    if getattr(previous, "_helion_matmul", False):
        return  # registered already

    def lower_as_given(mat1: ir.IRNode, mat2: ir.IRNode) -> Any:  # noqa: ANN401
        # (a user's lowering that declines would leave Inductor's own lowering
        # the original operands, not these)
        result = None if previous is None else previous(mat1, mat2)
        return lowerings[aten.mm](mat1, mat2) if result is None else result

    def lower_mm(mat1: ir.IRNode, mat2: ir.IRNode) -> Any:  # noqa: ANN401
        choices = V.choices
        if not isinstance(choices, HelionChoices):
            return None if previous is None else previous(mat1, mat2)
        staged = False
        for operand in (0, 1):
            row_stride = choices.stage_matmul_operand(mat1, mat2, operand)
            if row_stride is None:
                continue
            strides = [row_stride, 1] if operand == 0 else [1, row_stride]
            mat = (mat1, mat2)[operand]
            if [int(stride) for stride in mat.get_stride()] == strides:
                # rows that line up from a base that does not (a view at an odd
                # offset), which require_exact_strides() would keep
                mat = ir.ExternKernel.copy_input(mat)
            mat = ir.ExternKernel.require_exact_strides(mat, strides)
            if operand == 0:
                mat1 = mat
            else:
                mat2 = mat
            staged = True
        if choices.transpose_matmul(mat1, mat2):
            permute = lowerings[aten.permute]
            product = lowerings[aten.mm](permute(mat2, [1, 0]), permute(mat1, [1, 0]))
            product.realize()
            # GraphLowering constrains only the order of a returned
            # view. Keep the requested row spacing on the inner dot:
            #   buf0 = empty_strided_cuda((2047, 2560), (1, 2048), ...)
            #   return (reinterpret_tensor(buf0, (2560, 2047), (2048, 1), 0),)
            strides = V.graph.user_visible_output_strides.get(V.graph.current_node)
            if (
                strides is not None
                and len(strides) == 2
                and all(isinstance(s, int) for s in strides)
                and strides[1] == 1
                and strides[0] > int(mat2.get_size()[-1])
                and not inductor_config.strict_output_strides
            ):
                product = ir.ExternKernel.require_exact_strides(
                    product, [1, strides[0]]
                )
            else:
                product = ir.ExternKernel.require_stride_order(product, [0, 1])
            return permute(product, [1, 0])
        if choices.copy_matmul_b(mat1, mat2):
            mat2 = ir.ExternKernel.require_stride_order(mat2, [0, 1])
            return lower_as_given(mat1, mat2)
        alignment = choices.matmul_output_alignment(mat1, mat2)
        if staged or alignment > 1:
            product = lower_as_given(mat1, mat2)
            if alignment > 1:
                product.realize()
                align_matrix_rows(product, alignment)
            return product
        return None if previous is None else previous(mat1, mat2)

    _register_product(aten.mm, lower_mm)


def _padded_product(
    multiply: Callable[..., Any], mat1: ir.IRNode, mat2: ir.IRNode
) -> ir.IRNode:
    """The rows and columns of an FP32 product that mat1 and mat2 keep of theirs.

    tcgen05 has no tile for [103, 3] outputs. The dot stores the [104, 8] of
    the padded copies, and another kernel adds the bias without a mask:

        for tile_y, tile_x in hl.tile([103, 3]):
            tmp0 = in0[tile_x].to(torch.float32)
            tmp1 = in1[tile_y, tile_x]
            tmp2 = tmp0 + tmp1
            out0[tile_y, tile_x] = tmp2.to(torch.bfloat16)
    """
    rows, columns = mat1.get_size()[-2], mat2.get_size()[-1]
    args = cast("tuple[torch.fx.Node, ...]", V.graph.current_node.args[-2:])
    # An operand without padding may be a view that the program itself takes.
    whole = [
        ir.TensorBox(mat.unwrap_view()) if arg.meta.get(PADDED_PRODUCT) else mat
        for arg, mat in zip(args, (mat1, mat2), strict=True)
    ]
    product = multiply(*whole, torch.float32)
    for dim, size in ((-2, rows), (-1, columns)):
        product = lowerings[aten.slice](product, dim, 0, size)
    return product


def lowering_of_addmm(
    op: torch._ops.OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Round the program's addmm once, after the bias, as eager does with a
    vector bias and Inductor's templates do with any:

        product = torch.mm(a, b, out_dtype=torch.float32)
        h = (bias.float() + product).to(a.dtype)

    Inductor writes a dot of the operands' dtype and an add, which it inlines
    into whatever reads the addmm. In addmm(bias, a, b).softmax(-1) the kernel
    of the dot then stores the rounded product, and the next one adds the bias:

        out0[tile_y, tile_x] = acc.to(torch.bfloat16)

        tmp2 = in0[:].to(torch.float32) + in_out0[tile_x, :].to(torch.float32)

    acc = 256.5 and bias = -256 give 0 there and 0.5 in eager. With an fp32 dot
    and a buffer for `h`, the first kernel adds the bias and rounds `h`:

        tmp3 = in2[tile_x].to(torch.float32) + acc
        out0[tile_y, tile_x] = tmp3.to(torch.bfloat16)

    A kernel that computes `h` and all of its readers does not store it."""
    multiply = lowerings[aten.mm if op is aten.addmm.default else aten.bmm]
    convert = lowerings[torch.ops.prims.convert_element_type]

    def lower(
        inp: ir.IRNode,
        mat1: ir.IRNode,
        mat2: ir.IRNode,
        *,
        beta: float = 1,
        alpha: float = 1,
    ) -> Any:  # noqa: ANN401
        if replaced is not None:
            out = replaced(inp, mat1, mat2, beta=beta, alpha=alpha)
            if out is not None:
                return out
        # Inductor also writes a @ b + r, which eager rounds twice, as an
        # addmm. That one keeps the target of the add.
        rounds = (
            V.graph.current_node.meta.get("original_aten") is op
            and mat1.get_dtype() in HALF_DTYPES
            and beta
        )
        if not (
            isinstance(V.choices, HelionChoices)
            and inductor_config.cuda_backend == "helion"
            and mat1.get_device_or_error().type == "cuda"
            and alpha
        ):
            return None
        sums = V.choices.sums_matmul(mat1, mat2)
        if not sums and not (rounds and V.choices.use_native_matmul(mat1, mat2)):
            return None
        if not rounds:
            # Inductor's own lowering calls lowerings[aten.mm], which knows
            # nothing of _sum_over_k(). Without a bias, eager rounds the scaled
            # sum once: 0.25 * (400 * 400) fits FP16, and 400 * 400 does not.
            dtype = mat1.get_dtype()
            product = _sum_over_k(mat1, mat2, dtype if beta else torch.float32)
            if alpha != 1:
                product = lowerings[aten.mul](alpha, product)
            if beta == 0:
                if dtype != torch.float32:
                    product = _rounded_to_dtype(product, dtype)
                return product
            if beta != 1:
                inp = lowerings[aten.mul](beta, inp)
            return lowerings[aten.add](inp, product)
        leaves_bias = False
        if sums:
            product = _sum_over_k(mat1, mat2, torch.float32)
        else:
            if helion_config.backend == "cute":
                V.choices.realize_addmm_bias(inp, mat1, mat2)
                leaves_bias = V.choices.leave_addmm_bias(inp, mat1, mat2)
            if V.graph.current_node.meta.get(PADDED_PRODUCT):
                product = _padded_product(multiply, mat1, mat2)
            else:
                product = multiply(mat1, mat2, torch.float32)
        if alpha != 1:
            product = lowerings[aten.mul](alpha, product)
        inp = convert(inp, torch.float32)
        if beta != 1:
            inp = lowerings[aten.mul](beta, inp)
        out = convert(lowerings[aten.add](inp, product), mat1.get_dtype())
        if leaves_bias:
            # The readers add the bias to an fp32 product:
            #     tmp3 = in3[tile_y].to(torch.float32) + in2[tile_y]
            return out
        out.realize()
        # For return z.float().sum(-2), z.mT, Inductor marks z as
        # dislike_padding, but the sum can freeze its layout first.
        # Fix the base while that mark still applies, so the view uses
        # (3832, 1, 4) instead of a padded batch stride of 3840. Direct
        # outputs get their requested strides from GraphLowering.
        node = V.graph.current_node
        if (
            node.meta.get("dislike_padding")
            and node not in V.graph.user_visible_output_strides
        ):
            out.freeze_layout()
        else:
            align_matrix_rows(out, V.choices.matmul_output_alignment(mat1, mat2))
        return out

    return lower


def register_bmm() -> None:
    """Lower torch.bmm(mat1, mat2) as (mat2.mT @ mat1.mT).mT where
    HelionChoices.transpose_bmm() says so, into an N-contiguous inner buffer as
    register_mm() does, else as before."""
    previous: Callable[..., Any] | None = user_lowerings.get(aten.bmm.default)
    if getattr(previous, "_helion_matmul", False):
        return  # registered already

    def lower_bmm(mat1: ir.IRNode, mat2: ir.IRNode) -> Any:  # noqa: ANN401
        choices = V.choices
        if isinstance(choices, HelionChoices) and choices.transpose_bmm(mat1, mat2):
            permute = lowerings[aten.permute]
            product = lowerings[aten.bmm](
                permute(mat2, [0, 2, 1]), permute(mat1, [0, 2, 1])
            )
            product.realize()
            product = ir.ExternKernel.require_stride_order(product, [2, 0, 1])
            return permute(product, [0, 2, 1])
        if previous is not None:
            result = previous(mat1, mat2)
            if result is not None:
                return result
        if isinstance(choices, HelionChoices):
            alignment = choices.matmul_output_alignment(mat1, mat2)
            if alignment > 1:
                result = lowerings[aten.bmm](mat1, mat2)
                result.realize()
                align_matrix_rows(result, alignment)
                return result
        return None

    _register_product(aten.bmm, lower_bmm)
