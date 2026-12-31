from __future__ import annotations

from itertools import zip_longest

import torch

from .. import exc
from .._compat import min_dot_size
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.compile_environment import _to_sympy
from .._compiler.compile_environment import format_shape
from .._compiler.compile_environment import shape_env_var_hints
from .._compiler.matmul_utils import _compute_out_dtype
from .._utils import next_power_of_2
from ..autotuner.config_spec import MatmulFact
from . import _decorators

MATMUL_FACT_ID_META = "helion_matmul_fact_id"
MATMUL_DIM_BLOCK_IDS_META = "helion_matmul_dim_block_ids"


def _static_dim_value(env: CompileEnvironment, size: int | torch.SymInt) -> int | None:
    if isinstance(size, int):
        return size
    expr = _to_sympy(size)
    expr = env.specialize_expr(env.shape_env.replace(expr))
    if expr.free_symbols:
        if not env.settings.static_shapes:
            return None
        expr = expr.xreplace(shape_env_var_hints(env.shape_env))
    if expr.free_symbols:
        return None
    return int(expr)


def _dot_result_shape(
    mat1: torch.Tensor, mat2: torch.Tensor
) -> list[int | torch.SymInt]:
    """Return the broadcasted ``[..., M, N]`` result shape for ``hl.dot``."""
    batch_shape = torch.broadcast_shapes(mat1.shape[:-2], mat2.shape[:-2])
    return [*batch_shape, mat1.shape[-2], mat2.shape[-1]]


@_decorators.api(is_device_only=True)
def dot(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Performs a matrix multiplication of tensors with support for multiple dtypes.

    This operation performs matrix multiplication with inputs of various dtypes including
    float16, bfloat16, float32, int8, and FP8 formats (e4m3fn, e5m2). The computation is
    performed with appropriate precision based on the input dtypes. On Pallas,
    a packed E2M1 RHS may use ``torch.float4_e2m1fn_x2``.

    Args:
        mat1: First matrix (2D or 3D tensor of torch.float16, torch.bfloat16, torch.float32, torch.int8, torch.float8_e4m3fn, or torch.float8_e5m2)
        mat2: Second matrix (2D or 3D tensor of torch.float16, torch.bfloat16, torch.float32, torch.int8, torch.float8_e4m3fn, or torch.float8_e5m2)
        acc: The accumulator tensor (2D or 3D tensor of torch.float16, torch.float32, or torch.int32).
             If not None, the result is added to this tensor.
             If None, a new tensor is created with appropriate dtype based on inputs.
        out_dtype: Optional dtype that controls the output type of the multiplication prior
            to any accumulation. This maps directly to the Triton ``tl.dot`` ``out_dtype``
            argument and overrides the default dtype below when provided. Beside a
            float16 acc, leave it out: Triton, Gluon and TileIR then add up in float32 in
            the simplest kernels, such as
            ``for k in hl.tile(K): acc = hl.dot(a[i, k], b[k, j], acc=acc)`` with two
            float16 tensors ``a`` and ``b``. In others the sum can be rounded on the way,
            and overflow before a result that float16 holds: for example where the
            program gives K's tile a size, registers a tunable or a block size, or
            multiplies two tiles of one tensor
            (KNOWN_GAPS.md, 16-bit-sum-of-matmuls-rounded-on-the-way).

    Returns:
        Result of matrix multiplication. If acc is provided, returns acc + (mat1 @ mat2).
        Otherwise returns (mat1 @ mat2) in float32, or in int32 when an input is int8,
        unless out_dtype is given.

    Example:
        >>> # FP8 example
        >>> a = torch.randn(32, 64, device="cuda").to(torch.float8_e4m3fn)
        >>> b = torch.randn(64, 128, device="cuda").to(torch.float8_e4m3fn)
        >>> c = torch.zeros(32, 128, device="cuda", dtype=torch.float32)
        >>> result = hl.dot(a, b, acc=c)  # result is c + (a @ b)

        >>> # Float16 example
        >>> a = torch.randn(32, 64, device="cuda", dtype=torch.float16)
        >>> b = torch.randn(64, 128, device="cuda", dtype=torch.float16)
        >>> result = hl.dot(a, b)  # result dtype will be torch.float32

        >>> # Int8 example
        >>> a = torch.randint(-128, 127, (32, 64), device="cuda", dtype=torch.int8)
        >>> b = torch.randint(-128, 127, (64, 128), device="cuda", dtype=torch.int8)
        >>> acc = torch.zeros(32, 128, device="cuda", dtype=torch.int32)
        >>> result = hl.dot(a, b, acc=acc)  # int8 x int8 -> int32
    """
    raise exc.NotInsideKernel


@_decorators.prepare_args(dot)
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.dtype | None]:
    # Define supported dtypes
    supported_dtypes = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    )
    if CompileEnvironment.current().backend_name == "pallas":
        supported_dtypes += (torch.float4_e2m1fn_x2,)

    # Validate input types
    if mat1.dtype not in supported_dtypes:
        raise TypeError(
            f"hl.dot: mat1 must be one of {[str(d) for d in supported_dtypes]}, got {mat1.dtype}"
        )
    if mat2.dtype not in supported_dtypes:
        raise TypeError(
            f"hl.dot: mat2 must be one of {[str(d) for d in supported_dtypes]}, got {mat2.dtype}"
        )

    # Validate shapes for matrix multiplication
    if mat1.ndim not in (2, 3):
        raise ValueError(f"hl.dot: mat1 must be 2D or 3D tensor, got {mat1.ndim}D")
    if mat2.ndim not in (2, 3):
        raise ValueError(f"hl.dot: mat2 must be 2D or 3D tensor, got {mat2.ndim}D")

    # Check matrix multiplication compatibility
    if mat1.shape[-1] != mat2.shape[-2]:
        raise ValueError(
            f"hl.dot: incompatible matrix dimensions for multiplication: "
            f"{mat1.shape} @ {mat2.shape}"
        )

    # Check batch dimension compatibility (broadcastable or matching) if any input is 3D
    if mat1.ndim == 3 or mat2.ndim == 3:
        batch_shape_1 = mat1.shape[:-2] if mat1.ndim > 2 else ()
        batch_shape_2 = mat2.shape[:-2] if mat2.ndim > 2 else ()

        for lhs_dim, rhs_dim in zip_longest(
            reversed(batch_shape_1), reversed(batch_shape_2), fillvalue=1
        ):
            # Allow broadcasting with 1
            if str(lhs_dim) == "1" or str(rhs_dim) == "1":
                continue
            # Check if dimensions match
            if str(lhs_dim) != str(rhs_dim):
                raise exc.DotBatchDimensionMismatch(
                    lhs=format_shape(batch_shape_1),
                    rhs=format_shape(batch_shape_2),
                )

    if out_dtype is not None and not isinstance(out_dtype, torch.dtype):
        raise TypeError(
            f"hl.dot: out_dtype must be a torch.dtype or None, got {type(out_dtype)}"
        )

    # Validate accumulator if provided
    if acc is not None:
        # Allow int32 accumulator for int8 inputs
        valid_acc_dtypes = (torch.float16, torch.float32, torch.int32)
        if acc.dtype not in valid_acc_dtypes:
            raise TypeError(
                f"hl.dot: acc must be one of {[str(d) for d in valid_acc_dtypes]}, got {acc.dtype}"
            )

        # Check int8 inputs require int32 accumulator
        if mat1.dtype == torch.int8 or mat2.dtype == torch.int8:
            if acc.dtype != torch.int32:
                raise TypeError(
                    f"hl.dot: int8 inputs require int32 accumulator, got {acc.dtype}"
                )

        # Check accumulator shape compatibility
        expected_shape = _dot_result_shape(mat1, mat2)

        if acc.ndim not in (2, 3):
            raise ValueError(f"hl.dot: acc must be 2D or 3D tensor, got {acc.ndim}D")

        if list(acc.shape) != expected_shape:
            raise ValueError(
                f"hl.dot: acc shape {list(acc.shape)} incompatible with result shape {expected_shape}"
            )

    # Apply min-dot-size constraints so autotuning cannot select an invalid tile.
    # Leading-passthrough tcgen05 search is intentionally not inferred from rank:
    # the DeviceIR post-pass opens it only after the same structural analyzer
    # used by codegen accepts the operands.
    enforce_dot_requirements(mat1, mat2)

    return (mat1, mat2, acc, out_dtype)


def _dot_dimensions(
    lhs: torch.Tensor, rhs: torch.Tensor, k_packing: tuple[int, int] = (1, 1)
) -> tuple[int | torch.SymInt, int | torch.SymInt, int | torch.SymInt]:
    """Return the M, N, and K problem extents for a dot (K as ``lhs`` stores it;
    ``k_packing``: each operand's elements per stored K position)."""
    m, k = lhs.shape[-2:]
    k2, n = rhs.shape[-2:]
    assert k * k_packing[0] == k2 * k_packing[1], (
        f"Mismatched K dimensions for dot: {k} vs {k2}"
    )
    return m, n, k


def _problem_extent(
    env: CompileEnvironment, size: int | torch.SymInt
) -> int | torch.SymInt | None:
    """Return the resolved problem extent represented by one tile dimension.

    ``AutoSize`` and ``None`` block sizes are deliberately unresolved: treating
    the tile symbol's current hint as a problem extent would record a false
    static ``MatmulFact``.
    """
    block_idx = env.get_block_id(size)
    if block_idx is not None:
        block_size = env.block_sizes[block_idx].size
        if isinstance(block_size, (int, torch.SymInt)):
            return block_size
        return None
    return size


def _static_problem_extent(
    env: CompileEnvironment, size: int | torch.SymInt
) -> int | None:
    problem_extent = _problem_extent(env, size)
    return None if problem_extent is None else _static_dim_value(env, problem_extent)


def enforce_dot_requirements(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    k_packing: tuple[int, int] = (1, 1),
    mma_dtypes: tuple[torch.dtype, torch.dtype] | None = None,
) -> int:
    """Record a matmul fact and apply backend-independent dot constraints
    (``mma_dtypes``: the operands' dtypes in the MMA, else their own)."""
    m, n, k = _dot_dimensions(lhs, rhs, k_packing)

    from ..autotuner.config_spec import SMALL_DIM_BLOCK_SIZE_OVERSHOOT

    env = CompileEnvironment.current()
    floor = min_dot_size(lhs.device, *(mma_dtypes or (lhs.dtype, rhs.dtype)))
    # The default config keeps min_dot_size; the search may go below it where
    # the backend's lowerings take smaller tiles.
    search = env.backend.min_dot_search_size(floor)
    # M and N are the output tile dims; K is the contraction loop.
    for shape, min_size, search_min, is_output_dim in zip(
        (m, n, k), floor, search, (True, True, False), strict=True
    ):
        block_idx = env.get_block_id(shape)
        if block_idx is not None:
            specs = env.config_spec.block_sizes
            spec = None  # for a block that no config sets
            if block_idx in specs.valid_block_ids():
                spec = specs.block_id_lookup(block_idx)
                # The search takes its own tiles, in spite of one registered size.
                spec.only_size = None
            if env.backend_name == "pallas" and spec is not None:
                # update_min requires a power of two. min(128, 20) is 20,
                # so use the same cap as adjust_block_size_constraints:
                # round the extent up to one covering tile (32 for 20).
                min_size = min(min_size, next_power_of_2(spec.size_hint))
            block = env.block_sizes[block_idx]
            block.update_min_block(min(search_min, min_size), allow_flattened=True)
            if search_min < min_size:
                # The search goes below min_dot_size: the default keeps it.
                block.update_default_floor(min_size)
            # Let the autotuner try output block sizes larger than a small matmul
            # dimension: masked rows/cols can map to a more efficient MMA tile
            # (on the backends whose lowerings pad such tiles).
            if (
                is_output_dim
                and env.backend.pads_small_matmul_dims
                and spec is not None
            ):
                spec.allow_overshoot(SMALL_DIM_BLOCK_SIZE_OVERSHOOT)

    fact_id = len(env.config_spec.matmul_facts)
    env.config_spec.matmul_facts.append(
        MatmulFact(
            lhs_ndim=lhs.ndim,
            rhs_ndim=rhs.ndim,
            m_block_id=env.get_block_id(m),
            n_block_id=env.get_block_id(n),
            k_block_id=env.get_block_id(k),
            static_m=_static_problem_extent(env, m),
            static_n=_static_problem_extent(env, n),
            static_k=_static_problem_extent(env, k),
            lhs_dtype=lhs.dtype,
            rhs_dtype=rhs.dtype,
        )
    )

    # The search keeps each leading axis of a rank-3 operand at one element, which
    # codegen squeezes before tl.dot. (tl.dot takes batches too, and an explicit
    # config can have them.)
    # Pallas uses jnp.dot_general and handles leading axes natively.
    if (lhs.ndim == 3 or rhs.ndim == 3) and env.backend_name != "pallas":
        leading_dims = []
        if lhs.ndim == 3:
            leading_dims.append(lhs.shape[0])
        if rhs.ndim == 3:
            leading_dims.append(rhs.shape[0])
        for leading_dim in leading_dims:
            block_idx = env.get_block_id(leading_dim)
            if block_idx is not None:
                env.block_sizes[block_idx].update_max_block(1)
    return fact_id


def dot_operand_indices(node: torch.fx.Node) -> tuple[int, int] | None:
    """Positions of an ``hl.dot``/``hl.dot_scaled`` node's two matrices among
    its args, or None for any other node."""
    if node.target is dot:
        return 0, 1
    if node.target is dot_scaled:
        return 0, 3
    return None


def _associate_latest_matmul_fact(node: torch.fx.Node, *_args: object) -> None:
    """Attach the fact created by prepare_args to this exact API node, and
    zero each operand's lanes past its K tile, which the products along K
    would otherwise sum (``remove_unnecessary_masking`` drops the masks an
    operand or its partner's zeros make redundant)."""
    from .._compiler.node_masking import apply_masking

    env = CompileEnvironment.current()

    def mask_along_k(mat: torch.fx.node.Argument, k_dim: int) -> torch.fx.Node:
        assert isinstance(mat, torch.fx.Node)
        # Only a tile's lanes can be masked; a K built otherwise (such as
        # an unpacked ``2 * block``) is zero-padded by its own loads.
        if env.resolve_block_id(mat.meta["val"].size(k_dim)) is None:
            return mat
        return apply_masking(mat, base_node=node, other=0)

    indices = dot_operand_indices(node)
    assert indices is not None
    lhs, rhs = indices
    args = [*node.args]
    args[lhs] = mask_along_k(args[lhs], -1)
    args[rhs] = mask_along_k(args[rhs], -2)
    node.args = tuple(args)
    facts = env.config_spec.matmul_facts
    fact_id = len(facts) - 1
    assert fact_id >= 0
    node.meta[MATMUL_FACT_ID_META] = fact_id
    fact = facts[fact_id]
    output_ndim = max(fact.lhs_ndim, fact.rhs_ndim)
    node.meta[MATMUL_DIM_BLOCK_IDS_META] = (
        *(None for _ in range(output_ndim - 2)),
        fact.m_block_id,
        fact.n_block_id,
    )


_decorators.post_create_proxy(dot)(_associate_latest_matmul_fact)


@_decorators.register_fake(dot)
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if acc is not None:
        # The result replaces acc: its own shape, so the tile sizes in its dims
        # are acc's, which a loop carry and the values beside it share.
        return acc.new_empty(acc.shape)

    result_shape = _dot_result_shape(mat1, mat2)
    # Determine output dtype using the helper function
    resolved_out_dtype = out_dtype or _compute_out_dtype(mat1.dtype, mat2.dtype)
    return torch.empty(result_shape, dtype=resolved_out_dtype, device=mat1.device)


@_decorators.ref(dot)
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if acc is not None and acc.dtype == torch.float16 and out_dtype is None:
        # In fp32, and rounded once. (cuBLAS can reject an fp32 product of fp16 factors:
        # RefModeTorchFunctionMode._handle_mm_with_bias.)
        with torch.autocast(mat1.device.type, enabled=False):
            product = torch.matmul(mat1.float(), mat2.float())
            return (acc.float() + product).to(acc.dtype)
    resolved_out_dtype = out_dtype or _compute_out_dtype(
        mat1.dtype, mat2.dtype, None if acc is None else acc.dtype
    )

    is_fp8 = mat1.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or mat2.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    )
    if is_fp8:
        # Use torch._scaled_mm for FP8 operations
        # Ensure column-major for second operand as required by torch._scaled_mm
        mat2_t = mat2.T.contiguous().T
        scale_a = torch.tensor(1.0, device=mat1.device)
        scale_b = torch.tensor(1.0, device=mat2.device)

        result = torch._scaled_mm(
            mat1,
            mat2_t,
            scale_a,
            scale_b,
            use_fast_accum=False,
            out_dtype=resolved_out_dtype,
        )
    else:
        # For non-FP8 tensors, use regular matmul
        if mat1.ndim == 3 or mat2.ndim == 3:
            mat1_batched = mat1 if mat1.ndim == 3 else mat1.unsqueeze(0)
            mat2_batched = mat2 if mat2.ndim == 3 else mat2.unsqueeze(0)
            batch = max(mat1_batched.shape[0], mat2_batched.shape[0])
            result = torch.bmm(
                mat1_batched.expand(batch, -1, -1),
                mat2_batched.expand(batch, -1, -1),
                out_dtype=resolved_out_dtype,
            )
        else:
            result = torch.mm(mat1, mat2, out_dtype=resolved_out_dtype)

    if acc is not None:
        return acc + result
    return result


VALID_SCALED_FORMATS = frozenset({"e2m1", "e4m3", "e5m2", "bf16", "fp16"})


@_decorators.api(is_device_only=True)
def dot_scaled(
    mat1: torch.Tensor,
    mat1_scale: torch.Tensor | None,
    mat1_format: str,
    mat2: torch.Tensor,
    mat2_scale: torch.Tensor | None,
    mat2_format: str,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Performs a block-scaled matrix multiplication using Triton's tl.dot_scaled.

    This operation performs matrix multiplication with block-scaled inputs in formats
    such as FP4 (e2m1), FP8 (e4m3, e5m2), BF16, and FP16. Each input tensor has an
    associated scale factor tensor and format string.

    Operands: an ``"e2m1"`` operand packs two K elements per byte, the low nibble
    first (``uint8`` or ``torch.float4_e2m1fn_x2``; mat1 ``[M, K // 2]``, mat2
    ``[K // 2, N]``). ``"e4m3"`` / ``"e5m2"`` operands are ``float8_e4m3fn`` /
    ``float8_e5m2`` tensors or their ``uint8`` bit patterns, ``"bf16"`` / ``"fp16"``
    operands ``bfloat16`` / ``float16`` tensors or their ``uint16`` bit patterns.

    Scales: one per group of ``K // scale.size(1)`` consecutive K elements of a row
    (mat1_scale ``[M, groups]``, mat2_scale ``[N, groups]``). ``uint8`` / ``int8``
    scales are E8M0 exponent bytes, the factor ``2 ** (byte - 127)``, except byte
    255, E8M0's NaN (as in ``float8_e8m0fnu`` storage). In reference mode, wider
    integer scales keep ``2 ** (v - 127)``, with no NaN (the compiled backends
    reject them or never see them). Floating-point scales (``float8_e8m0fnu``,
    ``float8_e4m3fn``) are the factor itself.
    ``float8_e4m3fn`` scales are unsigned (UE4M3): reference mode, the Gluon
    backend's decomposition and the native block-scaled MMAs ignore the sign bit,
    so a scale counts as its magnitude. Triton's own decomposition of
    ``tl.dot_scaled`` (targets and tiles without a native block-scaled MMA) reads
    a set sign bit as negative, so a scale with its sign bit set is unspecified on
    the compiled Triton backend (NVFP4 scales never carry it). Note that Triton's
    own interpreter (``TRITON_INTERPRET=1``, not Helion's reference mode) may
    decode scales differently (it can read every scale as an E8M0 exponent byte,
    ``float8_e4m3fn`` ones included), and that where Triton decomposes
    ``tl.dot_scaled`` (sm_90, and SM100 tiles its block-scaled MMA does not take)
    E8M0 byte 0 may read as 0.0 rather than ``2 ** -127``.
    The compiled Triton and Gluon backends take E8M0 scales as ``uint8`` bytes;
    ``float8_e8m0fnu`` scales are for reference mode and the CuTe backend's native
    block-scaled plans.

    Args:
        mat1: First matrix (2D tensor of packed data)
        mat1_scale: Scale factors for mat1 (2D tensor), or None for a bf16 / fp16 mat1
        mat1_format: Format string for mat1 (one of "e2m1", "e4m3", "e5m2", "bf16",
            "fp16")
        mat2: Second matrix (2D tensor of packed data)
        mat2_scale: Scale factors for mat2 (2D tensor), or None for a bf16 / fp16 mat2
        mat2_format: Format string for mat2 (one of "e2m1", "e4m3", "e5m2", "bf16",
            "fp16")
        acc: Optional accumulator tensor (2D, float32 or float16)
        out_dtype: Optional output dtype for the multiplication

    Returns:
        Result of block-scaled matrix multiplication.
    """
    raise exc.NotInsideKernel


@_decorators.prepare_args(dot_scaled)
def _(
    mat1: torch.Tensor,
    mat1_scale: torch.Tensor | None,
    mat1_format: str,
    mat2: torch.Tensor,
    mat2_scale: torch.Tensor | None,
    mat2_format: str,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    str,
    torch.Tensor,
    torch.Tensor | None,
    str,
    torch.Tensor | None,
    torch.dtype | None,
]:
    if mat1_format not in VALID_SCALED_FORMATS:
        raise ValueError(
            f"hl.dot_scaled: mat1_format must be one of {sorted(VALID_SCALED_FORMATS)}, "
            f"got '{mat1_format}'"
        )
    if mat2_format not in VALID_SCALED_FORMATS:
        raise ValueError(
            f"hl.dot_scaled: mat2_format must be one of {sorted(VALID_SCALED_FORMATS)}, "
            f"got '{mat2_format}'"
        )

    if mat1.ndim != 2:
        raise ValueError(f"hl.dot_scaled: mat1 must be a 2D tensor, got {mat1.ndim}D")
    if mat2.ndim != 2:
        raise ValueError(f"hl.dot_scaled: mat2 must be a 2D tensor, got {mat2.ndim}D")

    for name, scale, fmt in (
        ("mat1_scale", mat1_scale, mat1_format),
        ("mat2_scale", mat2_scale, mat2_format),
    ):
        if scale is None:
            if fmt not in ("bf16", "fp16"):
                raise ValueError(f"hl.dot_scaled: {name} is None for a {fmt} operand")
        elif scale.ndim != 2:
            raise ValueError(
                f"hl.dot_scaled: {name} must be a 2D tensor, got {scale.ndim}D"
            )

    if acc is not None:
        expected_shape = [mat1.shape[0], mat2.shape[-1]]
        if acc.ndim != 2:
            raise ValueError(f"hl.dot_scaled: acc must be a 2D tensor, got {acc.ndim}D")
        if list(acc.shape) != expected_shape:
            raise ValueError(
                f"hl.dot_scaled: acc shape {list(acc.shape)} incompatible with "
                f"result shape {expected_shape}"
            )
        valid_acc_dtypes = (torch.float16, torch.float32)
        if acc.dtype not in valid_acc_dtypes:
            raise TypeError(
                f"hl.dot_scaled: acc must be one of {[str(d) for d in valid_acc_dtypes]}, "
                f"got {acc.dtype}"
            )

    if out_dtype is not None and not isinstance(out_dtype, torch.dtype):
        raise TypeError(
            f"hl.dot_scaled: out_dtype must be a torch.dtype or None, got {type(out_dtype)}"
        )

    # Enforce minimum block sizes so autotuner picks valid configs. A packed
    # e2m1 operand stores two K elements per byte; beside a 16-bit operand an
    # 8-bit one is upcast for the MMA.
    packing = (2 if mat1_format == "e2m1" else 1, 2 if mat2_format == "e2m1" else 1)
    wide = max(mat1.dtype, mat2.dtype, key=lambda dtype: dtype.itemsize)
    enforce_dot_requirements(mat1, mat2, packing, (wide, wide))
    # K must be >= 32 because scale tensors have shape [dim, K // 32].
    env = CompileEnvironment.current()
    k_dim = mat1.shape[-1]
    k_block_idx = env.get_block_id(k_dim)
    if k_block_idx is not None:
        env.block_sizes[k_block_idx].update_min_block(32, allow_flattened=True)

    return (
        mat1,
        mat1_scale,
        mat1_format,
        mat2,
        mat2_scale,
        mat2_format,
        acc,
        out_dtype,
    )


@_decorators.register_fake(dot_scaled)
def _(
    mat1: torch.Tensor,
    mat1_scale: torch.Tensor | None,
    mat1_format: str,
    mat2: torch.Tensor,
    mat2_scale: torch.Tensor | None,
    mat2_format: str,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    result_shape = [mat1.shape[0], mat2.shape[-1]]
    if acc is not None:
        return acc.new_empty(result_shape)
    resolved_dtype = out_dtype or torch.float32
    return torch.empty(result_shape, dtype=resolved_dtype, device=mat1.device)


_decorators.post_create_proxy(dot_scaled)(_associate_latest_matmul_fact)


# The value of each E2M1 code (sign bit, then the magnitude code) and the float
# dtypes whose bit patterns an e4m3 / e5m2 / bf16 / fp16 operand may be stored as.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = _E2M1_MAGNITUDES + tuple(-value for value in _E2M1_MAGNITUDES)
_FORMAT_DTYPES = {
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}
_BIT_PATTERN_DTYPES = {
    "e4m3": torch.uint8,
    "e5m2": torch.uint8,
    "bf16": torch.uint16,
    "fp16": torch.uint16,
}


@_decorators.ref(dot_scaled)
def _(
    mat1: torch.Tensor,
    mat1_scale: torch.Tensor | None,
    mat1_format: str,
    mat2: torch.Tensor,
    mat2_scale: torch.Tensor | None,
    mat2_format: str,
    acc: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    def _dequant(
        data: torch.Tensor, scale: torch.Tensor | None, fmt: str
    ) -> torch.Tensor:
        """``data`` [rows, K] times its per-group ``scale`` [rows, groups], in float32
        (the operand and scale encodings of the ``hl.dot_scaled`` docstring)."""
        if fmt == "e2m1":
            packed = data.view(torch.uint8)
            nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
            table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=data.device)
            data_f32 = table[nibbles.long()]
        elif data.dtype == _BIT_PATTERN_DTYPES.get(fmt):
            data_f32 = data.view(_FORMAT_DTYPES[fmt]).to(torch.float32)
        else:
            data_f32 = data.to(torch.float32)
        if scale is None:
            return data_f32
        if scale.is_floating_point():
            # A floating-point scale (float8_e8m0fnu, float8_e4m3fn) is the factor;
            # E4M3 scales are UE4M3, so their sign bit is ignored.
            scale_f32 = scale.to(torch.float32)
            if scale.dtype == torch.float8_e4m3fn:
                scale_f32 = scale_f32.abs()
        elif scale.element_size() == 1:
            # E8M0 exponent bytes (uint8 or int8 storage) are the float8_e8m0fnu
            # values of the same bytes: byte 127 is 1.0, byte 0 is 2 ** -127, and
            # byte 255 is NaN.
            scale_f32 = scale.view(torch.float8_e8m0fnu).to(torch.float32)
        else:
            scale_f32 = torch.pow(2.0, scale.to(torch.float32) - 127.0)
        k_data = data_f32.shape[-1]
        k_scale = scale_f32.shape[-1]
        if k_scale < k_data:
            repeat_factor = k_data // k_scale
            scale_f32 = scale_f32.repeat_interleave(repeat_factor, dim=-1)
        return data_f32 * scale_f32

    # Scales run along K: mat1_scale is [M, K // group], mat2_scale [N, K // group].
    mat1_dequant = _dequant(mat1, mat1_scale, mat1_format)
    mat2_dequant = _dequant(mat2.T, mat2_scale, mat2_format).T

    result = torch.mm(mat1_dequant, mat2_dequant)
    resolved_dtype = out_dtype or torch.float32
    result = result.to(resolved_dtype)

    if acc is not None:
        return acc + result
    return result
