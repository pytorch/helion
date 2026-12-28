from __future__ import annotations


def select_aux_copy_layout(
    epi_m: int, epi_n: int, dtype_bits: int, max_copy_bits: int = 128
) -> tuple[int, int, int]:
    """Select an exact, all-lane SIMT copy tile for one epilogue subtile.

    Return (M threads, N threads, contiguous values per thread). Prefer the
    existing 128-bit vector and eight N threads whenever they fit. Smaller
    subtiles may require fewer N threads or a narrower vector; never let CuTe
    partition a copy tile larger than its source/destination subtile.
    ``max_copy_bits`` caps the vector at what the source pointer's alignment
    holds (CuTe verifies the copy atom's width against it).

    A vector load reads adjacent memory. The columns of ``c.T`` are a stride
    apart there, so its caller caps the vector at one value.

    This pure helper runs at CuTe compile time on the actual epilogue extents,
    not the enclosing MMA tile. The 32 participating lanes must each own an
    equal, nonempty rectangular partition because all arrive on the pipeline.
    """
    if epi_m <= 0 or epi_n <= 0:
        raise ValueError("SIMT AUX copy requires positive epilogue extents")
    if dtype_bits <= 0 or dtype_bits > 128 or dtype_bits & (dtype_bits - 1):
        raise ValueError("SIMT AUX copy requires a power-of-two element bit width")
    if max_copy_bits < dtype_bits or max_copy_bits & (max_copy_bits - 1):
        raise ValueError(
            "SIMT AUX copy requires a power-of-two vector of at least one element"
        )
    values = min(128, max_copy_bits) // dtype_bits
    while values:
        for n_threads in (8, 4, 2, 1, 16, 32):
            m_threads = 32 // n_threads
            if epi_m % m_threads == 0 and epi_n % (n_threads * values) == 0:
                return m_threads, n_threads, values
        values //= 2
    raise ValueError("Epilogue subtile has no exact all-32-lane SIMT AUX copy layout")


def launch_row_copy_bits(
    tile: object, dtype_bits: int, runtime_copy_bits: int = 128
) -> int:
    """The widest copy vector, in bits, for contiguous rows of the launch
    tensor's ``tile``, asked of CuTe when it compiles the kernel.

    A tile whose layout CuTe holds statically (the wrapper bakes the
    tensors' shapes where M, N and K are all multiples of their block:
    ``launch_descriptor.wrapper_plan_bakes_tensor_shapes``) has its copy
    atom verified against the pointer of a row: the tile's pointer carries
    the base alignment, and a row pitch that is no multiple of it lowers
    the rows' alignment to its own. A tile with a runtime layout (a partial
    tile or a K tail) is copied without that check, at ``runtime_copy_bits``:
    the full 128 bits where the caller holds the operand's rows contiguous
    at every launch of the compiled kernel, one element where it does not.
    """
    stride = tile.stride  # type: ignore[attr-defined]
    if type(stride[-1]) is int and stride[-1] != 1:
        return dtype_bits
    if any(type(extent) is not int for extent in stride):
        return runtime_copy_bits
    alignment = tile.iterator.alignment  # type: ignore[attr-defined]
    for outer in stride[:-1]:
        pitch = outer * dtype_bits // 8
        if pitch % alignment:
            alignment = min(alignment, pitch & -pitch)
    return max(dtype_bits, min(128, alignment * 8))
