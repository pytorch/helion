"""The int8 operands of the register-MMA lowering (``cute_mma_dag`` warp mode).

Int8 dots run on ``mma.sync.m16n8k32.s32.s8.s8.s32`` with int32 fragments; an
int8 operand computed from a byte tile by a chain that is exact modulo 256 lane
by lane is rewritten four bytes at a time in registers (its tile holds the
source bytes, shared by every chain over them); an int32 tile reaches an fp32
operand through its own pass; a fixed-block loop whose block does not divide
its extent runs a masked last trip; fp32 operands under ``tf32x3`` run as
3xTF32; a one-trip nested ring spans its outer loop's iterations; and a TMA
ring may hand its slots back through per-slot mbarriers instead of a CTA
barrier every iteration (``cute_mma_dag_slot_release``).
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compat import target_device_capability
from helion._compiler.cute.exact_int8_products import _TARGETS
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_int8_kernels import nibble_linear
from helion._testing.cute_int8_kernels import nibble_linear_folded
from helion._testing.cute_int8_kernels import nibble_linear_zero_point
from helion._testing.cute_int8_kernels import nibble_operands
from helion._testing.cute_int8_kernels import nibble_reference
from helion._testing.cute_int8_kernels import nibble_zero_point_operands
from helion._testing.cute_int8_kernels import nibble_zero_point_reference
import helion.language as hl


def byte_chain_dot(
    a: torch.Tensor, q: torch.Tensor, chain: hl.constexpr
) -> torch.Tensor:
    """``a`` [M, K] int8 times ``chain(q)`` [N, K] (an int8 value of the
    uint8 tile), accumulated in int32 (exact in the fp32 output: K * 2**14
    stays below 2**24)."""
    m, k = a.size()
    n = q.size(0)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k, block_size=128):
            x = q[tile_n, tile_k]
            if chain == 0:
                w = ((x & 15).to(torch.int32) * 16 - 128).to(torch.int8)
            elif chain == 1:
                w = ((x >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
            elif chain == 2:
                w = (x ^ 85).to(torch.int8)
            elif chain == 3:
                w = ((x.to(torch.int32) + 3) * 4).to(torch.int8)
            elif chain == 4:
                w = (x.to(torch.int32) - 200).to(torch.int8)
            else:
                # A multiply by 3 has no four-lane form: the per-element pass.
                w = (x.to(torch.int32) * 3 - 7).to(torch.int8)
            acc = hl.dot(a[tile_m, tile_k], w.T, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.float32)
    return out


_CHAINS = {
    0: lambda x: (x & 15) * 16 - 128,
    1: lambda x: (x >> 4) * 16 - 128,
    2: lambda x: x ^ 85,
    3: lambda x: (x + 3) * 4,
    4: lambda x: x - 200,
    5: lambda x: x * 3 - 7,
}


def ragged_group_dot(
    group_sum: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """An fp32 dot over a group loop whose fixed block (16) does not divide
    the group count: ``group_sum`` [M, G] int32 against ``scale * (offset *
    16 + 128)`` [N, G]."""
    m = group_sum.size(0)
    n = scale.size(0)
    groups = hl.specialize(scale.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=scale.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered = scale[tile_n, tile_g].to(torch.float32) * (
                offset[tile_n, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc = hl.dot(asum, centered.T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


def int8_k_rows_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a`` [M, K] int8 times ``b`` [K, N] int8 (K along ``b``'s tile rows)."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(torch.float32)
    return out


def int8_k16_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """An int8 dot over a fixed K block of 16 (half an int8 MMA step)."""
    m, k = a.size()
    n = b.size(0)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k, block_size=16):
            acc = hl.dot(a[tile_m, tile_k], b[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.float32)
    return out


def _compile(fn, args, config, **settings):
    bound = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
        **settings,
    ).bind(args)
    with bound.env:
        normalized = bound.config_spec.normalized_config(helion.Config(**config))
    return bound.to_code(normalized), bound.compile_config(normalized)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    "block_sizes,warps,stages",
    [
        # One stage (the ring's own slot), two and three (the one-trip
        # nested ring spanning outer iterations), and eight warps.
        ([64, 64], 4, 1),
        ([64, 128], 4, 2),
        ([64, 64], 4, 3),
        ([128, 64], 8, 2),
    ],
)
def test_nibble_linear(block_sizes: list[int], warps: int, stages: int) -> None:
    args = nibble_operands(192, 384, 1024)
    code, fn = _compile(
        nibble_linear,
        args,
        {
            "block_sizes": block_sizes,
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": warps,
            "cute_mma_dag_stages": stages,
        },
    )
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    assert "mma_s8(" in code
    # The nibbles are unpacked four lanes at a time in registers (no
    # per-element byte unpack or repack) from one staged byte tile.
    assert "md_sw" in code and "pack_s8x4" not in code and "ldg_u8" not in code
    if stages > 1:
        # Iteration ``i``'s epilogue refills its own slot with ``i + stages``.
        assert re.search(rf"if md_i\d* \+ {stages} < ", code), code
    # Past 47 KB the operand buffer is dynamic shared memory (a larger static
    # array fails older drivers' PTX JIT); below, a static array.
    smem = re.search(r"md_smem = ([\w.]+)\(cutlass\.Uint8, (\d+),", code)
    assert smem is not None
    dynamic = smem.group(1) == "_helion_mma_dag.alloc_smem"
    assert dynamic == (int(smem.group(2)) > 47 * 1024), smem.group(0)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages"),
    [([64, 128], 4, 1), ([64, 128], 4, 2), ([128, 128], 8, 2), ([16, 128], 4, 1)],
)
def test_nibble_linear_partial_last_n_tile(
    block_sizes: list[int], warps: int, stages: int
) -> None:
    """N = 320 under a 128-wide N tile (64 divides it, 128 does not): the
    last CTA's tile holds 64 columns past the extent, whose weight rows load
    as zeros (and convert to codes of -128), whose scales are not loaded and
    whose outputs are not stored."""
    args = nibble_operands(48, 320, 1024)
    code, fn = _compile(
        nibble_linear,
        args,
        {
            "block_sizes": block_sizes,
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": warps,
            "cute_mma_dag_stages": stages,
        },
    )
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    assert "< 320" in code, code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize("n", [384, 4032, 320])
def test_int8_default_releases_an_eight_warp_ring(n: int) -> None:
    """The promoted default of an int8 program: eight warps at two stages
    with the ring's slots released through mbarriers, on the largest root
    tile whose fragments fit eight warps at two stages: 128x128.  N = 4032
    ends its last N tile 64 columns past the extent (1.6% padding counts as a
    whole tile); N = 320 pads 17%, its area weighed by the covered fraction
    (13653 against the dividing 128x64's 8192)."""
    if torch.cuda.get_device_capability() not in {(9, 0), (10, 0), (10, 3), (12, 0)}:
        pytest.skip("int8 programs are promoted on sm90, sm100, sm103 and sm120")
    args = nibble_operands(256, n, 1024)
    bound = helion.kernel(
        nibble_linear,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    config = dict(bound.config_spec.default_config())
    assert config["cute_mma_dag"] == "warp", config
    assert config["block_sizes"] == [128, 128], config
    assert config["cute_mma_dag_warps"] == 8, config
    assert config["cute_mma_dag_stages"] == 2, config
    assert config["cute_mma_dag_slot_release"] == "mbarrier", config
    # One int8 accumulator: the group loop unrolls by two.
    assert config["cute_mma_dag_unroll"] == 2, config
    torch.testing.assert_close(
        bound(*args).cpu(), nibble_reference(*args), rtol=0, atol=0
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_int8_default_without_a_released_ring_is_four_warps() -> None:
    """A program whose ring no config can release -- ``byte_chain_dot``'s
    ``x * 3 - 7`` has no four-lane form, so a per-element pass rewrites its
    tile in shared memory -- keeps the four-warp, one-stage default."""
    if torch.cuda.get_device_capability() not in {(9, 0), (10, 0), (10, 3), (12, 0)}:
        pytest.skip("int8 programs are promoted on sm90, sm100, sm103 and sm120")
    generator = torch.Generator().manual_seed(5)
    a = torch.randint(-128, 128, (256, 1024), dtype=torch.int8, generator=generator)
    q = torch.randint(0, 256, (384, 1024), dtype=torch.uint8, generator=generator)
    args = (a.to(DEVICE), q.to(DEVICE), 5)
    bound = helion.kernel(
        byte_chain_dot,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    config = dict(bound.config_spec.default_config())
    assert config["cute_mma_dag"] == "warp", config
    assert config["cute_mma_dag_warps"] == 4, config
    assert config["cute_mma_dag_stages"] == 1, config
    assert config["cute_mma_dag_slot_release"] == "barrier", config
    assert config["cute_mma_dag_unroll"] == 1, config
    w = _CHAINS[5](q.long()).to(torch.int8).long()
    expected = (a.long() @ w.T).float()
    torch.testing.assert_close(bound(*args).cpu(), expected, rtol=0, atol=0)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages", "release"),
    [
        ([64, 128], 4, 2, "barrier"),
        ([128, 64], 8, 2, "barrier"),
        ([64, 64], 4, 3, "barrier"),
        ([128, 64], 8, 2, "mbarrier"),
    ],
)
def test_folded_group_epilogue_keeps_the_ring_spanning_the_outer_loop(
    block_sizes: list[int], warps: int, stages: int, release: str
) -> None:
    """``nibble_linear_folded`` folds each block inside the one-trip nested
    loop, so no step follows the nested loop in the group loop's body.  The
    ring still spans the group loop: group ``i`` refills its slot with group
    ``i + stages`` at the end of its iteration (without the early prologue
    there it fell back to one tile of lookahead).  The sums are
    nibble_linear's, in its order: bit-identical outputs."""
    args = nibble_operands(256, 384, 1024)
    config = {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": warps,
        "cute_mma_dag_stages": stages,
        "cute_mma_dag_slot_release": release,
    }
    code, fn = _compile(nibble_linear_folded, args, config)
    out = fn(*args)
    torch.testing.assert_close(out.cpu(), nibble_reference(*args), rtol=0, atol=0)
    _, plain = _compile(nibble_linear, args, config)
    assert torch.equal(out, plain(*args))
    assert re.search(rf"if md_i\d* \+ {stages} < ", code), code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_nibble_linear_one_row() -> None:
    """M = 1: the activation tile's rows dim has unit extent, which the
    tensor map drops (``_tma_dims``), so that tile keeps its packets while
    the weight bytes come by TMA."""
    args = nibble_operands(1, 384, 1024)
    code, fn = _compile(
        nibble_linear,
        args,
        {
            "block_sizes": [16, 128],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4,
            "cute_mma_dag_stages": 2,
        },
    )
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    assert "cp_async_bulk_tensor" in code and "cp_async_16" in code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize("chain", sorted(_CHAINS))
def test_byte_chains(chain: int) -> None:
    generator = torch.Generator().manual_seed(chain)
    a = torch.randint(-128, 128, (64, 256), dtype=torch.int8, generator=generator)
    q = torch.randint(0, 256, (64, 256), dtype=torch.uint8, generator=generator)
    a[0], q[0] = -128, 255  # the extreme lanes of every chain
    args = (a.to(DEVICE), q.to(DEVICE), chain)
    code, fn = _compile(
        byte_chain_dot,
        args,
        {
            "block_sizes": [64, 64],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4,
            "cute_mma_dag_stages": 2,
        },
    )
    w = _CHAINS[chain](q.long()).to(torch.int8).long()
    expected = (a.long() @ w.T).float()
    torch.testing.assert_close(fn(*args).cpu(), expected, rtol=0, atol=0)
    assert "mma_s8(" in code
    assert ("md_sw" in code) == (chain != 5)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize("groups", [4, 26, 78])
def test_ragged_group_loop_tf32x3(groups: int) -> None:
    # Four groups: 16-byte int32 rows, a cp.async ring whose prologue checks
    # the ragged loop axis for the issued iteration; 26 and 78: the lanes'
    # own loads.
    generator = torch.Generator().manual_seed(groups)
    group_sum = torch.randint(
        -30000, 30000, (96, groups), dtype=torch.int32, generator=generator
    )
    scale = torch.randn(96, groups, generator=generator).half()
    offset = torch.randn(96, groups, generator=generator).half()
    args = (group_sum.to(DEVICE), scale.to(DEVICE), offset.to(DEVICE))
    code, fn = _compile(
        ragged_group_dot,
        args,
        {"block_sizes": [32, 32], "cute_mma_dag": "warp", "cute_mma_dag_warps": 4},
        dot_precision="tf32x3",
    )
    centered = scale.double() * (offset.double() * 16 + 128)
    expected = group_sum.double() @ centered.T
    actual = fn(*args).cpu().double()
    # 3xTF32 keeps fp32 accuracy: fp32 partial sums of G products (one tf32
    # product, ~2^-11 relative, would be off by ~2^-11 of the largest term).
    torch.testing.assert_close(
        actual, expected, rtol=1e-5, atol=expected.abs().max().item() * 2**-18
    )
    assert "tf32_split(" in code and "mma_tf32(" in code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_ragged_group_loop_keeps_packets_inside_the_extent() -> None:
    # 27 groups in rows padded to 32 (16-byte multiples, so the int32 tile
    # would stage 16-byte packets): the last packet of a row would straddle
    # the extent and read past the tensor, so the partial trip is refused.
    generator = torch.Generator().manual_seed(27)
    backing = torch.randint(
        -30000, 30000, (96, 32), dtype=torch.int32, generator=generator
    ).to(DEVICE)
    group_sum = backing[:, :27]
    scale = torch.randn(96, 27, generator=generator).half().to(DEVICE)
    offset = torch.randn(96, 27, generator=generator).half().to(DEVICE)
    with pytest.raises((helion.exc.InvalidConfig, helion.exc.BackendUnsupported)):
        _compile(
            ragged_group_dot,
            (group_sum, scale, offset),
            {"block_sizes": [32, 32], "cute_mma_dag": "warp", "cute_mma_dag_warps": 4},
            dot_precision="tf32x3",
        )


def _int8(values: torch.Tensor) -> torch.Tensor:
    return ((values + 128) % 256 - 128).long()


def _off_byte_path_case(case: str):
    generator = torch.Generator().manual_seed(len(case))

    def ints(shape, dtype=torch.int8, low=-128, high=128):
        return torch.randint(low, high, shape, dtype=dtype, generator=generator)

    if case == "k_rows":
        a, b = ints((64, 256)), ints((256, 64))
        return int8_k_rows_matmul, (a, b), [64, 64, 64], (a.long() @ b.long()).float()
    if case == "k16":
        a, b = ints((64, 64)), ints((64, 64))
        return int8_k16_matmul, (a, b), [64, 64], (a.long() @ b.long().T).float()
    if case == "int8_source":
        # An int8 tile under a chain: no in-place pass writes bytes.
        a, q = ints((64, 256)), ints((64, 256))
        w = _int8(_CHAINS[5](q.long()))
        return byte_chain_dot, (a, q, 5), [64, 64], (a.long() @ w.T).float()
    if case == "ragged_k":
        # K = 320 under the fixed 128 block: the register-converted operand
        # cannot mask the partial trip.
        a, q = ints((64, 320)), ints((64, 320), torch.uint8, 0, 256)
    else:
        # A source one byte off its allocation (sliced on the device): no
        # whole packets to stage.
        a = ints((64, 256))
        q = ints((64, 272), torch.uint8, 0, 256).to(DEVICE)[:, 1:257]
    w = _int8(_CHAINS[0](q.long().cpu()))
    return byte_chain_dot, (a, q, 0), [64, 64], (a.long() @ w.T).float()


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    "case", ["k_rows", "k16", "int8_source", "ragged_k", "unaligned"]
)
def test_int8_dots_off_the_byte_paths(case: str) -> None:
    """Int8 dots the register-MMA DAG has no byte path for decline its warp
    mode and compute exactly by default: an int8 operand with K along its
    tile rows (16-bit ``ldmatrix.trans``), a K block of 16 (half an int8
    step), an int8 tile under a chain (the in-place pass writes 16-bit
    packets), a register-converted operand over a partial trip (its rows past
    the extent are not zero) or from a source off whole packets.  Where int8
    operands are multiplied in BF16 (``exact_int8_products``), the warp mode
    takes the first and the third, exactly too."""
    fn, args, block_sizes, expected = _off_byte_path_case(case)
    args = tuple(x.to(DEVICE) if isinstance(x, torch.Tensor) else x for x in args)
    bound = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    torch.testing.assert_close(bound(*args).cpu(), expected, rtol=0, atol=0)
    warp = {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 4,
        "cute_mma_dag_stages": 1,
    }
    if case in ("k_rows", "int8_source") and target_device_capability() in _TARGETS:
        _, kernel = _compile(fn, args, warp)
        torch.testing.assert_close(kernel(*args).cpu(), expected, rtol=0, atol=0)
        return
    with pytest.raises((helion.exc.InvalidConfig, helion.exc.BackendUnsupported)):
        _compile(fn, args, warp)


def _released_and_barrier(fn, args, config):
    """The kernel at ``config`` with the ring's slots released by mbarriers
    and behind CTA barriers: (released code, released kernel, barrier code)."""
    code, kernel = _compile(
        fn, args, {**config, "cute_mma_dag_slot_release": "mbarrier"}
    )
    bound = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    with bound.env:
        barrier = bound.config_spec.normalized_config(
            helion.Config(**config, cute_mma_dag_slot_release="barrier")
        )
    return code, kernel, bound.to_code(barrier)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    ("n", "block_sizes", "warps", "stages"),
    [
        (384, [128, 128], 8, 2),
        (384, [128, 64], 8, 2),
        (384, [64, 128], 4, 2),
        (384, [64, 64], 4, 3),
        # The last N tile ends 64 columns past the extent.
        (320, [128, 128], 8, 2),
    ],
)
def test_released_ring_spanning_the_outer_loop(
    n: int, block_sizes: list[int], warps: int, stages: int
) -> None:
    """The one-trip nested ring spanning the group loop: every warp arrives
    on the slot's ``empty`` mbarrier after its reads, and the slot is
    refilled with group ``i + stages`` at the end of group ``i``'s epilogue
    by one warp -- a different one each group -- after the slot's arrivals:
    the iteration barrier, the barrier ahead of the refill and the group
    loop's trailing barrier are not emitted."""
    args = nibble_operands(256, n, 1024)
    config = {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": warps,
        "cute_mma_dag_stages": stages,
    }
    code, fn, barrier_code = _released_and_barrier(nibble_linear, args, config)
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    assert re.search(rf"mbarrier_init\(md_empty\d+ \+ 0, {warps}\)", code), code
    assert re.search(r"mbarrier_arrive\(md_empty\d+ \+ md_stage\d*\)", code), code
    assert re.search(
        rf"if md_warp == md_cnt\d+ % {warps} and md_lane == 0:\n\s+"
        r"_helion_mma_dag_tc\.mbar_wait\(md_empty\d+ \+ ",
        code,
    ), code
    assert (
        barrier_code.count("cute.arch.barrier()") - code.count("cute.arch.barrier()")
        == 3
    )
    assert "md_empty" not in barrier_code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages"),
    [([64, 64], 4, 2), ([64, 128], 4, 3), ([128, 128], 8, 2)],
)
def test_released_ring_in_the_k_loop(
    block_sizes: list[int], warps: int, stages: int
) -> None:
    """A K loop of 12 trips (``byte_chain_dot``'s xor chain): the refill at
    iteration ``i`` (of iteration ``i + stages - 1`` into the slot read at
    ``i - 1``) waits for that slot's arrivals (at the ring's first
    iteration, a slot no iteration read: the wait on a fresh barrier's
    parity-1 phase passes), and the iteration barrier is gone."""
    m, n, k = 192, 256, 1536
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=generator)
    q = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=generator)
    args = (a.to(DEVICE), q.to(DEVICE), 2)
    config = {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": warps,
        "cute_mma_dag_stages": stages,
    }
    code, fn, barrier_code = _released_and_barrier(byte_chain_dot, args, config)
    w = _CHAINS[2](q.long()).to(torch.int8).long()
    expected = (a.long() @ w.T).float()
    torch.testing.assert_close(fn(*args).cpu(), expected, rtol=0, atol=0)
    assert re.search(
        rf"if md_warp == md_cnt\d+ % {warps} and md_lane == 0:\n\s+"
        rf"_helion_mma_dag_tc\.mbar_wait\(md_empty\d+ \+ \(md_stage\d* \+ "
        rf"{stages - 1}\) % {stages}, \(md_cnt\d+ \+ {2 * stages - 1}\) // "
        rf"{stages} & 1\)",
        code,
    ), code
    assert re.search(r"mbarrier_arrive\(md_empty\d+ \+ md_stage\d*\)", code), code
    assert (
        barrier_code.count("cute.arch.barrier()") - code.count("cute.arch.barrier()")
        == 1
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_slot_release_needs_a_ring_of_two_stages() -> None:
    """At one stage (the ring's own slot) or without the warp mode the
    knob has no subject: the normalizer pins it to ``barrier``."""
    args = nibble_operands(256, 384, 1024)
    bound = helion.kernel(
        nibble_linear,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    base = {
        "block_sizes": [64, 128],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 4,
        "cute_mma_dag_slot_release": "mbarrier",
    }
    with bound.env:
        spec = bound.config_spec
        two = spec.normalized_config(
            helion.Config(**base, cute_mma_dag_stages=2)
        ).config
        one = spec.normalized_config(
            helion.Config(**base, cute_mma_dag_stages=1)
        ).config
        off = spec.normalized_config(
            helion.Config(**{**base, "cute_mma_dag": "off"})
        ).config
    assert two["cute_mma_dag_slot_release"] == "mbarrier", two
    assert one["cute_mma_dag_slot_release"] == "barrier", one
    assert off["cute_mma_dag_slot_release"] == "barrier", off


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize(
    ("block_sizes", "warps", "grid"),
    [([128, 128], 8, (2, 4)), ([128, 64], 8, (4, 2)), ([64, 128], 4, (1, 4))],
)
def test_int8_programs_take_square_warp_grids(
    block_sizes: list[int], warps: int, grid: tuple[int, int]
) -> None:
    """An int8 program's fragments go on the squarest warp grid: 64x32 warp
    tiles on a 128x128 tile at eight warps (not 128x16), 32x32 on 128x64,
    64x32 on 64x128 at four warps (the N-first grid)."""
    args = nibble_operands(256, 384, 1024)
    code, fn = _compile(
        nibble_linear,
        args,
        {
            "block_sizes": block_sizes,
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": warps,
            "cute_mma_dag_stages": 2,
        },
    )
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    assert f"md_L0_wmi = md_warp // {grid[1]}" in code, code


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_int32_sums_wrap_like_torch() -> None:
    """The register-MMA DAG's int8 MMA wraps its int32 sums (no
    ``.satfinite``): 2**17 products of 2**14 reach 2**31, the next 2**17
    products of -16256 bring the sum back to 2**24, which a saturating sum
    would miss by one (it clamps at 2**31 - 1).  (``byte_chain_dot``'s fp32
    output is exact here because the final sum is 2**24, not because K *
    2**14 stays below it.)"""
    k = 2**18
    a = torch.full((64, k), -128, dtype=torch.int8, device=DEVICE)
    # ``x ^ 85`` as int8: 213 -> -128, 42 -> 127.
    q = torch.full((64, k), 213, dtype=torch.uint8, device=DEVICE)
    q[:, k // 2 :] = 42
    code, fn = _compile(
        byte_chain_dot,
        (a, q, 2),
        {
            "block_sizes": [64, 64],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4,
            "cute_mma_dag_stages": 2,
        },
    )
    assert "mma_s8(" in code
    expected = torch.full((64, 64), 2.0**24, device=DEVICE)
    torch.testing.assert_close(fn(a, q, 2), expected, rtol=0, atol=0)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
@pytest.mark.parametrize("unroll", [2, 4])
def test_unroll_hint_on_the_ring_loops(unroll: int) -> None:
    """``cute_mma_dag_unroll`` marks the loops walking a ring: the group loop
    a one-trip ring spans (``nibble_linear``) and an innermost ring loop of
    many trips (``byte_chain_dot``'s K loop); a one-trip loop and the loops
    walking no ring stay rolled.  Exact results either way."""
    args = nibble_operands(256, 384, 1024)
    config = {
        "block_sizes": [128, 128],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 8,
        "cute_mma_dag_stages": 2,
        "cute_mma_dag_slot_release": "mbarrier",
        "cute_mma_dag_unroll": unroll,
    }
    code, fn = _compile(nibble_linear, args, config)
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
    unrolled = re.findall(r"for (md_i\d*) in cutlass\.range\(([^)]*)\):", code)
    assert [bounds for _var, bounds in unrolled if "unroll" in bounds] == [
        f"0, 4, unroll={unroll}"
    ], unrolled
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-128, 128, (192, 1536), dtype=torch.int8, generator=generator)
    q = torch.randint(0, 256, (256, 1536), dtype=torch.uint8, generator=generator)
    k_args = (a.to(DEVICE), q.to(DEVICE), 2)
    code, fn = _compile(
        byte_chain_dot,
        k_args,
        {**config, "block_sizes": [64, 64], "cute_mma_dag_warps": 4},
    )
    w = _CHAINS[2](q.long()).to(torch.int8).long()
    torch.testing.assert_close(
        fn(*k_args).cpu(), (a.long() @ w.T).float(), rtol=0, atol=0
    )
    assert f"cutlass.range(0, 12, unroll={unroll})" in code, code


def grouped_byte_dot(
    a: torch.Tensor, q: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Per 256-wide group of K, ``a`` int8 times ``q ^ 85`` (as int8) summed
    in int32 over a K loop of four trips, then scaled per column into fp32."""
    m, k = a.size()
    n = q.size(0)
    groups = k // 256
    a_v = a.view(m, groups, 256)
    q_v = q.view(n, groups, 256)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for g in hl.grid(groups):
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            for tile_k in hl.tile(256, block_size=64):
                w = (q_v[tile_n, g, tile_k] ^ 85).to(torch.int8)
                dot = hl.dot(a_v[tile_m, g, tile_k], w.T, acc=dot)
            acc = acc + dot.to(torch.float32) * scale[tile_n, g][None, :]
        out[tile_m, tile_n] = acc
    return out


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_unroll_leaves_the_loop_over_a_multi_trip_ring_rolled() -> None:
    """A nested K loop of four trips is the ring loop the hint marks; the
    group loop around it (eight groups), whose epilogue issues only the next
    group's first trips (the ring does not span it), stays rolled."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-128, 128, (128, 2048), dtype=torch.int8, generator=generator)
    q = torch.randint(0, 256, (128, 2048), dtype=torch.uint8, generator=generator)
    scale = torch.rand(128, 8, generator=generator) + 0.5
    args = (a.to(DEVICE), q.to(DEVICE), scale.to(DEVICE))
    code, fn = _compile(
        grouped_byte_dot,
        args,
        {
            "block_sizes": [64, 64],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4,
            "cute_mma_dag_stages": 2,
            "cute_mma_dag_unroll": 2,
        },
    )
    w = _CHAINS[2](q.long()).to(torch.int8).long()
    dots = torch.einsum("mgk,ngk->mng", a.long().view(128, 8, 256), w.view(128, 8, 256))
    # The fp32 group sums in the kernel's order (an FMA may round once less).
    expected = torch.zeros(128, 128)
    for g in range(8):
        expected = expected + dots[:, :, g].float() * scale[None, :, g]
    atol = float(expected.abs().max()) * 2**-21
    torch.testing.assert_close(fn(*args).cpu(), expected, rtol=0, atol=atol)
    loops = re.findall(r"cutlass\.range\(([^)]*)\)", code)
    assert "0, 8" in loops, loops
    assert [bounds for bounds in loops if "unroll" in bounds] == ["0, 4, unroll=2"], (
        loops
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_unroll_needs_the_warp_mode() -> None:
    """Without the warp mode the unroll hint has no subject: the normalizer
    pins it to 1."""
    args = nibble_operands(256, 384, 1024)
    bound = helion.kernel(
        nibble_linear,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    with bound.env:
        off = bound.config_spec.normalized_config(
            helion.Config(
                block_sizes=[64, 128], cute_mma_dag="off", cute_mma_dag_unroll=2
            )
        ).config
    assert off["cute_mma_dag_unroll"] == 1, off


@skipIfNotCUDA()
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="needs an sm_89 GPU",
)
def test_nibble_linear_zero_point_on_sm89() -> None:
    """The register-MMA program on sm_89 (cp.async lane loads; its fp32 pairs
    as scalar ops, no packed f32x2 there)."""
    args = nibble_zero_point_operands(96, 256, 1024)
    code, fn = _compile(
        nibble_linear_zero_point,
        args,
        {
            "block_sizes": [64, 64],
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 4,
            "cute_mma_dag_stages": 2,
            "cute_mma_dag_loads": "lane",
            "cute_mma_dag_slot_release": "barrier",
        },
        dot_precision="tf32x3",
    )
    assert "_packed_f32x2" not in code
    torch.testing.assert_close(
        fn(*args).cpu(), nibble_zero_point_reference(*args), rtol=1e-6, atol=1e-3
    )


@skipIfNotCUDA()
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="needs an sm_89 GPU",
)
@pytest.mark.parametrize(("block_sizes", "stages"), [([64, 128], 2), ([128, 128], 2)])
def test_nibble_linear_dynamic_ring_on_sm89(
    block_sizes: list[int], stages: int
) -> None:
    """Rings of 64 and 96 KiB on sm_89: dynamic shared memory, past the 48 KiB
    of static arrays libNVVM compiles there and within the 99 KiB a block
    opts in to on an RTX 4090."""
    args = nibble_operands(192, 384, 1024)
    code, fn = _compile(
        nibble_linear,
        args,
        {
            "block_sizes": block_sizes,
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": 8 if block_sizes[0] == 128 else 4,
            "cute_mma_dag_stages": stages,
            "cute_mma_dag_loads": "lane",
            "cute_mma_dag_slot_release": "barrier",
        },
    )
    assert "_helion_mma_dag.alloc_smem(" in code
    torch.testing.assert_close(fn(*args).cpu(), nibble_reference(*args), rtol=0, atol=0)
