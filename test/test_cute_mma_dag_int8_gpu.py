"""The int8 operands of the register-MMA lowering (``cute_mma_dag`` warp mode).

Int8 dots run on ``mma.sync.m16n8k32.s32.s8.s8.s32`` with int32 fragments; an
int8 operand computed from a byte tile by a chain that is exact modulo 256 lane
by lane is rewritten four bytes at a time in registers (its tile holds the
source bytes, shared by every chain over them); an int32 tile reaches an fp32
operand through its own pass; a fixed-block loop whose block does not divide
its extent runs a masked last trip; fp32 operands under ``tf32x3`` run as
3xTF32; and a one-trip nested ring spans its outer loop's iterations.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
import helion.language as hl


def nibble_linear(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``codes`` [M, K] int8 against 4-bit weights: block ``b`` of ``qdata``
    [N, K / 2] holds its first 128 codes in the low nibbles and the next 128
    in the high nibbles, each scaled per block by ``scale`` [N, K / 256]."""
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = qdata.size(0)
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(blocks):
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            for tile_j in hl.tile(128, block_size=128):
                packed = qdata_v[tile_n, b, tile_j]
                lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
            group = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


def nibble_reference(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    codes, qdata, scale = codes.cpu(), qdata.cpu(), scale.cpu()
    m, k = codes.shape
    n = qdata.shape[0]
    blocks = k // 256
    q = qdata.view(n, blocks, 128).long()
    lo, hi = (q & 15) * 16 - 128, (q >> 4) * 16 - 128
    weight = torch.cat([lo, hi], dim=2).reshape(n, k)
    dots = torch.einsum(
        "mbk,nbk->bmn",
        codes.long().view(m, blocks, 256),
        weight.view(n, blocks, 256),
    )
    out = torch.zeros(m, n, dtype=torch.float32, device=codes.device)
    for b in range(blocks):
        out = out + dots[b].float() * scale[:, b].float()[None, :]
    return out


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


def _nibble_operands(m: int, n: int, k: int):
    generator = torch.Generator().manual_seed(0)
    # Small codes keep every fp32 partial sum exact (the reference adds in
    # the kernel's order, so equality is exact).
    codes = torch.randint(-8, 9, (m, k), dtype=torch.int8, generator=generator)
    qdata = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator)
    scale = (2.0 ** -torch.randint(4, 9, (n, k // 256), generator=generator)).half()
    return codes.to(DEVICE), qdata.to(DEVICE), scale.to(DEVICE)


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
    args = _nibble_operands(192, 384, 1024)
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
def test_int8_default_is_four_warps_at_one_stage() -> None:
    """The promoted default of an int8 program: four warps at one stage on
    the largest root tile whose fragments fit four warps, the wider last
    axis first among equal areas -- [64, 128] here (128x128 needs eight
    warps; 128x64 has the same area)."""
    if torch.cuda.get_device_capability() not in {(9, 0), (10, 0), (10, 3), (12, 0)}:
        pytest.skip("int8 programs are promoted on sm90, sm100, sm103 and sm120")
    args = _nibble_operands(256, 384, 1024)
    bound = helion.kernel(
        nibble_linear,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    ).bind(args)
    config = dict(bound.config_spec.default_config())
    assert config["cute_mma_dag"] == "warp", config
    assert config["block_sizes"] == [64, 128], config
    assert config["cute_mma_dag_warps"] == 4, config
    assert config["cute_mma_dag_stages"] == 1, config
    torch.testing.assert_close(
        bound(*args).cpu(), nibble_reference(*args), rtol=0, atol=0
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_nibble_linear_one_row() -> None:
    """M = 1: the activation tile's rows dim has unit extent, which the
    tensor map drops (``_tma_dims``), so that tile keeps its packets while
    the weight bytes come by TMA."""
    args = _nibble_operands(1, 384, 1024)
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
    the extent are not zero) or from a source off whole packets."""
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
    with pytest.raises((helion.exc.InvalidConfig, helion.exc.BackendUnsupported)):
        _compile(fn, args, warp)
