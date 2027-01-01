"""CPU codegen of what the epilogue of a flat tcgen05 kernel reads besides the
accumulator: a bias, a residual, a mask. The epilogue warps have no part in
the K loop, so they read it while the loop runs and wait for the accumulator
alone. The GPU side is ``test_cute_tcgen05_flat_edge_gpu``'s
``test_flat_epilogue_operands``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import mask_mm_into
from helion._testing.cute_dense_tcgen05 import one_plus_scale_mm_into
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import residual_mm_into
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

_BARRIER = "cute.arch.sync_threads()"
_WAIT = "tcgen05_acc_pipeline.consumer_wait("
_SUBTILES = "for _tcgen05_subtile in cutlass.range("


def _args(
    rows: int, columns: int, inner: int, *operands: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    a = torch.empty(rows, inner, dtype=torch.bfloat16)
    b = torch.empty(columns, inner, dtype=torch.bfloat16).t()
    return a, b, *operands, torch.empty(rows, columns, dtype=torch.bfloat16)


@without_product_tile_default()
def _render(
    kernel: Kernel[Any], args: tuple[torch.Tensor, ...], **config: object
) -> tuple[BoundKernel[object], str]:
    """The flat render of ``kernel``: its default tile unless ``config`` names
    another one."""
    with cpu_codegen_target(), forbid_cuda_work():
        bound = cpu_bind(kernel, args)
        chosen = bound._unsearched_default_config()
        if config:
            chosen = bound.config_spec.normalized_config(
                helion.Config.from_dict({"pid_type": "flat", **config})
            )
        assert chosen.config["pid_type"] == "flat"
        return bound, bound.to_code(chosen, output_origin_lines=False)


def _store(code: str) -> str:
    """What the CTA runs after its last MMA."""
    return code[code.index("tcgen05_acc_pipeline.producer_commit(") :]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _count_and_bias_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    count: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``bias_mm_into`` whose tiles also count themselves."""
    m, k = a.shape
    for rows, cols in hl.tile((m, b.shape[1])):
        hl.atomic_add(count, [0], 1)
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (bias[cols].to(torch.float32) + acc).to(out.dtype)


def test_a_whole_tile_reads_its_bias_during_the_k_loop() -> None:
    # The epilogue warps used to meet the MMA warp at two barriers behind the
    # K loop, and read each subtile's part of the bias after the accumulator:
    #
    #     cute.arch.sync_threads()
    #     for _tcgen05_subtile in ...:
    #         tcgen05_acc_pipeline.consumer_wait(...)
    #         tcgen05_tTR_gAux_subtile_0 = tcgen05_tTR_gAux_grouped_0[...]
    bias = torch.empty(256, dtype=torch.bfloat16)
    _, code = _render(bias_mm_into, _args(64, 256, 512, bias))
    store = _store(code)
    head, _, rest = store.partition(_WAIT)
    read = "cute.autovec_copy(tcgen05_tTR_gAux_grouped_0, tcgen05_aux_rmem_full_0)"
    assert _BARRIER not in head and read in head
    assert "tcgen05_tTR_gAux_grouped_0[" not in store
    # The CTA meets once, after the store.
    assert rest.count(_BARRIER) == 1


@pytest.mark.parametrize("masked", [False, True], ids=["bias", "mask"])
def test_a_ragged_tile_reads_every_subtile_before_the_wait(masked: bool) -> None:
    # 43 rows on a 64-row tile store through registers, under a predicate. In
    # one loop the second subtile's read waited for the first one's store.
    operand = (
        torch.empty(43, 256, dtype=torch.bool)
        if masked
        else torch.empty(256, dtype=torch.bfloat16)
    )
    kernel = mask_mm_into if masked else bias_mm_into
    _, code = _render(kernel, _args(43, 256, 512, operand))
    store = _store(code)
    assert store.count(_SUBTILES) == 2
    reads, stores = store.split(_SUBTILES)[1:]
    assert "tcgen05_tTR_gAux_grouped_0[" in reads and _WAIT not in reads
    assert "tcgen05_tTR_gAux_grouped_0[" not in stores and _WAIT in stores
    assert _BARRIER not in store.partition(_WAIT)[0]


def test_an_expression_of_the_operand_follows_the_held_read() -> None:
    # The scale's ``1 + s`` was formed beside the read. In the loop of the
    # reads alone, the stores would not see it.
    scale = torch.empty(256, dtype=torch.bfloat16)
    _, code = _render(one_plus_scale_mm_into, _args(43, 256, 512, scale))
    reads, stores = _store(code).split(_SUBTILES)[1:]
    assert "tcgen05_aux_expr" not in reads
    held = stores.index("tcgen05_aux_loaded_0 = tcgen05_aux_held_0[")
    assert held < stores.index("tcgen05_aux_expr = ")


def test_what_a_thread_cannot_hold_is_read_a_subtile_at_a_time() -> None:
    # A thread's share of a 128 x 128 tile of FP32 is 512 bytes, 128 registers.
    residual = torch.empty(256, 1024)
    tile = {"block_sizes": [128, 128, 64]}
    args = _args(256, 1024, 512, residual)
    _, code = _render(residual_mm_into, args, **tile)
    assert "tcgen05_aux_rmem_full_0" not in code
    assert _BARRIER not in _store(code).partition(_WAIT)[0]
    # The same tile of BF16 fits, two elements to a register.
    narrow = _args(256, 1024, 512, residual.to(torch.bfloat16))
    _, code = _render(residual_mm_into, narrow, **tile)
    assert "tcgen05_aux_rmem_full_0)" in _store(code).partition(_WAIT)[0]
    # A load under a predicate puts each in a register of its own. 1500 x 2048
    # on 128 x 64 tiles launches 3 CTAs per SM. Holding two BF16 operands took
    # a thread from 96 registers to 226, which leaves room for one.
    ragged = _args(300, 1024, 512, torch.empty(300, 1024, dtype=torch.bfloat16))
    _, code = _render(residual_mm_into, ragged, **tile)
    assert "tcgen05_aux_held_0" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bias_gelu_mm_into(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.shape
    for rows, cols in hl.tile((m, b.shape[1])):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        biased = acc + bias[cols].to(torch.float32)
        out[rows, cols] = torch.nn.functional.gelu(biased).to(out.dtype)


@pytest.mark.parametrize(("columns", "held"), [(64, True), (128, False)])
def test_a_rolled_store_loop_reads_its_bias_a_subtile_at_a_time(
    columns: int, held: bool
) -> None:
    # A GELU over four subtiles is too long to unroll, and a loop picks a subtile
    # of held registers at run time only through the stack. 16384 x 3072, K = 768,
    # on 128 x 128 x 16 tiles: 161.7 us, and 184.5 with 272 bytes of stack.
    args = _args(2048, 1024, 512, torch.empty(1024, dtype=torch.bfloat16))
    tile = {"block_sizes": [128, columns, 16], "tcgen05_ab_stages": 4}
    _, code = _render(_bias_gelu_mm_into, args, **tile)
    assert ("tcgen05_subtile_count, unroll=1)" in code) != held
    assert ("tcgen05_aux_rmem_full_0" in code) == held
    # Either way the bias does not wait for the K loop.
    assert _BARRIER not in _store(code).partition(_WAIT)[0]


@pytest.mark.parametrize(("rows", "held"), [(1280, True), (1536, False), (1500, True)])
def test_the_ctas_on_an_sm_hold_their_tiles_in_its_registers(
    rows: int, held: bool
) -> None:
    # A thread that holds 32 values has 60 registers, and five such CTAs of 192
    # threads fit in an SM's 65536. 1536 rows are 768 CTAs, six for each SM. With
    # 1500 one SIMT copy stores a tile, so all of it is in registers anyway.
    bias = torch.empty(2048, dtype=torch.bfloat16)
    tile = {"block_sizes": [128, 32, 16], "tcgen05_ab_stages": 2}
    _, code = _render(bias_mm_into, _args(rows, 2048, 512, bias), **tile)
    assert held == any(
        name in code for name in ("tcgen05_aux_rmem_full_0", "tcgen05_aux_held_0")
    )
    assert _BARRIER not in _store(code).partition(_WAIT)[0]


def test_a_wide_tile_keeps_its_row_stage_under_pre_acc_wait() -> None:
    # Registers and shared memory both overlap the K loop, and either can win:
    # the search keeps the choice.
    bias = torch.empty(1024, dtype=torch.bfloat16)
    args = _args(256, 1024, 512, bias)
    tile = {"block_sizes": [128, 128, 64]}
    _, held = _render(bias_mm_into, args, **tile)
    _, staged = _render(
        bias_mm_into, args, tcgen05_aux_load_placement="pre_acc_wait", **tile
    )
    assert "tcgen05_aux_rmem_full_0" in held
    assert "tcgen05_aux_rmem_full_0" not in staged
    for code in (held, staged):
        assert _BARRIER not in _store(code).partition(_WAIT)[0]


def test_another_write_of_the_tile_keeps_the_barriers() -> None:
    # A read must not pass a write of its own tile, which the barriers order.
    bias = torch.empty(256, dtype=torch.bfloat16)
    count = torch.empty(1, dtype=torch.int32)
    _, code = _render(_count_and_bias_mm_into, _args(64, 256, 512, bias, count))
    assert _store(code).partition(_WAIT)[0].count(_BARRIER) == 2


def test_a_product_alone_keeps_the_barriers() -> None:
    # It has nothing to read meanwhile.
    _, code = _render(plain_mm_into, _args(64, 256, 512))
    assert _store(code).partition(_WAIT)[0].count(_BARRIER) == 2


@pytest.mark.parametrize("rows", [64, 43], ids=["whole", "ragged"])
def test_the_reads_leave_before_the_first_tmem_load(rows: int, tmp_path: Path) -> None:
    # ``rows`` x 256 has two subtiles. ptxas keeps both reads of the bias ahead
    # of the accumulator, which the first TMEM load follows, and spills nothing.
    bias = torch.empty(256, dtype=torch.bfloat16)
    args = _args(rows, 256, 512, bias)
    bound, code = _render(bias_mm_into, args)
    built = compile_offline(bound, args, code, tmp_path)
    loads = [m.start() for m in re.finditer(r"\bld\.global\b", built.ptx)]
    assert loads and loads[-1] < built.ptx.index("tcgen05.ld.")
    skip_unless_nvdisasm_runs()
    assert built.sass is not None
    reads = [m.start() for m in re.finditer(r"\bLDG\b", built.sass)]
    first = re.search(r"\bLDTM\b", built.sass)
    assert first is not None
    assert reads and reads[-1] < first.start()
    assert not re.search(r"\b(STL|LDL)\b", built.sass)


@pytest.mark.parametrize(
    ("rows", "inner", "acc_stages"),
    [(64, 64, 1), (64, 64, 2), (64, 512, 2), (43, 512, 1), (43, 128, 2)],
)
def test_the_accumulator_is_read_behind_its_last_commit(
    rows: int, inner: int, acc_stages: int, tmp_path: Path
) -> None:
    # Without the barriers one mbarrier orders the store:
    #
    #     tcgen05.mma ...                                  the last MMA
    #     tcgen05.commit ... [__static_shmem__1];          arrives when it is done
    #     ld.global ...                                    the bias
    #     mbarrier.try_wait ... [__static_shmem__1], 0     its first phase
    #     tcgen05.ld ...
    args = _args(rows, 256, inner, torch.empty(256, dtype=torch.bfloat16))
    bound, code = _render(
        bias_mm_into, args, block_sizes=[64, 64, 64], tcgen05_acc_stages=acc_stages
    )
    assert f"PipelineUmmaAsync.create(num_stages={acc_stages}," in code
    ptx = compile_offline(bound, args, code, tmp_path).ptx
    commit = [*re.finditer(r"tcgen05\.commit\.\S+\s+\[([^\]]+)\]", ptx)][-1]
    assert ptx.rindex("tcgen05.mma.") < commit.start()
    load = ptx.index("tcgen05.ld.")
    (wait,) = re.finditer(
        r"mbarrier\.try_wait\.\S+\s+\w+, \[(%r\d+)\], 0,", ptx[commit.end() : load]
    )
    assert re.search(rf"mov\.b32\s+{wait[1]}, {re.escape(commit[1])};", ptx)
    # The epilogue warps wait on a barrier that is set up: they meet warp 0,
    # which initializes it, for the address of the TMEM allocation.
    # CuTe DSL 4.9 spells it barrier.sync.
    meeting = re.search(r"bar(?:rier)?\.sync\s+1, 160;", ptx)
    assert meeting is not None
    assert ptx.rindex("mbarrier.init.") < meeting.start() < commit.start()
