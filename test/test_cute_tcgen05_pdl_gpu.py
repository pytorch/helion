"""Kernels that start while the kernel that writes their inputs still runs.

``cute_pdl``, cluster launch control and some attention schedules launch a
kernel before the one ahead of it has finished. Each lowering below places its
own waits, and a load ahead of them returns the old inputs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_dense_tcgen05 import split_k_gemm
from helion._testing.cute_flash_kernels import flash_unscaled_exp2
from helion._testing.cute_mma_dag import residual_gemm
from helion._testing.cute_mma_dag import tensors
from helion._testing.cute_operand_prologue_kernels import k_rmsnorm_a
from helion._testing.cute_paged_partition import partition_attention_args
from helion._testing.cute_paged_partition import partition_attention_kernel
from helion._testing.cute_paged_partition import partition_config
from helion._testing.cute_paged_partition import randomize_partition_inputs
from helion._testing.cute_paged_partition import set_request_pages
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tcgen05 requires SM100",
)

WAIT = "cute.arch.griddepcontrol_wait()"
PRODUCT = {"block_sizes": [128, 128, 64], "cute_matmul_family": "tcgen05"}
SCHEDULER = {
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 2,
    "tcgen05_strategy": "role_local_with_scheduler",
    "tcgen05_warp_spec_scheduler_warps": 1,
}
CLC = {**SCHEDULER, "tcgen05_persistence_model": "clc_persistent"}
# One warp copies the matrix into shared memory for those that add it.
MATRIX = {
    **SCHEDULER,
    "block_sizes": [256, 256, 128],
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_warp_spec_c_input_warps": 1,
    "cute_pdl": True,
}
ATTENTION = {"block_sizes": [1, 128, 128]}
ATTENTION_CLC = {
    **ATTENTION,
    "cute_flash_pipeline_family": "fa4_clc_local_tma_4d",
    "cute_flash_clc_heads_per_batch": 2,
    "cute_flash_clc_stages": 3,
}


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(
        block_sizes=[1024, 1024], cute_pdl=True, cute_pdl_release="entry"
    ),
)
def _late_copy(big: torch.Tensor, value: torch.Tensor, out: torch.Tensor) -> None:
    """Copies ``value`` to ``out`` after a long sum. Its few blocks leave most of
    the GPU to the kernel behind it, which starts at once."""
    for part in hl.grid(out.size(0)):
        total = hl.zeros([1], dtype=torch.float32)
        for tile_k in hl.tile(big.size(0)):
            total += big[tile_k].sum(-1)
        for tile_n in hl.tile(out.size(1)):
            out[part, tile_n] = value[part, tile_n] + (0.0 * total).to(out.dtype)


def _integers(*sizes: tuple[int, ...]) -> Callable[[int], tuple[object, ...]]:
    def inputs(seed: int) -> tuple[object, ...]:
        torch.manual_seed(seed)
        return tuple(torch.randint(-2, 3, s, device=DEVICE).bfloat16() for s in sizes)

    return inputs


def _paged(seed: int) -> tuple[object, ...]:
    args = partition_attention_args(units=17, rows=8, device=DEVICE)
    randomize_partition_inputs(args, seed)
    set_request_pages(args, [3] * 17)
    return args


def _in_one_buffer(args: Sequence[object]) -> tuple[torch.Tensor, list[object]]:
    """The storages of the arguments in one buffer, and the arguments there. The
    buffer always has 8 MiB, so ``_late_copy`` compiles once."""
    buffer = torch.zeros(1 << 21, dtype=torch.int32, device=DEVICE)
    starts: dict[int, int] = {}
    size = 0
    moved: list[object] = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            storage = arg.untyped_storage()
            if storage.data_ptr() not in starts:
                starts[storage.data_ptr()] = size
                size += -(-storage.nbytes() // 4096) * 4096
            start = starts[storage.data_ptr()] // arg.element_size()
            view = buffer.view(arg.dtype).as_strided(
                arg.size(), arg.stride(), start + arg.storage_offset()
            )
            moved.append(view.copy_(arg))
        else:
            moved.append(arg)
    return buffer, moved


def _wrong_replays(
    kernel: Kernel,
    config: helion.Config,
    inputs: Callable[[int], tuple[object, ...]],
    *,
    waits: bool = True,
) -> int:
    """How many of three replays differ when all inputs are written late."""
    right, args = _in_one_buffer(inputs(0))
    bound = kernel._bind_isolated(tuple(args))
    source = bound.to_triton_code(config)
    assert "'use_pdl': True" in source or "_helion_cute_use_pdl = True" in source
    if not waits:
        source = source.replace(WAIT, "pass")
    with patch.object(type(bound), "to_triton_code", lambda *_, **__: source):
        run = bound.compile_config(config)
    expected = [t.clone() for t in tensors(run(*args))]
    wrong, args = _in_one_buffer(inputs(1))
    assert not torch.equal(tensors(run(*args))[0], expected[0])
    live, args = _in_one_buffer(inputs(1))
    big = torch.ones(1 << 22, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live.copy_(wrong)
        # Split K clears its workspace at its first launch in a graph. Behind
        # that, it would not overlap the copy.
        run(*args)
        _late_copy(big, right.view(16, -1), live.view(16, -1))
        results = tensors(run(*args))
    count = 0
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        count += not all(map(torch.equal, results, expected))
    return count


@pytest.mark.parametrize(
    ("kernel", "config", "inputs"),
    [
        pytest.param(
            k_rmsnorm_a,
            {**PRODUCT, "block_sizes": [128, 256, 64], "cute_pdl": True},
            _integers((4096, 64), (4096,), (64,), (64, 1024)),
            id="operand",
        ),
        # Cluster launch control starts early with cute_pdl off as well.
        pytest.param(
            k_rmsnorm_a,
            {**PRODUCT, **CLC, "block_sizes": [256, 256, 64], "cute_pdl": False},
            _integers((4096, 64), (4096,), (64,), (64, 1024)),
            id="operand_clc",
        ),
        pytest.param(
            residual_gemm,
            {**MATRIX, "tcgen05_aux_load_mode": "simt"},
            _integers((2048, 128), (128, 1024), (2048, 1024)),
            id="matrix_simt",
        ),
        pytest.param(
            residual_gemm,
            {**MATRIX, "tcgen05_aux_load_mode": "tma"},
            _integers((2048, 128), (128, 1024), (2048, 1024)),
            id="matrix_tma",
        ),
        pytest.param(
            split_k_gemm,
            {**PRODUCT, "tcgen05_split_k": 4, "cute_pdl": True},
            _integers((256, 4096), (4096, 256)),
            id="split_k",
        ),
        pytest.param(
            split_k_gemm,
            {
                "block_sizes": [128, 128, 64],
                "cute_split_k_workspace": True,
                "cute_split_k_partitions": 8,
                "cute_split_k_stages": 4,
            },
            _integers((256, 4096), (4096, 256)),
            id="split_k_workspace",
        ),
        pytest.param(
            flash_unscaled_exp2,
            {**ATTENTION, "cute_flash_pipeline_family": "fa4", "cute_pdl": True},
            _integers(*[(1, 2, 512, 64)] * 3),
            id="attention",
        ),
        pytest.param(
            flash_unscaled_exp2,
            {**ATTENTION_CLC, "cute_flash_clc_pdl": True},
            _integers(*[(1, 2, 512, 64)] * 3),
            id="attention_clc",
        ),
        pytest.param(
            partition_attention_kernel(),
            partition_config(block_sizes=[8], cute_pdl=True).config,
            _paged,
            id="paged_attention",
        ),
    ],
)
def test_a_kernel_waits_for_its_inputs(
    kernel: Kernel,
    config: dict[str, object],
    inputs: Callable[[int], tuple[object, ...]],
) -> None:
    assert not _wrong_replays(kernel, helion.Config.from_dict(config), inputs)


def test_a_product_without_its_wait_loads_the_old_inputs() -> None:
    # Else nothing above starts before the copy has written the inputs.
    config = helion.Config.from_dict({**PRODUCT, "cute_pdl": True})
    inputs = _integers((1024, 256), (256, 1024))
    assert not _wrong_replays(split_k_gemm, config, inputs)
    assert _wrong_replays(split_k_gemm, config, inputs, waits=False)
