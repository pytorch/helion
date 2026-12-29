"""Matrix products beside or behind which a kernel does something that no program of the
tensor-core search renders.  Every config of that search was refused for them."""

from __future__ import annotations

from collections import UserList
import math
from typing import TYPE_CHECKING
from typing import Literal
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.handed_on_products import PRODUCTS_HANDED_ON
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import tcgen05_target
from helion.autotuner.config_spec import ConfigSpec
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import Kernel

# (The lane without a GPU leaves out the tests that are marked ``cuda`` too.)
pytestmark = [skipUnlessBackends(["cute"]), pytest.mark.cpu_only]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _widened(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    """Into elements of 64 bits."""
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rounded(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    """Each row to 8 bits by a factor of its own."""
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        scaled = acc * (own[m][:, None] * 0.25)
        out[m, n] = scaled.round().clamp(-128, 127).to(torch.int8)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_rows(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    """The program that a warp's MMA has for one plain product took this store, and wrote
    every row."""
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        hl.store(out, [m, n], acc.to(out.dtype), extra_mask=(own[m] > 1)[:, None])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    for m, n in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[n, m] = acc.T.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_a_flag(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = acc.to(out.dtype)
        own[m] = 7


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _beside_a_count(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = acc.to(out.dtype)
        hl.atomic_add(own, [m], 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_tiles(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    """Each tile has one factor: that of its first row."""
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = (acc * own[m.begin]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _normalized_heads(
    x: torch.Tensor, w: torch.Tensor, gain: torch.Tensor, out: torch.Tensor
) -> None:
    """The program takes ``gain``, a factor for each column, by its own load, which it has
    where the storage is known to be aligned."""
    heads, width, depth = w.shape
    for m, h in hl.tile([x.size(0), heads], block_size=[None, 1]):
        acc = hl.zeros([m, width], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = torch.addmm(acc, x[m, k], w[h.begin, :, k].T)
        row = acc.to(out.dtype).to(torch.float32)
        scale = torch.rsqrt((row * row).sum(-1, keepdim=True) / width + 1e-6)
        scaled = row * scale * gain[:].to(torch.float32)
        out[m, h.begin, :] = scaled.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_batches(
    x: torch.Tensor, w: torch.Tensor, own: torch.Tensor, out: torch.Tensor
) -> None:
    """The program that has this epilogue takes whole tiles of 128 rows and 64 or 128
    columns."""
    for b, m, n in hl.tile(out.shape):
        acc = hl.zeros([b, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[b, m, k], w[b, k, n])
        out[b, m, n] = (acc * own[b][:, None, None]).to(out.dtype)


@helion.kernel(
    backend="cute",
    static_shapes=False,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _of_a_known_size(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """The sizes of ``out`` are symbols, and the code that is generated learns that they
    are not 1."""
    rows = hl.specialize(x.size(0))
    depth = hl.specialize(x.size(1))
    columns = hl.specialize(w.size(1))
    x = x.reshape(rows, depth)
    w = w.reshape(depth, columns)
    for m, n in hl.tile([rows, columns]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(depth):
            acc = hl.dot(x[m, k], w[k, n], acc=acc)
        out[m, n] = acc.to(out.dtype)


def _batches() -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    x, w = (
        torch.randint(-2, 3, shape, generator=gen).to(torch.bfloat16)
        for shape in ((2, 256, 128), (2, 128, 192))
    )
    own = torch.randint(1, 4, (2,), generator=gen).float()
    return x, w, own, torch.empty(2, 256, 192, dtype=torch.bfloat16)


HANDED_ON = (
    _widened,
    _rounded,
    _kept_rows,
    _transposed,
    _beside_a_flag,
    _beside_a_count,
    _scaled_tiles,
)


def _tensors(kernel: Kernel) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    x, w = (
        torch.randint(-2, 3, shape, generator=gen).to(torch.bfloat16)
        for shape in ((256, 128), (128, 192))
    )
    own = torch.randint(0, 4, (256,), generator=gen, dtype=torch.int32)
    shape = (192, 256) if kernel is _transposed else (256, 192)
    dtype = {_widened: torch.float64, _rounded: torch.int8}.get(kernel, torch.bfloat16)
    return x, w, own, torch.full(shape, -5, dtype=dtype)


@pytest.mark.parametrize("kernel", HANDED_ON, ids=lambda kernel: kernel.name)
def test_a_product_that_no_tensor_core_config_compiles_is_a_tile_loop(
    kernel: Kernel,
) -> None:
    with tcgen05_target():
        bound = kernel.bind(_tensors(kernel))
        assert bound.env.bind_facts == {PRODUCTS_HANDED_ON}
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        assert spec.compiler_seed_configs
        assert bound.to_code(spec.default_config())


def test_a_product_that_a_config_compiles_keeps_its_search() -> None:
    args = _tensors(_plain)
    with tcgen05_target():
        bound = _plain.bind(args)
        assert not bound.env.bind_facts
        assert bound.config_spec.tcgen05.search_enabled
        # (With these programs a product is not asked for its configs.)
        assert not bound.config_spec.tcgen05.warp_mma_admitted


@pytest.mark.parametrize(
    ("options", "effort", "kept"),
    [
        ({"pid_type": "xyz"}, "quick", True),
        # The search halves this tile, and the tensor cores take the other.
        ({}, "quick", False),
        # The kernel never searches.
        ({"pid_type": "xyz"}, "none", False),
    ],
)
def test_a_seed_of_the_user_that_a_search_compiles_counts(
    options: dict[str, str], effort: Literal["none", "quick"], kept: bool
) -> None:
    """The tensor cores have no layout for tiles of 256 rows, which are plain loops."""
    seed = helion.Config(block_sizes=[256, 64, 16], **options)
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort=effort,
        autotune_seed_configs=[seed],
    )(_widened.fn)
    with tcgen05_target():
        bound = kernel.bind(_tensors(_widened))
        assert bound.env.bind_facts == (set() if kept else {PRODUCTS_HANDED_ON})
        assert bound.to_code(seed if kept else bound.config_spec.default_config())


@pytest.mark.parametrize(("effort", "kept"), [("quick", True), ("none", False)])
def test_seeds_that_only_the_search_may_read_keep_it(
    effort: Literal["none", "quick"], kept: bool
) -> None:
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort=effort,
        autotune_seed_configs=UserList([helion.Config(block_sizes=[64, 64, 64])]),
    )(_widened.fn)
    with tcgen05_target():
        facts = kernel.bind(_tensors(_widened)).env.bind_facts
    assert facts == (set() if kept else {PRODUCTS_HANDED_ON})


def test_the_default_of_a_search_counts() -> None:
    """The overrides act on a search, and this one has no seeds."""
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="quick",
        disable_autotuner_heuristics=True,
        autotune_config_overrides={"block_sizes": [256, 64, 16], "pid_type": "xyz"},
    )(_widened.fn)
    with tcgen05_target():
        assert not kernel.bind(_tensors(_widened)).env.bind_facts


@pytest.mark.parametrize("seeds", [None, [helion.Config(block_sizes=[64, 64, 64])]])
def test_a_search_that_cannot_start_does_not_end_the_bind(
    seeds: list[helion.Config] | None,
) -> None:
    """The kernel's defaults are asked ahead of it, which it does not need."""
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="quick",
        autotune_seed_configs=seeds,
    )(_widened.fn)
    refusal = helion.exc.InvalidConfig("no thread is left")
    with (
        tcgen05_target(),
        patch.object(ConfigSpec, "create_config_generation", side_effect=refusal),
    ):
        bound = kernel.bind(_tensors(_widened))
    assert bound.env.bind_facts == {PRODUCTS_HANDED_ON}


def test_to_ask_a_binding_leaves_its_key_alone() -> None:
    """A guard fact that is published ahead of the key was taken for the schema of the
    signature, which then recorded nothing about the storage of the arguments."""
    x, w, out = (
        torch.empty(shape, dtype=torch.bfloat16)
        for shape in ((2048, 512), (512, 1024), (2048, 1024))
    )
    with tcgen05_target():
        bound = _of_a_known_size.bind((x, w, out))
        assert bound.config_spec.tcgen05.search_enabled
        assert not bound.config_spec.tcgen05.warp_mma_admitted
        registered = bound.env.runtime_input_specializations
        assert registered
        recorded = bound.env.bound_runtime_input_specialization_results
        assert recorded.keys() == registered.keys()
        assert bound.to_code(bound.config_spec.default_config())
        assert _of_a_known_size.bind((x, w, out)) is bound


def test_what_the_key_says_of_the_operands_counts() -> None:
    """The binding is asked ahead of its key, which records the alignment of ``gain``."""
    x, w, gain, out = (
        torch.empty(shape, dtype=torch.bfloat16)
        for shape in ((512, 256), (8, 128, 256), (128,), (512, 8, 128))
    )
    with tcgen05_target():
        bound = _normalized_heads.bind((x, w, gain, out))
        assert not bound.env.bind_facts
        assert bound.config_spec.tcgen05.search_enabled


def test_the_default_of_a_program_of_whole_tiles_has_such_a_tile() -> None:
    """192 columns are no multiple of 128, and every seed had that tile."""
    with tcgen05_target():
        bound = _scaled_batches.bind(_batches())
        config = bound.config_spec.default_config()
        assert config.block_sizes[1:3] == [128, 64]
        assert "tcgen05" in bound.to_code(config)


@pytest.mark.cuda
def test_a_program_of_whole_tiles_is_right_by_default() -> None:
    x, w, own, out = (tensor.to(DEVICE) for tensor in _batches())
    want = (x.float() @ w.float() * own[:, None, None]).to(out.dtype)
    _scaled_batches(x, w, own, out)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", HANDED_ON, ids=lambda kernel: kernel.name)
def test_such_a_product_is_right(kernel: Kernel) -> None:
    x, w, own, out = (tensor.to(DEVICE) for tensor in _tensors(kernel))
    product = x.float() @ w.float()
    if kernel is _rounded:
        product = (product * (own[:, None] * 0.25)).round().clamp(-128, 127)
    elif kernel is _scaled_tiles:
        config = kernel.bind((x, w, own, out)).config_spec.default_config()
        rows = config.block_sizes[0]
        product *= own[torch.arange(256, device=DEVICE) // rows * rows][:, None]
    elif kernel is _kept_rows:
        product = torch.where(own[:, None] > 1, product, out.float())
    elif kernel is _transposed:
        product = product.T
    before = own.clone()
    kernel(x, w, own, out)
    torch.testing.assert_close(out, product.to(out.dtype), rtol=0, atol=0)
    if kernel is _beside_a_flag:
        assert (own == 7).all()
    elif kernel is _beside_a_count:
        config = kernel.bind((x, w, own, out)).config_spec.default_config()
        columns = config.block_sizes[1]
        assert (own - before == math.ceil(192 / columns)).all()
    else:
        assert torch.equal(own, before)
