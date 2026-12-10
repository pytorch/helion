from __future__ import annotations

import ast
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import grouped_balanced_workers
from helion._compiler.cute.target_facts import GB300
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl
from helion.runtime.cute import launcher

pytestmark = pytest.mark.cpu_only


def _config(cluster: int) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=cluster,
        tcgen05_cluster_n=1,
        tcgen05_grouped_worklist_source_m_tile=32 if cluster == 1 else 128,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_grouped_full_allocation_a=cluster == 2,
    )


def _kernel(cluster: int, *, retire_idle: bool = False, mutable_a: bool = False):
    config = _config(cluster)
    if retire_idle or mutable_a:
        config.config.pop("tcgen05_grouped_full_allocation_a")
    if retire_idle:
        config.config["tcgen05_grouped_balanced_workers"] = "retire_idle"

    # The guard is a held bind's, and no bind is held under 64-bit row
    # indices: the kernel names 32-bit ones and takes none from the
    # environment (``HELION_INDEX_DTYPE``).
    @helion.kernel(
        backend="cute", static_shapes=True, config=config, index_dtype=torch.int32
    )
    def project(a, weights, ends, output):
        bm = hl.register_block_size(256)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64)
        for group, m, n in hl.tile(
            [weights.size(0), a.size(0), weights.size(1)], block_size=[1, bm, bn]
        ):
            g = group.index.sum()
            start = ends[g]
            size = ends[g + 1] - start
            rows = start + m.index
            live = m.index < size
            accum = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.size(1), block_size=bk):
                x = hl.load(a, [rows, k], extra_mask=live[:, None])
                accum = torch.addmm(accum, x, weights[g, n, k].T)
            hl.store(
                output, [rows, n], accum.to(output.dtype), extra_mask=live[:, None]
            )
        return output

    return project


def _mn_config(width: int, *, d_shift: bool = False) -> helion.Config:
    """The M,N schedule of the same worklist on its immutable input
    descriptors (full-allocation A); with ``d_shift``, the same config
    naming the bounded D shift."""
    config = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_grouped_worklist_orientation="mn",
        tcgen05_grouped_worklist_mma_n=width,
        tcgen05_grouped_worklist_source_m_tile=128,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_grouped_full_allocation_a=True,
    )
    if d_shift:
        config.config["tcgen05_grouped_d_shift"] = True
    return config


def _mn_kernel(width: int, index_dtype: torch.dtype | None = torch.int32):
    """The M,N kernel under row indices of ``index_dtype``; None leaves the
    type to the sizes of the bind (not to the environment)."""
    return helion.kernel(
        _kernel(2).fn,
        backend="cute",
        static_shapes=True,
        config=_mn_config(width),
        index_dtype=index_dtype,
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_sampled_physical_a_follows_grouped_weight_layout(transpose: bool) -> None:
    require_cute_codegen()
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    w = torch.empty((4, 256, 256), dtype=a.dtype)
    if transpose:
        w = w.transpose(1, 2)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        bound = _kernel(2).bind((a, w, torch.tensor([0, 0, 1, 77, 193]), a.clone()))
        spec = bound.config_spec
        generation = spec.create_config_generation()
        requested = spec.normalized_config(_config(2))
        key = "tcgen05_grouped_full_allocation_a"
        assert requested[key] is True
        # Exercise the same flat config decode as a sampled LFBO candidate.
        recovered = generation.unflatten(generation.flatten(requested))
        assert recovered.get(key, False) is not transpose
        assert generation.unflatten(generation.flatten(recovered)) == recovered
        opts = dict(requested.config)
        if transpose:
            with pytest.raises(exc.BackendUnsupported, match="physical A requires"):
                bound.to_code(requested)
            opts.pop(key)
        # Unrelated search normalization can fill defaults in the flat
        # config; compare the whole decoded config with its one-field control.
        control = generation.unflatten(
            generation.flatten(helion.Config.from_dict(opts))
        )
        assert recovered == control
        (group,) = (
            p
            for p in wrapper_plans(bound.to_code(recovered))
            if p["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group["orientation"] == "nm" and group["cluster_m"] == 2


_OTHER_ELEMENT_TYPE = "tensors of the element types it was compiled for"


class _HostStorage(torch.Tensor):
    """Expose real CPU byte ranges to the launch validator without a GPU."""

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


def _check_raw_relaunch(plans, alias, inputs, *, off_boundary=(0, 1)) -> None:
    """The refusals of a raw relaunch of a guarded worklist. ``off_boundary``:
    the operands (A, the weights) that are also relaunched from a copy two
    bytes off a boundary, each an allocation of the operand's size."""
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=plans, _helion_cute_param_constexpr=(False,) * 4
    )
    workspace = torch.empty((1, 3, 128), dtype=torch.uint8).as_subclass(_HostStorage)
    a, weights, offsets, out = inputs
    order = alias["tensor_idx"]

    class OtherDevice(_HostStorage):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 1)

    def marshal(a, b, layout, d, *, other_device=None):
        tensors = (a, b, layout, d)
        by_index = {
            i: t.as_subclass(OtherDevice if pos == other_device else _HostStorage)
            for pos, (i, t) in enumerate(zip(order, tensors, strict=True))
        }
        args = tuple(by_index[i] for i in range(len(order)))
        return launcher._build_cute_schema_and_args(kernel, args, (1, 1, 8))

    with (
        patch.object(
            launcher,
            "_get_cute_launcher_imports",
            return_value=(
                None,
                lambda typ, address, space, assumed_align: address,
                None,
            ),
        ),
        patch.object(
            launcher,
            "_tcgen05_grouped_dynamic_tensormap_workspace",
            return_value=workspace,
        ),
    ):
        marshal(*inputs)
        shifted = torch.empty(out.numel() + 1, dtype=out.dtype)[1:].view_as(out)
        with pytest.raises(exc.BackendUnsupported, match="16-byte-aligned"):
            marshal(a, weights, offsets, shifted)
        for invalid in (out[:-1], out.T):
            with pytest.raises(
                exc.BackendUnsupported, match="bound device, dtype and layout"
            ):
                marshal(a, weights, offsets, invalid)
        # Another floating-point element type is refused for every kernel,
        # grouped or not.
        with pytest.raises(exc.BackendUnsupported, match=_OTHER_ELEMENT_TYPE):
            marshal(a, weights, offsets, out.view(torch.int16))
        with pytest.raises(exc.BackendUnsupported, match="(?i)alias|overlap"):
            marshal(a, weights, offsets, a)

        # The compiled scheduler visits four groups. Its second weight page
        # cannot become D just because the replacement says B has one group.
        second_page = weights[1] if weights.stride(2) == 1 else weights[1].T
        assert second_page.shape == out.shape and second_page.is_contiguous()
        assert weights.data_ptr() + weights[0].nbytes == second_page.data_ptr()
        with pytest.raises(
            exc.BackendUnsupported, match="bound device, dtype and layout"
        ):
            marshal(a, weights[:1], offsets, second_page)
        with pytest.raises(
            exc.BackendUnsupported, match="bound device, dtype and layout"
        ):
            marshal(a[:-1], weights, offsets, out)
        with pytest.raises(
            exc.BackendUnsupported, match="bound device, dtype and layout"
        ):
            marshal(a, weights.transpose(1, 2), offsets, out)
        with pytest.raises(exc.BackendUnsupported, match=_OTHER_ELEMENT_TYPE):
            marshal(a.view(torch.float16), weights.view(torch.float16), offsets, out)
        with pytest.raises(
            exc.BackendUnsupported,
            match=r"shape \[G \+ 1\]|bound device, dtype and layout",
        ):
            marshal(a, weights, offsets[:-1], out)
        bad_stride = torch.empty(offsets.numel() * 2, dtype=offsets.dtype)[::2]
        for wrong in (offsets.int(), bad_stride):
            with pytest.raises(
                exc.BackendUnsupported, match="bound device, dtype and layout"
            ):
                marshal(a, weights, wrong, out)
        for index in (0, 1, 2, 3):
            with pytest.raises(exc.BackendUnsupported, match="on cuda|device"):
                marshal(*inputs, other_device=index)
        # Build a real intentionally underaligned CPU pointer even for int64;
        # raw launch validation must refuse it before any host/device read.
        bad_offsets = torch.frombuffer(
            bytearray(offsets.nbytes + 1), dtype=offsets.dtype, offset=1
        )
        assert bad_offsets.data_ptr() % offsets.element_size() != 0
        with pytest.raises(exc.BackendUnsupported, match="align"):
            marshal(a, weights, bad_offsets, out)
        for idx in off_boundary:
            old = inputs[idx]
            storage = torch.empty(old.numel() + 1, dtype=old.dtype)
            t = storage[1:].as_strided(old.shape, old.stride())
            assert t.data_ptr() % 16 == 2
            args = list(inputs)
            args[idx] = t
            with pytest.raises(exc.BackendUnsupported, match="align"):
                marshal(*args)


@pytest.mark.parametrize(("cluster", "transpose"), [(1, False), (2, False), (1, True)])
def test_input_output_alias_does_not_reuse_an_immutable_worklist(
    cluster: int, transpose: bool
) -> None:
    require_cute_codegen()
    # All tensor layouts stay identical when the caller changes storage ownership.
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    weights = torch.empty((4, 256, 256), dtype=a.dtype)
    if transpose:
        weights = weights.transpose(1, 2)
    ends = torch.tensor([0, 0, 1, 77, 193])
    out = torch.empty_like(a)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        kernel = _kernel(cluster)
        good = kernel.bind((a, weights, ends, out))
        source = good.to_code(_config(cluster))
        plans = wrapper_plans(source)
        (alias,) = (p for p in plans if p["kind"] == "helion_mma_dag_alias")
        assert alias["stored"] == [False, False, False, True]
        assert len(set(alias["tensor_idx"])) == 4
        (group,) = (
            p for p in plans if p["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group["cluster_m"] == cluster and group["dynamic_d_tensormap"]
        _check_raw_relaunch(plans, alias, (a, weights, ends, out))
        # Distinct Tensor and Storage objects over the same address range.
        overlapping = torch.from_numpy(a.view(torch.int16).numpy()).view(a.dtype)
        alias_bound = kernel.bind((a, weights, ends, overlapping))
        assert alias_bound is not good
        with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
            alias_bound.to_code(_config(cluster))
        assert kernel.bind((a, weights, ends, out)) is good
        # The first call can pass exactly the same tensor twice. It must not
        # poison enrollment for the subsequent call with a detached sink.
        other = _kernel(cluster)
        alias_first = other.bind((a, weights, ends, a))
        with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
            alias_first.to_code(_config(cluster))
        assert other.bind((a, weights, ends, out)).to_code(_config(cluster)) == source


# The column width picks the grouped weights' descriptor (256 divides N: a
# flat [G * N, K] map; 192 leaves a feature tail: the exact rank-3 map).
@pytest.mark.parametrize("width", [256, 192])
def test_mn_immutable_inputs_guard_a_callers_output(width: int) -> None:
    """The M,N schedule's immutable input descriptors read rows of other
    intervals, which nothing observes while the output is disjoint from the
    three reads. A caller's output cannot be proved fresh; the launch guard
    that the N,M worklist uses for it keeps it disjoint, so the M,N schedule
    takes its immutable inputs behind that guard. The bounded D shift stays
    with the fresh-output proof: a config that names it into a caller's
    output is refused. A binding whose output overlaps a read keeps the
    refusal of the immutable inputs."""
    require_cute_codegen()
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    weights = torch.empty((4, 256, 256), dtype=a.dtype)
    ends = torch.tensor([0, 0, 1, 77, 193])
    out = torch.empty_like(a)
    config = _mn_config(width)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        kernel = _mn_kernel(width)
        good = kernel.bind((a, weights, ends, out))
        facts = good.config_spec.tcgen05
        assert facts.grouped_guarded_d_shift_supported
        assert not facts.grouped_d_shift_supported
        source = good.to_code(good.config_spec.normalized_config(config))
        plans = wrapper_plans(source)
        (alias,) = (p for p in plans if p["kind"] == "helion_mma_dag_alias")
        assert alias["stored"] == [False, False, False, True]
        assert len(set(alias["tensor_idx"])) == 4
        (group,) = (
            p for p in plans if p["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group.get("orientation", "mn") == "mn" and group["bn"] == width
        assert group["borrowed_d_dtype"] == "torch.bfloat16"
        # The output keeps its mutable map, built on the device.
        assert not group.get("bounded_output_shift", False)
        assert not group.get("immutable_ab_tensormaps", False)
        assert group["dynamic_d_tensormap"] is True
        (ab,) = (p for p in plans if p["kind"] == "tcgen05_ab_tma")
        assert ab["full_allocation_b"] is True
        assert ab.get("full_allocation_b_rank3", False) is (width == 192)
        _check_raw_relaunch(plans, alias, (a, weights, ends, out))
        # Distinct Tensor and Storage objects over the same address range.
        overlapping = torch.from_numpy(a.view(torch.int16).numpy()).view(a.dtype)
        for aliased in (overlapping, a):
            alias_bound = kernel.bind((a, weights, ends, aliased))
            assert alias_bound is not good
            assert not alias_bound.config_spec.tcgen05.grouped_guarded_d_shift_supported
            with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
                alias_bound.to_code(config)
        assert kernel.bind((a, weights, ends, out)) is good
        # The shift keeps its fresh-output requirement in both orientations.
        for shifted in (
            _mn_config(width, d_shift=True),
            helion.Config.from_dict(
                _config(2).config | {"tcgen05_grouped_d_shift": True}
            ),
        ):
            with pytest.raises(exc.InvalidConfig, match="fresh-output"):
                good.config_spec.normalized_config(shifted)


def test_mn_immutable_a_is_not_guarded_under_64_bit_row_indices() -> None:
    """Grouped weights of 2**31 elements give the kernel 64-bit row
    indices, under which no bind is held. The packed input's immutable
    descriptor is admitted for a caller's output by the guarded proof
    alone, and that proof is not handed to such a bind: the M,N config
    that asks for the descriptor is refused as it is for a caller's output
    that has no guard."""
    require_cute_codegen()
    a = torch.empty((4096, 4096), dtype=torch.bfloat16)
    # torch.empty does not touch the 4 GiB of weights, but it reserves their
    # address space, which a host with strict overcommit may not grant.
    try:
        weights = torch.empty((128, 4096, 4096), dtype=a.dtype)
    except RuntimeError as error:
        pytest.skip(f"needs 4 GiB of address space for untouched weights: {error}")
    ends = torch.arange(129) * 32
    out = torch.empty_like(a)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        bound = _mn_kernel(256, index_dtype=None).bind((a, weights, ends, out))
        assert bound.env.index_dtype is torch.int64
        config = bound.config_spec.normalized_config(_mn_config(256))
        with pytest.raises(exc.BackendUnsupported, match="physical A requires"):
            bound.to_code(config)


def test_worklist_search_repairs_nm_multicast_without_widening_the_tile() -> None:
    # The worklist has two physical CTAs along M. A generic 2x2 mutation
    # must not replace its logical [256, 128] tile with the dense pair's.
    a = torch.empty((256, 512), dtype=torch.bfloat16)
    weights = torch.empty((4, 512, 512), dtype=a.dtype)
    ends = torch.tensor([0, 0, 1, 77, 193])
    out = torch.empty_like(a)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        kernel = _kernel(2)
        bound = kernel.bind((a, weights, ends, out))
        cfg = _config(2)
        candidate = {
            **cfg.config,
            "block_sizes": list(cfg.block_sizes),
            "tcgen05_cluster_n": 2,
        }
        expected = {**cfg.config, "block_sizes": list(cfg.block_sizes)}
        with bound.env:
            bound.config_spec.normalize(candidate, _fix_invalid=True)
            bound.config_spec.normalize(expected, _fix_invalid=True)
        assert candidate == expected
        assert candidate["block_sizes"] == [256, 128, 64]
        assert (candidate["tcgen05_cluster_m"], candidate["tcgen05_cluster_n"]) == (
            2,
            1,
        )
        # The returned schedule must still go through the full allocation
        # proof: an input/output overlap may not pass because its N tile fits.
        config = helion.Config.from_dict(candidate)
        plans = wrapper_plans(bound.to_code(config))
        assert any(plan.get("worklist_metadata") for plan in plans)
        with pytest.raises(exc.BackendUnsupported, match="full-allocation"):
            kernel.bind((a, weights, ends, a)).to_code(config)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("cluster", "transposed_weight", "retire_idle"),
    [
        (1, False, False),
        (2, False, False),
        (1, True, False),
        (2, False, True),
        (2, True, True),
    ],
)
def test_replayed_borrowed_worklist_preserves_inactive_rows(
    cluster: int, transposed_weight: bool, retire_idle: bool
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    a = torch.randint(-2, 3, (256, 256), device=DEVICE).bfloat16()
    weights = torch.randint(-2, 3, (4, 256, 256), device=DEVICE).bfloat16()
    if transposed_weight:
        weights = weights.transpose(1, 2)
    ends = torch.tensor([0, 0, 1, 77, 193], device=DEVICE)
    out = torch.full_like(a, -4096)
    kernel = _kernel(cluster, retire_idle=retire_idle)
    kernel(a, weights, ends, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(a, weights, ends, out)
    original = [0, 0, 1, 77, 193]
    offsets_cases = [original, [0, 33, 33, 34, 201], [0] * 5]
    if retire_idle:
        # Restore both the offsets and the input sign on the final replay.
        # Equal endpoints can still conceal a nonempty interior expert.
        offsets_cases += [[0, 64, 0, 0, 0], [0, 64, 128, 192, 256], [17] * 5, original]
    for offsets in offsets_cases:
        ends.copy_(torch.tensor(offsets, device=DEVICE))
        a.neg_()
        out.fill_(-4096)
        expected = torch.full_like(out, -4096)
        for i, (lo, hi) in enumerate(pairwise(offsets)):
            if lo < hi:
                expected[lo:hi] = (a[lo:hi].float() @ weights[i].float().T).to(a.dtype)
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
def test_a_ring_past_seven_stages_is_launched_on_the_type_of_its_binds_layout() -> None:
    """The function that a bind compiled, called with offsets of another
    integer type than the bind's. The kernel loads each entry by the
    launch's width and converts it to the bind's type. The pair on mutable
    descriptors at five stages is a worklist that the bind had: its plan
    names no type, and 64-bit offsets that 32 bits hold store the bind's
    result at every such launch, as they did. The same pair at eight stages
    is a worklist beyond those: its plan names the type of the bind's
    layout, and 64-bit offsets are refused by name, whatever they hold,
    with nothing stored, under CUDA graph capture as outside it. The bind's
    own offsets are launched, captured and replayed as ever."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    a = torch.randint(-2, 3, (256, 256), device=DEVICE).bfloat16()
    weights = torch.randint(-2, 3, (4, 256, 256), device=DEVICE).bfloat16()
    table = [0, 0, 1, 77, 193]
    ends = torch.tensor(table, dtype=torch.int32, device=DEVICE)
    wider = ends.to(torch.int64)
    out = torch.full_like(a, -4096)
    kernel = _kernel(2, mutable_a=True)
    bound = kernel.bind((a, weights, ends, out))
    pair = kernel.configs[0]
    launches = {}
    for stages, named in ((5, None), (8, "torch.int32")):
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict({**pair.config, "tcgen05_ab_stages": stages})
        )
        assert config["tcgen05_ab_stages"] == stages
        code = bound.to_code(config)
        (plan,) = (
            plan
            for plan in wrapper_plans(code)
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert plan.get("device_layout_dtype") == named
        assert "helion_mma_dag_alias" not in code
        launches[stages] = bound.compile_config(config)
    expected = torch.full_like(out, -4096)
    for i, (lo, hi) in enumerate(pairwise(table)):
        if lo < hi:
            expected[lo:hi] = (a[lo:hi].float() @ weights[i].float().T).to(a.dtype)
    for offsets in (ends, wider, wider, ends):
        out.fill_(-4096)
        launches[5](a, weights, offsets, out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    refusal = (
        "has the element type torch.int64, and its kernel was compiled for torch.int32"
    )
    ring = launches[8]
    out.fill_(-4096)
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        ring(a, weights, wider, out)
    ring(a, weights, ends, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.fill_(-4096)
    # (after a launch of the bind's own type, whose caches a launch of
    # another type must not be served from)
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        ring(a, weights, wider, out)
    torch.cuda.synchronize()
    assert bool((out == -4096).all())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            ring(a, weights, wider, out)
        ring(a, weights, ends, out)
    out.fill_(-4096)
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# The widths of ``test_mn_immutable_inputs_guard_a_callers_output``.
@pytest.mark.cuda
@pytest.mark.parametrize("width", [256, 192])
def test_replayed_borrowed_mn_worklist_preserves_inactive_rows(width: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")
    a = torch.randint(-2, 3, (256, 256), device=DEVICE).bfloat16()
    weights = torch.randint(-2, 3, (4, 256, 256), device=DEVICE).bfloat16()
    ends = torch.tensor([0, 0, 1, 77, 193], device=DEVICE)
    out = torch.full_like(a, -4096)
    kernel = _mn_kernel(width)
    kernel(a, weights, ends, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(a, weights, ends, out)
    # empty, one-row, tile-straddling and full intervals; rows after the last
    # interval and before the first keep the caller's values
    for offsets in (
        [0, 0, 1, 77, 193],
        [0, 33, 33, 34, 201],
        [0] * 5,
        [0, 64, 128, 192, 256],
        [17, 17, 150, 150, 256],
    ):
        ends.copy_(torch.tensor(offsets, device=DEVICE))
        a.neg_()
        out.fill_(-4096)
        expected = torch.full_like(out, -4096)
        for i, (lo, hi) in enumerate(pairwise(offsets)):
            if lo < hi:
                expected[lo:hi] = (a[lo:hi].float() @ weights[i].float().T).to(a.dtype)
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # A binding whose output is one of the reads has no guard to stand
    # behind: the immutable A is refused at codegen.
    with pytest.raises(
        exc.BackendUnsupported, match="(?i)alias|overlap|full-allocation"
    ):
        kernel(a, weights, ends, a)


@pytest.mark.parametrize("transpose", [False, True])
def test_retire_idle_preserves_physical_scheduler_and_guards_caller_output(
    transpose: bool,
) -> None:
    require_cute_codegen()
    # (the marker that kernels outside the repository read before they pin
    # these workers)
    assert grouped_balanced_workers.GROUPED_RETIRE_IDLE_ABI == 1
    key = "tcgen05_grouped_balanced_workers"
    a = torch.empty((256, 256), dtype=torch.bfloat16)
    w = torch.empty((4, 256, 256), dtype=a.dtype)
    if transpose:
        w = w.transpose(1, 2)
    # Matching first/last offsets conceal a live interior interval.
    offsets = torch.tensor([0, -5, 65, 0, 0])
    out = torch.empty_like(a)
    with cpu_render_target(GB300, mma_support=default_cute_mma_support()):
        kernel = _kernel(2)
        bound = kernel.bind((a, w, offsets, out))
        cfg = _config(2)
        cfg.config.pop("tcgen05_grouped_full_allocation_a")
        cfg.config[key] = "retire_idle"
        assert bound.config_spec.tcgen05.grouped_retire_idle_supported
        source = bound.to_code(bound.config_spec.normalized_config(cfg))
        plans = wrapper_plans(source)
        (group,) = (
            p for p in plans if p["kind"] == "tcgen05_grouped_static_persistent"
        )
        (alias,) = (p for p in plans if p["kind"] == "helion_mma_dag_alias")
        assert group["balanced_workers"] == "retire_idle"
        assert group["orientation"] == "nm" and group["dynamic_d_tensormap"]
        assert alias["stored"] == [False, False, False, True]
        _check_raw_relaunch(plans, alias, (a, w, offsets, out))
        tree = ast.parse(source)
        (branch,) = (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If) and "grouped_total_tiles" in ast.unparse(n.test)
        )
        assert "tcgen05_grouped_virtual_grid = cute.arch.grid_dim()" in "\n".join(
            source.splitlines()[: branch.lineno - 1]
        )
        assert "tcgen05_balance_waves" not in source
        calls = [
            ast.unparse(n.func) for n in ast.walk(branch) if isinstance(n, ast.Call)
        ]
        assert "cutlass.utils.TmemAllocator" in calls and any(
            c.endswith(".free") for c in calls
        )
        for f in (
            "cutlass.utils.TmemAllocator",
            "cutlass.utils.StaticPersistentGroupTileScheduler.create",
        ):
            assert calls.count(f) == sum(
                isinstance(n, ast.Call) and ast.unparse(n.func) == f
                for n in ast.walk(tree)
            )
        alias_binding = kernel.bind((a, w, offsets, a))
        assert not alias_binding.config_spec.tcgen05.grouped_retire_idle_supported
        with pytest.raises(exc.InvalidConfig):
            alias_binding.config_spec.normalized_config(cfg)
