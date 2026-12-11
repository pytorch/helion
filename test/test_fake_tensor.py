from __future__ import annotations

import operator
import warnings

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler.fake_tensor import create_fake_tensor_mode
from helion._compiler.host_range import _range_operands_need_observation
from helion._compiler.host_range import _range_wrapper_result
from helion._compiler.host_range import observe_shape_only_arange
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def test_fresh_range_observations_preserve_the_installed_fake_and_out() -> None:
    cpu = torch.device("cpu")
    n = 2**53
    with create_fake_tensor_mode(ShapeEnv()):
        existing = {
            end: torch.arange(n, n + end, dtype=torch.float32, device=cpu).numel()
            for end in (3, 4)
        }
        original_out = torch.empty(0, dtype=torch.float32, device=cpu)
        original_mutable = torch.arange(n, n + 3, out=original_out).shape
    mode = create_fake_tensor_mode(ShapeEnv())
    observed = []
    with (
        mode,
        observe_shape_only_arange(
            mode, lambda: True, lambda count: observed.append(True)
        ),
    ):
        for end in (3, 4):
            observed.clear()
            assert (
                torch.arange(n, n + end, dtype=torch.float32, device=cpu).numel()
                == existing[end]
            )
            assert observed == [True]
        observed.clear()
        out = torch.empty(0, dtype=torch.float32, device=cpu)
        assert torch.arange(n, n + 3, out=out) is out
        assert out.shape == original_mutable
        assert torch.arange(8, dtype=torch.int64).numel() == 8
        assert not observed

    # Recent native builds accept these unsigned scalar endpoints for a
    # floating output. Both round to the same double, producing no elements.
    try:
        wide = torch.arange(2**63 + 5, 2**63 + 7, dtype=torch.float32, device=cpu)
    except RuntimeError:
        return
    with (
        mode,
        observe_shape_only_arange(
            mode, lambda: True, lambda count: observed.append(True)
        ),
    ):
        example = torch.arange(2**63 + 5, 2**63 + 7, dtype=torch.float32, device=cpu)
        assert example.numel() == wide.numel() or observed


def test_host_arange_preserves_installed_pinned_factory_behavior() -> None:
    def observe(start, stop):
        try:
            selected = torch.arange(start, stop, dtype=torch.float32, pin_memory=True)
        except RuntimeError as error:
            return type(error), str(error)
        return selected.shape, selected.is_pinned(), selected[:0].is_pinned()

    for start, stop in ((0, 2), (2**53, 2**53 + 3)):
        with create_fake_tensor_mode(ShapeEnv()):
            installed = observe(start, stop)
        mode = create_fake_tensor_mode(ShapeEnv())
        with mode, observe_shape_only_arange(mode, lambda: True, lambda count: None):
            assert observe(start, stop) == installed


def test_mutable_arange_keeps_the_installed_value_and_layout() -> None:
    def observe():
        scalar = torch.tensor([0])
        torch.arange(7, 8, out=scalar)
        base = torch.empty((2, 2), dtype=torch.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = torch.arange(2**53, 2**53 + 3, 1.0, out=base)
        one_arg = torch.empty(0, dtype=torch.int64)
        returned = torch.arange(3, out=one_arg)
        return (
            scalar.item(),
            result is base,
            tuple(result.shape),
            result.stride(),
            returned is one_arg,
            tuple(returned.shape),
            returned.stride(),
        )

    with create_fake_tensor_mode(ShapeEnv()):
        installed = observe()
    mode = create_fake_tensor_mode(ShapeEnv())
    with mode, observe_shape_only_arange(mode, lambda: True, lambda count: None):
        assert observe() == installed


def test_an_unrelated_default_mapping_is_never_inspected() -> None:
    class UnrelatedDefaults(dict):
        def values(self):
            raise AssertionError("an unrelated host function was inspected")

    def size(arg, *, value=1):
        return arg + value

    size.__kwdefaults__ = UnrelatedDefaults(value=1)
    assert _range_wrapper_result(size) is None

    class RejectEquality(type):
        def __eq__(self, other):
            raise AssertionError("an unrelated default class was compared")

        __hash__ = type.__hash__

    class Default(metaclass=RejectEquality):
        pass

    default = Default()

    def unrelated(obj=default):
        return obj.arange(3)

    assert _range_wrapper_result(unrelated) is None


def test_a_native_fractional_range_at_the_upper_signed_boundary() -> None:
    start = float(2**63)
    cpu = torch.device("cpu")

    def count(args, dtype=torch.int32) -> int | str:
        try:
            return torch.arange(*args, dtype=dtype, device=cpu).numel()
        except RuntimeError as error:
            return str(error)

    for args, expected in (
        ((start, float(2**63 - 4096), -0.5), 8192),
        ((start, float(2**63 - 12288), -1.5), 8192),
        ((start, float(2**63 - 12288), -2), 6144),
        ((start, float(2**63 + 8192)), 8192),
        ((0, 1, start), 1),
        ((1, 0, -start), 1),
    ):
        physical = count(args)
        with create_fake_tensor_mode(ShapeEnv()):
            installed = count(args)
        mode = create_fake_tensor_mode(ShapeEnv())
        with mode, observe_shape_only_arange(mode, lambda: True, lambda n: None):
            if isinstance(physical, int):
                assert physical == expected
                assert count(args) == physical
            else:
                assert count(args) == installed

    # The native int64 count can depend on the installed conversion. Two
    # equal endpoints use the same converted value and their difference is zero.
    for args, allowed in (
        ((0, 1, start), (0, 1)),
        ((start, start, 1), (0,)),
        ((start, start, -1), (0,)),
        ((start, start, start), (0,)),
        ((start, 2**63 - 2, -1), (1, 2)),
        # Some ATen versions round the ascending endpoints together.
        ((2**63 - 2, start, 1), (0, 1, 2)),
        ((start, 2**63 - 1, -1), (0, 1)),
        ((2**63 - 1, start, 1), (0, 1)),
    ):
        physical = count(args, torch.int64)
        with create_fake_tensor_mode(ShapeEnv()):
            installed = count(args, torch.int64)
        mode = create_fake_tensor_mode(ShapeEnv())
        observed: list[int] = []
        with mode, observe_shape_only_arange(mode, lambda: True, observed.append):
            if isinstance(physical, int):
                assert physical in allowed
                # A valid fake provides the hint for the emitted size read.
                # Recover the physical count only when constructing it fails.
                hint = installed if isinstance(installed, int) else physical
                assert count(args, torch.int64) == hint
                assert observed == [hint]
            else:
                assert count(args, torch.int64) == installed


def test_ignored_keyword_default_keys_do_not_run_during_range_recognition() -> None:
    class ForeignKey:
        guarded = False

        def __hash__(self):
            if self.guarded:
                raise AssertionError("an ignored default key was hashed")
            return 528

    def forwarded(end):
        return torch.arange(end)

    def with_keyword(*, end):
        return torch.arange(end)

    key = ForeignKey()
    defaults = {key: 7}
    forwarded.__kwdefaults__ = defaults
    with_keyword.__kwdefaults__ = defaults
    key.guarded = True
    assert _range_wrapper_result(forwarded) == "tensor"
    assert not _range_operands_need_observation(forwarded, 1, set())
    assert _range_wrapper_result(with_keyword) is None


def test_a_forwarded_range_is_the_callee() -> None:
    def forwarded(end):
        return torch.arange(end)

    def consumed(callback):
        return callback(torch.arange, 2**53)

    assert _range_wrapper_result(forwarded) == "tensor"
    assert _range_wrapper_result(consumed) is None


def test_a_fractional_step_counts_a_large_narrow_integer_range() -> None:
    cpu = torch.device("cpu")
    actual = torch.arange(0, 3075, 0.75, dtype=torch.int32, device=cpu)
    assert actual.numel() == 4100
    mode = create_fake_tensor_mode(ShapeEnv())
    observed = []
    with mode, observe_shape_only_arange(mode, lambda: True, observed.append):
        value = torch.arange(0, 3075, 0.75, dtype=torch.int32, device=cpu)
        assert value.numel() == 4100 and observed == [4100]


def test_fake_tensor_mode_supports_cond() -> None:
    with create_fake_tensor_mode(ShapeEnv()):
        x = torch.empty(4)
        pred = torch.empty((), dtype=torch.bool)
        result = torch.ops.higher_order.cond(
            pred, lambda x: x + 1, lambda x: x - 1, (x,)
        )
        assert result.shape == x.shape
        assert result.dtype == x.dtype


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Compiler matmul facts are not collected in ref eager mode")
@pytest.mark.parametrize("queries,keys", [(128, 128), (128, 256), (256, 128)])
def test_bmm_cast_keeps_distinct_tile_axes(queries: int, keys: int) -> None:
    @helion.kernel(static_shapes=True)
    def bmm_chain(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batches = q.size(0)
        heads = hl.specialize(q.size(1))
        queries = q.size(2)
        dim = hl.specialize(q.size(3))
        keys = k.size(2)
        out = torch.empty_like(q)
        for batch in hl.grid(batches):
            for tile_q in hl.tile(queries):
                query = q[batch, :, tile_q, :]
                acc = hl.zeros([heads, tile_q, dim], dtype=torch.float32)
                for tile_k in hl.tile(keys):
                    key = k[batch, :, tile_k, :]
                    value = v[batch, :, tile_k, :]
                    scores = torch.bmm(
                        query,
                        key.transpose(-2, -1),
                        torch.float32,
                    )
                    acc = acc + torch.bmm(scores.to(value.dtype), value)
                out[batch, :, tile_q, :] = acc.to(out.dtype)
        return out

    # Binding CPU tensors exercises FakeTensor tracing without launching kernels.
    # The two tile axes and the fixed head dimension all have the representative
    # extent 64; casting the first bmm must retain their distinct identities.
    bound = bmm_chain.bind(
        tuple(
            torch.empty(shape, dtype=torch.float16)
            for shape in ((2, 4, queries, 64), (2, 4, keys, 64), (2, 4, keys, 64))
        )
    )
    qk, pv = bound.config_spec.matmul_facts
    assert qk.m_block_id is not None
    assert qk.n_block_id is not None
    assert qk.m_block_id != qk.n_block_id
    assert pv.m_block_id == qk.m_block_id
    assert pv.k_block_id == qk.n_block_id
    assert (pv.static_m, pv.static_n, pv.static_k) == (queries, 64, keys)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Binding traces the kernel only outside ref eager mode")
def test_dot_acc_carry_beside_a_running_max() -> None:
    @helion.kernel(static_shapes=True)
    def softmax_pv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, m, d = q.size()
        n = k.size(1)
        d = hl.specialize(d)
        out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
        for tile_b, tile_m in hl.tile([b, m]):
            m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
            acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
            for tile_n in hl.tile(n):
                key = k[tile_b, tile_n, :]
                scores = torch.bmm(
                    q[tile_b, tile_m, :], key.transpose(-2, -1), torch.float32
                )
                m_ij = torch.maximum(m_i, torch.amax(scores, -1))
                acc = acc * torch.exp(m_i - m_ij)[:, :, None]
                p = torch.exp(scores - m_ij[:, :, None])
                acc = hl.dot(p.to(v.dtype), v[tile_b, tile_n, :], acc=acc)
                m_i = m_ij
            out[tile_b, tile_m, :] = acc
        return out

    # Binding CPU tensors traces the kernel without launching it. hl.dot's
    # result has acc's shape, so the carry keeps its own dims beside the
    # running max; from the operands' dims it raised ShapeMismatch.
    softmax_pv.bind(
        tuple(
            torch.empty(shape, dtype=torch.float16)
            for shape in ((2, 128, 64), (2, 256, 64), (2, 256, 64))
        )
    )


@helion.kernel(config=helion.Config(block_sizes=[64]), static_shapes=True)
def _tile_groups(x: torch.Tensor, group: int) -> torch.Tensor:
    group = hl.specialize(group)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + tile.begin // group
    return out


@helion.kernel(config=helion.Config(block_sizes=[64]), static_shapes=True)
def _tile_double_groups(x: torch.Tensor, group: int) -> torch.Tensor:
    group = hl.specialize(2 * group)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + tile.begin // group
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Inspects the compiled device IR, absent in ref eager mode")
@pytest.mark.parametrize(
    ("kernel", "group"), [(_tile_groups, 128), (_tile_double_groups, 64)]
)
def test_profiler_keeps_specialized_scalars_constant(
    kernel: helion.Kernel, group: int
) -> None:
    """``hl.specialize`` folds an int argument into the device code as a
    literal through the shape-env replacement its guard installs (``u0 ->
    128``, or ``u0 -> 64`` for ``hl.specialize(2 * u0)``). Inside a
    torch.profiler context the compile suppresses guards
    (test_misc.py::test_profiler_does_not_concretize_block_vars), which used
    to drop that replacement too: the device graph kept the symbol, and
    pattern matchers expecting the literal (the CuTe flex envelopes'
    ``m_begin // QB`` table index) declined."""
    # Binding CPU tensors traces the kernel without launching it. The session
    # also records CUDA activity where CUDA is available: on torch 2.13, a
    # CPU-only first session in a process leaves every later CUDA trace of
    # the process empty, which turns off the kernel timer of the tests that
    # share this pytest worker (test_l2_flush_sweep.py).
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities):
        bound = kernel.bind((torch.randn([1024]), group))
    divisors = [
        node.args[1]
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is operator.floordiv
    ]
    assert divisors == [128]
