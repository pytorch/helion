from __future__ import annotations

import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize
from torch.testing._internal.common_utils import subtest

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfPallas
from helion._testing import skipIfPallasInterpret
from helion._testing import skipIfPallasTpu
from helion._testing import skipUnlessPallas
from helion._testing import xfailIfPallasInterpret
import helion.language as hl

# TODO(tcombes): JAX Pallas interpret mode can't trace these emit_pipeline
# kernels. The jagged reads use a dynamic pl.ds / BoundedSlice BlockSpec.
# They pass on real TPU. Drop the xfail when interpret supports them.
_XFAIL_INTERPRET = (
    "emit_pipeline dynamic pl.ds / program_id BlockSpecs unsupported in JAX "
    "Pallas interpret mode"
)

# Inner-loop lowerings that support ordered carry.
_LOOP_TYPES = ["fori_loop", "emit_pipeline"]

# The same, for tests that run the kernel. emit_pipeline hands the jagged window
# to a BlockSpec whose block size is a runtime value, which interpret mode cannot
# trace (_XFAIL_INTERPRET); fori_loop copies the window with DMAs between ref
# slices, which interpret mode runs as plain dynamic slices.
_LOOP_TYPES_XFAIL_INTERPRET = [
    subtest(
        loop_type,
        name=loop_type,
        decorators=[xfailIfPallasInterpret(_XFAIL_INTERPRET)]
        if loop_type == "emit_pipeline"
        else [],
    )
    for loop_type in _LOOP_TYPES
]

_LOOP_TYPE_CALL = {
    "fori_loop": "jax.lax.fori_loop",
    "emit_pipeline": "pltpu.emit_pipeline",
}


# out[s:e] = jagged[s:e] @ dense[g] for each group g delimited by seq_offsets.
# The row tile hl.tile(s, e) has runtime bounds; unaligned group boundaries make
# adjacent groups share an output row, which the ordered carry stitches.
@helion.kernel(backend="pallas")
def jagged_dense_bmm(
    seq_offsets: torch.Tensor, jagged: torch.Tensor, dense: torch.Tensor
) -> torch.Tensor:
    L, D = jagged.shape
    B, D2, K = dense.shape
    assert D == D2
    out = torch.empty((L, K), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s = seq_offsets[g]
        e = seq_offsets[g + 1]
        for st in hl.tile(s, e):
            for kt in hl.tile(0, K):
                acc = hl.zeros([st, kt], dtype=torch.float32)
                for dt in hl.tile(0, D):
                    acc = acc + torch.matmul(jagged[st, dt], dense[g, dt, kt])
                out[st, kt] = acc
    return out


@helion.kernel(backend="pallas")
def jagged_dense_bmm_2d_loop(
    seq_offsets: torch.Tensor, jagged: torch.Tensor, dense: torch.Tensor
) -> torch.Tensor:
    L, D = jagged.shape
    B, D2, K = dense.shape
    assert D == D2
    out = torch.empty((L, K), dtype=jagged.dtype, device=jagged.device)
    for g in hl.grid(B):
        s = seq_offsets[g]
        e = seq_offsets[g + 1]
        for st, kt in hl.tile((s, 0), (e, K)):
            acc = hl.zeros([st, kt], dtype=torch.float32)
            for dt in hl.tile(0, D):
                acc = acc + torch.matmul(jagged[st, dt], dense[g, dt, kt])
            out[st, kt] = acc
    return out


_BMM_KERNELS = [
    jagged_dense_bmm,
    jagged_dense_bmm_2d_loop,
]


def _ref_jagged_bmm(
    seq_offsets: torch.Tensor, jagged: torch.Tensor, dense: torch.Tensor
) -> torch.Tensor:
    out = torch.empty(
        (jagged.shape[0], dense.shape[2]), dtype=jagged.dtype, device=jagged.device
    )
    for g in range(dense.shape[0]):
        s, e = int(seq_offsets[g]), int(seq_offsets[g + 1])
        if e > s:
            out[s:e] = jagged[s:e] @ dense[g]
    return out


def _inputs(offsets: list[int], D: int, K: int, dtype: torch.dtype):
    seq_offsets = torch.tensor(offsets, dtype=torch.int32, device=DEVICE)
    L, B = offsets[-1], len(offsets) - 1
    torch.manual_seed(0)
    jagged = torch.randn((L, D), dtype=dtype, device=DEVICE)
    dense = torch.randn((B, D, K), dtype=dtype, device=DEVICE)
    return seq_offsets, jagged, dense


def _run(seq_offsets, jagged, dense, block_sizes, loop_type, kernel=jagged_dense_bmm):
    return code_and_output(
        kernel,
        (seq_offsets, jagged, dense),
        block_sizes=block_sizes,
        pallas_loop_type=loop_type,
    )


# bf16 with the kernel's f32-accumulating MXU matches a single torch matmul of
# the same group bit-for-bit (single D-tile), so the default tolerances hold.
@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedCarrySimple(TestCase):
    """Minimal kernels that isolate one carry behaviour each."""

    @parametrize("kernel", _BMM_KERNELS)
    def test_default_config(self, kernel) -> None:
        # With no config overrides, jagged tiles use fori_loop. Check that both
        # groups retain their results across the unaligned boundary at row 13.
        seq_offsets, jagged, dense = _inputs([0, 13, 25], 128, 128, torch.bfloat16)
        code, out = code_and_output(kernel, (seq_offsets, jagged, dense))
        self.assertIn(_LOOP_TYPE_CALL["fori_loop"], code)
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_single_group(self, dtype: torch.dtype, kernel, loop_type: str) -> None:
        # One group: exercises the aligned-enclosing read and the tail mask,
        # with no carry between groups.
        seq_offsets, jagged, dense = _inputs([0, 20], 128, 128, dtype)
        _code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_aligned_groups_carry_dormant(
        self, dtype: torch.dtype, kernel, loop_type: str
    ) -> None:
        # Aligned boundaries: carry path is emitted but its runtime guard never fires.
        seq_offsets, jagged, dense = _inputs([0, 16, 32], 128, 128, dtype)
        code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        self.assertIn("pl.program_id(0) == 0", code)
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_carry_keeps_both_groups(self, kernel, loop_type: str) -> None:
        # Two groups [0, 3) and [3, 16) share the [0, 16) boundary.  With
        # identity weights out == jagged, so a clobbered carry would be obvious.
        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = (
            torch.arange(1, 17, dtype=torch.bfloat16, device=DEVICE)[:, None]
            .expand(16, 128)
            .contiguous()
        )
        eye = torch.eye(128, dtype=torch.bfloat16, device=DEVICE)
        _code, out = _run(
            seq_offsets,
            jagged,
            torch.stack([eye, eye]),
            [16, 128, 128],
            loop_type,
            kernel=kernel,
        )
        torch.testing.assert_close(out, jagged)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_carry_masks_bias_add(self, dtype: torch.dtype, loop_type: str) -> None:
        # Additive map across a shared boundary: groups [0, 3) and [3, 16) over-
        # read each other's rows (loaded as 0).  Unless the store value is masked,
        # those rows write 0 + 1.0 and the carry folds a stray 1.0 into the result.
        @helion.kernel(backend="pallas")
        def jagged_add_one(seq_offsets, jagged):
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s, e = seq_offsets[g], seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[st, dt] = jagged[st, dt] + 1.0
            return out

        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((16, 128), dtype=dtype, device=DEVICE)
        _code, out = code_and_output(
            jagged_add_one,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(out, jagged + 1.0)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_carry_separate_outputs(self, dtype: torch.dtype, loop_type: str) -> None:
        # Two stores share one jagged tile: each must carry into its own scratch,
        # otherwise out2's boundary save clobbers out1's.
        @helion.kernel(backend="pallas")
        def jagged_add_two(seq_offsets, jagged):
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out1 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            out2 = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s, e = seq_offsets[g], seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        val = jagged[st, dt]
                        out1[st, dt] = val + 1.0
                        out2[st, dt] = val + 2.0
            return out1, out2

        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((16, 128), dtype=dtype, device=DEVICE)
        _code, (o1, o2) = code_and_output(
            jagged_add_two,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(o1, jagged + 1.0)
        torch.testing.assert_close(o2, jagged + 2.0)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("loop_type", _LOOP_TYPES)
    def test_carry_scalar_branch_store(
        self, dtype: torch.dtype, loop_type: str
    ) -> None:
        # Two groups take different if/else branches across a shared boundary.
        @helion.kernel(backend="pallas")
        def jagged_branch(seq_offsets, jagged):
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        v = jagged[st, dt]
                        if e - s > 8:
                            out[st, dt] = v + 1.0
                        else:
                            out[st, dt] = v * 2.0
            return out

        seq_offsets = torch.tensor([0, 3, 16], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((16, 128), dtype=dtype, device=DEVICE)
        code, out = code_and_output(
            jagged_branch,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        self.assertIn("lax.cond", code)
        expected = torch.empty_like(jagged)
        for g in range(2):
            s, e = int(seq_offsets[g]), int(seq_offsets[g + 1])
            expected[s:e] = jagged[s:e] + 1.0 if (e - s) > 8 else jagged[s:e] * 2.0
        torch.testing.assert_close(out, expected)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_carry_scalar_branch_load(self, dtype: torch.dtype, loop_type: str) -> None:
        # The row load sits under a scalar branch, and the last group's aligned
        # row window (48..80 for bf16) extends past L=64, which is itself a
        # multiple of block_row=32. All three groups must match the reference.
        @helion.kernel(backend="pallas")
        def jagged_branch_load(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, dense: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B, D, K = dense.shape
            out = torch.empty((L, K), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for kt in hl.tile(0, K):
                        acc = hl.zeros([st, kt], dtype=torch.float32)
                        for dt in hl.tile(0, D):
                            if e - s > 0:
                                acc = acc + torch.matmul(
                                    jagged[st, dt], dense[g, dt, kt]
                                )
                        out[st, kt] = acc
            return out

        seq_offsets, jagged, dense = _inputs([0, 29, 61, 64], 128, 128, dtype)
        code, out = _run(
            seq_offsets,
            jagged,
            dense,
            [32, 128, 128],
            loop_type,
            kernel=jagged_branch_load,
        )
        self.assertIn("lax.cond", code)
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))


# bf16 with the kernel's f32-accumulating MXU matches a single torch matmul of
# the same group bit-for-bit (single D-tile), so the default tolerances hold.
@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedCarryBmm(TestCase):
    """The carry across the full configuration matrix (group counts, block vs
    group size, multiple column tiles, the non-matmul map-axis form)."""

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize(
        "offsets",
        [
            [0, 13, 25],  # shared boundary
            [0, 20, 50],  # multi-row groups
            [0, 3, 7, 16],  # several tiny groups in one boundary (cumulative carry)
        ],
    )
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_block_eq_sublane(
        self, dtype: torch.dtype, offsets: list[int], kernel, loop_type: str
    ) -> None:
        seq_offsets, jagged, dense = _inputs(offsets, 128, 128, dtype)
        code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        self.assertIn(_LOOP_TYPE_CALL[loop_type], code)
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_block_gt_group(
        self, dtype: torch.dtype, kernel, loop_type: str
    ) -> None:
        # Two groups (13 rows) are smaller than block_row=32, total L=200 >> block_row.
        seq_offsets, jagged, dense = _inputs([0, 13, 100, 113, 200], 128, 128, dtype)
        _code, out = _run(
            seq_offsets, jagged, dense, [32, 128, 128], loop_type, kernel=kernel
        )
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize(
        "case",
        [
            # Total L=25 < block_row=32: the only row tile is partial.
            subtest(([0, 13, 25], 128, 32), name="short_rows"),
            # Total K=64 < block_col=128: the only column tile is partial.
            subtest(([0, 13, 25, 40], 64, 16), name="short_columns"),
        ],
    )
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_partial_last_tile(
        self, dtype: torch.dtype, case, kernel, loop_type: str
    ) -> None:
        # The carry store writes the full (block_row, block_col) block even when
        # the output's last tile along rows or columns is partial.
        offsets, K, block_row = case
        seq_offsets, jagged, dense = _inputs(offsets, 128, K, dtype)
        _code, out = _run(
            seq_offsets, jagged, dense, [block_row, 128, 128], loop_type, kernel=kernel
        )
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_multi_k_tile(self, dtype: torch.dtype, kernel, loop_type: str) -> None:
        # K=256 with block_col=128 gives two output-column tiles; the carry stacks
        # the per-column-tile boundaries along its scratch row dim.
        seq_offsets, jagged, dense = _inputs([0, 17, 40, 71], 128, 256, dtype)
        _code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_many_groups(self, dtype: torch.dtype, kernel, loop_type: str) -> None:
        # 50 unaligned groups; carry scratch is per column-tile, not per group.
        offsets = list(range(0, 13 * 51, 13))  # 50 groups
        seq_offsets, jagged, dense = _inputs(offsets, 128, 128, dtype)
        code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        self.assertIn("carry", code)
        torch.testing.assert_close(out, _ref_jagged_bmm(seq_offsets, jagged, dense))

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    @parametrize(
        "offsets",
        [
            [0, 0, 16],  # leading empty
            [5, 5, 13, 16],  # leading empty at unaligned non-zero offset
            [0, 5, 5, 5, 20],  # interior and repeated empties at an unaligned row
            [0, 16, 16],  # trailing empty
        ],
    )
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_empty_groups(
        self, dtype: torch.dtype, offsets: list[int], kernel, loop_type: str
    ) -> None:
        # Zero-length groups (s == e) iterate no tiles; carry threads the neighbours.
        seq_offsets, jagged, dense = _inputs(offsets, 128, 128, dtype)
        code, out = _run(
            seq_offsets, jagged, dense, [16, 128, 128], loop_type, kernel=kernel
        )
        self.assertIn("jnp.where(e > s, ", code)
        ref = _ref_jagged_bmm(seq_offsets, jagged, dense)
        torch.testing.assert_close(out[offsets[0] :], ref[offsets[0] :])

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_pad_rows_zeroed(self, loop_type: str) -> None:
        # Unowned rows in a non-empty group's S-aligned window ([offs[0] - offs[0] % S,
        # offs[0])) are zeroed, while an empty group ([5, 5]) writes nothing.
        @helion.kernel(backend="pallas")
        def jagged_bmm_into(
            seq_offsets: torch.Tensor,
            jagged: torch.Tensor,
            dense: torch.Tensor,
            out: torch.Tensor,
        ) -> torch.Tensor:
            B, D, K = dense.shape
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st, kt in hl.tile((s, 0), (e, K)):
                    acc = hl.zeros([st, kt], dtype=torch.float32)
                    for dt in hl.tile(0, D):
                        acc = acc + torch.matmul(jagged[st, dt], dense[g, dt, kt])
                    out[st, kt] = acc.to(out.dtype)
            return out

        seq_offsets, jagged, dense = _inputs(
            [5, 5, 13, 61, 192], 128, 128, torch.bfloat16
        )
        out = torch.full(
            (jagged.shape[0], dense.shape[2]),
            7,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        _code, res = code_and_output(
            jagged_bmm_into,
            (seq_offsets, jagged, dense, out),
            block_sizes=[32, 128, 128],
            pallas_loop_type=loop_type,
        )
        ref = _ref_jagged_bmm(seq_offsets, jagged, dense)
        torch.testing.assert_close(res[:5], torch.zeros_like(res[:5]))
        empty_offsets = torch.tensor([5, 5], dtype=torch.int32, device=DEVICE)
        empty_out = torch.full_like(out[:32], 7)
        _code, empty_res = code_and_output(
            jagged_bmm_into,
            (empty_offsets, jagged[:32], dense[:1], empty_out),
            block_sizes=[32, 128, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(empty_res, torch.full_like(empty_res, 7))
        torch.testing.assert_close(res[5:], ref[5:])

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_elementwise_map_axis(self, loop_type: str) -> None:
        # A non-matmul map-axis store, out[st] = 2 * jagged[st], carried across
        # the boundary two groups share, exactly as the matmul case is.
        @helion.kernel(backend="pallas")
        def jagged_scale(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[st, dt] = jagged[st, dt] * 2
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        _code, out = code_and_output(
            jagged_scale,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(out, jagged * 2)

    @parametrize("dynamic_cols", [True, False])
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_dynamic_rows(self, dynamic_cols: bool, loop_type: str) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def jagged_scale_dyn(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, dynamic_cols: hl.constexpr
        ) -> torch.Tensor:
            L, D = jagged.shape
            if not dynamic_cols:
                D = hl.specialize(D)
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[st, dt] = jagged[st, dt] * 2.0
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        compiled = jagged_scale_dyn.bind(
            (seq_offsets, jagged, dynamic_cols)
        ).compile_config(
            helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
        )
        # A warmed wrapper must derive its work count from the live offset
        # table. A constant two-group grid would leave the last rows untouched.
        for offsets in (seq_offsets, seq_offsets.new_tensor([0, 7, 13, 25])):
            out = compiled(offsets, jagged, dynamic_cols)
            torch.testing.assert_close(out, jagged * 2)

    @parametrize(
        "case",
        [
            subtest((8, 128, torch.float32), name="load_only_d8_f32"),
            subtest((64, 64, torch.bfloat16), name="load_and_store_64_bf16"),
            subtest((64, 64, torch.float32), name="load_and_store_64_f32"),
            subtest((8, 8, torch.float32), name="load_and_store_8_f32"),
        ],
    )
    @parametrize(
        "offsets",
        [
            subtest([0, 13, 61, 192], name="unaligned_groups"),
        ],
    )
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_bmm_unaligned_full_dim_dynamic_shapes(
        self,
        case: tuple[int, int, torch.dtype],
        offsets: list[int],
        kernel,
        loop_type: str,
    ) -> None:
        # With static_shapes=False, minor dims narrower than 128 lanes lower
        # through the ordered carry when the block covers the full tensor dim
        # (block_d == D, block_k == K).
        d, k, dtype = case
        seq_offsets, jagged, dense = _inputs(offsets, d, k, dtype)
        dynamic_kernel = helion.kernel(kernel.fn, backend="pallas", static_shapes=False)
        code, out = _run(
            seq_offsets,
            jagged,
            dense,
            [16, k, d],
            loop_type,
            kernel=dynamic_kernel,
        )
        self.assertIn("carry", code)
        self.assertNotIn("one_hot", code)
        ref = _ref_jagged_bmm(seq_offsets, jagged, dense)
        torch.testing.assert_close(out[offsets[0] :], ref[offsets[0] :])


def _ref_jagged_row_sum(seq_offsets: torch.Tensor, jagged: torch.Tensor):
    ref = torch.zeros(
        (seq_offsets.numel() - 1, jagged.shape[1]),
        dtype=torch.float32,
        device=jagged.device,
    )
    for g in range(ref.shape[0]):
        s, e = int(seq_offsets[g]), int(seq_offsets[g + 1])
        ref[g] = jagged[s:e].float().sum(0)
    return ref


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasMultipleOfPromises(TestCase):
    """What we are willing to assert to Mosaic about a runtime row offset."""

    @parametrize("loop_type", _LOOP_TYPES)
    def test_direct_row_window_gets_no_sublane_promise(self, loop_type: str) -> None:
        # A jagged row that is only ever read must not be promised a sublane
        # alignment, because nothing rounded its window down.
        @helion.kernel(backend="pallas")
        def nested_direct_window(
            seq_offsets: torch.Tensor,
            outer_read: torch.Tensor,
            nested_read: torch.Tensor,
            dense_out: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _, width = nested_read.shape
            groups = seq_offsets.size(0) - 1
            scalar_out = torch.empty(
                (groups,), dtype=torch.float32, device=nested_read.device
            )
            for group in hl.grid(groups):
                begin, end = seq_offsets[group], seq_offsets[group + 1]
                for rows in hl.tile(begin, end):
                    scalar_out[group] = outer_read[rows, 0].sum()
                    for cols in hl.tile(0, width):
                        dense_out[group, cols] = dense_out[group, cols] + nested_read[
                            rows, cols
                        ].float().sum(0)
            return scalar_out, dense_out

        seq_offsets = torch.tensor([0, 13, 32], dtype=torch.int32)
        outer_read = torch.randn((32, 128), dtype=torch.float32)
        nested_read = torch.randn((32, 128), dtype=torch.float32)
        dense_out = torch.zeros((2, 128), dtype=torch.float32)
        code = nested_direct_window.bind(
            (seq_offsets, outer_read, nested_read, dense_out)
        ).to_code(helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type))
        self.assertNotIn("multiple_of", code)

    @parametrize("loop_type", _LOOP_TYPES)
    def test_no_offset_is_promised_its_block_size(self, loop_type: str) -> None:
        # The runtime begin need not be a multiple of the block size, so
        # the generated code must not promise block-size alignment.
        @helion.kernel(backend="pallas")
        def jagged_row_sum(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((B, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for dt in hl.tile(0, D):
                    acc = hl.zeros([dt], dtype=torch.float32)
                    for st in hl.tile(s, e):
                        acc = acc + jagged[st, dt].sum(0)
                    out[g, dt] = acc
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32)
        jagged = torch.randn((25, 512), dtype=torch.float32)
        code = jagged_row_sum.bind((seq_offsets, jagged)).to_code(
            helion.Config(block_sizes=[128, 16], pallas_loop_type=loop_type)
        )
        self.assertNotRegex(code, r"pl\.multiple_of\([^)]*_BLOCK_SIZE")


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedIndexing(TestCase):
    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_rank_expanding_none_needs_no_window(self, loop_type: str) -> None:
        # The None dimension in jagged[None, st, dt] is just for shape
        # compatibility, and should not preclude compilation.
        @helion.kernel(backend="pallas")
        def jagged_copy_expanded(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((B, L, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[g, st, dt] = jagged[None, st, dt].sum(0) * 2.0
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.float32, device=DEVICE)
        _code, out = code_and_output(
            jagged_copy_expanded,
            (seq_offsets, jagged),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        # Check only the rows that each group is storing to. The other rows
        # get NaNs in interpret mode, so let's skip them.
        torch.testing.assert_close(out[0, 0:13], jagged[0:13] * 2.0)
        torch.testing.assert_close(out[1, 13:25], jagged[13:25] * 2.0)


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedReductions(TestCase):
    """Reductions over a bf16 jagged row: aligned window, no store through the row."""

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_reduction_access_in_jagged_loop(self, loop_type: str) -> None:
        # The jagged loop is innermost and slices the tensor itself.
        @helion.kernel(backend="pallas")
        def jagged_row_sum(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((B, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for dt in hl.tile(0, D):
                    acc = hl.zeros([dt], dtype=torch.float32)
                    for st in hl.tile(s, e):
                        acc = acc + jagged[st, dt].to(torch.float32).sum(0)
                    out[g, dt] = acc
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        code, out = code_and_output(
            jagged_row_sum,
            (seq_offsets, jagged),
            block_sizes=[128, 16],
            pallas_loop_type=loop_type,
        )
        self.assertIn(_LOOP_TYPE_CALL[loop_type], code)
        torch.testing.assert_close(
            out, _ref_jagged_row_sum(seq_offsets, jagged), rtol=1e-2, atol=1e-2
        )

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_reduction_access_in_nested_loop(self, loop_type: str) -> None:
        # The jagged loop slices nothing itself; its window comes from the nested loop.
        @helion.kernel(backend="pallas")
        def jagged_col_accum(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        rows = jagged[st, dt].to(torch.float32)
                        out[g, dt] = out[g, dt] + rows.sum(0)
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        out = torch.zeros((2, 128), dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            jagged_col_accum,
            (seq_offsets, jagged, out),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        self.assertIn(_LOOP_TYPE_CALL[loop_type], code)
        torch.testing.assert_close(
            result, _ref_jagged_row_sum(seq_offsets, jagged), rtol=1e-2, atol=1e-2
        )

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_reduction_access_below_conditional(self, loop_type: str) -> None:
        # The access is two graphs down: an if branch, then a nested column loop.
        @helion.kernel(backend="pallas")
        def jagged_conditional_accum(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    if e - s > 8:
                        for dt in hl.tile(0, D):
                            rows = jagged[st, dt].to(torch.float32)
                            out[g, dt] = out[g, dt] + rows.sum(0)
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        out = torch.zeros((2, 128), dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            jagged_conditional_accum,
            (seq_offsets, jagged, out),
            block_sizes=[16, 128],
            pallas_loop_type=loop_type,
        )
        self.assertIn(_LOOP_TYPE_CALL[loop_type], code)
        torch.testing.assert_close(
            result, _ref_jagged_row_sum(seq_offsets, jagged), rtol=1e-2, atol=1e-2
        )

    @parametrize("loop_type", _LOOP_TYPES_XFAIL_INTERPRET)
    def test_reduction_remasks_after_pointwise(self, loop_type: str) -> None:
        # Over-read rows must be re-masked after the +1.0, or they leak into the sum.
        @helion.kernel(backend="pallas")
        def jagged_plus_one_sum(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((B, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for dt in hl.tile(0, D):
                    acc = hl.zeros([dt], dtype=torch.float32)
                    for st in hl.tile(s, e):
                        rows = jagged[st, dt].to(torch.float32) + 1.0
                        acc = acc + rows.sum(0)
                    out[g, dt] = acc
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32, device=DEVICE)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16, device=DEVICE)
        _code, result = code_and_output(
            jagged_plus_one_sum,
            (seq_offsets, jagged),
            block_sizes=[128, 16],
            pallas_loop_type=loop_type,
        )
        expected = _ref_jagged_row_sum(seq_offsets, jagged)
        lengths = (seq_offsets[1:] - seq_offsets[:-1]).to(torch.float32)[:, None]
        torch.testing.assert_close(result, expected + lengths, rtol=1e-2, atol=1e-2)


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedCarryRejects(TestCase):
    """Shapes the carry refuses (or routes elsewhere) rather than miscompiling."""

    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES)
    def test_block_not_multiple_of_sublane_raises(self, kernel, loop_type: str) -> None:
        # bf16 sublane S=16; block_row=8 is not a multiple, so the carry rejects it
        # loudly instead of clobbering the boundary with a plain store.
        seq_offsets, jagged, dense = _inputs([0, 13, 25], 128, 128, torch.bfloat16)
        with self.assertRaisesRegex(
            exc.InvalidConfig, "block_row .* must be a multiple"
        ):
            _run(seq_offsets, jagged, dense, [8, 128, 128], loop_type, kernel=kernel)

    @parametrize(
        "K,block_k,dtype",
        [
            (12, 16, torch.float32),
            (24, 32, torch.float32),
            (48, 64, torch.bfloat16),
        ],
    )
    @parametrize("kernel", _BMM_KERNELS)
    @parametrize("loop_type", _LOOP_TYPES)
    def test_unaligned_store_block_rejected(
        self,
        K: int,
        block_k: int,
        dtype: torch.dtype,
        kernel,
        loop_type: str,
    ) -> None:
        # Padded store blocks narrower than 128 lanes (K < block_k < 128) are
        # not TPU DMA aligned since block_k != K and block_k % 128 != 0.
        seq_offsets, jagged, dense = _inputs([0, 13, 25], 128, K, dtype)
        with self.assertRaisesRegex(exc.InvalidConfig, "not TPU DMA aligned"):
            _run(
                seq_offsets,
                jagged,
                dense,
                [16, block_k, 128],
                loop_type,
                kernel=kernel,
            )

    @parametrize("loop_type", _LOOP_TYPES)
    @parametrize("out_dtype", [torch.bfloat16, torch.float32])
    def test_untiled_column_store_rejected(
        self, out_dtype: torch.dtype, loop_type: str
    ) -> None:
        # With offsets [0, 13, 32] and a 16-row bf16 block, the second group
        # logically starts at row 13 but its aligned window starts at row 0.
        # The load mask zeroes rows [0, 13), so a full store would overwrite the
        # first group with zeros. The untiled ":" column has no carry block
        # with which to save those rows; reject instead of silently corrupting.
        # An f32 output is stored DIRECT on its own, but the bf16 load rounds
        # the window, so that store writes the head rows all the same.
        @helion.kernel(backend="pallas")
        def jagged_full_row_store(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            B = seq_offsets.shape[0] - 1
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    out[st, :] = (jagged[st, :] * 2).to(out.dtype)
            return out

        seq_offsets = torch.tensor([0, 13, 32], dtype=torch.int32)
        jagged = torch.randn((32, 128), dtype=torch.bfloat16)
        out = torch.empty((32, 128), dtype=out_dtype)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "written through its row dim is only supported when ordered carry",
        ):
            jagged_full_row_store.bind((seq_offsets, jagged, out)).to_code(
                helion.Config(block_sizes=[16], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_nested_direct_store_under_aligned_window_rejected(
        self, loop_type: str
    ) -> None:
        # The store sits one loop down; unseen, it overwrites the preceding group.
        @helion.kernel(backend="pallas")
        def nested_mixed_dtype_row_store(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, 1, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for ct in hl.tile(0, D):
                        out[st, 0, ct] = jagged[st, ct].to(torch.float32)
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "written through its row dim is only supported when ordered carry",
        ):
            nested_mixed_dtype_row_store.bind((seq_offsets, jagged)).to_code(
                helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_store_below_while_rejected(self, loop_type: str) -> None:
        # Same store, two graphs down: inside a while body, then the column loop.
        @helion.kernel(backend="pallas")
        def while_nested_row_store(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.empty((L, 1, D), dtype=torch.float32, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    step = torch.zeros([], dtype=torch.int32, device=jagged.device)
                    while step < 1:
                        for ct in hl.tile(0, D):
                            out[st, 0, ct] = jagged[st, ct].to(torch.float32)
                        step = step + 1
            return out

        seq_offsets = torch.tensor([0, 13, 25], dtype=torch.int32)
        jagged = torch.randn((25, 128), dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "written through its row dim is only supported when ordered carry",
        ):
            while_nested_row_store.bind((seq_offsets, jagged)).to_code(
                helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_shifted_store_through_row_rejected(self, loop_type: str) -> None:
        # Storing to st.index + 1 shifts every row off the row it was read
        # from, so a group's store can land on a row the previous group owns.
        # The kernel must be rejected rather than silently corrupt that group.
        @helion.kernel(backend="pallas")
        def jagged_shift_store(
            seq_offsets: torch.Tensor, jagged: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[st.index + 1, dt] = jagged[st, dt] * 2
            return out

        seq_offsets = torch.tensor([0, 13, 32], dtype=torch.int32)
        jagged = torch.randn((32, 128), dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "written through its row dim is only supported when ordered carry",
        ):
            jagged_shift_store.bind((seq_offsets, jagged)).to_code(
                helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_atomic_write_through_row_rejected(self, loop_type: str) -> None:
        # An atomic through the row is a write too, so it needs the same rejection.
        @helion.kernel(backend="pallas")
        def jagged_atomic_write(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        hl.atomic_xchg(out, [st, dt], jagged[st, dt] + 1.0)
            return out

        seq_offsets = torch.tensor([0, 13, 32], dtype=torch.int32)
        jagged = torch.randn((32, 128), dtype=torch.bfloat16)
        out = torch.zeros_like(jagged)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "written through its row dim is only supported when ordered carry",
        ):
            jagged_atomic_write.bind((seq_offsets, jagged, out)).to_code(
                helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_atomic_beside_carried_store_rejected(self, loop_type: str) -> None:
        @helion.kernel(backend="pallas")
        def carried_store_plus_atomic(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, atom: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for dt in hl.tile(0, D):
                        out[st, dt] = jagged[st, dt] * 2
                        hl.atomic_xchg(atom, [st, dt], jagged[st, dt] + 1.0)
            return out

        seq_offsets = torch.tensor([0, 13, 32], dtype=torch.int32)
        jagged = torch.randn((32, 128), dtype=torch.bfloat16)
        atom = torch.zeros_like(jagged)
        with self.assertRaisesRegex(
            exc.InductorLoweringError,
            "an atomic write through a jagged row tile whose slices must be "
            "sublane-aligned bypasses the ordered carry",
        ):
            carried_store_plus_atomic.bind((seq_offsets, jagged, atom)).to_code(
                helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_multi_grid_group_rejected(self, loop_type: str) -> None:
        # The fold guard keys seq_offsets program_id(0), so a second grid dimension is
        # refused rather than folding against the wrong program id.
        @helion.kernel(backend="pallas")
        def two_grid_bmm(
            seq_offsets: torch.Tensor, jagged: torch.Tensor, dense: torch.Tensor
        ) -> torch.Tensor:
            L, D = jagged.shape
            B, D, K = dense.shape
            out = torch.empty((L, K), dtype=jagged.dtype, device=jagged.device)
            for _b, g in hl.grid([2, B]):
                s = seq_offsets[g]
                e = seq_offsets[g + 1]
                for st in hl.tile(s, e):
                    for kt in hl.tile(0, K):
                        acc = hl.zeros([st, kt], dtype=torch.float32)
                        for dt in hl.tile(0, D):
                            acc = acc + torch.matmul(jagged[st, dt], dense[g, dt, kt])
                        out[st, kt] = acc
            return out

        seq_offsets, jagged, dense = _inputs([0, 13, 25], 128, 128, torch.bfloat16)
        with self.assertRaisesRegex(exc.BackendUnsupported, "only grid dimension"):
            code_and_output(
                two_grid_bmm,
                (seq_offsets, jagged, dense),
                block_sizes=[16, 128, 128],
                pallas_loop_type=loop_type,
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_in_place_store_rejected(self, loop_type: str) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def in_place_jagged_bmm(
            seq_offsets: torch.Tensor,
            jagged: torch.Tensor,
            dense: torch.Tensor,
            out: torch.Tensor,
        ) -> torch.Tensor:
            B, D, K = dense.shape
            for g in hl.grid(B):
                s, e = seq_offsets[g], seq_offsets[g + 1]
                for st, kt in hl.tile((s, 0), (e, K)):
                    acc = hl.zeros([st, kt], dtype=torch.float32)
                    for dt in hl.tile(0, D):
                        acc = acc + torch.matmul(jagged[st, dt], dense[g, dt, kt])
                    out[st, kt] = acc.to(out.dtype)
            return out

        seq_offsets, jagged, dense = _inputs([0, 13, 25], 128, 128, torch.bfloat16)
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "store target aliases a loaded tensor"
        ):
            in_place_jagged_bmm.bind((seq_offsets, jagged, dense, jagged)).to_code(
                helion.Config(block_sizes=[16, 128, 128], pallas_loop_type=loop_type)
            )

    @parametrize("loop_type", _LOOP_TYPES)
    def test_skipping_nonempty_group_rejected(self, loop_type: str) -> None:
        # At an unaligned group boundary, each group adds the shared boundary
        # rows saved in the carry buffer by the last group that stored, so a
        # conditional skipping a non-empty group (around the row loop or its
        # store) makes its successor add a stale boundary;
        # test_carry_scalar_branch_store covers an `if` storing the same tile in
        # both branches.
        @helion.kernel(backend="pallas")
        def conditional_store(
            seq_offsets: torch.Tensor,
            jagged: torch.Tensor,
            min_rows: hl.constexpr,
            kind: hl.constexpr,
        ) -> torch.Tensor:
            L, D = jagged.shape
            B = seq_offsets.shape[0] - 1
            out = torch.zeros((L, D), dtype=jagged.dtype, device=jagged.device)
            for g in hl.grid(B):
                s, e = seq_offsets[g], seq_offsets[g + 1]
                col_end = e - s if kind == "dyn_col" else D
                if e - s > min_rows if kind == "outer" else True:
                    for st in hl.tile(s, e):
                        for dt in hl.tile(0, col_end):
                            if e - s > min_rows if kind == "inner" else True:
                                hl.store(
                                    out,
                                    [st, dt],
                                    jagged[st, dt] * 2,
                                    extra_mask=(
                                        st.index[:, None] < e
                                        if kind == "mask"
                                        else None
                                    ),
                                )
            return out

        seq_offsets, jagged, _ = _inputs([0, 13, 25], 128, 128, torch.bfloat16)
        config = helion.Config(block_sizes=[16, 128], pallas_loop_type=loop_type)
        # `e - s > 0` around the row loop only skips empty groups.
        conditional_store.bind((seq_offsets, jagged, 0, "outer")).to_code(config)
        for kind, min_rows, msg in (
            ("outer", 8, "may skip the row loop or its store"),
            ("inner", 8, "may skip the row loop or its store"),
            ("dyn_col", 0, "may skip the row loop or its store"),
            ("mask", 0, "extra_mask on a carried store is not supported"),
        ):
            conditional_store.reset()
            with self.assertRaisesRegex(exc.BackendUnsupported, msg):
                conditional_store.bind((seq_offsets, jagged, min_rows, kind)).to_code(
                    config
                )

    def test_non_jagged_emit_pipeline_unaffected(self) -> None:
        # Static (compile-time) tile bounds never trip the gate: a plain
        # emit_pipeline matmul still lowers and runs correctly.
        @helion.kernel(backend="pallas", static_shapes=True)
        def static_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            M, K = a.shape
            K, N = b.shape
            out = torch.empty((M, N), dtype=a.dtype, device=a.device)
            for mt in hl.tile(M):
                for nt in hl.tile(N):
                    acc = hl.zeros([mt, nt], dtype=torch.float32)
                    for kt in hl.tile(K):
                        acc = acc + torch.matmul(a[mt, kt], b[kt, nt])
                    out[mt, nt] = acc.to(a.dtype)
            return out

        a = torch.randn((64, 128), dtype=torch.bfloat16, device=DEVICE)
        b = torch.randn((128, 256), dtype=torch.bfloat16, device=DEVICE)
        _code, out = code_and_output(
            static_matmul,
            (a, b),
            block_sizes=[32, 128, 128],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(out, a @ b)


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedAutotuneViability(TestCase):
    """``autotune_config_is_viable`` filters out candidate configs whose grid
    size or static loop trip counts exceed compile-time caps (e.g. >16 steps
    for ``unroll``, >64 stages for the low-level ``emit_pipeline`` scheduler).

    On ``jagged_dense_bmm`` (``hl.grid`` over groups, data-dependent row tile
    ``hl.tile(s, e)`` with fallback ``size_hint=8192``, and static ``K=4096``,
    ``D=128`` tiles), untuned ``hl.grid`` axes must not ``KeyError`` when
    counting grid programs, and the row tile's ``8192`` placeholder must not
    trip the inner-loop step caps while static ``K``/``D`` tiles still do.
    """

    def test_grid_and_jagged_rows(self) -> None:
        args = _inputs([0, 13, 25], 128, 4096, torch.bfloat16)
        spec = jagged_dense_bmm.bind(args).config_spec

        def viable(
            block_sizes: list[int], loop_type: str, *, low_level: bool = False
        ) -> bool:
            config = helion.Config(
                block_sizes=block_sizes,
                pallas_loop_type=loop_type,
                pallas_use_low_level_scheduler=low_level,
            )
            return spec.backend.autotune_config_is_viable(spec, config)

        # block_sizes = [st, kt, dt] with K = 4096, D = 128:
        # - hl.grid has no BlockSizeSpec (previously raised KeyError).
        self.assertTrue(viable([16, 128, 128], "fori_loop"))
        # - kt takes 4096 / 128 = 32 <= 64 stages; st's 8192 hint is ignored.
        self.assertTrue(viable([16, 128, 128], "emit_pipeline", low_level=True))
        # - kt takes 4096 / 256 = 16 <= 16 unroll steps; 4096 / 128 = 32 > 16.
        self.assertTrue(viable([16, 256, 128], "unroll"))
        self.assertFalse(viable([16, 128, 128], "unroll"))


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasPartialSlice(TestCase):
    """Static bounded slices (``[:n]`` / ``[n:]``) on untiled dims."""

    def test_partial_slice_load_store(self) -> None:
        @helion.kernel(backend="pallas")
        def kernel(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(src.size(0)):
                dst[tile, :16] = src[tile, :16]
                dst[tile, 16:] = src[tile, 16:]
            return dst

        src = torch.randn((64, 32), device=DEVICE)
        dst = torch.zeros((64, 32), device=DEVICE)
        code, out = code_and_output(kernel, (src, dst), block_sizes=[16])
        self.assertIn(":16", code)
        self.assertIn("16:", code)
        torch.testing.assert_close(out, src)

    def test_partial_slice_both_bounds(self) -> None:
        @helion.kernel(backend="pallas")
        def kernel(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(src.size(0)):
                dst[tile, :8] = src[tile, :8]
                dst[tile, 8:16] = src[tile, 8:16] * 2.0
                dst[tile, 16:] = src[tile, 16:]
            return dst

        src = torch.randn((64, 32), device=DEVICE)
        dst = torch.zeros((64, 32), device=DEVICE)
        code, out = code_and_output(kernel, (src, dst), block_sizes=[16])
        self.assertIn("8:16", code)
        expected = src.clone()
        expected[:, 8:16] *= 2.0
        torch.testing.assert_close(out, expected)

    def test_partial_slice_dim0(self) -> None:
        # Bounded slices on dim 0 while tiling dim 1 (sublane-dim slicing).
        @helion.kernel(backend="pallas")
        def kernel(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(src.size(1)):
                dst[:32, tile] = src[:32, tile]
                dst[32:, tile] = src[32:, tile]
            return dst

        src = torch.randn((64, 256), device=DEVICE)
        dst = torch.zeros((64, 256), device=DEVICE)
        _code, out = code_and_output(kernel, (src, dst), block_sizes=[128])
        torch.testing.assert_close(out, src)

    def test_partial_slice_unaligned(self) -> None:
        # Lane-dim slice boundary not a multiple of 128.
        @helion.kernel(backend="pallas")
        def kernel(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(src.size(0)):
                dst[tile, :200] = src[tile, :200]
                dst[tile, 200:] = src[tile, 200:]
            return dst

        src = torch.randn((64, 512), device=DEVICE)
        dst = torch.zeros((64, 512), device=DEVICE)
        _code, out = code_and_output(kernel, (src, dst), block_sizes=[16])
        torch.testing.assert_close(out, src)

    def test_partial_slice_symbolic_bound(self) -> None:
        # Slice bound taken from a tensor size (concat pattern).
        @helion.kernel(backend="pallas")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [x.size(0), x.size(1) + y.size(1)], dtype=x.dtype, device=x.device
            )
            n1 = x.size(1)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :n1] = x[tile_m, :]
                out[tile_m, n1:] = y[tile_m, :]
            return out

        x = torch.randn((64, 200), device=DEVICE)
        y = torch.randn((64, 56), device=DEVICE)
        _code, out = code_and_output(kernel, (x, y), block_sizes=[16])
        torch.testing.assert_close(out, torch.cat([x, y], dim=1))

    def test_strided_slice_rejected(self) -> None:
        @helion.kernel(backend="pallas")
        def kernel(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(src.size(0)):
                dst[tile, ::2] = src[tile, ::2]
            return dst

        src = torch.randn((64, 32), device=DEVICE)
        dst = torch.zeros((64, 32), device=DEVICE)
        with self.assertRaisesRegex(exc.BackendUnsupported, "slice expr"):
            code_and_output(kernel, (src, dst), block_sizes=[16])


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasVmemScalarLoad(TestCase):
    """Loads with a runtime scalar index on a VMEM tensor's minor dims."""

    @parametrize("cols", [64, 256])
    @parametrize("dtype", [torch.float32, torch.int32])
    def test_runtime_row_index(self, dtype: torch.dtype, cols: int) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def row_sum_plus_last(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for row in hl.grid(rows):
                out[row] = x[row, :].to(torch.float32).sum() + x[row, cols - 1].to(
                    torch.float32
                )
            return out

        source = ((torch.arange(4 * cols).reshape(4, cols)) % 53).to(dtype)
        code, result = code_and_output(row_sum_plus_last, (source.to(DEVICE),))
        self.assertNotIn("pltpu.roll", code)
        expected = (source.float().sum(-1) + source[:, -1].float()).to(DEVICE)
        torch.testing.assert_close(result, expected)

    def test_runtime_row_index_full_row(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def row_flip_load(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty_like(x)
            for row in hl.grid(rows):
                out[row, :] = x[rows - 1 - row, :]
            return out

        source = torch.arange(17 * 65, dtype=torch.float32).reshape(17, 65)
        code, result = code_and_output(row_flip_load, (source.to(DEVICE),))
        self.assertNotIn("pltpu.roll", code)
        torch.testing.assert_close(result, source.flip(0).to(DEVICE))

    @parametrize(
        "dtype",
        [torch.bfloat16, torch.int16, torch.int8, torch.uint8, torch.float8_e4m3fn],
    )
    def test_runtime_row_index_packed_dtypes(self, dtype: torch.dtype) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def row_sum_plus_last(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for row in hl.grid(rows):
                out[row] = x[row, :].to(torch.float32).sum() + x[row, cols - 1].to(
                    torch.float32
                )
            return out

        source = (torch.arange(4 * 64) % 53).reshape(4, 64).to(dtype)
        code, result = code_and_output(row_sum_plus_last, (source.to(DEVICE),))
        self.assertIn("pltpu.roll", code)
        expected = (source.float().sum(-1) + source[:, -1].float()).to(DEVICE)
        torch.testing.assert_close(result, expected)

    def test_runtime_row_index_bool(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def row_sum_plus_last(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for row in hl.grid(rows):
                out[row] = x[row, :].to(torch.float32).sum() + x[row, cols - 1].to(
                    torch.float32
                )
            return out

        source = torch.arange(4 * 64).reshape(4, 64) % 3 == 0
        code, result = code_and_output(row_sum_plus_last, (source.to(DEVICE),))
        expected = (source.float().sum(-1) + source[:, -1].float()).to(DEVICE)
        torch.testing.assert_close(result, expected)

    @parametrize(
        "dtype", [torch.bfloat16, torch.float32, torch.int32, torch.float8_e4m3fn]
    )
    def test_runtime_lane_index(self, dtype: torch.dtype) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def column_load(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty((cols, rows), dtype=torch.float32, device=x.device)
            for col in hl.grid(cols):
                out[col, :] = x[:, col].to(torch.float32)
            return out

        source = (torch.arange(17 * 65) % 53).reshape(17, 65).to(dtype)
        code, result = code_and_output(column_load, (source.to(DEVICE),))
        self.assertIn("pltpu.roll", code)
        self.assertIn("jnp.pad", code)
        # a coordinate of a loop from 0 is never negative: the roll alone
        self.assertNotIn("% 65", code)
        torch.testing.assert_close(result, source.T.float().to(DEVICE))

        # An int argument may be negative, and then counts from the end of
        # its dim of 65, not of the 128 lanes that the dim is padded to.
        @helion.kernel(backend="pallas", static_shapes=True)
        def column_from_the_end(x: torch.Tensor, i: int) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for tile in hl.tile(rows):
                out[tile] = x[tile, i].to(torch.float32)
            return out

        for index in (-1, -65, 64):
            code, result = code_and_output(
                column_from_the_end, (source.to(DEVICE), index)
            )
            self.assertIn("-(i % 65) % 128", code)
            torch.testing.assert_close(result, source[:, index].float().to(DEVICE))

    def test_negative_scalar_tensor_indexes_the_unpadded_lane_dimension(self) -> None:
        """Host scalars and loaded elements count from the last real column."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def column_at_a_host_tensor(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for tile in hl.tile(rows):
                out[tile] = x[tile, s].to(torch.float32)
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def column_at_a_loaded_element(
            x: torch.Tensor, idx: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for tile in hl.tile(rows):
                col = idx[0]
                out[tile] = x[tile, col].to(torch.float32)
            return out

        source = (torch.arange(17 * 65) % 53).reshape(17, 65).to(torch.float32)
        for kernel, shape in (
            (column_at_a_host_tensor, ()),
            (column_at_a_loaded_element, (1,)),
        ):
            for index in (-1, -65, 64):
                with self.subTest(kernel=kernel, index=index):
                    scalar = torch.full(shape, index, dtype=torch.int32, device=DEVICE)
                    code, result = code_and_output(kernel, (source.to(DEVICE), scalar))
                    self.assertIn("pltpu.roll", code)
                    torch.testing.assert_close(result, source[:, index].to(DEVICE))

        # A full lane dimension already wraps at the right boundary.
        aligned = torch.arange(17 * 128, dtype=torch.float32).reshape(17, 128)
        code, result = code_and_output(
            column_at_a_host_tensor,
            (aligned.to(DEVICE), torch.tensor(-1, dtype=torch.int32, device=DEVICE)),
        )
        self.assertNotIn("% 128) % 128", code)
        torch.testing.assert_close(result, aligned[:, -1].to(DEVICE))

    def test_masked_scalar_tensor_outside_the_lane_dimension_reads_zero(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def masked(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty(rows, dtype=torch.float32, device=x.device)
            for tile in hl.tile(rows):
                out[tile] = hl.load(x, [tile, s], extra_mask=tile.index < rows - 1)
            return out

        source = torch.arange(1, 17 * 65 + 1, dtype=torch.float32).reshape(17, 65)
        # -65 and 128 would roll real columns into lane zero.
        for index in (-65, 128, 64):
            with self.subTest(index=index):
                scalar = torch.tensor(index, dtype=torch.int32, device=DEVICE)
                _, result = code_and_output(
                    masked, (source.to(DEVICE), scalar), block_sizes=[32]
                )
                expected = torch.zeros(17, dtype=torch.float32)
                if index == 64:
                    expected[:-1] = source[:-1, index]
                torch.testing.assert_close(result, expected.to(DEVICE))

        with self.assertRaisesRegex(exc.BackendUnsupported, "integer"):
            code_and_output(
                masked,
                (source.to(DEVICE), torch.tensor(1.5, device=DEVICE)),
                block_sizes=[32],
            )

    def test_scalar_load_as_a_masked_dma_address(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                for t in hl.tile(rows):
                    panel = hl.load(ids, [t.begin], extra_mask=keep[t.begin])
                    out[t, :] = table[panel, t, :]
            return out

        table = torch.arange(2 * 32 * 128, dtype=torch.float32).reshape(2, 32, 128)
        ids = torch.ones(32, dtype=torch.int32)
        keep = torch.arange(32) >= 16
        code, result = code_and_output(
            panels,
            (table.to(DEVICE), ids.to(DEVICE), keep.to(DEVICE)),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("fori_loop", code)
        torch.testing.assert_close(
            result, torch.cat((table[0, :16], table[1, 16:])).to(DEVICE)
        )

    def test_scalar_tensor_in_a_leading_masked_dimension(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def masked(x: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rows = x.size(1)
            out = torch.empty(rows, dtype=x.dtype, device=x.device)
            for tile in hl.tile(rows):
                out[tile] = hl.load(x, [b, tile, s], extra_mask=tile.index < 16)
            return out

        source = torch.arange(3 * 17 * 65, dtype=torch.float32).reshape(3, 17, 65)
        for batch in (-1, 2):
            args = (
                source.to(DEVICE),
                torch.tensor(batch, dtype=torch.int32, device=DEVICE),
                torch.tensor(64, dtype=torch.int32, device=DEVICE),
            )
            _, result = code_and_output(masked, args, block_sizes=[32])
            expected = torch.zeros(17, dtype=torch.float32)
            if batch == 2:
                expected[:16] = source[batch, :16, 64]
            torch.testing.assert_close(result, expected.to(DEVICE))

    def test_masked_scalar_offset_into_a_vector(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def masked(
            table: torch.Tensor, s: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + hl.load(table, [s], extra_mask=True)
            return out

        table = torch.arange(1, 5, dtype=torch.float32, device=DEVICE)
        x = torch.zeros(128, device=DEVICE)
        for index in (7, 2):
            _, result = code_and_output(
                masked,
                (table, torch.tensor(index, dtype=torch.int32, device=DEVICE), x),
            )
            torch.testing.assert_close(result, x + (0 if index == 7 else 3))

    def test_unpadded_roll_widens_a_narrow_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def column(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rows = x.size(0)
            out = torch.empty(rows, dtype=x.dtype, device=x.device)
            for tile in hl.tile(rows):
                out[tile] = x[tile, s]
            return out

        source = torch.arange(32 * 256, dtype=torch.float32).reshape(32, 256)
        _, result = code_and_output(
            column,
            (source.to(DEVICE), torch.tensor(-1, dtype=torch.int8, device=DEVICE)),
        )
        torch.testing.assert_close(result, source[:, -1].to(DEVICE))

    def test_negative_sublane_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def row(x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
            cols = x.size(1)
            out = torch.empty(cols, dtype=x.dtype, device=x.device)
            for tile in hl.tile(cols):
                out[tile] = x[i, tile]
            return out

        source = torch.arange(17 * 128, dtype=torch.float32).reshape(17, 128)
        for index in (-1, -17):
            code, result = code_and_output(
                row,
                (
                    source.to(DEVICE),
                    torch.tensor(index, dtype=torch.int32, device=DEVICE),
                ),
            )
            # The JAX interpreter counts negative indices itself. Mosaic
            # needs the normalization on the direct load as well.
            self.assertIn("jnp.where(", code)
            torch.testing.assert_close(result, source[index].to(DEVICE))

        @helion.kernel(backend="pallas", static_shapes=True)
        def int_row(x: torch.Tensor, i: int) -> torch.Tensor:
            out = torch.empty(x.size(1), dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(1)):
                out[tile] = x[i, tile]
            return out

        for index in (-1, -17):
            code, result = code_and_output(int_row, (source.to(DEVICE), index))
            self.assertIn("% 17", code)
            torch.testing.assert_close(result, source[index].to(DEVICE))

    def test_negative_index_on_a_padded_leading_axis(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def add_row(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            out = torch.empty((32, 8, 128), dtype=x.dtype, device=x.device)
            for t in hl.tile(out.size(0)):
                out[t, :, :] = x[t, :, :] + x[s, :, :]
            return out

        x = torch.arange(17 * 8 * 128, dtype=torch.float32).reshape(17, 8, 128)
        _, result = code_and_output(
            add_row,
            (x.to(DEVICE), torch.tensor(-1, dtype=torch.int32, device=DEVICE)),
            block_sizes=[16],
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result[:17], (x + x[-1]).to(DEVICE))

    def test_masked_grid_panel_metadata(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty(
                (ids.size(0), table.size(1), table.size(2)),
                dtype=table.dtype,
                device=table.device,
            )
            for work in hl.grid(ids.size(0)):
                panel = hl.load(ids, [work], extra_mask=keep[work])
                out[work, :, :] = table[panel, :, :] + 1.0
            return out

        x = torch.arange(2 * 8 * 128, dtype=torch.float32).reshape(2, 8, 128)
        ids = torch.ones(2, dtype=torch.int32, device=DEVICE)
        keep = torch.tensor([False, True], device=DEVICE)
        _, result = code_and_output(
            panels, (x.to(DEVICE), ids, keep), block_sizes=[], pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result, (x + 1).to(DEVICE))

    def test_negative_grid_panel_metadata(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (ids.size(0), 8, 128), dtype=table.dtype, device=table.device
            )
            for work in hl.grid(ids.size(0)):
                out[work, :, :] = table[ids[work], :, :]
            return out

        x = torch.arange(2 * 8 * 128, dtype=torch.float32).reshape(2, 8, 128)
        ids = torch.tensor([-2, -1], dtype=torch.int32, device=DEVICE)
        _, result = code_and_output(
            panels, (x.to(DEVICE), ids), block_sizes=[], pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result, x.to(DEVICE))

    def test_masked_dma_address_singleton_predicate(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                flag = keep[:1]
                for t in hl.tile(rows):
                    panel = hl.load(ids, [t.begin], extra_mask=flag)
                    out[t, :] = table[panel, t, :]
            return out

        table = torch.arange(2 * 32 * 128, dtype=torch.float32).reshape(2, 32, 128)
        ids = torch.ones(32, dtype=torch.int32, device=DEVICE)
        keep = torch.zeros(32, dtype=torch.bool, device=DEVICE)
        _, result = code_and_output(
            panels,
            (table.to(DEVICE), ids, keep),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(result, table[0].to(DEVICE))

    @skipIfPallasTpu("Mosaic does not support scalar VMEM scratch for a loop carry")
    def test_masked_dma_address_carried_predicate(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                flag = keep[16]
                for t in hl.tile(rows):
                    panel = hl.load(ids, [t.begin], extra_mask=flag)
                    out[t, :] = table[panel, t, :]
                    flag = keep[t.begin]
            return out

        table = torch.arange(2 * 32 * 128, dtype=torch.float32).reshape(2, 32, 128)
        ids = torch.ones(32, dtype=torch.int32, device=DEVICE)
        keep = torch.arange(32, device=DEVICE) >= 16
        _, result = code_and_output(
            panels,
            (table.to(DEVICE), ids, keep),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(
            result, torch.cat((table[1, :16], table[0, 16:])).to(DEVICE)
        )

        with self.assertRaisesRegex(exc.InvalidConfig, "loop-carried DMA address"):
            code_and_output(
                panels,
                (table.to(DEVICE), ids, keep),
                block_sizes=[16],
                pallas_loop_type="fori_loop",
                pallas_load_buffer_count=[2, 1, 1],
            )

    def test_unavailable_scalar_dma_offset_is_declined(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(table: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                for t in hl.tile(rows):
                    out[t, :] = table[s, t, :]
            return out

        with self.assertRaisesRegex(exc.InvalidConfig, "scalar tensor DMA offset"):
            code_and_output(
                panels,
                (
                    torch.zeros((2, 32, 128), device=DEVICE),
                    torch.tensor(1, dtype=torch.int32, device=DEVICE),
                ),
                block_sizes=[16],
                pallas_loop_type="fori_loop",
            )

    def test_roll_on_an_already_padded_lane_dimension(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def add_col(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            out = torch.empty((8, 128), dtype=x.dtype, device=x.device)
            for t in hl.tile(out.size(1)):
                out[:, t] = x[:, t] + x[:, s][:, None]
            return out

        x = torch.arange(8 * 65, dtype=torch.float32).reshape(8, 65)
        for col in (-1, 1):
            _, result = code_and_output(
                add_col,
                (x.to(DEVICE), torch.tensor(col, dtype=torch.int32, device=DEVICE)),
                block_sizes=[128],
                pallas_loop_type="unroll",
            )
            torch.testing.assert_close(result[:, :65], (x + x[:, col, None]).to(DEVICE))

    def test_explicit_mask_bounds_a_scalar_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(128):
                v = hl.load(x, [s, t], extra_mask=True)
                hl.store(x, [s, t], v + 1, extra_mask=True)
            return x

        for row in (-1, 1, 8):
            x = torch.full((8, 128), 7.0, device=DEVICE)
            expected = x.cpu().clone()
            if row == 1:
                expected[1] += 1
            _, result = code_and_output(
                update,
                (x, torch.tensor(row, dtype=torch.int8, device=DEVICE)),
                block_sizes=[128],
            )
            torch.testing.assert_close(result.cpu(), expected)

    def test_masked_store_only_panel_preserves_skipped_rows(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def write(
            x: torch.Tensor, ids: torch.Tensor, src: torch.Tensor
        ) -> torch.Tensor:
            for _ in hl.grid(1):
                for t in hl.tile(src.size(0)):
                    hl.store(
                        x, [ids[t.begin], t, slice(None)], src[t, :], extra_mask=True
                    )
            return x

        ids = torch.full((32,), -1, dtype=torch.int32, device=DEVICE)
        ids[16:] = 1
        x = torch.full((2, 32, 128), 7.0, device=DEVICE)
        src = torch.ones((32, 128), device=DEVICE)
        expected = x.cpu().clone()
        expected[1, 16:, :] = 1
        _, result = code_and_output(
            write, (x, ids, src), block_sizes=[16], pallas_loop_type="fori_loop"
        )
        torch.testing.assert_close(result.cpu(), expected)

    def test_masked_scalar_store_clamps_a_partial_dma_tile(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            for _ in hl.grid(1):
                for t in hl.tile(5):
                    panel = ids[t.begin]
                    v = x[panel, t, :, :]
                    hl.store(
                        x, [panel, t, slice(None), slice(None)], v + 1, extra_mask=True
                    )
            return x

        x = torch.full((2, 8, 8, 128), 7.0)
        expected = x.clone()
        expected[1, :5] += 1
        _, result = code_and_output(
            update,
            (x.to(DEVICE), torch.ones(8, dtype=torch.int32, device=DEVICE)),
            block_sizes=[4],
            pallas_loop_type="unroll",
            pallas_load_buffer_count=[2, 1],
        )
        torch.testing.assert_close(result.cpu(), expected)

    def test_negative_row_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def write(x: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(v.size(0)):
                x[s, t] = v[t]
            return x

        x = torch.zeros(17, 128, device=DEVICE)
        v = torch.arange(128, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            write,
            (x, torch.tensor(-1, dtype=torch.int32, device=DEVICE), v),
            block_sizes=[128],
        )
        self.assertIn("jnp.int32(17)", code)
        torch.testing.assert_close(result[-1], v)

    def test_negative_dma_panel_from_a_masked_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def panels(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                for t in hl.tile(rows):
                    panel = hl.load(ids, [t.begin], extra_mask=keep[t.begin]) - 1
                    out[t, :] = table[panel, t, :]
            return out

        x = torch.arange(17 * 32 * 128, dtype=torch.float32).reshape(17, 32, 128)
        ids = torch.full((32,), 17, dtype=torch.int32, device=DEVICE)
        keep = torch.zeros(32, dtype=torch.bool, device=DEVICE)
        code, result = code_and_output(
            panels,
            (x.to(DEVICE), ids, keep),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("jnp.int32(17)", code)
        torch.testing.assert_close(result, x[-1].to(DEVICE))

    @skipIfPallasTpu("Mosaic does not support scalar VMEM scratch for a loop carry")
    def test_carried_dma_store_uses_the_current_panel(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            rows = table.size(1)
            for _g in hl.grid(1):
                panel = ids[0]
                for t in hl.tile(rows):
                    table[panel, t, :] = table[panel, t, :] + 1
                    panel = ids[t.begin + 1]
            return table

        x = torch.zeros(2, 32, 128, device=DEVICE)
        ids = torch.zeros(32, dtype=torch.int32, device=DEVICE)
        ids[17] = 1
        _, result = code_and_output(
            update, (x, ids), block_sizes=[16], pallas_loop_type="fori_loop"
        )
        torch.testing.assert_close(result[0], torch.ones_like(result[0]))
        torch.testing.assert_close(result[1], torch.zeros_like(result[1]))

    def test_negative_row_atomic(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(v.size(0)):
                hl.atomic_add(x, [s, t], v[t])
            return x

        x = torch.zeros(17, 128, device=DEVICE)
        v = torch.arange(128, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            update,
            (x, torch.tensor(-1, dtype=torch.int32, device=DEVICE), v),
            block_sizes=[128],
        )
        self.assertIn("jnp.int32(17)", code)
        torch.testing.assert_close(result[-1], v)

    def test_masked_panel_preserves_original_scalar_offset(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def from_grid(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(table)
            for g in hl.grid(ids.size(0)):
                out[g, :, :] = hl.load(
                    table, [ids[g], slice(None), slice(None)], extra_mask=keep[g]
                )
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def from_loop(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            rows, cols = table.shape[1:]
            out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
            for _g in hl.grid(1):
                for t in hl.tile(rows):
                    out[t, :] = hl.load(
                        table, [ids[t.begin], t, slice(None)], extra_mask=keep[t.begin]
                    )
            return out

        table = torch.arange(2 * 32 * 128, dtype=torch.float32).reshape(2, 32, 128)
        ids = torch.tensor([-1, 1], dtype=torch.int32, device=DEVICE)
        keep = torch.ones(2, dtype=torch.bool, device=DEVICE)
        grid_code, grid = code_and_output(
            from_grid,
            (table.to(DEVICE), ids, keep),
            block_sizes=[],
            pallas_loop_type="unroll",
        )
        self.assertIn("_grid_scalar_prefetch_arg_indices=", grid_code)
        expected = table.clone()
        expected[0].zero_()
        torch.testing.assert_close(grid, expected.to(DEVICE))

        loop_code, loop = code_and_output(
            from_loop,
            (table.to(DEVICE), ids.repeat_interleave(16), keep.repeat_interleave(16)),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        self.assertIn("table.at[pl.ds(", loop_code)
        torch.testing.assert_close(
            loop, torch.cat((expected[0, :16], expected[1, 16:])).to(DEVICE)
        )

    def test_masked_scalar_offset_into_empty_columns(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def empty(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
            for t in hl.tile(x.size(0)):
                out[t] = hl.load(x, [t, s], extra_mask=t.index >= 0)
            return out

        x = torch.empty((17, 0), dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(
            empty,
            (x, torch.tensor(0, dtype=torch.int32, device=DEVICE)),
            block_sizes=[32],
        )
        torch.testing.assert_close(result, torch.zeros(17, device=DEVICE))

    def test_negative_dynamic_padded_axis(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def add_row(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            out = torch.empty((32, 8, 128), dtype=x.dtype, device=x.device)
            for t in hl.tile(out.size(0)):
                out[t, :, :] = x[t, :, :] + x[s, :, :]
            return out

        x = torch.arange(17 * 8 * 128, dtype=torch.float32).reshape(17, 8, 128)
        _, result = code_and_output(
            add_row,
            (x.to(DEVICE), torch.tensor(-1, dtype=torch.int32, device=DEVICE)),
            block_sizes=[16],
            pallas_loop_type="unroll",
        )
        torch.testing.assert_close(result[:17], (x + x[-1]).to(DEVICE))

    def test_root_grid_block_addresses(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x, out, begin: hl.constexpr, step: hl.constexpr):
            for i in hl.grid(begin, x.size(0), step):
                out[i, :, :] = x[i, :, :] + 1
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def live(x, out, begin: int, step: int):
            for i in hl.grid(begin, x.size(0), step):
                out[i, :, :] = x[i, :, :] + 1
            return out

        x = torch.arange(6 * 8 * 128, dtype=torch.float32).reshape(6, 8, 128)
        for kernel, args, begin, step in (
            (update, (1, 1), 1, 1),
            (update, (0, 2), 0, 2),
            # Both starts visit three panels. Changing the start alone
            # must invalidate the cached block map.
            (live, (0, 2), 0, 2),
            (live, (1, 2), 1, 2),
            (live, (0, 3), 0, 3),
        ):
            initial = torch.full_like(x, -1)
            code, actual = code_and_output(
                kernel,
                (x.to(DEVICE), initial.clone().to(DEVICE), *args),
                block_sizes=[],
            )
            if kernel is update:
                self.assertIn(f"('grid', 0, {begin}, {step})", code)
            else:
                self.assertIn("('grid', 0, begin, step)", code)
            initial[begin::step] = x[begin::step] + 1
            torch.testing.assert_close(actual.cpu(), initial)

    def test_wrapped_output_panel_beside_a_scalar_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(out, table, ids):
            for i, j in hl.grid([0, -2], [1, 1]):
                out[j, j + 2, :, :] = table[ids[i], :, :]
            return out

        table = torch.randn(3, 8, 128)
        ids = torch.tensor([1], dtype=torch.int32, device=DEVICE)
        expected = torch.randn(2, 3, 8, 128)
        code, result = code_and_output(
            update,
            (expected.clone().to(DEVICE), table.to(DEVICE), ids),
            block_sizes=[],
            pallas_loop_type="unroll",
        )
        for j in range(-2, 1):
            expected[j, j + 2] = table[1]
        torch.testing.assert_close(result.cpu(), expected)
        self.assertNotIn("_grid_scalar_prefetch_arg_indices=", code)

    def test_clamped_grid_retains_stores_with_a_scalar_selector(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(out, table, ids):
            for i in hl.grid(3):
                row = table[ids[i], :, :]
                if i < 2:
                    out[i, :, :] = row
            return out

        initial = torch.zeros(2, 8, 128, device=DEVICE)
        table = torch.randn(3, 8, 128, device=DEVICE)
        ids = torch.tensor([1, 0, 2], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(
            update, (initial, table, ids), block_sizes=[], pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result.cpu(), table.cpu()[[1, 0]])
        self.assertNotIn("_grid_scalar_prefetch_arg_indices=", code)

    def test_clamped_plain_grid_retains_previous_stores(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(out):
            for i in hl.grid(3):
                if i < 2:
                    out[i, :, :] = 1.0
            return out

        initial = torch.zeros(2, 8, 128, device=DEVICE)
        _, actual = code_and_output(update, (initial,), block_sizes=[])
        torch.testing.assert_close(actual, torch.ones_like(initial))

    def test_clamped_grid_with_partial_last_tile(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(out):
            values = torch.empty_like(out)
            for a, b in hl.tile([3, 24], block_size=[1, 16]):
                if a.begin < 2:
                    values[a, b, :] = b.begin + 1
                    out[a, b, :] = out[a, b, :] + b.begin + 1
            return values, out

        # The second panel has only eight rows. A full-width copy can
        # shift it back over rows 8:16 on both the read and the write.
        # Both outputs must keep the transposed layout after trimming.
        out = torch.randn(24, 2, 128, device=DEVICE).transpose(0, 1)
        initial = out.clone()
        _, (values, actual) = code_and_output(update, (out,), block_sizes=[])
        expected = torch.ones_like(out)
        expected[:, 16:, :] = 17
        torch.testing.assert_close(values, expected, check_stride=True)
        self.assertIs(actual, out)
        torch.testing.assert_close(actual, initial + expected, check_stride=True)

    def test_clamped_grid_with_initialized_local_output(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(table, ids):
            out = torch.zeros((2, 8, 128), device=table.device, dtype=table.dtype)
            for i in hl.grid(3):
                row = table[ids[i], :, :]
                if i == 1:
                    out[i, :, :] = row
            return out

        table = torch.randn(3, 8, 128, device=DEVICE)
        ids = torch.tensor([1, 0, 2], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(
            update, (table, ids), block_sizes=[], pallas_loop_type="unroll"
        )
        expected = torch.zeros_like(result)
        expected[1] = table[0]
        torch.testing.assert_close(result, expected)
        self.assertNotIn("_grid_scalar_prefetch_arg_indices=", code)

    def test_grid_selector_with_read_after_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(table, ids):
            out = torch.empty_like(table)
            for i in hl.grid(3):
                out[i, :, :] = table[ids[i], :, :]
                out[i, :, :] = out[i, :, :] + 1
            return out

        table = torch.randn(3, 8, 128, device=DEVICE)
        ids = torch.tensor([1, 0, 2], dtype=torch.int32, device=DEVICE)
        code, result = code_and_output(
            update, (table, ids), block_sizes=[], pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result.cpu(), table.cpu()[[1, 0, 2]] + 1)
        self.assertNotIn("_grid_scalar_prefetch_arg_indices=", code)

    def test_wrapped_root_grid_shares_an_output_panel(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(out, step: hl.constexpr):
            for i in hl.grid(-2, 1, step):
                out[i, i + 2, :, :] = 1.0
            return out

        # Panels 0, 0 and 0, 1, 0. A guard on just the first program
        # misses the initial values of panel 1 and the return to panel 0.
        for step in (2, 1):
            initial = torch.randn(2, 3, 8, 128)
            _, actual = code_and_output(
                update, (initial.clone().to(DEVICE), step), block_sizes=[]
            )
            for i in range(-2, 1, step):
                initial[i, i + 2] = 1
            torch.testing.assert_close(actual.cpu(), initial)

    def test_wrapped_root_grid_revisits_an_output_only_panel(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def pack(x):
            out = torch.empty((3, 2, 8, 128), device=x.device, dtype=x.dtype)
            for i in hl.grid(-3, 3):
                out[i, (i + 3) // 3, :, :] = x[i + 3, :, :]
            return out

        x = torch.randn(6, 8, 128)
        _, actual = code_and_output(pack, (x.to(DEVICE),), block_sizes=[])
        torch.testing.assert_close(actual.cpu(), x.view(2, 3, 8, 128).transpose(0, 1))

    def test_pipeline_under_stepped_root_grid(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x, out):
            for i in hl.grid(1, x.size(0), 2):
                for t in hl.tile(x.size(1)):
                    out[i, t, :] = x[i, t, :] + 1
            return out

        x = torch.randn(6, 32, 128)
        expected = torch.zeros_like(x)
        expected[1::2] = x[1::2] + 1
        for mode in ("fori_loop", "emit_pipeline", "unroll"):
            with self.subTest(mode=mode):
                _, actual = code_and_output(
                    update,
                    (x.to(DEVICE), torch.zeros_like(x).to(DEVICE)),
                    block_sizes=[16],
                    pallas_loop_type=mode,
                )
                torch.testing.assert_close(actual.cpu(), expected)

    def test_pipeline_wraps_a_derived_negative_root_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def previous(x, out):
            for i in hl.grid(0, 6):
                for t in hl.tile(x.size(1)):
                    out[i, t, :] = x[i - 1, t, :]
            return out

        x = (
            torch.arange(6, dtype=torch.float32)
            .view(6, 1, 1)
            .expand(6, 32, 128)
            .contiguous()
        )
        code, actual = code_and_output(
            previous,
            (x.to(DEVICE), torch.empty_like(x, device=DEVICE)),
            block_sizes=[16],
            pallas_loop_type="emit_pipeline",
        )
        self.assertIn("jnp.where", code)
        torch.testing.assert_close(actual.cpu(), x.roll(1, 0))

    def test_pipeline_under_negative_root_grid(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x, out):
            for i in hl.grid(-3, 0):
                for t in hl.tile(x.size(1)):
                    out[i, t, :] = x[i, t, :] + 1
            return out

        # A negative coordinate names a different panel in each tensor.
        x = torch.randn(6, 32, 128)
        # The two full tiles leave the last eight rows of each panel alone.
        initial = torch.full((7, 40, 128), -1.0)
        expected = initial.clone()
        expected[-3:, :32] = x[-3:] + 1
        for mode in ("emit_pipeline", "fori_loop", "unroll"):
            with self.subTest(mode=mode):
                code, actual = code_and_output(
                    update,
                    (x.to(DEVICE), initial.clone().to(DEVICE)),
                    block_sizes=[16],
                    pallas_loop_type=mode,
                )
                if mode != "unroll":
                    # JAX's CPU slice implementation can wrap negative starts
                    # implicitly. Native DMA needs explicit panel addresses.
                    for size in (6, 7):
                        self.assertIn(
                            f"jnp.where(offset_0 < 0, offset_0 + {size}, offset_0)",
                            code,
                        )
                torch.testing.assert_close(actual.cpu(), expected)

    def test_pipeline_under_computed_root_grid(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(x, out, start: int):
            for i in hl.grid(start + 1, x.size(0), 2):
                for t in hl.tile(x.size(1)):
                    out[i, t, :] = x[i, t, :] + 1
            return out

        x = torch.randn(6, 32, 128)
        expected = torch.full_like(x, -1)
        expected[1::2] = x[1::2] + 1
        for mode in ("emit_pipeline", "fori_loop", "unroll"):
            with self.subTest(mode=mode):
                code, actual = code_and_output(
                    update,
                    (x.to(DEVICE), torch.full_like(x, -1).to(DEVICE), 0),
                    block_sizes=[16],
                    pallas_loop_type=mode,
                )
                if mode != "unroll":
                    # The CPU interpreter clamps even an absolute coordinate
                    # to slot zero in the one-panel scratch.
                    suffix = "vmem" if mode == "emit_pipeline" else "buf"
                    self.assertIn(f"x_{suffix}[0, :, :]", code)
                    self.assertIn(f"out_{suffix}[0, :, :]", code)
                torch.testing.assert_close(actual.cpu(), expected)

    def test_computed_grid_panel_crosses_zero(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=False)
        def update(x, out, start: int):
            for i in hl.grid(start + 1, 1):
                for t in hl.tile(x.size(1)):
                    out[i, t, :] = x[i + 1, t, :] + i
            return out

        # Normalize each panel after computing the subscript. In particular,
        # when i == -1 the source is row zero and the arithmetic still adds -1.
        x = torch.randn(6, 32, 128)
        initial = torch.full((7, 32, 128), -1.0)
        expected = initial.clone()
        for i in range(-2, 1):
            expected[i] = x[i + 1] + i
        for mode in ("emit_pipeline", "fori_loop"):
            with self.subTest(mode=mode):
                code, actual = code_and_output(
                    update,
                    (x.to(DEVICE), initial.clone().to(DEVICE), -3),
                    block_sizes=[16],
                    pallas_loop_type=mode,
                )
                self.assertIn(" + x_size_0", code)
                self.assertIn(" + out_size_0", code)
                torch.testing.assert_close(actual.cpu(), expected)

        # A full-window store for equal runtime row counts must not be
        # reused when the last tile would overwrite live output rows.
        shorter = torch.randn(6, 29, 128, device=DEVICE)
        for i in range(-2, 1):
            expected[i] = -1
            expected[i, :29] = shorter[i + 1].cpu() + i
        _, actual = code_and_output(
            update,
            (shorter, initial.clone().to(DEVICE), -3),
            block_sizes=[16],
            pallas_loop_type="emit_pipeline",
        )
        torch.testing.assert_close(actual.cpu(), expected)

    def test_grid_selector_with_nonzero_start(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def select(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            out = torch.empty((1, 8, 128), dtype=table.dtype, device=table.device)
            for g in hl.grid(1, 2):
                out[g - 1, :, :] = table[ids[g], :, :]
            return out

        table = torch.arange(2 * 8 * 128, dtype=torch.float32).reshape(2, 8, 128)
        ids = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        _, result = code_and_output(
            select, (table.to(DEVICE), ids), block_sizes=[], pallas_loop_type="unroll"
        )
        torch.testing.assert_close(result, table[1:].to(DEVICE))

    @parametrize("block_size", [1, 8])
    def test_grid_selector_uses_tile_begin(self, block_size: int) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def select(
            table: torch.Tensor, ids: torch.Tensor, size: hl.constexpr
        ) -> torch.Tensor:
            out = torch.empty((16, 8, 128), dtype=table.dtype, device=table.device)
            for t in hl.tile(16, block_size=size):
                panel = ids[t.begin]
                out[t, :, :] = table[panel, :, :][None, :, :] + hl.zeros(
                    [t, 8, 128], dtype=table.dtype
                )
            return out

        table = torch.arange(2 * 8 * 128, dtype=torch.float32).reshape(2, 8, 128)
        ids = (torch.arange(16) // 8).to(torch.int32)
        code, result = code_and_output(
            select,
            (table.to(DEVICE), ids.to(DEVICE), block_size),
            block_sizes=[],
            pallas_loop_type="unroll",
        )
        self.assertEqual("_grid_scalar_prefetch_arg_indices=" in code, block_size == 1)
        torch.testing.assert_close(result, table.index_select(0, ids).to(DEVICE))

    @skipIfPallasInterpret("dynamic HBM DMA offsets require a real TPU")
    def test_masked_metadata_for_aligned_dynamic_window(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def windows(
            table: torch.Tensor, starts: torch.Tensor, keep: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty(
                (starts.size(0), 8, 128), dtype=table.dtype, device=table.device
            )
            for _g in hl.grid(1):
                for t in hl.tile(starts.size(0), block_size=1):
                    begin = hl.load(starts, [t.begin], extra_mask=keep[t.begin]) * 128
                    out[t, :, :] = table[:, begin + hl.arange(128)][None, :, :]
            return out

        table = torch.arange(8 * 256, dtype=torch.float32).reshape(8, 256)
        starts = torch.ones(2, dtype=torch.int32, device=DEVICE)
        keep = torch.tensor([False, True], device=DEVICE)
        _, result = code_and_output(
            windows,
            (table.to(DEVICE), starts, keep),
            pallas_load_buffer_count=[2, 1, 1],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(
            result, torch.stack(table.chunk(2, dim=1)).to(DEVICE)
        )

    def test_dma_writeback_reuses_masked_metadata(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(
            table: torch.Tensor, ids: torch.Tensor, keep: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for _g in hl.grid(1):
                for t in hl.tile(table.size(1)):
                    panel = hl.load(ids, [t.begin], extra_mask=keep[t.begin])
                    table[panel, t, :] = table[panel, t, :] + 1
                    keep[t.begin] = False
            return table, keep

        table = torch.zeros((2, 32, 128), device=DEVICE)
        ids = torch.ones(32, dtype=torch.int32, device=DEVICE)
        keep = torch.ones(32, dtype=torch.bool, device=DEVICE)
        _, (updated, _) = code_and_output(
            update, (table, ids, keep), block_sizes=[16], pallas_loop_type="fori_loop"
        )
        torch.testing.assert_close(updated[1], torch.ones_like(updated[1]))
        torch.testing.assert_close(updated[0], torch.zeros_like(updated[0]))

    def test_panel_load_observes_preceding_predicate_store(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def update(
            table: torch.Tensor,
            ids: torch.Tensor,
            keep: torch.Tensor,
            flag: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            for _g in hl.grid(1):
                for t in hl.tile(table.size(1)):
                    if flag[0] > 0:
                        keep[t.begin] = True
                    panel = hl.load(ids, [t.begin], extra_mask=keep[t.begin])
                    table[panel, t, :] = table[panel, t, :] + 1
            return table, keep

        table = torch.zeros((2, 32, 128), device=DEVICE)
        ids = torch.ones(32, dtype=torch.int32, device=DEVICE)
        keep = torch.zeros(32, dtype=torch.bool, device=DEVICE)
        _, (updated, _) = code_and_output(
            update,
            (table, ids, keep, torch.tensor([1], dtype=torch.int32, device=DEVICE)),
            block_sizes=[16],
            pallas_loop_type="fori_loop",
        )
        torch.testing.assert_close(updated[1], torch.ones_like(updated[1]))
        torch.testing.assert_close(updated[0], torch.zeros_like(updated[0]))

    def test_runtime_lane_index_rank_one(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def rank_one_load(x: torch.Tensor) -> torch.Tensor:
            (size,) = x.shape
            out = torch.empty((size, size), dtype=torch.float32, device=x.device)
            for index in hl.grid(size):
                out[index, :] = x[index].to(torch.float32) + x[:].to(torch.float32)
            return out

        source = torch.arange(128, dtype=torch.bfloat16)
        code, result = code_and_output(rank_one_load, (source.to(DEVICE),))
        self.assertIn("pltpu.roll", code)
        self.assertIn("jnp.expand_dims", code)
        expected = source[:, None].float() + source[None, :].float()
        torch.testing.assert_close(result, expected.to(DEVICE))

    def test_runtime_row_and_lane_index(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def two_axis_load(x: torch.Tensor) -> torch.Tensor:
            rows, cols = x.shape
            out = torch.empty((rows, cols), dtype=torch.float32, device=x.device)
            for row, col in hl.grid([rows, cols]):
                out[row, col] = x[row, :].to(torch.float32).sum() + x[row, col].to(
                    torch.float32
                )
            return out

        source = (torch.arange(4 * 65).reshape(4, 65) % 53).to(torch.bfloat16)
        code, result = code_and_output(two_axis_load, (source.to(DEVICE),))
        self.assertGreaterEqual(code.count("pltpu.roll"), 2)
        expected = source.float().sum(-1, keepdim=True) + source.float()
        torch.testing.assert_close(result, expected.to(DEVICE))


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasClampedRefs(TestCase):
    """Loads/stores through BlockSpec refs clamped to min(block, dim)."""

    def test_load_pad_store_slice_roundtrip(self) -> None:
        # dim 100 < block 128: load is zero-padded to block shape, store
        # value is sliced back to the clamped ref.
        @helion.kernel(backend="pallas")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile0, tile1 in hl.tile(x.size()):
                out[tile0, tile1] = x[tile0, tile1] * 2.0
            return out

        x = torch.randn((64, 100), device=DEVICE)
        code, out = code_and_output(kernel, (x,), block_sizes=[16, 128])
        self.assertIn("jnp.pad", code)
        self.assertIn(":100", code)
        torch.testing.assert_close(out, x * 2.0)

    def test_size1_dim_broadcasts_unpadded(self) -> None:
        # size-1 dim under a wider block must broadcast, not be zero-padded.
        @helion.kernel(backend="pallas")
        def kernel(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile0, tile1 in hl.tile(x.size()):
                out[tile0, tile1] = x[tile0, tile1] * m[tile0, :]
            return out

        x = torch.randn((64, 128), device=DEVICE)
        m = torch.randn((64, 1), device=DEVICE)
        code, out = code_and_output(kernel, (x, m), block_sizes=[16, 128])
        self.assertNotIn("jnp.pad", code)
        torch.testing.assert_close(out, x * m)

    def test_atomic_add_clamped_ref(self) -> None:
        # dim 10 < block 32: the RMW reads _prev and stores to a clamped ref,
        # so the padded value operand must be sliced back to match.
        @helion.kernel(backend="pallas")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            for tile in hl.tile(x.size(0)):
                hl.atomic_add(x, [tile], y[tile])
            return x

        x = torch.zeros(10, device=DEVICE)
        y = torch.ones(10, device=DEVICE)
        _code, out = code_and_output(kernel, (x, y), block_sizes=[32])
        torch.testing.assert_close(out, torch.ones(10, device=DEVICE))

    @skipIfPallas("indirect access is unsupported by both one-hot and DMA lowering")
    def test_masked_load_spanning_tensor(self) -> None:
        # Tile spans past the tensor's extent (concat pattern): the padded
        # load composes with extra_mask / where.
        @helion.kernel(backend="pallas")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [x.size(0), x.size(1) + y.size(1)], dtype=x.dtype, device=x.device
            )
            for tile0, tile1 in hl.tile(out.size()):
                x_part = hl.load(
                    x, [tile0, tile1], extra_mask=(tile1.index < x.size(1))[None, :]
                )
                y_part = hl.load(
                    y,
                    [tile0, tile1.index - x.size(1)],
                    extra_mask=(tile1.index >= x.size(1))[None, :],
                )
                out[tile0, tile1] = torch.where(
                    (tile1.index < x.size(1))[None, :], x_part, y_part
                )
            return out

        x = torch.randn((32, 20), device=DEVICE)
        y = torch.randn((32, 44), device=DEVICE)
        code, out = code_and_output(kernel, (x, y), block_sizes=[16, 64])
        self.assertIn("jnp.pad", code)
        torch.testing.assert_close(out, torch.cat([x, y], dim=1))


# out = (x @ w[:, :half]) * (x @ w[:, half:]): the inner loop loads w at two
# column windows, w[k, n] and w[k, n.index + half].
@helion.kernel(backend="pallas")
def gate_up_product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    half = w.shape[1] // 2
    out = torch.empty((M, half), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([M, half]):
        gate = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        up = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            a = x[tile_m, tile_k]
            gate = gate + torch.matmul(a, w[tile_k, tile_n])
            up = up + torch.matmul(a, w[tile_k, tile_n.index + half])
        out[tile_m, tile_n] = (gate * up).to(out.dtype)
    return out


# gate_up_product with the offset window, w[k, n.index + half], loaded first.
@helion.kernel(backend="pallas")
def up_gate_product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    half = w.shape[1] // 2
    out = torch.empty((M, half), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([M, half]):
        gate = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        up = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            a = x[tile_m, tile_k]
            up = up + torch.matmul(a, w[tile_k, tile_n.index + half])
            gate = gate + torch.matmul(a, w[tile_k, tile_n])
        out[tile_m, tile_n] = (gate * up).to(out.dtype)
    return out


# out = x @ w plus row 1 of each k tile of w: the inner loop loads w at its
# tile and at row tile_k.begin + 1, which lies inside that tile.
@helion.kernel(backend="pallas")
def matmul_plus_tile_row(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[1]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = acc + torch.matmul(x[tile_m, tile_k], w[tile_k, tile_n])
            acc = acc + w[tile_k.begin + 1, tile_n][None, :]
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasInnerLoopWindows(TestCase):
    """One tensor accessed at several windows inside an inner loop."""

    @parametrize("kernel", [gate_up_product, up_gate_product])
    @parametrize("loop_type", _LOOP_TYPES)
    def test_tile_and_offset_tile_windows(self, kernel, loop_type: str) -> None:
        torch.manual_seed(0)
        x = torch.randint(-2, 3, (64, 256)).to(DEVICE, torch.float32)
        w = torch.randint(-2, 3, (256, 512)).to(DEVICE, torch.float32)
        _code, out = code_and_output(
            kernel, (x, w), block_sizes=[32, 128, 128], pallas_loop_type=loop_type
        )
        torch.testing.assert_close(out, (x @ w[:, :256]) * (x @ w[:, 256:]))

    @parametrize("loop_type", _LOOP_TYPES)
    def test_tile_and_in_tile_row_share_window(self, loop_type: str) -> None:
        torch.manual_seed(0)
        x = torch.randint(-2, 3, (64, 256)).to(DEVICE, torch.float32)
        w = torch.randint(-2, 3, (256, 256)).to(DEVICE, torch.float32)
        _code, out = code_and_output(
            matmul_plus_tile_row,
            (x, w),
            block_sizes=[32, 128, 128],
            pallas_loop_type=loop_type,
        )
        torch.testing.assert_close(out, x @ w + w[1::128].sum(0))


instantiate_parametrized_tests(TestPallasJaggedCarrySimple)
instantiate_parametrized_tests(TestPallasJaggedCarryBmm)
instantiate_parametrized_tests(TestPallasMultipleOfPromises)
instantiate_parametrized_tests(TestPallasJaggedIndexing)
instantiate_parametrized_tests(TestPallasJaggedReductions)
instantiate_parametrized_tests(TestPallasJaggedCarryRejects)
instantiate_parametrized_tests(TestPallasVmemScalarLoad)
instantiate_parametrized_tests(TestPallasInnerLoopWindows)
