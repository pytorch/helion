"""A SIMD group's byte stores a row at a time, staged in threadgroup memory
and written 8 bytes a lane (``metal/staged_stores.py``), rendered on CPU
without a Metal device."""

from __future__ import annotations

import ast
import re
import unittest

import pytest
import torch

import helion
from helion._compiler.metal.staged_stores import stage_lane_stores
from helion._testing import skipUnlessBackends
from helion._testing.metal import STAGE_CONFIG
from helion._testing.metal import kernel_body
from helion._testing.metal import render_msl
from helion._testing.metal import stage_codes_rows
from helion._testing.metal import stage_codes_rows_2d
from helion._testing.metal import stage_codes_rows_looped
from helion._testing.metal import stage_codes_rows_pair
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _calls(msl: str, name: str) -> int:
    return len(re.findall(rf"\b{name}\(", msl))


def _staged(msl: str) -> bool:
    return bool(_calls(msl, "_helion_stage_put") or _calls(msl, "_helion_stage_flush8"))


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows_read_back(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """stage_codes_rows, then each code's row read back: the codes are read
    in the kernel, so their stores can't wait for a flush."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty([m, ng, per, lanes], dtype=torch.int8, device=x.device)
    total = torch.empty([m, ng, lanes], dtype=torch.float32, device=x.device)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for a in hl.static_range(per):
            q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
            out[tm, tg, a, :] = q.to(torch.int8)
        s = hl.zeros([tm, tg, lanes], dtype=torch.float32)
        for a in hl.static_range(per):
            s = s + out[tm, tg, a, :].to(torch.float32)
        total[tm, tg, :] = s
    return out, total


@helion.kernel(backend="metal", static_shapes=True)
def stage_floats_rows(x: torch.Tensor) -> torch.Tensor:
    """stage_codes_rows's rows as float32 values: 4 bytes a lane, not 1."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty_like(x)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for a in hl.static_range(per):
            out[tm, tg, a, :] = torch.round(x[tm, tg, a, :] * 4.0)
    return out


class TestStagedStores(unittest.TestCase):
    def test_codes_rows_stage(self) -> None:
        """8 rows of 32 lanes a group: the 8 byte stores of each SIMD group
        go to its 256 bytes of one tile, flushed once after the last."""
        x = torch.randn(4, 26, 8, 32)
        msl = render_msl(stage_codes_rows, (x,), STAGE_CONFIG)
        body = kernel_body(msl)
        self.assertEqual(_calls(body, "_helion_stage_put"), 8)
        self.assertEqual(_calls(body, "_helion_stage_flush8"), 1)
        self.assertNotRegex(body, r"\bout\[")
        # 8 SIMD groups of 32 lanes, 8 rows each
        self.assertIn(
            "threadgroup char _helion_stage[2048] __attribute__((aligned(16)));", msl
        )
        lines = [line.strip() for line in body.splitlines()]
        flush = next(
            i for i, line in enumerate(lines) if "_helion_stage_flush8(" in line
        )
        puts = [i for i, line in enumerate(lines) if "_helion_stage_put(" in line]
        self.assertGreater(flush, max(puts))

    def test_more_rows_flush_more_chunks(self) -> None:
        """16 rows: each lane flushes two 8-byte chunks."""
        x = torch.randn(4, 26, 16, 32)
        body = kernel_body(render_msl(stage_codes_rows, (x,), STAGE_CONFIG))
        self.assertEqual(_calls(body, "_helion_stage_put"), 16)
        self.assertRegex(body, r"_helion_stage_flush8\(out, .*, 64, ")

    def test_looped_groups_stage(self) -> None:
        """A loop over a row's groups: each step stages and flushes its rows
        (the flush's second barrier lets the next step's puts reuse them)."""
        x = torch.randn(4, 26, 8, 32)
        body = kernel_body(render_msl(stage_codes_rows_looped, (x,), STAGE_CONFIG))
        loop = body.index("for (int offset_1")
        self.assertGreater(body.index("_helion_stage_put("), loop)
        self.assertGreater(body.index("_helion_stage_flush8("), loop)

    def test_threadgroup_planes_index_their_simd_groups(self) -> None:
        """A threadgroup of 32 x 2 x 4 threads: SIMD group tid[1] + 2 tid[2]."""
        x = torch.randn(4, 26, 8, 32)
        config = helion.Config(block_sizes=[2, 4], num_warps=8)
        body = kernel_body(render_msl(stage_codes_rows_2d, (x,), config))
        self.assertIn("constexpr uint _TG_SIZE_Z = 4;", body)
        self.assertIn("_helion_stage, ((tid[1] + (2 * tid[2])) * 256), ", body)

    def test_interleaved_groups_take_regions_of_their_own(self) -> None:
        """Two buffers' rows stored side by side: each group's puts go to a
        region of its own, flushed after its last store."""
        x = torch.randn(4, 26, 8, 32)
        msl = render_msl(stage_codes_rows_pair, (x,), STAGE_CONFIG)
        body = kernel_body(msl)
        self.assertEqual(_calls(body, "_helion_stage_put"), 16)
        self.assertIn("threadgroup char _helion_stage[4096]", msl)
        self.assertRegex(
            body,
            r"_helion_stage_flush8\(out, [^;]*, _helion_stage, \(tid\[1\] \* 256\),",
        )
        self.assertRegex(
            body,
            r"_helion_stage_flush8\(neg, [^;]*, _helion_stage, \(2048 \+ \(tid\[1\] \* 256\)\),",
        )

    def test_too_few_rows_keep_their_stores(self) -> None:
        """4 rows: half the lanes would flush nothing."""
        x = torch.randn(4, 26, 4, 32)
        body = kernel_body(render_msl(stage_codes_rows, (x,), STAGE_CONFIG))
        self.assertFalse(_staged(body))

    def test_half_width_lanes_keep_their_stores(self) -> None:
        """16 lanes a row: a SIMD group's 32 threads span two rows' halves,
        and tid[0] isn't its lane."""
        x = torch.randn(4, 26, 8, 16)
        body = kernel_body(render_msl(stage_codes_rows, (x,), STAGE_CONFIG))
        self.assertFalse(_staged(body))

    def test_read_codes_keep_their_stores(self) -> None:
        """The kernel reads the codes back: their stores stay."""
        x = torch.randn(4, 26, 8, 32)
        body = kernel_body(render_msl(stage_codes_rows_read_back, (x,), STAGE_CONFIG))
        self.assertFalse(_staged(body))

    def test_float_rows_keep_their_stores(self) -> None:
        """Only byte stores stage: a float32 row is 128 bytes."""
        x = torch.randn(4, 26, 8, 32)
        body = kernel_body(render_msl(stage_floats_rows, (x,), STAGE_CONFIG))
        self.assertFalse(_staged(body))

    def _stage(self, src: str, budget: int = 32768) -> str | None:
        stmts = ast.parse(src).body
        out, tile = stage_lane_stores(
            stmts,
            {"x": "char", "y": "char"},
            frozenset({"x", "y"}),
            (32, 4, 1),
            budget,
            reserved=set(),
        )
        return None if tile is None else ast.unparse(out)

    def _rows(self, mask: str = "m", rows: int = 8, base: str = "b * 256") -> str:
        return "\n".join(
            ["lane = tid[0]"]
            + [
                f"tl.store(x + ({base} + {r * 32} + lane), v{r}, {mask})"
                for r in range(rows)
            ]
        )

    def test_rows_stage(self) -> None:
        out = self._stage(self._rows())
        assert out is not None
        self.assertIn(
            "_helion_stage_flush8(x, b * 256, _helion_stage, tid[1] * 256, lane, 32, m)",
            out,
        )

    def test_lane_mask_keeps_its_stores(self) -> None:
        """A mask that differs between lanes: the SIMD group can't wait at
        the flush's barrier together."""
        self.assertIsNone(self._stage(self._rows(mask="lane < 30")))
        self.assertIsNone(self._stage("k = lane < 30\n" + self._rows(mask="k")))

    def test_lane_array_mask_keeps_its_stores(self) -> None:
        """A mask read from a lane array a call filled with the lane: the
        call's arguments take its reads."""
        src = "lane = tid[0]\nk = _metal_lane_array('bool', 1)\n_metal_lane_put(k, 0, lane < 30)\n"
        self.assertIsNone(self._stage(src + self._rows(mask="k[0]")))

    def test_mask_or_base_assigned_between_keeps_its_stores(self) -> None:
        """A mask or base assigned between the stores: the flush, after the
        last, would see the last value, not each store's."""
        rows = self._rows().splitlines()
        for name in ("m", "b"):
            with self.subTest(name=name):
                src = "\n".join([*rows[:4], f"{name} = q", *rows[4:]])
                self.assertIsNone(self._stage(src))
        # assigned before the first store: the flush sees each store's value
        self.assertIsNotNone(self._stage("m = q\nb = r\n" + self._rows()))

    def test_second_group_keeps_its_stores(self) -> None:
        """Two groups of one buffer (masks m and k): flushed one after the
        other, they could reverse which of two stores of a byte wins."""
        rows = self._rows().splitlines()
        other = [line.replace(", m)", ", k)") for line in rows[1:]]
        self.assertIsNone(self._stage("\n".join([*rows, *other])))

    def test_whole_tid_keeps_its_stores(self) -> None:
        """A mask from a helper given tid whole, which may read tid[0]."""
        self.assertIsNone(self._stage("k = f(tid)\n" + self._rows(mask="k")))
        # tid[1] and tid[2] are the same over a SIMD group 32 lanes wide
        self.assertIsNotNone(
            self._stage("k = tid[1] + 2 * tid[2] < 3\n" + self._rows(mask="k"))
        )

    def test_memory_read_mask_or_base_keeps_its_stores(self) -> None:
        """A mask or base that reads memory, which a store between the rows
        could change before the flush computes them."""
        self.assertIsNone(self._stage(self._rows(mask="y[tid[1]] != 0")))
        self.assertIsNone(self._stage(self._rows(base="idx[0] * 256")))
        self.assertIsNone(self._stage(self._rows(mask="tl.load(y + tid[1], m, 0)")))

    def test_odd_base_keeps_its_stores(self) -> None:
        """A base that is not a multiple of 8: the chunks aren't aligned."""
        self.assertIsNone(self._stage(self._rows(base="b * 256 + 4")))
        self.assertIsNone(self._stage(self._rows(base="b")))

    def test_rows_apart_keep_their_stores(self) -> None:
        """Rows 64 bytes apart: the SIMD group's rows leave gaps."""
        src = "\n".join(
            ["lane = tid[0]"]
            + [f"tl.store(x + (b * 512 + {r * 64} + lane), v{r}, m)" for r in range(8)]
        )
        self.assertIsNone(self._stage(src))

    def test_lane_condition_keeps_its_stores(self) -> None:
        """Stores under a condition on the lane."""
        src = "lane = tid[0]\nif lane < 16:\n" + "\n".join(
            f"    tl.store(x + (b * 256 + {r * 32} + lane), v{r}, m)" for r in range(8)
        )
        self.assertIsNone(self._stage(src))

    def test_other_access_keeps_its_stores(self) -> None:
        """x is read elsewhere in the kernel."""
        self.assertIsNone(self._stage(self._rows() + "\nw = tl.load(x + b, m, 0)"))

    def test_budget_keeps_its_stores(self) -> None:
        """The tile takes 4 SIMD groups' 256 bytes: 1024 bytes."""
        self.assertIsNotNone(self._stage(self._rows(), budget=1024))
        self.assertIsNone(self._stage(self._rows(), budget=1023))


if __name__ == "__main__":
    unittest.main()
