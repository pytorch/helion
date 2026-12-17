"""``mpp_matmul._run_lane_loops_once`` on hand-built kernel bodies: which
staging lane loops it deals out over the threads (``_Replicas``), in blocks
whose loads go first or round robin, and which it keeps.  AST in, AST out:
no device."""

from __future__ import annotations

import ast
import re
import textwrap
import unittest

import pytest
import torch

from helion._compiler.metal import mpp_matmul
from helion._testing import skipUnlessBackends

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


_SPREAD_OWNER = "_mpp_owner = tid[0] == 0 and tid[2] == 0\n"
_SPREAD_VALUE = "v_1 = float(slice_lane_0) * 2.0"
_SPREAD_STAGE = (
    "_helion_mpp_stage(_mpp_tile, tid[1] * 16 + slice_lane_0, v_1,"
    " slice_lane_0 < 16 and _mpp_owner, (0, 2))"
)


def _spread_body(
    pre: str = "",
    run: tuple[str, ...] = (_SPREAD_VALUE, _SPREAD_STAGE),
    extent: str = "16",
    wrap: str | None = None,
) -> str:
    """A kernel body whose lane loop holds the staging statements ``run``
    beside a K loop holding an op, after ``pre``, under ``wrap``."""
    loop = "\n".join(
        [
            f"for slice_lane_0 in range({extent}):",
            *(f"    {s}" for s in run),
            "    for offset_3 in tl.range(0, 64, 16):",
            "        acc = _helion_mpp_run(0)",
        ]
    )
    if wrap is not None:
        loop = f"{wrap}\n{textwrap.indent(loop, '    ')}"
    return f"{_SPREAD_OWNER}{pre}{loop}\n"


def _spread_value(scale: str) -> tuple[str, str]:
    return (f"v_1 = float(slice_lane_0) * {scale}", _SPREAD_STAGE)


def _spread_owner(test: str) -> str:
    """A body whose staging write's last term is a name bound to ``test``."""
    stage = _SPREAD_STAGE.replace("_mpp_owner,", "_mpp_owner_9,")
    return _spread_body(f"_mpp_owner_9 = {test}\n", (_SPREAD_VALUE, stage))


class TestMppStagingSpreadRule(unittest.TestCase):
    """``_run_lane_loops_once`` on hand-built bodies at threadgroup
    (8, 32, 1), where the staging writes pin ``tid[0]`` (8 threads) and
    ``tid[2]``: which lane loops are dealt out over ``tid[0]``."""

    def _rewrite(
        self,
        source: str,
        tg_size: tuple[int, int, int] = (8, 32, 1),
        tensor_dtypes: dict[str, torch.dtype] | None = None,
    ) -> list[ast.stmt]:
        return mpp_matmul._run_lane_loops_once(
            ast.parse(source).body,
            set(),
            tensor_dtypes or {},
            frozenset({"_mpp_tile", "_mpp_tile_1"}),
            tg_size,
        )

    def _lanes(self, source: str, tg_size: tuple[int, int, int] = (8, 32, 1)) -> str:
        """The header of the staging lane loop after the rewrite."""
        out = self._rewrite(source, tg_size)
        text = ast.unparse(ast.fix_missing_locations(ast.Module(out, [])))
        (header,) = re.findall(r"for slice_lane_0 in range\(.*\):", text)
        return header

    def test_deals_lanes(self) -> None:
        loop = self._rewrite(_spread_body())[1]
        self.assertEqual(
            ast.unparse(ast.fix_missing_locations(loop)).splitlines(),
            [
                "for slice_lane_0 in range(tid[0], 16, 8):",
                "    v_1 = float(slice_lane_0) * 2.0",
                (
                    "    _helion_mpp_stage(_mpp_tile, tid[1] * 16 + slice_lane_0, v_1,"
                    " slice_lane_0 < 16, ())"
                ),
            ],
        )
        self.assertEqual(
            self._lanes(_spread_body(), (2, 32, 1)),
            "for slice_lane_0 in range(tid[0], 16, 2):",
        )

    def test_blocks_where_loads_go_first(self) -> None:
        """Lanes whose loads fit the wide lane arrays
        (``lane_fold.MAX_WIDE_LANE_ARRAY_BYTES``) are dealt in blocks, their
        loads issued first, a run of 4 lanes at a time where a whole block's
        don't fit and each lane issues several loads; lanes of one load whose
        block doesn't fit, whose loads don't fit a run either, or that bind
        a name twice, stay round robin, as do the lanes of
        :meth:`test_deals_lanes`, which load nothing."""
        word = (
            "w_0 = tl.load(x + (tid[1] * 64 + slice_lane_0), slice_lane_0 < 64,"
            " other=0)"
        )
        stage = _SPREAD_STAGE.replace("16", "64")
        dtypes = {"x": torch.int32, "y": torch.int32, "z": torch.int32}

        def text(*run: str, extent: str = "64") -> str:
            out = self._rewrite(
                _spread_body(run=run, extent=extent), tensor_dtypes=dtypes
            )
            return ast.unparse(ast.fix_missing_locations(ast.Module(out, [])))

        # 8 lanes a thread, one int32 load: 32 bytes of lane arrays.
        blocked = text(word, "v_1 = float(w_0) * 2.0", stage)
        self.assertIn("for slice_lane_0_blk in range(8):", blocked)
        self.assertIn(
            "slice_lane_0 = static_cast(int, tid[0]) * 8 + slice_lane_0_blk", blocked
        )
        self.assertIn("_metal_lane_array('int', 8)", blocked)
        # 16 lanes a thread, one int32 load: 64 bytes a block; a run of 4
        # would fit, but one load a lane gains nothing from going first.
        wide = text(
            word.replace("64", "128"),
            "v_1 = float(w_0) * 2.0",
            _SPREAD_STAGE.replace("16", "128"),
            extent="128",
        )
        self.assertIn("for slice_lane_0 in range(tid[0], 128, 8):", wide)
        self.assertNotIn("_mpp_run_", wide)
        # Two int32 loads: 64 bytes a block of 8, 32 a run of 4, so the
        # block runs in runs of 4 lanes, each run's loads first.
        second = word.replace("w_0", "w_1").replace("x +", "y +")
        runs = text(word, second, "v_1 = float(w_0 + w_1) * 2.0", stage)
        self.assertIn("for _mpp_run_slice_lane_0 in range(2):", runs)
        self.assertIn("for slice_lane_0_blk in range(4):", runs)
        self.assertIn(
            "slice_lane_0 = static_cast(int, tid[0]) * 8 + "
            "_mpp_run_slice_lane_0 * 4 + slice_lane_0_blk",
            runs,
        )
        self.assertEqual(runs.count("_metal_lane_array('int', 4)"), 2)
        # Three: 48 bytes even a run of 4.
        third = word.replace("w_0", "w_2").replace("x +", "z +")
        self.assertIn(
            "for slice_lane_0 in range(tid[0], 64, 8):",
            text(word, second, third, "v_1 = float(w_0 + w_1 + w_2) * 2.0", stage),
        )
        # A name bound twice before it is read, which ``_Replicas.spread``
        # accepts.
        index = "i_1 = tid[1] * 64 + slice_lane_0"
        self.assertIn(
            "for slice_lane_0 in range(tid[0], 64, 8):",
            text(
                index,
                index,
                word,
                "v_1 = float(w_0)",
                stage.replace("tid[1] * 64 + slice_lane_0,", "i_1,"),
            ),
        )

    def test_nest_under_round_robin_stays_round_robin(self) -> None:
        """A staging nest whose outer lanes are dealt round robin (no more of
        them than their axis's threads) deals its inner lanes round robin as
        well, though their loads would fit a block: a blocked loop inside a
        lane loop gets no loads-first rewrite (``_loads_first_all``)."""
        source = (
            _SPREAD_OWNER
            + "for slice_lane_1 in range(4):\n"
            + "    for slice_lane_0 in range(32):\n"
            + "        w_0 = tl.load(x + (slice_lane_1 * 32 + slice_lane_0),"
            + " slice_lane_0 < 32, other=0)\n"
            + "        v_1 = float(w_0) * 2.0\n"
            + "        _helion_mpp_stage(_mpp_tile, slice_lane_1 * 32 + slice_lane_0,"
            + " v_1, slice_lane_0 < 32 and _mpp_owner, (0, 2))\n"
            + "    for offset_3 in tl.range(0, 64, 16):\n"
            + "        acc = _helion_mpp_run(0)\n"
        )
        out = self._rewrite(source, (8, 1, 4), {"x": torch.int32})
        text = ast.unparse(ast.fix_missing_locations(ast.Module(out, [])))
        self.assertIn("for slice_lane_1 in range(tid[0], 4, 8):", text)
        self.assertIn("for slice_lane_0 in range(tid[2], 32, 4):", text)
        self.assertNotIn("_blk", text)

    def test_runs_in_a_lane_loop_go_round_robin(self) -> None:
        """A block's runs in a lane loop that stays a loop, whose loads
        ``_loads_first_all`` can't move first there, are dealt round robin
        instead (``mpp_matmul._runs_round_robin``)."""
        word = (
            "        {w} = tl.load({t} + (lane_7 * 64 + slice_lane_0),"
            " slice_lane_0 < 64, other=0)\n"
        )
        source = (
            _SPREAD_OWNER
            + "for lane_7 in range(2):\n"
            + "    for slice_lane_0 in range(64):\n"
            + word.format(w="w_0", t="x")
            + word.format(w="w_1", t="y")
            + "        v_1 = float(w_0 + w_1) * 2.0\n"
            + "        _helion_mpp_stage(_mpp_tile, lane_7 * 64 + slice_lane_0, v_1,"
            + " slice_lane_0 < 64 and _mpp_owner, (0, 2))\n"
            + "        for offset_3 in tl.range(0, 64, 16):\n"
            + "            acc = _helion_mpp_run(0)\n"
        )
        out = self._rewrite(source, tensor_dtypes={"x": torch.int32, "y": torch.int32})
        text = ast.unparse(ast.fix_missing_locations(ast.Module(out, [])))
        self.assertIn("for lane_7 in range(2):", text)
        self.assertIn("for slice_lane_0 in range(tid[0], 64, 8):", text)
        self.assertNotIn("_mpp_run_", text)

    def test_uniform_inputs_deal_lanes(self) -> None:
        """Names and control every thread of the threadgroup computes alike,
        a write index through a name, and a per-element name of an element
        loop, which declares its own variable."""
        for name, source in {
            "uniform_if_assign": _spread_body(
                "s = 1.0\nif tgid[0] < 4:\n    s = 2.0\n", _spread_value("s")
            ),
            "uniform_augassign": _spread_body(
                "s = 1.0\ns += 2.0\n", _spread_value("s")
            ),
            "under_uniform_if": _spread_body(wrap="if tgid[0] < 4:"),
            "under_uniform_for": _spread_body(wrap="for i in tl.range(0, 4):"),
            "index_through_a_name": _spread_body(
                run=(
                    "i_1 = tid[1] * 16 + slice_lane_0",
                    _SPREAD_VALUE,
                    _SPREAD_STAGE.replace("tid[1] * 16 + slice_lane_0,", "i_1,"),
                )
            ),
            "element_loop_bind": _spread_body(
                "s = 2.0\nfor _e in _helion_mpp_elements(acc):\n    s = float(tid[0])\n",
                _spread_value("s"),
            ),
        }.items():
            with self.subTest(name=name):
                self.assertEqual(
                    self._lanes(source), "for slice_lane_0 in range(tid[0], 16, 8):"
                )

    def _spread_alone(self, *run: str) -> None:
        """Assert ``_Replicas.spread`` keeps a lane loop holding ``run``."""
        body = ast.parse(
            _SPREAD_OWNER
            + "for slice_lane_0 in range(16):\n"
            + "".join(f"    {s}\n" for s in run)
        ).body
        loop = body[1]
        assert isinstance(loop, ast.For)
        replicas = mpp_matmul._Replicas(body, (8, 32, 1), frozenset({"_mpp_tile"}))
        self.assertIs(replicas.spread(loop), loop)

    def test_keeps_a_collective(self) -> None:
        """A collective in the run must run as often on every thread, even
        one whose result no write reads."""
        self._spread_alone(
            "s_1 = helion_red.simd_sum(float(slice_lane_0))",
            _SPREAD_VALUE,
            _SPREAD_STAGE,
        )

    def test_keeps_a_carry_to_a_later_lane(self) -> None:
        """A name a lane reads before a statement assigns it holds the
        previous lane's value.  ``_distribute_lane_loop`` hands such a loop
        to the jam, so only a direct call reaches ``spread`` with it."""
        self._spread_alone(*_spread_value("s"), "s = float(slice_lane_0)")

    def test_keeps(self) -> None:
        """Kept: one case per condition of the rule, per form that binds a
        name the run reads, per owner check and per kind of thread-varying
        control around the loop."""
        stage = _SPREAD_STAGE
        tile_1 = stage.replace("_mpp_tile,", "_mpp_tile_1,")
        cases = {
            "range_not_constant": _spread_body(extent="n"),
            "range_with_start": _spread_body(extent="0, 16"),
            "reduction_in_run": _spread_body(
                run=(
                    "s_1 = helion_red.simd_sum(float(slice_lane_0))",
                    "v_1 = s_1 * 2.0",
                    stage,
                )
            ),
            "threadgroup_read_in_run": _spread_body(
                run=("v_1 = _mpp_tile_1[slice_lane_0] * 2.0", stage)
            ),
            "device_store_in_run": _spread_body(
                run=(_SPREAD_VALUE, "tl.store(out + slice_lane_0, v_1, None)", stage)
            ),
            **{
                f"reduction_in_write_{arg}": _spread_body(
                    run=(_SPREAD_VALUE, stage.replace(old, new))
                )
                for arg, old, new in (
                    (
                        "index",
                        "slice_lane_0,",
                        "slice_lane_0 + helion_red.simd_max(0),",
                    ),
                    ("value", " v_1,", " helion_red.simd_max(v_1),"),
                    ("predicate", " < 16 ", " < helion_red.simd_max(16) "),
                )
            },
            "lane_jammed_name": _SPREAD_OWNER
            + "for slice_lane_0 in range(16):\n"
            + "    for lane_1 in range(2):\n"
            + "        t_1 = foo(tid[0], lane_1)\n"
            + "        for offset_3 in tl.range(0, 64, 16):\n"
            + "            acc = _helion_mpp_run(0)\n"
            + "        v_1 = float(slice_lane_0) * t_1\n"
            + f"        {stage}\n",
            "different_pins": _spread_body(
                "_mpp_owner_1 = tid[0] == 0\n",
                (
                    _SPREAD_VALUE,
                    stage,
                    tile_1.replace("_mpp_owner, (0, 2)", "_mpp_owner_1, (0,)"),
                ),
            ),
            "reads_tid": _spread_body(
                run=("v_1 = float(slice_lane_0 + tid[0])", stage)
            ),
            "index_without_lane": _spread_body(
                run=(_SPREAD_VALUE, stage.replace(" + slice_lane_0,", ","))
            ),
            "index_rebound": _spread_body(
                run=(
                    "i_1 = tid[1] * 16 + slice_lane_0",
                    "i_1 = tid[1] * 16",
                    _SPREAD_VALUE,
                    stage.replace("tid[1] * 16 + slice_lane_0,", "i_1,"),
                )
            ),
            "self_carry": _spread_body(
                "s = 0.0\n",
                ("s = s + float(slice_lane_0)", stage.replace(" v_1,", " s,")),
            ),
            "self_carry_two": _spread_body(
                "s = 0.0\n",
                (
                    "v_1 = float(slice_lane_0)",
                    "s = s + v_1",
                    stage.replace(" v_1,", " s,"),
                ),
            ),
            **{
                name: _spread_body(pre, _spread_value(scale))
                for name, pre, scale in (
                    ("if_tid", "s = 1.0\nif tid[0] < 4:\n    s = 2.0\n", "s"),
                    ("for_tid", "s = 1.0\nfor i in range(tid[0]):\n    s = 2.0\n", "s"),
                    ("while_tid", "s = 1.0\nwhile tid[0] < 4:\n    s = 2.0\n", "s"),
                    ("walrus_in_test", "if (s := float(tid[0])) > 0:\n    pass\n", "s"),
                    ("augassign", "s = 1.0\ns += float(tid[0])\n", "s"),
                    ("tuple_target", "s, t = (float(tid[0]), 1.0)\n", "s"),
                    ("annassign", "s: float = float(tid[0])\n", "s"),
                    (
                        "for_target",
                        "for j in range(tid[0], tid[0] + 1):\n    pass\n",
                        "float(j)",
                    ),
                    ("whole_tid", "s = helper(tid)\n", "s"),
                    ("coop_value", "s = _helion_mpp_acc(0)\n", "s"),
                    ("subscript_store", "arr[0] = float(tid[0])\n", "arr[0]"),
                    ("attribute_store", "o.x = float(tid[0])\n", "o.x"),
                    ("nested_store", "o.x[0][0] = float(tid[0])\n", "o.x[0][0]"),
                    (
                        "bound_later_in_a_loop",
                        "s = 1.0\nfor i in tl.range(0, 4):\n    u = s\n    s = float(tid[0])\n",
                        "u",
                    ),
                    ("tid_named_axis", "j = 0\n", "tid[j]"),
                )
            },
            "last_term_not_a_name": _spread_body(
                run=(_SPREAD_VALUE, stage.replace("_mpp_owner,", "tgid[0] < 12,"))
            ),
            "owner_axes_mismatch": _spread_owner("tid[0] == 0"),
            "owner_tests_tgid": _spread_owner("tgid[0] == 0 and tid[2] == 0"),
            "owner_nonzero": _spread_owner("tid[0] == 1 and tid[2] == 0"),
            "owner_not_equality": _spread_owner("tid[0] <= 0 and tid[2] == 0"),
            "owner_chained": _spread_owner("tid[0] == 0 == tgid[0] and tid[2] == 0"),
            "owner_named_axis": _spread_owner("tid[j] == 0 and tid[2] == 0"),
            "owner_named_value": _spread_owner("tid[0] == k and tid[2] == 0"),
            "owner_rebound": _spread_body(
                "if tgid[0] < 1:\n    _mpp_owner = tid[0] == 0 and tid[2] == 0\n"
            ),
            "under_tid_if": _spread_body(wrap="if tid[0] < 4:"),
            "under_tid1_if": _spread_body(wrap="if tid[1] < 4:"),
            "under_tid1_else": _spread_body(wrap="if tid[1] < 4:\n    pass\nelse:"),
            "under_tid_for": _spread_body(wrap="for i in range(tid[1]):"),
        }
        for name, source in cases.items():
            with self.subTest(name=name):
                self.assertNotIn("tid[", self._lanes(source))
        for name, tg_size in (("two_threaded_pins", (8, 32, 4)), ("none", (1, 32, 1))):
            with self.subTest(name=name):
                self.assertNotIn("tid[", self._lanes(_spread_body(), tg_size))
