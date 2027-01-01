from __future__ import annotations

import ast
import asyncio
import builtins
from concurrent.futures import ThreadPoolExecutor
import contextlib
import contextvars
import dis
import functools
import importlib.metadata
import itertools
import sys
import threading
import types
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend import read_launcher_source
from helion._compiler.output_code_utils import dependency_free_runtime_source
from helion._compiler.output_code_utils import private_module_statements
from helion._compiler.pallas.backend import PallasBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfFn
from helion._testing import skipIfRefEager
from helion._testing import skipIfRocm
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import use_triton_cpu_interpreter
from helion.autotuner.logger import classify_triton_exception
import helion.language as hl
import helion.runtime
from helion.runtime.triton import launcher as triton_launcher
from helion.runtime.triton.launcher import _get_persistent_state
from helion.runtime.triton.launcher import _get_remote_copy_scratch
from helion.runtime.triton.launcher import default_launcher as triton_default_launcher
from helion.runtime.triton.launcher import stream_queue

if TYPE_CHECKING:
    from collections.abc import Callable

# The launcher's checks run against a faked driver; the persistent state and
# padding tests run on the GPU (``cuda``).
pytestmark = pytest.mark.cpu_only

if triton_launcher.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _specialized(x, n, f, b, none, c: tl.constexpr):
        """Arguments of every kind a cached launch keys."""

    @triton.jit(do_not_specialize=["y", "n"], do_not_specialize_on_alignment=["x", "m"])
    def _unspecialized(x, y, n, m):
        """Arguments that Triton does not specialize (``y``, ``n``) or not on
        their alignment (``x``, ``m``)."""

    @triton.jit
    def _add_into(x, y, out, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        tl.store(
            out + offsets,
            tl.load(x + offsets, mask=mask) + tl.load(y + offsets, mask=mask),
            mask=mask,
        )

    # A global that ``_scale_into`` reads, which a test changes.
    _SCALE = tl.constexpr(2)

    @triton.jit
    def _scale_into(x, out, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        tl.store(out + offsets, tl.load(x + offsets, mask=mask) * _SCALE, mask=mask)

    @triton.jit
    def _clock(dummy):
        return tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;",
            "=l,r",
            [dummy],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _timed_dot(
        x,
        w,
        y,
        record,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        IEEE: tl.constexpr,
    ):
        """Each program's product of ``x`` and ``w`` into ``y``, and its SM and
        when it ran into ``record``."""
        program = tl.program_id(0)
        start = _clock(program)
        rows, cols = tl.arange(0, BM), tl.arange(0, BN)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k in tl.range(0, K, BK):
            ks = k + tl.arange(0, BK)
            a = tl.load(x + rows[:, None] * K + ks[None, :])
            b = tl.load(w + ks[:, None] * BN + cols[None, :])
            if IEEE:
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
        tl.store(y + program * BM * BN + rows[:, None] * BN + cols[None, :], acc)
        sm = tl.inline_asm_elementwise(
            "mov.u32 $0, %smid;",
            "=r,r",
            [program],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        tl.store(record + program * 3, sm.to(tl.int64))
        tl.store(record + program * 3 + 1, start)
        tl.store(record + program * 3 + 2, _clock(program))


def _tpu_device() -> torch.device:
    try:
        return torch.device("tpu")
    except RuntimeError:
        return cast("torch.device", SimpleNamespace(type="tpu", index=None))


class TestRuntimeGetNumSm(unittest.TestCase):
    def test_pallas_interpret_cpu_returns_one(self) -> None:
        with patch("helion.runtime._module_is_pallas_interpret", return_value=True):
            self.assertEqual(helion.runtime.get_num_sm(torch.device("cpu")), 1)
            self.assertEqual(
                helion.runtime.get_num_sm(torch.device("cpu"), reserved_sms=8),
                1,
            )

    def test_normal_cpu_still_unsupported(self) -> None:
        with (
            patch("helion.runtime._module_is_pallas_interpret", return_value=False),
            self.assertRaisesRegex(
                AssertionError,
                "TODO: implement for other devices",
            ),
        ):
            helion.runtime.get_num_sm(torch.device("cpu"))

    def test_tpu_returns_one(self) -> None:
        device = _tpu_device()

        self.assertEqual(helion.runtime.get_num_sm(device), 1)
        self.assertEqual(helion.runtime.get_num_sm(device, reserved_sms=8), 1)

    def test_cluster_size_takes_the_resident_clusters(self) -> None:
        """With a cluster size the count is at most the SMs whole clusters
        keep resident less the reserved ones, in whole clusters, and at least
        one cluster; clusters need an NVIDIA CUDA device of sm_90 and up."""
        device = torch.device("cuda", 0)
        capacities = {2: 148, 4: 132, 8: 120}
        properties = SimpleNamespace(multi_processor_count=148, major=10, minor=0)
        with (
            patch("torch.cuda.get_device_properties", return_value=properties),
            patch("torch.version.hip", None),
            patch.object(
                triton_launcher,
                "get_cluster_capacity",
                side_effect=lambda device, size: capacities[size],
            ),
        ):
            for cluster_size, reserved, expected in (
                (1, 0, 148),
                (2, 0, 148),
                (4, 0, 132),
                (8, 0, 120),
                (4, 16, 116),
                (2, 8, 140),
                (4, 130, 4),
            ):
                with self.subTest(cluster_size=cluster_size, reserved=reserved):
                    self.assertEqual(
                        helion.runtime.get_num_sm(
                            device, reserved_sms=reserved, cluster_size=cluster_size
                        ),
                        expected,
                    )
        for other in ("mps", "cpu"):
            with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
                helion.runtime.get_num_sm(torch.device(other), cluster_size=2)
        with (
            patch("torch.version.hip", "6.4"),
            self.assertRaisesRegex(ValueError, "NVIDIA CUDA"),
        ):
            helion.runtime.get_num_sm(device, cluster_size=2)
        with (
            patch("torch.version.hip", None),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            self.assertRaisesRegex(ValueError, "sm_90"),
        ):
            helion.runtime.get_num_sm(device, cluster_size=2)

    def test_device_counts_are_queried_once_a_device(self) -> None:
        """The generated host code of a persistent or ``xcd_remap`` config
        asks for the device's SM and XCD counts on every launch: torch's
        query runs once a device, one patched in its place on every call."""
        properties = {
            3: SimpleNamespace(multi_processor_count=256, gcnArchName="gfx950:xnack-"),
            4: SimpleNamespace(multi_processor_count=32, gcnArchName="gfx950"),
        }
        queries: list[int] = []

        def query(device: torch.device | int) -> SimpleNamespace:
            index = device if isinstance(device, int) else device.index
            assert index is not None
            queries.append(index)
            return properties[index]

        def available() -> bool:
            return True

        with (
            patch("torch.cuda.get_device_properties", query),
            patch("torch.cuda.is_available", available),
            patch.object(triton_launcher, "_CUDA_PROPERTIES", query),
            patch.object(triton_launcher, "_CUDA_IS_AVAILABLE", available),
            patch.dict(triton_launcher._CUDA_SM_COUNTS, clear=True),
            patch.dict(triton_launcher._CUDA_XCD_COUNTS, clear=True),
        ):
            for _ in range(3):
                device = torch.device("cuda", 3)
                self.assertEqual(helion.runtime.get_num_sm(device), 256)
                self.assertEqual(helion.runtime.get_num_xcd(device), 8)
                self.assertEqual(helion.runtime.get_num_xcd(4), 1)
            self.assertEqual(sorted(queries), [3, 3, 4])
            other = SimpleNamespace(multi_processor_count=76, gcnArchName="gfx942")
            with patch("torch.cuda.get_device_properties", return_value=other):
                self.assertEqual(helion.runtime.get_num_sm(device), 76)
                self.assertEqual(helion.runtime.get_num_xcd(device), 2)
            with patch("torch.cuda.is_available", return_value=False):
                self.assertEqual(helion.runtime.get_num_xcd(device), 1)
            self.assertEqual(helion.runtime.get_num_sm(device), 256)
            self.assertEqual(len(queries), 3)

    def test_cluster_capacity_of_the_current_device(self) -> None:
        """A device without an index is the current one, for the capacity's
        cache too; clusters past the portable 8 have no capacity."""
        with (
            patch.object(
                triton_launcher,
                "_cluster_capacity",
                side_effect=lambda index, size: 10 * (index + 1) * size,
            ),
            patch("torch.cuda.current_device", return_value=1),
        ):
            for device, expected in (
                (torch.device("cuda"), 80),
                (torch.device("cuda", 0), 40),
            ):
                self.assertEqual(
                    triton_launcher.get_cluster_capacity(device, 4), expected
                )
            with self.assertRaises(ValueError):
                triton_launcher.get_cluster_capacity(torch.device("cuda", 0), 16)


class TestTritonLauncher(unittest.TestCase):
    def test_residency_check_uses_exact_compiled_specialization(self) -> None:
        # The launcher restores the packed metadata (a padded cohort's) after
        # the launch.
        compiled_kernel = SimpleNamespace(
            _init_handles=lambda: None, packed_metadata=(2, 1, 0)
        )
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        class FakeJITFunction:
            def run(self, *args: object, **kwargs: object) -> object:
                calls.append((args, kwargs))
                if kwargs["warmup"]:
                    return compiled_kernel
                return "launched"

        argument = object()
        with (
            patch(
                "helion.runtime.triton.launcher._validate_resident_program_capacity"
            ) as validate,
            patch("helion.runtime.triton.launcher._fit_tensor_memory") as fit,
        ):
            result = triton_default_launcher(
                FakeJITFunction(),
                (8,),
                argument,
                num_warps=2,
                num_stages=3,
                _minimum_resident_programs=7,
                ptx_options="--opt",
            )

        self.assertEqual(result, "launched")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], (argument,))
        self.assertEqual(
            calls[0][1],
            {
                "grid": (8,),
                "warmup": True,
                "num_warps": 2,
                "num_stages": 3,
                "launch_cooperative_grid": False,
                "ptx_options": "--opt",
            },
        )
        self.assertEqual(calls[1][0], (argument,))
        self.assertEqual(calls[1][1], {**calls[0][1], "warmup": False})
        # The check reads the warp count off the compiled kernel (a
        # warp-specialized kernel's includes its partitions').
        validate.assert_called_once_with(
            compiled_kernel, (argument,), required_programs=7, cluster_size=1
        )
        fit.assert_called_once_with(compiled_kernel)

    def test_launch_pads_shared_memory_for_tensor_memory(self) -> None:
        """A launch whose CTAs wait on each other (a cohort's, a cluster's)
        takes the least dynamic shared memory that lets an SM hold no more of
        its CTAs than their 512 tensor memory columns hold (one past them
        blocks in its allocation, so peers waiting on its work wait forever),
        whatever SMs the block scheduler picks.  It is found on an empty
        kernel's occupancy: the kernel's own, as CUDA reports a tcgen05
        kernel's, says one CTA an SM.  A cohort's capacity counts the padded
        CTAs, in whole clusters a GPC."""
        success = object()
        gpcs = (6, 6)
        per_sm, optin, static = 228 * 1024, 227 * 1024, 2048

        def fit_by_shared(total: int) -> int:
            # The SM reserves per_sm - optin a CTA.
            return per_sm // (total + per_sm - optin)

        def blocks(function: object, threads: int, shared: int) -> int:
            if function == "probe":
                # No static shared memory, few registers.
                return min(32, fit_by_shared(shared))
            # The kernel: 3 CTAs an SM by registers, fewer by shared memory.
            return min(3, fit_by_shared(static + shared))

        def clusters(function: object, config: SimpleNamespace) -> tuple:
            # Clusters stay in their GPC.
            ctas = blocks(function, 128, config.sharedMemBytes)
            return success, sum(ctas * sms // config.gridDimX for sms in gpcs)

        opted_in: list[object] = []
        driver = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=success),
            CUfunction=lambda handle: handle,
            CUfunction_attribute=SimpleNamespace(
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=0,
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES=1,
            ),
            CUlaunchConfig=SimpleNamespace,
            CUlaunchAttribute=lambda: SimpleNamespace(
                value=SimpleNamespace(clusterDim=SimpleNamespace())
            ),
            CUlaunchAttributeID=SimpleNamespace(
                CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION=0
            ),
            cuModuleLoadData=lambda ptx: (success, "module"),
            cuModuleGetFunction=lambda module, name: (success, "probe"),
            cuModuleUnload=lambda module: (success,),
            cuFuncGetAttribute=lambda attribute, function: (success, static),
            cuFuncSetAttribute=lambda function, attribute, value: (
                opted_in.append((function, value)) or (success,)
            ),
            cuOccupancyMaxActiveBlocksPerMultiprocessor=lambda function, threads, shared: (
                success,
                blocks(function, threads, shared),
            ),
            cuOccupancyMaxActiveClusters=clusters,
        )
        properties = SimpleNamespace(
            multi_processor_count=sum(gpcs),
            shared_memory_per_multiprocessor=per_sm,
            shared_memory_per_block_optin=optin,
            # The HIP branch sizes the CTA in wavefronts; the model's blocks()
            # ignores threads (registers cap it), as NVIDIA's does here.
            warp_size=32,
        )
        argument = MagicMock(spec=torch.Tensor)
        argument.device = torch.device("cuda", 0)
        arguments = [(argument,)]

        def launch(columns: int, cluster_size: int) -> tuple[int, int, int]:
            """The CTAs an SM holds by shared memory and runs of the launch,
            and its cohort's capacity."""
            # Packed as fbtriton packs it: a preferred cluster shape follows,
            # which the padding passes through.
            compiled = SimpleNamespace(
                run=None,
                function=1,
                packed_metadata=(4, cluster_size, 0, 2, 1, 1),
                metadata=SimpleNamespace(
                    tmem_size=columns, target=SimpleNamespace(arch=100)
                ),
            )
            triton_launcher._fit_tensor_memory(compiled)
            shared = compiled.packed_metadata[2]
            self.assertEqual(compiled.packed_metadata[3:], (2, 1, 1))
            held = fit_by_shared(static + shared)
            if shared:
                # The least padding: a byte less holds another CTA; the kernel
                # may take it.
                self.assertEqual(fit_by_shared(static + shared - 1), held + 1)
                self.assertIn((1, shared), opted_in)
            for required in range(1, 40):
                try:
                    triton_launcher._validate_resident_program_capacity(
                        compiled,
                        arguments[0],
                        required_programs=required,
                        cluster_size=cluster_size,
                    )
                except RuntimeError as error:
                    self.assertIn(f"execute only {required - 1}.", str(error))
                    return min(held, 32), blocks(1, 128, shared), required - 1
            raise AssertionError("no capacity below 40")

        with (
            patch.dict(sys.modules, {"cuda.bindings.driver": driver}),
            patch.object(torch.cuda, "device", lambda _: contextlib.nullcontext()),
            patch.object(torch.cuda, "current_stream", lambda _: None),
            patch.object(torch.cuda, "current_device", lambda: 0),
            patch.object(torch.cuda, "get_device_properties", lambda _: properties),
            # On HIP the same occupancy model answers through the HIP query
            # (unused elsewhere; the branch that calls it is HIP-only).
            patch.object(
                triton_launcher,
                "_hip_occupancy_blocks",
                lambda function, threads, shared: blocks(function, threads, shared),
            ),
        ):
            for columns, cluster_size, expected in (
                (0, 1, (32, 3, 36)),
                # 3 CTAs an SM by registers, but the block scheduler is told by
                # shared memory alone: padded to 4.
                (128, 1, (4, 3, 36)),
                (256, 1, (2, 2, 24)),
                (512, 1, (1, 1, 12)),
                (0, 4, (32, 3, 32)),
                (256, 4, (2, 2, 24)),
                # One CTA an SM: one whole cluster of 4 a GPC of 6, not 12 // 4.
                (512, 4, (1, 1, 8)),
            ):
                with self.subTest(columns=columns, cluster_size=cluster_size):
                    self.assertEqual(launch(columns, cluster_size), expected)
            # Only host tensor descriptors: the current device's capacity.
            arguments[0] = (object(),)
            self.assertEqual(launch(512, 4), (1, 1, 8))
            # No whole cluster of 8 fits a GPC of 6 SMs: a cluster refusal.
            compiled = SimpleNamespace(
                function=1,
                packed_metadata=(4, 8, 0),
                metadata=SimpleNamespace(
                    tmem_size=512, target=SimpleNamespace(arch=100)
                ),
            )
            triton_launcher._fit_tensor_memory(compiled)
            with self.assertRaisesRegex(
                RuntimeError, f"^{triton_launcher.CLUSTER_LAUNCH_REFUSED}"
            ):
                triton_launcher._validate_resident_program_capacity(
                    compiled, (argument,), required_programs=8, cluster_size=8
                )

    def test_launch_holds_the_metadata_lock(self) -> None:
        """A launch in clusters, of a resident cohort or of a cooperative grid
        compiles its specialization, patches the compiled kernel's packed metadata (its
        cluster size, its shared memory padded for tensor memory), launches
        and restores it under its kernel's lock, so a concurrent launch of the
        same kernel never sees or undoes another's patch, nor replaces the
        patched kernel by compiling it again; another kernel's launches do not
        wait."""
        other = SimpleNamespace()

        def cluster_grid(
            kernel: SimpleNamespace, grid: tuple[int, ...], size: int
        ) -> tuple[int, ...]:
            kernel.packed_metadata = (4, size, 0)
            return (grid[0] // size, *grid[1:])

        def fit_tensor_memory(kernel: SimpleNamespace) -> None:
            warps, ctas, _ = kernel.packed_metadata
            kernel.packed_metadata = (warps, ctas, 1024)

        class FakeJITFunction:
            def __init__(self) -> None:
                self.compiled_kernel = SimpleNamespace(
                    _init_handles=lambda: None, packed_metadata=(4, 1, 0)
                )
                self.held: list[tuple[bool, bool, object]] = []

            def run(self, *args: object, **kwargs: object) -> object:
                locks = (
                    triton_launcher._patched_launch_lock(self).locked(),
                    triton_launcher._patched_launch_lock(other).locked(),
                )
                if kwargs.get("warmup"):
                    # Compiled under the lock: no other launch's compile can
                    # replace the kernel this launch patches.
                    self.held.append((*locks, "compile"))
                    return self.compiled_kernel
                self.held.append((*locks, self.compiled_kernel.packed_metadata))
                return "launched"

        for options, launched, required in (
            ({"_cluster_size": 2}, (4, 2, 1024), 2),
            ({"_minimum_resident_programs": 8}, (4, 1, 1024), 8),
            ({"launch_cooperative_grid": True}, (4, 1, 1024), None),
        ):
            kernel = FakeJITFunction()
            with (
                self.subTest(options=options),
                patch.object(triton_launcher, "_cluster_grid", cluster_grid),
                patch.object(triton_launcher, "_fit_tensor_memory", fit_tensor_memory),
                patch.object(
                    triton_launcher, "_validate_resident_program_capacity"
                ) as validate,
                patch.object(triton_launcher, "_has_tensor_memory", lambda: True),
            ):
                result = triton_default_launcher(
                    kernel, (8,), object(), num_warps=4, num_stages=1, **options
                )
                self.assertEqual(result, "launched")
                self.assertEqual(
                    kernel.held, [(True, False, "compile"), (True, False, launched)]
                )
                self.assertEqual(kernel.compiled_kernel.packed_metadata, (4, 1, 0))
                # A cohort, or one whole cluster, must be resident.
                self.assertEqual(
                    [call.kwargs["required_programs"] for call in validate.mock_calls],
                    [] if required is None else [required],
                )
                self.assertFalse(triton_launcher._patched_launch_lock(kernel).locked())
        # Without tensor memory a cooperative grid patches nothing: one plain
        # launch, no lock.
        kernel = FakeJITFunction()
        with patch.object(triton_launcher, "_has_tensor_memory", lambda: False):
            triton_default_launcher(
                kernel,
                (8,),
                object(),
                num_warps=4,
                num_stages=1,
                launch_cooperative_grid=True,
            )
        self.assertEqual(kernel.held, [(False, False, (4, 1, 0))])
        # Nor where codegen found the kernel takes none, on any device.
        kernel = FakeJITFunction()
        with patch.object(
            triton_launcher, "_has_tensor_memory", side_effect=AssertionError
        ):
            triton_default_launcher(
                kernel,
                (8,),
                object(),
                num_warps=4,
                num_stages=1,
                launch_cooperative_grid=True,
                _tensor_memory=False,
            )
        self.assertEqual(kernel.held, [(False, False, (4, 1, 0))])

    def test_patched_launch_of_an_unloadable_kernel_raises_its_error(self) -> None:
        """A patched launch loads the compiled kernel before its driver
        queries, so a kernel that cannot load raises its own error (Triton
        keeps such a kernel cached), and a missing cuda-bindings says so."""
        error = RuntimeError("out of resource: shared memory")
        compiled_kernel = SimpleNamespace(
            _init_handles=MagicMock(side_effect=error), packed_metadata=(4, 1, 0)
        )
        kernel = MagicMock()
        kernel.run.return_value = compiled_kernel
        with self.assertRaisesRegex(RuntimeError, "out of resource"):
            triton_default_launcher(
                kernel,
                (8,),
                object(),
                num_warps=4,
                num_stages=1,
                _minimum_resident_programs=8,
            )
        with (
            patch.dict(sys.modules, {"cuda.bindings.driver": None}),
            self.assertRaisesRegex(RuntimeError, "cuda-bindings"),
        ):
            triton_launcher._cuda_driver()

    def test_tensor_memory_targets_and_budget(self) -> None:
        """Tensor memory on tcgen05 targets only (not sm_120), and Triton's
        column budget: 512 columns, 576 on sm_107."""
        for major, expected in ((9, False), (10, True), (11, True), (12, False)):
            triton_launcher._device_has_tensor_memory.cache_clear()
            with (
                self.subTest(major=major),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=(major, 0)
                ),
            ):
                self.assertEqual(triton_launcher._device_has_tensor_memory(0), expected)
        triton_launcher._device_has_tensor_memory.cache_clear()
        for columns, arch, expected in (
            (0, 100, None),
            (64, 100, 8),
            (512, 100, 1),
            (64, 107, 9),
            (512, 107, 1),
        ):
            metadata = SimpleNamespace(
                tmem_size=columns, target=SimpleNamespace(arch=arch)
            )
            with self.subTest(columns=columns, arch=arch):
                self.assertEqual(
                    triton_launcher._tensor_memory_ctas(metadata), expected
                )

    def test_shared_memory_opt_in_only_rises(self) -> None:
        """The dynamic shared memory limit is one attribute a function: a
        launch asking for less than an earlier one's (a cluster launch's
        unpadded size after a padded launch's) keeps the larger limit."""
        success = object()
        opted_in: list[int] = []
        driver = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=success),
            CUfunction=lambda handle: handle,
            CUfunction_attribute=SimpleNamespace(
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=0
            ),
            cuFuncSetAttribute=lambda function, attribute, value: (
                opted_in.append(value) or (success,)
            ),
        )
        compiled = SimpleNamespace(function=1)
        with patch.dict(sys.modules, {"cuda.bindings.driver": driver}):
            for shared in (74753, 1024, 74753, 80000):
                self.assertIsNone(triton_launcher._opt_in_shared(compiled, shared))
        self.assertEqual(opted_in, [74753, 80000])

    def test_cluster_launch_refusals_carry_the_prefix(self) -> None:
        """Every refusal of a launch in clusters starts with
        CLUSTER_LAUNCH_REFUSED, which the default launcher raises as
        InvalidConfig: clusters past the portable 8, a grid that does not
        divide into clusters, a kernel compiled for several CTAs (its program
        id is the cluster's), with scratch memory Triton would size by the
        grid of clusters, or whose dynamic shared memory does not fit beside
        the static slab."""
        success = object()
        driver = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=success),
            CUfunction=lambda handle: handle,
            CUfunction_attribute=SimpleNamespace(
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=0
            ),
            cuFuncSetAttribute=lambda *args: ("CUDA_ERROR_INVALID_VALUE",),
        )
        plain = {"global_scratch_size": 0, "profile_scratch_size": 0}
        for grid, packed, metadata, size in (
            ((32,), (4, 1, 0), plain, 16),
            ((7,), (4, 1, 0), plain, 2),
            ((8,), (4, 4, 0), plain, 2),
            ((8,), (4, 2, 0), plain, 2),
            ((8,), (4, 1, 0), {**plain, "global_scratch_size": 64}, 2),
            ((8,), (4, 1, 0), {**plain, "profile_scratch_size": 64}, 2),
            ((8,), (4, 1, 200 * 1024), plain, 2),
        ):
            kernel = SimpleNamespace(
                packed_metadata=packed,
                metadata=SimpleNamespace(**metadata),
                run=None,
                function=1,
            )
            with (
                self.subTest(grid=grid, packed=packed, metadata=metadata),
                patch.dict(sys.modules, {"cuda.bindings.driver": driver}),
                self.assertRaisesRegex(
                    RuntimeError, f"^{triton_launcher.CLUSTER_LAUNCH_REFUSED}"
                ),
            ):
                triton_launcher._cluster_grid(kernel, grid, size)

    def test_hip_refuses_a_grid_of_more_threads_than_it_counts(self) -> None:
        """On ROCm a launch whose programs along x hold 2**32 threads or more
        raises HIP_DISPATCH_REFUSED before it reaches Triton: ROCm 7.0 would
        run the count modulo 2**32 and report success.  One program fewer
        launches, as do an empty grid (nothing is dispatched), the same grid
        of 32-thread waves and any grid on CUDA.  A program counts its
        num_ctas blocks."""
        launched: list[tuple[int, ...]] = []
        kernel = SimpleNamespace(
            run=lambda *args, grid, **kwargs: launched.append(grid)
        )

        def launch(
            grid: tuple[int, ...], warp_size: int, hip: str | None, **options: int
        ) -> None:
            with (
                patch.object(torch.version, "hip", hip),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(warp_size=warp_size),
                ),
            ):
                triton_default_launcher(
                    kernel, grid, num_warps=4, num_stages=1, **options
                )

        launch((2**24 - 1, 2), 64, "7.0")
        with self.assertRaisesRegex(
            RuntimeError,
            f"^{triton_launcher.HIP_DISPATCH_REFUSED}16777216 programs along x "
            "of 256 threads are 4294967296 threads",
        ) as refused:
            launch((2**24, 2), 64, "7.0")
        # A config's failure: the search skips it, and a baseline backs off.
        self.assertEqual(classify_triton_exception(refused.exception), "debug")
        launch((2**24, 0), 64, "7.0")
        launch((2**24, 2), 32, "7.0")
        launch((2**24, 2), 64, None)
        # Triton launches num_ctas blocks for each program.
        launch((2**23, 2), 64, "7.0")
        with self.assertRaisesRegex(
            RuntimeError,
            f"^{triton_launcher.HIP_DISPATCH_REFUSED}8388608 programs along x "
            "of 512 threads are 4294967296 threads",
        ):
            launch((2**23, 2), 64, "7.0", num_ctas=2)
        self.assertEqual(
            launched,
            [(2**24 - 1, 2), (2**24, 0), (2**24, 2), (2**24, 2), (2**23, 2)],
        )

    def test_cross_loop_occupancy_failure_is_an_invalid_config(self) -> None:
        for message in (
            (
                "Cross-loop scheduling requires 16 concurrently resident "
                "programs, but this kernel/device can residently execute only 12."
            ),
            (
                f"{triton_launcher.CLUSTER_LAUNCH_REFUSED}a grid of (7,) does not "
                "divide into clusters of 2"
            ),
            (
                f"{triton_launcher.TENSOR_MEMORY_REFUSED}232448 bytes of dynamic "
                "shared memory still put more than 1 CTAs on an SM"
            ),
            (
                f"{triton_launcher.HIP_DISPATCH_REFUSED}16777216 programs along x "
                "of 256 threads are 4294967296 threads"
            ),
        ):
            with (
                self.subTest(message=message),
                patch(
                    "helion.runtime._triton_default_launcher",
                    side_effect=RuntimeError(message),
                ),
                self.assertRaises(helion.exc.InvalidConfig),
            ):
                helion.runtime.default_launcher(
                    object(),
                    (16,),
                    num_warps=1,
                    num_stages=1,
                )

    @unittest.skipIf(triton_launcher.triton is None, "requires Triton")
    def test_scratch_allocator_queries_each_active_driver_once(self) -> None:
        queried: list[object] = []

        class FakeDriver:
            def __init__(self, *device: str | int) -> None:
                self.device = torch.device(*device)

            def get_active_torch_device(self) -> torch.device:
                queried.append(self)
                return self.device

        cpu, meta, rocm = FakeDriver("cpu"), FakeDriver("meta"), FakeDriver("cuda", 1)
        drivers = SimpleNamespace(active=cpu)
        fake_triton = SimpleNamespace(runtime=SimpleNamespace(driver=drivers))
        buffers = []
        with (
            patch("helion.runtime.triton.launcher.triton", fake_triton),
            patch("helion.runtime.triton.launcher._alloc_device", None),
        ):
            for active in (cpu, cpu, meta, cpu):
                drivers.active = active
                buffers.append(triton_launcher._alloc_fn(16, 128, None))
            # On the current device, which can be another one by then.
            drivers.active = rocm
            with patch("torch.empty") as empty:
                triton_launcher._alloc_fn(16, 128, None)
            self.assertEqual(empty.call_args.kwargs["device"], torch.device("cuda"))

        self.assertEqual(queried, [cpu, meta, cpu, rocm])
        self.assertEqual(
            [buffer.device.type for buffer in buffers], ["cpu", "cpu", "meta", "cpu"]
        )
        self.assertEqual((buffers[0].numel(), buffers[0].dtype), (16, torch.int8))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("where", ["thread", "task", "lowering", "export"])
def test_each_context_that_launches_has_an_allocator(where: str) -> None:
    """Triton keeps the allocator for a kernel's scratch memory in a context variable.
    Another thread or asyncio task can have none, and a kernel with tensor descriptors
    raised there, once another one had loaded its module: "no allocator was set"."""
    pytest.importorskip("triton")
    from triton.runtime._allocation import NullAllocator
    from triton.runtime._allocation import _allocator
    from triton.runtime._allocation import set_allocator

    def launched_with(
        launch: Callable[..., object] = triton_default_launcher,
    ) -> object:
        kernel = MagicMock()
        kernel.run.side_effect = lambda *_, **__: _allocator.get()
        return launch(kernel, (1,), num_warps=4, num_stages=1)

    def of_the_application(size: int, alignment: int, stream: int | None) -> object:
        raise NotImplementedError

    def own_allocator() -> object:
        set_allocator(of_the_application)
        return launched_with()

    async def task() -> object:
        return launched_with()

    # (A thread can start with a copy of the context around it: Python 3.14t.)
    empty = contextvars.Context()
    assert isinstance(empty.run(_allocator.get), NullAllocator)
    if where == "thread":
        for launch, expected in (
            (launched_with, triton_launcher._alloc_fn),
            (own_allocator, of_the_application),
        ):
            with ThreadPoolExecutor(1) as pool:
                found = contextvars.Context().run(pool.submit, launch).result()
            assert found is expected
    elif where == "task":
        assert empty.run(asyncio.run, task()) is triton_launcher._alloc_fn
    elif where == "lowering":
        # (Helion's tuner launches candidates where torch.compile lowers a graph.  This
        # flag is set there, in newer versions of PyTorch.)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            assert empty.run(launched_with) is triton_launcher._alloc_fn
    else:
        # (An exported kernel holds the launcher, and no other code of Helion.)
        source = dependency_free_runtime_source(
            TritonBackend().dependency_free_launcher_info,
            ast.Module(body=[], type_ignores=[]),
        )
        runtime: dict[str, Any] = {}
        exec(f"from __future__ import annotations\nimport types\n{source}", runtime)
        found = empty.run(launched_with, runtime["_default_launcher"])
        assert not isinstance(found, NullAllocator)


class TestInlinedRuntime(unittest.TestCase):
    def test_the_inlined_runtime_binds_every_builtin_it_reads(self) -> None:
        """A dependency-free export defines its kernel after the inlined
        runtime and host helpers, under the kernel's own name, which may be a
        builtin's (``enumerate``, ``type``) and then hides that builtin from
        the module's globals: their factories bind every builtin their code
        reads, so none of that code reads a builtin from the globals."""
        public = {name for name in dir(builtins) if not name.startswith("_")}
        empty = ast.Module(body=[], type_ignores=[])
        triton_backend = TritonBackend()
        inlined = {
            name: dependency_free_runtime_source(
                backend.dependency_free_launcher_info, empty
            )
            for name, backend in (
                ("TritonBackend", triton_backend),
                ("PallasBackend", PallasBackend()),
            )
        }
        # The host helpers that a Triton export inlines beside it.
        inlined["tensor maps"] = triton_backend.embedded_helper_source(
            "helion_tensor_maps.prefetch_map(x, [16])"
        )
        exported: dict[str, str] = {}
        for name, inlined_source in inlined.items():
            # As the export has it, whose annotations are not evaluated.
            exported[name] = source = (
                f"from __future__ import annotations\n{inlined_source}"
            )
            read: set[str] = set()
            codes = [compile(source, "<inlined runtime>", "exec")]
            while codes:
                code = codes.pop()
                codes.extend(
                    const
                    for const in code.co_consts
                    if isinstance(const, types.CodeType)
                )
                read.update(
                    instruction.argval
                    for instruction in dis.get_instructions(code)
                    if instruction.opname
                    in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS")
                )
            with self.subTest(inlined=name):
                self.assertEqual(read & public, set())

        namespace: dict[str, object] = {"types": types}
        exec(compile(exported["TritonBackend"], "<inlined runtime>", "exec"), namespace)

        def taken(*args: object, **kwargs: object) -> None:
            raise AssertionError("the inlined runtime named a builtin")

        # Every builtin's name is the kernel's.
        namespace.update(dict.fromkeys(public, taken))
        runtime = cast("types.SimpleNamespace", namespace["helion"]).runtime
        for device in (3, torch.device("cuda", 3)):
            self.assertEqual(
                runtime.get_num_xcd(device), triton_launcher.get_num_xcd(device)
            )


@pytest.mark.cuda
@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestPersistentTritonState(unittest.TestCase):
    def test_is_retained_and_namespaced_by_launch_configuration(self) -> None:
        kernel = SimpleNamespace()
        like = torch.empty(1, device=DEVICE)
        namespace = ((1,), 1, 2, None, False, (), ((8, torch.uint32),))
        state = _get_persistent_state(kernel, like, namespace, 0, 8, torch.uint32)
        state.fill_(7)

        retained = _get_persistent_state(kernel, like, namespace, 0, 8, torch.uint32)
        independent = _get_persistent_state(
            kernel,
            like,
            (*namespace[:-1], ((16, torch.uint32),)),
            0,
            16,
            torch.uint32,
        )

        self.assertEqual(retained.data_ptr(), state.data_ptr())
        self.assertEqual(retained[0].item(), 7)
        self.assertNotEqual(independent.data_ptr(), state.data_ptr())
        self.assertEqual(torch.count_nonzero(independent).item(), 0)

    @skipIfRocm("the per-thread default stream is CUDA's")
    def test_the_per_thread_stream_keeps_a_state_per_thread(self) -> None:
        """Two host threads on CUDA's per-thread default stream (handle 2)
        are two queues: each keeps a state and a remote-copy scratch of its
        own, where two threads on one ordinary stream share them.  A thread
        that starts after another has ended is a queue as well, and is not
        handed what the ended thread kept."""
        kernel = SimpleNamespace()
        like = torch.empty(1, device=DEVICE)
        namespace = ((1,), 1, 2, None, False, (), ((8, torch.uint32),))

        def take(stream: torch.cuda.Stream) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.cuda.stream(stream):
                return (
                    _get_persistent_state(kernel, like, namespace, 0, 8, torch.uint32),
                    _get_remote_copy_scratch(kernel, like, 0, 8),
                )

        per_thread = torch.cuda.ExternalStream(2, device=like.device)
        shared = torch.cuda.Stream(device=like.device)
        # One worker thread, alive beside this one for the whole test.
        with ThreadPoolExecutor(max_workers=1) as worker:
            mine = take(per_thread)
            theirs = worker.submit(take, per_thread).result()
            mine_again = take(per_thread)
            theirs_again = worker.submit(take, per_thread).result()
            on_shared = take(shared)
            their_shared = worker.submit(take, shared).result()
        # The worker has ended: the next thread often gets its identifier.
        with ThreadPoolExecutor(max_workers=1) as successor:
            later = successor.submit(take, per_thread).result()
        # The constructors queued fills on each thread's stream: the device
        # is done with them before the tensors are released.
        torch.cuda.synchronize(like.device)
        for index in range(2):
            self.assertIsNot(mine[index], theirs[index])
            self.assertIs(mine_again[index], mine[index])
            self.assertIs(theirs_again[index], theirs[index])
            self.assertIs(their_shared[index], on_shared[index])
            self.assertIsNot(on_shared[index], mine[index])
            self.assertIsNot(later[index], theirs[index])
            self.assertIsNot(later[index], mine[index])


class TestStreamQueue(unittest.TestCase):
    def test_the_per_thread_stream_is_a_queue_per_thread(self) -> None:
        """Launcher state kept per stream is keyed by the stream's raw
        handle; CUDA's per-thread default stream (handle 2) is a queue of
        its own in every host thread, so its key is of the thread too."""
        self.assertIsNone(stream_queue(None))
        for handle in (0, 1, 3, 0x7F12_3456_7890):
            self.assertEqual(stream_queue(handle), handle)
        # One worker thread, alive beside this one for the whole test.
        with ThreadPoolExecutor(max_workers=1) as worker:
            mine = stream_queue(2)
            theirs = worker.submit(stream_queue, 2).result()
            self.assertNotEqual(mine, theirs)
            self.assertEqual(stream_queue(2), mine)
            self.assertEqual(worker.submit(stream_queue, 2).result(), theirs)
            self.assertEqual(worker.submit(stream_queue, 7).result(), 7)
        # Keys of dictionaries, apart from every raw handle.
        self.assertEqual(len({mine, theirs, 2}), 3)

    def test_a_thread_started_after_another_ended_is_another_queue(self) -> None:
        """The device may still work through what an ended thread queued on
        its per-thread stream, so the thread that starts next is not handed
        the ended thread's state: its key is its own, where the
        interpreter's thread identifier is one that the next thread can get
        (on Linux it often does)."""
        queues: list[object] = []
        identifiers: list[int] = []

        def record() -> None:
            identifiers.append(threading.get_ident())
            queues.append(stream_queue(2))

        for _ in range(8):
            thread = threading.Thread(target=record)
            thread.start()
            thread.join()
        self.assertEqual(len(identifiers), 8)
        # ``queues`` keeps every key alive, so none can be made again.
        self.assertEqual(len(set(queues)), 8)
        self.assertNotIn(stream_queue(2), queues)

    def test_the_inlined_launcher_names_no_builtin_for_a_queue(self) -> None:
        """Exported code inlines the launcher into a module that defines its
        kernel after it, under the kernel's own name, which may be a
        builtin's: a queue's key is made without naming a builtin, in a
        thread's first call as well."""
        inlined = ast.Module(
            body=private_module_statements(
                read_launcher_source(triton_launcher.__name__),
                "_make_runtime",
                ["stream_queue"],
            ),
            type_ignores=[],
        )
        namespace: dict[str, object] = {"types": types}
        exec(compile(inlined, "<inlined launcher>", "exec"), namespace)
        inlined_queue = cast("types.SimpleNamespace", namespace["_make_runtime"]())

        def taken(*args: object, **kwargs: object) -> None:
            raise AssertionError("the inlined launcher named a builtin")

        # Every builtin's name is the kernel's.
        namespace.update(
            {name: taken for name in dir(builtins) if not name.startswith("_")}
        )
        with ThreadPoolExecutor(max_workers=1) as worker:
            mine = inlined_queue.stream_queue(2)
            theirs = worker.submit(inlined_queue.stream_queue, 2).result()
        self.assertEqual(inlined_queue.stream_queue(2), mine)
        self.assertNotEqual(mine, theirs)
        self.assertEqual(inlined_queue.stream_queue(7), 7)


def _skip_unless_jit_functions(test: unittest.TestCase) -> None:
    """Skip ``test`` where the module's ``triton.jit`` functions are not
    ``JITFunction`` (``TRITON_INTERPRET=1`` interprets them)."""
    from triton.runtime.jit import JITFunction

    if not isinstance(_add_into, JITFunction):
        test.skipTest("TRITON_INTERPRET=1 interprets every triton.jit function")


def _key_function(
    key_functions: dict[tuple[type, ...], Any],
    fn: object,
    args: tuple[object, ...],
    hip: bool,
) -> tuple[tuple[type, ...], Any]:
    """The argument types of ``args`` and the key function made for them (one
    for each, as a function's launches make one and feed it every launch)."""
    kinds = tuple(type(arg) for arg in args)
    arg_key = key_functions.get(kinds)
    if arg_key is None:
        arg_key = key_functions[kinds] = triton_launcher._arg_key_function(
            fn, args, hip
        )
        assert arg_key is not None
    return kinds, arg_key


@unittest.skipIf(triton_launcher.triton is None, "requires Triton")
class TestCachedLaunchKey(unittest.TestCase):
    def setUp(self) -> None:
        _skip_unless_jit_functions(self)

    def test_the_key_gives_what_run_specializes_on(self) -> None:
        """Arguments that give one launch key are specialized alike by
        Triton's own binder, on ROCm with buffer operations on and off and on
        CUDA, and the check that a key gives run's specialization holds for
        each of them: a tensor's dtype, alignment and storage within 2 GB, an
        integer's 1, divisibility and width, a constexpr's value and type."""
        from triton import knobs
        from triton.backends.compiler import GPUTarget
        from triton.runtime.jit import create_function_from_signature

        # A Triton build may ship the backends of its own platforms only.
        backends: list[tuple[Any, bool]] = []
        with contextlib.suppress(ImportError):
            from triton.backends.amd.compiler import HIPBackend

            target = GPUTarget("hip", "gfx950", 64)
            backends += [(HIPBackend(target), True), (HIPBackend(target), False)]
        with contextlib.suppress(ImportError):
            from triton.backends.nvidia.compiler import CUDABackend

            backends.append((CUDABackend(GPUTarget("cuda", 90, 32)), False))
        if not backends:
            self.skipTest("this Triton has neither the HIP nor the CUDA backend")

        base = torch.randn(64)
        # Meta storage: past 2 GB without allocating it.
        big = torch.empty(2**31 + 64, dtype=torch.uint8, device=torch.device("meta"))
        tensors = (base, base[1:], base[4:], base.half(), big[:64].view(torch.float32))
        ints = (1, 0, 16, 17, -16, 2**31 - 1, 2**31, 2**31 + 16, 2**63)
        constexprs = (1, 2, True, None, "s")
        fn = _specialized
        for backend, buffer_ops in backends:
            hip = backend.target.backend == "hip"
            binder = create_function_from_signature(fn.signature, fn.params, backend)
            specializations: dict[object, object] = {}
            key_functions: dict[tuple[type, ...], Any] = {}
            with self.subTest(hip=hip, buffer_ops=buffer_ops), knobs.amd.scope():
                knobs.amd.use_buffer_ops = buffer_ops
                for args in itertools.product(
                    tensors, ints, (1.0, 2.5), (True, False), (None,), constexprs
                ):
                    _bound, specialization, _options = binder(*args)
                    self.assertTrue(
                        triton_launcher._specialized_as_keyed(
                            fn, args, specialization, buffer_ops
                        ),
                        (args, specialization),
                    )
                    kinds, arg_key = _key_function(key_functions, fn, args, hip)
                    key = (kinds, arg_key(args))
                    expected = specializations.setdefault(key, specialization)
                    self.assertEqual(specialization, expected, args)
                # Tensors (3 apart, 4 on ROCm with buffer operations), integers
                # (5) and constexprs (5) key apart.
                self.assertGreaterEqual(len(specializations), 3 * 5 * 5)

    def test_unspecialized_parameters_key_as_run_specializes_them(self) -> None:
        """A parameter that Triton does not specialize, or not on its
        alignment (as Helion marks dynamic sizes), is keyed on what run
        specializes it on alone: one key is one specialization of Triton's
        binder, and back."""
        from triton import knobs
        from triton.backends.compiler import GPUTarget
        from triton.runtime.jit import create_function_from_signature

        backends: list[tuple[Any, bool]] = []
        with contextlib.suppress(ImportError):
            from triton.backends.amd.compiler import HIPBackend

            # With buffer operations off, run does not specialize on the 2 GB
            # bound that a key on ROCm reads.
            backends.append((HIPBackend(GPUTarget("hip", "gfx950", 64)), True))
        with contextlib.suppress(ImportError):
            from triton.backends.nvidia.compiler import CUDABackend

            backends.append((CUDABackend(GPUTarget("cuda", 90, 32)), False))
        if not backends:
            self.skipTest("this Triton has neither the HIP nor the CUDA backend")
        base = torch.randn(64)
        big = torch.empty(2**31 + 64, dtype=torch.uint8, device=torch.device("meta"))
        tensors = (base, base[1:], base.half(), big[:64].view(torch.float32))
        ints = (1, 0, 16, 17, 2**31, 2**63)
        fn = _unspecialized
        for backend, buffer_ops in backends:
            hip = backend.target.backend == "hip"
            binder = create_function_from_signature(fn.signature, fn.params, backend)
            by_key: dict[object, object] = {}
            key_functions: dict[tuple[type, ...], Any] = {}
            with self.subTest(hip=hip), knobs.amd.scope():
                knobs.amd.use_buffer_ops = buffer_ops
                for args in itertools.product(tensors, tensors, ints, ints):
                    _bound, specialization, _options = binder(*args)
                    self.assertTrue(
                        triton_launcher._specialized_as_keyed(
                            fn, args, specialization, buffer_ops
                        ),
                        (args, specialization),
                    )
                    kinds, arg_key = _key_function(key_functions, fn, args, hip)
                    key = (kinds, arg_key(args))
                    self.assertEqual(
                        by_key.setdefault(key, specialization), specialization, args
                    )
                specializations = {repr(spec) for spec in by_key.values()}
                self.assertEqual(len(by_key), len(specializations))
                # x: dtype and 2 GB (on ROCm) apart, y: dtype apart, n: width
                # apart, m: 1 and width apart.
                self.assertEqual(len(by_key), (3 if hip else 2) * 2 * 3 * 4)

    def test_direct_launch_only_of_a_kernel_without_scratch(self) -> None:
        """A cached launch calls past ROCm's launcher only for a kernel that
        takes no global or profile scratch, which the launcher would
        allocate; another launcher class is always called."""

        class Launcher:
            def __init__(self, global_scratch: int, profile_scratch: int) -> None:
                self.global_scratch_size = global_scratch
                self.profile_scratch_size = profile_scratch
                self.launch = object()
                self.launch_cooperative_grid = False
                self.warp_size = 64
                self.arg_annotations = ()
                self.kernel_signature = b""

        runtime = cast(
            "triton_launcher._LaunchRuntime", SimpleNamespace(hip_launcher=Launcher)
        )
        plain = Launcher(0, 0)
        self.assertEqual(
            triton_launcher._direct_launch(runtime, SimpleNamespace(run=plain)),
            (plain.launch, False, 64, (), b""),
        )
        for launcher in (Launcher(256, 0), Launcher(0, 128)):
            self.assertIsNone(
                triton_launcher._direct_launch(runtime, SimpleNamespace(run=launcher))
            )
        other = cast(
            "triton_launcher._LaunchRuntime", SimpleNamespace(hip_launcher=None)
        )
        self.assertIsNone(
            triton_launcher._direct_launch(other, SimpleNamespace(run=plain))
        )

    def test_unkeyed_arguments_and_mismatches(self) -> None:
        """A constexpr that is not a scalar, an argument of a kind no key
        reads or a count other than the parameters' leaves the function to
        run, as does a specialization that the key does not give; the key of
        an argument of another type than the first launch's is None."""
        fn = _specialized
        x = torch.randn(4)
        args = (x, 3, 1.0, True, None, 2)
        arg_key = triton_launcher._arg_key_function(fn, args, True)
        assert arg_key is not None
        self.assertIsNone(arg_key((x, 3.0, 1.0, True, None, 2)))
        self.assertIsNone(arg_key((x, 3, 1.0, True, None, 2.0)))
        self.assertIsNotNone(arg_key((x[1:], 4, 2.0, False, None, 3)))
        for unkeyed in (
            (x, 3, 1.0, True, None, (1, 2)),
            (x, 3, 1.0, True, object(), 2),
            (x, 3, 1.0, True, None),
        ):
            self.assertIsNone(triton_launcher._arg_key_function(fn, unkeyed, True))
        spec = [("*fp32", "DS"), ("i32", ""), ("fp32", None), ("u1", None)]
        spec += [("constexpr", None), ("constexpr", 2)]
        aligned = x.data_ptr() % 16 == 0
        self.assertEqual(
            triton_launcher._specialized_as_keyed(fn, args, spec, True), aligned
        )
        for index, other in ((0, ("*fp32", "DSX")), (1, ("i64", "")), (5, ("x", 2))):
            changed = [*spec]
            changed[index] = other
            self.assertFalse(
                triton_launcher._specialized_as_keyed(fn, args, changed, True)
            )


# The Triton builds whose ``JITFunction.run``, and on ROCm whose
# ``HIPLauncher.__call__``, were read against what the cached launches
# reproduce: (distribution, version) -> whether a cached launch on ROCm calls
# past the launcher (``_direct_launch``).  The runs of releases 3.7.0, 3.7.1
# and 3.8.0 (torch 2.13's and 2.14's), of Intel's 3.7.2 and 3.8.0 (XPU), and
# of 3.9.0 and b7ddcf86 (PyTorch nightly's pin, for CUDA and for ROCm) are
# the same but for the fpsan knob that 3.9 reads.  The launcher of 3.7 passes
# no global scratch: its C launch takes other arguments.  Builds not listed
# are not asserted on: a nightly once PyTorch moves its pin, and fbtriton and
# the TileIR fork, whose runs are not the one reproduced.
_CACHED_LAUNCH_BUILDS = {
    ("triton", "3.7.0"): False,
    ("triton", "3.7.1"): False,
    ("triton", "3.8.0"): True,
    ("triton", "3.9.0"): True,
    ("triton", "3.9.0+gitb7ddcf86"): True,
    ("triton-rocm", "3.9.0+gitb7ddcf86"): True,
    ("triton-xpu", "3.7.2"): False,
    ("triton-xpu", "3.8.0"): False,
}


def _triton_build() -> tuple[str, str] | None:
    """The distribution and version of the installed ``triton`` package, or
    None where it is not one distribution's."""
    names = set(importlib.metadata.packages_distributions().get("triton", ()))
    if len(names) != 1:
        return None
    (name,) = names
    return name.lower().replace("_", "-"), importlib.metadata.version(name)


@unittest.skipIf(triton_launcher.triton is None, "requires Triton")
class TestCachedLaunchSupport(unittest.TestCase):
    def setUp(self) -> None:
        _skip_unless_jit_functions(self)

    def test_the_builds_read_keep_their_launches_cached(self) -> None:
        """Each Triton build read against the cached launches
        (``_CACHED_LAUNCH_BUILDS``) passes their support check, and on ROCm
        calls past its launcher where the build's launcher is the one
        reproduced."""
        build = _triton_build()
        if build not in _CACHED_LAUNCH_BUILDS:
            self.skipTest(f"Triton {build} is not one of the builds read")
        runtime = triton_launcher._launch_runtime()
        assert runtime is not None, build
        self.assertEqual(
            runtime.hip_launcher is not None,
            torch.version.hip is not None and _CACHED_LAUNCH_BUILDS[build],
            build,
        )

    def test_a_run_patched_for_a_while_is_answered_for_itself(self) -> None:
        """The support check answers for the ``JITFunction.run`` it inspected:
        a launch under one patched in (a test's CPU interpreter) is not
        cached, and the functions launched once it is put back are."""
        if triton_launcher._launch_runtime() is None:
            self.skipTest("this Triton's launches are not cached")
        x = torch.arange(8, dtype=torch.float32)
        out = torch.empty_like(x)
        with pytest.MonkeyPatch.context() as monkeypatch:
            use_triton_cpu_interpreter(monkeypatch)
            interpreted = triton.jit(_add_into.fn)
            helion.runtime.default_launcher(
                interpreted, (1,), x, x, out, 8, 8, num_warps=1, num_stages=1
            )
            self.assertIsNone(triton_launcher._launch_runtime())
        torch.testing.assert_close(out, x + x)
        self.assertIsNone(triton_launcher._cached_launches(interpreted))
        self.assertIsNotNone(triton_launcher._launch_runtime())
        self.assertIsNotNone(triton_launcher._cached_launches(triton.jit(_add_into.fn)))

    def test_an_older_or_newer_hip_launcher_is_called(self) -> None:
        """A cached launch calls past ROCm's launcher only where its
        ``__call__`` reads the names of the one reproduced: one reading
        fewer (Triton 3.7's, without global scratch) or more is called."""

        def launcher(names: frozenset[str]) -> type:
            body = "".join(f"        self.{name}\n" for name in sorted(names))
            namespace: dict[str, object] = {}
            exec(f"class HIPLauncher:\n    def __call__(self):\n{body}", namespace)
            return cast("type", namespace["HIPLauncher"])

        names = triton_launcher._HIP_LAUNCHER_NAMES
        older = names - {"global_scratch_size", "global_scratch_align", "_allocator"}
        for read, called_past in (
            (names, True),
            (older, False),
            (names | {"new"}, False),
        ):
            hip_launcher = launcher(read)
            with (
                patch.object(torch.version, "hip", "7.0"),
                patch.dict(
                    sys.modules,
                    {
                        "triton.backends.amd.driver": SimpleNamespace(
                            HIPLauncher=hip_launcher
                        )
                    },
                ),
            ):
                self.assertEqual(
                    triton_launcher._hip_launcher() is hip_launcher, called_past, read
                )


@pytest.mark.cuda
@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
@onlyBackends(["triton"])
@skipIfRefEager("ref eager mode launches no Triton kernel")
class TestCachedLaunches(unittest.TestCase):
    def setUp(self) -> None:
        from triton import knobs

        _skip_unless_jit_functions(self)
        # Another test of the process may leave a launch hook installed (a
        # profiler's): these launches see Triton's defaults.
        scope = knobs.runtime.scope()
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)
        chain = getattr(knobs, "HookChain", None)
        knobs.runtime.launch_enter_hook = None if chain is None else chain()
        knobs.runtime.launch_exit_hook = None if chain is None else chain(True)
        knobs.runtime.add_stages_inspection_hook = None
        # A function of the test's own, whose cached launches no other test
        # of the process made.
        self.kernel: Any = triton.jit(_add_into.fn)

    def _launch(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        helion.runtime.default_launcher(
            self.kernel,
            (triton.cdiv(x.numel(), 64),),
            x,
            y,
            out,
            x.numel(),
            64,
            num_warps=4,
            num_stages=1,
        )
        return out

    def _launches(self, kernel: object = None) -> triton_launcher._CachedLaunches:
        """The cached launches of ``kernel`` (the test's own by default),
        which a Triton whose run they reproduce keeps."""
        if triton_launcher._launch_runtime() is None:
            self.skipTest("this Triton's launches are not cached")
        launches = triton_launcher._cached_launches(
            self.kernel if kernel is None else kernel
        )
        assert launches is not None
        self.assertIsNot(launches._arg_key, False)
        return launches

    def test_a_launch_of_a_seen_key_has_an_allocator(self) -> None:
        """Also where it launches the kernel without run, in an empty context."""
        from triton.runtime._allocation import _allocator

        x = torch.arange(128.0, device=DEVICE)
        self._launch(x, x)
        self._launches()
        empty = contextvars.Context()
        with patch.object(
            type(self.kernel), "run", side_effect=AssertionError("a seen key ran")
        ):
            out = empty.run(self._launch, x, x)
        torch.testing.assert_close(out, x + x)
        self.assertIs(empty.run(_allocator.get), triton_launcher._alloc_fn)

    def test_a_seen_key_launches_without_run(self) -> None:
        """A launch of a key seen before launches its kernel without run; a
        misaligned tensor and an integer argument of 1 go through run to
        kernels of their own, and every result is right."""
        base = torch.randn(4096, device=DEVICE)
        other = torch.randn(4096, device=DEVICE)
        cases = ((base, other), (base[1:], other[1:]), (base[:1], other[:1]))
        for x, y in cases:
            torch.testing.assert_close(self._launch(x, y), x + y)
        launches = self._launches()
        jit_function = type(self.kernel)
        with patch.object(
            jit_function, "run", side_effect=AssertionError("a seen key ran")
        ):
            for _ in range(2):
                for x, y in cases:
                    torch.testing.assert_close(self._launch(x, y), x + y)
        entries = next(iter(launches._devices.values()))[1].values()
        # Aligned, misaligned, and n == 1 (a constexpr to Triton).
        self.assertEqual(len({id(kernel) for kernel, _direct in entries}), 3)
        # On ROCm a kernel without scratch launches past its launcher, where
        # this Triton's is one that the launches reproduce.
        runtime = triton_launcher._launch_runtime()
        assert runtime is not None
        direct = [direct is not None for _kernel, direct in entries]
        self.assertEqual(direct, [runtime.hip_launcher is not None] * len(direct))

    def test_past_the_kept_keys_a_launch_only_runs(self) -> None:
        """Once a function keeps its most keys on a device, a launch of
        another key goes through run without the work of keeping it (Triton's
        binder called again and its specialization checked), and is right."""
        base = torch.randn(4096, device=DEVICE)
        other = torch.randn(4096, device=DEVICE)
        with patch.object(triton_launcher, "_CACHED_LAUNCH_KEYS", 1):
            torch.testing.assert_close(self._launch(base, other), base + other)
            launches = self._launches()
            jit_function = type(self.kernel)
            with (
                patch.object(
                    triton_launcher,
                    "_specialized_as_keyed",
                    side_effect=AssertionError("checked past the limit"),
                ),
                patch.object(jit_function, "run", wraps=self.kernel.run) as run,
            ):
                for _ in range(2):
                    torch.testing.assert_close(
                        self._launch(base[1:], other[1:]), base[1:] + other[1:]
                    )
                    torch.testing.assert_close(self._launch(base, other), base + other)
            # The misaligned key's launches only.
            self.assertEqual(run.call_count, 2)
        self.assertIsNot(launches._arg_key, False)
        self.assertEqual(len(next(iter(launches._devices.values()))[1]), 1)

    def test_past_the_kept_keys_a_launch_takes_the_globals_run_checked(
        self,
    ) -> None:
        """Triton replaces the globals that run checks (``used_global_vals``)
        when it hashes the function again: a launch through run past the
        kept keys takes them, so that a launch of a kept key whose global has
        changed since goes through run, which refuses it."""
        base = torch.randn(4096, device=DEVICE)
        other = torch.randn(4096, device=DEVICE)
        namespace: dict[str, object] = {"G": tl.constexpr(1)}
        with patch.object(triton_launcher, "_CACHED_LAUNCH_KEYS", 1):
            torch.testing.assert_close(self._launch(base, other), base + other)
            self._launches()
            with patch.object(
                self.kernel,
                "used_global_vals",
                {("G", id(namespace)): (tl.constexpr(1), namespace)},
            ):
                torch.testing.assert_close(
                    self._launch(base[1:], other[1:]), base[1:] + other[1:]
                )
                namespace["G"] = tl.constexpr(2)
                with self.assertRaisesRegex(RuntimeError, "has changed"):
                    self._launch(base, other)

    def test_hooks_and_cleared_caches_launch_through_run(self) -> None:
        """Launch hooks (as hooks or added to Triton's chains), pre-run hooks
        and Triton's device caches cleared (the autotuner's ephemeral cache)
        send launches through run."""
        from triton import knobs

        x = torch.randn(256, device=DEVICE)
        y = torch.randn(256, device=DEVICE)
        torch.testing.assert_close(self._launch(x, y), x + y)
        self._launches()
        jit_function = type(self.kernel)
        entered: list[object] = []
        with knobs.runtime.scope():
            knobs.runtime.launch_exit_hook = entered.append
            with patch.object(jit_function, "run", wraps=self.kernel.run) as run:
                torch.testing.assert_close(self._launch(x, y), x + y)
            run.assert_called_once()
        self.assertEqual(len(entered), 1)
        # Triton's default hooks are chains; one with a hook added (a
        # profiler's) sees every launch.
        chain = knobs.runtime.launch_enter_hook
        if hasattr(chain, "add"):
            chain.add(entered.append)
            try:
                with patch.object(jit_function, "run", wraps=self.kernel.run) as run:
                    torch.testing.assert_close(self._launch(x, y), x + y)
                run.assert_called_once()
            finally:
                chain.remove(entered.append)
            self.assertEqual(len(entered), 2)
        self.kernel.add_pre_run_hook(lambda *args, **kwargs: entered.append(args))
        try:
            with patch.object(jit_function, "run", wraps=self.kernel.run) as run:
                torch.testing.assert_close(self._launch(x, y), x + y)
            run.assert_called_once()
        finally:
            self.kernel.pre_run_hooks.clear()
        self.kernel.device_caches.clear()
        with patch.object(jit_function, "run", wraps=self.kernel.run) as run:
            torch.testing.assert_close(self._launch(x, y), x + y)
            torch.testing.assert_close(self._launch(x, y), x + y)
        # Recompiled into the new caches, then launched without run.
        run.assert_called_once()
        self.assertTrue(any(caches[0] for caches in self.kernel.device_caches.values()))

    def test_a_stages_hook_keys_the_launch_by_its_pipeline(self) -> None:
        """Run keys a launch by a stages-inspection hook's pipeline hash (one
        that ``hl.prefetch_code`` installs): a hash seen before launches
        without run, another goes through run to a kernel of its own.  A
        launch that is not plain leaves the hook to run."""
        from triton import knobs

        x = torch.randn(512, device=DEVICE)
        y = torch.randn(512, device=DEVICE)
        torch.testing.assert_close(self._launch(x, y), x + y)
        self._launches()
        pipeline = ["first"]
        asked: list[str] = []

        def hook(*args: object) -> tuple[str, str] | None:
            # No arguments: run asks for the pipeline's key and hash.
            if args:
                return None
            asked.append(pipeline[0])
            return ("stages", pipeline[0])

        jit_function = type(self.kernel)
        knobs.runtime.add_stages_inspection_hook = hook
        for name, runs in (("first", 1), ("first", 0), ("second", 1), ("second", 0)):
            pipeline[0] = name
            with patch.object(jit_function, "run", wraps=self.kernel.run) as run:
                torch.testing.assert_close(self._launch(x, y), x + y)
            self.assertEqual(run.call_count, runs, name)
        self.kernel.add_pre_run_hook(lambda *args, **kwargs: None)
        try:
            asked.clear()
            torch.testing.assert_close(self._launch(x, y), x + y)
        finally:
            self.kernel.pre_run_hooks.clear()
        self.assertEqual(asked, ["second"])

    def test_capture_replays_a_cached_launch(self) -> None:
        """A cached launch under graph capture launches on the capture stream:
        the replay computes the inputs' sum again."""
        x = torch.randn(1024, device=DEVICE)
        y = torch.randn(1024, device=DEVICE)
        for _ in range(2):
            torch.testing.assert_close(self._launch(x, y), x + y)
        self._launches()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._launch(x, y)
        x.add_(1)
        graph.replay()
        torch.testing.assert_close(out, x + y)

    def test_a_warmup_launches_nothing(self) -> None:
        """A warmup compiles and launches nothing, the second time as well,
        and keeps no kernel for the launches after it."""
        x = torch.ones(256, device=DEVICE)
        out = torch.zeros_like(x)
        for _ in range(2):
            helion.runtime.default_launcher(
                self.kernel,
                (4,),
                x,
                x,
                out,
                256,
                64,
                num_warps=4,
                num_stages=1,
                warmup=True,
            )
            torch.testing.assert_close(out, torch.zeros_like(x))
        launches = triton_launcher._cached_launches(self.kernel)
        self.assertFalse(launches is not None and launches._devices)
        torch.testing.assert_close(self._launch(x, x), x + x)

    def test_a_changed_global_launches_through_run(self) -> None:
        """A global that the kernel read, changed in place or rebound since
        its compile, sends the launch through run, which refuses it as it
        does without a cached kernel; put back, the cached kernel launches."""
        global _SCALE
        kernel = triton.jit(_scale_into.fn)
        x = torch.randn(256, device=DEVICE)

        def launch() -> torch.Tensor:
            out = torch.empty_like(x)
            helion.runtime.default_launcher(
                kernel, (4,), x, out, 256, 64, num_warps=4, num_stages=1
            )
            return out

        for _ in range(2):
            torch.testing.assert_close(launch(), x * 2)
        self._launches(kernel)
        scale = _SCALE
        try:
            scale.value = 3
            with self.assertRaisesRegex(RuntimeError, "has changed"):
                launch()
        finally:
            scale.value = 2
        try:
            _SCALE = tl.constexpr(2)
            # Equal to what the kernel was compiled with: no change.
            torch.testing.assert_close(launch(), x * 2)
            _SCALE = tl.constexpr(3)
            with self.assertRaisesRegex(RuntimeError, "has changed"):
                launch()
        finally:
            _SCALE = scale
        with patch.object(
            type(kernel), "run", side_effect=AssertionError("a seen key ran")
        ):
            torch.testing.assert_close(launch(), x * 2)


@pytest.mark.cuda
@onlyOn(["rocm"])
@onlyBackends(["triton"])
@skipIfRefEager("ref eager mode launches no Triton kernel")
class TestHipDispatchLimit(unittest.TestCase):
    def test_a_grid_of_2_to_the_32_threads_is_an_invalid_config(self) -> None:
        """One-element programs of one wave over 2**32 threads' worth of
        elements: ROCm 7.0 runs none of them and reports success.  Helion
        refuses the launch; two-element programs, half the threads, run all
        of the grid."""

        @helion.kernel()
        def add_one(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + 1
            return out

        wave = torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size
        x = torch.zeros(2**32 // wave, dtype=torch.int8, device=DEVICE)
        bound = add_one.bind((x,))
        halved = bound.compile_config(helion.Config(block_sizes=[2], num_warps=1))
        self.assertEqual(int(halved(x).sum()), x.numel())
        whole = bound.compile_config(helion.Config(block_sizes=[1], num_warps=1))
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            f"^{triton_launcher.HIP_DISPATCH_REFUSED}{x.numel()} programs along "
            f"x of {wave} threads",
        ):
            whole(x)


@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@unittest.skipIf(triton_launcher.triton is None, "requires Triton")
@skipIfRocm("tensor memory and the CUDA driver queries are NVIDIA's")
@skipIfFn(
    lambda: not triton_launcher._has_tensor_memory(),
    "tensor memory needs a tcgen05 GPU (sm_100, sm_103, sm_110)",
)
@onlyBackends(["triton"])
@skipIfTileIR("the timed kernel reads %smid and %globaltimer by inline PTX")
class TestTensorMemoryPadding(unittest.TestCase):
    def test_padding_holds_the_block_scheduler(self) -> None:
        """On the GPU, a launch padded for a tensor memory footprint never has
        more CTAs on one SM than the footprint allows (their SMs and run
        times recorded), and computes correctly: a tcgen05 kernel, whose own
        occupancy CUDA reports as one CTA an SM while the block scheduler
        places several, and one past 48 KB of shared memory."""
        sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        grid = (sms * 8,)
        for dtype, shape, k, stages, ieee in (
            (torch.bfloat16, (128, 16, 16), 8192, 1, False),
            (torch.float32, (64, 64, 64), 2048, 3, True),
        ):
            bm, bn, bk = shape
            x = torch.randn([bm, k], device=DEVICE, dtype=dtype)
            w = torch.randn([k, bn], device=DEVICE, dtype=dtype)
            y = torch.empty([grid[0], bm, bn], device=DEVICE)
            record = torch.zeros([grid[0], 3], device=DEVICE, dtype=torch.int64)

            launch = functools.partial(
                _timed_dot.run,
                *(x, w, y, record, k, bm, bn, bk, ieee),
                grid=grid,
                num_warps=4,
                num_stages=stages,
            )
            compiled = launch(warmup=True)
            compiled._init_handles()
            metadata, packed = compiled.metadata, compiled.packed_metadata
            self.assertEqual(packed[2] > 48 * 1024, ieee)
            for columns in (256, 512):
                fit = 512 // columns
                with self.subTest(ieee=ieee, columns=columns):
                    compiled.metadata = metadata._replace(tmem_size=columns)
                    try:
                        triton_launcher._fit_tensor_memory(compiled)
                        y.zero_()
                        launch(warmup=False)
                        torch.cuda.synchronize()
                    finally:
                        # The padding is cached a kernel (its footprint is
                        # fixed).
                        vars(compiled).pop("_helion_tensor_memory_shared", None)
                        compiled.metadata, compiled.packed_metadata = metadata, packed
                    self.assertLessEqual(_most_ctas_on_an_sm(record), fit)
                    expected = (x.float() @ w.float()).expand_as(y)
                    torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-1)


def _most_ctas_on_an_sm(record: torch.Tensor) -> int:
    """The most programs that ran on one SM at once, by their recorded SMs,
    starts and ends (an end before a start at the same time)."""
    events: dict[int, list[tuple[int, int]]] = {}
    for sm, start, end in record.tolist():
        events.setdefault(sm, []).extend([(start, 1), (end, -1)])
    most = 0
    for sm_events in events.values():
        running = 0
        for _, change in sorted(sm_events):
            running += change
            most = max(most, running)
    return most


@helion.kernel(backend="triton")
def _two_phases(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        y[tile] = x[tile] * 2
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = y[tile] + 1
    return out


@helion.kernel(backend="triton")
def _two_phases_after_dot(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = torch.empty([x.size(0), w.size(1)], dtype=torch.float32, device=x.device)
    out = torch.empty_like(y)
    for tm, tn in hl.tile([x.size(0), w.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(x.size(1)):
            acc = hl.dot(x[tm, tk], w[tk, tn], acc=acc)
        y[tm, tn] = acc
    hl.barrier()
    for tm, tn in hl.tile([x.size(0), w.size(1)]):
        out[tm, tn] = y[tm, tn] + 1
    return out


@skipUnlessBackends(["triton"])
@skipIfRefEager("renders generated code")
def test_cooperative_launch_without_tensor_memory(cpu_codegen: None) -> None:
    """Codegen tells the launcher when a cooperative grid's kernel takes no
    tensor memory (no matmul), sparing its launch the patched path; a kernel
    with a dot keeps it."""
    persistent = {"pid_type": "persistent_blocked"}
    plain = _two_phases._bind_isolated((torch.empty(64),)).to_code(
        helion.Config(block_sizes=[32, 32], **persistent)
    )
    a = torch.empty([64, 64], dtype=torch.bfloat16)
    dot = _two_phases_after_dot._bind_isolated((a, a)).to_code(
        helion.Config(block_sizes=[32] * 5, **persistent)
    )
    for code in (plain, dot):
        assert "launch_cooperative_grid=True" in code
    assert "_tensor_memory=False" in plain
    assert "_tensor_memory" not in dot
