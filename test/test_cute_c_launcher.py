"""The checked C++ launcher of exported CuTe kernels
(``helion.experimental.cute_export``).

The CPU tests read the launcher a static and a dynamic export get; the
``cuda``-marked tests build C++ programs on the launchers of real exports and
run them without Python.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import shutil
import subprocess
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import pytest
import sympy
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import Dim
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler.cute.dtypes import CUTLASS_DTYPE_NAME
from helion._testing import DEVICE
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing.bf16_kv_attention import at_physical_pitch
from helion._testing.bf16_kv_attention import bf16_kv_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention_module_source
from helion._testing.bf16_kv_attention import bf16_kv_prefill_attention_one_segment
from helion._testing.bf16_kv_attention import bf16_kv_varlen_prefill_attention
from helion._testing.bf16_kv_attention import (
    bf16_kv_varlen_prefill_attention_one_segment,
)
from helion._testing.bf16_kv_attention import seq_info_columns
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_sm120 import not_sm89_sm100_or_sm120
from helion._testing.cute_sm120 import sm100_as_sm120
from helion.experimental import cute_export
from helion.experimental.cute_export import CuteCParameter
from helion.experimental.cute_export import CuteCScalar
from helion.experimental.cute_export import CuteCTensor
from helion.experimental.cute_export import CuteKernelExport
from helion.experimental.cute_export import CuteKernelLaunch
from helion.experimental.cute_export import CuteKernelRange
from helion.experimental.cute_export import CuteKernelTensor
import helion.language as hl
from helion.runtime.cute import _c_launcher

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def _launch(prefix: str, directory: Path, **facts: object) -> CuteKernelLaunch:
    defaults: dict[str, object] = {
        "prefix": prefix,
        "object_path": directory / f"{prefix}.o",
        "header_path": directory / f"{prefix}.h",
        "entry_point": f"cute_dsl_{prefix}_wrapper",
        "module_type": f"{prefix}_Kernel_Module_t",
        "module_load": f"{prefix}_Kernel_Module_Load",
        "module_unload": f"{prefix}_Kernel_Module_Unload",
        "scalars": (),
        "disjoint_tensors": (),
        "grid": ("INT64_C(6)", "INT64_C(1)", "INT64_C(1)"),
        "integer_arguments": (),
        "block": (32, 1, 1),
        "compile_options": "",
        "arch": "sm_90a",
        "num_sm": None,
        "num_args": 0,
        "device": torch.device("cuda", 0),
        "host_function": None,
        "_compiled": None,
        "_grid": (sympy.Integer(6), sympy.Integer(1), sympy.Integer(1)),
    }
    return CuteKernelLaunch(**{**defaults, **facts})  # pyrefly: ignore[bad-argument-type]


def test_a_static_launcher_checks_and_calls_its_entry_point(tmp_path: Path) -> None:
    """A static export's launcher takes the launch's tensors and runtime
    scalars, checks each tensor's layout and alignment and the pairs that
    must not overlap, and calls the entry point with the compiled grid."""
    launch = _launch(
        "scale",
        tmp_path,
        parameters=(
            CuteCParameter("module", "scale_Kernel_Module_t *", "module"),
            CuteCParameter("arg0_ptr", "void *", "pointer", 0),
            CuteCParameter("arg1_ptr", "void *", "pointer", 1),
            CuteCParameter("arg2", "float", "scalar", 2),
            CuteCParameter("grid_x", "int32_t", "grid", None, 0),
            CuteCParameter("grid_y", "int32_t", "grid", None, 1),
            CuteCParameter("grid_z", "int32_t", "grid", None, 2),
            CuteCParameter("stream", "cudaStream_t", "stream"),
        ),
        tensors=(
            CuteCTensor(0, torch.float32, (64, 96), (96, 1), 16, False),
            CuteCTensor(1, torch.float32, (64, 96), (96, 1), 32, False),
        ),
        scalars=(CuteCScalar(2, "float", 2.0, False),),
        disjoint_tensors=((0, 1),),
        num_args=3,
    )
    export = CuteKernelExport(
        prefix="scale",
        tensors=tuple(
            CuteKernelTensor(t.index, t.dtype, t.shape, t.stride)
            for t in launch.tensors
        ),
        scalars=launch.scalars,
        m=None,
        bounds=None,
        ranges=(),
        launches=(launch,),
        num_args=3,
    )
    path = export.write_c_launcher()
    assert path == tmp_path / "scale_launch.h"
    source = path.read_text()
    assert '#include "scale.h"' in source
    assert (
        "static inline int32_t scale_launch(const helion_cute_tensor* tensors,\n"
        "    int32_t count, float arg2, cudaStream_t stream" in source
    )
    assert "constexpr uintptr_t kAlignments_scale[2] = {16, 32};" in source
    assert "helion_cute_overlap(tensors[0], span_a, tensors[1], span_b)" in source
    assert (
        "cute_dsl_scale_wrapper(\n        &module, tensors[0].data, tensors[1].data, "
        "static_cast<float>(arg2), static_cast<int32_t>(INT64_C(6)), "
        "static_cast<int32_t>(INT64_C(1)), static_cast<int32_t>(INT64_C(1)), "
        "stream);" in source
    )
    assert "HELION_CUTE_OUT_OF_RANGE;" not in source.split("scale_launch(")[1]
    assert "constexpr int32_t kDtypes[2] = {6, 6};" in source
    assert "#define HELION_CUTE_FLOAT32 (6)" in source
    assert "#define HELION_CUTE_UINT32 (28)" in source
    # Every dtype the CuTe backend takes has a code.
    assert set(_c_launcher.C_LAUNCHER_DTYPE_CODES) >= set(CUTLASS_DTYPE_NAME)
    # An empty tensor may have a null data pointer; another may not.
    assert "(tensor.data != nullptr || empty)" in source
    # Included after an export header, or with a macro of the program's, the
    # launcher could not capture the module's load errors: it says so.
    assert "#ifdef CUTE_DSL_CUDA_ERROR_CHECK\n#error" in source
    # The writer is the export's method, not a function of the module.
    assert "write_c_launcher" not in cute_export.__all__
    assert not hasattr(cute_export, "write_c_launcher")
    # A launcher replaces a launcher, and nothing else.
    assert export.write_c_launcher() == path
    (tmp_path / "other.h").write_text("// another header\n")
    with pytest.raises(FileExistsError, match="not a C\\+\\+ launcher"):
        export.write_c_launcher(tmp_path / "other.h")


def test_a_dynamic_launcher_dispatches_by_m(tmp_path: Path) -> None:
    """A dynamic export's launcher reads M from its tensor, picks the range's
    launch, checks the tensors at that M, and passes M where a launch takes
    it: sizes of runtime layouts, the grid and the integer arguments."""
    m = sympy.Symbol("s0", integer=True, positive=True)
    launches = []
    for r, block in enumerate((16, 64)):
        prefix = f"rows_r{r}"
        launch = _launch(
            prefix,
            tmp_path,
            parameters=(
                CuteCParameter("module", f"{prefix}_Kernel_Module_t *", "module"),
                CuteCParameter("arg0_ptr", "void *", "pointer", 0),
                CuteCParameter("arg0_shape0", "int64_t", "size", 0, 0),
                CuteCParameter("arg0_shape1", "int64_t", "size", 0, 1),
                CuteCParameter("arg0_stride0", "int64_t", "stride", 0, 0),
                CuteCParameter("arg0_stride1", "int64_t", "stride", 0, 1),
                CuteCParameter("arg1", "int64_t", "scalar", 1),
                CuteCParameter("grid_x", "int32_t", "grid", None, 0),
                CuteCParameter("grid_y", "int32_t", "grid", None, 1),
                CuteCParameter("grid_z", "int32_t", "grid", None, 2),
                CuteCParameter("stream", "cudaStream_t", "stream"),
            ),
            tensors=(CuteCTensor(0, torch.float32, (100, 64), (64, 1), 16, True),),
            scalars=(CuteCScalar(1, "int", 100, False),),
            num_args=2,
        )
        grid = (
            f"helion_cute_floor_div(m + INT64_C({block - 1}), INT64_C({block}))",
            "INT64_C(1)",
            "INT64_C(1)",
        )
        launches.append(
            dataclasses.replace(
                launch,
                grid=grid,
                integer_arguments=((1, "m"),),
                _grid=(m, sympy.Integer(1), sympy.Integer(1)),
                _integer_arguments=((1, m),),
                _symbol=m,
            )
        )
    export = CuteKernelExport(
        prefix="rows",
        tensors=(CuteKernelTensor(0, torch.float32, (None, 64), (64, 1)),),
        scalars=(),
        m=(0, 0),
        bounds=(2, 4096),
        ranges=(
            CuteKernelRange(2, 127, 0),
            CuteKernelRange(128, 511, 1),
            CuteKernelRange(512, 4096, 0),
        ),
        launches=tuple(launches),
        num_args=2,
    )
    source = export.write_c_launcher().read_text()
    assert '#include "rows_r0.h"' in source and '#include "rows_r1.h"' in source
    assert "const int64_t m = tensors[0].sizes[0];" in source
    assert "if ((m >= 2 && m <= 127) || (m >= 512 && m <= 4096)) {" in source
    assert "if ((m >= 128 && m <= 511)) {" in source
    assert "const int64_t sizes0[] = {m, 64};" in source
    assert (
        "&module, tensors[0].data, m, INT64_C(64), INT64_C(64), INT64_C(1), "
        "static_cast<int64_t>(m), static_cast<int32_t>(helion_cute_floor_div("
        "m + INT64_C(15), INT64_C(16)))" in source
    )
    assert "is outside the exported range [2, 4096]" in source
    assert "return HELION_CUTE_OUT_OF_RANGE;" in source


def test_a_launcher_checks_strides_of_m_at_the_call_s_m(tmp_path: Path) -> None:
    """A tensor whose strides are expressions of M is checked against them
    at the call's M, and the entry point is given them at that M."""
    m = sympy.Symbol("s0", integer=True, positive=True)
    launch = _launch(
        "heads",
        tmp_path,
        parameters=(
            CuteCParameter("module", "heads_Kernel_Module_t *", "module"),
            CuteCParameter("arg0_ptr", "void *", "pointer", 0),
            *(
                CuteCParameter(f"arg0_shape{d}", "int64_t", "size", 0, d)
                for d in range(3)
            ),
            *(
                CuteCParameter(f"arg0_stride{d}", "int64_t", "stride", 0, d)
                for d in range(3)
            ),
            CuteCParameter("grid_x", "int32_t", "grid", None, 0),
            CuteCParameter("grid_y", "int32_t", "grid", None, 1),
            CuteCParameter("grid_z", "int32_t", "grid", None, 2),
            CuteCParameter("stream", "cudaStream_t", "stream"),
        ),
        tensors=(CuteCTensor(0, torch.float32, (4, 100, 32), (3200, 32, 1), 16, True),),
        num_args=1,
    )
    export = CuteKernelExport(
        prefix="heads",
        tensors=(
            CuteKernelTensor(
                0,
                torch.float32,
                (4, None, 32),
                (None, 32, 1),
                _stride=(32 * m, sympy.Integer(32), sympy.Integer(1)),
                _symbol=m,
                _stride_c=("INT64_C(32)*m", "INT64_C(32)", "INT64_C(1)"),
            ),
        ),
        scalars=(),
        m=(0, 1),
        bounds=(2, 4096),
        ranges=(CuteKernelRange(2, 4096, 0),),
        launches=(launch,),
        num_args=1,
    )
    source = export.write_c_launcher().read_text()
    assert "const int64_t m = tensors[0].sizes[1];" in source
    assert "const int64_t sizes0[] = {4, m, 32};" in source
    assert (
        "const int64_t strides0[] = {INT64_C(32)*m, INT64_C(32), INT64_C(1)};" in source
    )
    assert "sizes[i],\n                               strides[i]" in source
    assert (
        "&module, tensors[0].data, INT64_C(4), m, INT64_C(32), INT64_C(32)*m, "
        "INT64_C(32), INT64_C(1)," in source
    )


# --- Programs on the launchers of real exports -------------------------------


def _c_toolchain() -> tuple[str, Path] | None:
    from torch.utils.cpp_extension import CUDA_HOME

    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None or CUDA_HOME is None:
        return None
    return compiler, Path(CUDA_HOME)


def _build_and_run(
    tmp_path: Path,
    source: str,
    include: Path,
    objects: list[Path],
    arguments: tuple[str, ...] = (),
) -> str:
    toolchain = _c_toolchain()
    if toolchain is None:
        pytest.skip("needs a host C++ compiler and a CUDA toolkit")
    compiler, cuda = toolchain
    library = cute_export.build_cuda_runtime_forwards(tmp_path / "forwards")
    program = tmp_path / "program.cpp"
    program.write_text(source)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Werror",
            f"-I{include}",
            f"-I{cuda / 'include'}",
            str(program),
            *map(str, objects),
            str(library),
            f"-L{cuda / 'lib64'}",
            f"-L{cuda / 'lib'}",
            "-lcudart",
            "-o",
            str(tmp_path / "program"),
        ],
        check=True,
    )
    ran = subprocess.run(
        [str(tmp_path / "program"), *arguments],
        capture_output=True,
        text=True,
        timeout=300,
    )
    return ran.stdout + ran.stderr


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _scale_add(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * scale + y[tile]
    return out


_STATIC_PROGRAM = textwrap.dedent(
    r"""
    #include <cmath>
    #include <cstdio>
    #include <vector>

    #include "scale_add_launch.h"

    #define CHECK_CUDA(call)                                         \
      do {                                                           \
        const cudaError_t status_ = (call);                          \
        if (status_ != cudaSuccess) {                                \
          printf("%s: %s\n", #call, cudaGetErrorString(status_));     \
          return 1;                                                  \
        }                                                            \
      } while (0)

    static helion_cute_tensor tensor(void* data, const int64_t* sizes,
                                     const int64_t* strides) {
      return helion_cute_tensor{data, HELION_CUTE_FLOAT32, 2, sizes, strides};
    }

    int main() {
      const int n = 64 * 96;
      const int64_t sizes[] = {64, 96}, strides[] = {96, 1}, wrong[] = {1, 64};
      std::vector<float> x(n), y(n), out(n);
      for (int i = 0; i < n; ++i) {
        x[i] = 0.25f * (i % 37);
        y[i] = 1.0f - (i % 11);
      }
      float *d_x, *d_y, *d_out;
      CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_y, n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out, n * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_y, y.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      char error[256] = "";
      helion_cute_tensor tensors[3] = {tensor(d_x, sizes, strides),
                                       tensor(d_y, sizes, strides),
                                       tensor(d_out, sizes, strides)};
      if (scale_add_launch(tensors, 3, 3.0f, nullptr, error, sizeof(error)) != 0) {
        printf("launch refused: %s\n", error);
        return 1;
      }
      cudaError_t status = cudaDeviceSynchronize();
      if (status == cudaSuccess) {
        status = cudaMemcpy(out.data(), d_out, n * sizeof(float),
                            cudaMemcpyDeviceToHost);
      }
      if (status != cudaSuccess) {
        printf("launch failed: %s\n", cudaGetErrorString(status));
        return 1;
      }
      for (int i = 0; i < n; ++i) {
        if (!(std::fabs(out[i] - (x[i] * 3.0f + y[i])) <= 1e-5f)) {
          printf("mismatch at %d\n", i);
          return 1;
        }
      }
      // A tensor of another dtype, of another layout, one off its alignment
      // and an output that overlaps an input are refused.
      tensors[1].dtype = HELION_CUTE_FLOAT16;
      if (scale_add_launch(tensors, 3, 3.0f, nullptr, error, sizeof(error)) !=
          HELION_CUTE_BAD_ARGUMENT) {
        return 1;
      }
      printf("%s\n", error);
      tensors[1].dtype = HELION_CUTE_FLOAT32;
      tensors[1].strides = wrong;
      if (scale_add_launch(tensors, 3, 3.0f, nullptr, error, sizeof(error)) !=
          HELION_CUTE_BAD_ARGUMENT) {
        return 1;
      }
      printf("%s\n", error);
      tensors[1].strides = strides;
      tensors[2].data = d_out + 1;
      if (scale_add_launch(tensors, 3, 3.0f, nullptr, error, sizeof(error)) !=
          HELION_CUTE_BAD_ARGUMENT) {
        return 1;
      }
      printf("%s\n", error);
      tensors[2].data = d_x;
      if (scale_add_launch(tensors, 3, 3.0f, nullptr, error, sizeof(error)) !=
          HELION_CUTE_BAD_ARGUMENT) {
        return 1;
      }
      printf("%s\n", error);
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_static_launcher_runs_and_refuses_in_a_c_program(tmp_path: Path) -> None:
    x = torch.randn(64, 96, device=DEVICE)
    y = torch.randn(64, 96, device=DEVICE)
    export = cute_export.export_cute_kernel_to_c(
        _scale_add, (x, y, 2.0), None, tmp_path / "export", "scale_add"
    )
    header = export.write_c_launcher()
    output = _build_and_run(
        tmp_path, _STATIC_PROGRAM, header.parent, [export.launches[0].object_path]
    )
    assert "C_LAUNCHER_OK" in output, output
    assert output.count("tensor 1 does not have the dtype, layout or alignment") == 2
    assert "tensor 2 does not have the dtype, layout or alignment" in output
    assert "tensors 0 and 2 overlap" in output


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _rows(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0 + bias[tile_n]
    return out


_DYNAMIC_PROGRAM = textwrap.dedent(
    r"""
    #include <cmath>
    #include <cstdio>
    #include <vector>

    #include "rows_launch.h"

    #define CHECK_CUDA(call)                                         \
      do {                                                           \
        const cudaError_t status_ = (call);                          \
        if (status_ != cudaSuccess) {                                \
          printf("%s: %s\n", #call, cudaGetErrorString(status_));     \
          return 1;                                                  \
        }                                                            \
      } while (0)

    // Runs rows at M and checks it; the launcher's status otherwise.
    static int run(int64_t m, float* d_bias, const std::vector<float>& bias) {
      const int64_t n = m * 64;
      std::vector<float> x(n), out(n);
      for (int64_t i = 0; i < n; ++i) {
        x[i] = 0.5f * (i % 13);
      }
      float *d_x, *d_out;
      CHECK_CUDA(cudaMalloc(&d_x, n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out, n * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      const int64_t sizes[] = {m, 64}, strides[] = {64, 1};
      const int64_t bias_sizes[] = {64}, bias_strides[] = {1};
      const int32_t f32 = HELION_CUTE_FLOAT32;
      helion_cute_tensor tensors[3] = {{d_x, f32, 2, sizes, strides},
                                       {d_bias, f32, 1, bias_sizes, bias_strides},
                                       {d_out, f32, 2, sizes, strides}};
      char error[256] = "";
      const int status = rows_launch(tensors, 3, nullptr, error, sizeof(error));
      if (status != 0) {
        printf("M=%lld: %s\n", static_cast<long long>(m), error);
        cudaFree(d_x);
        cudaFree(d_out);
        return status;
      }
      cudaError_t done = cudaDeviceSynchronize();
      if (done == cudaSuccess) {
        done = cudaMemcpy(out.data(), d_out, n * sizeof(float),
                          cudaMemcpyDeviceToHost);
      }
      cudaFree(d_x);
      cudaFree(d_out);
      if (done != cudaSuccess) {
        printf("M=%lld: launch failed: %s\n", static_cast<long long>(m),
               cudaGetErrorString(done));
        return 1;
      }
      for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(out[i] - (x[i] * 2.0f + bias[i % 64])) <= 1e-5f)) {
          printf("M=%lld: mismatch at %lld\n", static_cast<long long>(m),
                 static_cast<long long>(i));
          return 1;
        }
      }
      return 0;
    }

    int main() {
      std::vector<float> bias(64);
      for (int i = 0; i < 64; ++i) {
        bias[i] = 0.125f * i - 3.0f;
      }
      float* d_bias;
      CHECK_CUDA(cudaMalloc(&d_bias, 64 * sizeof(float)));
      CHECK_CUDA(
          cudaMemcpy(d_bias, bias.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
      for (int64_t m : {2, 17, 127, 128, 300, 511, 512, 1000, 4096}) {
        if (run(m, d_bias, bias) != 0) {
          return 1;
        }
      }
      if (run(4097, d_bias, bias) != HELION_CUTE_OUT_OF_RANGE) {
        return 1;
      }
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_dynamic_launcher_runs_every_range_in_a_c_program(tmp_path: Path) -> None:
    x = torch.randn(100, 64, device=DEVICE)
    bias = torch.randn(64, device=DEVICE)
    args = cute_export.symbolic_arguments(
        (x, bias), ({0: Dim("M", min=2, max=4096)}, None)
    )
    export = cute_export.export_cute_kernel_to_c(
        _rows,
        args,
        [
            (2, 127, helion.Config(block_sizes=[16, 32])),
            (128, 511, helion.Config(block_sizes=[64, 32])),
            (512, None, helion.Config(block_sizes=[16, 32])),
        ],
        tmp_path / "export",
        "rows",
    )
    header = export.write_c_launcher()
    output = _build_and_run(
        tmp_path,
        _DYNAMIC_PROGRAM,
        header.parent,
        [launch.object_path for launch in export.launches],
    )
    assert "C_LAUNCHER_OK" in output, output
    assert "M=4097 is outside the exported range [2, 4096]" in output


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=False)
def _heads(q: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(q)
    for tile_h, tile_m, tile_d in hl.tile(q.size()):
        out[tile_h, tile_m, tile_d] = q[tile_h, tile_m, tile_d] * 2.0 + 1.0
    return out


_HEADS_PROGRAM = textwrap.dedent(
    r"""
    #include <cmath>
    #include <cstdio>
    #include <vector>

    #include "heads_launch.h"

    #define CHECK_CUDA(call)                                         \
      do {                                                           \
        const cudaError_t status_ = (call);                          \
        if (status_ != cudaSuccess) {                                \
          printf("%s: %s\n", #call, cudaGetErrorString(status_));     \
          return 1;                                                  \
        }                                                            \
      } while (0)

    // Runs heads on contiguous [4, M, 32] tensors, the head stride M * 32,
    // and checks it; with `stride0` other than M * 32, the launcher's status.
    static int run(int64_t m, int64_t stride0) {
      const int64_t n = 4 * m * 32;
      std::vector<float> q(n), out(n);
      for (int64_t i = 0; i < n; ++i) {
        q[i] = 0.25f * (i % 29) - 3.0f;
      }
      float *d_q, *d_out;
      CHECK_CUDA(cudaMalloc(&d_q, n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out, n * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_q, q.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      const int64_t sizes[] = {4, m, 32}, strides[] = {stride0, 32, 1};
      const int32_t f32 = HELION_CUTE_FLOAT32;
      helion_cute_tensor tensors[2] = {{d_q, f32, 3, sizes, strides},
                                       {d_out, f32, 3, sizes, strides}};
      char error[256] = "";
      const int status = heads_launch(tensors, 2, nullptr, error, sizeof(error));
      if (status != 0) {
        printf("M=%lld: %s\n", static_cast<long long>(m), error);
        cudaFree(d_q);
        cudaFree(d_out);
        return status;
      }
      cudaError_t done = cudaDeviceSynchronize();
      if (done == cudaSuccess) {
        done = cudaMemcpy(out.data(), d_out, n * sizeof(float),
                          cudaMemcpyDeviceToHost);
      }
      cudaFree(d_q);
      cudaFree(d_out);
      if (done != cudaSuccess) {
        printf("M=%lld: launch failed: %s\n", static_cast<long long>(m),
               cudaGetErrorString(done));
        return 1;
      }
      for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(out[i] - (q[i] * 2.0f + 1.0f)) <= 1e-5f)) {
          printf("M=%lld: mismatch at %lld\n", static_cast<long long>(m),
                 static_cast<long long>(i));
          return 1;
        }
      }
      return 0;
    }

    int main() {
      for (int64_t m : {2, 17, 100, 300, 4096}) {
        if (run(m, m * 32) != 0) {
          return 1;
        }
      }
      // The head stride of another M is refused.
      if (run(300, 100 * 32) != HELION_CUTE_BAD_ARGUMENT) {
        return 1;
      }
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_a_launcher_of_strides_of_m_runs_in_a_c_program(tmp_path: Path) -> None:
    """The launcher of a contiguous [H, M, D] export computes the strides at
    the call's M: calls run at every M, and a call with the head stride of
    another M is refused."""
    q = torch.randn(4, 100, 32, device=DEVICE)
    args = cute_export.symbolic_arguments((q,), ({1: Dim("M", min=2, max=4096)},))
    export = cute_export.export_cute_kernel_to_c(
        _heads,
        args,
        helion.Config(block_sizes=[1, 16, 32]),
        tmp_path / "export",
        "heads",
    )
    header = export.write_c_launcher()
    output = _build_and_run(
        tmp_path,
        _HEADS_PROGRAM,
        header.parent,
        [launch.object_path for launch in export.launches],
    )
    assert "C_LAUNCHER_OK" in output, output
    assert "M=300: heads: tensor 0 does not have the dtype, layout" in output


# --- The BF16-KV attention plan with a contiguous query -----------------------


def _tensor_only_attention(
    directory: Path,
    fn: Callable[..., torch.Tensor],
    window: int,
    scale: float,
    ring: int = 0,
) -> Callable[..., torch.Tensor]:
    """``fn`` (``bf16_kv_prefill_attention`` or another spelling) with
    the window, the score scale and a varlen spelling's ring written in as
    literals (``bf16_kv_prefill_attention_module_source``): a kernel of tensor
    arguments only, as a program export compiles it."""
    path = directory / f"{fn.__name__}_w{window}_r{ring}.py"
    path.write_text(
        bf16_kv_prefill_attention_module_source(window, scale, fn, ring=ring)
    )
    return getattr(load_generated_module(path), fn.__name__)


# The includes, CHECK_CUDA and the file and device helpers of the BF16-KV attention
# programs.
_ATTENTION_PROGRAM_HELPERS = textwrap.dedent(
    r"""
    #include <cstdio>
    #include <cstdlib>
    #include <string>
    #include <vector>

    #include "PREFIX_launch.h"

    #define CHECK_CUDA(call)                                         \
      do {                                                           \
        const cudaError_t status_ = (call);                          \
        if (status_ != cudaSuccess) {                                \
          printf("%s: %s\n", #call, cudaGetErrorString(status_));     \
          return 1;                                                  \
        }                                                            \
      } while (0)

    static bool read_all(const std::string& path, std::vector<char>* data) {
      FILE* file = fopen(path.c_str(), "rb");
      if (file == nullptr) {
        return false;
      }
      fseek(file, 0, SEEK_END);
      const long size = ftell(file);
      fseek(file, 0, SEEK_SET);
      data->resize(static_cast<size_t>(size));
      const bool ok =
          fread(data->data(), 1, data->size(), file) == data->size();
      fclose(file);
      return ok;
    }

    static bool write_all(const std::string& path, const std::vector<char>& data) {
      FILE* file = fopen(path.c_str(), "wb");
      if (file == nullptr) {
        return false;
      }
      const bool ok = fwrite(data.data(), 1, data.size(), file) == data.size();
      fclose(file);
      return ok;
    }

    // Copies `data` to a new device buffer.
    static void* to_device(const std::vector<char>& data) {
      void* device = nullptr;
      if (cudaMalloc(&device, data.size()) != cudaSuccess ||
          cudaMemcpy(device, data.data(), data.size(), cudaMemcpyHostToDevice) !=
              cudaSuccess) {
        return nullptr;
      }
      return device;
    }
    """
)

_ATTENTION_PROGRAM = _ATTENTION_PROGRAM_HELPERS + textwrap.dedent(
    r"""
    // argv: the data directory, the pool's rows times columns, the segments of
    // seq_info, V's offset in elements into one storage holding K and V
    // (pool.bin; -1: K and V in k.bin and v.bin, apart), the output's offset in
    // elements into that storage (-1: an allocation of its own), then each T.
    // For each T it reads q_T.bin and seq_T.bin, launches PREFIX on the
    // contiguous [32, T, 128] query as its [2, 16, T, 128] view and a zeroed
    // output, and writes out_T.bin.
    int main(int argc, char** argv) {
      if (argc < 7) {
        return 2;
      }
      const std::string dir = argv[1];
      const int64_t pool_rows = atoll(argv[2]), segments = atoll(argv[3]);
      const int64_t hkv = 2, groups = 16, d = 128;
      const int64_t v_offset = atoll(argv[4]), out_offset = atoll(argv[5]);
      void* d_k = nullptr;
      void* d_v = nullptr;
      if (v_offset < 0) {
        std::vector<char> k, v;
        if (!read_all(dir + "/k.bin", &k) || !read_all(dir + "/v.bin", &v)) {
          printf("cannot read the pool\n");
          return 1;
        }
        d_k = to_device(k);
        d_v = to_device(v);
      } else {
        // K and V in one storage, V at v_offset, K's declared rows running
        // into V's.
        std::vector<char> pool;
        if (!read_all(dir + "/pool.bin", &pool)) {
          printf("cannot read the pool\n");
          return 1;
        }
        d_k = to_device(pool);
        d_v = d_k == nullptr ? nullptr : static_cast<char*>(d_k) + v_offset * 2;
      }
      if (d_k == nullptr || d_v == nullptr) {
        printf("cannot copy the pool\n");
        return 1;
      }
      const int64_t pool_sizes[] = {pool_rows, hkv, d}, pool_strides[] = {hkv * d, d, 1};
      const int64_t seq_sizes[] = {segments, 4}, seq_strides[] = {4, 1};
      for (int i = 6; i < argc; ++i) {
        const int64_t t = atoll(argv[i]);
        const std::string name = std::to_string(t);
        std::vector<char> q, seq;
        if (!read_all(dir + "/q_" + name + ".bin", &q) ||
            !read_all(dir + "/seq_" + name + ".bin", &seq)) {
          printf("T=%lld: cannot read its inputs\n", static_cast<long long>(t));
          return 1;
        }
        void* d_q = to_device(q);
        void* d_seq = to_device(seq);
        void* d_out = nullptr;
        if (out_offset < 0) {
          CHECK_CUDA(cudaMalloc(&d_out, q.size()));
        } else {
          // in the storage, inside K's declared span past its allocation
          d_out = static_cast<char*>(d_k) + out_offset * 2;
        }
        CHECK_CUDA(cudaMemset(d_out, 0, q.size()));
        if (d_q == nullptr || d_seq == nullptr) {
          printf("T=%lld: cannot copy its inputs\n", static_cast<long long>(t));
          return 1;
        }
        const int64_t sizes[] = {hkv, groups, t, d};
        const int64_t strides[] = {groups * t * d, t * d, d, 1};
        const int32_t bf16 = HELION_CUTE_BFLOAT16, i32 = HELION_CUTE_INT32;
        helion_cute_tensor tensors[5] = {{d_q, bf16, 4, sizes, strides},
                                         {d_k, bf16, 3, pool_sizes, pool_strides},
                                         {d_v, bf16, 3, pool_sizes, pool_strides},
                                         {d_seq, i32, 2, seq_sizes, seq_strides},
                                         {d_out, bf16, 4, sizes, strides}};
        char error[256] = "";
        if (PREFIX_launch(tensors, 5, nullptr, error, sizeof(error)) != 0) {
          printf("T=%lld: %s\n", static_cast<long long>(t), error);
          return 1;
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<char> out(q.size());
        CHECK_CUDA(cudaMemcpy(out.data(), d_out, out.size(), cudaMemcpyDeviceToHost));
        if (!write_all(dir + "/out_" + name + ".bin", out)) {
          printf("T=%lld: cannot write its output\n", static_cast<long long>(t));
          return 1;
        }
        // The head strides of another T are refused.
        const int64_t other[] = {groups * (t + 1) * d, (t + 1) * d, d, 1};
        tensors[0].strides = other;
        if (PREFIX_launch(tensors, 5, nullptr, error, sizeof(error)) !=
            HELION_CUTE_BAD_ARGUMENT) {
          printf("T=%lld: another T's strides were not refused\n",
                 static_cast<long long>(t));
          return 1;
        }
        cudaFree(d_q);
        cudaFree(d_seq);
        if (out_offset < 0) {
          cudaFree(d_out);
        }
      }
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfFn(not_sm89_sm100_or_sm120, reason="needs SM120, SM100 or SM89 hardware")
@pytest.mark.parametrize(
    ("form", "window", "rows", "shared", "assumed"),
    [
        ("one_segment", 0, 4096, False, False),
        ("segmented", 128, 511, False, False),
        ("one_segment", 0, 4096, True, False),
        ("one_segment", 0, 4096, True, True),
    ],
    ids=[
        "one_segment_global",
        "segmented_sliding",
        "one_segment_shared_pool",
        "one_segment_output_in_k_span",
    ],
)
def test_the_bf16_kv_attention_plan_exports_with_a_contiguous_query(
    tmp_path: Path, form: str, window: int, rows: int, shared: bool, assumed: bool
) -> None:
    """Helion's BF16-KV attention plan with a contiguous [32, T, 128] query
    (head stride 128 * T) exports by ranges of T with two configs, the plan's
    canonical-layout fact on the query kept, and its launches (query and
    output [2, 16, T, 128] views, strides of T) give the JIT's bits at every T
    through Python and through the C++ launcher, which refuses the head
    strides of another T.  With ``shared``, K and V are two views into one
    storage, as a runtime that allocates each layer's K and V back to back
    lays them out: each declared at the pool's full rows, K's declared span
    running past its 2048 allocated rows into V, the kernel reading only the
    rows below kv_end.  The kernel only reads K and V, so they may overlap:
    the export checks the output against every input but not K against V,
    and gives the bits of the JIT on K and V apart.  With ``assumed``, the
    output lies in that storage too, right after K's allocation, inside K's
    declared span (V after it): the export declares K and V disjoint
    (``assume_disjoint``), which leaves them out of every overlap pair, and
    the launches give the JIT's bits."""
    if _c_toolchain() is None:
        pytest.skip("needs a host C++ compiler and a CUDA toolkit")
    fn = (
        bf16_kv_prefill_attention_one_segment
        if form == "one_segment"
        else bf16_kv_prefill_attention
    )
    kernel = helion.kernel(  # pyrefly: ignore[no-matching-overload]
        _tensor_only_attention(tmp_path, fn, window, 0.125),
        backend="cute",
        static_shapes=False,
    )
    pool = bf16_kv_attention_args(2, 66, window, rows, device=DEVICE)[1:3]
    storage: torch.Tensor | None = None
    allocated = 2048  # K's allocated rows, where V (or the output) starts
    # the rows between K's allocation and V that hold the output, for the
    # largest T (with ``assumed``)
    out_rows = 32 * 1000 * 128 // (2 * 2 * 128) if assumed else 0
    if shared:
        k_alone, v_alone = pool
        row = k_alone[0].numel()
        storage = torch.empty(
            (allocated + out_rows + rows) * row, dtype=torch.bfloat16, device=DEVICE
        )
        storage[: rows * row] = k_alone.reshape(-1)
        storage[(allocated + out_rows) * row :] = v_alone.reshape(-1)
        pool = tuple(
            storage.as_strided(k_alone.shape, k_alone.stride(), offset)
            for offset in (0, (allocated + out_rows) * row)
        )

    def inputs(t: int) -> tuple[torch.Tensor, ...]:
        # A query and seq_info of their own at each T (T positions after 64
        # earlier ones), over one pool.
        args = bf16_kv_attention_args(
            t, t + 64, window, rows, device=DEVICE, scale=0.125, seed=t
        )
        return cast("tuple[torch.Tensor, ...]", (args[0], *pool, args[3]))

    lengths = (100, 511, 512, 1000)
    with sm100_as_sm120():
        example = inputs(256)
        first = kernel.bind(example).config_spec.default_config()
        second = helion.Config(
            **{
                **first.config,
                "cute_bf16_kv_attn_warps": 8,
                "cute_bf16_kv_attn_tail": 0,
                "cute_bf16_kv_attn_ctas": 1,
            }
        )
        args = cute_export.symbolic_arguments(
            example, ({1: Dim("T", min=2, max=2048)}, None, None, None)
        )
        export = cute_export.export_cute_kernel_to_c(
            kernel,
            args,
            [(2, 511, first), (512, None, second)],
            tmp_path / "export",
            f"attn_{form}",
            assume_disjoint=(1, 2) if assumed else (),
        )
        assert [(t.index, t.shape, t.stride) for t in export.tensors][0::4] == [
            (0, (2, 16, None, 128), (None, None, 128, 1)),
            (4, (2, 16, None, 128), (None, None, 128, 1)),
        ]
        assert len(export.launches) == 2
        # The output against every input; K and V, which the kernel only
        # reads, not against each other; K and V declared disjoint against
        # nothing.
        assert (1, 2) not in export.disjoint_tensors
        if assumed:
            assert export.assume_disjoint == (1, 2)
            assert [t.assumed_disjoint for t in export.tensors] == [
                False, True, True, False, False,
            ]  # fmt: skip
            assert set(export.disjoint_tensors) == {(0, 4), (3, 4)}
        else:
            assert export.assume_disjoint == ()
            assert {(0, 4), (1, 4), (2, 4), (3, 4)} <= set(export.disjoint_tensors)
        # The JIT's result at T, on K and V apart (the values the kernel
        # reads): the binding it binds T to (it binds a length that is not a
        # multiple of 64 apart from 256), compiled at the config of T's range.
        expected: dict[int, torch.Tensor] = {}
        for t in lengths:
            q, k, v, seq_info = inputs(t)
            config = first if t < 512 else second
            apart = (q, k.clone(), v.clone(), seq_info)
            jit = kernel.bind(apart).compile_config(config)
            expected[t] = jit(*apart)
            if assumed:
                # right after K's allocation, inside K's declared span
                out = cast("torch.Tensor", storage)[
                    allocated * row : allocated * row + q.numel()
                ].view(q.shape)
                out.zero_()
            else:
                out = torch.zeros_like(q)
            export.launch(
                q.view(2, 16, t, 128),
                k.view(-1, 2, 128),
                v.view(-1, 2, 128),
                seq_info,
                out.view(2, 16, t, 128),
            )
            assert torch.equal(out.view(torch.int16), expected[t].view(torch.int16)), t
    header = export.write_c_launcher()
    data = tmp_path / "data"
    data.mkdir()
    for t in lengths:
        q, k, v, seq_info = inputs(t)
        (data / f"q_{t}.bin").write_bytes(q.view(torch.int16).cpu().numpy().tobytes())
        (data / f"seq_{t}.bin").write_bytes(seq_info.cpu().numpy().tobytes())
    k, v = pool
    if storage is None:
        (data / "k.bin").write_bytes(k.view(torch.int16).cpu().numpy().tobytes())
        (data / "v.bin").write_bytes(v.view(torch.int16).cpu().numpy().tobytes())
        v_offset = -1
    else:
        (data / "pool.bin").write_bytes(
            storage.view(torch.int16).cpu().numpy().tobytes()
        )
        v_offset = v.storage_offset()
    out_offset = allocated * k[0].numel() if assumed else -1
    output = _build_and_run(
        tmp_path,
        _ATTENTION_PROGRAM.replace("PREFIX", f"attn_{form}"),
        header.parent,
        [launch.object_path for launch in export.launches],
        (
            str(data),
            str(k.shape[0] * k.shape[1]),
            str(example[3].shape[0]),
            str(v_offset),
            str(out_offset),
            *map(str, lengths),
        ),
    )
    assert "C_LAUNCHER_OK" in output, output
    for t in lengths:
        got = (data / f"out_{t}.bin").read_bytes()
        assert got == expected[t].view(torch.int16).cpu().numpy().tobytes(), t


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfFn(not_sm89_sm100_or_sm120, reason="needs SM120, SM100 or SM89 hardware")
def test_an_attention_launch_that_fixes_t_at_the_example_is_refused(
    tmp_path: Path,
) -> None:
    """The segmented attention plan on a query whose sizes hold T but whose
    head stride is fixed at the example's (128 * 256): its zeros_like output
    fixes T at the example (a guard 128 * T == 32768), so every launch tensor
    comes out static while an argument holds T. The export refuses it rather
    than serve every T with launches of the example's."""
    source = _tensor_only_attention(tmp_path, bf16_kv_prefill_attention, 0, 0.125)
    kernel = helion.kernel(  # pyrefly: ignore[no-matching-overload]
        source, backend="cute", static_shapes=False, autotune_effort="none"
    )
    example = bf16_kv_attention_args(256, 320, 0, 4096, device=DEVICE, scale=0.125)
    shape_env = ShapeEnv()
    symbol = shape_env.create_symbol(
        256, ConstantSource("T"), dynamic_dim=DimDynamic.DYNAMIC
    )
    shape_env.constrain_symbol_range(symbol, compiler_min=2, compiler_max=2048)
    t = shape_env.create_symintnode(symbol, hint=256)
    with FakeTensorMode(shape_env=shape_env):
        args = (
            torch.empty_strided(
                (32, t, 128), (32768, 128, 1), dtype=torch.bfloat16, device=DEVICE
            ),
            *(
                torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=DEVICE)
                for a in cast("tuple[torch.Tensor, ...]", example[1:4])
            ),
        )
    with (
        sm100_as_sm120(),
        pytest.raises(
            NotImplementedError, match="needs M to be a dimension of a launch tensor"
        ),
    ):
        cute_export.export_cute_kernel_to_c(
            kernel, args, None, tmp_path / "export", "attn_fixed"
        )


# --- The BF16-KV attention plan's varlen spelling ------------------------------


_VARLEN_PROGRAM = _ATTENTION_PROGRAM_HELPERS + textwrap.dedent(
    r"""
    // argv: the data directory, the pool's declared rows (its flat view's),
    // the sequences of seq_info, then each T. For each T it reads q_T.bin and
    // seq_T.bin (an int32 [S, 5] table: q_start, q_len, col, kv_end and, in
    // row 0, the row stride), launches PREFIX on the contiguous [32, T, 128]
    // query as its [2, 16, T, 128] view, the K and V pools' flat views, the
    // table's columns q_start, q_len, kv_end and col as the strided vectors
    // q_start, q_len, kv_len and kv_base, and seq[0, 4:5] as the row stride,
    // and a zeroed output, and writes out_T.bin.
    int main(int argc, char** argv) {
      if (argc < 5) {
        return 2;
      }
      const std::string dir = argv[1];
      const int64_t pool_rows = atoll(argv[2]), segments = atoll(argv[3]);
      const int64_t hkv = 2, groups = 16, d = 128;
      std::vector<char> k, v;
      if (!read_all(dir + "/k.bin", &k) || !read_all(dir + "/v.bin", &v)) {
        printf("cannot read the pool\n");
        return 1;
      }
      void* d_k = to_device(k);
      void* d_v = to_device(v);
      if (d_k == nullptr || d_v == nullptr) {
        printf("cannot copy the pool\n");
        return 1;
      }
      const int64_t pool_sizes[] = {pool_rows, hkv, d}, pool_strides[] = {hkv * d, d, 1};
      const int64_t column_sizes[] = {segments}, column_strides[] = {5};
      const int64_t one[] = {1};
      for (int i = 4; i < argc; ++i) {
        const int64_t t = atoll(argv[i]);
        const std::string name = std::to_string(t);
        std::vector<char> q, seq;
        if (!read_all(dir + "/q_" + name + ".bin", &q) ||
            !read_all(dir + "/seq_" + name + ".bin", &seq)) {
          printf("T=%lld: cannot read its inputs\n", static_cast<long long>(t));
          return 1;
        }
        void* d_q = to_device(q);
        char* d_seq = static_cast<char*>(to_device(seq));
        void* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_out, q.size()));
        CHECK_CUDA(cudaMemset(d_out, 0, q.size()));
        if (d_q == nullptr || d_seq == nullptr) {
          printf("T=%lld: cannot copy its inputs\n", static_cast<long long>(t));
          return 1;
        }
        const int64_t sizes[] = {hkv, groups, t, d};
        const int64_t strides[] = {groups * t * d, t * d, d, 1};
        const int32_t bf16 = HELION_CUTE_BFLOAT16, i32 = HELION_CUTE_INT32;
        // the columns of the [S, 5] table: q_start 0, q_len 1, kv_len 3, kv_base 2; the row stride at [0, 4]
        helion_cute_tensor tensors[9] = {{d_q, bf16, 4, sizes, strides},
                                         {d_k, bf16, 3, pool_sizes, pool_strides},
                                         {d_v, bf16, 3, pool_sizes, pool_strides},
                                         {d_seq + 0, i32, 1, column_sizes, column_strides},
                                         {d_seq + 4, i32, 1, column_sizes, column_strides},
                                         {d_seq + 12, i32, 1, column_sizes, column_strides},
                                         {d_seq + 8, i32, 1, column_sizes, column_strides},
                                         {d_seq + 16, i32, 1, one, one},
                                         {d_out, bf16, 4, sizes, strides}};
        char error[256] = "";
        if (PREFIX_launch(tensors, 9, nullptr, error, sizeof(error)) != 0) {
          printf("T=%lld: %s\n", static_cast<long long>(t), error);
          return 1;
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<char> out(q.size());
        CHECK_CUDA(cudaMemcpy(out.data(), d_out, out.size(), cudaMemcpyDeviceToHost));
        if (!write_all(dir + "/out_" + name + ".bin", out)) {
          printf("T=%lld: cannot write its output\n", static_cast<long long>(t));
          return 1;
        }
        // a column of another stride is refused
        const int64_t four[] = {4};
        tensors[4].strides = four;
        if (PREFIX_launch(tensors, 9, nullptr, error, sizeof(error)) !=
            HELION_CUTE_BAD_ARGUMENT) {
          printf("T=%lld: a column of stride 4 was not refused\n",
                 static_cast<long long>(t));
          return 1;
        }
        cudaFree(d_q);
        cudaFree(d_seq);
        cudaFree(d_out);
      }
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfFn(not_sm89_sm100_or_sm120, reason="needs SM120, SM100 or SM89 hardware")
@pytest.mark.parametrize(
    ("form", "window", "rows", "pitch"),
    [
        ("segmented", 128, 511, 2),
        ("one_segment", 0, 4096, 1),
        ("segmented", 0, 2048, 16),
    ],
    ids=["segmented_sliding_p2", "one_segment_global_p1", "segmented_global_p16"],
)
def test_the_varlen_bf16_kv_attention_plan_exports_with_seq_info_columns(
    tmp_path: Path, form: str, window: int, rows: int, pitch: int
) -> None:
    """The BF16-KV attention plan's varlen spelling exports by ranges of T
    with a runtime's arguments as they are: the strided columns of its
    [S, 5] seq_info as the position vectors (q_start, q_len, kv_len and
    kv_base, 5 elements apart, 4-byte aligned) and seq_info[0, 4:5] as the
    row stride, over K and V storage declared with 17 columns but laid out
    at a physical pitch P (the rows past rows * P NaN).  Its launches give
    the JIT's bits at every T, through Python and through the C++ launcher,
    and those of the seq_info spelling over the same values declared at
    exactly P columns."""
    if _c_toolchain() is None:
        pytest.skip("needs a host C++ compiler and a CUDA toolkit")
    declared = 17
    fn = (
        bf16_kv_varlen_prefill_attention_one_segment
        if form == "one_segment"
        else bf16_kv_varlen_prefill_attention
    )
    table_fn = (
        bf16_kv_prefill_attention_one_segment
        if form == "one_segment"
        else bf16_kv_prefill_attention
    )
    ring = rows if window else 0
    kernel = helion.kernel(  # pyrefly: ignore[no-matching-overload]
        _tensor_only_attention(tmp_path, fn, window, 0.125, ring),
        backend="cute",
        static_shapes=False,
    )
    table_kernel = helion.kernel(  # pyrefly: ignore[no-matching-overload]
        _tensor_only_attention(tmp_path, table_fn, window, 0.125),
        backend="cute",
        static_shapes=False,
    )
    segments = 2
    exact = cast(
        "tuple[torch.Tensor, torch.Tensor]",
        bf16_kv_attention_args(2, 66, window, rows, columns=pitch, device=DEVICE)[1:3],
    )
    pool = tuple(
        at_physical_pitch(x, declared).view(rows * declared, 2, 128) for x in exact
    )

    def inputs(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        # a query and an [S, 5] seq_info of their own at each T: one sequence
        # in the last column, T positions after 64 earlier ones (past the
        # ring's wrap on a sliding layer)
        q = torch.randn(
            32, t, 128, device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(t)
        )
        seq_info = torch.zeros(segments, 5, dtype=torch.int32, device=DEVICE)
        seq_info[0, :4] = torch.tensor(
            [0, t, pitch - 1, t + 64 + (rows if window else 0)]
        )
        seq_info[:, 4] = pitch
        return q.to(torch.bfloat16), seq_info

    columns = seq_info_columns
    lengths = (100, 511, 512, 1000)
    with sm100_as_sm120():
        q, seq_info = inputs(256)
        example = (q, *pool, *columns(seq_info))
        first = kernel.bind(example).config_spec.default_config()
        second = helion.Config(
            **{
                **first.config,
                "cute_bf16_kv_attn_warps": 8,
                "cute_bf16_kv_attn_tail": 0,
                "cute_bf16_kv_attn_ctas": 1,
            }
        )
        args = cute_export.symbolic_arguments(
            example, ({1: Dim("T", min=2, max=2048)}, *[None] * 7)
        )
        export = cute_export.export_cute_kernel_to_c(
            kernel,
            args,
            [(2, 511, first), (512, None, second)],
            tmp_path / "export",
            f"varlen_{form}",
            # the int32 columns are 4-byte aligned, as columns of a table are
            input_alignment=(16, 16, 16, None, None, None, None, None),
        )
        assert [(t.shape, t.stride) for t in export.tensors] == [
            ((2, 16, None, 128), (None, None, 128, 1)),
            ((rows * declared, 2, 128), (256, 128, 1)),
            ((rows * declared, 2, 128), (256, 128, 1)),
            *(
                [((segments,), (5,))] * 4
                if form == "segmented"
                else [((segments,), (5,))] * 3
            ),
            ((1,), (1,)),
            ((2, 16, None, 128), (None, None, 128, 1)),
        ]
        expected: dict[int, torch.Tensor] = {}
        for t in lengths:
            q, seq_info = inputs(t)
            config = first if t < 512 else second
            call = (q, *pool, *columns(seq_info))
            # the JIT on the runtime's own arguments (the columns of one table)
            expected[t] = kernel.bind(call).compile_config(config)(*call)
            # the seq_info spelling over the values declared at P columns
            table = table_kernel.bind(
                (q, *exact, seq_info[:, :4].contiguous())
            ).compile_config(config)
            assert torch.equal(
                expected[t], table(q, *exact, seq_info[:, :4].contiguous())
            ), t
            out = torch.zeros_like(q)
            launch_tensors = [
                q.view(2, 16, t, 128),
                *pool,
                *columns(seq_info),
                out.view(2, 16, t, 128),
            ]
            if form == "one_segment":
                del launch_tensors[3]  # its launch takes no q_start
            export.launch(*launch_tensors)
            assert torch.equal(out.view(torch.int16), expected[t].view(torch.int16)), t
    if form == "one_segment":
        return  # the C program passes the segmented form's nine tensors
    header = export.write_c_launcher()
    data = tmp_path / "data"
    data.mkdir()
    for t in lengths:
        q, seq_info = inputs(t)
        (data / f"q_{t}.bin").write_bytes(q.view(torch.int16).cpu().numpy().tobytes())
        (data / f"seq_{t}.bin").write_bytes(seq_info.cpu().numpy().tobytes())
    for name, x in zip(("k", "v"), pool, strict=True):
        (data / f"{name}.bin").write_bytes(x.view(torch.int16).cpu().numpy().tobytes())
    output = _build_and_run(
        tmp_path,
        _VARLEN_PROGRAM.replace("PREFIX", f"varlen_{form}"),
        header.parent,
        [launch.object_path for launch in export.launches],
        (str(data), str(rows * declared), str(segments), *map(str, lengths)),
    )
    assert "C_LAUNCHER_OK" in output, output
    for t in lengths:
        got = (data / f"out_{t}.bin").read_bytes()
        assert got == expected[t].view(torch.int16).cpu().numpy().tobytes(), t


# --- Tensors the kernel only reads may overlap ---------------------------------


@helion.kernel(backend="cute", autotune_effort="none", static_shapes=True)
def _prefix_add(k: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # out, an argument the kernel writes, from the first rows of k and v.
    for tile_n, tile_d in hl.tile(out.size()):
        out[tile_n, tile_d] = k[tile_n, tile_d] + v[tile_n, tile_d]
    return out


_OVERLAP_PROGRAM = textwrap.dedent(
    r"""
    #include <cmath>
    #include <cstdio>
    #include <vector>

    #include "interleaved_launch.h"
    #include "longer_launch.h"
    #include "assumed_launch.h"

    #define CHECK_CUDA(call)                                         \
      do {                                                           \
        const cudaError_t status_ = (call);                          \
        if (status_ != cudaSuccess) {                                \
          printf("%s: %s\n", #call, cudaGetErrorString(status_));     \
          return 1;                                                  \
        }                                                            \
      } while (0)

    // out (32 x 64) against the host's sum of k's and v's first 32 rows.
    static int compare(const float* d_out, const std::vector<float>& host,
                       int64_t k_at, int64_t k_row, int64_t v_at, int64_t v_row) {
      std::vector<float> out(32 * 64);
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
      for (int64_t r = 0; r < 32; ++r) {
        for (int64_t c = 0; c < 64; ++c) {
          const float want = host[k_at + r * k_row + c] + host[v_at + r * v_row + c];
          if (!(std::fabs(out[r * 64 + c] - want) <= 1e-5f)) {
            printf("mismatch at %lld, %lld\n", static_cast<long long>(r),
                   static_cast<long long>(c));
            return 1;
          }
        }
      }
      return 0;
    }

    int main() {
      const int32_t f32 = HELION_CUTE_FLOAT32;
      const int64_t out_sizes[] = {32, 64}, out_strides[] = {64, 1};
      char error[256] = "";
      float *d_buffer, *d_out;
      CHECK_CUDA(cudaMalloc(&d_out, 32 * 64 * sizeof(float)));
      std::vector<float> host(128 * 2 * 64);
      for (size_t i = 0; i < host.size(); ++i) {
        host[i] = 0.25f * (i % 37) - 4.0f;
      }
      CHECK_CUDA(cudaMalloc(&d_buffer, host.size() * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(d_buffer, host.data(), host.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
      // k and v interleaved in one buffer, buffer[:96, 0] and buffer[:96, 1]
      // of a [128, 2, 64] buffer: their spans overlap.
      {
        const int64_t sizes[] = {96, 64}, strides[] = {128, 1};
        helion_cute_tensor tensors[3] = {{d_buffer, f32, 2, sizes, strides},
                                         {d_buffer + 64, f32, 2, sizes, strides},
                                         {d_out, f32, 2, out_sizes, out_strides}};
        if (interleaved_launch(tensors, 3, nullptr, error, sizeof(error)) != 0) {
          printf("interleaved: %s\n", error);
          return 1;
        }
        if (compare(d_out, host, 0, 128, 64, 128) != 0) {
          return 1;
        }
        // An output that overlaps an input is still refused.
        tensors[2].data = d_buffer;
        if (interleaved_launch(tensors, 3, nullptr, error, sizeof(error)) !=
            HELION_CUTE_BAD_ARGUMENT) {
          return 1;
        }
        printf("%s\n", error);
      }
      // k declared at 96 rows from the buffer's start and v at row 32: k's
      // declared span runs into v's, while the rows the kernel reads, 0-31 of
      // each, do not.
      {
        const int64_t sizes[] = {96, 64}, strides[] = {64, 1};
        helion_cute_tensor tensors[3] = {{d_buffer, f32, 2, sizes, strides},
                                         {d_buffer + 32 * 64, f32, 2, sizes, strides},
                                         {d_out, f32, 2, out_sizes, out_strides}};
        if (longer_launch(tensors, 3, nullptr, error, sizeof(error)) != 0) {
          printf("longer: %s\n", error);
          return 1;
        }
        if (compare(d_out, host, 0, 64, 32 * 64, 64) != 0) {
          return 1;
        }
      }
      // k declared at 96 rows from the buffer's start but holding 32, the
      // output right after them (rows 32-63, inside k's declared span), v
      // declared at 96 rows from row 64.
      {
        const int64_t sizes[] = {96, 64}, strides[] = {64, 1};
        helion_cute_tensor tensors[3] = {{d_buffer, f32, 2, sizes, strides},
                                         {d_buffer + 64 * 64, f32, 2, sizes, strides},
                                         {d_buffer + 32 * 64, f32, 2, out_sizes, out_strides}};
        // Without the declaration, the output overlaps k's declared span.
        if (longer_launch(tensors, 3, nullptr, error, sizeof(error)) !=
            HELION_CUTE_BAD_ARGUMENT) {
          printf("longer: the overlap was not refused\n");
          return 1;
        }
        printf("%s\n", error);
        // With k declared disjoint, the launch runs.
        if (assumed_launch(tensors, 3, nullptr, error, sizeof(error)) != 0) {
          printf("assumed: %s\n", error);
          return 1;
        }
        if (compare(d_buffer + 32 * 64, host, 0, 64, 64 * 64, 64) != 0) {
          return 1;
        }
        // An output overlapping v, which is not declared disjoint: refused.
        tensors[2].data = d_buffer + 80 * 64;
        if (assumed_launch(tensors, 3, nullptr, error, sizeof(error)) !=
            HELION_CUTE_BAD_ARGUMENT) {
          printf("assumed: the overlap with v was not refused\n");
          return 1;
        }
        printf("%s\n", error);
      }
      printf("C_LAUNCHER_OK\n");
      return 0;
    }
    """
)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_tensors_the_kernel_only_reads_may_overlap(tmp_path: Path) -> None:
    """The export checks a pair of tensors for overlap only where the kernel
    writes one of them: k and v, which it only reads, may overlap, as
    interleaved views of one buffer or as views whose declared spans run into
    each other while the rows read do not; an output that overlaps an input
    is still refused.  A runtime may also declare a view larger than the
    memory behind it and put another tensor in the view's span past that
    memory: an output right after the 32 rows k holds, inside k's declared
    96.  The export refuses that call unless the caller declares k disjoint
    (``assume_disjoint``): then k is in no overlap pair, the call runs and
    gives the sum, and an output overlapping v, not declared, is still
    refused.  So in Python and in a C program on the launchers."""
    interleaved = cute_export.export_cute_kernel_to_c(
        _prefix_add,
        (
            torch.randn(96, 2, 64, device=DEVICE)[:, 0],
            torch.randn(96, 2, 64, device=DEVICE)[:, 1],
            torch.empty(32, 64, device=DEVICE),
        ),
        None,
        tmp_path / "export",
        "interleaved",
    )
    longer = cute_export.export_cute_kernel_to_c(
        _prefix_add,
        (
            torch.randn(96, 64, device=DEVICE),
            torch.randn(96, 64, device=DEVICE),
            torch.empty(32, 64, device=DEVICE),
        ),
        None,
        tmp_path / "export",
        "longer",
    )
    assumed = cute_export.export_cute_kernel_to_c(
        _prefix_add,
        (
            torch.randn(96, 64, device=DEVICE),
            torch.randn(96, 64, device=DEVICE),
            torch.empty(32, 64, device=DEVICE),
        ),
        None,
        tmp_path / "export",
        "assumed",
        assume_disjoint=[0],
    )
    for export in (interleaved, longer):
        # The binding found the arguments apart: out, which the kernel
        # writes, against k and v, and not k against v.
        assert export.disjoint_tensors == ((0, 2), (1, 2))
        assert export.assume_disjoint == ()
    # k declared disjoint: out against v alone.
    assert assumed.assume_disjoint == (0,)
    assert [t.assumed_disjoint for t in assumed.tensors] == [True, False, False]
    assert assumed.disjoint_tensors == ((1, 2),)
    buffer = torch.randn(128, 2, 64, device=DEVICE)
    out = torch.empty(32, 64, device=DEVICE)
    interleaved.launch(buffer[:96, 0], buffer[:96, 1], out)
    torch.testing.assert_close(out, buffer[:32, 0] + buffer[:32, 1])
    with pytest.raises(ValueError, match="arguments 0 and 2 overlap"):
        interleaved.launch(
            buffer[:96, 0], buffer[:96, 1], buffer.view(-1)[: 32 * 64].view(32, 64)
        )
    rows = buffer.view(-1, 64)
    longer.launch(rows[:96], rows[32:128], out)
    torch.testing.assert_close(out, rows[:32] + rows[32:64])
    # The output right after the 32 rows k holds, inside its declared span.
    k, v, in_span = rows[:96], rows[64:160], rows[32:64]
    want = rows[:32] + rows[64:96]
    with pytest.raises(ValueError, match="arguments 0 and 2 overlap"):
        longer.launch(k, v, in_span)
    assumed.launch(k, v, in_span)
    torch.testing.assert_close(in_span, want)
    with pytest.raises(ValueError, match="arguments 1 and 2 overlap"):
        assumed.launch(k, v, rows[80:112])

    for export in (interleaved, longer, assumed):
        export.write_c_launcher()
    output = _build_and_run(
        tmp_path,
        _OVERLAP_PROGRAM,
        tmp_path / "export",
        [export.launches[0].object_path for export in (interleaved, longer, assumed)],
    )
    assert "C_LAUNCHER_OK" in output, output
    assert "longer: tensors 0 and 2 overlap" in output, output
    assert "assumed: tensors 1 and 2 overlap" in output, output
    assert "interleaved: tensors 0 and 2 overlap" in output, output
