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

import pytest
import sympy
import torch
from torch.export import Dim

import helion
from helion._compiler.cute.dtypes import CUTLASS_DTYPE_NAME
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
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


# --- Programs on the launchers of real exports -------------------------------


def _c_toolchain() -> tuple[str, Path] | None:
    from torch.utils.cpp_extension import CUDA_HOME

    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None or CUDA_HOME is None:
        return None
    return compiler, Path(CUDA_HOME)


def _build_and_run(
    tmp_path: Path, source: str, include: Path, objects: list[Path]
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
        [str(tmp_path / "program")], capture_output=True, text=True, timeout=120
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
