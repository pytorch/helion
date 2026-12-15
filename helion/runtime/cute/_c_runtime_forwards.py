"""The CUDA calls of an exported CuTe launch, as C++ source a program builds once.

An object file that the CuTe DSL's ``export_to_c`` writes calls CUDA through
private symbols: ``_cuda*`` for the runtime API, ``_cu*`` for the driver API
and ``cuda_dialect_*`` for its error reporting.  The DSL's wheel defines them
in a static runtime library; :data:`CUDA_RUNTIME_FORWARDS` defines each as a
one-line forward to the public CUDA runtime and driver APIs instead, so a
program that links exported launches (``helion.experimental.cute_export``)
needs only the CUDA toolkit.  The driver entry points are resolved through
the runtime (``cudaGetDriverEntryPointByVersion``), so the program needs no
direct link against ``libcuda`` either.

A program links one copy of the forwards, however many launches it holds:
:func:`helion.experimental.cute_export.build_cuda_runtime_forwards` compiles them
into an archive (C++, so a C program links it with ``-lstdc++``), and the
export refuses an object that calls a symbol the forwards lack.

This is the implementation of :mod:`helion.experimental.cute_export`, the
experimental API that exposes it; its names are not part of Helion's API.
"""

from __future__ import annotations

CUDA_RUNTIME_FORWARDS = """\
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include <mutex>
#include <unordered_map>

extern "C" {

cudaError_t _cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  return cudaDeviceGetAttribute(value, attr, device);
}
cudaError_t _cudaDeviceSynchronize() { return cudaDeviceSynchronize(); }
cudaError_t _cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreate(event);
}
cudaError_t _cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  return cudaEventCreateWithFlags(event, flags);
}
cudaError_t _cudaEventDestroy(cudaEvent_t event) {
  return cudaEventDestroy(event);
}
cudaError_t _cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return cudaEventElapsedTime(ms, start, end);
}
cudaError_t _cudaEventQuery(cudaEvent_t event) { return cudaEventQuery(event); }
cudaError_t _cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return cudaEventRecord(event, stream);
}
cudaError_t _cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream,
                                      unsigned int flags) {
  return cudaEventRecordWithFlags(event, stream, flags);
}
cudaError_t _cudaEventSynchronize(cudaEvent_t event) {
  return cudaEventSynchronize(event);
}
cudaError_t _cudaFree(void* ptr) { return cudaFree(ptr); }
cudaError_t _cudaFreeAsync(void* ptr, cudaStream_t stream) {
  return cudaFreeAsync(ptr, stream);
}
cudaError_t _cudaFreeHost(void* ptr) { return cudaFreeHost(ptr); }
cudaError_t _cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr,
                                  int value) {
  return cudaFuncSetAttribute(func, attr, value);
}
cudaError_t _cudaGetDevice(int* device) { return cudaGetDevice(device); }
cudaError_t _cudaGetDeviceCount(int* count) {
  return cudaGetDeviceCount(count);
}
cudaError_t _cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  return cudaGetDeviceProperties(prop, device);
}
cudaError_t _cudaGetLastError() { return cudaGetLastError(); }
cudaError_t _cudaGraphDestroy(cudaGraph_t graph) {
  return cudaGraphDestroy(graph);
}
cudaError_t _cudaGraphExecDestroy(cudaGraphExec_t exec) {
  return cudaGraphExecDestroy(exec);
}
cudaError_t _cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  return cudaGraphLaunch(exec, stream);
}
cudaError_t _cudaLaunchKernel(const void* func, dim3 grid, dim3 block,
                              void** args, size_t shared_mem,
                              cudaStream_t stream) {
  return cudaLaunchKernel(func, grid, block, args, shared_mem, stream);
}
cudaError_t _cudaLaunchKernelEx(const cudaLaunchConfig_t* config,
                                const void* func, void** args) {
  return cudaLaunchKernelExC(config, func, args);
}
cudaError_t _cudaLibraryGetGlobal(void** ptr, size_t* bytes,
                                  cudaLibrary_t library, const char* name) {
  return cudaLibraryGetGlobal(ptr, bytes, library, name);
}
cudaError_t _cudaLibraryGetKernel(cudaKernel_t* kernel, cudaLibrary_t library,
                                  const char* name) {
  return cudaLibraryGetKernel(kernel, library, name);
}
cudaError_t _cudaLibraryGetKernelCount(unsigned int* count,
                                       cudaLibrary_t library) {
  return cudaLibraryGetKernelCount(count, library);
}
cudaError_t _cudaLibraryLoadData(cudaLibrary_t* library, const void* image,
                                 cudaJitOption* jit_options,
                                 void** jit_option_values,
                                 unsigned int num_jit_options,
                                 cudaLibraryOption* library_options,
                                 void** library_option_values,
                                 unsigned int num_library_options) {
  return cudaLibraryLoadData(library, image, jit_options, jit_option_values,
                             num_jit_options, library_options,
                             library_option_values, num_library_options);
}
cudaError_t _cudaLibraryUnload(cudaLibrary_t library) {
  return cudaLibraryUnload(library);
}
cudaError_t _cudaMalloc(void** ptr, size_t size) {
  return cudaMalloc(ptr, size);
}
cudaError_t _cudaMallocAsync(void** ptr, size_t size, cudaStream_t stream) {
  return cudaMallocAsync(ptr, size, stream);
}
cudaError_t _cudaMallocHost(void** ptr, size_t size) {
  return cudaMallocHost(ptr, size);
}
cudaError_t _cudaMallocManaged(void** ptr, size_t size,
                               unsigned int flags) {
  return cudaMallocManaged(ptr, size, flags);
}
cudaError_t _cudaMemcpy(void* dst, const void* src, size_t count,
                        cudaMemcpyKind kind) {
  return cudaMemcpy(dst, src, count, kind);
}
cudaError_t _cudaMemcpyAsync(void* dst, const void* src, size_t count,
                             cudaMemcpyKind kind, cudaStream_t stream) {
  return cudaMemcpyAsync(dst, src, count, kind, stream);
}
cudaError_t _cudaMemset(void* ptr, int value, size_t count) {
  return cudaMemset(ptr, value, count);
}
cudaError_t _cudaMemsetAsync(void* ptr, int value, size_t count,
                             cudaStream_t stream) {
  return cudaMemsetAsync(ptr, value, count, stream);
}
cudaError_t _cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* num_blocks, const void* func, int block_size, size_t dynamic_smem) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, func,
                                                       block_size, dynamic_smem);
}
cudaError_t _cudaProfilerStart() { return cudaProfilerStart(); }
cudaError_t _cudaProfilerStop() { return cudaProfilerStop(); }
cudaError_t _cudaSetDevice(int device) { return cudaSetDevice(device); }

cudaError_t _cudaGraphAddKernelNode(cudaGraphNode_t* node, cudaGraph_t graph,
                                    const cudaGraphNode_t* dependencies,
                                    size_t num_dependencies,
                                    const cudaKernelNodeParams* params) {
  return cudaGraphAddKernelNode(node, graph, dependencies, num_dependencies,
                                params);
}
cudaError_t _cudaGraphCreate(cudaGraph_t* graph, unsigned int flags) {
  return cudaGraphCreate(graph, flags);
}
cudaError_t _cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph,
                                  unsigned long long flags) {
  return cudaGraphInstantiate(exec, graph, flags);
}
cudaError_t _cudaGraphKernelNodeGetAttribute(cudaGraphNode_t node,
                                             cudaKernelNodeAttrID attr,
                                             cudaKernelNodeAttrValue* value) {
  return cudaGraphKernelNodeGetAttribute(node, attr, value);
}
cudaError_t _cudaGraphKernelNodeSetAttribute(
    cudaGraphNode_t node, cudaKernelNodeAttrID attr,
    const cudaKernelNodeAttrValue* value) {
  return cudaGraphKernelNodeSetAttribute(node, attr, value);
}
cudaError_t _cudaKernelSetAttributeForDevice(cudaKernel_t kernel,
                                             cudaFuncAttribute attr,
                                             int value, int device) {
  return cudaKernelSetAttributeForDevice(kernel, attr, value, device);
}
cudaError_t _cudaMemcpy3D(const cudaMemcpy3DParms* params) {
  return cudaMemcpy3D(params);
}
cudaError_t _cudaMemcpy3DAsync(const cudaMemcpy3DParms* params,
                               cudaStream_t stream) {
  return cudaMemcpy3DAsync(params, stream);
}
cudaError_t _cudaStreamAddCallback(cudaStream_t stream,
                                   cudaStreamCallback_t callback,
                                   void* user_data, unsigned int flags) {
  return cudaStreamAddCallback(stream, callback, user_data, flags);
}
cudaError_t _cudaStreamBeginCapture(cudaStream_t stream,
                                    cudaStreamCaptureMode mode) {
  return cudaStreamBeginCapture(stream, mode);
}
cudaError_t _cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
  return cudaStreamEndCapture(stream, graph);
}
cudaError_t _cudaLibraryGetManaged(void** ptr, size_t* bytes,
                                   cudaLibrary_t library, const char* name) {
  return cudaLibraryGetManaged(ptr, bytes, library, name);
}
cudaError_t _cudaLibraryGetUnifiedFunction(void** ptr, cudaLibrary_t library,
                                           const char* symbol) {
  return cudaLibraryGetUnifiedFunction(ptr, library, symbol);
}
const char* cuda_dialect_get_error_name(cudaError_t error) {
  return cudaGetErrorName(error);
}
void cuda_dialect_print_on_error(cudaError_t error) {
  if (error != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s - %s\\n", cudaGetErrorName(error),
            cudaGetErrorString(error));
  }
}
void cuda_dialect_assert_success(cudaError_t error) {
  if (error != cudaSuccess) {
    fprintf(stderr, "CUDA Dialect Assertion failed on CUDA error: %s - %s\\n",
            cudaGetErrorName(error), cudaGetErrorString(error));
    abort();
  }
}
cudaError_t _cudaStreamCreate(cudaStream_t* stream) {
  return cudaStreamCreate(stream);
}
cudaError_t _cudaStreamDestroy(cudaStream_t stream) {
  return cudaStreamDestroy(stream);
}
cudaError_t _cudaStreamSynchronize(cudaStream_t stream) {
  return cudaStreamSynchronize(stream);
}
cudaError_t _cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                                 unsigned int flags) {
  return cudaStreamWaitEvent(stream, event, flags);
}

} // extern "C"

namespace {
void* driver_symbol(const char* name) {
  static std::mutex mutex;
  static std::unordered_map<const char*, void*> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  void* fn = nullptr;
  // 12080: the CUDA 12.8 driver API version the CuTe DSL runtime targets.
  enum cudaDriverEntryPointQueryResult result;
  if (cudaGetDriverEntryPointByVersion(name, &fn, 12080, cudaEnableDefault,
                                       &result) != cudaSuccess
      || result != cudaDriverEntryPointSuccess) {
    return nullptr;
  }
  cache[name] = fn;
  return fn;
}

template <typename Fn, typename... Args>
CUresult call_driver(const char* name, Args... args) {
  void* fn = driver_symbol(name);
  if (fn == nullptr) {
    return CUDA_ERROR_UNKNOWN;
  }
  return reinterpret_cast<Fn>(fn)(args...);
}
} // namespace

extern "C" {

CUresult _cuDeviceGet(CUdevice* device, int ordinal) {
  using Fn = CUresult (*)(CUdevice*, int);
  return call_driver<Fn>("cuDeviceGet", device, ordinal);
}
CUresult _cuEventCreate(CUevent* event, unsigned int flags) {
  using Fn = CUresult (*)(CUevent*, unsigned int);
  return call_driver<Fn>("cuEventCreate", event, flags);
}
CUresult _cuEventDestroy_v2(CUevent event) {
  using Fn = CUresult (*)(CUevent);
  // The driver's entry point query takes a function's name without its
  // version suffix and returns the version of the API version it is asked.
  return call_driver<Fn>("cuEventDestroy", event);
}
CUresult _cuEventElapsedTime_v2(float* ms, CUevent start, CUevent end) {
  using Fn = CUresult (*)(float*, CUevent, CUevent);
  return call_driver<Fn>("cuEventElapsedTime", ms, start, end);
}
CUresult _cuEventQuery(CUevent event) {
  using Fn = CUresult (*)(CUevent);
  return call_driver<Fn>("cuEventQuery", event);
}
CUresult _cuEventRecord(CUevent event, CUstream stream) {
  using Fn = CUresult (*)(CUevent, CUstream);
  return call_driver<Fn>("cuEventRecord", event, stream);
}
CUresult _cuEventRecordWithFlags(CUevent event, CUstream stream,
                                 unsigned int flags) {
  using Fn = CUresult (*)(CUevent, CUstream, unsigned int);
  return call_driver<Fn>("cuEventRecordWithFlags", event, stream, flags);
}
CUresult _cuEventSynchronize(CUevent event) {
  using Fn = CUresult (*)(CUevent);
  return call_driver<Fn>("cuEventSynchronize", event);
}
CUresult _cuKernelGetAttribute(int* value, CUfunction_attribute attr,
                               CUfunction function, CUdevice device) {
  using Fn = CUresult (*)(int*, CUfunction_attribute, CUfunction, CUdevice);
  return call_driver<Fn>("cuKernelGetAttribute", value, attr, function, device);
}
CUresult _cuLibraryGetGlobal(CUdeviceptr* ptr, size_t* bytes,
                             CUlibrary library, const char* name) {
  using Fn = CUresult (*)(CUdeviceptr*, size_t*, CUlibrary, const char*);
  return call_driver<Fn>("cuLibraryGetGlobal", ptr, bytes, library, name);
}
CUresult _cuLibraryGetKernelCount(unsigned int* count, CUlibrary library) {
  using Fn = CUresult (*)(unsigned int*, CUlibrary);
  return call_driver<Fn>("cuLibraryGetKernelCount", count, library);
}
CUresult _cuLibraryUnload(CUlibrary library) {
  using Fn = CUresult (*)(CUlibrary);
  return call_driver<Fn>("cuLibraryUnload", library);
}
CUresult _cuLibraryGetManaged(CUdeviceptr* ptr, size_t* bytes,
                              CUlibrary library, const char* name) {
  using Fn = CUresult (*)(CUdeviceptr*, size_t*, CUlibrary, const char*);
  return call_driver<Fn>("cuLibraryGetManaged", ptr, bytes, library, name);
}
CUresult _cuLibraryGetUnifiedFunction(void** ptr, CUlibrary library,
                                      const char* symbol) {
  using Fn = CUresult (*)(void**, CUlibrary, const char*);
  return call_driver<Fn>("cuLibraryGetUnifiedFunction", ptr, library, symbol);
}
CUresult _cuTensorMapEncodeTiled(
    CUtensorMap* tensor_map, CUtensorMapDataType data_type,
    cuuint32_t tensor_rank, void* global_address,
    const cuuint64_t* global_dim, const cuuint64_t* global_strides,
    const cuuint32_t* box_dim, const cuuint32_t* element_strides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promotion, CUtensorMapFloatOOBfill oob_fill) {
  using Fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                          const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*,
                          CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  return call_driver<Fn>("cuTensorMapEncodeTiled", tensor_map, data_type,
                         tensor_rank, global_address, global_dim,
                         global_strides, box_dim, element_strides, interleave,
                         swizzle, l2_promotion, oob_fill);
}

} // extern "C"
"""
