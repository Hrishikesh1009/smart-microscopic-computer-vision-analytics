#pragma once
// Minimal host stand-in for the parts of the CUDA runtime the engine uses.
// Only for NEA_CUDA_EMULATE builds: it checks kernel logic, not GPU behaviour.
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#define __global__
#define __device__
#define __host__

struct NeaDim3 { unsigned x = 0, y = 0, z = 0; };
inline thread_local NeaDim3 blockIdx, blockDim, threadIdx;

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
enum cudaLimit { cudaLimitStackSize };

template <class T>
cudaError_t cudaMalloc(T** p, std::size_t n) {
    *p = static_cast<T*>(std::malloc(n));
    return *p ? cudaSuccess : 1;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t) { return "emulated CUDA error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit, std::size_t) { return cudaSuccess; }
