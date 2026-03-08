#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>

// ── Error Checking ──────────────────────────────────────────
#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA Error at %s:%d — %s\n",            \
                    __FILE__, __LINE__, cudaGetErrorString(err));      \
            throw std::runtime_error(cudaGetErrorString(err));        \
        }                                                             \
    } while (0)

#define CUDA_KERNEL_CHECK()                                           \
    do {                                                              \
        cudaError_t err = cudaGetLastError();                         \
        if (err != cudaSuccess) {                                     \
            fprintf(stderr, "Kernel launch error at %s:%d — %s\n",   \
                    __FILE__, __LINE__, cudaGetErrorString(err));      \
            throw std::runtime_error(cudaGetErrorString(err));        \
        }                                                             \
    } while (0)

// ── Launch Helpers ──────────────────────────────────────────
#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

// ── Warp Constants ──────────────────────────────────────────
constexpr int WARP_SIZE = 32;

// ── Shared Memory Helpers ───────────────────────────────────
template<typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template<typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = max(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// ── Dtype Size Helper ───────────────────────────────────────
template<typename T>
constexpr int dtype_size() { return sizeof(T); }