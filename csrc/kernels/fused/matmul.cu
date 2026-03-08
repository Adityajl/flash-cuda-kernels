#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"

// ═══════════════════════════════════════════════════════════════
//  MATRIX MULTIPLICATION
//
//  C = A @ B
//  A: [M, K]
//  B: [K, N]
//  C: [M, N]
//
//  Version 1: Naive
//  Version 2: Tiled with shared memory
//
//  For production, you'd use cuBLAS. But building this teaches
//  tiling, shared memory, and memory coalescing.
// ═══════════════════════════════════════════════════════════════

#define TILE_SIZE 16

// ─── Version 1: Naive ───────────────────────────────────────

__global__ void matmul_naive_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}


// ─── Version 2: Tiled Shared Memory ────────────────────────

__global__ void matmul_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K
) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    const int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        // Load tile of A
        int a_col = t * TILE_SIZE + threadIdx.x;
        if (row < M && a_col < K) {
            tileA[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        } else {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Load tile of B
        int b_row = t * TILE_SIZE + threadIdx.y;
        if (b_row < K && col < N) {
            tileB[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        } else {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Compute partial dot product
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}


// ─── Matmul with bias: C = A @ B + bias ────────────────────

__global__ void matmul_bias_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K
) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    const int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        if (row < M && a_col < K) {
            tileA[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        } else {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        int b_row = t * TILE_SIZE + threadIdx.y;
        if (b_row < K && col < N) {
            tileB[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        } else {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum + bias[col];
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH
// ═══════════════════════════════════════════════════════════════

torch::Tensor matmul_naive_cuda(
    const torch::Tensor& A,
    const torch::Tensor& B
) {
    CHECK_CUDA_CONTIGUOUS(A);
    CHECK_CUDA_CONTIGUOUS(B);
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");

    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    dim3 threads(16, 16);
    dim3 blocks(CEIL_DIV(N, 16), CEIL_DIV(M, 16));

    matmul_naive_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K
    );

    CUDA_KERNEL_CHECK();
    return C;
}

torch::Tensor matmul_tiled_cuda(
    const torch::Tensor& A,
    const torch::Tensor& B
) {
    CHECK_CUDA_CONTIGUOUS(A);
    CHECK_CUDA_CONTIGUOUS(B);
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");

    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks(CEIL_DIV(N, TILE_SIZE), CEIL_DIV(M, TILE_SIZE));

    matmul_tiled_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K
    );

    CUDA_KERNEL_CHECK();
    return C;
}

torch::Tensor matmul_bias_cuda(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& bias
) {
    CHECK_CUDA_CONTIGUOUS(A);
    CHECK_CUDA_CONTIGUOUS(B);
    CHECK_CUDA_CONTIGUOUS(bias);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A, B must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");
    TORCH_CHECK(bias.size(0) == B.size(1), "bias size must match output cols");

    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks(CEIL_DIV(N, TILE_SIZE), CEIL_DIV(M, TILE_SIZE));

    matmul_bias_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K
    );

    CUDA_KERNEL_CHECK();
    return C;
}