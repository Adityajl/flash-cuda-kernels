#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"

// ═══════════════════════════════════════════════════════════════
//  LAYER NORMALIZATION — 3 Implementations
//
//  Version 1: Naive         — one thread per row
//  Version 2: Shared Memory — block-parallel reduction
//  Version 3: Warp Shuffle  — fastest
// ═══════════════════════════════════════════════════════════════


// ─── VERSION 1: Naive ───────────────────────────────────────

__global__ void layernorm_naive_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    const int hidden_size,
    const float eps
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    const float* in_row = input + row * hidden_size;
    float* out_row = output + row * hidden_size;

    float sum = 0.0f;
    for (int i = 0; i < hidden_size; i++) {
        sum += in_row[i];
    }
    float mean = sum / (float)hidden_size;

    float var_sum = 0.0f;
    for (int i = 0; i < hidden_size; i++) {
        float diff = in_row[i] - mean;
        var_sum += diff * diff;
    }
    float variance = var_sum / (float)hidden_size;

    float inv_std = rsqrtf(variance + eps);
    for (int i = 0; i < hidden_size; i++) {
        out_row[i] = gamma[i] * (in_row[i] - mean) * inv_std + beta[i];
    }
}


// ─── VERSION 2: Shared Memory Reduction ─────────────────────

__global__ void layernorm_smem_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    const int hidden_size,
    const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const float* in_row = input + row * hidden_size;
    float* out_row = output + row * hidden_size;

    extern __shared__ float smem[];
    float* s_sum = smem;
    float* s_var = smem + block_size;

    // Each thread sums its portion
    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        local_sum += in_row[i];
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    // Tree reduction for mean
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)hidden_size;
    __syncthreads();

    // Each thread computes its portion of variance
    float local_var = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float diff = in_row[i] - mean;
        local_var += diff * diff;
    }
    s_var[tid] = local_var;
    __syncthreads();

    // Tree reduction for variance
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_var[tid] += s_var[tid + stride];
        }
        __syncthreads();
    }
    float variance = s_var[0] / (float)hidden_size;
    float inv_std = rsqrtf(variance + eps);

    // Normalize and write output
    for (int i = tid; i < hidden_size; i += block_size) {
        out_row[i] = gamma[i] * (in_row[i] - mean) * inv_std + beta[i];
    }
}


// ─── VERSION 3: Warp Shuffle Reduction ──────────────────────

__global__ void layernorm_warp_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    const int hidden_size,
    const float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int num_warps = block_size / WARP_SIZE;

    const float* in_row = input + row * hidden_size;
    float* out_row = output + row * hidden_size;

    extern __shared__ float smem[];

    // Step 1: Each thread accumulates its elements
    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        local_sum += in_row[i];
    }

    // Step 2: Warp-level reduction
    float warp_sum = local_sum;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
    }

    if (lane_id == 0) {
        smem[warp_id] = warp_sum;
    }
    __syncthreads();

    // Step 3: First warp reduces across all warps
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    float mean = smem[0] / (float)hidden_size;

    // Step 4: Compute variance
    float local_var = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float diff = in_row[i] - mean;
        local_var += diff * diff;
    }

    float warp_var = local_var;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        warp_var += __shfl_down_sync(0xffffffff, warp_var, offset);
    }

    if (lane_id == 0) {
        smem[warp_id] = warp_var;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    float variance = smem[0] / (float)hidden_size;
    float inv_std = rsqrtf(variance + eps);

    // Step 5: Normalize and write
    for (int i = tid; i < hidden_size; i += block_size) {
        out_row[i] = gamma[i] * (in_row[i] - mean) * inv_std + beta[i];
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH FUNCTIONS
// ═══════════════════════════════════════════════════════════════

int get_block_size(int hidden_size) {
    if (hidden_size <= 128) return 128;
    if (hidden_size <= 256) return 256;
    if (hidden_size <= 512) return 512;
    return 1024;
}

torch::Tensor layernorm_naive_cuda(
    const torch::Tensor& input,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    float eps
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(gamma);
    CHECK_CUDA_CONTIGUOUS(beta);

    const int batch_size = input.size(0);
    const int hidden_size = input.size(1);

    TORCH_CHECK(gamma.size(0) == hidden_size, "gamma size mismatch");
    TORCH_CHECK(beta.size(0) == hidden_size, "beta size mismatch");

    auto output = torch::empty_like(input);

    const int threads = 256;
    const int blocks = CEIL_DIV(batch_size, threads);

    layernorm_naive_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        hidden_size,
        eps
    );

    CUDA_KERNEL_CHECK();
    return output;
}

torch::Tensor layernorm_smem_cuda(
    const torch::Tensor& input,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    float eps
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(gamma);
    CHECK_CUDA_CONTIGUOUS(beta);

    const int batch_size = input.size(0);
    const int hidden_size = input.size(1);

    TORCH_CHECK(gamma.size(0) == hidden_size, "gamma size mismatch");
    TORCH_CHECK(beta.size(0) == hidden_size, "beta size mismatch");

    auto output = torch::empty_like(input);

    const int block_size = get_block_size(hidden_size);
    const int grid_size = batch_size;
    const int smem_size = 2 * block_size * sizeof(float);

    layernorm_smem_kernel<<<grid_size, block_size, smem_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        hidden_size,
        eps
    );

    CUDA_KERNEL_CHECK();
    return output;
}

torch::Tensor layernorm_warp_cuda(
    const torch::Tensor& input,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    float eps
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(gamma);
    CHECK_CUDA_CONTIGUOUS(beta);

    const int batch_size = input.size(0);
    const int hidden_size = input.size(1);

    TORCH_CHECK(gamma.size(0) == hidden_size, "gamma size mismatch");
    TORCH_CHECK(beta.size(0) == hidden_size, "beta size mismatch");

    auto output = torch::empty_like(input);

    const int block_size = get_block_size(hidden_size);
    const int grid_size = batch_size;
    const int num_warps = block_size / WARP_SIZE;
    const int smem_size = num_warps * sizeof(float);

    layernorm_warp_kernel<<<grid_size, block_size, smem_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        hidden_size,
        eps
    );

    CUDA_KERNEL_CHECK();
    return output;
}