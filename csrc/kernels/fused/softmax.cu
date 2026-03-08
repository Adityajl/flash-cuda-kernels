#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"
#include <float.h>

// ═══════════════════════════════════════════════════════════════
//  SOFTMAX — 3 Implementations
//
//  For each row:
//    1. Find max (numerical stability)
//    2. Subtract max, compute exp
//    3. Sum all exp values
//    4. Divide each by sum
//
//  Version 1: Naive     — one thread per row
//  Version 2: Shared    — block-parallel reduction
//  Version 3: Online    — single pass (Milakov & Gimelshein algorithm)
// ═══════════════════════════════════════════════════════════════


// ─── VERSION 1: Naive ───────────────────────────────────────

__global__ void softmax_naive_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int rows,
    const int cols
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows) {
        const float* in_row = input + row * cols;
        float* out_row = output + row * cols;

        // Step 1: Find max
        float max_val = -FLT_MAX;
        for (int i = 0; i < cols; i++) {
            max_val = fmaxf(max_val, in_row[i]);
        }

        // Step 2: Compute exp(x - max) and sum
        float sum = 0.0f;
        for (int i = 0; i < cols; i++) {
            float val = expf(in_row[i] - max_val);
            out_row[i] = val;
            sum += val;
        }

        // Step 3: Normalize
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < cols; i++) {
            out_row[i] *= inv_sum;
        }
    }
}


// ─── VERSION 2: Shared Memory Parallel ──────────────────────

__global__ void softmax_smem_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int cols
) {
    // One block per row
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const float* in_row = input + row * cols;
    float* out_row = output + row * cols;

    extern __shared__ float smem[];

    // ── Step 1: Find max ────────────────────────────────────
    float local_max = -FLT_MAX;
    for (int i = tid; i < cols; i += block_size) {
        local_max = fmaxf(local_max, in_row[i]);
    }
    smem[tid] = local_max;
    __syncthreads();

    // Tree reduction for max
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    // ── Step 2: Compute exp and sum ─────────────────────────
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += block_size) {
        float val = expf(in_row[i] - row_max);
        out_row[i] = val;
        local_sum += val;
    }
    smem[tid] = local_sum;
    __syncthreads();

    // Tree reduction for sum
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float row_sum = smem[0];
    __syncthreads();

    // ── Step 3: Normalize ───────────────────────────────────
    float inv_sum = 1.0f / row_sum;
    for (int i = tid; i < cols; i += block_size) {
        out_row[i] *= inv_sum;
    }
}


// ─── VERSION 3: Online Softmax (Warp Shuffle) ──────────────
//
// Computes max AND sum in a single pass using online algorithm:
//   For each new element x:
//     new_max = max(old_max, x)
//     sum = sum * exp(old_max - new_max) + exp(x - new_max)
//
// This reduces HBM reads from 3 passes to 2 passes

__global__ void softmax_online_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int cols
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int num_warps = block_size / WARP_SIZE;

    const float* in_row = input + row * cols;
    float* out_row = output + row * cols;

    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + num_warps;

    // ── Step 1: Online max + sum in single pass ─────────────
    float local_max = -FLT_MAX;
    float local_sum = 0.0f;

    for (int i = tid; i < cols; i += block_size) {
        float val = in_row[i];
        float old_max = local_max;
        local_max = fmaxf(local_max, val);
        // Rescale previous sum when max changes
        local_sum = local_sum * expf(old_max - local_max) + expf(val - local_max);
    }

    // ── Step 2: Warp-level reduction of (max, sum) pairs ────
    // Need to reduce both max and sum together correctly
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_max = __shfl_down_sync(0xffffffff, local_max, offset);
        float other_sum = __shfl_down_sync(0xffffffff, local_sum, offset);

        float new_max = fmaxf(local_max, other_max);
        local_sum = local_sum * expf(local_max - new_max) +
                    other_sum * expf(other_max - new_max);
        local_max = new_max;
    }

    // Lane 0 of each warp writes to shared memory
    if (lane_id == 0) {
        s_max[warp_id] = local_max;
        s_sum[warp_id] = local_sum;
    }
    __syncthreads();

    // ── Step 3: First warp reduces across warps ─────────────
    if (warp_id == 0) {
        float w_max = (lane_id < num_warps) ? s_max[lane_id] : -FLT_MAX;
        float w_sum = (lane_id < num_warps) ? s_sum[lane_id] : 0.0f;

        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            float other_max = __shfl_down_sync(0xffffffff, w_max, offset);
            float other_sum = __shfl_down_sync(0xffffffff, w_sum, offset);

            float new_max = fmaxf(w_max, other_max);
            w_sum = w_sum * expf(w_max - new_max) +
                    other_sum * expf(other_max - new_max);
            w_max = new_max;
        }

        if (lane_id == 0) {
            s_max[0] = w_max;
            s_sum[0] = w_sum;
        }
    }
    __syncthreads();

    float row_max = s_max[0];
    float row_sum = s_sum[0];
    float inv_sum = 1.0f / row_sum;

    // ── Step 4: Compute final output ────────────────────────
    for (int i = tid; i < cols; i += block_size) {
        out_row[i] = expf(in_row[i] - row_max) * inv_sum;
    }
}


// ─── CAUSAL SOFTMAX (for autoregressive models) ────────────
// Masks future positions: position i can only attend to j <= i

__global__ void softmax_causal_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int seq_len,
    const int cols
) {
    // Each block handles one row
    // Row index also tells us which query position this is
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    // For causal masking: row within the sequence
    // row = batch_idx * seq_len + query_pos
    const int query_pos = row % seq_len;

    const float* in_row = input + row * cols;
    float* out_row = output + row * cols;

    extern __shared__ float smem[];

    // ── Step 1: Find max (only for valid positions) ─────────
    float local_max = -FLT_MAX;
    for (int i = tid; i < cols; i += block_size) {
        if (i <= query_pos) {
            local_max = fmaxf(local_max, in_row[i]);
        }
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    // ── Step 2: Exp and sum (masked) ────────────────────────
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += block_size) {
        if (i <= query_pos) {
            float val = expf(in_row[i] - row_max);
            out_row[i] = val;
            local_sum += val;
        } else {
            out_row[i] = 0.0f;  // Masked positions = 0
        }
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float row_sum = smem[0];
    __syncthreads();

    // ── Step 3: Normalize ───────────────────────────────────
    float inv_sum = 1.0f / row_sum;
    for (int i = tid; i < cols; i += block_size) {
        if (i <= query_pos) {
            out_row[i] *= inv_sum;
        }
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH
// ═══════════════════════════════════════════════════════════════

int get_softmax_block_size(int cols) {
    if (cols <= 128) return 128;
    if (cols <= 256) return 256;
    if (cols <= 512) return 512;
    return 1024;
}

torch::Tensor softmax_naive_cuda(
    const torch::Tensor& input
) {
    CHECK_CUDA_CONTIGUOUS(input);
    TORCH_CHECK(input.dim() == 2, "input must be 2D");

    const int rows = input.size(0);
    const int cols = input.size(1);

    auto output = torch::empty_like(input);

    const int threads = 256;
    const int blocks = CEIL_DIV(rows, threads);

    softmax_naive_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        rows,
        cols
    );

    CUDA_KERNEL_CHECK();
    return output;
}

torch::Tensor softmax_smem_cuda(
    const torch::Tensor& input
) {
    CHECK_CUDA_CONTIGUOUS(input);
    TORCH_CHECK(input.dim() == 2, "input must be 2D");

    const int rows = input.size(0);
    const int cols = input.size(1);

    auto output = torch::empty_like(input);

    const int block_size = get_softmax_block_size(cols);
    const int smem_size = block_size * sizeof(float);

    softmax_smem_kernel<<<rows, block_size, smem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        cols
    );

    CUDA_KERNEL_CHECK();
    return output;
}

torch::Tensor softmax_online_cuda(
    const torch::Tensor& input
) {
    CHECK_CUDA_CONTIGUOUS(input);
    TORCH_CHECK(input.dim() == 2, "input must be 2D");

    const int rows = input.size(0);
    const int cols = input.size(1);

    auto output = torch::empty_like(input);

    const int block_size = get_softmax_block_size(cols);
    const int num_warps = block_size / WARP_SIZE;
    const int smem_size = 2 * num_warps * sizeof(float);

    softmax_online_kernel<<<rows, block_size, smem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        cols
    );

    CUDA_KERNEL_CHECK();
    return output;
}

torch::Tensor softmax_causal_cuda(
    const torch::Tensor& input,
    int seq_len
) {
    CHECK_CUDA_CONTIGUOUS(input);
    TORCH_CHECK(input.dim() == 2, "input must be 2D");

    const int rows = input.size(0);
    const int cols = input.size(1);

    TORCH_CHECK(cols <= seq_len, "cols must be <= seq_len for causal mask");

    auto output = torch::empty_like(input);

    const int block_size = get_softmax_block_size(cols);
    const int smem_size = block_size * sizeof(float);

    softmax_causal_kernel<<<rows, block_size, smem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        seq_len,
        cols
    );

    CUDA_KERNEL_CHECK();
    return output;
}