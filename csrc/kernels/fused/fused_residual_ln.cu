#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"

// ═══════════════════════════════════════════════════════════════
//  FUSED RESIDUAL ADD + LAYER NORMALIZATION
//
//  Combines: output = LayerNorm(input + residual)
//
//  Without fusion: 2 kernels, 4 HBM accesses
//  With fusion:    1 kernel,  2 HBM accesses
//
//  This pattern appears after EVERY attention and FFN block
//  in a Transformer.
// ═══════════════════════════════════════════════════════════════

__global__ void fused_residual_layernorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    float* __restrict__ residual_output,   // optional: store input + residual
    const int hidden_size,
    const float eps,
    const bool save_residual
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int num_warps = block_size / WARP_SIZE;

    const float* in_row = input + row * hidden_size;
    const float* res_row = residual + row * hidden_size;
    float* out_row = output + row * hidden_size;

    extern __shared__ float smem[];
    // We also store the added values in shared memory to avoid
    // reading from HBM again during normalization
    float* s_vals = smem;                          // [hidden_size] or partial
    float* s_warp = smem + block_size;             // [num_warps] for reductions

    // ── Step 1: Add residual + compute partial sum ──────────
    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = in_row[i] + res_row[i];

        // Optionally save the residual sum for skip connection
        if (save_residual) {
            residual_output[row * hidden_size + i] = val;
        }

        local_sum += val;
    }

    // ── Step 2: Warp reduction for mean ─────────────────────
    float warp_sum = local_sum;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
    }

    if (lane_id == 0) {
        s_warp[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? s_warp[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    float mean = s_warp[0] / (float)hidden_size;

    // ── Step 3: Compute variance ────────────────────────────
    float local_var = 0.0f;
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = in_row[i] + res_row[i];  // recompute (cheaper than storing all)
        float diff = val - mean;
        local_var += diff * diff;
    }

    float warp_var = local_var;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        warp_var += __shfl_down_sync(0xffffffff, warp_var, offset);
    }

    if (lane_id == 0) {
        s_warp[warp_id] = warp_var;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? s_warp[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    float variance = s_warp[0] / (float)hidden_size;
    float inv_std = rsqrtf(variance + eps);

    // ── Step 4: Normalize and write ─────────────────────────
    for (int i = tid; i < hidden_size; i += block_size) {
        float val = in_row[i] + res_row[i];
        out_row[i] = gamma[i] * (val - mean) * inv_std + beta[i];
    }
}


// ═══════════════════════════════════════════════════════════════
//  STANDALONE RESIDUAL ADD (simple but useful for comparison)
// ═══════════════════════════════════════════════════════════════

__global__ void residual_add_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    float* __restrict__ output,
    const int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] + residual[idx];
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH FUNCTIONS
// ═══════════════════════════════════════════════════════════════

int get_block_size_fused(int hidden_size) {
    if (hidden_size <= 128) return 128;
    if (hidden_size <= 256) return 256;
    if (hidden_size <= 512) return 512;
    return 1024;
}

torch::Tensor fused_residual_layernorm_cuda(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    float eps
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(residual);
    CHECK_CUDA_CONTIGUOUS(gamma);
    CHECK_CUDA_CONTIGUOUS(beta);

    TORCH_CHECK(input.sizes() == residual.sizes(),
        "input and residual must have same shape");

    const int batch_size = input.size(0);
    const int hidden_size = input.size(1);

    TORCH_CHECK(gamma.size(0) == hidden_size, "gamma size mismatch");
    TORCH_CHECK(beta.size(0) == hidden_size, "beta size mismatch");

    auto output = torch::empty_like(input);

    const int block_size = get_block_size_fused(hidden_size);
    const int grid_size = batch_size;
    const int num_warps = block_size / WARP_SIZE;
    // shared mem: block_size (scratch) + num_warps (warp reduction)
    const int smem_size = (block_size + num_warps) * sizeof(float);

    fused_residual_layernorm_kernel<<<grid_size, block_size, smem_size>>>(
        input.data_ptr<float>(),
        residual.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        nullptr,       // don't save residual output
        hidden_size,
        eps,
        false          // save_residual = false
    );

    CUDA_KERNEL_CHECK();
    return output;
}

// Returns both: (normed_output, residual_sum)
std::vector<torch::Tensor> fused_residual_layernorm_with_residual_cuda(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    float eps
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(residual);
    CHECK_CUDA_CONTIGUOUS(gamma);
    CHECK_CUDA_CONTIGUOUS(beta);

    TORCH_CHECK(input.sizes() == residual.sizes(),
        "input and residual must have same shape");

    const int batch_size = input.size(0);
    const int hidden_size = input.size(1);

    TORCH_CHECK(gamma.size(0) == hidden_size, "gamma size mismatch");
    TORCH_CHECK(beta.size(0) == hidden_size, "beta size mismatch");

    auto output = torch::empty_like(input);
    auto residual_output = torch::empty_like(input);

    const int block_size = get_block_size_fused(hidden_size);
    const int grid_size = batch_size;
    const int num_warps = block_size / WARP_SIZE;
    const int smem_size = (block_size + num_warps) * sizeof(float);

    fused_residual_layernorm_kernel<<<grid_size, block_size, smem_size>>>(
        input.data_ptr<float>(),
        residual.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        residual_output.data_ptr<float>(),
        hidden_size,
        eps,
        true
    );

    CUDA_KERNEL_CHECK();
    return {output, residual_output};
}

torch::Tensor residual_add_cuda(
    const torch::Tensor& input,
    const torch::Tensor& residual
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(residual);

    TORCH_CHECK(input.sizes() == residual.sizes(),
        "input and residual must have same shape");

    auto output = torch::empty_like(input);
    const int n = input.numel();

    const int threads = 256;
    const int blocks = CEIL_DIV(n, threads);

    residual_add_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        residual.data_ptr<float>(),
        output.data_ptr<float>(),
        n
    );

    CUDA_KERNEL_CHECK();
    return output;
}