#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"
#include <float.h>

// ═══════════════════════════════════════════════════════════════
//  FUSED CROSS-ENTROPY LOSS
//
//  Combines: log_softmax + nll_loss in one kernel
//  Avoids materializing the full softmax output
//
//  Input:  logits [batch, vocab_size]
//  Target: labels [batch] (integer class indices)
//  Output: loss (scalar)
// ═══════════════════════════════════════════════════════════════

__global__ void cross_entropy_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ losses,
    const int batch_size,
    const int vocab_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    if (row >= batch_size) return;

    const float* logit_row = logits + row * vocab_size;
    const int target = targets[row];

    extern __shared__ float smem[];

    // Step 1: Find max
    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab_size; i += block_size) {
        local_max = fmaxf(local_max, logit_row[i]);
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

    // Step 2: Compute log(sum(exp))
    float local_sum = 0.0f;
    for (int i = tid; i < vocab_size; i += block_size) {
        local_sum += expf(logit_row[i] - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float log_sum_exp = logf(smem[0]) + row_max;

    // Step 3: loss = log_sum_exp - logit[target]
    if (tid == 0) {
        losses[row] = log_sum_exp - logit_row[target];
    }
}


// ── C++ Dispatch ────────────────────────────────────────────

torch::Tensor cross_entropy_cuda(
    const torch::Tensor& logits,
    const torch::Tensor& targets
) {
    CHECK_CUDA_CONTIGUOUS(logits);
    CHECK_CUDA_CONTIGUOUS(targets);

    TORCH_CHECK(logits.dim() == 2, "logits must be [batch, vocab_size]");
    TORCH_CHECK(targets.dim() == 1, "targets must be [batch]");
    TORCH_CHECK(logits.size(0) == targets.size(0), "batch size mismatch");

    const int batch_size = logits.size(0);
    const int vocab_size = logits.size(1);

    auto losses = torch::empty({batch_size}, logits.options());

    const int threads = 256;
    const int smem_size = threads * sizeof(float);

    cross_entropy_kernel<<<batch_size, threads, smem_size>>>(
        logits.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        losses.data_ptr<float>(),
        batch_size,
        vocab_size
    );

    CUDA_KERNEL_CHECK();

    // Return mean loss
    return losses.mean();
}