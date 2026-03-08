#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"

// ═══════════════════════════════════════════════════════════════
//  FUSED BIAS + GELU
//
//  Combines: output = GELU(input + bias)
//
//  This pattern appears in the FFN block:
//    x = Linear(x)     → produces input
//    x = GELU(x + bias) → this fused kernel
//    x = Linear(x)
//
//  Without fusion: 2 kernels (bias add + GELU)
//  With fusion:    1 kernel
// ═══════════════════════════════════════════════════════════════

__device__ __forceinline__ float gelu_func(float x) {
    float cube = x * x * x;
    float inner = 0.7978845608f * (x + 0.044715f * cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void fused_bias_gelu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const int rows,
    const int cols
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;

    if (idx < total) {
        const int col = idx % cols;
        float val = input[idx] + bias[col];
        output[idx] = gelu_func(val);
    }
}

// ── Vectorized version ──────────────────────────────────────
__global__ void fused_bias_gelu_vec4_kernel(
    const float4* __restrict__ input,
    const float* __restrict__ bias,
    float4* __restrict__ output,
    const int rows,
    const int cols,
    const int total4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total4) {
        float4 in = input[idx];
        float4 out;

        // Figure out which columns these 4 elements belong to
        const int base_col = (idx * 4) % cols;

        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float x = reinterpret_cast<float*>(&in)[i];
            int col = (base_col + i) % cols;
            x += bias[col];
            reinterpret_cast<float*>(&out)[i] = gelu_func(x);
        }

        output[idx] = out;
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH
// ═══════════════════════════════════════════════════════════════

torch::Tensor fused_bias_gelu_cuda(
    const torch::Tensor& input,
    const torch::Tensor& bias
) {
    CHECK_CUDA_CONTIGUOUS(input);
    CHECK_CUDA_CONTIGUOUS(bias);

    TORCH_CHECK(input.dim() == 2, "input must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(input.size(1) == bias.size(0),
        "bias size must match input columns");

    const int rows = input.size(0);
    const int cols = input.size(1);
    const int total = rows * cols;

    auto output = torch::empty_like(input);

    const int threads = 256;

    // Use vectorized if aligned
    if (total % 4 == 0 && cols % 4 == 0) {
        const int total4 = total / 4;
        const int blocks = CEIL_DIV(total4, threads);

        fused_bias_gelu_vec4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const float4*>(input.data_ptr<float>()),
            bias.data_ptr<float>(),
            reinterpret_cast<float4*>(output.data_ptr<float>()),
            rows,
            cols,
            total4
        );
    } else {
        const int blocks = CEIL_DIV(total, threads);

        fused_bias_gelu_kernel<<<blocks, threads>>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            rows,
            cols
        );
    }

    CUDA_KERNEL_CHECK();
    return output;
}