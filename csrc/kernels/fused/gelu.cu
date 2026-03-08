#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"
#include <math.h>

// ═══════════════════════════════════════════════════════════════
//  GELU ACTIVATION
//
//  GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//
//  This is the "tanh approximation" used in GPT-2, BERT, etc.
// ═══════════════════════════════════════════════════════════════

__global__ void gelu_forward_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float x = input[idx];
        // sqrt(2/pi) = 0.7978845608
        float cube = x * x * x;
        float inner = 0.7978845608f * (x + 0.044715f * cube);
        float tanh_val = tanhf(inner);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

// ── Vectorized version: process 4 floats per thread ─────────
__global__ void gelu_forward_vec4_kernel(
    const float4* __restrict__ input,
    float4* __restrict__ output,
    const int n4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n4) {
        float4 in = input[idx];
        float4 out;

        // Process 4 elements
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float x = reinterpret_cast<float*>(&in)[i];
            float cube = x * x * x;
            float inner = 0.7978845608f * (x + 0.044715f * cube);
            reinterpret_cast<float*>(&out)[i] = 0.5f * x * (1.0f + tanhf(inner));
        }

        output[idx] = out;
    }
}

// ── C++ Dispatch ────────────────────────────────────────────
torch::Tensor gelu_forward_cuda(
    const torch::Tensor& input
) {
    CHECK_CUDA_CONTIGUOUS(input);

    auto output = torch::empty_like(input);
    const int n = input.numel();

    if (n == 0) return output;

    const int threads = 256;

    // Use vectorized kernel if size is divisible by 4
    if (n % 4 == 0) {
        const int n4 = n / 4;
        const int blocks = CEIL_DIV(n4, threads);

        gelu_forward_vec4_kernel<<<blocks, threads>>>(
            reinterpret_cast<const float4*>(input.data_ptr<float>()),
            reinterpret_cast<float4*>(output.data_ptr<float>()),
            n4
        );
    } else {
        const int blocks = CEIL_DIV(n, threads);

        gelu_forward_kernel<<<blocks, threads>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            n
        );
    }

    CUDA_KERNEL_CHECK();
    return output;
}