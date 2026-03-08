#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"

// ═══════════════════════════════════════════════════════════════
// VECTOR ADD KERNEL — Proof-of-life for the entire pipeline
//
// This is intentionally simple. Its purpose is to verify:
//   1. CUDA compilation works
//   2. pybind11 binding works
//   3. torch::Tensor → raw pointer → kernel → result works
//   4. Error checking infrastructure works
//   5. Test infrastructure works
// ═══════════════════════════════════════════════════════════════

template<typename scalar_t>
__global__ void vector_add_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ c,
    const int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// ── C++ Dispatch Function ───────────────────────────────────
torch::Tensor vector_add_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b
) {
    // Validation
    CHECK_CUDA_CONTIGUOUS(a);
    CHECK_CUDA_CONTIGUOUS(b);
    TORCH_CHECK(a.sizes() == b.sizes(),
        "Tensors must have the same shape");
    TORCH_CHECK(a.dtype() == b.dtype(),
        "Tensors must have the same dtype");

    // Allocate output
    auto c = torch::empty_like(a);
    const int n = a.numel();

    if (n == 0) return c;

    // Launch configuration
    const int threads = 256;
    const int blocks = CEIL_DIV(n, threads);

    // Dispatch based on dtype
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        a.scalar_type(),
        "vector_add_cuda",
        [&] {
            vector_add_kernel<scalar_t><<<blocks, threads>>>(
                a.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(),
                c.data_ptr<scalar_t>(),
                n
            );
        }
    );

    CUDA_KERNEL_CHECK();
    return c;
}