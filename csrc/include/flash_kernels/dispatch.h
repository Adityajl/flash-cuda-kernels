#pragma once

#include <torch/extension.h>
#include <stdexcept>

// ── Dtype Dispatch Macro ────────────────────────────────────
// Use this to dispatch to the correct template instantiation
// based on the tensor's dtype at runtime.

#define DISPATCH_FLOAT_TYPES(TYPE, NAME, ...)                         \
    [&] {                                                             \
        switch (TYPE) {                                               \
            case at::ScalarType::Float: {                             \
                using scalar_t = float;                               \
                return __VA_ARGS__();                                  \
            }                                                         \
            case at::ScalarType::Half: {                              \
                using scalar_t = at::Half;                            \
                return __VA_ARGS__();                                  \
            }                                                         \
            case at::ScalarType::BFloat16: {                          \
                using scalar_t = at::BFloat16;                        \
                return __VA_ARGS__();                                  \
            }                                                         \
            default:                                                  \
                throw std::runtime_error(                             \
                    std::string(NAME) +                               \
                    " not implemented for dtype"                       \
                );                                                    \
        }                                                             \
    }()

// ── Tensor Validation Helpers ───────────────────────────────
#define CHECK_CUDA(x) \
    TORCH_CHECK((x).device().is_cuda(), #x " must be a CUDA tensor")

#define CHECK_CONTIGUOUS(x) \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")

#define CHECK_CUDA_CONTIGUOUS(x) \
    CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

#define CHECK_SHAPE(x, ...) \
    TORCH_CHECK(                                                      \
        (x).sizes() == torch::IntArrayRef({__VA_ARGS__}),             \
        #x " has wrong shape. Expected {" #__VA_ARGS__ "}, got ",     \
        (x).sizes()                                                   \
    )

#define CHECK_DTYPE(x, dtype) \
    TORCH_CHECK(                                                      \
        (x).dtype() == (dtype),                                       \
        #x " must have dtype " #dtype                                 \
    )
