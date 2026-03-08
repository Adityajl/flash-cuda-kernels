"""
flash-kernels: Custom CUDA kernels for Transformer operations.
Complete library: LayerNorm, GELU, Softmax, RoPE, Flash Attention,
MatMul, Cross-Entropy, and fused variants.
"""

__version__ = "0.1.0"

try:
    from flash_kernels._C import (
        vector_add,
        layernorm_naive, layernorm_smem, layernorm_warp,
        gelu_forward,
        fused_residual_layernorm, fused_residual_layernorm_with_residual, residual_add,
        fused_bias_gelu,
        softmax_naive, softmax_smem, softmax_online, softmax_causal,
        rope_precompute_freqs, rope_forward, rope_forward_qk,
        attention_naive, flash_attention_forward, flash_attention,
        matmul_naive, matmul_tiled, matmul_bias,
        cross_entropy,
    )
    _CUDA_AVAILABLE = True
except Exception:
    _CUDA_AVAILABLE = False

__all__ = [
    "vector_add",
    "layernorm_naive", "layernorm_smem", "layernorm_warp",
    "gelu_forward",
    "fused_residual_layernorm", "fused_residual_layernorm_with_residual", "residual_add",
    "fused_bias_gelu",
    "softmax_naive", "softmax_smem", "softmax_online", "softmax_causal",
    "rope_precompute_freqs", "rope_forward", "rope_forward_qk",
    "attention_naive", "flash_attention_forward", "flash_attention",
    "matmul_naive", "matmul_tiled", "matmul_bias",
    "cross_entropy",
]

def is_built():
    return _CUDA_AVAILABLE