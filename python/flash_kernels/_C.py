try:
    from flash_kernels import _flash_kernels_C

    vector_add = _flash_kernels_C.vector_add
    layernorm_naive = _flash_kernels_C.layernorm_naive
    layernorm_smem = _flash_kernels_C.layernorm_smem
    layernorm_warp = _flash_kernels_C.layernorm_warp
    gelu_forward = _flash_kernels_C.gelu_forward
    fused_residual_layernorm = _flash_kernels_C.fused_residual_layernorm
    fused_residual_layernorm_with_residual = _flash_kernels_C.fused_residual_layernorm_with_residual
    residual_add = _flash_kernels_C.residual_add
    fused_bias_gelu = _flash_kernels_C.fused_bias_gelu
    softmax_naive = _flash_kernels_C.softmax_naive
    softmax_smem = _flash_kernels_C.softmax_smem
    softmax_online = _flash_kernels_C.softmax_online
    softmax_causal = _flash_kernels_C.softmax_causal
    rope_precompute_freqs = _flash_kernels_C.rope_precompute_freqs
    rope_forward = _flash_kernels_C.rope_forward
    rope_forward_qk = _flash_kernels_C.rope_forward_qk
    attention_naive = _flash_kernels_C.attention_naive
    flash_attention_forward = _flash_kernels_C.flash_attention_forward
    flash_attention = _flash_kernels_C.flash_attention
    matmul_naive = _flash_kernels_C.matmul_naive
    matmul_tiled = _flash_kernels_C.matmul_tiled
    matmul_bias = _flash_kernels_C.matmul_bias
    cross_entropy = _flash_kernels_C.cross_entropy

    _CUDA_AVAILABLE = True

except ImportError as e:
    _import_error = e
    _CUDA_AVAILABLE = False

    def _not_built(*args, **kwargs):
        raise RuntimeError(f"CUDA extension not built.\nError: {_import_error}")

    vector_add = _not_built
    layernorm_naive = _not_built
    layernorm_smem = _not_built
    layernorm_warp = _not_built
    gelu_forward = _not_built
    fused_residual_layernorm = _not_built
    fused_residual_layernorm_with_residual = _not_built
    residual_add = _not_built
    fused_bias_gelu = _not_built
    softmax_naive = _not_built
    softmax_smem = _not_built
    softmax_online = _not_built
    softmax_causal = _not_built
    rope_precompute_freqs = _not_built
    rope_forward = _not_built
    rope_forward_qk = _not_built
    attention_naive = _not_built
    flash_attention_forward = _not_built
    flash_attention = _not_built
    matmul_naive = _not_built
    matmul_tiled = _not_built
    matmul_bias = _not_built
    cross_entropy = _not_built