#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

// ── Vector Add ──────────────────────────────────────────────
torch::Tensor vector_add_cuda(const torch::Tensor& a, const torch::Tensor& b);

// ── LayerNorm ───────────────────────────────────────────────
torch::Tensor layernorm_naive_cuda(const torch::Tensor& input, const torch::Tensor& gamma, const torch::Tensor& beta, float eps);
torch::Tensor layernorm_smem_cuda(const torch::Tensor& input, const torch::Tensor& gamma, const torch::Tensor& beta, float eps);
torch::Tensor layernorm_warp_cuda(const torch::Tensor& input, const torch::Tensor& gamma, const torch::Tensor& beta, float eps);

// ── GELU ────────────────────────────────────────────────────
torch::Tensor gelu_forward_cuda(const torch::Tensor& input);

// ── Fused Residual + LayerNorm ──────────────────────────────
torch::Tensor fused_residual_layernorm_cuda(const torch::Tensor& input, const torch::Tensor& residual, const torch::Tensor& gamma, const torch::Tensor& beta, float eps);
std::vector<torch::Tensor> fused_residual_layernorm_with_residual_cuda(const torch::Tensor& input, const torch::Tensor& residual, const torch::Tensor& gamma, const torch::Tensor& beta, float eps);
torch::Tensor residual_add_cuda(const torch::Tensor& input, const torch::Tensor& residual);

// ── Fused Bias + GELU ───────────────────────────────────────
torch::Tensor fused_bias_gelu_cuda(const torch::Tensor& input, const torch::Tensor& bias);

// ── Softmax ─────────────────────────────────────────────────
torch::Tensor softmax_naive_cuda(const torch::Tensor& input);
torch::Tensor softmax_smem_cuda(const torch::Tensor& input);
torch::Tensor softmax_online_cuda(const torch::Tensor& input);
torch::Tensor softmax_causal_cuda(const torch::Tensor& input, int seq_len);

// ── RoPE ────────────────────────────────────────────────────
std::vector<torch::Tensor> rope_precompute_freqs_cuda(int max_seq_len, int head_dim, float theta_base);
torch::Tensor rope_forward_cuda(const torch::Tensor& input, const torch::Tensor& cos_cache, const torch::Tensor& sin_cache);
std::vector<torch::Tensor> rope_forward_qk_cuda(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& cos_cache, const torch::Tensor& sin_cache);

// ── Flash Attention ─────────────────────────────────────────
torch::Tensor attention_naive_cuda(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V, bool causal);
std::vector<torch::Tensor> flash_attention_forward_cuda(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V, bool causal);
torch::Tensor flash_attention_cuda(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V, bool causal);

// ── MatMul ──────────────────────────────────────────────────
torch::Tensor matmul_naive_cuda(const torch::Tensor& A, const torch::Tensor& B);
torch::Tensor matmul_tiled_cuda(const torch::Tensor& A, const torch::Tensor& B);
torch::Tensor matmul_bias_cuda(const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor& bias);

// ── Cross Entropy ───────────────────────────────────────────
torch::Tensor cross_entropy_cuda(const torch::Tensor& logits, const torch::Tensor& targets);


PYBIND11_MODULE(_flash_kernels_C, m) {
    m.doc() = "Flash Attention + Fused Kernels — Custom CUDA Library";

    m.def("vector_add", &vector_add_cuda, pybind11::arg("a"), pybind11::arg("b"));

    m.def("layernorm_naive", &layernorm_naive_cuda, pybind11::arg("input"), pybind11::arg("gamma"), pybind11::arg("beta"), pybind11::arg("eps") = 1e-5f);
    m.def("layernorm_smem", &layernorm_smem_cuda, pybind11::arg("input"), pybind11::arg("gamma"), pybind11::arg("beta"), pybind11::arg("eps") = 1e-5f);
    m.def("layernorm_warp", &layernorm_warp_cuda, pybind11::arg("input"), pybind11::arg("gamma"), pybind11::arg("beta"), pybind11::arg("eps") = 1e-5f);

    m.def("gelu_forward", &gelu_forward_cuda, pybind11::arg("input"));

    m.def("fused_residual_layernorm", &fused_residual_layernorm_cuda, pybind11::arg("input"), pybind11::arg("residual"), pybind11::arg("gamma"), pybind11::arg("beta"), pybind11::arg("eps") = 1e-5f);
    m.def("fused_residual_layernorm_with_residual", &fused_residual_layernorm_with_residual_cuda, pybind11::arg("input"), pybind11::arg("residual"), pybind11::arg("gamma"), pybind11::arg("beta"), pybind11::arg("eps") = 1e-5f);
    m.def("residual_add", &residual_add_cuda, pybind11::arg("input"), pybind11::arg("residual"));

    m.def("fused_bias_gelu", &fused_bias_gelu_cuda, pybind11::arg("input"), pybind11::arg("bias"));

    m.def("softmax_naive", &softmax_naive_cuda, pybind11::arg("input"));
    m.def("softmax_smem", &softmax_smem_cuda, pybind11::arg("input"));
    m.def("softmax_online", &softmax_online_cuda, pybind11::arg("input"));
    m.def("softmax_causal", &softmax_causal_cuda, pybind11::arg("input"), pybind11::arg("seq_len"));

    m.def("rope_precompute_freqs", &rope_precompute_freqs_cuda, pybind11::arg("max_seq_len"), pybind11::arg("head_dim"), pybind11::arg("theta_base") = 10000.0f);
    m.def("rope_forward", &rope_forward_cuda, pybind11::arg("input"), pybind11::arg("cos_cache"), pybind11::arg("sin_cache"));
    m.def("rope_forward_qk", &rope_forward_qk_cuda, pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("cos_cache"), pybind11::arg("sin_cache"));

    m.def("attention_naive", &attention_naive_cuda, pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("causal") = false);
    m.def("flash_attention_forward", &flash_attention_forward_cuda, pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("causal") = false);
    m.def("flash_attention", &flash_attention_cuda, pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("causal") = false);

    m.def("matmul_naive", &matmul_naive_cuda, pybind11::arg("A"), pybind11::arg("B"));
    m.def("matmul_tiled", &matmul_tiled_cuda, pybind11::arg("A"), pybind11::arg("B"));
    m.def("matmul_bias", &matmul_bias_cuda, pybind11::arg("A"), pybind11::arg("B"), pybind11::arg("bias"));

    m.def("cross_entropy", &cross_entropy_cuda, pybind11::arg("logits"), pybind11::arg("targets"));
}