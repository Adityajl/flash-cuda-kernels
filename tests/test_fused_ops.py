import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_kernels import (
    gelu_forward,
    fused_residual_layernorm,
    fused_residual_layernorm_with_residual,
    residual_add,
    fused_bias_gelu,
)


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


# ═══════════════════════════════════════════════════════════════
#  GELU TESTS
# ═══════════════════════════════════════════════════════════════

class TestGELU:

    @pytest.mark.parametrize("shape", [(1024,), (32, 256), (8, 16, 64)])
    def test_matches_pytorch(self, device, shape):
        x = torch.randn(*shape, device=device)

        result = gelu_forward(x)
        expected = F.gelu(x, approximate="tanh")

        assert torch.allclose(result, expected, atol=1e-5), \
            f"max diff: {(result - expected).abs().max().item()}"

    def test_zero_input(self, device):
        x = torch.zeros(1024, device=device)
        result = gelu_forward(x)
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-7)

    def test_negative_input(self, device):
        x = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=device)
        result = gelu_forward(x)
        expected = F.gelu(x, approximate="tanh")
        assert torch.allclose(result, expected, atol=1e-5)

    @pytest.mark.parametrize("n", [1, 3, 7, 15, 33, 127, 255, 1023])
    def test_non_aligned_sizes(self, device, n):
        x = torch.randn(n, device=device)
        result = gelu_forward(x)
        expected = F.gelu(x, approximate="tanh")
        assert torch.allclose(result, expected, atol=1e-5)

    def test_large_tensor(self, device):
        x = torch.randn(1_000_000, device=device)
        result = gelu_forward(x)
        expected = F.gelu(x, approximate="tanh")
        assert torch.allclose(result, expected, atol=1e-5)


# ═══════════════════════════════════════════════════════════════
#  RESIDUAL ADD TESTS
# ═══════════════════════════════════════════════════════════════

class TestResidualAdd:

    def test_basic(self, device):
        a = torch.randn(32, 256, device=device)
        b = torch.randn(32, 256, device=device)

        result = residual_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-6)

    def test_shape_mismatch_rejected(self, device):
        a = torch.randn(32, 256, device=device)
        b = torch.randn(32, 128, device=device)

        with pytest.raises(RuntimeError):
            residual_add(a, b)


# ═══════════════════════════════════════════════════════════════
#  FUSED RESIDUAL + LAYERNORM TESTS
# ═══════════════════════════════════════════════════════════════

class TestFusedResidualLayerNorm:

    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [64, 128, 256, 512, 768])
    def test_matches_unfused(self, device, batch_size, hidden_size):
        x = torch.randn(batch_size, hidden_size, device=device)
        residual = torch.randn(batch_size, hidden_size, device=device)
        gamma = torch.randn(hidden_size, device=device)
        beta = torch.randn(hidden_size, device=device)
        eps = 1e-5

        # Unfused reference
        added = x + residual
        expected = F.layer_norm(added, [hidden_size], gamma, beta, eps)

        # Our fused kernel
        result = fused_residual_layernorm(x, residual, gamma, beta, eps)

        assert torch.allclose(result, expected, atol=1e-5, rtol=1e-5), \
            f"max diff: {(result - expected).abs().max().item()}"

    def test_with_residual_output(self, device):
        x = torch.randn(8, 256, device=device)
        residual = torch.randn(8, 256, device=device)
        gamma = torch.ones(256, device=device)
        beta = torch.zeros(256, device=device)
        eps = 1e-5

        normed, res_out = fused_residual_layernorm_with_residual(
            x, residual, gamma, beta, eps
        )

        # Check residual output = x + residual
        expected_res = x + residual
        assert torch.allclose(res_out, expected_res, atol=1e-6)

        # Check normed output
        expected_normed = F.layer_norm(expected_res, [256], gamma, beta, eps)
        assert torch.allclose(normed, expected_normed, atol=1e-5)

    def test_zero_residual(self, device):
        x = torch.randn(4, 256, device=device)
        residual = torch.zeros(4, 256, device=device)
        gamma = torch.ones(256, device=device)
        beta = torch.zeros(256, device=device)
        eps = 1e-5

        result = fused_residual_layernorm(x, residual, gamma, beta, eps)
        expected = F.layer_norm(x, [256], gamma, beta, eps)

        assert torch.allclose(result, expected, atol=1e-5)


# ═══════════════════════════════════════════════════════════════
#  FUSED BIAS + GELU TESTS
# ═══════════════════════════════════════════════════════════════

class TestFusedBiasGELU:

    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [64, 128, 256, 512, 768])
    def test_matches_unfused(self, device, batch_size, hidden_size):
        x = torch.randn(batch_size, hidden_size, device=device)
        bias = torch.randn(hidden_size, device=device)

        # Unfused reference
        expected = F.gelu(x + bias, approximate="tanh")

        # Our fused kernel
        result = fused_bias_gelu(x, bias)

        assert torch.allclose(result, expected, atol=1e-5), \
            f"max diff: {(result - expected).abs().max().item()}"

    def test_zero_bias(self, device):
        x = torch.randn(8, 256, device=device)
        bias = torch.zeros(256, device=device)

        result = fused_bias_gelu(x, bias)
        expected = F.gelu(x, approximate="tanh")

        assert torch.allclose(result, expected, atol=1e-5)

    def test_bias_size_mismatch_rejected(self, device):
        x = torch.randn(8, 256, device=device)
        bias = torch.randn(128, device=device)

        with pytest.raises(RuntimeError):
            fused_bias_gelu(x, bias)

    @pytest.mark.parametrize("hidden_size", [64, 128, 255, 256, 257, 512, 768])
    def test_various_sizes(self, device, hidden_size):
        x = torch.randn(16, hidden_size, device=device)
        bias = torch.randn(hidden_size, device=device)

        result = fused_bias_gelu(x, bias)
        expected = F.gelu(x + bias, approximate="tanh")

        assert torch.allclose(result, expected, atol=1e-5)