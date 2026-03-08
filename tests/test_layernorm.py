import pytest
import torch
import torch.nn as nn
from flash_kernels import layernorm_naive, layernorm_smem, layernorm_warp

KERNELS = {
    "naive": layernorm_naive,
    "smem": layernorm_smem,
    "warp": layernorm_warp,
}


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


class TestLayerNormCorrectness:

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    @pytest.mark.parametrize("hidden_size", [64, 128, 256, 512, 768])
    def test_matches_pytorch(self, device, kernel_name, batch_size, hidden_size):
        kernel_fn = KERNELS[kernel_name]

        x = torch.randn(batch_size, hidden_size, device=device)
        ln = nn.LayerNorm(hidden_size, eps=1e-5, device=device)
        gamma = ln.weight.detach()
        beta = ln.bias.detach()

        expected = ln(x)
        result = kernel_fn(x, gamma, beta, 1e-5)

        assert torch.allclose(result, expected, atol=1e-5, rtol=1e-5), \
            f"{kernel_name}: max diff = {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_constant_input(self, device, kernel_name):
        kernel_fn = KERNELS[kernel_name]

        x = torch.ones(4, 256, device=device) * 5.0
        gamma = torch.ones(256, device=device)
        beta = torch.zeros(256, device=device)

        result = kernel_fn(x, gamma, beta, 1e-5)
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-4)

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_mean_zero_std_one(self, device, kernel_name):
        kernel_fn = KERNELS[kernel_name]

        x = torch.randn(8, 512, device=device)
        gamma = torch.ones(512, device=device)
        beta = torch.zeros(512, device=device)

        result = kernel_fn(x, gamma, beta, 1e-5)

        row_means = result.mean(dim=1)
        row_stds = result.std(dim=1, correction=0)

        assert torch.allclose(row_means, torch.zeros_like(row_means), atol=1e-5)
        assert torch.allclose(row_stds, torch.ones_like(row_stds), atol=1e-3)

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_large_values(self, device, kernel_name):
        kernel_fn = KERNELS[kernel_name]

        x = torch.randn(4, 256, device=device) * 1000.0
        gamma = torch.ones(256, device=device)
        beta = torch.zeros(256, device=device)

        expected = torch.nn.functional.layer_norm(x, [256], gamma, beta, 1e-5)
        result = kernel_fn(x, gamma, beta, 1e-5)

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3)


class TestLayerNormValidation:

    def test_cpu_rejected(self):
        x = torch.randn(4, 256)
        gamma = torch.randn(256)
        beta = torch.randn(256)

        with pytest.raises(RuntimeError):
            layernorm_warp(x, gamma, beta, 1e-5)

    def test_gamma_mismatch(self, device):
        x = torch.randn(4, 256, device=device)
        gamma = torch.randn(128, device=device)
        beta = torch.randn(256, device=device)

        with pytest.raises(RuntimeError):
            layernorm_warp(x, gamma, beta, 1e-5)