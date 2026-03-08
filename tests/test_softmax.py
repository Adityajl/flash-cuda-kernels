import pytest
import torch
import torch.nn.functional as F
from flash_kernels import softmax_naive, softmax_smem, softmax_online, softmax_causal

KERNELS = {
    "naive": softmax_naive,
    "smem": softmax_smem,
    "online": softmax_online,
}


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


class TestSoftmaxCorrectness:

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    @pytest.mark.parametrize("rows", [1, 4, 32])
    @pytest.mark.parametrize("cols", [64, 128, 256, 512])
    def test_matches_pytorch(self, device, kernel_name, rows, cols):
        x = torch.randn(rows, cols, device=device)

        result = KERNELS[kernel_name](x)
        expected = F.softmax(x, dim=-1)

        assert torch.allclose(result, expected, atol=1e-5, rtol=1e-5), \
            f"{kernel_name}: max diff = {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_sums_to_one(self, device, kernel_name):
        x = torch.randn(16, 256, device=device)
        result = KERNELS[kernel_name](x)
        row_sums = result.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_all_positive(self, device, kernel_name):
        x = torch.randn(16, 256, device=device)
        result = KERNELS[kernel_name](x)
        assert (result >= 0).all()

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_large_values(self, device, kernel_name):
        x = torch.randn(8, 128, device=device) * 100.0
        result = KERNELS[kernel_name](x)
        expected = F.softmax(x, dim=-1)
        assert torch.allclose(result, expected, atol=1e-5)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

    @pytest.mark.parametrize("kernel_name", KERNELS.keys())
    def test_uniform_input(self, device, kernel_name):
        x = torch.ones(4, 128, device=device) * 3.0
        result = KERNELS[kernel_name](x)
        expected_val = 1.0 / 128.0
        assert torch.allclose(result, torch.full_like(result, expected_val), atol=1e-5)


class TestCausalSoftmax:

    def test_basic_causal(self, device):
        seq_len = 8
        x = torch.randn(seq_len, seq_len, device=device)

        result = softmax_causal(x, seq_len)

        # Row 0: only position 0 is valid → should be [1, 0, 0, ...]
        assert torch.allclose(result[0, 0], torch.tensor(1.0, device=device), atol=1e-5)
        assert torch.allclose(result[0, 1:], torch.zeros(seq_len - 1, device=device), atol=1e-5)

        # All rows: future positions should be 0
        for i in range(seq_len):
            assert torch.allclose(result[i, i+1:], torch.zeros(seq_len - i - 1, device=device), atol=1e-5)

        # Valid positions should sum to 1
        for i in range(seq_len):
            assert torch.allclose(result[i, :i+1].sum(), torch.tensor(1.0, device=device), atol=1e-5)

    def test_causal_matches_masked_pytorch(self, device):
        seq_len = 16
        x = torch.randn(seq_len, seq_len, device=device)

        # PyTorch reference with causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        x_masked = x.masked_fill(mask, float('-inf'))
        expected = F.softmax(x_masked, dim=-1)
        expected = expected.nan_to_num(0.0)

        result = softmax_causal(x, seq_len)

        assert torch.allclose(result, expected, atol=1e-5), \
            f"max diff: {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("seq_len", [4, 8, 16, 32, 64, 128])
    def test_various_sizes(self, device, seq_len):
        x = torch.randn(seq_len, seq_len, device=device)
        result = softmax_causal(x, seq_len)

        for i in range(seq_len):
            valid_sum = result[i, :i+1].sum()
            assert torch.allclose(valid_sum, torch.tensor(1.0, device=device), atol=1e-5)
            if i < seq_len - 1:
                assert torch.allclose(result[i, i+1:], torch.zeros(seq_len - i - 1, device=device), atol=1e-5)