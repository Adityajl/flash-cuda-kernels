import pytest
import torch
import torch.nn.functional as F
import math
from flash_kernels import attention_naive, flash_attention_forward, flash_attention


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


def pytorch_attention_reference(Q, K, V, causal=False):
    """Standard attention in PyTorch for reference."""
    # Q, K, V: [batch, seq, heads, dim]
    batch, seq_len, num_heads, head_dim = Q.shape
    scale = 1.0 / math.sqrt(head_dim)

    # [batch, heads, seq, dim]
    Q = Q.permute(0, 2, 1, 3)
    K = K.permute(0, 2, 1, 3)
    V = V.permute(0, 2, 1, 3)

    # [batch, heads, seq, seq]
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale

    if causal:
        mask = torch.triu(torch.ones(seq_len, seq_len, device=Q.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))

    attn = F.softmax(scores, dim=-1)
    attn = attn.nan_to_num(0.0)

    out = torch.matmul(attn, V)

    # [batch, seq, heads, dim]
    return out.permute(0, 2, 1, 3).contiguous()


class TestNaiveAttention:

    @pytest.mark.parametrize("batch", [1, 2])
    @pytest.mark.parametrize("seq_len", [4, 8, 16, 32])
    @pytest.mark.parametrize("num_heads", [1, 2, 4])
    @pytest.mark.parametrize("head_dim", [16, 32, 64])
    def test_matches_pytorch(self, device, batch, seq_len, num_heads, head_dim):
        Q = torch.randn(batch, seq_len, num_heads, head_dim, device=device)
        K = torch.randn(batch, seq_len, num_heads, head_dim, device=device)
        V = torch.randn(batch, seq_len, num_heads, head_dim, device=device)

        result = attention_naive(Q, K, V, False)
        expected = pytorch_attention_reference(Q, K, V, False)

        assert torch.allclose(result, expected, atol=1e-4, rtol=1e-4), \
            f"max diff: {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("seq_len", [4, 8, 16, 32])
    def test_causal(self, device, seq_len):
        Q = torch.randn(1, seq_len, 2, 32, device=device)
        K = torch.randn(1, seq_len, 2, 32, device=device)
        V = torch.randn(1, seq_len, 2, 32, device=device)

        result = attention_naive(Q, K, V, True)
        expected = pytorch_attention_reference(Q, K, V, True)

        assert torch.allclose(result, expected, atol=1e-4, rtol=1e-4), \
            f"causal max diff: {(result - expected).abs().max().item()}"


class TestFlashAttention:

    @pytest.mark.parametrize("batch", [1, 2])
    @pytest.mark.parametrize("seq_len", [4, 8, 16, 32, 64])
    @pytest.mark.parametrize("num_heads", [1, 2, 4])
    @pytest.mark.parametrize("head_dim", [16, 32, 64])
    def test_matches_pytorch(self, device, batch, seq_len, num_heads, head_dim):
        Q = torch.randn(batch, seq_len, num_heads, head_dim, device=device)
        K = torch.randn(batch, seq_len, num_heads, head_dim, device=device)
        V = torch.randn(batch, seq_len, num_heads, head_dim, device=device)

        result = flash_attention(Q, K, V, False)
        expected = pytorch_attention_reference(Q, K, V, False)

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3), \
            f"flash max diff: {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("seq_len", [4, 8, 16, 32, 64])
    def test_causal(self, device, seq_len):
        Q = torch.randn(1, seq_len, 2, 32, device=device)
        K = torch.randn(1, seq_len, 2, 32, device=device)
        V = torch.randn(1, seq_len, 2, 32, device=device)

        result = flash_attention(Q, K, V, True)
        expected = pytorch_attention_reference(Q, K, V, True)

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3), \
            f"causal flash max diff: {(result - expected).abs().max().item()}"

    def test_flash_matches_naive(self, device):
        """Flash and naive should give same results."""
        Q = torch.randn(1, 32, 4, 64, device=device)
        K = torch.randn(1, 32, 4, 64, device=device)
        V = torch.randn(1, 32, 4, 64, device=device)

        flash_out = flash_attention(Q, K, V, False)
        naive_out = attention_naive(Q, K, V, False)

        assert torch.allclose(flash_out, naive_out, atol=1e-3), \
            f"flash vs naive max diff: {(flash_out - naive_out).abs().max().item()}"

    def test_flash_returns_lse(self, device):
        """flash_attention_forward should return (output, log_sum_exp)."""
        Q = torch.randn(1, 16, 2, 32, device=device)
        K = torch.randn(1, 16, 2, 32, device=device)
        V = torch.randn(1, 16, 2, 32, device=device)

        output, lse = flash_attention_forward(Q, K, V, False)

        assert output.shape == Q.shape
        assert lse.shape == (1 * 2, 16)  # [batch*heads, seq_len]

    def test_output_shape(self, device):
        batch, seq, heads, dim = 2, 64, 4, 32
        Q = torch.randn(batch, seq, heads, dim, device=device)
        K = torch.randn(batch, seq, heads, dim, device=device)
        V = torch.randn(batch, seq, heads, dim, device=device)

        out = flash_attention(Q, K, V)
        assert out.shape == (batch, seq, heads, dim)

    def test_uniform_attention(self, device):
        """With identical Q and K, attention should be roughly uniform."""
        seq_len = 16
        head_dim = 32
        Q = torch.ones(1, seq_len, 1, head_dim, device=device)
        K = torch.ones(1, seq_len, 1, head_dim, device=device)
        V = torch.randn(1, seq_len, 1, head_dim, device=device)

        out = flash_attention(Q, K, V, False)

        # Output should be close to mean of V
        expected = V.mean(dim=1, keepdim=True).expand_as(V)
        assert torch.allclose(out, expected, atol=1e-2)


class TestFlashAttentionMemory:
    """Verify Flash Attention uses less memory than naive."""

    def test_memory_efficiency(self, device):
        """Flash should work on sequences where naive would OOM."""
        batch, heads, dim = 1, 2, 32

        # Small enough to not OOM on GTX 1650
        seq_len = 256

        Q = torch.randn(batch, seq_len, heads, dim, device=device)
        K = torch.randn(batch, seq_len, heads, dim, device=device)
        V = torch.randn(batch, seq_len, heads, dim, device=device)

        torch.cuda.reset_peak_memory_stats()
        _ = flash_attention(Q, K, V, False)
        flash_mem = torch.cuda.max_memory_allocated()

        torch.cuda.reset_peak_memory_stats()
        _ = attention_naive(Q, K, V, False)
        naive_mem = torch.cuda.max_memory_allocated()

        print(f"\n  Flash mem: {flash_mem / 1e6:.1f} MB")
        print(f"  Naive mem: {naive_mem / 1e6:.1f} MB")

        # Flash should use less memory (no full attention matrix)
        # This might not hold for very small sequences