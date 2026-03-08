import pytest
import torch
import math
from flash_kernels import rope_precompute_freqs, rope_forward, rope_forward_qk


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


def rope_reference(x, cos, sin):
    """Pure PyTorch RoPE implementation for reference."""
    batch, seq_len, num_heads, head_dim = x.shape
    half_dim = head_dim // 2

    x_even = x[..., :half_dim]
    x_odd = x[..., half_dim:]

    # cos, sin shape: [seq_len, half_dim] → broadcast to [1, seq_len, 1, half_dim]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(2)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(2)

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    return torch.cat([out_even, out_odd], dim=-1)


class TestRoPEPrecompute:

    def test_basic_shape(self, device):
        max_seq_len = 128
        head_dim = 64

        cos_cache, sin_cache = rope_precompute_freqs(max_seq_len, head_dim)

        assert cos_cache.shape == (max_seq_len, head_dim // 2)
        assert sin_cache.shape == (max_seq_len, head_dim // 2)

    def test_position_zero(self, device):
        cos_cache, sin_cache = rope_precompute_freqs(128, 64)

        # At position 0: angle = 0 for all dims → cos=1, sin=0
        assert torch.allclose(cos_cache[0], torch.ones_like(cos_cache[0]), atol=1e-5)
        assert torch.allclose(sin_cache[0], torch.zeros_like(sin_cache[0]), atol=1e-5)

    def test_cos_sin_identity(self, device):
        cos_cache, sin_cache = rope_precompute_freqs(128, 64)

        # cos²θ + sin²θ = 1
        identity = cos_cache ** 2 + sin_cache ** 2
        assert torch.allclose(identity, torch.ones_like(identity), atol=1e-5)


class TestRoPEForward:

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    @pytest.mark.parametrize("seq_len", [4, 16, 32])
    @pytest.mark.parametrize("num_heads", [4, 8])
    @pytest.mark.parametrize("head_dim", [32, 64])
    def test_matches_reference(self, device, batch_size, seq_len, num_heads, head_dim):
        x = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device)

        cos_cache, sin_cache = rope_precompute_freqs(seq_len, head_dim)

        result = rope_forward(x, cos_cache, sin_cache)
        expected = rope_reference(x, cos_cache, sin_cache)

        assert torch.allclose(result, expected, atol=1e-5), \
            f"max diff: {(result - expected).abs().max().item()}"

    def test_preserves_norm(self, device):
        """RoPE is a rotation — it should preserve vector norms."""
        x = torch.randn(2, 16, 4, 64, device=device)
        cos_cache, sin_cache = rope_precompute_freqs(16, 64)

        result = rope_forward(x, cos_cache, sin_cache)

        # Norms should be preserved (approximately)
        input_norms = x.norm(dim=-1)
        output_norms = result.norm(dim=-1)

        assert torch.allclose(input_norms, output_norms, atol=1e-4)

    def test_position_zero_identity(self, device):
        """At position 0, cos=1, sin=0, so output should equal input."""
        x = torch.randn(1, 1, 4, 64, device=device)
        cos_cache, sin_cache = rope_precompute_freqs(1, 64)

        result = rope_forward(x, cos_cache, sin_cache)

        assert torch.allclose(result, x, atol=1e-5)


class TestRoPEForwardQK:

    def test_qk_matches_separate(self, device):
        batch, seq, heads, dim = 2, 16, 4, 64
        q = torch.randn(batch, seq, heads, dim, device=device)
        k = torch.randn(batch, seq, heads, dim, device=device)

        cos_cache, sin_cache = rope_precompute_freqs(seq, dim)

        # Fused
        q_fused, k_fused = rope_forward_qk(q, k, cos_cache, sin_cache)

        # Separate
        q_sep = rope_forward(q, cos_cache, sin_cache)
        k_sep = rope_forward(k, cos_cache, sin_cache)

        assert torch.allclose(q_fused, q_sep, atol=1e-5)
        assert torch.allclose(k_fused, k_sep, atol=1e-5)

    def test_not_in_place(self, device):
        q = torch.randn(2, 8, 4, 64, device=device)
        k = torch.randn(2, 8, 4, 64, device=device)
        q_orig = q.clone()
        k_orig = k.clone()

        cos_cache, sin_cache = rope_precompute_freqs(8, 64)
        rope_forward_qk(q, k, cos_cache, sin_cache)

        # Original tensors should be unchanged
        assert torch.allclose(q, q_orig)
        assert torch.allclose(k, k_orig)