import pytest
import torch
from flash_kernels.transformer import TransformerWeights, TransformerLayer, MiniTransformer
from flash_kernels import (
    matmul_naive, matmul_tiled, matmul_bias, cross_entropy,
    rope_precompute_freqs,
)


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


class TestMatMul:

    @pytest.mark.parametrize("M,K,N", [(16, 32, 16), (32, 64, 32), (64, 128, 64)])
    def test_naive_matches_torch(self, device, M, K, N):
        A = torch.randn(M, K, device=device)
        B = torch.randn(K, N, device=device)

        result = matmul_naive(A, B)
        expected = torch.mm(A, B)

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3), \
            f"max diff: {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("M,K,N", [(16, 32, 16), (32, 64, 32), (64, 128, 64), (128, 256, 128)])
    def test_tiled_matches_torch(self, device, M, K, N):
        A = torch.randn(M, K, device=device)
        B = torch.randn(K, N, device=device)

        result = matmul_tiled(A, B)
        expected = torch.mm(A, B)

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3), \
            f"max diff: {(result - expected).abs().max().item()}"

    @pytest.mark.parametrize("M,K,N", [(16, 32, 16), (32, 64, 32), (64, 128, 64)])
    def test_bias_matches_torch(self, device, M, K, N):
        A = torch.randn(M, K, device=device)
        B = torch.randn(K, N, device=device)
        bias = torch.randn(N, device=device)

        result = matmul_bias(A, B, bias)
        expected = torch.mm(A, B) + bias

        assert torch.allclose(result, expected, atol=1e-3, rtol=1e-3)


class TestCrossEntropy:

    def test_matches_pytorch(self, device):
        logits = torch.randn(8, 100, device=device)
        targets = torch.randint(0, 100, (8,), device=device)

        result = cross_entropy(logits, targets)
        expected = torch.nn.functional.cross_entropy(logits, targets)

        assert torch.allclose(result, expected, atol=1e-4), \
            f"diff: {(result - expected).abs().item()}"

    @pytest.mark.parametrize("batch", [1, 4, 16, 32])
    @pytest.mark.parametrize("vocab", [50, 100, 500])
    def test_various_sizes(self, device, batch, vocab):
        logits = torch.randn(batch, vocab, device=device)
        targets = torch.randint(0, vocab, (batch,), device=device)

        result = cross_entropy(logits, targets)
        expected = torch.nn.functional.cross_entropy(logits, targets)

        assert torch.allclose(result, expected, atol=1e-3)


class TestTransformerLayer:

    def test_forward_shape(self, device):
        batch, seq, hidden, heads = 1, 16, 64, 4
        ffn_size = 256

        weights = TransformerWeights(hidden, heads, ffn_size, device)
        cos, sin = rope_precompute_freqs(seq, hidden // heads)
        layer = TransformerLayer(weights, cos, sin)

        x = torch.randn(batch, seq, hidden, device=device)
        out = layer.forward(x, causal=True)

        assert out.shape == (batch, seq, hidden)

    def test_output_not_nan(self, device):
        batch, seq, hidden, heads = 1, 16, 64, 4

        weights = TransformerWeights(hidden, heads, 256, device)
        cos, sin = rope_precompute_freqs(seq, hidden // heads)
        layer = TransformerLayer(weights, cos, sin)

        x = torch.randn(batch, seq, hidden, device=device)
        out = layer.forward(x)

        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_different_from_input(self, device):
        batch, seq, hidden, heads = 1, 8, 64, 4

        weights = TransformerWeights(hidden, heads, 256, device)
        cos, sin = rope_precompute_freqs(seq, hidden // heads)
        layer = TransformerLayer(weights, cos, sin)

        x = torch.randn(batch, seq, hidden, device=device)
        out = layer.forward(x)

        assert not torch.allclose(out, x, atol=1e-3)


class TestMiniTransformer:

    def test_forward_shape(self, device):
        vocab, hidden, heads, layers = 100, 64, 4, 2
        ffn_size, max_seq = 256, 32

        model = MiniTransformer(vocab, hidden, heads, layers, ffn_size, max_seq, device)

        tokens = torch.randint(0, vocab, (1, 16), device=device)
        logits = model.forward(tokens)

        assert logits.shape == (1, 16, vocab)

    def test_logits_not_nan(self, device):
        model = MiniTransformer(100, 64, 4, 2, 256, 32, device)

        tokens = torch.randint(0, 100, (1, 8), device=device)
        logits = model.forward(tokens)

        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_loss_computation(self, device):
        model = MiniTransformer(100, 64, 4, 2, 256, 32, device)

        tokens = torch.randint(0, 100, (1, 16), device=device)
        loss = model.compute_loss(tokens)

        assert loss.dim() == 0  # scalar
        assert loss.item() > 0  # loss should be positive
        assert not torch.isnan(loss)

    def test_param_count(self, device):
        model = MiniTransformer(100, 64, 4, 2, 256, 32, device)
        total = model.total_params()
        print(f"\n  Total parameters: {total:,}")
        assert total > 0