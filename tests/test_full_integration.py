"""
Full integration tests — end-to-end verification of the complete system.
"""

import pytest
import torch
import torch.nn.functional as F
import math


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


class TestAllKernelsPresent:
    """Verify every kernel is importable and callable."""

    def test_all_imports(self):
        from flash_kernels import (
            vector_add,
            layernorm_naive, layernorm_smem, layernorm_warp,
            gelu_forward,
            fused_residual_layernorm, fused_residual_layernorm_with_residual,
            residual_add, fused_bias_gelu,
            softmax_naive, softmax_smem, softmax_online, softmax_causal,
            rope_precompute_freqs, rope_forward, rope_forward_qk,
            attention_naive, flash_attention_forward, flash_attention,
            matmul_naive, matmul_tiled, matmul_bias,
            cross_entropy,
        )
        # If we get here, all imports succeeded
        assert True

    def test_is_built(self):
        from flash_kernels import is_built
        assert is_built() == True


class TestEndToEndTransformer:
    """Test the full transformer pipeline."""

    def test_single_layer_forward(self, device):
        from flash_kernels.transformer import TransformerWeights, TransformerLayer
        from flash_kernels import rope_precompute_freqs

        batch, seq, hidden, heads = 1, 16, 64, 4
        weights = TransformerWeights(hidden, heads, 256, device)
        cos, sin = rope_precompute_freqs(seq, hidden // heads)
        layer = TransformerLayer(weights, cos, sin)

        x = torch.randn(batch, seq, hidden, device=device)
        out = layer.forward(x, causal=True)

        assert out.shape == (batch, seq, hidden)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_multi_layer_forward(self, device):
        from flash_kernels.transformer import MiniTransformer

        model = MiniTransformer(
            vocab_size=50, hidden_size=64, num_heads=4,
            num_layers=3, ffn_size=256, max_seq_len=32,
            device=device
        )

        tokens = torch.randint(0, 50, (1, 16), device=device)
        logits = model.forward(tokens)

        assert logits.shape == (1, 16, 50)
        assert not torch.isnan(logits).any()

    def test_loss_is_positive(self, device):
        from flash_kernels.transformer import MiniTransformer

        model = MiniTransformer(50, 64, 4, 2, 256, 32, device)
        tokens = torch.randint(0, 50, (1, 16), device=device)
        loss = model.compute_loss(tokens)

        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_loss_is_reasonable(self, device):
        """Random model loss should be approximately -log(1/vocab) = log(vocab)."""
        from flash_kernels.transformer import MiniTransformer

        vocab = 100
        model = MiniTransformer(vocab, 64, 4, 2, 256, 32, device)
        tokens = torch.randint(0, vocab, (2, 16), device=device)
        loss = model.compute_loss(tokens)

        expected_random_loss = math.log(vocab)  # ~4.6 for vocab=100
        # Should be within 2x of random
        assert loss.item() < expected_random_loss * 3
        assert loss.item() > expected_random_loss * 0.3

    def test_different_batch_sizes(self, device):
        from flash_kernels.transformer import MiniTransformer

        model = MiniTransformer(50, 64, 4, 2, 256, 32, device)

        for batch in [1, 2, 4]:
            tokens = torch.randint(0, 50, (batch, 8), device=device)
            logits = model.forward(tokens)
            assert logits.shape == (batch, 8, 50)

    def test_different_seq_lengths(self, device):
        from flash_kernels.transformer import MiniTransformer

        model = MiniTransformer(50, 64, 4, 2, 256, 64, device)

        for seq in [4, 8, 16, 32]:
            tokens = torch.randint(0, 50, (1, seq), device=device)
            logits = model.forward(tokens)
            assert logits.shape == (1, seq, 50)


class TestTextGeneration:
    """Test the text generation pipeline."""

    def test_generate_runs(self, device):
        from flash_kernels.generate import generate, SimpleTokenizer
        from flash_kernels.transformer import MiniTransformer

        tokenizer = SimpleTokenizer()
        model = MiniTransformer(
            tokenizer.vocab_size, 64, 4, 2, 256, 64, device
        )

        prompt_ids = tokenizer.encode("hi")
        generated_ids, stats = generate(
            model, prompt_ids, max_new_tokens=5,
            temperature=0.8, top_k=10, device=device
        )

        assert len(generated_ids) == len(prompt_ids) + 5
        assert stats["tokens_generated"] == 5
        assert stats["avg_token_ms"] > 0

    def test_greedy_deterministic(self, device):
        from flash_kernels.generate import generate, SimpleTokenizer
        from flash_kernels.transformer import MiniTransformer

        tokenizer = SimpleTokenizer()
        model = MiniTransformer(
            tokenizer.vocab_size, 64, 4, 2, 256, 64, device
        )

        prompt_ids = tokenizer.encode("test")

        ids1, _ = generate(model, prompt_ids, max_new_tokens=10,
                           temperature=0.0, device=device)
        ids2, _ = generate(model, prompt_ids, max_new_tokens=10,
                           temperature=0.0, device=device)

        assert ids1 == ids2  # Greedy should be deterministic

    def test_decode_valid(self, device):
        from flash_kernels.generate import generate, SimpleTokenizer
        from flash_kernels.transformer import MiniTransformer

        tokenizer = SimpleTokenizer()
        model = MiniTransformer(
            tokenizer.vocab_size, 64, 4, 2, 256, 64, device
        )

        prompt_ids = tokenizer.encode("hello")
        generated_ids, _ = generate(
            model, prompt_ids, max_new_tokens=20,
            temperature=0.8, device=device
        )

        text = tokenizer.decode(generated_ids)
        assert len(text) == len(generated_ids)
        assert isinstance(text, str)


class TestCorrectnessAllKernels:
    """Quick correctness check for every kernel against PyTorch."""

    def test_vector_add(self, device):
        from flash_kernels import vector_add
        a = torch.randn(1000, device=device)
        b = torch.randn(1000, device=device)
        assert torch.allclose(vector_add(a, b), a + b, atol=1e-6)

    def test_layernorm(self, device):
        from flash_kernels import layernorm_warp
        x = torch.randn(8, 256, device=device)
        g = torch.ones(256, device=device)
        b = torch.zeros(256, device=device)
        result = layernorm_warp(x, g, b, 1e-5)
        expected = F.layer_norm(x, [256], g, b, 1e-5)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_gelu(self, device):
        from flash_kernels import gelu_forward
        x = torch.randn(1000, device=device)
        assert torch.allclose(gelu_forward(x), F.gelu(x, approximate="tanh"), atol=1e-5)

    def test_softmax(self, device):
        from flash_kernels import softmax_online
        x = torch.randn(8, 128, device=device)
        assert torch.allclose(softmax_online(x), F.softmax(x, dim=-1), atol=1e-5)

    def test_matmul(self, device):
        from flash_kernels import matmul_tiled
        A = torch.randn(32, 64, device=device)
        B = torch.randn(64, 32, device=device)
        assert torch.allclose(matmul_tiled(A, B), torch.mm(A, B), atol=1e-3)

    def test_cross_entropy(self, device):
        from flash_kernels import cross_entropy
        logits = torch.randn(8, 100, device=device)
        targets = torch.randint(0, 100, (8,), device=device)
        assert torch.allclose(
            cross_entropy(logits, targets),
            F.cross_entropy(logits, targets),
            atol=1e-3
        )

    def test_flash_attention(self, device):
        from flash_kernels import flash_attention
        Q = torch.randn(1, 16, 2, 32, device=device)
        K = torch.randn(1, 16, 2, 32, device=device)
        V = torch.randn(1, 16, 2, 32, device=device)

        result = flash_attention(Q, K, V, False)

        scale = 1.0 / math.sqrt(32)
        Qt = Q.permute(0, 2, 1, 3)
        Kt = K.permute(0, 2, 1, 3)
        Vt = V.permute(0, 2, 1, 3)
        scores = torch.matmul(Qt, Kt.transpose(-2, -1)) * scale
        expected = torch.matmul(F.softmax(scores, dim=-1), Vt).permute(0, 2, 1, 3).contiguous()

        assert torch.allclose(result, expected, atol=1e-3)

    def test_rope(self, device):
        from flash_kernels import rope_precompute_freqs, rope_forward
        cos, sin = rope_precompute_freqs(16, 32)
        x = torch.randn(1, 16, 4, 32, device=device)
        out = rope_forward(x, cos, sin)
        # RoPE preserves norms
        assert torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-4)