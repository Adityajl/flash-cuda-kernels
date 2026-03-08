"""
Complete Transformer Layer using ONLY our custom CUDA kernels.
No PyTorch nn.Module operations — everything goes through our kernels.
"""

import torch
import math
from flash_kernels import (
    layernorm_warp,
    flash_attention,
    fused_residual_layernorm,
    fused_bias_gelu,
    matmul_tiled,
    matmul_bias,
    rope_precompute_freqs,
    rope_forward_qk,
    cross_entropy,
)


class TransformerWeights:
    """Holds all weights for one transformer layer."""

    def __init__(self, hidden_size, num_heads, ffn_size, device='cuda'):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.ffn_size = ffn_size
        self.device = device

        # ── Attention LayerNorm ───────────────────────────
        self.ln1_gamma = torch.ones(hidden_size, device=device)
        self.ln1_beta = torch.zeros(hidden_size, device=device)

        # ── QKV Projections ──────────────────────────────
        # W_q, W_k, W_v: [hidden_size, hidden_size]
        scale = 1.0 / math.sqrt(hidden_size)
        self.W_q = torch.randn(hidden_size, hidden_size, device=device) * scale
        self.b_q = torch.zeros(hidden_size, device=device)
        self.W_k = torch.randn(hidden_size, hidden_size, device=device) * scale
        self.b_k = torch.zeros(hidden_size, device=device)
        self.W_v = torch.randn(hidden_size, hidden_size, device=device) * scale
        self.b_v = torch.zeros(hidden_size, device=device)

        # ── Output Projection ────────────────────────────
        self.W_o = torch.randn(hidden_size, hidden_size, device=device) * scale
        self.b_o = torch.zeros(hidden_size, device=device)

        # ── FFN LayerNorm ────────────────────────────────
        self.ln2_gamma = torch.ones(hidden_size, device=device)
        self.ln2_beta = torch.zeros(hidden_size, device=device)

        # ── FFN Weights ──────────────────────────────────
        # Up projection: hidden_size → ffn_size
        self.W_up = torch.randn(hidden_size, ffn_size, device=device) * (1.0 / math.sqrt(hidden_size))
        self.b_up = torch.zeros(ffn_size, device=device)

        # Down projection: ffn_size → hidden_size
        self.W_down = torch.randn(ffn_size, hidden_size, device=device) * (1.0 / math.sqrt(ffn_size))
        self.b_down = torch.zeros(hidden_size, device=device)

    def total_params(self):
        """Count total parameters."""
        total = 0
        for attr in dir(self):
            val = getattr(self, attr)
            if isinstance(val, torch.Tensor):
                total += val.numel()
        return total


class TransformerLayer:
    """
    Single Transformer Layer using ALL our custom CUDA kernels.

    Architecture (LLaMA-style):
        x → LayerNorm → Q,K,V → RoPE → FlashAttention → Residual+LN
          → FFN(up → GELU → down) → Residual+LN → output
    """

    def __init__(self, weights: TransformerWeights, cos_cache, sin_cache):
        self.w = weights
        self.cos_cache = cos_cache
        self.sin_cache = sin_cache

    def forward(self, x, causal=True):
        """
        Forward pass through one transformer layer.

        Args:
            x: [batch, seq_len, hidden_size]
            causal: whether to use causal attention mask

        Returns:
            output: [batch, seq_len, hidden_size]
        """
        batch, seq_len, hidden_size = x.shape
        num_heads = self.w.num_heads
        head_dim = self.w.head_dim
        residual = x

        # ═══════════════════════════════════════════════════
        #  STEP 1: Pre-Attention LayerNorm
        # ═══════════════════════════════════════════════════
        # Reshape to [batch*seq, hidden] for layernorm
        x_flat = x.reshape(batch * seq_len, hidden_size)
        x_norm = layernorm_warp(x_flat, self.w.ln1_gamma, self.w.ln1_beta, 1e-5)

        # ═══════════════════════════════════════════════════
        #  STEP 2: QKV Projections
        # ═══════════════════════════════════════════════════
        # Q = x_norm @ W_q + b_q  → [batch*seq, hidden]
        Q = matmul_bias(x_norm, self.w.W_q, self.w.b_q)
        K = matmul_bias(x_norm, self.w.W_k, self.w.b_k)
        V = matmul_bias(x_norm, self.w.W_v, self.w.b_v)

        # Reshape to [batch, seq, heads, head_dim]
        Q = Q.reshape(batch, seq_len, num_heads, head_dim)
        K = K.reshape(batch, seq_len, num_heads, head_dim)
        V = V.reshape(batch, seq_len, num_heads, head_dim)

        # ═══════════════════════════════════════════════════
        #  STEP 3: Rotary Position Embeddings
        # ═══════════════════════════════════════════════════
        Q, K = rope_forward_qk(Q, K, self.cos_cache, self.sin_cache)

        # ═══════════════════════════════════════════════════
        #  STEP 4: Flash Attention
        # ═══════════════════════════════════════════════════
        attn_out = flash_attention(Q, K, V, causal)
        # attn_out: [batch, seq, heads, head_dim]

        # ═══════════════════════════════════════════════════
        #  STEP 5: Output Projection
        # ═══════════════════════════════════════════════════
        attn_flat = attn_out.reshape(batch * seq_len, hidden_size)
        attn_proj = matmul_bias(attn_flat, self.w.W_o, self.w.b_o)

        # ═══════════════════════════════════════════════════
        #  STEP 6: Residual + LayerNorm (fused)
        # ═══════════════════════════════════════════════════
        residual_flat = residual.reshape(batch * seq_len, hidden_size)
        ffn_input = fused_residual_layernorm(
            attn_proj, residual_flat,
            self.w.ln2_gamma, self.w.ln2_beta, 1e-5
        )

        # Save new residual (attn_proj + residual)
        residual2_flat = attn_proj + residual_flat

        # ═══════════════════════════════════════════════════
        #  STEP 7: Feed-Forward Network
        # ═══════════════════════════════════════════════════
        # Up projection + GELU (fused)
        ffn_up = fused_bias_gelu(
            matmul_tiled(ffn_input, self.w.W_up),
            self.w.b_up
        )

        # Down projection
        ffn_down = matmul_bias(ffn_up, self.w.W_down, self.w.b_down)

        # ═══════════════════════════════════════════════════
        #  STEP 8: Final Residual Add
        # ═══════════════════════════════════════════════════
        output_flat = ffn_down + residual2_flat

        return output_flat.reshape(batch, seq_len, hidden_size)


class MiniTransformer:
    """
    Complete mini transformer model.
    Multiple layers + embedding + final LM head.
    ALL operations use our custom CUDA kernels.
    """

    def __init__(self, vocab_size, hidden_size, num_heads, num_layers,
                 ffn_size, max_seq_len, device='cuda'):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.device = device

        # Token embeddings
        scale = 1.0 / math.sqrt(hidden_size)
        self.token_embedding = torch.randn(
            vocab_size, hidden_size, device=device
        ) * scale

        # RoPE cache (shared across layers)
        head_dim = hidden_size // num_heads
        self.cos_cache, self.sin_cache = rope_precompute_freqs(
            max_seq_len, head_dim
        )

        # Transformer layers
        self.layers = []
        for i in range(num_layers):
            weights = TransformerWeights(hidden_size, num_heads, ffn_size, device)
            layer = TransformerLayer(weights, self.cos_cache, self.sin_cache)
            self.layers.append(layer)

        # Final layer norm
        self.final_ln_gamma = torch.ones(hidden_size, device=device)
        self.final_ln_beta = torch.zeros(hidden_size, device=device)

        # LM Head (weight-tied with embedding)
        self.lm_head = self.token_embedding  # [vocab, hidden]

    def forward(self, token_ids):
        """
        Full forward pass.

        Args:
            token_ids: [batch, seq_len] integer token IDs

        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        batch, seq_len = token_ids.shape

        # ── Embedding Lookup ─────────────────────────────
        # Gather embeddings for each token
        x = self.token_embedding[token_ids]  # [batch, seq, hidden]

        # ── Transformer Layers ───────────────────────────
        for layer in self.layers:
            x = layer.forward(x, causal=True)

        # ── Final LayerNorm ──────────────────────────────
        x_flat = x.reshape(batch * seq_len, self.hidden_size)
        x_norm = layernorm_warp(
            x_flat, self.final_ln_gamma, self.final_ln_beta, 1e-5
        )

        # ── LM Head (logits) ────────────────────────────
        # logits = x_norm @ lm_head^T
        logits = matmul_tiled(x_norm, self.lm_head.t().contiguous())

        return logits.reshape(batch, seq_len, self.vocab_size)

    def compute_loss(self, token_ids):
        """
        Compute cross-entropy loss for next-token prediction.

        Args:
            token_ids: [batch, seq_len]

        Returns:
            loss: scalar tensor
        """
        logits = self.forward(token_ids)

        # Shift: predict token[i+1] from position[i]
        # logits: [batch, seq-1, vocab]
        # targets: [batch, seq-1]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = token_ids[:, 1:].contiguous()

        batch, seq_minus_1, vocab = shift_logits.shape
        flat_logits = shift_logits.reshape(batch * seq_minus_1, vocab)
        flat_targets = shift_targets.reshape(batch * seq_minus_1)

        loss = cross_entropy(flat_logits, flat_targets)
        return loss

    def total_params(self):
        total = self.token_embedding.numel()
        total += self.final_ln_gamma.numel()
        total += self.final_ln_beta.numel()
        for layer in self.layers:
            total += layer.w.total_params()
        return total