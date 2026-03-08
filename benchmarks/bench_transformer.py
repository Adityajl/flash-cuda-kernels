"""
Full Transformer Layer Benchmark
Compare our all-custom-CUDA implementation vs PyTorch native.
"""

import torch
import torch.nn as nn
import time
from flash_kernels.transformer import TransformerWeights, TransformerLayer, MiniTransformer
from flash_kernels import rope_precompute_freqs


def benchmark(fn, warmup=20, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)

    times.sort()
    return {
        "median_ms": times[len(times) // 2],
        "mean_ms": sum(times) / len(times),
        "min_ms": times[0],
    }


def main():
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ══════════════════════════════════════════════════════
    #  Single Transformer Layer Benchmark
    # ══════════════════════════════════════════════════════
    print()
    print("=" * 70)
    print(" Single Transformer Layer: Our CUDA Kernels vs PyTorch")
    print("=" * 70)
    print(f"{'Config':<35} {'Ours (ms)':>12} {'PyTorch (ms)':>14} {'Ratio':>10}")
    print("-" * 71)

    configs = [
        # (batch, seq, hidden, heads, ffn)
        (1, 16, 64, 4, 256),
        (1, 32, 64, 4, 256),
        (1, 16, 128, 4, 512),
        (1, 32, 128, 4, 512),
        (2, 16, 64, 4, 256),
    ]

    for batch, seq, hidden, heads, ffn in configs:
        head_dim = hidden // heads

        # ── Our implementation ────────────────────────
        weights = TransformerWeights(hidden, heads, ffn, device)
        cos, sin = rope_precompute_freqs(seq, head_dim)
        layer = TransformerLayer(weights, cos, sin)

        x_ours = torch.randn(batch, seq, hidden, device=device)
        t_ours = benchmark(lambda: layer.forward(x_ours))

        # ── PyTorch native ────────────────────────────
        pt_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=ffn,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            device=device,
        )

        x_pt = torch.randn(batch, seq, hidden, device=device)
        mask = nn.Transformer.generate_square_subsequent_mask(seq, device=device)

        with torch.no_grad():
            t_pt = benchmark(lambda: pt_layer(x_pt, src_mask=mask))

        ratio = t_ours["median_ms"] / t_pt["median_ms"]
        config = f"({batch}, {seq}, {hidden}, {heads})"
        print(f"{config:<35} {t_ours['median_ms']:>12.4f} {t_pt['median_ms']:>14.4f} {ratio:>9.2f}x")

    # ══════════════════════════════════════════════════════
    #  Full Model Forward Pass
    # ══════════════════════════════════════════════════════
    print()
    print("=" * 70)
    print(" Full Mini Transformer Model")
    print("=" * 70)

    model_configs = [
        # (vocab, hidden, heads, layers, ffn, max_seq)
        (100, 64, 4, 2, 256, 32),
        (200, 64, 4, 4, 256, 32),
        (100, 128, 4, 2, 512, 32),
    ]

    for vocab, hidden, heads, layers, ffn, max_seq in model_configs:
        model = MiniTransformer(vocab, hidden, heads, layers, ffn, max_seq, device)

        seq = 16
        tokens = torch.randint(0, vocab, (1, seq), device=device)

        t = benchmark(lambda: model.forward(tokens))
        t_loss = benchmark(lambda: model.compute_loss(tokens))

        # Memory usage
        torch.cuda.reset_peak_memory_stats()
        _ = model.forward(tokens)
        mem = torch.cuda.max_memory_allocated() / 1e6

        print(f"  Config: vocab={vocab}, hidden={hidden}, heads={heads}, layers={layers}")
        print(f"    Params:     {model.total_params():,}")
        print(f"    Forward:    {t['median_ms']:.4f} ms")
        print(f"    Loss:       {t_loss['median_ms']:.4f} ms")
        print(f"    Peak mem:   {mem:.1f} MB")
        print()

    # ══════════════════════════════════════════════════════
    #  Kernel-by-Kernel Breakdown
    # ══════════════════════════════════════════════════════
    print("=" * 70)
    print(" Kernel-by-Kernel Breakdown (1 layer, batch=1, seq=16, hidden=64)")
    print("=" * 70)

    from flash_kernels import (
        layernorm_warp, matmul_tiled, matmul_bias,
        flash_attention, fused_residual_layernorm,
        fused_bias_gelu, rope_forward_qk, cross_entropy,
    )

    batch, seq, hidden, heads = 1, 16, 64, 4
    head_dim = hidden // heads
    ffn = 256

    x = torch.randn(batch * seq, hidden, device=device)
    gamma = torch.ones(hidden, device=device)
    beta = torch.zeros(hidden, device=device)
    W = torch.randn(hidden, hidden, device=device) * 0.02
    b = torch.zeros(hidden, device=device)
    W_up = torch.randn(hidden, ffn, device=device) * 0.02
    b_up = torch.zeros(ffn, device=device)
    W_down = torch.randn(ffn, hidden, device=device) * 0.02
    b_down = torch.zeros(hidden, device=device)
    cos, sin = rope_precompute_freqs(seq, head_dim)

    Q = torch.randn(batch, seq, heads, head_dim, device=device)
    K = torch.randn(batch, seq, heads, head_dim, device=device)
    V = torch.randn(batch, seq, heads, head_dim, device=device)

    res = torch.randn(batch * seq, hidden, device=device)

    logits = torch.randn(batch * seq, 100, device=device)
    targets = torch.randint(0, 100, (batch * seq,), device=device)

    kernels = {
        "LayerNorm":            lambda: layernorm_warp(x, gamma, beta, 1e-5),
        "MatMul (tiled)":       lambda: matmul_tiled(x, W),
        "MatMul+Bias":          lambda: matmul_bias(x, W, b),
        "RoPE (Q+K fused)":     lambda: rope_forward_qk(Q, K, cos, sin),
        "Flash Attention":      lambda: flash_attention(Q, K, V, True),
        "Fused Res+LayerNorm":  lambda: fused_residual_layernorm(x, res, gamma, beta, 1e-5),
        "Fused Bias+GELU":      lambda: fused_bias_gelu(matmul_tiled(x, W_up), b_up),
        "Cross Entropy":        lambda: cross_entropy(logits, targets),
    }

    print(f"{'Kernel':<25} {'Time (ms)':>12}")
    print("-" * 37)

    total_time = 0
    for name, fn in kernels.items():
        t = benchmark(fn, warmup=50, iters=200)
        total_time += t["median_ms"]
        print(f"{name:<25} {t['median_ms']:>12.4f}")

    print("-" * 37)
    print(f"{'TOTAL':<25} {total_time:>12.4f}")
    print()


if __name__ == "__main__":
    main()