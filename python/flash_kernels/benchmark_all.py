"""
Master benchmark — runs ALL kernels and produces a complete report.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math
from flash_kernels import (
    vector_add,
    layernorm_naive, layernorm_smem, layernorm_warp,
    gelu_forward,
    fused_residual_layernorm, residual_add,
    fused_bias_gelu,
    softmax_naive, softmax_smem, softmax_online,
    rope_precompute_freqs, rope_forward, rope_forward_qk,
    attention_naive, flash_attention,
    matmul_naive, matmul_tiled, matmul_bias,
    cross_entropy,
)
from flash_kernels.transformer import MiniTransformer


def bench(fn, warmup=30, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - s) * 1000)
    times.sort()
    return times[len(times) // 2]


def main():
    device = 'cuda'
    gpu = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9

    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " FLASH-KERNELS — Complete Benchmark Report".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  GPU: {gpu:<60} ║")
    print(f"║  Memory: {mem:.1f} GB{' ' * (55 - len(f'{mem:.1f}'))}║")
    print(f"║  PyTorch: {torch.__version__:<57} ║")
    print(f"║  CUDA: {torch.version.cuda:<60} ║")
    print("╚" + "═" * 68 + "╝")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 1. ELEMENT-WISE OPERATIONS")
    print("=" * 70)

    results = []

    # Vector Add
    for n in [100_000, 1_000_000]:
        a = torch.randn(n, device=device)
        b = torch.randn(n, device=device)
        t_ours = bench(lambda: vector_add(a, b))
        t_pt = bench(lambda: a + b)
        results.append(("VectorAdd", f"n={n//1000}K", t_ours, t_pt))

    # GELU
    for n in [100_000, 1_000_000]:
        x = torch.randn(n, device=device)
        t_ours = bench(lambda: gelu_forward(x))
        t_pt = bench(lambda: F.gelu(x, approximate="tanh"))
        results.append(("GELU", f"n={n//1000}K", t_ours, t_pt))

    print(f"{'Kernel':<20} {'Size':<15} {'Ours (ms)':>10} {'PyTorch':>10} {'Ratio':>8}")
    print("-" * 63)
    for name, size, t_o, t_p in results:
        print(f"{name:<20} {size:<15} {t_o:>10.4f} {t_p:>10.4f} {t_o/t_p:>7.2f}x")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 2. LAYER NORMALIZATION")
    print("=" * 70)

    results = []
    for b_s, h in [(32, 256), (64, 512), (128, 768)]:
        x = torch.randn(b_s, h, device=device)
        g = torch.ones(h, device=device)
        bt = torch.zeros(h, device=device)

        t_naive = bench(lambda: layernorm_naive(x, g, bt, 1e-5))
        t_smem = bench(lambda: layernorm_smem(x, g, bt, 1e-5))
        t_warp = bench(lambda: layernorm_warp(x, g, bt, 1e-5))

        ln = nn.LayerNorm(h, device=device)
        with torch.no_grad():
            ln.weight.fill_(1.0)
            ln.bias.fill_(0.0)
        t_pt = bench(lambda: ln(x))

        results.append((f"({b_s},{h})", t_naive, t_smem, t_warp, t_pt))

    print(f"{'Config':<15} {'Naive':>10} {'SmMem':>10} {'Warp':>10} {'PyTorch':>10} {'Warp/PT':>8}")
    print("-" * 63)
    for cfg, tn, ts, tw, tp in results:
        print(f"{cfg:<15} {tn:>10.4f} {ts:>10.4f} {tw:>10.4f} {tp:>10.4f} {tw/tp:>7.2f}x")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 3. FUSED OPERATIONS")
    print("=" * 70)

    results = []
    for b_s, h in [(32, 256), (64, 512), (128, 768)]:
        x = torch.randn(b_s, h, device=device)
        res = torch.randn(b_s, h, device=device)
        g = torch.ones(h, device=device)
        bt = torch.zeros(h, device=device)
        bias = torch.randn(h, device=device)

        # Fused Res+LN vs unfused
        t_fused = bench(lambda: fused_residual_layernorm(x, res, g, bt, 1e-5))

        def unfused_res_ln():
            added = x + res
            return F.layer_norm(added, [h], g, bt, 1e-5)
        t_unfused = bench(unfused_res_ln)

        # Fused Bias+GELU vs unfused
        t_bg_fused = bench(lambda: fused_bias_gelu(x, bias))
        t_bg_unfused = bench(lambda: F.gelu(x + bias, approximate="tanh"))

        results.append((f"({b_s},{h})", t_fused, t_unfused, t_bg_fused, t_bg_unfused))

    print(f"{'Config':<15} {'Res+LN':>10} {'Unfused':>10} {'B+GELU':>10} {'Unfused':>10}")
    print(f"{'':15} {'Fused':>10} {'':>10} {'Fused':>10} {'':>10}")
    print("-" * 55)
    for cfg, tf, tu, tbf, tbu in results:
        print(f"{cfg:<15} {tf:>10.4f} {tu:>10.4f} {tbf:>10.4f} {tbu:>10.4f}")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 4. SOFTMAX")
    print("=" * 70)

    results = []
    for r, c in [(32, 128), (64, 256), (128, 512)]:
        x = torch.randn(r, c, device=device)
        t_naive = bench(lambda: softmax_naive(x))
        t_smem = bench(lambda: softmax_smem(x))
        t_online = bench(lambda: softmax_online(x))
        t_pt = bench(lambda: F.softmax(x, dim=-1))
        results.append((f"({r},{c})", t_naive, t_smem, t_online, t_pt))

    print(f"{'Config':<15} {'Naive':>10} {'SmMem':>10} {'Online':>10} {'PyTorch':>10}")
    print("-" * 55)
    for cfg, tn, ts, to_, tp in results:
        print(f"{cfg:<15} {tn:>10.4f} {ts:>10.4f} {to_:>10.4f} {tp:>10.4f}")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 5. MATRIX MULTIPLICATION")
    print("=" * 70)

    results = []
    for M, K, N in [(64, 64, 64), (128, 128, 128), (256, 256, 256)]:
        A = torch.randn(M, K, device=device)
        B = torch.randn(K, N, device=device)
        t_naive = bench(lambda: matmul_naive(A, B))
        t_tiled = bench(lambda: matmul_tiled(A, B))
        t_pt = bench(lambda: torch.mm(A, B))
        results.append((f"({M},{K},{N})", t_naive, t_tiled, t_pt))

    print(f"{'Config':<20} {'Naive':>10} {'Tiled':>10} {'PyTorch':>10} {'Tiled/PT':>10}")
    print("-" * 60)
    for cfg, tn, tt, tp in results:
        print(f"{cfg:<20} {tn:>10.4f} {tt:>10.4f} {tp:>10.4f} {tt/tp:>9.2f}x")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 6. ROPE (Rotary Position Embeddings)")
    print("=" * 70)

    results = []
    for b, s, h, d in [(1, 32, 4, 32), (2, 64, 4, 64), (1, 128, 8, 64)]:
        q = torch.randn(b, s, h, d, device=device)
        k = torch.randn(b, s, h, d, device=device)
        cos, sin = rope_precompute_freqs(s, d)

        t_single = bench(lambda: rope_forward(q, cos, sin))
        t_fused = bench(lambda: rope_forward_qk(q, k, cos, sin))

        half = d // 2
        cb = cos[:s].unsqueeze(0).unsqueeze(2)
        sb = sin[:s].unsqueeze(0).unsqueeze(2)
        def pt_rope():
            qe, qo = q[..., :half], q[..., half:]
            return torch.cat([qe * cb - qo * sb, qe * sb + qo * cb], dim=-1)
        t_pt = bench(pt_rope)

        results.append((f"({b},{s},{h},{d})", t_single, t_fused, t_pt))

    print(f"{'Config':<25} {'Single':>10} {'Fused QK':>10} {'PyTorch':>10}")
    print("-" * 55)
    for cfg, ts, tf, tp in results:
        print(f"{cfg:<25} {ts:>10.4f} {tf:>10.4f} {tp:>10.4f}")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 7. FLASH ATTENTION")
    print("=" * 70)

    results = []
    for b, s, h, d in [(1, 16, 4, 32), (1, 32, 4, 32), (1, 64, 4, 32), (1, 128, 2, 32)]:
        Q = torch.randn(b, s, h, d, device=device)
        K = torch.randn(b, s, h, d, device=device)
        V = torch.randn(b, s, h, d, device=device)

        try:
            t_naive = bench(lambda: attention_naive(Q, K, V, True), warmup=10, iters=30)
        except Exception:
            t_naive = float('nan')

        try:
            t_flash = bench(lambda: flash_attention(Q, K, V, True), warmup=10, iters=30)
        except Exception:
            t_flash = float('nan')

        Qt = Q.permute(0, 2, 1, 3)
        Kt = K.permute(0, 2, 1, 3)
        Vt = V.permute(0, 2, 1, 3)
        try:
            t_pt = bench(lambda: F.scaled_dot_product_attention(Qt, Kt, Vt, is_causal=True), warmup=10, iters=30)
        except Exception:
            t_pt = float('nan')

        results.append((f"({b},{s},{h},{d})", t_naive, t_flash, t_pt))

    print(f"{'Config':<25} {'Naive':>10} {'Flash':>10} {'PyTorch':>10}")
    print("-" * 55)
    for cfg, tn, tf, tp in results:
        print(f"{cfg:<25} {tn:>10.4f} {tf:>10.4f} {tp:>10.4f}")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 8. CROSS-ENTROPY LOSS")
    print("=" * 70)

    results = []
    for b, v in [(8, 100), (32, 500), (64, 1000)]:
        logits = torch.randn(b, v, device=device)
        targets = torch.randint(0, v, (b,), device=device)
        t_ours = bench(lambda: cross_entropy(logits, targets))
        t_pt = bench(lambda: F.cross_entropy(logits, targets))
        results.append((f"({b},{v})", t_ours, t_pt))

    print(f"{'Config':<20} {'Ours':>10} {'PyTorch':>10} {'Ratio':>10}")
    print("-" * 50)
    for cfg, to_, tp in results:
        print(f"{cfg:<20} {to_:>10.4f} {tp:>10.4f} {to_/tp:>9.2f}x")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" 9. FULL TRANSFORMER MODEL")
    print("=" * 70)

    model = MiniTransformer(100, 64, 4, 2, 256, 64, device)
    tokens = torch.randint(0, 100, (1, 32), device=device)

    t_fwd = bench(lambda: model.forward(tokens), warmup=10, iters=30)
    t_loss = bench(lambda: model.compute_loss(tokens), warmup=10, iters=30)

    torch.cuda.reset_peak_memory_stats()
    _ = model.forward(tokens)
    peak_mem = torch.cuda.max_memory_allocated() / 1e6

    print(f"  Model:      {model.total_params():,} parameters")
    print(f"  Config:     vocab=100, hidden=64, heads=4, layers=2")
    print(f"  Input:      (1, 32) tokens")
    print(f"  Forward:    {t_fwd:.4f} ms")
    print(f"  Loss:       {t_loss:.4f} ms")
    print(f"  Peak Mem:   {peak_mem:.1f} MB")
    print(f"  Throughput: {32 / (t_fwd / 1000):.0f} tokens/sec")

    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print(" KERNEL INVENTORY")
    print("=" * 70)

    kernels = [
        ("vector_add",                  "Element-wise addition",          "Step 1"),
        ("layernorm_naive",             "LayerNorm — single thread/row",  "Step 2"),
        ("layernorm_smem",              "LayerNorm — shared memory",      "Step 2"),
        ("layernorm_warp",              "LayerNorm — warp shuffle",       "Step 2"),
        ("gelu_forward",                "GELU activation (+ vec4)",       "Step 3"),
        ("residual_add",                "Residual addition",              "Step 3"),
        ("fused_residual_layernorm",    "Fused Residual + LayerNorm",     "Step 3"),
        ("fused_bias_gelu",             "Fused Bias + GELU",             "Step 3"),
        ("softmax_naive",               "Softmax — single thread/row",    "Step 4"),
        ("softmax_smem",                "Softmax — shared memory",        "Step 4"),
        ("softmax_online",              "Softmax — online algorithm",     "Step 4"),
        ("softmax_causal",              "Softmax — causal mask",          "Step 4"),
        ("rope_precompute_freqs",       "RoPE frequency cache",           "Step 4"),
        ("rope_forward",                "RoPE — single tensor",           "Step 4"),
        ("rope_forward_qk",             "RoPE — fused Q+K",              "Step 4"),
        ("attention_naive",             "Attention — standard",           "Step 5"),
        ("flash_attention",             "Flash Attention v2",             "Step 5"),
        ("flash_attention_forward",     "Flash Attention + LSE",          "Step 5"),
        ("matmul_naive",                "MatMul — naive",                 "Step 6"),
        ("matmul_tiled",                "MatMul — tiled shared memory",   "Step 6"),
        ("matmul_bias",                 "MatMul + bias",                  "Step 6"),
        ("cross_entropy",               "Fused Cross-Entropy loss",       "Step 6"),
    ]

    print(f"  {'#':<4} {'Kernel':<35} {'Description':<30} {'Step':<8}")
    print("  " + "-" * 77)
    for i, (name, desc, step) in enumerate(kernels, 1):
        print(f"  {i:<4} {name:<35} {desc:<30} {step:<8}")

    print(f"\n  Total: {len(kernels)} custom CUDA kernels")
    print()


if __name__ == "__main__":
    main()