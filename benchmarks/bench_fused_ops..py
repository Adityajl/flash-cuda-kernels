import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from flash_kernels import (
    gelu_forward,
    fused_residual_layernorm,
    residual_add,
    layernorm_warp,
    fused_bias_gelu,
)


def benchmark(fn, warmup=50, iters=200):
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
    return times[len(times) // 2]


def main():
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # ── GELU Benchmark ───────────────────────────────────────
    print("=" * 65)
    print(" GELU: Our Kernel vs PyTorch")
    print("=" * 65)
    print(f"{'Size':<20} {'Ours (ms)':>12} {'PyTorch (ms)':>14} {'Speedup':>10}")
    print("-" * 56)

    for n in [10_000, 100_000, 500_000, 1_000_000]:
        x = torch.randn(n, device=device)

        t_ours = benchmark(lambda: gelu_forward(x))
        t_pt = benchmark(lambda: F.gelu(x, approximate="tanh"))

        print(f"{n:<20} {t_ours:>12.4f} {t_pt:>14.4f} {t_pt/t_ours:>9.2f}x")

    # ── Fused Residual + LN Benchmark ────────────────────────
    print()
    print("=" * 65)
    print(" Fused Residual+LayerNorm vs Unfused (2 separate kernels)")
    print("=" * 65)
    print(f"{'Config':<20} {'Fused (ms)':>12} {'Unfused (ms)':>14} {'Speedup':>10}")
    print("-" * 56)

    for batch, hidden in [(32, 256), (32, 768), (64, 256), (64, 768), (128, 768)]:
        x = torch.randn(batch, hidden, device=device)
        res = torch.randn(batch, hidden, device=device)
        gamma = torch.ones(hidden, device=device)
        beta = torch.zeros(hidden, device=device)
        eps = 1e-5

        # Fused
        t_fused = benchmark(
            lambda: fused_residual_layernorm(x, res, gamma, beta, eps)
        )

        # Unfused: residual_add then layernorm_warp
        def unfused():
            added = residual_add(x, res)
            return layernorm_warp(added, gamma, beta, eps)

        t_unfused = benchmark(unfused)

        config = f"({batch}, {hidden})"
        print(f"{config:<20} {t_fused:>12.4f} {t_unfused:>14.4f} {t_unfused/t_fused:>9.2f}x")

    # ── Fused Bias + GELU Benchmark ──────────────────────────
    print()
    print("=" * 65)
    print(" Fused Bias+GELU vs Unfused (bias add + GELU separate)")
    print("=" * 65)
    print(f"{'Config':<20} {'Fused (ms)':>12} {'Unfused (ms)':>14} {'Speedup':>10}")
    print("-" * 56)

    for batch, hidden in [(32, 256), (32, 768), (64, 768), (128, 768)]:
        x = torch.randn(batch, hidden, device=device)
        bias = torch.randn(hidden, device=device)

        t_fused = benchmark(
            lambda: fused_bias_gelu(x, bias)
        )

        def unfused():
            return F.gelu(x + bias, approximate="tanh")

        t_unfused = benchmark(unfused)

        config = f"({batch}, {hidden})"
        print(f"{config:<20} {t_fused:>12.4f} {t_unfused:>14.4f} {t_unfused/t_fused:>9.2f}x")

    print()


if __name__ == "__main__":
    main()