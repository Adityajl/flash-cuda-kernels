import torch
import torch.nn.functional as F
import time
import math
from flash_kernels import attention_naive, flash_attention


def benchmark(fn, warmup=30, iters=100):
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


def pytorch_sdpa(Q, K, V, causal=False):
    """PyTorch scaled_dot_product_attention."""
    Q_t = Q.permute(0, 2, 1, 3)
    K_t = K.permute(0, 2, 1, 3)
    V_t = V.permute(0, 2, 1, 3)
    out = F.scaled_dot_product_attention(Q_t, K_t, V_t, is_causal=causal)
    return out.permute(0, 2, 1, 3).contiguous()


def main():
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Non-causal attention ──────────────────────────────
    print()
    print("=" * 80)
    print(" Flash Attention vs Naive vs PyTorch SDPA (Non-Causal)")
    print("=" * 80)
    print(f"{'Config':<35} {'Naive':>10} {'Flash':>10} {'PyTorch':>10} {'Flash/PT':>10}")
    print(f"{'(batch, seq, heads, dim)':<35} {'(ms)':>10} {'(ms)':>10} {'(ms)':>10} {'':>10}")
    print("-" * 75)

    # Keep sizes small for GTX 1650
    configs = [
        (1, 16, 4, 32),
        (1, 32, 4, 32),
        (1, 64, 4, 32),
        (1, 128, 4, 32),
        (1, 256, 2, 32),
        (2, 64, 4, 32),
        (1, 64, 4, 64),
        (1, 128, 4, 64),
    ]

    for batch, seq, heads, dim in configs:
        Q = torch.randn(batch, seq, heads, dim, device=device)
        K = torch.randn(batch, seq, heads, dim, device=device)
        V = torch.randn(batch, seq, heads, dim, device=device)

        try:
            t_naive = benchmark(lambda: attention_naive(Q, K, V, False))
        except Exception:
            t_naive = float('nan')

        try:
            t_flash = benchmark(lambda: flash_attention(Q, K, V, False))
        except Exception:
            t_flash = float('nan')

        try:
            t_pytorch = benchmark(lambda: pytorch_sdpa(Q, K, V, False))
        except Exception:
            t_pytorch = float('nan')

        ratio = t_pytorch / t_flash if t_flash > 0 else 0

        config = f"({batch}, {seq}, {heads}, {dim})"
        print(f"{config:<35} {t_naive:>10.4f} {t_flash:>10.4f} {t_pytorch:>10.4f} {ratio:>9.2f}x")

    # ── Causal attention ──────────────────────────────────
    print()
    print("=" * 80)
    print(" Flash Attention vs PyTorch SDPA (Causal)")
    print("=" * 80)
    print(f"{'Config':<35} {'Flash':>10} {'PyTorch':>10} {'Speedup':>10}")
    print("-" * 65)

    for batch, seq, heads, dim in configs:
        Q = torch.randn(batch, seq, heads, dim, device=device)
        K = torch.randn(batch, seq, heads, dim, device=device)
        V = torch.randn(batch, seq, heads, dim, device=device)

        try:
            t_flash = benchmark(lambda: flash_attention(Q, K, V, True))
        except Exception:
            t_flash = float('nan')

        try:
            t_pytorch = benchmark(lambda: pytorch_sdpa(Q, K, V, True))
        except Exception:
            t_pytorch = float('nan')

        ratio = t_pytorch / t_flash if t_flash > 0 else 0

        config = f"({batch}, {seq}, {heads}, {dim})"
        print(f"{config:<35} {t_flash:>10.4f} {t_pytorch:>10.4f} {ratio:>9.2f}x")

    # ── Memory comparison ─────────────────────────────────
    print()
    print("=" * 80)
    print(" Memory Usage Comparison")
    print("=" * 80)

    for seq in [32, 64, 128, 256]:
        Q = torch.randn(1, seq, 4, 32, device=device)
        K = torch.randn(1, seq, 4, 32, device=device)
        V = torch.randn(1, seq, 4, 32, device=device)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated()
        _ = flash_attention(Q, K, V)
        flash_mem = torch.cuda.max_memory_allocated() - mem_before

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated()
        _ = attention_naive(Q, K, V)
        naive_mem = torch.cuda.max_memory_allocated() - mem_before

        print(f"  seq={seq:<6}  Flash: {flash_mem/1024:.0f} KB  |  Naive: {naive_mem/1024:.0f} KB  |  Saved: {(naive_mem-flash_mem)/1024:.0f} KB")

    print()


if __name__ == "__main__":
    main()