import torch
import torch.nn.functional as F
import time
from flash_kernels import (
    softmax_naive, softmax_smem, softmax_online, softmax_causal,
    rope_precompute_freqs, rope_forward, rope_forward_qk,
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

    # ── Softmax Benchmark ─────────────────────────────────
    print()
    print("=" * 70)
    print(" Softmax: Naive vs SharedMem vs Online vs PyTorch")
    print("=" * 70)
    print(f"{'Config':<20} {'Naive':>10} {'SmMem':>10} {'Online':>10} {'PyTorch':>10} {'Best/PT':>10}")
    print("-" * 70)

    for rows, cols in [(32, 64), (32, 256), (32, 512), (64, 256), (128, 256), (256, 256)]:
        x = torch.randn(rows, cols, device=device)

        t_naive = benchmark(lambda: softmax_naive(x))
        t_smem = benchmark(lambda: softmax_smem(x))
        t_online = benchmark(lambda: softmax_online(x))
        t_pt = benchmark(lambda: F.softmax(x, dim=-1))

        best = min(t_naive, t_smem, t_online)
        speedup = t_pt / best

        config = f"({rows}, {cols})"
        print(f"{config:<20} {t_naive:>10.4f} {t_smem:>10.4f} {t_online:>10.4f} {t_pt:>10.4f} {speedup:>9.2f}x")

    # ── Causal Softmax Benchmark ─────────────────────────
    print()
    print("=" * 70)
    print(" Causal Softmax: Ours vs PyTorch (masked_fill + softmax)")
    print("=" * 70)
    print(f"{'Seq Len':<20} {'Ours (ms)':>12} {'PyTorch (ms)':>14} {'Speedup':>10}")
    print("-" * 56)

    for seq_len in [32, 64, 128, 256, 512]:
        x = torch.randn(seq_len, seq_len, device=device)

        t_ours = benchmark(lambda: softmax_causal(x, seq_len))

        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        def pt_causal():
            masked = x.masked_fill(mask, float('-inf'))
            return F.softmax(masked, dim=-1)

        t_pt = benchmark(pt_causal)

        print(f"{seq_len:<20} {t_ours:>12.4f} {t_pt:>14.4f} {t_pt/t_ours:>9.2f}x")

    # ── RoPE Benchmark ────────────────────────────────────
    print()
    print("=" * 70)
    print(" RoPE: Our Kernel vs PyTorch Reference")
    print("=" * 70)
    print(f"{'Config':<30} {'Single':>10} {'Fused QK':>10} {'PT Ref':>10} {'Speedup':>10}")
    print("-" * 70)

    for batch, seq, heads, dim in [(1, 64, 8, 64), (2, 128, 8, 64), (4, 64, 8, 64), (2, 256, 8, 64)]:
        q = torch.randn(batch, seq, heads, dim, device=device)
        k = torch.randn(batch, seq, heads, dim, device=device)

        cos_cache, sin_cache = rope_precompute_freqs(seq, dim)

        t_single = benchmark(lambda: rope_forward(q, cos_cache, sin_cache))
        t_fused = benchmark(lambda: rope_forward_qk(q, k, cos_cache, sin_cache))

        # PyTorch reference
        half = dim // 2
        cos_b = cos_cache[:seq].unsqueeze(0).unsqueeze(2)
        sin_b = sin_cache[:seq].unsqueeze(0).unsqueeze(2)

        def pt_rope():
            q_e, q_o = q[..., :half], q[..., half:]
            return torch.cat([q_e * cos_b - q_o * sin_b, q_e * sin_b + q_o * cos_b], dim=-1)

        t_pt = benchmark(pt_rope)

        config = f"({batch}, {seq}, {heads}, {dim})"
        print(f"{config:<30} {t_single:>10.4f} {t_fused:>10.4f} {t_pt:>10.4f} {t_pt/t_fused:>9.2f}x")

    print()


if __name__ == "__main__":
    main()