"""
Benchmarking infrastructure — used for all future kernels.
Validates that our measurement methodology is correct.
"""

import torch
import time
import argparse
from flash_kernels import vector_add


def benchmark_kernel(fn, *args, warmup=50, iters=200):
    """
    Benchmark a CUDA kernel with proper warmup and synchronization.

    Returns:
        dict with median_ms, mean_ms, min_ms, max_ms
    """
    # Warmup (critical — first CUDA calls have overhead)
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    # Timed iterations
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()

        fn(*args)

        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    times.sort()
    return {
        "median_ms": times[len(times) // 2],
        "mean_ms": sum(times) / len(times),
        "min_ms": times[0],
        "max_ms": times[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10_000_000)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    n = args.n

    a = torch.randn(n, device=device)
    b = torch.randn(n, device=device)

    # Benchmark our kernel
    ours = benchmark_kernel(vector_add, a, b)

    # Benchmark PyTorch
    pytorch_fn = lambda: torch.add(a, b)
    theirs = benchmark_kernel(pytorch_fn)

    # Report
    print(f"\n{'='*60}")
    print(f" Vector Add Benchmark — n={n:,}")
    print(f"{'='*60}")
    print(f" {'Metric':<20} {'Ours (ms)':>12} {'PyTorch (ms)':>14} {'Ratio':>8}")
    print(f" {'-'*20} {'-'*12} {'-'*14} {'-'*8}")

    for key in ["median_ms", "mean_ms", "min_ms"]:
        ratio = ours[key] / theirs[key] if theirs[key] > 0 else float('inf')
        label = key.replace("_ms", "").capitalize()
        print(f" {label:<20} {ours[key]:>12.4f} {theirs[key]:>14.4f} {ratio:>7.2f}x")

    # Memory bandwidth analysis
    bytes_transferred = 3 * n * 4  # read a, read b, write c (float32)
    bandwidth_gbps = (bytes_transferred / 1e9) / (ours["median_ms"] / 1000)
    print(f"\n Effective bandwidth: {bandwidth_gbps:.1f} GB/s")
    print(f" (A100 peak HBM: ~2039 GB/s)")
    print(f" Bandwidth utilization: "
          f"{bandwidth_gbps / 2039 * 100:.1f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()