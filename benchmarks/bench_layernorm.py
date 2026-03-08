import torch
import torch.nn as nn
import time
from flash_kernels import layernorm_naive, layernorm_smem, layernorm_warp


def benchmark(fn, *args, warmup=50, iters=200):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn(*args)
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
    print()

    configs = [
        (32, 256),
        (32, 512),
        (32, 768),
        (64, 256),
        (64, 768),
        (128, 256),
        (128, 768),
    ]

    print(f"{'Config':<20} {'Naive':>10} {'SmMem':>10} {'Warp':>10} {'PyTorch':>10} {'Speedup':>10}")
    print(f"{'(batch, hidden)':<20} {'(ms)':>10} {'(ms)':>10} {'(ms)':>10} {'(ms)':>10} {'(warp/pt)':>10}")
    print("-" * 70)

    for batch_size, hidden_size in configs:
        x = torch.randn(batch_size, hidden_size, device=device)
        gamma = torch.ones(hidden_size, device=device)
        beta = torch.zeros(hidden_size, device=device)
        eps = 1e-5

        ln = nn.LayerNorm(hidden_size, eps=eps, device=device)
        with torch.no_grad():
            ln.weight.fill_(1.0)
            ln.bias.fill_(0.0)

        t_pytorch = benchmark(lambda: ln(x))
        t_naive = benchmark(lambda: layernorm_naive(x, gamma, beta, eps))
        t_smem = benchmark(lambda: layernorm_smem(x, gamma, beta, eps))
        t_warp = benchmark(lambda: layernorm_warp(x, gamma, beta, eps))

        speedup = t_pytorch["median_ms"] / t_warp["median_ms"]

        config_str = f"({batch_size}, {hidden_size})"
        print(f"{config_str:<20} "
              f"{t_naive['median_ms']:>10.4f} "
              f"{t_smem['median_ms']:>10.4f} "
              f"{t_warp['median_ms']:>10.4f} "
              f"{t_pytorch['median_ms']:>10.4f} "
              f"{speedup:>9.2f}x")

    print()
    print("Speedup > 1.0x = our kernel FASTER than PyTorch")


if __name__ == "__main__":
    main()