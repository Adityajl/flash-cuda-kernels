#!/usr/bin/env python3
"""
FLASH-KERNELS DEMO
==================
Complete Transformer inference engine built from scratch using pure CUDA.

Run: python demo.py
"""

import torch
import sys


def check_system():
    """Check system requirements."""
    print("Checking system...")

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        sys.exit(1)

    gpu = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu}")
    print(f"  Memory: {mem:.1f} GB")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")

    try:
        import flash_kernels
        if not flash_kernels.is_built():
            print("\nERROR: CUDA kernels not compiled!")
            print("Run: python build_ext.py build_ext --inplace")
            sys.exit(1)
        print(f"  flash-kernels: v{flash_kernels.__version__} ✓")
    except ImportError:
        print("\nERROR: flash_kernels not installed!")
        print("Run: cd python && pip install -e . && cd ..")
        sys.exit(1)

    print()
    return True


def demo_individual_kernels():
    """Test each kernel individually."""
    import torch.nn.functional as F
    import math
    from flash_kernels import (
        vector_add, layernorm_warp, gelu_forward,
        fused_residual_layernorm, fused_bias_gelu,
        softmax_online, flash_attention,
        matmul_tiled, cross_entropy,
        rope_precompute_freqs, rope_forward_qk,
    )

    device = 'cuda'

    print("=" * 60)
    print(" Testing Individual CUDA Kernels")
    print("=" * 60)

    # 1. Vector Add
    a = torch.randn(1000, device=device)
    b = torch.randn(1000, device=device)
    ok = torch.allclose(vector_add(a, b), a + b, atol=1e-6)
    print(f"  {'✓' if ok else '✗'} Vector Add")

    # 2. LayerNorm
    x = torch.randn(8, 256, device=device)
    g = torch.ones(256, device=device)
    bt = torch.zeros(256, device=device)
    ok = torch.allclose(layernorm_warp(x, g, bt, 1e-5),
                        F.layer_norm(x, [256], g, bt, 1e-5), atol=1e-5)
    print(f"  {'✓' if ok else '✗'} LayerNorm (warp shuffle)")

    # 3. GELU
    x = torch.randn(1000, device=device)
    ok = torch.allclose(gelu_forward(x), F.gelu(x, approximate="tanh"), atol=1e-5)
    print(f"  {'✓' if ok else '✗'} GELU Activation")

    # 4. Fused Residual + LayerNorm
    x = torch.randn(8, 256, device=device)
    res = torch.randn(8, 256, device=device)
    ok = torch.allclose(
        fused_residual_layernorm(x, res, g, bt, 1e-5),
        F.layer_norm(x + res, [256], g, bt, 1e-5), atol=1e-5)
    print(f"  {'✓' if ok else '✗'} Fused Residual + LayerNorm")

    # 5. Fused Bias + GELU
    x = torch.randn(8, 256, device=device)
    bias = torch.randn(256, device=device)
    ok = torch.allclose(fused_bias_gelu(x, bias),
                        F.gelu(x + bias, approximate="tanh"), atol=1e-5)
    print(f"  {'✓' if ok else '✗'} Fused Bias + GELU")

    # 6. Softmax
    x = torch.randn(8, 128, device=device)
    ok = torch.allclose(softmax_online(x), F.softmax(x, dim=-1), atol=1e-5)
    print(f"  {'✓' if ok else '✗'} Softmax (online)")

    # 7. RoPE
    cos, sin = rope_precompute_freqs(16, 32)
    q = torch.randn(1, 16, 4, 32, device=device)
    k = torch.randn(1, 16, 4, 32, device=device)
    q_r, k_r = rope_forward_qk(q, k, cos, sin)
    ok = torch.allclose(q.norm(dim=-1), q_r.norm(dim=-1), atol=1e-4)
    print(f"  {'✓' if ok else '✗'} RoPE (fused Q+K)")

    # 8. Flash Attention
    Q = torch.randn(1, 16, 2, 32, device=device)
    K = torch.randn(1, 16, 2, 32, device=device)
    V = torch.randn(1, 16, 2, 32, device=device)
    result = flash_attention(Q, K, V, False)
    scale = 1.0 / math.sqrt(32)
    Qt, Kt, Vt = Q.permute(0,2,1,3), K.permute(0,2,1,3), V.permute(0,2,1,3)
    scores = torch.matmul(Qt, Kt.transpose(-2,-1)) * scale
    expected = torch.matmul(F.softmax(scores, dim=-1), Vt).permute(0,2,1,3).contiguous()
    ok = torch.allclose(result, expected, atol=1e-3)
    print(f"  {'✓' if ok else '✗'} Flash Attention")

    # 9. MatMul
    A = torch.randn(32, 64, device=device)
    B = torch.randn(64, 32, device=device)
    ok = torch.allclose(matmul_tiled(A, B), torch.mm(A, B), atol=1e-3)
    print(f"  {'✓' if ok else '✗'} MatMul (tiled)")

    # 10. Cross Entropy
    logits = torch.randn(8, 100, device=device)
    targets = torch.randint(0, 100, (8,), device=device)
    ok = torch.allclose(cross_entropy(logits, targets),
                        F.cross_entropy(logits, targets), atol=1e-3)
    print(f"  {'✓' if ok else '✗'} Cross-Entropy Loss")

    print()


def demo_transformer():
    """Run the full transformer."""
    from flash_kernels.transformer import MiniTransformer

    device = 'cuda'

    print("=" * 60)
    print(" Full Transformer — Custom CUDA Kernels Only")
    print("=" * 60)

    model = MiniTransformer(
        vocab_size=100,
        hidden_size=64,
        num_heads=4,
        num_layers=2,
        ffn_size=256,
        max_seq_len=64,
        device=device,
    )

    print(f"  Parameters: {model.total_params():,}")
    print()

    tokens = torch.randint(0, 100, (1, 32), device=device)

    # Forward pass
    logits = model.forward(tokens)
    print(f"  Forward pass:  input={tokens.shape} → logits={logits.shape}")
    print(f"  NaN check:     {'PASS' if not torch.isnan(logits).any() else 'FAIL'}")

    # Loss
    loss = model.compute_loss(tokens)
    print(f"  Loss:          {loss.item():.4f}")

    # Timing
    import time
    torch.cuda.synchronize()

    times = []
    for _ in range(50):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = model.forward(tokens)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    median = times[len(times) // 2]

    print(f"  Latency:       {median:.2f} ms")
    print(f"  Throughput:    {32 / (median / 1000):.0f} tokens/sec")
    print(f"  Peak memory:   {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    print()


def demo_generation():
    """Text generation demo."""
    from flash_kernels.generate import generate, SimpleTokenizer, run_demo
    run_demo()


def main():
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " FLASH-KERNELS".center(58) + "║")
    print("║" + " Transformer Inference Engine".center(58) + "║")
    print("║" + " Built from Scratch in Pure CUDA".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    print()

    check_system()
    demo_individual_kernels()
    demo_transformer()
    demo_generation()

    print("╔" + "═" * 58 + "╗")
    print("║" + " ALL DEMOS COMPLETE!".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    print()


if __name__ == "__main__":
    main()