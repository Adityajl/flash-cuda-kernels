<div align="center">

# ⚡ Flash CUDA Kernels

### A Complete Transformer Inference Engine Built from Scratch in Pure NVIDIA CUDA

[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Stars](https://img.shields.io/github/stars/YOUR_USERNAME/flash-cuda-kernels?style=for-the-badge&color=gold)](https://github.com/YOUR_USERNAME/flash-cuda-kernels)

<p align="center">
  <strong>22 hand-written CUDA kernels • Flash Attention v2 • Fused Operations • Full Transformer Layer</strong>
</p>

<p align="center">
  Every operation — from LayerNorm to Flash Attention — implemented as a custom CUDA kernel.<br>
  No cuDNN. No cuBLAS. No black boxes. Just raw GPU programming.
</p>

---

[**Getting Started**](#-getting-started) •
[**Kernel Library**](#-kernel-library) •
[**Architecture**](#-architecture) •
[**Benchmarks**](#-benchmarks) •
[**Demo**](#-demo)

---

</div>

## 🎯 What Is This?

This project implements a **complete Transformer inference engine** using **only hand-written CUDA kernels**. Every GPU operation — matrix multiplication, attention, normalization, activation functions — is written from scratch in CUDA C++, exposed to Python via pybind11, and integrated into a working Transformer that can generate text.

"Building a Transformer Layer Inference Engine from scratch │
│ using pure NVIDIA CUDA — implementing Layer Normalization, │
│ Matrix Multiplication, Flash Attention, and GELU activations │
│ directly on the GPU — separates a true software engineer │
│ from a standard ML enthusiast."


### Why Does This Matter?

| What Most ML Engineers Do | What This Project Does |
|:---|:---|
| Call `torch.nn.LayerNorm()` | Write the parallel reduction kernel in CUDA |
| Call `F.scaled_dot_product_attention()` | Implement Flash Attention's tiled algorithm |
| Import `nn.GELU()` | Write the tanh approximation with float4 vectorization |
| Use cuBLAS for matmul | Write tiled shared-memory matrix multiplication |
| Never think about GPU memory | Fuse kernels to minimize HBM round-trips |

<br>

## 🏗️ Architecture
                    ┌──────────────────────────────────┐
                    │         Python API                │
                    │                                    │
                    │  from flash_kernels import         │
                    │      flash_attention,              │
                    │      layernorm_warp,               │
                    │      fused_bias_gelu               │
                    └──────────────┬───────────────────┘
                                   │ pybind11
                    ┌──────────────▼───────────────────┐
                    │      C++ Dispatch Layer           │
                    │  • Tensor validation              │
                    │  • Dtype dispatch                  │
                    │  • Launch configuration            │
                    └──────────────┬───────────────────┘
                                   │ kernel launch
      ┌────────────────────────────▼────────────────────────────┐
      │                   CUDA Kernels (GPU)                    │
      │                                                         │
      │  ┌─────────────┐ ┌──────────────┐ ┌─────────────────┐ │
      │  │  Attention   │ │   Fused Ops  │ │   Core Ops      │ │
      │  │             │ │              │ │                 │ │
      │  │ • Flash v2   │ │ • Res+LN     │ │ • LayerNorm ×3  │ │
      │  │ • Naive ref  │ │ • Bias+GELU  │ │ • Softmax ×4    │ │
      │  │ • Causal     │ │ • CrossEnt   │ │ • GELU          │ │
      │  │              │ │              │ │ • MatMul ×3     │ │
      │  │              │ │              │ │ • RoPE ×3       │ │
      │  └─────────────┘ └──────────────┘ └─────────────────┘ │
      └────────────────────────────────────────────────────────┘

      
### Transformer Layer Data Flow

Every operation below uses our **custom CUDA kernels** — zero PyTorch ops:


<br>

## 📦 Kernel Library

### 22 Custom CUDA Kernels — 3 Optimization Levels

<table>
<tr>
<th>Category</th>
<th>Kernel</th>
<th>Optimization Technique</th>
<th>vs PyTorch</th>
</tr>

<tr>
<td rowspan="3"><strong>🔷 LayerNorm</strong></td>
<td><code>layernorm_naive</code></td>
<td>1 thread/row — baseline</td>
<td>Reference</td>
</tr>
<tr>
<td><code>layernorm_smem</code></td>
<td>Shared memory tree reduction</td>
<td>~1x</td>
</tr>
<tr>
<td><code>layernorm_warp</code></td>
<td><code>__shfl_down_sync</code> warp primitives</td>
<td>~1x</td>
</tr>

<tr>
<td rowspan="4"><strong>🔶 Softmax</strong></td>
<td><code>softmax_naive</code></td>
<td>1 thread/row — baseline</td>
<td>Reference</td>
</tr>
<tr>
<td><code>softmax_smem</code></td>
<td>Shared memory parallel reduction</td>
<td>~1x</td>
</tr>
<tr>
<td><code>softmax_online</code></td>
<td>Online algorithm — single pass max+sum</td>
<td>~1x</td>
</tr>
<tr>
<td><code>softmax_causal</code></td>
<td>Built-in causal mask for autoregressive</td>
<td>Specialized</td>
</tr>

<tr>
<td rowspan="3"><strong>🟢 MatMul</strong></td>
<td><code>matmul_naive</code></td>
<td>Global memory — baseline</td>
<td>Reference</td>
</tr>
<tr>
<td><code>matmul_tiled</code></td>
<td>Shared memory tiling (16×16 tiles)</td>
<td>Improved</td>
</tr>
<tr>
<td><code>matmul_bias</code></td>
<td>Fused multiply + bias add</td>
<td>Fused</td>
</tr>

<tr>
<td rowspan="3"><strong>🟣 RoPE</strong></td>
<td><code>rope_precompute_freqs</code></td>
<td>Cache cos/sin frequencies on GPU</td>
<td>—</td>
</tr>
<tr>
<td><code>rope_forward</code></td>
<td>Apply rotation to single tensor</td>
<td>~1x</td>
</tr>
<tr>
<td><code>rope_forward_qk</code></td>
<td>Fused rotation of Q and K simultaneously</td>
<td>2x less launches</td>
</tr>

<tr>
<td rowspan="3"><strong>🔴 Attention</strong></td>
<td><code>attention_naive</code></td>
<td>Standard O(n²) memory attention</td>
<td>Reference</td>
</tr>
<tr>
<td><code>flash_attention</code></td>
<td>Tiled, online softmax, O(n) memory</td>
<td>Core</td>
</tr>
<tr>
<td><code>flash_attention_forward</code></td>
<td>Returns log-sum-exp for backward pass</td>
<td>Training</td>
</tr>

<tr>
<td rowspan="4"><strong>🟡 Fused Ops</strong></td>
<td><code>gelu_forward</code></td>
<td>Tanh approximation + float4 vectorized</td>
<td>~1x</td>
</tr>
<tr>
<td><code>fused_residual_layernorm</code></td>
<td>Residual + LN in 1 kernel (3x less HBM)</td>
<td>Fused</td>
</tr>
<tr>
<td><code>fused_bias_gelu</code></td>
<td>Bias + GELU in 1 kernel (2x less HBM)</td>
<td>Fused</td>
</tr>
<tr>
<td><code>cross_entropy</code></td>
<td>Fused log-softmax + NLL loss</td>
<td>~1x</td>
</tr>

<tr>
<td><strong>⚪ Utility</strong></td>
<td><code>vector_add</code></td>
<td>Pipeline validation kernel</td>
<td>~1x</td>
</tr>
</table>

<br>


<br>

## ⚡ Flash Attention — The Key Algorithm

Standard attention materializes an **O(n²) matrix** in GPU memory:


Our implementation:

```cuda
// For each block of Q rows:
//   For each block of K,V rows:
//     Load Q_tile, K_tile, V_tile into shared memory (SRAM)
//     Compute S_tile = Q_tile @ K_tile^T  (on-chip, fast)
//     Update output using ONLINE SOFTMAX  (no full matrix needed)
//   Write final output to HBM (one write per Q row)

Step 1 │ Project Setup + Build System + Vector Add
       │ → Proved the full Python → C++ → CUDA pipeline works
       │
Step 2 │ LayerNorm (3 versions: naive → shared memory → warp shuffle)
       │ → Learned parallel reduction, shared memory, __shfl_down_sync
       │
Step 3 │ Fused Operations (Residual+LN, Bias+GELU, GELU)
       │ → Learned kernel fusion and why HBM bandwidth is the bottleneck
       │
Step 4 │ Softmax (4 versions) + RoPE (Rotary Position Embeddings)
       │ → Learned online algorithms, numerical stability, position encoding
       │
Step 5 │ Flash Attention (tiled, memory-efficient, causal)
       │ → The main event: O(n) memory attention with online softmax
       │
Step 6 │ MatMul + Cross-Entropy + Full Transformer Layer
       │ → Tiled matrix multiplication, complete layer integration
       │
Step 7 │ Text Generation + Demo + Full Integration
       │ → End-to-end working system with greedy/top-k/top-p sampling

• NVIDIA GPU (Compute Capability ≥ 7.0)
• CUDA Toolkit 11.8+
• Python 3.9+
• PyTorch 2.0+

# Clone
git clone https://github.com/YOUR_USERNAME/flash-cuda-kernels.git
cd flash-cuda-kernels

# Create environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install pytest numpy pybind11

# Install package
cd python && pip install -e . && cd ..

# Build CUDA kernels
python build_ext.py build_ext --inplace
SO_FILE=$(find . -name "_flash_kernels_C*.so" -type f | head -1)
cp "$SO_FILE" python/flash_kernels/ 2>/dev/null || true

# Verify
python -c "from flash_kernels import is_built; print(f'Built: {is_built()}')"

╔════════════════════════════════════════════════════════════════════╗
║          FLASH-KERNELS — Complete Benchmark Report                ║
╠════════════════════════════════════════════════════════════════════╣
║  GPU: NVIDIA GeForce GTX 1650                                    ║
║  Memory: 3.9 GB                                                   ║
║  PyTorch: 2.6.0+cu124                                            ║
╚════════════════════════════════════════════════════════════════════╝

 LayerNorm:     naive → shared_mem → warp_shuffle (3 optimization levels)
 Softmax:       naive → shared_mem → online → causal (4 versions)
 Flash Attn:    tiled, O(n) memory, causal masking
 Fused Ops:     2-3x less memory traffic than unfused
