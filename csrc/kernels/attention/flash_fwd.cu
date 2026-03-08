#include <torch/extension.h>
#include "flash_kernels/utils.cuh"
#include "flash_kernels/dispatch.h"
#include <float.h>

// ═══════════════════════════════════════════════════════════════
//  FLASH ATTENTION v2 FORWARD
//
//  Algorithm (simplified):
//    For each block of Q rows (Br):
//      Initialize: O = 0, l = 0, m = -inf
//      For each block of K,V rows (Bc):
//        Load Q_i, K_j, V_j into SRAM
//        Compute S_ij = Q_i @ K_j^T / sqrt(d)
//        Apply causal mask (if needed)
//        Compute local softmax statistics
//        Update running (m, l, O) using online softmax
//      Write final O to HBM
//
//  Key insight: we never store the full [seq, seq] attention matrix
// ═══════════════════════════════════════════════════════════════


// ─── Configuration ──────────────────────────────────────────

// Block sizes for tiling — tuned for GTX 1650 (48KB shared mem)
// Br = rows of Q per block, Bc = rows of K/V per block
// Shared memory needed: (Br + Bc) * d * sizeof(float) + Br * Bc * sizeof(float)

#define FLASH_BR 16     // Q block rows
#define FLASH_BC 16     // KV block rows
#define FLASH_HD 64     // max head dimension we support


// ─── Naive Attention (reference implementation) ─────────────
// NOT memory efficient — materializes full attention matrix
// Used only for correctness verification

__global__ void attention_naive_kernel(
    const float* __restrict__ Q,      // [batch*heads, seq_len, head_dim]
    const float* __restrict__ K,      // [batch*heads, seq_len, head_dim]
    const float* __restrict__ V,      // [batch*heads, seq_len, head_dim]
    float* __restrict__ O,            // [batch*heads, seq_len, head_dim]
    const int seq_len,
    const int head_dim,
    const float scale,
    const bool causal
) {
    // Each thread computes one element of one output row
    const int bh = blockIdx.x;   // batch * head index
    const int row = blockIdx.y;  // query position

    const int tid = threadIdx.x;

    const float* q_row = Q + bh * seq_len * head_dim + row * head_dim;
    float* o_row = O + bh * seq_len * head_dim + row * head_dim;

    extern __shared__ float smem[];
    float* scores = smem;  // [seq_len]

    // Step 1: Compute all attention scores for this query row
    // score[j] = dot(Q[row], K[j]) * scale
    float max_score = -FLT_MAX;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        if (causal && j > row) {
            scores[j] = -FLT_MAX;
        } else {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += q_row[d] * K[bh * seq_len * head_dim + j * head_dim + d];
            }
            scores[j] = dot * scale;
        }
    }
    __syncthreads();

    // Step 2: Find max (for numerical stability)
    float local_max = -FLT_MAX;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        local_max = fmaxf(local_max, scores[j]);
    }
    smem[seq_len + tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[seq_len + tid] = fmaxf(smem[seq_len + tid], smem[seq_len + tid + stride]);
        }
        __syncthreads();
    }
    float row_max = smem[seq_len];
    __syncthreads();

    // Step 3: Compute exp and sum
    float local_sum = 0.0f;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        scores[j] = expf(scores[j] - row_max);
        local_sum += scores[j];
    }
    smem[seq_len + tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[seq_len + tid] += smem[seq_len + tid + stride];
        }
        __syncthreads();
    }
    float row_sum = smem[seq_len];
    __syncthreads();

    // Step 4: Normalize
    float inv_sum = 1.0f / row_sum;
    for (int j = tid; j < seq_len; j += blockDim.x) {
        scores[j] *= inv_sum;
    }
    __syncthreads();

    // Step 5: Compute output = P @ V
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float val = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            val += scores[j] * V[bh * seq_len * head_dim + j * head_dim + d];
        }
        o_row[d] = val;
    }
}


// ─── Flash Attention Forward (Tiled, Memory-Efficient) ──────

__global__ void flash_attention_forward_kernel(
    const float* __restrict__ Q,      // [batch*heads, seq_len, head_dim]
    const float* __restrict__ K,      // [batch*heads, seq_len, head_dim]
    const float* __restrict__ V,      // [batch*heads, seq_len, head_dim]
    float* __restrict__ O,            // [batch*heads, seq_len, head_dim]
    float* __restrict__ L,            // [batch*heads, seq_len] log-sum-exp
    const int seq_len,
    const int head_dim,
    const float scale,
    const bool causal
) {
    // Grid: (num_q_blocks, batch * num_heads)
    // Each block processes FLASH_BR rows of Q against ALL K,V blocks

    const int bh = blockIdx.y;          // batch * head index
    const int q_block = blockIdx.x;     // which Q block
    const int q_start = q_block * FLASH_BR;

    const int tid = threadIdx.x;
    const int num_kv_blocks = (seq_len + FLASH_BC - 1) / FLASH_BC;

    // Shared memory layout:
    //   q_smem:  [FLASH_BR][head_dim]     — current Q block
    //   k_smem:  [FLASH_BC][head_dim]     — current K block
    //   v_smem:  [FLASH_BC][head_dim]     — current V block
    //   s_smem:  [FLASH_BR][FLASH_BC]     — attention scores tile

    extern __shared__ float smem[];
    float* q_smem = smem;
    float* k_smem = q_smem + FLASH_BR * head_dim;
    float* v_smem = k_smem + FLASH_BC * head_dim;
    float* s_smem = v_smem + FLASH_BC * head_dim;

    // Each thread is responsible for some rows of Q in the block
    // We use threads to parallelize across the Br dimension
    // For simplicity: thread i handles Q row i (if FLASH_BR <= blockDim.x)

    // Pointers into global memory for this batch/head
    const float* Q_bh = Q + bh * seq_len * head_dim;
    const float* K_bh = K + bh * seq_len * head_dim;
    const float* V_bh = V + bh * seq_len * head_dim;
    float* O_bh = O + bh * seq_len * head_dim;
    float* L_bh = L + bh * seq_len;

    // ── Load Q block into shared memory ─────────────────────
    for (int i = tid; i < FLASH_BR * head_dim; i += blockDim.x) {
        int r = i / head_dim;
        int d = i % head_dim;
        int global_row = q_start + r;

        if (global_row < seq_len) {
            q_smem[r * head_dim + d] = Q_bh[global_row * head_dim + d];
        } else {
            q_smem[r * head_dim + d] = 0.0f;
        }
    }
    __syncthreads();

    // ── Per-row running statistics ──────────────────────────
    // Each thread tracks one or more Q rows
    // m_i = running max, l_i = running sum of exp, o_i = running output

    // For simplicity: store in registers for the rows this thread handles
    // Thread tid handles Q row tid (when tid < FLASH_BR)

    float m_i = -FLT_MAX;       // running max
    float l_i = 0.0f;           // running sum
    float o_i[FLASH_HD];        // running output accumulator

    // Initialize output accumulator
    if (tid < FLASH_BR) {
        for (int d = 0; d < head_dim; d++) {
            o_i[d] = 0.0f;
        }
    }

    // ── Iterate over K,V blocks ─────────────────────────────
    int kv_end = causal ? (q_block + 1) : num_kv_blocks;

    for (int kv_block = 0; kv_block < kv_end; kv_block++) {
        int kv_start = kv_block * FLASH_BC;

        // Load K block into shared memory
        for (int i = tid; i < FLASH_BC * head_dim; i += blockDim.x) {
            int r = i / head_dim;
            int d = i % head_dim;
            int global_row = kv_start + r;

            if (global_row < seq_len) {
                k_smem[r * head_dim + d] = K_bh[global_row * head_dim + d];
            } else {
                k_smem[r * head_dim + d] = 0.0f;
            }
        }

        // Load V block into shared memory
        for (int i = tid; i < FLASH_BC * head_dim; i += blockDim.x) {
            int r = i / head_dim;
            int d = i % head_dim;
            int global_row = kv_start + r;

            if (global_row < seq_len) {
                v_smem[r * head_dim + d] = V_bh[global_row * head_dim + d];
            } else {
                v_smem[r * head_dim + d] = 0.0f;
            }
        }
        __syncthreads();

        // ── Compute attention scores: S = Q_block @ K_block^T ──
        if (tid < FLASH_BR) {
            int global_q_row = q_start + tid;

            if (global_q_row < seq_len) {
                // Compute dot products with all K rows in this block
                float row_max = -FLT_MAX;

                // Compute scores and find local max
                for (int j = 0; j < FLASH_BC; j++) {
                    int global_kv_row = kv_start + j;

                    float score;
                    if (global_kv_row >= seq_len || (causal && global_kv_row > global_q_row)) {
                        score = -FLT_MAX;
                    } else {
                        score = 0.0f;
                        for (int d = 0; d < head_dim; d++) {
                            score += q_smem[tid * head_dim + d] * k_smem[j * head_dim + d];
                        }
                        score *= scale;
                    }

                    s_smem[tid * FLASH_BC + j] = score;
                    row_max = fmaxf(row_max, score);
                }

                // ── Online softmax update ───────────────────
                float m_new = fmaxf(m_i, row_max);

                // Rescale previous accumulator
                float scale_old = expf(m_i - m_new);
                l_i *= scale_old;
                for (int d = 0; d < head_dim; d++) {
                    o_i[d] *= scale_old;
                }

                // Add contribution from this KV block
                float l_new = 0.0f;
                for (int j = 0; j < FLASH_BC; j++) {
                    float p = expf(s_smem[tid * FLASH_BC + j] - m_new);
                    l_new += p;

                    // Accumulate P @ V
                    for (int d = 0; d < head_dim; d++) {
                        o_i[d] += p * v_smem[j * head_dim + d];
                    }
                }

                l_i += l_new;
                m_i = m_new;
            }
        }

        __syncthreads();
    }

    // ── Write output ────────────────────────────────────────
    if (tid < FLASH_BR) {
        int global_q_row = q_start + tid;

        if (global_q_row < seq_len) {
            float inv_l = 1.0f / l_i;
            for (int d = 0; d < head_dim; d++) {
                O_bh[global_q_row * head_dim + d] = o_i[d] * inv_l;
            }

            // Store log-sum-exp for backward pass
            L_bh[global_q_row] = m_i + logf(l_i);
        }
    }
}


// ═══════════════════════════════════════════════════════════════
//  MULTI-HEAD ATTENTION WRAPPER
//  Reshapes [batch, seq, num_heads, head_dim] → [batch*heads, seq, head_dim]
//  then calls the core attention kernel
// ═══════════════════════════════════════════════════════════════

__global__ void reshape_bhsd_to_bnsd_kernel(
    const float* __restrict__ input,    // [batch, seq, heads, dim]
    float* __restrict__ output,          // [batch*heads, seq, dim]
    const int batch,
    const int seq_len,
    const int num_heads,
    const int head_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * seq_len * num_heads * head_dim;

    if (idx < total) {
        const int d = idx % head_dim;
        const int h = (idx / head_dim) % num_heads;
        const int s = (idx / (head_dim * num_heads)) % seq_len;
        const int b = idx / (head_dim * num_heads * seq_len);

        const int out_idx = ((b * num_heads + h) * seq_len + s) * head_dim + d;
        output[out_idx] = input[idx];
    }
}

__global__ void reshape_bnsd_to_bhsd_kernel(
    const float* __restrict__ input,    // [batch*heads, seq, dim]
    float* __restrict__ output,          // [batch, seq, heads, dim]
    const int batch,
    const int seq_len,
    const int num_heads,
    const int head_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * seq_len * num_heads * head_dim;

    if (idx < total) {
        const int d = idx % head_dim;
        const int h = (idx / head_dim) % num_heads;
        const int s = (idx / (head_dim * num_heads)) % seq_len;
        const int b = idx / (head_dim * num_heads * seq_len);

        const int in_idx = ((b * num_heads + h) * seq_len + s) * head_dim + d;
        output[idx] = input[in_idx];
    }
}


// ═══════════════════════════════════════════════════════════════
//  C++ DISPATCH FUNCTIONS
// ═══════════════════════════════════════════════════════════════

// ── Naive attention (for correctness reference) ─────────────
torch::Tensor attention_naive_cuda(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V,
    bool causal
) {
    CHECK_CUDA_CONTIGUOUS(Q);
    CHECK_CUDA_CONTIGUOUS(K);
    CHECK_CUDA_CONTIGUOUS(V);

    TORCH_CHECK(Q.dim() == 4, "Q must be [batch, seq, heads, dim]");
    TORCH_CHECK(K.dim() == 4, "K must be [batch, seq, heads, dim]");
    TORCH_CHECK(V.dim() == 4, "V must be [batch, seq, heads, dim]");

    const int batch = Q.size(0);
    const int seq_len = Q.size(1);
    const int num_heads = Q.size(2);
    const int head_dim = Q.size(3);

    const float scale = 1.0f / sqrtf((float)head_dim);

    // Reshape to [batch*heads, seq, dim]
    auto Q_r = Q.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});
    auto K_r = K.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});
    auto V_r = V.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});

    auto O_r = torch::empty_like(Q_r);

    const int bh = batch * num_heads;
    const int threads = 256;
    // Need shared memory for scores[seq_len] + reduction[threads]
    const int smem_size = (seq_len + threads) * sizeof(float);

    dim3 grid(bh, seq_len);

    attention_naive_kernel<<<grid, threads, smem_size>>>(
        Q_r.data_ptr<float>(),
        K_r.data_ptr<float>(),
        V_r.data_ptr<float>(),
        O_r.data_ptr<float>(),
        seq_len,
        head_dim,
        scale,
        causal
    );

    CUDA_KERNEL_CHECK();

    // Reshape back to [batch, seq, heads, dim]
    return O_r.reshape({batch, num_heads, seq_len, head_dim})
              .permute({0, 2, 1, 3})
              .contiguous();
}


// ── Flash Attention Forward ─────────────────────────────────
std::vector<torch::Tensor> flash_attention_forward_cuda(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V,
    bool causal
) {
    CHECK_CUDA_CONTIGUOUS(Q);
    CHECK_CUDA_CONTIGUOUS(K);
    CHECK_CUDA_CONTIGUOUS(V);

    TORCH_CHECK(Q.dim() == 4, "Q must be [batch, seq, heads, dim]");
    TORCH_CHECK(K.dim() == 4, "K must be [batch, seq, heads, dim]");
    TORCH_CHECK(V.dim() == 4, "V must be [batch, seq, heads, dim]");

    const int batch = Q.size(0);
    const int seq_len = Q.size(1);
    const int num_heads = Q.size(2);
    const int head_dim = Q.size(3);

    TORCH_CHECK(head_dim <= FLASH_HD,
        "head_dim ", head_dim, " exceeds max supported ", FLASH_HD);

    const float scale = 1.0f / sqrtf((float)head_dim);

    // Reshape to [batch*heads, seq, dim]
    auto Q_r = Q.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});
    auto K_r = K.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});
    auto V_r = V.permute({0, 2, 1, 3}).contiguous().reshape({batch * num_heads, seq_len, head_dim});

    auto O_r = torch::zeros_like(Q_r);
    auto L = torch::zeros({batch * num_heads, seq_len}, Q.options());

    const int bh = batch * num_heads;
    const int num_q_blocks = (seq_len + FLASH_BR - 1) / FLASH_BR;

    // Block size: at least FLASH_BR threads
    // Each thread handles one Q row within the block
    const int threads = FLASH_BR;  // Simple: 1 thread per Q row

    // Shared memory:
    //   q_smem: FLASH_BR * head_dim
    //   k_smem: FLASH_BC * head_dim
    //   v_smem: FLASH_BC * head_dim
    //   s_smem: FLASH_BR * FLASH_BC
    const int smem_size = (FLASH_BR * head_dim +
                           FLASH_BC * head_dim +
                           FLASH_BC * head_dim +
                           FLASH_BR * FLASH_BC) * sizeof(float);

    dim3 grid(num_q_blocks, bh);

    flash_attention_forward_kernel<<<grid, threads, smem_size>>>(
        Q_r.data_ptr<float>(),
        K_r.data_ptr<float>(),
        V_r.data_ptr<float>(),
        O_r.data_ptr<float>(),
        L.data_ptr<float>(),
        seq_len,
        head_dim,
        scale,
        causal
    );

    CUDA_KERNEL_CHECK();

    // Reshape output back
    auto O = O_r.reshape({batch, num_heads, seq_len, head_dim})
                .permute({0, 2, 1, 3})
                .contiguous();

    return {O, L};
}


// ── Convenience function: just return output, not L ─────────
torch::Tensor flash_attention_cuda(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& V,
    bool causal
) {
    auto results = flash_attention_forward_cuda(Q, K, V, causal);
    return results[0];
}