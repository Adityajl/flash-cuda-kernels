#pragma once

namespace flash_kernels {
namespace config {

    // ── Attention Defaults ──────────────────────────────────
    constexpr int DEFAULT_BLOCK_M = 128;    // Q block rows
    constexpr int DEFAULT_BLOCK_N = 64;     // KV block rows
    constexpr int MAX_HEAD_DIM = 256;

    // ── Kernel Launch Defaults ──────────────────────────────
    constexpr int DEFAULT_NUM_THREADS = 256;
    constexpr int MAX_SHARED_MEMORY = 49152;  // 48KB default

    // ── Numerical Constants ─────────────────────────────────
    constexpr float LAYERNORM_EPS = 1e-5f;

}  // namespace config
}  // namespace flash_kernels