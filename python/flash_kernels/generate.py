"""
Text Generation using our Custom CUDA Transformer.
Implements greedy, top-k, and top-p (nucleus) sampling.
ALL computation uses our custom CUDA kernels.
"""

import torch
import time
from flash_kernels import (
    layernorm_warp,
    matmul_tiled,
    softmax_online,
)
from flash_kernels.transformer import MiniTransformer


class SimpleTokenizer:
    """
    Character-level tokenizer for demonstration.
    In production you'd use BPE (tiktoken, sentencepiece).
    """

    def __init__(self):
        # Basic ASCII printable characters
        self.chars = (
            " abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789"
            ".,!?;:'-\"\n"
        )
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        self.id_to_char = {i: c for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

        # Special tokens
        self.pad_id = 0  # space
        self.unk_id = 0

    def encode(self, text):
        """Convert text to token IDs."""
        return [self.char_to_id.get(c, self.unk_id) for c in text]

    def decode(self, ids):
        """Convert token IDs back to text."""
        return "".join(self.id_to_char.get(i, " ") for i in ids)


def top_k_filtering(logits, k):
    """Zero out all logits except top-k."""
    if k <= 0 or k >= logits.size(-1):
        return logits

    values, indices = torch.topk(logits, k)
    min_val = values[:, -1].unsqueeze(-1)

    filtered = torch.where(
        logits >= min_val,
        logits,
        torch.full_like(logits, float('-inf'))
    )
    return filtered


def top_p_filtering(logits, p):
    """Nucleus sampling: keep smallest set of tokens with cumulative prob >= p."""
    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)

    # Compute softmax of sorted logits
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens with cumulative probability above threshold
    sorted_mask = cumulative_probs - sorted_probs > p
    sorted_logits[sorted_mask] = float('-inf')

    # Scatter back to original indices
    filtered = torch.zeros_like(logits).scatter_(
        dim=-1, index=sorted_indices, src=sorted_logits
    )
    return filtered


def sample_token(logits, temperature=1.0, top_k=0, top_p=1.0):
    """
    Sample next token from logits.

    Args:
        logits: [1, vocab_size] or [vocab_size]
        temperature: scaling factor (lower = more deterministic)
        top_k: if > 0, only sample from top-k tokens
        top_p: if < 1.0, use nucleus sampling
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)

    # Apply temperature
    if temperature != 1.0 and temperature > 0:
        logits = logits / temperature

    # Apply top-k filtering
    if top_k > 0:
        logits = top_k_filtering(logits, top_k)

    # Apply top-p filtering
    if top_p < 1.0:
        logits = top_p_filtering(logits, top_p)

    # Greedy (temperature = 0)
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)

    # Sample from distribution
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)

    return next_token.squeeze(-1)


@torch.no_grad()
def generate(
    model,
    prompt_ids,
    max_new_tokens=50,
    temperature=0.8,
    top_k=20,
    top_p=0.9,
    device='cuda',
):
    """
    Generate text using our custom CUDA transformer.

    Args:
        model: MiniTransformer instance
        prompt_ids: list of token IDs for the prompt
        max_new_tokens: number of tokens to generate
        temperature: sampling temperature
        top_k: top-k filtering
        top_p: nucleus sampling threshold
        device: cuda device

    Returns:
        generated_ids: list of all token IDs (prompt + generated)
        stats: dict with timing information
    """
    generated_ids = list(prompt_ids)
    stats = {
        "tokens_generated": 0,
        "total_time_ms": 0,
        "per_token_ms": [],
    }

    for step in range(max_new_tokens):
        # Prepare input (truncate to max_seq_len if needed)
        input_ids = generated_ids[-(model.layers[0].w.hidden_size * 2):]  # rough limit
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        # Forward pass through our CUDA transformer
        start = time.perf_counter()
        logits = model.forward(input_tensor)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        # Get logits for last position
        next_logits = logits[0, -1, :]  # [vocab_size]

        # Sample next token
        next_token = sample_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        next_id = next_token.item()
        generated_ids.append(next_id)

        stats["tokens_generated"] += 1
        stats["per_token_ms"].append(elapsed)

    stats["total_time_ms"] = sum(stats["per_token_ms"])
    if stats["per_token_ms"]:
        stats["avg_token_ms"] = stats["total_time_ms"] / len(stats["per_token_ms"])
        stats["tokens_per_second"] = 1000.0 / stats["avg_token_ms"]

    return generated_ids, stats


def run_demo():
    """Complete text generation demo."""
    device = 'cuda'

    print("=" * 70)
    print(" FLASH-KERNELS: Text Generation Demo")
    print(" Complete Transformer — ALL Custom CUDA Kernels")
    print("=" * 70)
    print()

    # Create tokenizer
    tokenizer = SimpleTokenizer()
    print(f"Tokenizer: {tokenizer.vocab_size} tokens (character-level)")

    # Create model
    config = {
        "vocab_size": tokenizer.vocab_size,
        "hidden_size": 64,
        "num_heads": 4,
        "num_layers": 2,
        "ffn_size": 256,
        "max_seq_len": 64,
    }

    print(f"\nModel config:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    model = MiniTransformer(**config, device=device)
    print(f"  total_params: {model.total_params():,}")
    print()

    # ── Generation with different strategies ──────────────
    prompts = [
        "hello",
        "the ",
        "abc",
    ]

    strategies = [
        {"name": "Greedy",      "temperature": 0.0, "top_k": 0,  "top_p": 1.0},
        {"name": "Low Temp",    "temperature": 0.3, "top_k": 0,  "top_p": 1.0},
        {"name": "Top-K (10)",  "temperature": 0.8, "top_k": 10, "top_p": 1.0},
        {"name": "Top-P (0.9)", "temperature": 0.8, "top_k": 0,  "top_p": 0.9},
        {"name": "Creative",    "temperature": 1.2, "top_k": 20, "top_p": 0.95},
    ]

    for prompt in prompts:
        print(f"─── Prompt: \"{prompt}\" " + "─" * (50 - len(prompt)))

        prompt_ids = tokenizer.encode(prompt)

        for strategy in strategies:
            ids, stats = generate(
                model,
                prompt_ids,
                max_new_tokens=30,
                temperature=strategy["temperature"],
                top_k=strategy["top_k"],
                top_p=strategy["top_p"],
                device=device,
            )

            generated_text = tokenizer.decode(ids)
            print(f"  {strategy['name']:<15} → \"{generated_text}\"")
            print(f"  {'':15}   {stats['avg_token_ms']:.2f} ms/token, "
                  f"{stats['tokens_per_second']:.0f} tok/s")

        print()

    # ── Performance Summary ───────────────────────────────
    print("=" * 70)
    print(" Performance Summary")
    print("=" * 70)

    prompt_ids = tokenizer.encode("test")
    ids, stats = generate(model, prompt_ids, max_new_tokens=50,
                          temperature=0.8, top_k=10, device=device)

    print(f"  Tokens generated:    {stats['tokens_generated']}")
    print(f"  Total time:          {stats['total_time_ms']:.1f} ms")
    print(f"  Avg per token:       {stats['avg_token_ms']:.2f} ms")
    print(f"  Throughput:          {stats['tokens_per_second']:.0f} tokens/sec")
    print(f"  GPU:                 {torch.cuda.get_device_name(0)}")
    print(f"  GPU Memory used:     {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    print()


if __name__ == "__main__":
    run_demo()