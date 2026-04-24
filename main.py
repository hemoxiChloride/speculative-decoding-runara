"""
Speculative decoding across two GPUs.
Draft model (distilgpt2) on cuda:0 proposes k tokens.
Target model (gpt2) on cuda:1 verifies them in one forward pass.
Accept the longest matching prefix; on first mismatch, take the target's token.

Lossless under greedy decoding: output is identical to running the target alone.
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------- Config ----------
DRAFT_MODEL_NAME = "distilgpt2"
TARGET_MODEL_NAME = "gpt2"
DRAFT_DEVICE = "cuda:0"
TARGET_DEVICE = "cuda:1"

NUM_TOKENS_TO_GENERATE = 100
K_VALUES = [2, 4, 8]  # speculative draft lengths to benchmark

PROMPTS = [
    "The future of artificial intelligence is",
    "In a small village nestled in the mountains,",
    "The key to writing efficient code is",
    "Once upon a time, there was a curious",
    "Climate change is one of the most pressing",
    "The history of the Roman Empire began",
    "Quantum computing differs from classical computing because",
    "When I think about the meaning of life,",
    "The recipe for a perfect cup of coffee starts with",
    "Long ago, in a galaxy far, far away,",
]

# ---------- Model loading ----------
def load_models():
    """Load draft on cuda:0, target on cuda:1. Returns (tokenizer, draft, target)."""
    print(f"Loading tokenizer from {TARGET_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_NAME)

    # GPT-2 has no pad token by default; reuse EOS so batched ops don't break.
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading draft model ({DRAFT_MODEL_NAME}) on {DRAFT_DEVICE}...")
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL_NAME).to(DRAFT_DEVICE)
    draft.eval()

    print(f"Loading target model ({TARGET_MODEL_NAME}) on {TARGET_DEVICE}...")
    target = AutoModelForCausalLM.from_pretrained(TARGET_MODEL_NAME).to(TARGET_DEVICE)
    target.eval()

    return tokenizer, draft, target

    # ---------- Baseline greedy decoding ----------
@torch.no_grad()
def greedy_decode(target, tokenizer, prompt, num_tokens):
    """Standard autoregressive greedy decoding using only the target model."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(TARGET_DEVICE)
    past_key_values = None
    generated = input_ids

    for _ in range(num_tokens):
        # First step: feed the full prompt. Subsequent steps: feed only the last token + reuse KV cache.
        if past_key_values is None:
            outputs = target(input_ids=generated, use_cache=True)
        else:
            outputs = target(input_ids=generated[:, -1:], past_key_values=past_key_values, use_cache=True)

        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)

    return generated

    # ---------- Benchmarking ----------
def benchmark_greedy(target, tokenizer, prompts, num_tokens):
    """Run greedy decoding on each prompt, return aggregate metrics."""
    # Warmup: first CUDA call includes kernel compilation + cuDNN autotune.
    # Without this, the first prompt looks artificially slow.
    print("  Warmup...")
    _ = greedy_decode(target, tokenizer, prompts[0], num_tokens=10)
    torch.cuda.synchronize()

    print(f"  Running {len(prompts)} prompts x {num_tokens} tokens...")
    total_tokens = 0
    start = time.perf_counter()

    for prompt in prompts:
        _ = greedy_decode(target, tokenizer, prompt, num_tokens)
        total_tokens += num_tokens

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return {
        "method": "greedy",
        "total_tokens": total_tokens,
        "total_time_s": elapsed,
        "tokens_per_sec": total_tokens / elapsed,
        "latency_per_token_ms": (elapsed / total_tokens) * 1000,
    }

    # ---------- Main ----------
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script requires 2 GPUs.")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Need 2 GPUs, found {torch.cuda.device_count()}.")

    print(f"Found {torch.cuda.device_count()} GPUs:")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}")

    tokenizer, draft, target = load_models()

    print("\n=== Baseline: Greedy Decoding ===")
    result = benchmark_greedy(target, tokenizer, PROMPTS, NUM_TOKENS_TO_GENERATE)
    print(f"  tokens/sec:       {result['tokens_per_sec']:.2f}")
    print(f"  latency/token:    {result['latency_per_token_ms']:.2f} ms")
    print(f"  total time:       {result['total_time_s']:.2f} s")


if __name__ == "__main__":
    main()