"""
Speculative decoding with Qwen3 models using HuggingFace's built-in assistant_model API.

This is the production-grade approach: HuggingFace's generate() handles all the
KV cache management correctly. The assistant_model parameter activates speculative
decoding under the hood.

Draft model: Qwen3-1.7B on cuda:0
Target model: Qwen3-8B on cuda:1
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------- Config ----------
DRAFT_MODEL_NAME = "Qwen/Qwen3-1.7B"
TARGET_MODEL_NAME = "Qwen/Qwen3-8B"
DRAFT_DEVICE = "cuda:0"
TARGET_DEVICE = "cuda:1"

NUM_TOKENS_TO_GENERATE = 100
K_VALUES = [2, 4, 8]  # num_assistant_tokens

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


def load_models():
    """Load draft on cuda:0, target on cuda:1 in FP16."""
    print(f"Loading tokenizer from {TARGET_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading draft model ({DRAFT_MODEL_NAME}) on {DRAFT_DEVICE} in FP16...")
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL_NAME, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(DRAFT_DEVICE)
    draft.eval()

    print(f"Loading target model ({TARGET_MODEL_NAME}) on {TARGET_DEVICE} in FP16...")
    target = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_NAME, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(TARGET_DEVICE)
    target.eval()

    return tokenizer, draft, target


@torch.no_grad()
def generate_baseline(target, tokenizer, prompt, num_tokens):
    """Standard greedy generation using only the target model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(TARGET_DEVICE)
    output = target.generate(
        **inputs,
        max_new_tokens=num_tokens,
        do_sample=False,  # greedy
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    return output


@torch.no_grad()
def generate_speculative(target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens):
    """
    Speculative decoding using HuggingFace's built-in assistant_model parameter.
    The draft model proposes num_assistant_tokens tokens; target verifies in parallel.
    Output is identical to baseline greedy under do_sample=False.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(TARGET_DEVICE)
    output = target.generate(
        **inputs,
        max_new_tokens=num_tokens,
        do_sample=False,  # greedy
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        assistant_model=draft,
        num_assistant_tokens=num_assistant_tokens,
    )
    return output


def benchmark(generate_fn, prompts, num_tokens, label):
    """Run generate_fn on each prompt; return aggregate metrics."""
    print(f"  Warmup ({label})...")
    _ = generate_fn(prompts[0], num_tokens=10)
    torch.cuda.synchronize()

    print(f"  Running {len(prompts)} prompts x {num_tokens} tokens ({label})...")
    total_tokens = 0
    start = time.perf_counter()
    for prompt in prompts:
        _ = generate_fn(prompt, num_tokens=num_tokens)
        total_tokens += num_tokens
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return {
        "method": label,
        "total_tokens": total_tokens,
        "total_time_s": elapsed,
        "tokens_per_sec": total_tokens / elapsed,
        "latency_per_token_ms": (elapsed / total_tokens) * 1000,
    }


@torch.no_grad()
def verify_correctness(target, draft, tokenizer, prompts, num_tokens, k_values):
    """
    Confirm speculative output matches baseline greedy output token-for-token.
    HF's implementation guarantees this under greedy decoding.
    """
    print("\n=== Correctness check ===")
    for prompt in prompts[:3]:
        baseline_out = generate_baseline(target, tokenizer, prompt, num_tokens)
        baseline_ids = baseline_out[0].tolist()
        for k in k_values:
            spec_out = generate_speculative(target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens=k)
            spec_ids = spec_out[0].tolist()
            if baseline_ids != spec_ids:
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(baseline_ids, spec_ids)) if a != b), -1
                )
                raise AssertionError(
                    f"Mismatch at prompt={prompt!r}, k={k}, position {first_diff}.\n"
                    f"  baseline[{first_diff}:{first_diff+5}] = {baseline_ids[first_diff:first_diff+5]}\n"
                    f"  spec[{first_diff}:{first_diff+5}]     = {spec_ids[first_diff:first_diff+5]}"
                )
        print(f"  ✓ prompt {prompt[:40]!r}... matches for k={k_values}")
    print("All speculative outputs match baseline. Algorithm is correct.")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Need 2 GPUs, found {torch.cuda.device_count()}.")
    print(f"Found {torch.cuda.device_count()} GPUs:")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}")

    tokenizer, draft, target = load_models()

    verify_correctness(target, draft, tokenizer, PROMPTS, num_tokens=30, k_values=K_VALUES)

    print("\n=== Baseline: Greedy Decoding (target only) ===")
    baseline = benchmark(
        lambda prompt, num_tokens: generate_baseline(target, tokenizer, prompt, num_tokens),
        PROMPTS, NUM_TOKENS_TO_GENERATE, label="greedy"
    )
    print(f"  tokens/sec:       {baseline['tokens_per_sec']:.2f}")
    print(f"  latency/token:    {baseline['latency_per_token_ms']:.2f} ms")
    print(f"  total time:       {baseline['total_time_s']:.2f} s")

    spec_results = []
    for k in K_VALUES:
        print(f"\n=== Speculative Decoding (k={k}) ===")
        r = benchmark(
            lambda prompt, num_tokens, k=k: generate_speculative(
                target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens=k
            ),
            PROMPTS, NUM_TOKENS_TO_GENERATE, label=f"speculative_k={k}"
        )
        r["k"] = k
        print(f"  tokens/sec:       {r['tokens_per_sec']:.2f}")
        print(f"  latency/token:    {r['latency_per_token_ms']:.2f} ms")
        print(f"  total time:       {r['total_time_s']:.2f} s")
        spec_results.append(r)

    print("\n" + "=" * 60)
    print("Summary (Qwen3-1.7B draft + Qwen3-8B target)")
    print("=" * 60)
    print(f"{'Method':<20}{'tok/s':>12}{'latency (ms)':>16}{'speedup':>12}")
    print("-" * 60)
    print(f"{'greedy (baseline)':<20}{baseline['tokens_per_sec']:>12.2f}{baseline['latency_per_token_ms']:>16.2f}{'1.00x':>12}")
    for r in spec_results:
        speedup = r["tokens_per_sec"] / baseline["tokens_per_sec"]
        print(f"{'speculative k=' + str(r['k']):<20}{r['tokens_per_sec']:>12.2f}{r['latency_per_token_ms']:>16.2f}{speedup:>11.2f}x")
    print("=" * 60)


if __name__ == "__main__":
    main()