"""
Speculative decoding across two A100 SXM GPUs connected via NVLink (Round 3).

Draft model:  Qwen3-0.6B on cuda:0 proposes K tokens autoregressively.
Target model: Qwen3-32B on cuda:1 verifies all K in one forward pass via
              HuggingFace's assistant_model API.

Run with `python qwen_a100_nvlink.py`. Requires 2x A100 SXM (80GB), ~120GB
container disk for model downloads, transformers==4.56.0.
"""

import subprocess
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFT_MODEL_NAME = "Qwen/Qwen3-0.6B"
TARGET_MODEL_NAME = "Qwen/Qwen3-32B"
DRAFT_DEVICE = "cuda:0"
TARGET_DEVICE = "cuda:1"

NUM_TOKENS_TO_GENERATE = 100
K_VALUES = [2, 4, 6, 8]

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


def check_nvlink():
    """Print NVLink status. The whole point of A100 SXM is the interconnect; if
    it's not active we want to know before benchmarking, not after."""
    print("\n=== NVLink status ===")
    try:
        result = subprocess.run(
            ["nvidia-smi", "nvlink", "--status"],
            capture_output=True, text=True, timeout=10,
        )
        print(result.stdout.strip() or "(no output)")
        if "GB/s" not in result.stdout:
            print("\n  WARNING: NVLink does not appear active.")
            print("  Confirm the GPU SKU is A100 SXM (not A100 PCIe).")
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  Could not query NVLink ({e}).")


def load_models():
    print(f"\nLoading tokenizer from {TARGET_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading draft ({DRAFT_MODEL_NAME}) on {DRAFT_DEVICE} in FP16...")
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL_NAME, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(DRAFT_DEVICE)
    draft.eval()

    print(f"Loading target ({TARGET_MODEL_NAME}) on {TARGET_DEVICE} in FP16...")
    print("  (~64GB to load; expect 1-3 minutes)")
    target = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_NAME, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(TARGET_DEVICE)
    target.eval()

    print(f"\n  Draft VRAM:  {torch.cuda.memory_allocated(0) / 1e9:.2f} GB on cuda:0")
    print(f"  Target VRAM: {torch.cuda.memory_allocated(1) / 1e9:.2f} GB on cuda:1")
    return tokenizer, draft, target


@torch.no_grad()
def generate_baseline(target, tokenizer, prompt, num_tokens):
    """Standard greedy decoding using only the target model on cuda:1."""
    inputs = tokenizer(prompt, return_tensors="pt").to(TARGET_DEVICE)
    return target.generate(
        **inputs,
        max_new_tokens=num_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )


@torch.no_grad()
def generate_speculative(target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens):
    """
    HF's built-in speculative decoding. Draft on cuda:0 proposes
    num_assistant_tokens tokens; target on cuda:1 verifies in parallel.
    Output is identical to baseline greedy under do_sample=False.

    num_assistant_tokens_schedule="constant" pins K. Without this, HF defaults
    to a heuristic schedule that adapts K based on running acceptance rate,
    which would mean we are not actually benchmarking the K we requested.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(TARGET_DEVICE)
    return target.generate(
        **inputs,
        max_new_tokens=num_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        assistant_model=draft,
        num_assistant_tokens=num_assistant_tokens,
        num_assistant_tokens_schedule="constant",
    )


def benchmark(generate_fn, prompts, num_tokens, label):
    """One warmup pass, then timed run across all prompts."""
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
        "label": label,
        "total_tokens": total_tokens,
        "total_time_s": elapsed,
        "tokens_per_sec": total_tokens / elapsed,
        "latency_per_token_ms": (elapsed / total_tokens) * 1000,
    }


@torch.no_grad()
def verify_correctness(target, draft, tokenizer, prompts, num_tokens, k_values):
    """Confirm speculative output matches baseline greedy token-for-token.
    HF guarantees this under greedy decoding, but we gate the benchmark on it
    anyway: if the algorithm is wrong, the speed numbers are meaningless."""
    print("\n=== Correctness check ===")
    for prompt in prompts[:3]:
        baseline_ids = generate_baseline(target, tokenizer, prompt, num_tokens)[0].tolist()
        for k in k_values:
            spec_ids = generate_speculative(
                target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens=k
            )[0].tolist()
            if baseline_ids != spec_ids:
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(baseline_ids, spec_ids)) if a != b), -1
                )
                raise AssertionError(
                    f"Mismatch at prompt={prompt!r}, k={k}, position {first_diff}.\n"
                    f"  baseline[{first_diff}:{first_diff+5}] = {baseline_ids[first_diff:first_diff+5]}\n"
                    f"  spec[{first_diff}:{first_diff+5}]     = {spec_ids[first_diff:first_diff+5]}"
                )
        print(f"  ok: {prompt[:40]!r}... matches for k in {k_values}")
    print("All speculative outputs match greedy. Algorithm is correct.")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Need 2 GPUs, found {torch.cuda.device_count()}.")

    print(f"Found {torch.cuda.device_count()} GPUs:")
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}")
    check_nvlink()

    tokenizer, draft, target = load_models()
    verify_correctness(target, draft, tokenizer, PROMPTS, num_tokens=30, k_values=K_VALUES)

    print("\n=== Baseline: Greedy Decoding (target only) ===")
    baseline = benchmark(
        lambda prompt, num_tokens: generate_baseline(target, tokenizer, prompt, num_tokens),
        PROMPTS, NUM_TOKENS_TO_GENERATE, label="greedy",
    )
    print(f"  tokens/sec:    {baseline['tokens_per_sec']:.2f}")
    print(f"  latency/token: {baseline['latency_per_token_ms']:.2f} ms")
    print(f"  total time:    {baseline['total_time_s']:.2f} s")

    spec_results = []
    for k in K_VALUES:
        print(f"\n=== Speculative Decoding (K={k}) ===")
        r = benchmark(
            lambda prompt, num_tokens, k=k: generate_speculative(
                target, draft, tokenizer, prompt, num_tokens, num_assistant_tokens=k
            ),
            PROMPTS, NUM_TOKENS_TO_GENERATE, label=f"speculative_k={k}",
        )
        r["k"] = k
        print(f"  tokens/sec:    {r['tokens_per_sec']:.2f}")
        print(f"  latency/token: {r['latency_per_token_ms']:.2f} ms")
        print(f"  total time:    {r['total_time_s']:.2f} s")
        spec_results.append(r)

    print("\n" + "=" * 70)
    print(
        f"Summary: {DRAFT_MODEL_NAME.split('/')[-1]} (cuda:0) draft + "
        f"{TARGET_MODEL_NAME.split('/')[-1]} (cuda:1) target, NVLink"
    )
    print("=" * 70)
    print(f"{'Method':<22}{'tok/s':>12}{'ms/tok':>14}{'speedup':>12}")
    print("-" * 70)
    print(
        f"{'greedy (baseline)':<22}"
        f"{baseline['tokens_per_sec']:>12.2f}"
        f"{baseline['latency_per_token_ms']:>14.2f}"
        f"{'1.00x':>12}"
    )
    for r in spec_results:
        speedup = r["tokens_per_sec"] / baseline["tokens_per_sec"]
        print(
            f"{'speculative k=' + str(r['k']):<22}"
            f"{r['tokens_per_sec']:>12.2f}"
            f"{r['latency_per_token_ms']:>14.2f}"
            f"{speedup:>11.2f}x"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()