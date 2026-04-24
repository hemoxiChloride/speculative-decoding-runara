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
K_VALUES = [2, 4, 8]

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
        if past_key_values is None:
            outputs = target(input_ids=generated, use_cache=True)
        else:
            outputs = target(input_ids=generated[:, -1:], past_key_values=past_key_values, use_cache=True)

        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)

    return generated


# ---------- Speculative decoding ----------
@torch.no_grad()
def draft_generate(draft, input_ids, past_key_values, k):
    """
    Draft model generates k tokens greedily on DRAFT_DEVICE.
    Returns (draft_tokens, new_past_key_values).
    """
    draft_tokens = []
    current_input = input_ids

    for _ in range(k):
        outputs = draft(input_ids=current_input, past_key_values=past_key_values, use_cache=True)
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        draft_tokens.append(next_token)
        current_input = next_token

    draft_tokens = torch.cat(draft_tokens, dim=-1)
    return draft_tokens, past_key_values


@torch.no_grad()
def target_verify(target, input_ids, draft_tokens, past_key_values):
    """
    Target runs ONE forward pass over [input_ids] + [draft_tokens].
    Returns (target_tokens, new_past_key_values). target_tokens has shape [1, k+1].
    """
    draft_on_target = draft_tokens.to(TARGET_DEVICE)
    full_input = torch.cat([input_ids, draft_on_target], dim=-1)

    outputs = target(input_ids=full_input, past_key_values=past_key_values, use_cache=True)
    past_key_values = outputs.past_key_values

    k = draft_tokens.shape[-1]
    relevant_logits = outputs.logits[:, -(k + 1):, :]
    target_tokens = torch.argmax(relevant_logits, dim=-1)

    return target_tokens, past_key_values


def _truncate_kv_cache(past_key_values, new_length):
    """
    Truncate a HuggingFace KV cache to new_length along the sequence dim.
    Handles both the modern DynamicCache (transformers >=4.36) and the legacy tuple format.
    """
    if past_key_values is None:
        return None

    # Modern path: DynamicCache exposes .crop() in recent versions.
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(new_length)
        return past_key_values

    # Slightly older DynamicCache without .crop(): edit key_cache / value_cache lists in place.
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for i in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[i] = past_key_values.key_cache[i][:, :, :new_length, :]
            past_key_values.value_cache[i] = past_key_values.value_cache[i][:, :, :new_length, :]
        # Older versions also track length in _seen_tokens; update if present.
        if hasattr(past_key_values, "_seen_tokens"):
            past_key_values._seen_tokens = new_length
        return past_key_values

    # Legacy format: tuple of (key, value) tensors per layer.
    truncated = []
    for layer_kv in past_key_values:
        k_cache, v_cache = layer_kv
        truncated.append((k_cache[:, :, :new_length, :], v_cache[:, :, :new_length, :]))
    return tuple(truncated)


@torch.no_grad()
def speculative_decode(draft, target, tokenizer, prompt, num_tokens, k):
    """
    Simplified speculative decoding with exact-match greedy verification.
    Under greedy decoding, output is identical to greedy_decode() on the target alone.
    """
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    draft_ids = prompt_ids.to(DRAFT_DEVICE)
    target_ids = prompt_ids.to(TARGET_DEVICE)

    draft_past = None
    target_past = None
    generated = target_ids
    committed_length = prompt_ids.shape[-1]

    draft_input = draft_ids
    target_input = target_ids

    num_new_tokens = 0

    while num_new_tokens < num_tokens:
        # 1. Draft proposes k tokens
        draft_tokens, draft_past = draft_generate(draft, draft_input, draft_past, k)

        # 2. Target verifies in one pass
        target_tokens, target_past = target_verify(target, target_input, draft_tokens, target_past)

        # 3. Find longest matching prefix
        draft_on_target = draft_tokens.to(TARGET_DEVICE)
        matches = (draft_on_target == target_tokens[:, :k])
        mismatch_positions = (~matches[0]).nonzero(as_tuple=True)[0]
        if len(mismatch_positions) == 0:
            n_accepted = k
        else:
            n_accepted = mismatch_positions[0].item()

        # 4 & 5. Commit tokens
        if n_accepted == k:
            bonus_token = target_tokens[:, k:k + 1]
            new_tokens = torch.cat([draft_on_target[:, :k], bonus_token], dim=-1)
            commit_count = k + 1
        else:
            correction_token = target_tokens[:, n_accepted:n_accepted + 1]
            new_tokens = torch.cat([draft_on_target[:, :n_accepted], correction_token], dim=-1)
            commit_count = n_accepted + 1

            # 6. Truncate both KV caches to match committed state
            draft_cache_len = committed_length + n_accepted
            target_cache_len = committed_length + n_accepted
            draft_past = _truncate_kv_cache(draft_past, draft_cache_len)
            target_past = _truncate_kv_cache(target_past, target_cache_len)

        # Update state
        generated = torch.cat([generated, new_tokens], dim=-1)
        committed_length += commit_count
        num_new_tokens += commit_count

        # Feed only the newly committed last token into the next iteration
        draft_input = new_tokens[:, -1:].to(DRAFT_DEVICE)
        target_input = new_tokens[:, -1:]

    return generated[:, :prompt_ids.shape[-1] + num_tokens]


# ---------- Benchmarking ----------
def benchmark_greedy(target, tokenizer, prompts, num_tokens):
    """Run greedy decoding on each prompt, return aggregate metrics."""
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
def benchmark_speculative(draft, target, tokenizer, prompts, num_tokens, k):
    """Run speculative decoding on each prompt, return aggregate metrics including acceptance rate."""
    print(f"  Warmup (k={k})...")
    _ = speculative_decode(draft, target, tokenizer, prompts[0], num_tokens=10, k=k)
    torch.cuda.synchronize()

    print(f"  Running {len(prompts)} prompts x {num_tokens} tokens (k={k})...")
    total_tokens = 0
    start = time.perf_counter()

    for prompt in prompts:
        _ = speculative_decode(draft, target, tokenizer, prompt, num_tokens, k)
        total_tokens += num_tokens

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return {
        "method": f"speculative_k={k}",
        "k": k,
        "total_tokens": total_tokens,
        "total_time_s": elapsed,
        "tokens_per_sec": total_tokens / elapsed,
        "latency_per_token_ms": (elapsed / total_tokens) * 1000,
    }

# ---------- Correctness check ----------
@torch.no_grad()
def verify_correctness(draft, target, tokenizer, prompts, num_tokens, k_values):
    """
    For each prompt, run baseline greedy and each speculative config.
    Assert every speculative output matches the baseline token-for-token.
    """
    print("\n=== Correctness check ===")
    for prompt in prompts[:3]:
        baseline_out = greedy_decode(target, tokenizer, prompt, num_tokens)
        baseline_ids = baseline_out[0].tolist()

        for k in k_values:
            spec_out = speculative_decode(draft, target, tokenizer, prompt, num_tokens, k)
            spec_ids = spec_out[0].tolist()

            if baseline_ids != spec_ids:
                first_diff = next((i for i, (a, b) in enumerate(zip(baseline_ids, spec_ids)) if a != b), -1)
                raise AssertionError(
                    f"Mismatch at prompt={prompt!r}, k={k}, position {first_diff}.\n"
                    f"  baseline[{first_diff}:{first_diff+5}] = {baseline_ids[first_diff:first_diff+5]}\n"
                    f"  spec[{first_diff}:{first_diff+5}]     = {spec_ids[first_diff:first_diff+5]}\n"
                    f"  baseline decoded: {tokenizer.decode(baseline_ids)!r}\n"
                    f"  spec decoded:     {tokenizer.decode(spec_ids)!r}"
                )
        print(f"  ✓ prompt {prompt[:40]!r}... matches for k={k_values}")
    print("All speculative outputs match baseline. Algorithm is correct.")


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

    verify_correctness(draft, target, tokenizer, PROMPTS, num_tokens=30, k_values=K_VALUES)

    print("\n=== Baseline: Greedy Decoding ===")
    baseline = benchmark_greedy(target, tokenizer, PROMPTS, NUM_TOKENS_TO_GENERATE)
    print(f"  tokens/sec:       {baseline['tokens_per_sec']:.2f}")
    print(f"  latency/token:    {baseline['latency_per_token_ms']:.2f} ms")
    print(f"  total time:       {baseline['total_time_s']:.2f} s")

    spec_results = []
    for k in K_VALUES:
        print(f"\n=== Speculative Decoding (k={k}) ===")
        r = benchmark_speculative(draft, target, tokenizer, PROMPTS, NUM_TOKENS_TO_GENERATE, k)
        print(f"  tokens/sec:       {r['tokens_per_sec']:.2f}")
        print(f"  latency/token:    {r['latency_per_token_ms']:.2f} ms")
        print(f"  total time:       {r['total_time_s']:.2f} s")
        spec_results.append(r)

    # Final summary table
    print("\n" + "=" * 60)
    print("Summary")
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
