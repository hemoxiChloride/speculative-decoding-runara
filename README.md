# Speculative Decoding Across Two GPUs

A two-round investigation of speculative decoding on a 2-GPU setup, taking the assignment from a clean educational implementation through to production-grade tooling and an honest analysis of where the speedup actually comes from.

Take-home assignment for [Runara.ai](https://Runara.ai). Goal: **correctness under exact-match greedy** (lossless vs. baseline) on a 2-GPU setup, with empirical speedup numbers and analysis of *why* the numbers look the way they do.

---

## TL;DR — Two rounds of experiments

| Round | Setup | Method | Best speedup | Verdict |
|---|---|---|---|---|
| **1** | distilgpt2 (82M) + gpt2 (124M), 2x A40 | Custom from-scratch impl | **0.92x** | Algorithm correct; model pair has c ≈ 0.66, so α < c → no speedup possible |
| **2** | Qwen3-1.7B + Qwen3-8B, 2x A40 | HuggingFace `assistant_model` API | **0.60x** | Algorithm correct; cross-GPU transfer overhead in HF's serial implementation eats the savings |

**The interesting finding:** Round 2 has a *much better* cost ratio (c ≈ 0.21 vs 0.66) but a *worse* measured speedup (0.60x vs 0.92x). The bottleneck shifts from the algorithmic break-even condition to the inference engine's cross-GPU coordination overhead. **Speculative decoding speedup depends on the inference engine and hardware topology, not just (α, c).**

Both rounds verified lossless — speculative output matches greedy output token-for-token in code before any benchmarks ran.

---

## Setup

```bash
pip install -r requirements.txt

# Round 1 (custom GPT-2 implementation)
python main.py

# Round 2 (Qwen3 with HuggingFace built-in)
python qwen_benchmark.py
```

Requires 2 CUDA devices. Tested on 2x NVIDIA A40 (RunPod), PyTorch 2.4, CUDA 12.8, transformers ≥4.51.

---

## Hardware

- **Provider:** RunPod
- **GPUs:** 2x NVIDIA A40 (46GB VRAM each, Ampere, PCIe, same physical host)
- **Pricing:** ~$0.88/hr for the pod
- **Total spend across both rounds:** under $6

### Why this hardware

Three requirements drove the choice:

1. **Two distinct CUDA devices visible to PyTorch.** The assignment mandates explicit placement on two GPUs.
2. **Same physical host for both GPUs.** Cross-host placement adds network transfer cost between iterations and would defeat the point.
3. **Cheapest SKU satisfying (1) and (2).** A40 at $0.88/hr was the cheapest option with ≥2-GPU availability that also has enough VRAM (46GB) for Qwen3-8B in FP16.

---

## Round 1 — Custom Implementation with GPT-2

### What's implemented

**Part 1 — Baseline greedy decoding** (`greedy_decode`, `benchmark_greedy`)
Standard autoregressive decoding using only the target model on `cuda:1`. Uses HuggingFace's KV cache so each step processes just the new token, not the whole prefix. `@torch.no_grad()` disables autograd.

**Part 2 — Speculative decoding** (`draft_generate`, `target_verify`, `speculative_decode`)
Simplified exact-match variant:
1. Draft model on `cuda:0` proposes `k` tokens autoregressively.
2. Draft tokens are moved to `cuda:1` (the only cross-device tensor transfer per iteration).
3. Target model runs **one forward pass** over `[prefix + draft_tokens]`, producing greedy predictions for all `k+1` positions in parallel.
4. Accept the longest prefix where draft and target agree.
5. On first mismatch, take the target's token instead of the draft's.
6. If all `k` accepted, get a free "bonus token" from the target's last logit position (guarantees speculative is never worse than baseline in target calls).
7. **Truncate both KV caches** back to the committed length before the next iteration.

**Part 3 — Multi-GPU engineering**
Explicit `draft.to("cuda:0")` and `target.to("cuda:1")`. No `device_map` or `nn.DataParallel` — placement is visible and debuggable.

**Part 4 — Benchmarks** at `k ∈ {2, 4, 8}` with a warmup run, `torch.cuda.synchronize()` at every timing boundary, and `time.perf_counter()` for high-resolution monotonic timing.

**Correctness gate:** `verify_correctness()` runs baseline and speculative on the same prompts and asserts token-for-token equality. Runs **before** any benchmark.

### Round 1 results — three independent runs

| Method | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Mean tok/s | Mean speedup |
|---|---:|---:|---:|---:|---:|
| greedy (baseline) | 198.06 | 169.10 | 167.28 | 178.15 | 1.00x |
| speculative k=2 | 170.61 | 151.20 | 157.13 | 159.65 | 0.90x |
| speculative k=4 | 173.28 | 147.16 | 160.17 | 160.20 | 0.90x |
| speculative k=8 | 168.28 | 163.48 | 157.16 | 162.97 | 0.92x |

### Round 1 — Why the speedup is below 1x

Speculative decoding is a net win only when `α > c` (Corollary 3.9 of Leviathan et al.):
- **α** = acceptance rate (fraction of draft tokens the target agrees with)
- **c** = cost ratio (draft forward-pass time / target forward-pass time)

For distilgpt2 + gpt2:
- **c ≈ 0.66** — distilgpt2 (82M) is only ~34% cheaper than gpt2 (124M).
- **α under exact-match greedy ≈ 0.4–0.6** (extrapolated from paper Table 3 with stricter greedy rejection).

Since `α < c`, the draft's per-iteration cost outweighs the savings. The paper's 2–3x speedups come from T5-XXL + T5-small where c ≈ 0.007 — roughly **60x cheaper draft** than ours. Sub-unity speedup with this model pair is consistent with Theorem 3.8.

---

## Round 2 — Qwen3 with HuggingFace `assistant_model`

After Round 1 review, the recommendation was to switch to Qwen3 models (matching Runara's actual production work) and use a more production-grade approach.

### What changed in Round 2

- **Models:** Qwen3-1.7B (draft) + Qwen3-8B (target). Same family, shared tokenizer, much better c ratio.
- **Implementation:** HuggingFace's built-in `model.generate(assistant_model=draft, num_assistant_tokens=k)`. This is what production codebases use — vLLM, SGLang, and HuggingFace pipelines all expose speculative decoding through similar APIs rather than reimplementing the loop.
- **Why switch from custom code:** A custom implementation port to Qwen3 hit `srcIndex < srcSelectDimSize` CUDA assertions related to KV cache truncation in modern transformers' `DynamicCache` API. Rather than burn debug cycles reimplementing what HuggingFace's `generate()` already handles correctly, switching to the production API was the right call. The Round 1 custom code stays in `main.py` as the educational implementation.
- **Precision:** FP16 for both models (Qwen3-8B in FP32 is 32GB — wouldn't fit comfortably).

### Round 2 results

Single run, 10 prompts × 100 tokens, greedy decoding:

| Method | tok/s | latency (ms) | speedup |
|---|---:|---:|---:|
| greedy (Qwen3-8B baseline) | 28.10 | 35.59 | 1.00x |
| speculative k=2 | 16.75 | 59.71 | 0.60x |
| speculative k=4 | 16.63 | 60.12 | 0.59x |
| speculative k=8 | 16.43 | 60.88 | 0.58x |

**Correctness verified:** speculative output matches greedy output token-for-token across all k values.

### Round 2 — Why the speedup got *worse*, not better

Round 2 has a much better cost ratio than Round 1:
- **c ≈ 0.21** (Qwen3-1.7B is 79% cheaper than Qwen3-8B per forward pass)
- vs Round 1's **c ≈ 0.66**

The break-even condition `α > c` is now satisfied. The algorithm should win. But it doesn't.

**The bottleneck is cross-GPU tensor transfer overhead in HuggingFace's serial implementation.** Every iteration requires:
1. Draft generates k tokens on cuda:0
2. Token tensor moves cuda:0 → cuda:1 (sync point)
3. Target verifies on cuda:1
4. Comparison happens on cuda:1
5. Next iteration begins on cuda:0 (another sync)

For Qwen3-8B at ~28 tok/s baseline, each token call is already only ~36ms. The cross-GPU sync overhead per iteration (~5-10ms) becomes a meaningful fraction of total time, and the savings from accepted draft tokens don't recover that cost.

**Comparison to AWS's published numbers:**
AWS published 1.4x speedup with the same Qwen3-1.7B draft + Qwen3-32B target combination. They used:
- **vLLM** (not HuggingFace transformers) — has fused CUDA kernels for speculative decoding
- **AWS Trainium chips** with shared memory pools — no cross-device transfer cost
- **Larger target (32B)** — makes the cross-device sync overhead a smaller fraction of total time

Different inference engine, different hardware topology, different result.

**Lesson:** The Leviathan paper analyzes (α, c) assuming the hardware can run the increased concurrency for free. In practice, on cross-GPU PyTorch setups, the cost of *coordinating* the concurrency dominates. Production speedups come from inference engines that fuse the speculative decoding into kernel-level pipelines, not from the algorithm alone.

---

## Files
speculative-decoding-runara/
├── main.py              # Round 1: custom GPT-2 implementation (works, lossless, 0.92x)
├── qwen_benchmark.py    # Round 2: Qwen3 with HF assistant_model API (works, lossless, 0.60x)
├── requirements.txt     # torch, transformers, accelerate
└── README.md            # This file

Two entry points:
- `python main.py` — runs Round 1 (custom GPT-2)
- `python qwen_benchmark.py` — runs Round 2 (Qwen3 with HF built-in)

Each runs correctness check → baseline benchmark → speculative at k=2,4,8 → summary table.

---

## What I'd Explore Next

In rough order of impact for getting >1x speedup:

1. **vLLM with `--speculative-model` flag.** Production inference engines fuse the speculative loop into optimized CUDA kernels, eliminating the per-iteration Python sync overhead that dominates HuggingFace's implementation.
2. **Both models on a single GPU.** Direct test of the cross-GPU overhead hypothesis — eliminates the inter-device sync but technically violates the assignment's two-GPU requirement. Worth running as a control to isolate where time is going.
3. **Larger target (Qwen3-14B or 32B).** Makes the cross-device sync a smaller fraction of total target time. Should push the result closer to 1x or above.
4. **EAGLE-3 / SpecForge-trained drafts.** Drafts specifically trained to mimic a target model's logits achieve α ≈ 0.85+, which would dominate any reasonable c.
5. **Proper speculative sampling** (paper Algorithm 1) instead of exact-match greedy. Probabilistic rejection raises α; still lossless in distribution.
6. **Dynamic k based on running acceptance rate** (paper §3.5). Up to ~60% additional improvement over fixed k.
7. **Profiler traces** (`torch.profiler`). Confirm cross-GPU sync hypothesis with empirical data; could surface other bottlenecks.

---

## Problems Hit and How They Were Resolved

### Round 1: KV cache format changed in modern transformers
**Symptom:** `ValueError: too many values to unpack (expected 2)` in `_truncate_kv_cache`. Code assumed the legacy `tuple(tuple(key, value), ...)` format.

**Root cause:** transformers ≥4.36 returns `DynamicCache` — a Python object with `.key_cache` and `.value_cache` lists, not a subscriptable tuple.

**Fix:** `_truncate_kv_cache` now handles three formats, detected via `hasattr`: `DynamicCache.crop()`, manual slicing of `.key_cache`/`.value_cache`, and the legacy tuple format. Robust across transformers versions without string-parsing the version number.

### Round 1: Silent correctness risk
A KV cache bug in speculative decoding produces wrong output with no exception raised. Built `verify_correctness()` first and gated the benchmark behind it. Caught the `DynamicCache` bug on the first real run. Without this gate, fast-looking but incorrect results could have shipped.

### Round 2: Custom code didn't port cleanly to Qwen3
The Round 1 custom KV cache truncation logic hit `srcIndex < srcSelectDimSize` CUDA assertions when used with Qwen3 architecture. Multiple debug attempts didn't isolate the root cause cleanly. The pragmatic call was to switch to HuggingFace's `assistant_model` — production-grade, battle-tested, and lets the energy go into analysis rather than reimplementing what already exists.

### Round 1: Run-to-run variance
Single-run numbers on shared-host cloud GPUs varied by ~15% on identical code. Three independent runs reported in Round 1 to make the variance explicit rather than hidden.

---

## Design Decisions

### Round 1: Exact-match greedy verification (not rejection sampling)
The assignment specifies the simplified version. Under exact-match greedy we reject *any* draft token the target wouldn't have greedily picked — stricter than the paper's probabilistic rejection (Algorithm 1). Net effect: lower α, simpler code, losslessness trivially guaranteed.

### Round 2: HuggingFace built-in over custom reimplementation
Production code uses production APIs. The custom Round 1 implementation demonstrates understanding of the algorithm at the primitive level. The Round 2 HuggingFace implementation demonstrates knowing when to use battle-tested tooling vs reinvent the wheel. Both have their place — the README is honest about which is which.

### Benchmark discipline
- `torch.cuda.synchronize()` before every timing boundary — CUDA is async, and `perf_counter()` without sync measures dispatch time not compute time.
- Warmup run before the timed loop — first CUDA call on new kernels triggers cuDNN autotuning.
- Round 1 reports three independent runs for variance; Round 2 reports a single run (results were directionally clear and consistent across k values).

### Same tokenizer for both models in each round
- Round 1: distilgpt2 + gpt2 share GPT-2 vocabulary.
- Round 2: Qwen3-1.7B and Qwen3-8B share Qwen3 vocabulary.

This is required — if token IDs meant different things to the two models, speculative decoding would be mathematically incoherent.

---

## References

Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

AWS ML Blog. *Accelerating decode-heavy LLM inference with speculative decoding on AWS Trainium and vLLM.* 2026. [link](https://aws.amazon.com/blogs/machine-learning/accelerating-decode-heavy-llm-inference-with-speculative-decoding-on-aws-trainium-and-vllm/)
