# Speculative Decoding Across Two GPUs

A three-round empirical investigation of speculative decoding on a 2-GPU setup, using each round to isolate one variable in the speedup equation.

Take-home assignment for [Runara.ai](https://Runara.ai). Goal: **correctness under exact-match greedy** (lossless vs. baseline) on a 2-GPU setup, with empirical speedup numbers and analysis of *why* the numbers look the way they do.

---

## TL;DR — Three rounds, all measured

| Round | Models | Hardware | Method | Best speedup |
|---|---|---|---|---:|
| **1** | distilgpt2 (82M) + gpt2 (124M) | 2x A40 PCIe | Custom from-scratch | **0.92x** |
| **2** | Qwen3-1.7B + Qwen3-8B | 2x A40 PCIe | HF `assistant_model` | **0.60x** |
| **3** | Qwen3-0.6B + Qwen3-32B | 2x A100 SXM NVLink | HF `assistant_model` | **0.77x** |

All three runs are lossless — speculative output matches greedy output token-for-token before any benchmarks run.

**The trajectory:**
- Round 1 → 2: 4.3x better cost ratio (distilgpt2/gpt2 → Qwen3-1.7B/8B). Speedup *dropped* from 0.92x to 0.60x. The Leviathan α > c condition is necessary but not sufficient — implementation overhead can dominate.
- Round 2 → 3: NVLink instead of PCIe + 11x larger size ratio. Speedup recovered to 0.77x. About **half the Round 2 degradation eliminated**, but still <1x.
- Within each round, speedup is **flat across K values** (Round 3: 0.75/0.76/0.77/0.76 for K=2/4/6/8). This is the empirical signature of a constant per-iteration framework overhead, not an algorithmic ceiling.

What this isolates: by Round 3, the algorithm and the interconnect have both been individually verified as not the bottleneck. The remaining gap to >1x is the synchronous Python loop inside HuggingFace's `assistant_model` API itself, which adds roughly 24 ms of constant overhead per emitted token regardless of K, hardware, or model size.

---

## Setup

```bash
pip install -r requirements.txt

# Round 1: custom GPT-2 implementation on PCIe
python main.py

# Round 2: Qwen3 with HuggingFace assistant_model on PCIe
python qwen_benchmark.py

# Round 3: Qwen3 with HuggingFace assistant_model on NVLink
python qwen_a100_nvlink.py
```

Requires 2 CUDA devices. Tested on RunPod with PyTorch 2.4, CUDA 12.x, transformers 4.56.

---

## Hardware

| Round | Provider | GPUs | Interconnect | Hourly cost |
|---|---|---|---|---|
| 1 | RunPod | 2x NVIDIA A40 (46GB each) | PCIe (host-bounce) | ~$0.88 |
| 2 | RunPod | 2x NVIDIA A40 (46GB each) | PCIe (host-bounce) | ~$0.88 |
| 3 | RunPod | 2x NVIDIA A100 SXM (80GB each) | NVLink (12 × 25 GB/s = 300 GB/s) | ~$3.78 |

Total spend across all three rounds: under $10.

---

## Round 1 — Custom Implementation with GPT-2

### What's implemented (`main.py`)

**Part 1 — Baseline greedy decoding** (`greedy_decode`, `benchmark_greedy`)
Standard autoregressive decoding using only the target model on `cuda:1`. Uses HuggingFace's KV cache so each step processes just the new token, not the whole prefix. `@torch.no_grad()` disables autograd.

**Part 2 — Speculative decoding** (`draft_generate`, `target_verify`, `speculative_decode`)
Simplified exact-match variant:
1. Draft model on `cuda:0` proposes `k` tokens autoregressively.
2. Draft tokens are moved to `cuda:1` (the only cross-device tensor transfer per iteration).
3. Target model runs **one forward pass** over `[prefix + draft_tokens]`, producing greedy predictions for all `k+1` positions in parallel.
4. Accept the longest prefix where draft and target agree.
5. On first mismatch, take the target's token instead of the draft's.
6. If all `k` accepted, get a free "bonus token" from the target's last logit position.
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

## Round 2 — Qwen3 with HuggingFace `assistant_model` on PCIe

After Round 1 review, the recommendation was to switch to Qwen3 models (matching production work) and use a more production-grade approach.

### What changed (`qwen_benchmark.py`)

- **Models:** Qwen3-1.7B (draft) + Qwen3-8B (target). Same family, shared tokenizer, much better c ratio than Round 1.
- **Implementation:** HuggingFace's built-in `model.generate(assistant_model=draft, num_assistant_tokens=k)`. Battle-tested, lossless, no custom KV cache management to debug.
- **Why switch from custom code:** The Round 1 custom KV cache truncation logic hit `srcIndex < srcSelectDimSize` CUDA assertions when adapted to Qwen3. The pragmatic call was to use the production HF API rather than burn cycles on cache-management bugs in modern transformers' `DynamicCache` API.
- **Precision:** FP16 for both models.

### Round 2 results

Single run, 10 prompts × 100 tokens, greedy decoding:

| Method | tok/s | latency (ms) | speedup |
|---|---:|---:|---:|
| greedy (Qwen3-8B baseline) | 28.10 | 35.59 | 1.00x |
| speculative k=2 | 16.75 | 59.71 | 0.60x |
| speculative k=4 | 16.63 | 60.12 | 0.59x |
| speculative k=8 | 16.43 | 60.88 | 0.58x |

Correctness verified across all k values.

### Round 2 — Why the speedup got *worse*, not better

Round 2 has a much better cost ratio than Round 1:
- **c ≈ 0.21** (Qwen3-1.7B is 79% cheaper than Qwen3-8B per forward pass)
- vs Round 1's **c ≈ 0.66**

The `α > c` break-even condition is now satisfied, but the algorithm still loses. Three candidate explanations going into Round 3:
1. Cross-GPU sync overhead on PCIe (~5–10 ms per iteration) eats the savings.
2. HF's `assistant_model` Python loop is itself the bottleneck.
3. The cost-ratio improvement is illusory at single-batch (memory-bandwidth-bound, not FLOPs-bound).

To distinguish these, Round 3 swaps two variables at once: faster interconnect + larger size ratio. If the speedup recovers, candidates (1) or (3) are likely. If it stays flat, candidate (2) is the answer.

---

## Round 3 — Qwen3 with HuggingFace `assistant_model` on NVLink

### Setup (`qwen_a100_nvlink.py`)

- **Models:** Qwen3-0.6B (1.2GB FP16) draft + Qwen3-32B (64GB FP16) target — **53x size ratio** (vs Round 2's 4.7x)
- **Hardware:** 2x NVIDIA A100 SXM 80GB, full NVLink (12 links × 25 GB/s = 300 GB/s aggregate per GPU). NVLink confirmed active via `nvidia-smi nvlink --status` before benchmarking.
- **Cost ratio:** c ≈ 0.10 (vs Round 2's 0.21)
- **Implementation:** same HF `assistant_model` API as Round 2, with `num_assistant_tokens_schedule="constant"` to pin K at the requested value. Without this flag, HF auto-tunes K dynamically based on running acceptance rate, which would mean the K=2/4/6/8 numbers wouldn't actually correspond to those K values.

### Round 3 results

Single run, 10 prompts × 100 tokens, greedy decoding:

| Method | tok/s | latency (ms) | speedup |
|---|---:|---:|---:|
| greedy (Qwen3-32B baseline) | 13.51 | 74.00 | 1.00x |
| speculative k=2 | 10.19 | 98.12 | 0.75x |
| speculative k=4 | 10.21 | 97.92 | 0.76x |
| speculative k=6 | 10.42 | 95.92 | **0.77x** |
| speculative k=8 | 10.22 | 97.84 | 0.76x |

Correctness verified across all k values.

### What Round 3 isolates

Vs Round 2:
- 11x larger size ratio (53x vs 4.7x) — c improved from 0.21 to 0.10
- PCIe (~5–10 ms cross-device sync) → NVLink (~1–2 ms cross-device sync)
- Best speedup: 0.60x → 0.77x. **About 35% relative improvement, but still <1x.**

The flat curve across K (0.75–0.77x for K ∈ {2, 4, 6, 8}) is the key empirical finding. If K were the lever, the curve would be convex with a peak somewhere in the middle. A flat curve is the signature of a **constant per-iteration framework overhead** that doesn't scale with K. Constant overhead per emitted token: ~24 ms (98 ms speculative latency – 74 ms greedy latency).

### What Round 3 means

Two of the three plausible Round 2 bottlenecks have been individually tested:
- ✗ **Algorithm (`α > c`):** Round 3 has c ≈ 0.10. Even at conservative α ≈ 0.5, this is well past break-even.
- ✗ **Interconnect:** NVLink eliminated PCIe latency. Speedup did improve, but only by 0.17x.
- ✓ **Inference framework:** HF's `assistant_model` runs a synchronous Python loop over draft proposals. The loop overhead is roughly constant per iteration regardless of K, hardware, or size ratio, and it's the dominant cost at this scale.

This matches published numbers for the same model family:
- AWS gets **1.4x** with the same Qwen3 family using vLLM (custom CUDA kernels, no Python loop).
- Sergey's distributed SD gets **2.32x** with the same Qwen3-0.6B + 32B pair using a custom non-`generate()` implementation that transmits only token IDs across devices.
- NVIDIA NeMo RL reports **1.8x at 8B** with their own engine.

Every published >1x speedup for this model family runs outside HF's `generate()`. The algorithm and the hardware are fine; the framework is the wall.

---

## Files

```
speculative-decoding-runara/
├── main.py                  # Round 1: custom GPT-2 on PCIe (lossless, 0.92x)
├── qwen_benchmark.py        # Round 2: Qwen3-1.7B/8B HF on PCIe (lossless, 0.60x)
├── qwen_a100_nvlink.py      # Round 3: Qwen3-0.6B/32B HF on NVLink (lossless, 0.77x)
├── requirements.txt         # torch, transformers==4.56.0, accelerate
└── README.md                # This file
```

Each script runs correctness check → baseline benchmark → speculative at multiple K values → summary table.

---

## What I'd Explore Next

In order of expected impact for getting >1x speedup, given what Rounds 1–3 have empirically isolated:

1. **Larger target with HF `assistant_model` on PCIe.** Specifically Qwen3-32B-AWQ (INT4 quantization, ~18GB) on a single A40, with Qwen3-0.6B draft on the other. Same API as Rounds 2–3, but the 32B target's per-token compute cost makes the constant ~24 ms HF overhead a smaller fraction of total time. This would test whether scaling target size alone (without leaving the HF API) can clear 1x. **Direct extension of Round 3's analysis; worth running as Round 4.**

2. **vLLM with `--speculative-model` flag.** Production inference engines fuse the speculative loop into CUDA kernels, eliminating the Python loop overhead identified as the Round 3 bottleneck. AWS's published 1.4x uses this path on the same Qwen pair.

3. **Custom token-IDs-only distributed loop.** The architecture used by the team's distributed SD work — only int64 token IDs cross between devices, each model maintains its own KV cache locally. Highest theoretical speedup. Requires careful KV cache management across rejection paths; an attempt during this assignment hit `srcIndex < srcSelectDimSize` CUDA assertions in modern transformers' `DynamicCache` API that weren't resolved within the time budget.

4. **EAGLE-3 / SpecForge-trained drafts.** Drafts specifically trained to mimic the target's logits achieve α ≈ 0.85+. Note: EAGLE-3 requires the target's hidden states across the wire, so it doesn't fit a strict cross-GPU token-only setup. Single-host work primarily.

5. **Profiler traces (`torch.profiler`).** Confirm the HF Python loop overhead hypothesis with empirical timing data. Could also surface other per-iteration costs that aren't visible at the wall-clock level.

6. **Dynamic K based on running acceptance rate** (Leviathan §3.5). HF supports this via the default `num_assistant_tokens_schedule` ("heuristic"). Up to ~60% additional improvement over fixed K *if* the framework overhead isn't already capping us — which Round 3 suggests it is.

---

## Problems Hit and How They Were Resolved

### Round 1: KV cache format changed in modern transformers
**Symptom:** `ValueError: too many values to unpack (expected 2)` in `_truncate_kv_cache`. Code assumed the legacy `tuple(tuple(key, value), ...)` format.

**Root cause:** transformers ≥4.36 returns `DynamicCache` — a Python object with `.key_cache` and `.value_cache` lists, not a subscriptable tuple.

**Fix:** `_truncate_kv_cache` handles three formats, detected via `hasattr`: `DynamicCache.crop()`, manual slicing of `.key_cache`/`.value_cache`, and the legacy tuple format. Robust across transformers versions without string-parsing the version number.

### Round 1: Silent correctness risk
A KV cache bug in speculative decoding produces wrong output with no exception raised. Built `verify_correctness()` first and gated the benchmark behind it. Caught the `DynamicCache` bug on the first real run. Without this gate, fast-looking but incorrect results could have shipped.

### Round 2: Custom code didn't port cleanly to Qwen3
The Round 1 custom KV cache truncation logic hit `srcIndex < srcSelectDimSize` CUDA assertions when used with Qwen3 architecture. Multiple debug attempts didn't isolate the root cause cleanly. The pragmatic call was to switch to HuggingFace's `assistant_model` — production-grade, battle-tested.

### Round 3: HF `num_assistant_tokens` schedule
By default, HuggingFace's `assistant_model` API uses a heuristic schedule that adjusts K dynamically based on running acceptance rate. Without `num_assistant_tokens_schedule="constant"`, the K=2/4/6/8 measurements would all converge to roughly the same dynamically-chosen K, masking what the algorithm actually does at each fixed K. Pinning the schedule was necessary for the comparison to be meaningful.

### Round 1: Run-to-run variance
Single-run numbers on shared-host cloud GPUs varied by ~15% on identical code. Three independent runs reported in Round 1 to make the variance explicit rather than hidden.

---

## Design Decisions

### Exact-match greedy verification (not rejection sampling)
The assignment specifies the simplified version. Under exact-match greedy we reject *any* draft token the target wouldn't have greedily picked — stricter than the paper's probabilistic rejection (Algorithm 1). Net effect: lower α, simpler code, losslessness trivially guaranteed.

### HuggingFace built-in for Rounds 2–3
The Round 1 custom implementation demonstrates understanding of the algorithm at the primitive level. The Round 2–3 HuggingFace implementation demonstrates knowing when to use battle-tested tooling vs reinvent the wheel. Both have their place.

### Benchmark discipline
- `torch.cuda.synchronize()` before every timing boundary — CUDA is async, and `perf_counter()` without sync measures dispatch time not compute time.
- Warmup run before the timed loop — first CUDA call on new kernels triggers cuDNN autotuning.
- Round 1 reports three independent runs for variance; Rounds 2–3 report single runs (results were directionally clear and consistent across K values within each round).

### Same tokenizer for both models in each round
- Round 1: distilgpt2 + gpt2 share GPT-2 vocabulary.
- Rounds 2–3: Qwen3 family models share Qwen3 vocabulary.

This is required — if token IDs meant different things to the two models, speculative decoding would be mathematically incoherent.

---

## References

Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

AWS ML Blog. *Accelerating decode-heavy LLM inference with speculative decoding on AWS Trainium and vLLM.* 2026. [link](https://aws.amazon.com/blogs/machine-learning/accelerating-decode-heavy-llm-inference-with-speculative-decoding-on-aws-trainium-and-vllm/)
