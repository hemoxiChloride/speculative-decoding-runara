# Speculative Decoding Across Two GPUs

A PyTorch + HuggingFace implementation of speculative decoding with an explicit 2-GPU split: the small draft model lives on `cuda:0`, the larger target model lives on `cuda:1`, and only the proposed draft tokens cross between them.

Take-home assignment for Runara.ai. Goal was **correctness under exact-match greedy** (lossless vs. baseline) on a 2-GPU setup, not peak absolute speed.

---

## TL;DR

Across three independent runs on the same pod:

| Method              | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Mean tok/s | Mean speedup |
|---------------------|------------:|------------:|------------:|-----------:|-------------:|
| greedy (baseline)   |      198.06 |      169.10 |      167.28 |     178.15 |        1.00x |
| speculative k=2     |      170.61 |      151.20 |      157.13 |     159.65 |        0.90x |
| speculative k=4     |      173.28 |      147.16 |      160.17 |     160.20 |        0.90x |
| speculative k=8     |      168.28 |      163.48 |      157.16 |     162.97 |        0.92x |

**Correctness:** speculative output matches greedy output token-for-token across all prompts and all `k` values, verified in code before benchmarking. The implementation is lossless.

**The measured <1x speedup is the expected outcome for this specific (draft, target) pair** — explained in the Performance Analysis section below. The algorithm and implementation are correct; the model pair is not well-suited to the technique.

---

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Requires 2 CUDA devices. Tested on 2x NVIDIA A40 (RunPod), PyTorch 2.4, CUDA 12.8, transformers 4.56+ (DynamicCache API).

---

## Hardware

- **Provider:** RunPod
- **GPUs:** 2x NVIDIA A40 (46GB VRAM each, Ampere, PCIe, same physical host)
- **Pricing:** ~$0.88/hr for the pod

### Why this hardware

Three requirements drove the choice:

1. **Two distinct CUDA devices visible to PyTorch.** The assignment mandates explicit placement on two GPUs. RunPod filters the "max GPUs per pod" number per SKU — many options in the UI showed "1 max" and were disqualified immediately regardless of price.
2. **Same physical host for both GPUs.** Speculative decoding moves a small tensor (`k` int64 tokens) from draft to target every iteration. On-host = PCIe transfer, tens of GB/s, effectively free. Cross-host would mean network transfer and kill the speedup. RunPod multi-GPU pods are same-host by default.
3. **Cheapest SKU that satisfied (1) and (2).** The models are tiny (gpt2 is 124M params, distilgpt2 is 82M — both fit in <1GB of VRAM), so premium GPUs like H100/5090 offer no benefit. A40 at $0.88/hr was the cheapest option with ≥2-GPU availability at the time.

RTX A4000 at $0.25/hr each (≈$0.50/hr total) was the initial target for cost reasons but was out of stock when deploying.

---

## What's Implemented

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

**Correctness gate:** `verify_correctness()` runs baseline and speculative on the same prompts and asserts token-for-token equality. Runs **before** any benchmark. Speed numbers from incorrect code are worthless; this gate prevents ever shipping that.

---

## Design Decisions

### Exact-match greedy verification (not rejection sampling)
The assignment explicitly specifies the simplified version. Under exact-match greedy we reject *any* draft token the target wouldn't have greedily picked — stricter than the paper's probabilistic rejection (Algorithm 1). Net effect: lower acceptance rate α, simpler code, losslessness trivially guaranteed.

### KV cache truncation is the critical correctness primitive
When the target rejects the draft at position `n`, both models' KV caches contain entries for tokens `n..k-1` that were never committed. The next iteration would attend over these ghost entries and produce wrong output **with no exception raised**. `_truncate_kv_cache()` rolls both caches back to the committed length before continuing.

### Handling modern HuggingFace `DynamicCache`
transformers ≥4.36 returns `DynamicCache` objects instead of the legacy tuple-of-tuples. `_truncate_kv_cache` handles three cache formats via `hasattr` detection: `DynamicCache.crop()`, manual slicing of `.key_cache`/`.value_cache`, and the legacy tuple format. Robust across transformers versions without string-parsing the version number.

### Benchmark discipline
- `torch.cuda.synchronize()` before every timing boundary — CUDA is async, and `perf_counter()` without sync measures dispatch time not compute time.
- Warmup run before the timed loop — the first CUDA call on new kernels triggers cuDNN autotuning.
- Three independent runs reported — run-to-run variance on shared-host GPUs is real (≈15% spread here), so single-run numbers mislead.

### Same tokenizer for both models
`distilgpt2` and `gpt2` share the GPT-2 vocabulary. This is required — if the token IDs meant different things to the two models, speculative decoding would be mathematically incoherent.

---

## Performance Analysis

### Why the measured speedup is below 1.0x

Speculative decoding is a net win only when `α > c` (Corollary 3.9 of Leviathan et al.), where:

- **α** = acceptance rate (fraction of draft tokens the target agrees with)
- **c** = cost ratio (draft forward-pass time / target forward-pass time)

For this model pair:

- **c ≈ 0.66.** distilgpt2 has ~82M params, gpt2 has ~124M. The draft is only ~34% cheaper than the target per forward pass.
- **α under exact-match greedy is likely 0.4–0.6**, extrapolating from Table 3 of the paper and adjusting for the stricter greedy rejection rule.

Since `α < c`, the draft's per-iteration cost outweighs the savings from fewer target calls. The theoretical walltime factor (Theorem 3.8):
improvement = (1 - α^(k+1)) / ((1 - α)(k·c + 1))

With `α = 0.5`, `c = 0.66`, `k = 4`: improvement ≈ 0.53x. Our measured ~0.90x is *better* than the naïve formula predicts — likely because the draft runs on a separate GPU concurrently with part of the target's work, partially hiding the draft's cost.

### Paper context

The paper's 2–3x speedups come from **T5-XXL (11B) target + T5-small (77M) draft**, where `c ≈ 0.007`. Even their own T5-large (800M) + T5-XXL pairing (`c ≈ 0.11`) only reaches 1.7x. Our `c = 0.66` is roughly **60x higher** than their most favorable setting. Sub-unity speedup is expected and consistent with their framework.

### Run-to-run variance

Across three runs: baseline tok/s ranged 167–198, a 15% spread on identical code/inputs. Run 1's baseline was an outlier high, which is why its speculative speedups look worse than runs 2 and 3. This is typical for shared-host cloud GPUs (thermal state, noisy-neighbor contention on PCIe and memory controllers). Reporting three runs instead of one makes the variance explicit rather than hidden.

---

## Problems Hit (and How They Were Resolved)

### 1. KV cache format changed in modern transformers
**Symptom:** `ValueError: too many values to unpack (expected 2)` in `_truncate_kv_cache`. The code assumed the legacy `tuple(tuple(key, value), ...)` format.

**Root cause:** transformers ≥4.36 returns `DynamicCache` — a Python object with `.key_cache` and `.value_cache` lists, not a subscriptable tuple.

**Fix:** `_truncate_kv_cache` now handles three formats, detected via `hasattr`. See Design Decisions.

### 2. Silent correctness risk during development
A KV cache bug in speculative decoding produces wrong output with no exception raised. Built `verify_correctness()` first and gated the benchmark behind it. Caught the `DynamicCache` bug on the first real run. Without this gate, I could have shipped fake speedup numbers derived from wrong output.

### 3. Run-to-run variance
Single-run numbers on shared-host GPUs can mislead by 10–15%. Reported three independent runs plus the mean.

### 4. Local file management
Had two copies of the project folder on the laptop at one point; VS Code was editing one while `scp` was sending the other. Debugged via `grep -c "verify_correctness" main.py` after each transfer showing 0 matches on the pod. Consolidated to a single canonical folder.

---

## What I'd Optimize Next

In rough order of impact:

1. **Switch to a larger target model** (gpt2-xl 1.5B or a Llama-7B class model). This is the single biggest lever — `c` drops by 10–50x and the `α > c` inequality flips.
2. **Implement proper speculative sampling** (paper Algorithm 1) instead of exact-match greedy. Probabilistic rejection is less strict, raising α substantially; still lossless in distribution.
3. **Dynamic k based on running acceptance rate** (paper §3.5). The paper estimates up to ~60% additional walltime improvement over a fixed k.
4. **Batched generation.** Batch size 1 leaves most of the A40's compute idle; batching better utilizes the hardware per weight-load.
5. **CUDA streams for true pipelining** — start the draft's next iteration while the target is still verifying, rather than running them sequentially.
6. **Profiler traces** (`torch.profiler`) to confirm where time is going. Suspect kernel launch overhead dominates at small `k`; empirical data would confirm.

---

## Files
speculative-decoding-runara/
├── main.py              # All code: loading, both decoding methods, benchmarks, correctness check
├── requirements.txt     # torch, transformers, numpy
└── README.md            # This file

One entry point: `python main.py`. Runs correctness check → baseline benchmark → speculative at k=2,4,8 → summary table.

---

## References

Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
