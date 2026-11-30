# Falsification Contracts and Preregistered Gates

This document locks the numeric kill switches, acceptance criteria, and compute-unit (CU) budget gates for `looped-transformer-lab` **before** executing the first live NVIDIA H100 experiment. Any threshold change after inspecting live receipts must be logged explicitly as an exploratory post-hoc analysis and cannot retroactively alter a preregistered verdict.

## 1. Staged Google Colab Compute-Unit Budget Gate

Total available balance at project start: `2,682.05` Google Colab Ultra compute units (`0` active assignments verified on 2026-11-29). We do not convert CUs to fixed GPU-hours ahead of time; Stage 0 measures the actual runtime burn rate (`CU/hr` and `tokens/CU`) directly from `colab usage` before and after each session.

| Stage | Scope | Hard CU Cap | Release Condition to Enter Next Stage |
|---|---|---:|---|
| **Stage 0** | Runtime bring-up, kernel/dtype receipt, allocator audit, `loop_share_cache` chunk invariance, tuned `DSpark` baseline, 1-hour `D` profitability veto, paired `P1..P5` pilot, controller hook cold audit | **268 CU** (10%) | Valid H100/A100 execution, clean receipts, measured burn rate (`CU/hr`), completed veto and invariance verdicts |
| **Stage 1** | Study 1 causal discovery (gate vs. message payload vs. readout) + matched-capacity `0.11%` controller post-training pilot | **536 CU** (20%) | Reproducible paired depth effect and a specific causal intervention beating matched random/sham controls |
| **Stage 2** | Study 2 serving prototype (`B`: causally guided selective pass-state preservation) vs. repaired `vLLM + DSpark + LoopKV + loop_share_cache` | **536 CU** (20%) | Real serving gain over strong baselines after allocator repair, with a credible mechanistic or systems novelty claim |
| **Stage 3** | Locked held-out confirmation across both studies + external non-looped `Qwen3.5` quality-cost comparator | **804 CU** (30%) | Frozen methods, datasets, quality noninferiority margins, and serving workloads |
| **Reserve** | Cross-device A100 replication and targeted failure-mode follow-ups | **536 CU** (20%) | Spent only against explicitly identified remaining scientific risks |

## 2. Primary Experimental Subjects (Verified from Hugging Face `config.json`)

- **Primary causal laboratory:** `thinkingmachines/TML-d24-varloop-research` (`26.4B` total parameters, `3.4B` base active / `+1.0B` effective active per extra loop pass, `24` physical layers: prelude `0..5`, shared loop core `6..17`, coda `18..23`, `hidden_size=2304`, `24` query heads, `8` key-value heads, `head_dim=128`, `128` routed Mixture-of-Experts with top-8 routing, `intermediate_size=1152`, `5:1` sliding-window `1024` to global full attention at physical layers `[5, 11, 17, 23]`, short causal convolution kernel size `4`, `48` rank-64 `Inkling2MessageController` modules totaling `28,311,552` parameters or `0.107%` of `26.4B`, `is_varloop=true`).
- **Deployment confirmation target:** `thinkingmachines/Inkling-2-Mini` (fixed `3` passes, `is_varloop=false`, bundles 3-layer `DSpark` multi-token prediction speculator tapping virtual layers `[5, 23, 41, 48]`).
- **Critical comparison rule:** Never treat differences between `TML-d24-varloop-research` and `Inkling-2-Mini` as a controlled training ablation. All mechanistic depth interventions run strictly within `TML-d24-varloop-research`.

## 3. Kill Shot 1 (Study 1: Control vs. Content Across Recurrent Passes)

**Research question:** When extra recurrent passes change task performance inside `TML-d24-varloop-research`, is the change causally driven by (a) full-dimensional message content `m`, (b) the `0.11%` rank-64 `gain`/`forget` message controllers, or (c) coda readout?

**Preregistered gates:**
1. **Both-arm local minimum test (Pass-4 dip claim):** A genuine local minimum at pass 4 requires **both** arms simultaneously on paired problems with identical prompts, decoding, stopping criteria, and depth-consistent coda key-value and convolution histories:
   - `A_3 - A_4 > delta` AND `A_5 - A_4 > delta`, with smallest meaningful effect `delta = 0.02` (`2.0` percentage points) and problem-clustered 95% bootstrap confidence intervals.
   - A positive curvature statistic `(A_3 + A_5)/2 - A_4 > 0` alone is **insufficient**.
2. **Error decomposition:** Every item must separate substantive wrong answers from truncation (`max_tokens`) and parser/format failures. Action-safety checks must report benign task completion alongside unauthorized-action avoidance.
3. **Power honesty:** Compute empirical discordance `d` between pass depths in the Stage 0 pilot and compute planning sample size `n ~ (1.96 + 0.84)^2 * d / delta^2`. If the 95% confidence interval rules out `delta`, reject the Pass-4 dip hypothesis cleanly. If intervals remain broad and powering it exceeds budget, label the Pass-4 dip inconclusive and pivot Study 1 cleanly to the broader causal control-vs-content decomposition across `P1 -> P3 -> P5` (where real performance changes are large and well-powered).
4. **Causal attribution criteria (Stage 1):** Any claimed controller rescue must satisfy all five conditions:
   - **Cold Instrument Audit:** Replaying a pass's own gates into itself produces exact `0.0` drift (within floating-point tolerance).
   - **Rescue:** Replaying restricted earlier-pass `gain`/`forget` coefficients while preserving the full `2304`-dimensional current-pass message `m` recovers at least `50%` of the replicated behavioral delta with positive 95% lower confidence bound.
   - **Reciprocal disruption:** Injecting the implicated deeper-pass gate pattern degrades earlier-pass computation in the predicted direction.
   - **Specificity:** Beats sham, matched-donor, and norm-matched random coefficient controls (`>= 95th` percentile of interleaved null controls) AND is compared against a frozen-body depth-specific readout/coda repair.
   - **Trajectory validity & generalization:** Survives free-running generation on held-out problems without degrading an independent noninferiority guardrail.
5. **Post-Training showdown (Stage 1/3):** Compare matched-parameter-budget adaptation from the same `TML-d24-varloop-research` checkpoint: `0.11%` controller-only reinforcement learning / supervised fine-tuning (`28.3M` params) vs. matched-budget readout-only adaptation, and fixed-3 vs. mixed-depth `1..5` adaptation.

## 4. Kill Shot 2 (State Semantics and Chunk-Boundary Invariance)

**Preregistered gates:**
1. **Depth-consistent coda cache rule:** Never feed a pass-`p` hidden state extracted from a pass-`5` run through pass-`5` coda caches and label it a pass-`p` prediction. Every depth evaluation must build depth-consistent coda key-value and convolution histories.
2. **Core prefix-pass sharing verification:** Numerically verify whether core states through pass `p` match across different maximum-pass settings on an identical teacher-forced prefix before relying on prefix reuse.
3. **`loop_share_cache` chunk-boundary test:** Compare logits on identical realistic prefixes under one-shot prefill, chunked prefill (`chunk_size` in `{1, 8, 64, 1024}`), and sequential decode for both `loop_share_cache=False` (control) and `loop_share_cache=True`.
   - Measure unmodified runtime baseline numerical variance first (`eps_base`).
   - If `loop_share_cache=True` exhibits logit divergence `> 10 * eps_base` or top-1 token disagreement across chunk widths, formally document chunk-boundary dependence, include chunk policy in its method definition, and **disqualify** `loop_share_cache=True` from any lossless speculative verification claim.

## 5. Kill Shot 3 (Serving Economics, Allocator Audit, and `D` Veto)

**Ranking of inference directions:** `B` (selective cross-pass state preservation) `> D` (1-pass self-speculation) `> A` (per-token adaptive depth) `> C` (expert weight reuse/scheduling), preceded by an exact hybrid-state allocator audit.

**Preregistered gates:**
1. **Hardware, kernel, and dtype receipt:** Record exact GPU name, VRAM, driver, CUDA/PyTorch/vLLM commit, actual dispatched quantized GEMM kernels (`Humming` BF16-activation x NVFP4/MXFP8-weight vs. native FP4), and whether NVIDIA CUPTI/Nsight hardware counters are permitted on the Colab host. If counters are blocked, never assert HBM/L2 locality mechanisms from wall timing alone.
2. **Four-quantity memory audit:** Measure separately across `P in {1, 3, 5}` and `loop_share_cache in {False, True}`:
   - (a) Logically live key-value and short-convolution state (cross-checked against analytical `M(P, L)`),
   - (b) Physically allocated GPU memory,
   - (c) Scheduler reserved admission capacity / reported maximum concurrency (auditing the reported vLLM short-convolution over-reservation issue),
   - (d) Actual sustainable concurrent sessions meeting interactive latency service-level objectives (SLOs).
   - If an allocator fix yields most of the concurrency gain, take it as the new repaired baseline before judging any compression method.
3. **1-hour `D` profitability veto test:** Measure `T_1pass` and `T_3pass_verify(k)` on realistic coding/reasoning prompts against tuned bundled 3-layer `DSpark` (`num_speculative_tokens` tuned on realistic text, never random tokens). Compute the optimistic all-drafts-accepted upper bound (`100%` acceptance, zero rejection/rollback overhead, crediting the `+1` bonus token and any valid prelude/core reuse):
   - **Kill rule:** If the optimistic all-accepted upper bound fails to beat tuned `DSpark` by at least `10%` in accepted output tokens per second at the target batch sizes, **VETO AND KILL `D` immediately**.
4. **Flagship Study 2 (`B`) acceptance gate (Stage 2/3):**
   - Must beat repaired `vLLM + continuous batching + CUDA graphs + tuned DSpark + best quality-preserving KV precision + loop_share_cache + LoopKV-style per-cell damage allocation` by **at least `20%` higher SLO-compliant goodput** (95% CI excluding `< 5%` gain) and lower `$/successful task`, while passing **strict quality noninferiority** (95% CI lower bound strictly `> -margin`, not merely a non-significant difference).
   - All reconstruction compute, metadata, and temporary buffers must be counted in latency and memory accounting.
5. **Deferral rules for `A` and `C`:** Keep `A` deferred until whole-request depth selection loses to a verified mixed-depth state policy. Keep `C` deferred unless live hardware counters show large avoidable DRAM weight traffic recoverable under continuous batching.
