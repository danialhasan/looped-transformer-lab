# Living Methodology (Layer 2 Epistemic Memory)

Updated empirically as each stage completes on real silicon.

## Verified Pre-Run Invariants
1. **Rank-64 controller is a gate bottleneck, NOT a payload bottleneck:** `z = W_down([RMS(x), RMS(m)])` in `R^64` computes elementwise `forget = tanh(W_f z)` and `gain = tanh(W_g z)`, while the full `2304`-dim message `m` enters `y = (1 - forget) * x + gain * m` directly.
2. **Depth-consistent coda cache discipline:** Never evaluate pass-`p` hidden states through pass-`5` coda KV/conv caches. Every depth sweep runs with fresh depth-consistent coda histories.
3. **Analytical target-KV memory ceiling:** `M(P, L) = 2048 * b * ((2 + 2P) * L + (10 + 10P) * min(L, 1024))`. Collapsing 3 looped core KV caches into 1 reduces target-attention KV by at most `2.0x` (prelude/coda remain separate).
4. **Realistic text for DSpark benchmarks:** Random-token prompts artificially crush `DSpark` acceptance; always benchmark serving baselines and `D`-veto bounds on realistic code/engineering text.
5. **Cold Instrument Audits catch oracle bugs before GPU spend:** Local CPU audits caught 3 manual arithmetic errors in reasoning answers and 2 edge-case counts in coding fixtures before burning 0.01 CU.

## Dead-End Anti-Patterns (Never Repeat)
- Never use bare blocking `colab exec --timeout 1800` for >10 minute GPU runs (Jupyter websockets drop silently); always use chunked exec or detached `nohup` polling (`DetachedColabSession`) reading both live `nvidia-smi` GPU utilization and log byte growth.
- Never install `--torch-backend=auto` on Colab Blackwell `G4` (driver 580.82 / CUDA 13.0): it pulls `torch+cu132`, triggering `cudaErrorUnsupportedPtxVersion`; always pin `torch==2.14.0+cu130` and pass `language_model_only=True` for multimodal VLMs (`Inkling-2-Mini`, `Qwen3.5-35B-A3B-FP8`) when running text-only evaluations.
- Never compare first-run Triton JIT warmup latencies against warm steady-state batches: always run multi-shape warmup passes (`B=1, 8, 32`) before timing throughput.
- Never implement an approximate re-computation of a production fused kernel inside a causal hook: call vLLM's live `pair_rms_norm` and `blend_rms_norm` directly so the `identity` cold audit passes at `0.0` tensor error.
- Never treat differences between `TML-d24-varloop-research` and `Inkling-2-Mini` as a controlled post-training ablation (their training differs beyond pass count).
- Never accept positive curvature `(A3 + A5)/2 - A4 > 0` alone as proof of a Pass-4 local minimum; require BOTH arms `A3 - A4 > delta` AND `A5 - A4 > delta`.

## Live Silicon Discoveries Locked Into Methodology
- **`Inkling2` native FP8 KV is SM120-gated:** Verified in `vllm/models/inkling2/nvidia/attention.py` (`current_platform.is_device_capability_family(120)` unlocks `float16`, `fp8`, `fp8_e4m3`).
- **`InklingConvState` page-table bloat formula:** `48` unshared short-conv layers register as `6` sliding-window groups with `block_size=4` and power-of-2 padded `head_size=2048` (`+45.5%` over raw `1408`). Unified against `block_size=16` attention groups, each 16-token step reserves `6*4 + 5 + 1 = 30` blocks (`80%` `conv_state`), collapsing 32K admission concurrency to `2.08x` on `64.08 GiB` Blackwell `G4`.
- **Truncation masquerades as depth oscillation:** `max_tokens=1536` clipped Inkling's `<think>` reasoning traces disproportionately on `P=2` and `P=4`; raising `max_tokens=3072` revealed smooth monotonic coding gains (`16.7% -> 58.3%`) alongside shorter outputs (`1,437 -> 1,048` tokens).
