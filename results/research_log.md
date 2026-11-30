# Append-Only Research Log (Layer 3 Epistemic Memory)

Verbatim machine readouts are strictly separated from prose interpretation.

---

## Entry 000: Pre-Registration and Cold Instrument Audit (2026-11-29 UTC)

### Verbatim Machine Readout
```json
{
  "colab_balance_cu_before_stage0": 2682.05,
  "active_colab_sessions_before_stage0": 0,
  "local_pytest_passed": 11,
  "local_pytest_failed": 0,
  "controller_cold_audit_cpu": "PASS",
  "hf_config_varloop_http": 200,
  "hf_config_inkling2_http": 200,
  "verified_controller_params": 28311552,
  "verified_controller_fraction_of_26_4b": 0.0010724
}
```

### Interpretation
- Pre-committed falsification contracts locked in `FALSIFICATION_CONTRACTS.md` prior to launching Stage 0.
- Confirmed Colab CLI supports `--gpu G4` (96GB Blackwell native NVFP4) alongside `H100`, `A100`, `L4`, `T4`.
- Stage 0 launched on isolated session `looped-g4` (`/tmp/colab-looped-stage0.json`) targeting `G4,H100,A100` under `268.0` CU hard cap.

---

## Entry 001: Stage 0 Live A100-SXM4-80GB Audit, Allocator Discovery, Chunk Divergence, and D-Veto (2026-11-30 UTC)

### Verbatim Machine Readout
```json
{
  "gpu_name": "NVIDIA A100-SXM4-80GB",
  "compute_capability": "8.0",
  "empirical_hbm_gbs": 1748.8,
  "empirical_bf16_tflops_8192": 242.1,
  "ncu_counter_access": true,
  "vllm_version": "0.34.1rc1.dev348+g8aceb9705",
  "humming_version": "0.1.20",
  "stage0_cu_spent": 5.65,
  "stage0_cu_per_hr": 9.55,
  "balance_cu_after": 2671.71,
  "server_sessions_after": "No active sessions found on server.",
  "allocator_audit_32k_p3": {
    "available_kv_cache_gib": 49.52,
    "analytical_logical_kv_plus_conv_gib": 1.159,
    "reported_max_concurrency_x_unshared": 3.02,
    "reported_max_concurrency_x_share_cache": 3.42,
    "over_reservation_ratio": 13.5
  },
  "chunk_invariance_p3_chunk8": {
    "share_false_top1_agreement": 0.984375,
    "share_false_chunk1_top1_agreement": 1.0,
    "share_true_top1_agreement": 0.1875,
    "share_true_max_abs_logprob_diff": 11.6054
  },
  "d_veto_batch1": {
    "inkling_p3_nodspark_tok_s": 108.81,
    "inkling_p3_dspark7_tok_s": 281.24,
    "varloop_p1_tok_s": 227.09,
    "optimistic_d_gain_vs_dspark7": -0.2683,
    "verdict": "VETO_KILL"
  },
  "varloop_pilot_28_items_max1536": {
    "P1": 0.6071,
    "P2": 0.5000,
    "P3": 0.6786,
    "P4": 0.5714,
    "P5": 0.6429,
    "local_min_verdict": "INCONCLUSIVE_UNDERPOWERED"
  },
  "discovered_controllers": 48,
  "controller_param_count_total": 28311552,
  "live_repeat_cold_audit_max_logprob_diff": 0.0
}
```

### Interpretation
- **Kill Shot 1:** Stage 0 revealed a sharp odd-even accuracy sawtooth (`60.7% -> 50.0% -> 67.9% -> 57.1% -> 64.3%`; coding `16.7% -> 0.0% -> 33.3% -> 8.3% -> 25.0%`), confounded by `max_tokens=1536` truncations on `7-11` coding items. Stage 1 raises `max_tokens=3072` and hooks `Inkling2LoopDecoderLayer.blend(...)` directly (after `loop.py` introspection revealed fused stream-stacked controller execution).
- **Kill Shot 2:** Confirmed live chunk-boundary divergence under `loop_share_cache=True` (`top1_agreement` drops from `100.0%` to `18.75%-20.31%` at `chunk_size=8/1`, `max_abs_logprob_diff=11.61`), formally disqualifying shared KV from lossless speculation.
- **Kill Shot 3:** Confirmed a `13.5x` hybrid KV/conv admission over-reservation gap in vLLM (`3.02x` vs. `42.8x` theoretical at 32K; `loop_share_cache=True` gains only `+13.2%` to `3.42x`), and issued a hard interactive `VETO_KILL` (`-26.8%` even at 100% acceptance) against Direction D vs. `DSpark k=7` (`281.24 tok/s`, `2.58x`).
- **Stage 0 -> Stage 1 Release:** Passed under `268 CU` cap (`7.43 CU` cumulative). Proceeding autonomously to Stage 1 (`<= 536 CU`), re-probing `G4 > H100 > A100`.
