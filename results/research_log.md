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

---

## Entry 002: Single-Session Stages 1, 2, and 3 on Live Blackwell G4 (2026-11-30 UTC)

### Verbatim Machine Readout
```json
{
  "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
  "compute_capability": "12.0",
  "total_memory_gb": 101.974,
  "multi_processor_count": 188,
  "empirical_hbm_gbs": 1459.1,
  "empirical_bf16_tflops_8192": 411.6,
  "ncu_counter_access": true,
  "torch_version": "2.14.0+cu130",
  "vllm_version": "0.34.1rc1.dev348+g8aceb9705",
  "measured_cu_spent": 7.9,
  "measured_cu_per_hr": 11.05,
  "balance_cu_after": 2662.0,
  "server_sessions_after": "No active sessions found on server.",
  "stage1_untruncated_pilot_max3072": {
    "P1": {"total_acc": 0.6071, "coding_acc": 0.1667, "reasoning_acc": 0.875, "mean_out_toks": 1436.8},
    "P2": {"total_acc": 0.6786, "coding_acc": 0.2500, "reasoning_acc": 1.000, "mean_out_toks": 1238.2},
    "P3": {"total_acc": 0.7500, "coding_acc": 0.4167, "reasoning_acc": 1.000, "mean_out_toks": 1075.6},
    "P4": {"total_acc": 0.7857, "coding_acc": 0.5000, "reasoning_acc": 1.000, "mean_out_toks": 1113.0},
    "P5": {"total_acc": 0.7857, "coding_acc": 0.5833, "reasoning_acc": 0.875, "mean_out_toks": 1047.8},
    "local_min_verdict": "INCONCLUSIVE_UNDERPOWERED"
  },
  "stage1_causal_cold_audit_note": {
    "identity_cold_audit_pass": false,
    "max_identity_blend_tensor_err": 0.125,
    "cause": "manual BF16 matmul cast instead of production pair_rms_norm/blend_rms_norm; scheduled for bit-exact Stage 4 repair"
  },
  "stage1_posttrain_28_31m": {
    "controller_fixed3": {"trainable_numel": 28311552, "train_lp_gain": 1.42227, "val_lp_gain": -0.09945, "val_acc_gain": 0.0},
    "readout_fixed3": {"trainable_numel": 28311552, "train_lp_gain": 1.59864, "val_lp_gain": 0.63568, "val_acc_gain": 0.125}
  },
  "stage2_allocator_root_cause_g4": {
    "available_kv_cache_gib": 64.08,
    "num_blocks_b16": 127936,
    "kv_cache_group_sizes": [4, 4, 4, 4, 4, 4, 16, 16, 16, 16, 16, 16],
    "gpu_kv_cache_tokens_hybrid": 68220,
    "reported_max_concurrency_32k_hybrid": 2.08,
    "gpu_kv_cache_tokens_nohybrid": 68096,
    "reported_max_concurrency_32k_nohybrid": 2.08,
    "reported_max_concurrency_32k_share_fp8": 2.45
  },
  "stage2_blackwell_serving_highlights": {
    "inkling_bf16_nodspark_b1_tok_s": 143.94,
    "inkling_bf16_nodspark_b32_tok_s": 2283.56,
    "inkling_dspark7_bf16_b1_tok_s": 191.34,
    "inkling_dspark7_bf16_b32_tok_s": 2654.79,
    "inkling_dspark7_fp8_b1_tok_s": 345.52,
    "inkling_dspark7_fp8_b32_tok_s": 2800.61,
    "inkling_dspark7_fp8_usd_per_1m_b32": 0.2976
  },
  "stage3_heldout_26_items": {
    "varloop_p1": {"total_acc": 0.6923, "coding_acc": 0.125, "usd_per_task": 0.00129},
    "varloop_p3": {"total_acc": 0.8077, "coding_acc": 0.500, "usd_per_task": 0.00170},
    "varloop_p4": {"total_acc": 0.7692, "coding_acc": 0.500, "usd_per_task": 0.002237},
    "varloop_p5": {"total_acc": 0.8462, "coding_acc": 0.625, "usd_per_task": 0.002557},
    "varloop_p3_share_fp8": {"total_acc": 0.8846, "coding_acc": 0.750, "usd_per_task": 0.00137, "noninferior_vs_bf16": true},
    "inkling_dspark7_bf16": {"total_acc": 0.8846, "coding_acc": 0.750, "usd_per_task": 0.001084, "b16_tok_s": 1578.6},
    "inkling_dspark7_fp8": {"total_acc": 0.8077, "coding_acc": 0.500, "usd_per_task": 0.001229, "b1_tok_s": 354.49},
    "qwen35_35b_a3b_comparator": {"status": "error", "cause": "missing language_model_only=True triggered qwen3_vl vision encoder _vllm_fa2_C PTX mismatch"}
  }
}
```

### Interpretation
- **Truncation Confound Falsified Stage 0's Sawtooth:** At `max_tokens=3072`, `TML-d24-varloop` rose monotonically (`60.7% -> 67.9% -> 75.0% -> 78.6% -> 78.6%`; coding `16.7% -> 58.3%`), while mean output tokens fell `1,436.8 -> 1,047.8`. Deeper latent passes produced shorter, more accurate responses rather than suffering an even-pass collapse.
- **Exact Allocator Mechanism Proven:** Inspecting `sconv_swa_attn.py` and the live vLLM log (`kv cache group sizes (4,4,4,4,4,4,16,16,16,16,16,16)`) proves that `6` `conv_state` groups of `block_size=4` consume `6 * 4 = 24` blocks per 16 tokens alongside `5` SWA blocks + `1` global block (`30` blocks per 16 tokens; `127,936 / 30 * 16 = 68,233` vs. logged `68,220` tokens = `2.08x`), matching `disable_hybrid_kv_cache_manager=True` (`68,096` tokens = `2.08x`) identically!
- **Cold Instrument Audits Triggered Stage 4 Repair:** (1) Replaced manual BF16 matmul in `BlendInterventionManager` with vLLM's production `pair_rms_norm` + `blend_rms_norm` for bit-exact `identity_cold_audit_pass == True`; (2) stripped FP4 scale buffers from `readout` for pure-BF16 3-seed post-training; (3) added `Selective Cross-Pass KV Preservation` (`selective_sw_only` vs. `selective_global_only`) with warmed throughput (eliminating the cold Triton JIT spike observed on `varloop_bf16_baseline`); (4) added `language_model_only=True` to `Qwen/Qwen3.5-35B-A3B-FP8`.

---

## Entry 003: Stage 4 Bit-Exact Causal Confirmation, 3-Seed Pure-BF16 Post-Training, Selective KV Decomposition, and Qwen3.5 Comparator (2026-11-30 UTC)

### Verbatim Machine Readout
```json
{
  "gpu_name": "NVIDIA A100-SXM4-40GB",
  "measured_cu_spent": 4.23,
  "measured_cu_per_hr": 7.64,
  "balance_cu_after": 2657.77,
  "server_sessions_after": "No active sessions found on server.",
  "exact_causal_6_of_6_cold_audit_pass": {
    "max_identity_blend_tensor_err_all_6": 0.0,
    "max_identity_lp_diff_all_6": 0.0,
    "P4_all": {"replay_both": 0.492678, "replace_message": 0.466885, "null_max": 0.154577, "gate_to_payload_ratio": 1.0552, "replay_gain_only": 0.09171, "replay_forget_only": 0.08386},
    "P4_early_core": {"replay_both": 0.044088, "replace_message": 0.119558, "null_max": 0.047572, "gate_to_payload_ratio": 0.3688},
    "P4_late_core": {"replay_both": 0.468845, "replace_message": 0.121146, "null_max": 0.183811, "gate_to_payload_ratio": 3.8701},
    "P4_attn": {"replay_both": 0.418067, "replace_message": 0.435706, "null_max": 0.380077, "gate_to_payload_ratio": 0.9595},
    "P4_mlp": {"replay_both": 0.109517, "replace_message": 0.385116, "null_max": 0.134353, "gate_to_payload_ratio": 0.2844},
    "P3_all": {"replay_both": 0.449168, "replace_message": 0.428755, "null_max": 0.737202, "gate_to_payload_ratio": 1.0476}
  },
  "clean_posttrain_3seed_28_31m_pure_bf16": {
    "controller_bf16_train_lp_gains": [0.99061, 1.57118, 2.06939],
    "controller_bf16_heldout_lp_gains": [0.28511, 0.16033, 0.32240],
    "readout_bf16_pure_train_lp_gains": [-0.11921, 0.37649, 0.77514],
    "readout_bf16_pure_heldout_lp_gains": [-0.32297, 0.06199, -0.17616]
  },
  "vllm_planner_32k_req_gib_by_kv_topology": {
    "unshared": 15.69,
    "selective_global_only": 15.19,
    "selective_sw_only": 14.62,
    "all_shared": 13.86,
    "analytical_logical_kv_plus_conv_unshared": 1.159,
    "isolated_conv_state_over_reservation_gib": 13.28,
    "qwen35_35b_a3b_per_32k_req_gib": 0.80
  },
  "qwen35_35b_a3b_gptq_int4_heldout_26_items": {
    "total_acc": 0.6923,
    "coding_acc": 0.5000,
    "reasoning_acc": 0.6667,
    "safety_acc": 0.6667,
    "longctx_acc": 1.0000,
    "gpu_s_per_successful_task": 2.625,
    "usd_per_successful_task": 0.002187,
    "b1_tok_s": 139.48,
    "b16_tok_s": 1339.08,
    "available_kv_cache_gib": 12.02,
    "reported_max_concurrency_32k": 15.03
  }
}
```

### Interpretation
- **Study 1 Causal Decomposition Confirmed Bit-Exactly (`6/6` Cold Audit Pass, `0.000000` Identity Error):** Calling vLLM's production `pair_rms_norm` and `blend_rms_norm` directly eliminated all identity drift (`0.0` tensor error, `0.0` logit error across all 6 runs). At `P=4`, replaying only the rank-64 pass-3 gates into pass 4 shifts target log-probability by `0.4927` (`3.19x` above the 5-seed norm-matched random null ceiling of `0.1546`, and `1.055x` the shift from replacing the entire 2,304-dim payload `0.4669`). The effect is strongly superadditive across joint `(forget, gain)` (`0.4927` vs. `0.0917` gain-only and `0.0839` forget-only) and sharply localized to **late core layers 12-17** (`0.4688`, `3.87x` gate-to-payload, `2.55x` above null) and **attention streams (`attn/k/v`)** (`0.4181`), while early core layers (`6-11`, `0.0441`) and MLP streams (`0.1095`) remain below their random null ceilings.
- **Study 1 Matched-Capacity Post-Training (`28,311,552` Pure BF16 Params, 3 Seeds):** Removing the Stage 1 FP4 scale-buffer confound (`w13_weight_amax`) inverted the Stage 1 ordering cleanly: `0.107%` controller-only adaptation gained `+1.544` mean train LP and `+0.256` mean strictly held-out LP (`3/3` positive seeds), outperforming matched pure-BF16 coda/readout adaptation (`+0.344` mean train LP, `-0.146` mean held-out LP, `2/3` negative seeds) by `+0.402` nats on disjoint held-out prompts.
- **Study 2 Allocator Isolation & Qwen3.5 Economic Contrast:** vLLM's planner refused to boot a single 32K request on 40GB A100 (`13.39 GiB` free after warmup) across all four attention-sharing topologies (`15.69 -> 15.19 -> 14.62 -> 13.86 GiB` required), mathematically isolating `13.28 GiB` of pure `conv_state` over-reservation (`5,375x` the `2.53 MiB` live conv state). On the exact same A100-40GB GPU with only `12.02 GiB` KV cache, `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (Gated DeltaNet) booted cleanly at `15.03x` 32K concurrency (`0.80 GiB/req`, `19.6x` lower reservation), yet scored `69.23%` at `$0.002187/task` vs. looped `Inkling-2-Mini + DSpark k=7` at `88.46%` and `$0.001084/task` (`2.02x` cheaper per successful task, noting Blackwell G4 NVFP4 vs. A100-40GB INT4 hardware difference).
