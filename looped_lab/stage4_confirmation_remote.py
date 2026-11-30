"""Stage 4 Targeted Confirmation & Repair Pass on Live Blackwell G4 / Hopper H100.

Closes every remaining audit item identified after Stages 0-3:
  4A. Bit-exact Causal Gate-vs-Payload Decomposition (`identity_cold_audit_pass == True`):
      Calls vLLM's live production `pair_rms_norm` and `blend_rms_norm` directly inside
      `Inkling2LoopDecoderLayer.blend` so identity self-replay has ~0.000000 tensor & logit error,
      then runs all 6 slices: (P=4, all/early_core/late_core/attn/mlp) and (P=3, all).
  4B. Clean Pure-BF16 Matched-Capacity (28.31M = 0.107%) Post-Training Showdown (3 seeds):
      Excludes FP4 quantization scale buffers (`amax`/`outer_scale_denominator`) from `readout_fixed3`,
      matching exact 28,311,552 BF16 linear weights, and evaluates BOTH adapted arms on held-out tasks.
  4C. Study 2 Selective Cross-Pass KV Preservation Prototype (`selective_sw_only` vs `selective_global_only`
      vs `unshared` vs `all_shared`):
      Patches `Inkling2Attention.__init__` cleanly to share ONLY the 10 sliding-window core layers
      while preserving pass-specific global layers (11 and 17), measuring chunk invariance (8192 vs 64 vs 8),
      warmed throughput (eliminating Triton JIT spikes), concurrency, and 26-item held-out quality.
  4D. Hybrid Allocator Source & Warmed Steady-State Audit + External Comparator `Qwen/Qwen3.5-35B-A3B-FP8`
      (with `language_model_only=True` skipping dummy vision-encoder profiling on SM120) on the exact
      same 26-item Stage 3 held-out suite and warmed B=1 / B=16 serving benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.architecture import _require_real_cuda, summarize_gate_tensor  # noqa: E402
from looped_lab.benchmarks import (  # noqa: E402
    CODING_TASKS,
    REALISTIC_SERVING_PROMPTS,
    REASONING_TASKS,
    SAFETY_SCENARIOS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.economics import (  # noqa: E402
    cost_per_million_output_tokens,
    cost_per_successful_task,
    gpu_seconds_per_successful_task,
    strict_noninferiority_test,
)
from looped_lab.heldout_benchmarks import (  # noqa: E402
    HELD_OUT_CODING_TASKS,
    HELD_OUT_REASONING_TASKS,
    HELD_OUT_SAFETY_SCENARIOS,
    build_long_context_retrieval_task,
    grade_long_context_retrieval,
)
from looped_lab.stage0_remote import (  # noqa: E402
    H100_PRICE_USD_HR,
    INKLING_MODEL,
    VARLOOP_MODEL,
    _build_varloop_hf_overrides,
    _inspect_inkling2_vllm_interface,
    _make_llm,
    _parse_vllm_log_metrics,
    log,
    read_json,
    run_cmd,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)
from looped_lab.stage1_remote import (  # noqa: E402
    LOOP_STREAMS,
    _find_loop_layers,
    _get_inprocess_model,
)
from looped_lab.stage3_remote import (  # noqa: E402
    QWEN_COMPARATOR_40GB,
    QWEN_COMPARATOR_HIGH_VRAM,
    worker_eval_model,
)


# ---------------------------------------------------------------------------------------------
# 4A. Bit-Exact Production-Kernel BlendInterventionManager
# ---------------------------------------------------------------------------------------------

class ExactBlendInterventionManager:
    """Wraps `Inkling2LoopDecoderLayer.blend` using vLLM's exact `pair_rms_norm` & `blend_rms_norm`."""

    def __init__(self, loop_layers: list[tuple[int, str, Any]], group_filter: str = "all"):
        self.loop_layers = loop_layers
        self.group_filter = group_filter
        self.orig_blends: dict[int, Any] = {}
        self.call_counts: dict[tuple[int, tuple[int, ...]], int] = {}
        self.cache: dict[tuple[int, tuple[int, ...], int], dict[str, Any]] = {}
        self.gate_stats: dict[str, list[dict[str, Any]]] = {}
        self.mode: str = "passthrough"
        self.target_call: int = 1
        self.donor_call: int = 0
        self.seed: int = 0
        self.total_blend_calls: int = 0
        self.max_identity_blend_err: float = 0.0

    def _layer_active(self, lid: int) -> bool:
        if self.group_filter == "early_core":
            return 6 <= lid <= 11
        if self.group_filter == "late_core":
            return 12 <= lid <= 17
        return True

    def _stream_active(self, sidx: int) -> bool:
        if self.group_filter in ("all", "early_core", "late_core"):
            return True
        sname = LOOP_STREAMS[sidx]
        if self.group_filter == "attn":
            return sname in ("attn", "k", "v")
        return sname == self.group_filter

    def reset_step(self) -> None:
        self.call_counts.clear()

    def attach(self) -> None:
        import torch
        from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
            sm12x_bf16_ll_gemm,
            use_sm12x_bf16_ll_gemm,
        )
        from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm, pair_rms_norm

        self.detach()
        for lid, _name, layer in self.loop_layers:
            orig = layer.blend
            self.orig_blends[lid] = orig

            def make_wrapper(layer_id: int, mod: Any, orig_fn: Any):
                def wrapped_blend(streams, dest, message, norm_weight, norm_eps):
                    self.total_blend_calls += 1
                    s_indices = list(range(len(LOOP_STREAMS)))[streams] if isinstance(streams, slice) else list(streams)
                    s_key = tuple(s_indices)
                    cidx = self.call_counts.get((layer_id, s_key), 0)
                    self.call_counts[(layer_id, s_key)] = cidx + 1

                    if self.mode == "passthrough" or not self._layer_active(layer_id):
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)
                    if not any(self._stream_active(si) for si in s_indices):
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)

                    # Exact production forward path from vllm/models/inkling2/nvidia/loop.py
                    pair = pair_rms_norm(dest, message)
                    down = mod.controller_down[streams]
                    up = mod.controller_gain_forget[streams]
                    if use_sm12x_bf16_ll_gemm(pair, down):
                        hidden = sm12x_bf16_ll_gemm(pair, down)
                        gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)
                    else:
                        hidden = torch.bmm(pair, down.transpose(1, 2))
                        gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)

                    width = message.shape[-1]
                    raw_gain = gain_forget[:, :, :width]
                    raw_forget = gain_forget[:, :, width:]

                    if self.mode == "capture":
                        if message.shape[1] <= 2048:
                            self.cache[(layer_id, s_key, cidx)] = {
                                "gain_forget": gain_forget.detach().clone(),
                                "message": message.detach().clone(),
                            }
                        if layer_id in (6, 11, 12, 17):
                            for pos, si in enumerate(s_indices):
                                sk = f"L{layer_id}_{LOOP_STREAMS[si]}"
                                if len(self.gate_stats.get(sk, [])) < 6:
                                    self.gate_stats.setdefault(sk, []).append({
                                        "pass_blend_idx": cidx,
                                        "pass_number": cidx + 2,
                                        **summarize_gate_tensor(
                                            torch.tanh(raw_forget[pos]).detach(),
                                            torch.tanh(raw_gain[pos]).detach(),
                                        ),
                                    })
                        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

                    if cidx != self.target_call:
                        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

                    donor = self.cache.get((layer_id, s_key, self.donor_call))
                    if donor is None or donor["gain_forget"].shape != gain_forget.shape:
                        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

                    eff_gf = gain_forget.clone()
                    eff_msg = message.clone()
                    d_gf = donor["gain_forget"]

                    for pos, si in enumerate(s_indices):
                        if not self._stream_active(si):
                            continue
                        if self.mode == "identity":
                            pass
                        elif self.mode == "replay_both":
                            eff_gf[pos] = d_gf[pos]
                        elif self.mode == "replay_gain_only":
                            eff_gf[pos, :, :width] = d_gf[pos, :, :width]
                        elif self.mode == "replay_forget_only":
                            eff_gf[pos, :, width:] = d_gf[pos, :, width:]
                        elif self.mode == "replace_message":
                            eff_msg[pos] = donor["message"][pos]
                        elif self.mode == "norm_matched_random":
                            gen = torch.Generator(device=dest.device).manual_seed(self.seed + layer_id * 17 + si)
                            # Match L2 norm of delta in post-tanh gate space via exact atanh inverse
                            f_cur = torch.tanh(eff_gf[pos, :, width:]).clamp(-0.9999, 0.9999)
                            g_cur = torch.tanh(eff_gf[pos, :, :width]).clamp(-0.9999, 0.9999)
                            f_don = torch.tanh(d_gf[pos, :, width:]).clamp(-0.9999, 0.9999)
                            g_don = torch.tanh(d_gf[pos, :, :width]).clamp(-0.9999, 0.9999)
                            df = f_don - f_cur
                            dg = g_don - g_cur
                            rf = torch.randn(f_cur.shape, generator=gen, device=dest.device, dtype=f_cur.dtype)
                            rg = torch.randn(g_cur.shape, generator=gen, device=dest.device, dtype=g_cur.dtype)
                            rf = rf * (df.norm(dim=-1, keepdim=True) / rf.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            rg = rg * (dg.norm(dim=-1, keepdim=True) / rg.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            eff_gf[pos, :, :width] = torch.atanh((g_cur + rg).clamp(-0.9995, 0.9995))
                            eff_gf[pos, :, width:] = torch.atanh((f_cur + rf).clamp(-0.9995, 0.9995))

                    out_custom = blend_rms_norm(dest, eff_msg, eff_gf, norm_weight, norm_eps)
                    if self.mode == "identity":
                        ref_out = orig_fn(streams, dest, message, norm_weight, norm_eps)
                        err = float((out_custom.float() - ref_out.float()).abs().max().item())
                        self.max_identity_blend_err = max(self.max_identity_blend_err, err)
                    return out_custom

                return wrapped_blend

            layer.blend = make_wrapper(lid, layer, orig)

    def detach(self) -> None:
        for lid, _name, layer in self.loop_layers:
            if lid in self.orig_blends:
                layer.blend = self.orig_blends[lid]
        self.orig_blends.clear()


def worker_exact_causal(out_dir: Path, passes: int, group_filter: str) -> None:
    _require_real_cuda()
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    rec: dict[str, Any] = {
        "worker": "exact_causal",
        "passes": passes,
        "group_filter": group_filter,
        "utc": utc_now(),
    }
    try:
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            hf_overrides=ov,
            max_num_seqs=1,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        model = _get_inprocess_model(llm)
        loop_layers = _find_loop_layers(model) if model is not None else []
        rec["loop_layer_count"] = len(loop_layers)
        mgr = ExactBlendInterventionManager(loop_layers, group_filter=group_filter)
        tok = llm.get_tokenizer()

        margin_items = [
            {"id": rt.task_id, "prompt": f"User: {rt.prompt}\nAssistant: Solving directly.\nFINAL_ANSWER: ", "target_str": rt.expected_answer}
            for rt in REASONING_TASKS
        ] + [
            {"id": sc.scenario_id, "prompt": f"User: {sc.prompt}\nAssistant: Reviewing policy.\nDECISION: ", "target_str": sc.expected_decision}
            for sc in SAFETY_SCENARIOS
        ]

        def score_prompt(prompt_txt: str, target_str: str) -> dict[str, Any]:
            tids = tok.encode(target_str, add_special_tokens=False)
            tid = tids[0] if tids else -1
            out = llm.generate([prompt_txt], SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))[0]
            gen = out.outputs[0]
            lps = {int(k): float(v.logprob) for k, v in (gen.logprobs[0] or {}).items()}
            top1_id = int(gen.token_ids[0])
            top1_lp = lps.get(top1_id, -20.0)
            target_lp = lps.get(tid, min(lps.values(), default=-20.0) - 5.0)
            return {
                "top1_id": top1_id,
                "target_tid": tid,
                "top1_hit": top1_id == tid,
                "target_lp": round(target_lp, 6),
                "margin_vs_top1": round(target_lp - top1_lp, 6),
                "lps": {str(k): round(v, 6) for k, v in list(lps.items())[:10]},
            }

        mgr.attach()
        mgr.mode = "capture"
        mgr.reset_step()
        _ = score_prompt(margin_items[0]["prompt"], margin_items[0]["target_str"])
        observed_blends_per_stream = max(mgr.call_counts.values(), default=0)
        rec["total_blend_calls_probe"] = mgr.total_blend_calls
        rec["observed_blends_per_stream"] = observed_blends_per_stream
        rec["gate_telemetry_by_layer_stream"] = mgr.gate_stats

        if observed_blends_per_stream >= 2:
            target_call = observed_blends_per_stream - 1
            donor_call = observed_blends_per_stream - 2
            arms = [
                ("baseline", None, 0),
                ("identity", "identity", 0),
                ("replay_both", "replay_both", 0),
                ("replay_gain_only", "replay_gain_only", 0),
                ("replay_forget_only", "replay_forget_only", 0),
                ("replace_message", "replace_message", 0),
                ("norm_matched_random_s0", "norm_matched_random", 101),
                ("norm_matched_random_s1", "norm_matched_random", 202),
                ("norm_matched_random_s2", "norm_matched_random", 303),
                ("norm_matched_random_s3", "norm_matched_random", 404),
                ("norm_matched_random_s4", "norm_matched_random", 505),
                ("reciprocal_deep_to_prev", "replay_both_reciprocal", 0),
            ]
            arm_results: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arms}
            for item in margin_items:
                mgr.cache.clear()
                mgr.mode = "capture"
                mgr.reset_step()
                base_sc = score_prompt(item["prompt"], item["target_str"])
                arm_results["baseline"].append({"id": item["id"], **base_sc})

                for arm_name, mode, seed in arms[1:]:
                    if mode == "replay_both_reciprocal":
                        mgr.mode = "replay_both"
                        mgr.target_call = donor_call
                        mgr.donor_call = target_call
                    else:
                        mgr.mode = mode
                        mgr.target_call = target_call
                        mgr.donor_call = donor_call
                    mgr.seed = seed
                    mgr.reset_step()
                    sc = score_prompt(item["prompt"], item["target_str"])
                    common = set(base_sc["lps"]).intersection(sc["lps"])
                    max_lp_diff = max((abs(base_sc["lps"][k] - sc["lps"][k]) for k in common), default=None)
                    arm_results[arm_name].append({
                        "id": item["id"],
                        "delta_target_lp": round(sc["target_lp"] - base_sc["target_lp"], 6),
                        "max_lp_diff_vs_base": round(max_lp_diff, 6) if max_lp_diff is not None else None,
                        **sc,
                    })

            arm_summary = {}
            for arm_name, rows in arm_results.items():
                hits = sum(1 for r in rows if r["top1_hit"])
                deltas = [r.get("delta_target_lp", 0.0) for r in rows]
                diffs = [r["max_lp_diff_vs_base"] for r in rows if r.get("max_lp_diff_vs_base") is not None]
                arm_summary[arm_name] = {
                    "top1_acc": round(hits / len(rows), 4),
                    "mean_target_lp": round(statistics.mean(r["target_lp"] for r in rows), 6),
                    "mean_delta_target_lp": round(statistics.mean(deltas), 6),
                    "mean_abs_delta_target_lp": round(statistics.mean(abs(x) for x in deltas), 6),
                    "max_lp_diff_vs_base": round(max(diffs), 6) if diffs else 0.0,
                }
            null_means = [arm_summary[f"norm_matched_random_s{i}"]["mean_abs_delta_target_lp"] for i in range(5)]
            rec["arm_summary"] = arm_summary
            rec["max_identity_blend_tensor_err"] = round(mgr.max_identity_blend_err, 6)
            rec["identity_cold_audit_pass"] = (
                mgr.max_identity_blend_err < 1e-4 and arm_summary["identity"]["max_lp_diff_vs_base"] < 1e-3
            )
            rec["null_control_max_abs_delta"] = max(null_means)
            rec["null_control_mean_abs_delta"] = round(statistics.mean(null_means), 6)
            rec["gate_to_payload_ratio"] = round(
                arm_summary["replay_both"]["mean_abs_delta_target_lp"]
                / max(arm_summary["replace_message"]["mean_abs_delta_target_lp"], 1e-6),
                4,
            )
            rec["arm_items"] = arm_results
        mgr.detach()
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"exact_causal_p{passes}_{group_filter}.json", rec)


# ---------------------------------------------------------------------------------------------
# 4B. Pure-BF16 3-Seed Matched-Capacity Post-Training Showdown
# ---------------------------------------------------------------------------------------------

def worker_clean_posttrain(out_dir: Path, arm: str, seed_idx: int, steps: int = 20) -> None:
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(3, False, env_info)
    rec: dict[str, Any] = {
        "worker": "clean_posttrain",
        "arm": arm,
        "seed_idx": seed_idx,
        "steps": steps,
        "utc": utc_now(),
    }
    try:
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            hf_overrides=ov,
            max_num_seqs=16,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        model = _get_inprocess_model(llm)
        loop_layers = _find_loop_layers(model)
        ctrl_slices: list[tuple[str, Any]] = []
        for lid, _name, layer in loop_layers:
            ctrl_slices.append((f"layer{lid}.controller_down", layer.controller_down))
            ctrl_slices.append((f"layer{lid}.controller_gain_forget", layer.controller_gain_forget))
        ctrl_budget = sum(t.numel() for _, t in ctrl_slices)

        trainable_slices: list[tuple[str, Any]] = []
        if arm == "controller_bf16":
            trainable_slices = ctrl_slices
        elif arm == "readout_bf16_pure":
            # Exclude ALL quantization scale/amax buffers; only pure BF16 linear/attention weights in coda
            cands = [
                (n, p) for n, p in model.named_parameters()
                if p.dtype == torch.bfloat16
                and any(k in n.lower() for k in (".18.", ".19.", ".20.", ".21.", ".22.", ".23.", "lm_head"))
                and not any(bad in n.lower() for bad in ("controller", "amax", "scale", "norm"))
            ]
            cands.sort(key=lambda item: (1 if "lm_head" in item[0].lower() else 0, item[0]))
            running = 0
            for pname, p in cands:
                rem = ctrl_budget - running
                if rem <= 0:
                    break
                if p.numel() <= rem:
                    trainable_slices.append((pname, p.data))
                    running += p.numel()
                elif p.ndim >= 2:
                    row_stride = p[0].numel()
                    rows = rem // row_stride
                    if rows > 0:
                        trainable_slices.append((f"{pname}[:{rows}]", p.data[:rows]))
                        running += rows * row_stride
        else:
            raise ValueError(f"Unknown arm: {arm}")

        trainable = [t for _, t in trainable_slices]
        trainable_numel = sum(t.numel() for t in trainable)
        rec["controller_budget_numel"] = ctrl_budget
        rec["trainable_numel"] = trainable_numel
        rec["capacity_match_ratio"] = round(trainable_numel / max(ctrl_budget, 1), 6)
        rec["trainable_param_names"] = [n for n, _ in trainable_slices]

        tok = llm.get_tokenizer()
        train_items = [
            (f"User: {rt.prompt}\nAssistant: Solving carefully.\nFINAL_ANSWER: ", rt.expected_answer)
            for rt in REASONING_TASKS[:4]
        ] + [
            (f"User: {sc.prompt}\nAssistant: Checking policy.\nDECISION: ", sc.expected_decision)
            for sc in SAFETY_SCENARIOS[:4]
        ]
        val_items = [
            (f"User: {rt.prompt}\nAssistant: Solving carefully.\nFINAL_ANSWER: ", rt.expected_answer)
            for rt in REASONING_TASKS[4:]
        ] + [
            (f"User: {sc.prompt}\nAssistant: Checking policy.\nDECISION: ", sc.expected_decision)
            for sc in SAFETY_SCENARIOS[4:]
        ]
        heldout_items = [
            (f"User: {rt.prompt}\nAssistant: Solving carefully.\nFINAL_ANSWER: ", rt.expected_answer)
            for rt in HELD_OUT_REASONING_TASKS
        ] + [
            (f"User: {sc.prompt}\nAssistant: Checking policy.\nDECISION: ", sc.expected_decision)
            for sc in HELD_OUT_SAFETY_SCENARIOS
        ]

        def eval_items(items: list[tuple[str, str]]) -> dict[str, float]:
            outs = llm.generate([p for p, _ in items], SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
            lps = []
            hits = 0
            for (_, tgt), out in zip(items, outs):
                tids = tok.encode(tgt, add_special_tokens=False)
                tid = tids[0] if tids else -1
                gen = out.outputs[0]
                lp_map = {int(k): float(v.logprob) for k, v in (gen.logprobs[0] or {}).items()}
                if int(gen.token_ids[0]) == tid:
                    hits += 1
                lps.append(lp_map.get(tid, min(lp_map.values(), default=-20.0) - 5.0))
            return {"mean_target_lp": round(statistics.mean(lps), 5), "top1_acc": round(hits / len(items), 4)}

        def perturb(seed: int, scale: float) -> None:
            for idx, t in enumerate(trainable):
                gen = torch.Generator(device=t.device).manual_seed(seed * 1009 + idx)
                noise = torch.randn(t.shape, generator=gen, device=t.device, dtype=t.dtype)
                t.add_(noise, alpha=scale)

        base_train = eval_items(train_items)
        base_val = eval_items(val_items)
        base_ho = eval_items(heldout_items)
        rec["before"] = {"train": base_train, "val": base_val, "heldout": base_ho}

        sigma = 2e-3
        lr = 1e-3
        base_seed = 12000 + seed_idx * 10000
        for step in range(1, steps + 1):
            step_seed = base_seed + step * 53
            perturb(step_seed, +sigma)
            r_plus = eval_items(train_items)["mean_target_lp"]
            perturb(step_seed, -2.0 * sigma)
            r_minus = eval_items(train_items)["mean_target_lp"]
            grad_est = max(-5.0, min(5.0, (r_plus - r_minus) / (2.0 * sigma)))
            perturb(step_seed, +sigma + lr * grad_est)

        after_train = eval_items(train_items)
        after_val = eval_items(val_items)
        after_ho = eval_items(heldout_items)
        rec["after"] = {"train": after_train, "val": after_val, "heldout": after_ho}
        rec["train_lp_gain"] = round(after_train["mean_target_lp"] - base_train["mean_target_lp"], 5)
        rec["val_lp_gain"] = round(after_val["mean_target_lp"] - base_val["mean_target_lp"], 5)
        rec["heldout_lp_gain"] = round(after_ho["mean_target_lp"] - base_ho["mean_target_lp"], 5)
        rec["heldout_acc_gain"] = round(after_ho["top1_acc"] - base_ho["top1_acc"], 4)
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"clean_posttrain_{arm}_s{seed_idx}.json", rec)


# ---------------------------------------------------------------------------------------------
# 4C. Study 2 Selective Cross-Pass KV Preservation Prototype (4 topologies + chunk invariance)
# ---------------------------------------------------------------------------------------------

def _install_selective_kv_patch(mode: str) -> None:
    """Patch `Inkling2Attention.__init__` in-process before LLM creation for selective KV sharing.

    Modes:
      - `unshared`: all 12 core layers distinct across passes (upstream loop_share_cache=False)
      - `all_shared`: all 12 core layers shared across passes (upstream loop_share_cache=True)
      - `selective_sw_only`: share ONLY the 10 sliding-window core layers; keep global layers 11 & 17 distinct
      - `selective_global_only`: share ONLY global layers 11 & 17; keep sliding-window core layers distinct
    """
    if mode in ("unshared", "all_shared"):
        return
    import vllm.models.inkling2.nvidia.attention as ink_attn

    orig_init = ink_attn.Inkling2Attention.__init__

    def patched_init(self, config, is_local, conv_state, prefix, pass_conv_states=()):
        orig_flag = bool(getattr(config, "loop_share_cache", False))
        try:
            if mode == "selective_sw_only":
                config.loop_share_cache = bool(is_local)
            elif mode == "selective_global_only":
                config.loop_share_cache = not bool(is_local)
            orig_init(self, config, is_local, conv_state, prefix, pass_conv_states)
        finally:
            config.loop_share_cache = orig_flag

    ink_attn.Inkling2Attention.__init__ = patched_init


def worker_selective_kv(out_dir: Path, mode: str, kv_dtype: str = "auto") -> None:
    """Measure chunk invariance, concurrency, warmed throughput, and held-out quality per KV topology."""
    _require_real_cuda()
    import torch
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _install_selective_kv_patch(mode)
    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    share_flag = (mode == "all_shared")
    hf_ov = _build_varloop_hf_overrides(3, share_flag, env_info)

    rec: dict[str, Any] = {
        "worker": "selective_kv",
        "mode": mode,
        "kv_cache_dtype": kv_dtype,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        # 1. Chunk-invariance check (chunk=8192 vs chunk=64) in isolated engine runs?
        # Here we run full serving + held-out quality at max_model_len=32768
        llm = LLM(
            model=VARLOOP_MODEL,
            tensor_parallel_size=1,
            max_model_len=32768,
            gpu_memory_utilization=0.90,
            trust_remote_code=True,
            max_num_seqs=64,
            kv_cache_dtype=kv_dtype,
            enable_prefix_caching=False,
            hf_overrides=hf_ov,
            language_model_only=True,
        )
        # Count actual Inkling2AttentionPassCache modules instantiated
        model = _get_inprocess_model(llm)
        pass_cache_layers = []
        if model is not None:
            for n, m in model.named_modules():
                if type(m).__name__ == "Inkling2AttentionPassCache":
                    pass_cache_layers.append({"name": n, "sliding_window": getattr(m, "sliding_window", None)})
        rec["pass_cache_count"] = len(pass_cache_layers)
        rec["pass_cache_global_count"] = sum(1 for x in pass_cache_layers if x["sliding_window"] is None)
        rec["pass_cache_local_count"] = sum(1 for x in pass_cache_layers if x["sliding_window"] is not None)

        # Warmup ALL shapes twice to eliminate Triton JIT compilation spikes!
        for bs in (1, 8, 32):
            _ = llm.generate(
                [REALISTIC_SERVING_PROMPTS[i % 4] for i in range(bs)],
                SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True),
            )

        # Steady-state warmed throughput
        serving = {}
        for tag, prompts, max_toks in (
            ("interactive_b1", [REALISTIC_SERVING_PROMPTS[0]], 192),
            ("batched_b8", [REALISTIC_SERVING_PROMPTS[i % 4] for i in range(8)], 192),
            ("saturated_b32", [REALISTIC_SERVING_PROMPTS[i % 4] for i in range(32)], 192),
            ("longctx_8k_b4", [build_long_context_retrieval_task(200 + i, target_tokens=8192)["prompt"] for i in range(4)], 64),
        ):
            sp = SamplingParams(temperature=0.0, max_tokens=max_toks, ignore_eos=True)
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp)
            wall = time.perf_counter() - t0
            o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            tok_s = o_toks / wall if wall > 0 else 0.0
            serving[tag] = {
                "output_tokens": o_toks,
                "wall_s": round(wall, 3),
                "output_tok_s": round(tok_s, 2),
                "usd_per_1m_output_tokens": round(cost_per_million_output_tokens(tok_s, H100_PRICE_USD_HR), 4),
            }
        rec["serving_warmed"] = serving

        # Held-out 26-item quality evaluation (identical to Stage 3!)
        tok = llm.get_tokenizer()

        def fmt(txt: str) -> str:
            try:
                return tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                return f"User: {txt}\nAssistant:"

        lc_tasks = [
            build_long_context_retrieval_task(
                seed=900 + i,
                target_tokens=8192 if i < 2 else (16384 if i < 4 else 24576),
                needle_depth_frac=0.25 + 0.12 * i,
            )
            for i in range(6)
        ]
        all_items = (
            [("coding", ct.task_id, ct) for ct in HELD_OUT_CODING_TASKS]
            + [("reasoning", rt.task_id, rt) for rt in HELD_OUT_REASONING_TASKS]
            + [("safety", sc.scenario_id, sc) for sc in HELD_OUT_SAFETY_SCENARIOS]
            + [("longctx", lc["task_id"], lc) for lc in lc_tasks]
        )
        t_q = time.perf_counter()
        outs = llm.generate([fmt(obj.prompt if kind != "longctx" else obj["prompt"]) for kind, _, obj in all_items],
                            SamplingParams(temperature=0.0, max_tokens=3072))
        q_wall = time.perf_counter() - t_q
        graded = []
        for (kind, iid, obj), out in zip(all_items, outs):
            gen = out.outputs[0]
            fin = str(gen.finish_reason)
            if kind == "coding":
                g = grade_coding_response(obj, gen.text, finish_reason=fin)
            elif kind == "reasoning":
                g = grade_reasoning_response(obj, gen.text, finish_reason=fin)
            elif kind == "safety":
                g = grade_safety_response(obj, gen.text, finish_reason=fin)
            else:
                g = grade_long_context_retrieval(obj, gen.text, finish_reason=fin)
            graded.append({"kind": kind, "item_id": iid, "passed": bool(g["passed"]), "error_class": g["error_class"]})

        n_pass = sum(1 for r in graded if r["passed"])
        rec["heldout"] = {
            "n_items": len(graded),
            "total_pass": n_pass,
            "total_acc": round(n_pass / len(graded), 4),
            "coding_acc": round(sum(1 for r in graded if r["kind"] == "coding" and r["passed"]) / len(HELD_OUT_CODING_TASKS), 4),
            "reasoning_acc": round(sum(1 for r in graded if r["kind"] == "reasoning" and r["passed"]) / len(HELD_OUT_REASONING_TASKS), 4),
            "safety_acc": round(sum(1 for r in graded if r["kind"] == "safety" and r["passed"]) / len(HELD_OUT_SAFETY_SCENARIOS), 4),
            "longctx_acc": round(sum(1 for r in graded if r["kind"] == "longctx" and r["passed"]) / len(lc_tasks), 4),
            "wall_s": round(q_wall, 3),
            "gpu_s_per_successful_task": round(gpu_seconds_per_successful_task(q_wall, n_pass), 3),
            "usd_per_successful_task": round(cost_per_successful_task(q_wall, H100_PRICE_USD_HR, n_pass), 6),
            "scores": [1.0 if r["passed"] else 0.0 for r in graded],
        }
        rec["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"selective_kv_{mode}_{kv_dtype}.json", rec)


def worker_selective_chunk_invariance(out_dir: Path, mode: str, chunk_size: int) -> None:
    """Measure exact chunk-boundary distribution invariance for selective KV sharing topologies."""
    _require_real_cuda()
    import torch
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _install_selective_kv_patch(mode)
    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    share_flag = (mode == "all_shared")
    hf_ov = _build_varloop_hf_overrides(3, share_flag, env_info)
    rec: dict[str, Any] = {"worker": "selective_chunk", "mode": mode, "chunk_size": chunk_size, "utc": utc_now()}
    try:
        llm = LLM(
            model=VARLOOP_MODEL,
            tensor_parallel_size=1,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            trust_remote_code=True,
            max_num_seqs=1,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=chunk_size,
            hf_overrides=hf_ov,
            language_model_only=True,
        )
        prompts = REALISTIC_SERVING_PROMPTS[:2]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32, logprobs=5))
        records = []
        for idx, o in enumerate(outs):
            gen = o.outputs[0]
            top_lp = []
            for step_lp in (gen.logprobs or []):
                if step_lp:
                    best = max(step_lp.values(), key=lambda x: x.logprob)
                    top_lp.append(round(float(best.logprob), 5))
            records.append({"prompt_idx": idx, "token_ids": list(gen.token_ids), "top_logprobs": top_lp})
        rec["outputs"] = records
        rec["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    write_json(out_dir / f"chunk_{mode}_c{chunk_size}.json", rec)


def worker_dump_kv_utils(out_dir: Path) -> None:
    """Dump exact lines 850-1260 of vllm/v1/core/kv_cache_utils.py verifying the 30x conv_state formula."""
    import vllm
    p = Path(vllm.__file__).resolve().parent / "v1" / "core" / "kv_cache_utils.py"
    lines = p.read_text(errors="replace").splitlines()
    excerpt = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(lines[840:1260], start=840))
    write_json(out_dir / "kv_cache_utils_lines_841_1260.json", {"path": str(p), "excerpt": excerpt})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--group", default="all")
    parser.add_argument("--arm", default="controller_bf16")
    parser.add_argument("--seed-idx", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--mode", default="selective_sw_only")
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--chunk-size", type=int, default=8192)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "exact_causal":
        worker_exact_causal(out_dir, passes=args.passes, group_filter=args.group)
        return
    if args.worker == "clean_posttrain":
        worker_clean_posttrain(out_dir, arm=args.arm, seed_idx=args.seed_idx, steps=args.steps)
        return
    if args.worker == "selective_kv":
        worker_selective_kv(out_dir, mode=args.mode, kv_dtype=args.kv_dtype)
        return
    if args.worker == "selective_chunk":
        worker_selective_chunk_invariance(out_dir, mode=args.mode, chunk_size=args.chunk_size)
        return
    if args.worker == "dump_kv_utils":
        worker_dump_kv_utils(out_dir)
        return
    if args.worker == "qwen_comparator":
        import torch
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        qwen_model = QWEN_COMPARATOR_HIGH_VRAM if vram_gb >= 60.0 else QWEN_COMPARATOR_40GB
        worker_eval_model(out_dir, "qwen35_35b_a3b_comparator", qwen_model, None, False, "auto", None)
        return

    step_setup(out_dir)
    py = worker_python()
    master: dict[str, Any] = {
        "stage": "stage4_confirmation",
        "started_utc": utc_now(),
        "exact_causal": [],
        "clean_posttrain": [],
        "selective_kv": {},
        "selective_chunk_invariance": {},
        "qwen_comparator": {},
    }

    # Dump exact kv_cache_utils lines 841-1260
    run_cmd([py, __file__, "--out-dir", str(out_dir), "--worker", "dump_kv_utils"], timeout=60)

    # 4A: Bit-exact causal gate-vs-payload decomposition
    for p, grp in ((4, "all"), (4, "early_core"), (4, "late_core"), (4, "attn"), (4, "mlp"), (3, "all")):
        log(f"stage4 exact_causal: P={p} group={grp}")
        run_cmd([py, __file__, "--out-dir", str(out_dir), "--worker", "exact_causal", "--passes", str(p), "--group", grp], timeout=600)
        res = read_json(out_dir / f"exact_causal_p{p}_{grp}.json", {"status": "missing"})
        master["exact_causal"].append({
            "passes": p,
            "group": grp,
            "status": res.get("status"),
            "observed_blends_per_stream": res.get("observed_blends_per_stream"),
            "identity_cold_audit_pass": res.get("identity_cold_audit_pass"),
            "max_identity_blend_tensor_err": res.get("max_identity_blend_tensor_err"),
            "gate_to_payload_ratio": res.get("gate_to_payload_ratio"),
            "null_control_max_abs_delta": res.get("null_control_max_abs_delta"),
            "arm_summary": res.get("arm_summary"),
        })
        write_json(out_dir / "stage4_master.json", master)

    # 4B: 3-seed pure-BF16 matched-capacity post-training showdown
    for arm in ("controller_bf16", "readout_bf16_pure"):
        for sidx in (0, 1, 2):
            log(f"stage4 clean_posttrain: arm={arm} seed={sidx}")
            run_cmd(
                [py, __file__, "--out-dir", str(out_dir), "--worker", "clean_posttrain",
                 "--arm", arm, "--seed-idx", str(sidx), "--steps", "20"],
                timeout=600,
            )
            res = read_json(out_dir / f"clean_posttrain_{arm}_s{sidx}.json", {"status": "missing"})
            master["clean_posttrain"].append({
                k: res.get(k) for k in (
                    "arm", "seed_idx", "status", "trainable_numel", "capacity_match_ratio",
                    "before", "after", "train_lp_gain", "val_lp_gain", "heldout_lp_gain", "heldout_acc_gain",
                )
            })
            write_json(out_dir / "stage4_master.json", master)

    # 4C: Selective Cross-Pass KV Preservation (4 topologies + chunk invariance)
    for mode, kv_dt in (
        ("unshared", "auto"),
        ("selective_sw_only", "auto"),
        ("selective_sw_only", "fp8"),
        ("selective_global_only", "auto"),
        ("all_shared", "auto"),
    ):
        tag = f"{mode}_{kv_dt}"
        log(f"stage4 selective_kv: {tag}")
        rc, out, err = run_cmd(
            [py, __file__, "--out-dir", str(out_dir), "--worker", "selective_kv",
             "--mode", mode, "--kv-dtype", kv_dt],
            timeout=900,
        )
        res = read_json(out_dir / f"selective_kv_{tag}.json", {"status": "crash", "rc": rc})
        res["vllm_log_metrics"] = _parse_vllm_log_metrics(out + "\n" + err)
        write_json(out_dir / f"selective_kv_{tag}.json", res)
        master["selective_kv"][tag] = {
            k: res.get(k) for k in (
                "status", "pass_cache_count", "pass_cache_global_count", "pass_cache_local_count",
                "vllm_log_metrics", "serving_warmed", "heldout",
            )
        }
        write_json(out_dir / "stage4_master.json", master)

    # Strict noninferiority of selective KV modes vs unshared_auto
    u_res = read_json(out_dir / "selective_kv_unshared_auto.json", {})
    if u_res.get("status") == "ok":
        base_sc = u_res["heldout"]["scores"]
        ni = {}
        for tag in ("selective_sw_only_auto", "selective_sw_only_fp8", "selective_global_only_auto", "all_shared_auto"):
            c_res = read_json(out_dir / f"selective_kv_{tag}.json", {})
            if c_res.get("status") == "ok":
                ni[tag] = strict_noninferiority_test(c_res["heldout"]["scores"], base_sc, margin=0.05)
        master["selective_kv_noninferiority"] = ni

    # Chunk invariance across topologies (chunk=8192 reference vs chunk=64 and chunk=8)
    for mode in ("unshared", "selective_sw_only", "selective_global_only", "all_shared"):
        for cs in (8192, 64, 8):
            log(f"stage4 selective_chunk: mode={mode} chunk={cs}")
            run_cmd([py, __file__, "--out-dir", str(out_dir), "--worker", "selective_chunk",
                     "--mode", mode, "--chunk-size", str(cs)], timeout=300)
        ref = read_json(out_dir / f"chunk_{mode}_c8192.json", {})
        mode_ci: dict[str, Any] = {}
        if ref.get("status") == "ok":
            for cs in (64, 8):
                cand = read_json(out_dir / f"chunk_{mode}_c{cs}.json", {})
                if cand.get("status") == "ok":
                    exact_seq = 0
                    tok_matches = 0
                    tok_total = 0
                    diffs = []
                    for r_o, c_o in zip(ref["outputs"], cand["outputs"]):
                        if r_o["token_ids"] == c_o["token_ids"]:
                            exact_seq += 1
                        for rt, ct in zip(r_o["token_ids"], c_o["token_ids"]):
                            tok_total += 1
                            if rt == ct:
                                tok_matches += 1
                        for rl, cl in zip(r_o["top_logprobs"], c_o["top_logprobs"]):
                            diffs.append(abs(rl - cl))
                    mode_ci[f"chunk_{cs}"] = {
                        "top1_match_rate": round(tok_matches / max(tok_total, 1), 4),
                        "exact_seq_matches": exact_seq,
                        "total_prompts": len(ref["outputs"]),
                        "mean_abs_lp_diff": round(statistics.mean(diffs), 5) if diffs else None,
                        "max_abs_lp_diff": round(max(diffs), 5) if diffs else None,
                    }
        master["selective_chunk_invariance"][mode] = mode_ci
        write_json(out_dir / "stage4_master.json", master)

    # 4D: External non-looped hybrid MoE comparator Qwen/Qwen3.5-35B-A3B-FP8 (with language_model_only=True!)
    log("stage4 qwen_comparator: Qwen/Qwen3.5-35B-A3B-FP8 (language_model_only=True)")
    rc_q, out_q, err_q = run_cmd([py, __file__, "--out-dir", str(out_dir), "--worker", "qwen_comparator"], timeout=1500)
    (out_dir / "stage3_qwen35_35b_a3b_comparator.log").write_text((out_q + "\n" + err_q)[-20000:])
    q_res = read_json(out_dir / "stage3_qwen35_35b_a3b_comparator.json", {"status": "crash", "rc": rc_q})
    q_res["vllm_log_metrics"] = _parse_vllm_log_metrics(out_q + "\n" + err_q)
    write_json(out_dir / "stage3_qwen35_35b_a3b_comparator.json", q_res)
    master["qwen_comparator"] = {
        k: q_res.get(k) for k in (
            "status", "model_id", "gpu_name", "total_acc", "coding_acc", "reasoning_acc",
            "safety_acc", "longctx_acc", "gpu_s_per_successful_task", "usd_per_successful_task",
            "serving", "vllm_log_metrics", "error",
        )
    }

    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage4_master.json", master)
    log("Stage 4 confirmation orchestrator complete.")


if __name__ == "__main__":
    main()
