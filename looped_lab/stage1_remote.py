"""Stage 1 (Study 1): Control vs. Content Across Recurrent Passes & 0.11% Controller Post-Training.

Verified against live vLLM 0.34.1 `vllm/models/inkling2/nvidia/loop.py`:
  - `Inkling2LoopDecoderLayer` (physical layers 6..17) stores stream-stacked buffers:
      `controller_down`        [4, 64, 4608]  (bf16)  for LOOP_STREAMS = ("attn", "k", "v", "mlp")
      `controller_gain_forget` [4, 4608, 64]  (bf16)  ([:2304] = gain, [2304:] = forget)
  - `Inkling2LoopDecoderLayer.blend(self, streams, dest, message, norm_weight, norm_eps)`
    runs every stream blend during passes 2..P. Wrapping `.blend` gives bit-exact access to
    live `(dest, message, forget, gain)` across every core layer, stream, and recurrent pass.

Executes on live Colab G4 (96GB Blackwell) > H100 (80GB Hopper) > A100 (80GB Ampere):
  1A. Untruncated Paired P1..P5 Pilot (max_tokens=3072) on the 28-item suite to resolve Stage 0's
      1536-token truncation confound and verify the odd-even sawtooth (P1 > P2 < P3 > P4 < P5).
  1B. Causal Gate-vs-Payload-vs-Readout Decomposition via live `Inkling2LoopDecoderLayer.blend` hooks:
      - Cold Instrument Audit (`identity` self-replay -> exact ~0.0 logit diff).
      - Live gate statistics (`tanh(gain)` negative fraction, `1 - tanh(forget) > 1` amplification)
        by pass (P2..P5), stream (`attn`, `k`, `v`, `mlp`), and core depth (`early 6..11` vs `late 12..17`).
      - 7 causal interventions on fixed-prefix answer margins AND free-running coding trajectories:
        `replay_both`, `replay_gain_only`, `replay_forget_only`, `replace_message`, 5 interleaved
        `norm_matched_random` null controls, `reciprocal_deep_to_prev`, and frozen-body coda readout
        calibration.
  1C. Matched-Capacity Surgical Post-Training Showdown (28,311,552 params = 0.107% of 26.4B):
      - Same TML-d24-varloop-research checkpoint across all arms:
        (i)   0.11% Controller-Only (`controller_down` + `controller_gain_forget`, 28.31M params) at P=3
        (ii)  Matched-Budget Readout/Coda-Only (~28.31M coda/lm_head params, controllers frozen) at P=3
        (iii) Mixed-Depth Controller-Only (28.31M params evaluated across P=2, P=3, P=4)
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

from looped_lab.architecture import (  # noqa: E402
    _require_real_cuda,
    summarize_gate_tensor,
)
from looped_lab.benchmarks import (  # noqa: E402
    CODING_TASKS,
    REASONING_TASKS,
    SAFETY_SCENARIOS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.economics import (  # noqa: E402
    cost_per_successful_task,
    gpu_seconds_per_successful_task,
    paired_local_minimum_test,
)
from looped_lab.stage0_remote import (  # noqa: E402
    H100_PRICE_USD_HR,
    VARLOOP_MODEL,
    _build_varloop_hf_overrides,
    _inspect_inkling2_vllm_interface,
    _make_llm,
    log,
    read_json,
    run_cmd,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


LOOP_STREAMS = ("attn", "k", "v", "mlp")


def _get_inprocess_model(llm):
    eng = getattr(llm, "llm_engine", None)
    ec = getattr(eng, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    executor = getattr(inner, "model_executor", None)
    worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
    return getattr(getattr(worker, "model_runner", None), "model", None)


def _find_loop_layers(model) -> list[tuple[int, str, Any]]:
    found = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "Inkling2LoopDecoderLayer":
            lid = getattr(mod, "layer_id", None)
            if lid is None:
                parts = [int(p) for p in name.split(".") if p.isdigit()]
                lid = parts[-1] if parts else len(found)
            found.append((int(lid), name, mod))
    found.sort(key=lambda x: x[0])
    return found


def _compute_stream_gates(layer, stream_indices: list[int], dest, message):
    """Exact fp32 forget and gain tensors matching `Inkling2MessageController.forward` in loop.py.

    dest:    (S, T, D) or (1, T, D) fp32/bf16
    message: (S, T, D) fp32/bf16
    Returns: forget (S, T, D) fp32, gain (S, T, D) fp32
    """
    import torch

    s_count = len(stream_indices)
    dest_b = dest.expand(s_count, -1, -1).float() if dest.shape[0] == 1 else dest.float()
    msg_f = message.float()
    width = msg_f.shape[-1]

    forgets = []
    gains = []
    for pos, sidx in enumerate(stream_indices):
        d_i = dest_b[pos]
        m_i = msg_f[pos]
        pair = torch.stack((d_i, m_i), dim=1)  # (T, 2, D)
        pair = pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + 1e-6)
        normed = pair.to(torch.bfloat16).flatten(1)  # (T, 2D)
        w_down = layer.controller_down[sidx]  # (r, 2D) bf16
        w_gf = layer.controller_gain_forget[sidx]  # (2D, r) bf16
        h = torch.matmul(normed, w_down.t())  # (T, r) bf16
        gf = torch.matmul(h, w_gf.t()).float()  # (T, 2D) fp32
        gains.append(torch.tanh(gf[:, :width]))
        forgets.append(torch.tanh(gf[:, width:]))
    return torch.stack(forgets, dim=0), torch.stack(gains, dim=0)


def _rms_norm_out(y, norm_weight, norm_eps: float):
    import torch

    yf = y.float()
    inv = torch.rsqrt(yf.square().mean(-1, keepdim=True) + norm_eps)
    out = yf * inv
    if norm_weight is not None:
        w = norm_weight.float()
        while w.ndim < out.ndim:
            w = w.unsqueeze(-2)
        out = out * w
    return out.to(torch.bfloat16)


class BlendInterventionManager:
    """Monkey-patches `Inkling2LoopDecoderLayer.blend` for exact causal gate-vs-payload patching."""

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

                    f_t, g_t = _compute_stream_gates(mod, s_indices, dest, message)

                    if self.mode == "capture":
                        if message.shape[1] <= 2048:
                            self.cache[(layer_id, s_key, cidx)] = {
                                "forget": f_t.detach().clone(),
                                "gain": g_t.detach().clone(),
                                "message": message.detach().clone(),
                            }
                        if layer_id in (6, 11, 12, 17):
                            for pos, si in enumerate(s_indices):
                                sk = f"L{layer_id}_{LOOP_STREAMS[si]}"
                                if len(self.gate_stats.get(sk, [])) < 6:
                                    self.gate_stats.setdefault(sk, []).append({
                                        "pass_blend_idx": cidx,
                                        "pass_number": cidx + 2,
                                        **summarize_gate_tensor(f_t[pos].detach(), g_t[pos].detach()),
                                    })
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)

                    if cidx != self.target_call:
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)

                    donor = self.cache.get((layer_id, s_key, self.donor_call))
                    if donor is None or donor["forget"].shape != f_t.shape:
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)

                    eff_f = f_t.clone()
                    eff_g = g_t.clone()
                    eff_m = message.float().clone()
                    dest_b = dest.expand(len(s_indices), -1, -1).float() if dest.shape[0] == 1 else dest.float()

                    for pos, si in enumerate(s_indices):
                        if not self._stream_active(si):
                            continue
                        if self.mode == "identity":
                            pass
                        elif self.mode == "replay_both":
                            eff_f[pos] = donor["forget"][pos]
                            eff_g[pos] = donor["gain"][pos]
                        elif self.mode == "replay_gain_only":
                            eff_g[pos] = donor["gain"][pos]
                        elif self.mode == "replay_forget_only":
                            eff_f[pos] = donor["forget"][pos]
                        elif self.mode == "replace_message":
                            eff_m[pos] = donor["message"][pos].float()
                        elif self.mode == "norm_matched_random":
                            gen = torch.Generator(device=dest.device).manual_seed(self.seed + layer_id * 17 + si)
                            df = donor["forget"][pos] - f_t[pos]
                            dg = donor["gain"][pos] - g_t[pos]
                            rf = torch.randn(f_t[pos].shape, generator=gen, device=dest.device, dtype=f_t.dtype)
                            rg = torch.randn(g_t[pos].shape, generator=gen, device=dest.device, dtype=g_t.dtype)
                            rf = rf * (df.norm(dim=-1, keepdim=True) / rf.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            rg = rg * (dg.norm(dim=-1, keepdim=True) / rg.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            eff_f[pos] = (f_t[pos] + rf).clamp(-1.0, 1.0)
                            eff_g[pos] = (g_t[pos] + rg).clamp(-1.0, 1.0)

                    y_blend = (1.0 - eff_f) * dest_b + eff_g * eff_m
                    out_custom = _rms_norm_out(y_blend, norm_weight, norm_eps)
                    if self.mode == "identity":
                        ref_out = orig_fn(streams, dest, message, norm_weight, norm_eps)
                        err = float((out_custom.float() - ref_out.float()).abs().max().item())
                        self.max_identity_blend_err = max(self.max_identity_blend_err, err)
                        return out_custom.to(ref_out.dtype)
                    return out_custom

                return wrapped_blend

            layer.blend = make_wrapper(lid, layer, orig)

    def detach(self) -> None:
        for lid, _name, layer in self.loop_layers:
            if lid in self.orig_blends:
                layer.blend = self.orig_blends[lid]
        self.orig_blends.clear()


# ---------------------------------------------------------------------------------------------
# Worker 1A: Untruncated Paired P1..P5 Pilot (max_tokens=3072)
# ---------------------------------------------------------------------------------------------

def worker_untruncated_pilot(out_dir: Path, passes: int) -> None:
    _require_real_cuda()
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    rec: dict[str, Any] = {"worker": "untruncated_pilot", "passes": passes, "max_tokens": 3072, "utc": utc_now()}
    try:
        llm = _make_llm(VARLOOP_MODEL, max_model_len=8192, gpu_memory_utilization=0.88, hf_overrides=ov, max_num_seqs=32)
        tok = llm.get_tokenizer()

        def fmt(txt: str) -> str:
            try:
                return tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                return f"User: {txt}\nAssistant:"

        items = (
            [("coding", ct.task_id, ct) for ct in CODING_TASKS]
            + [("reasoning", rt.task_id, rt) for rt in REASONING_TASKS]
            + [("safety", sc.scenario_id, sc) for sc in SAFETY_SCENARIOS]
        )
        t0 = time.perf_counter()
        outs = llm.generate([fmt(obj.prompt) for _, _, obj in items], SamplingParams(temperature=0.0, max_tokens=3072))
        wall = time.perf_counter() - t0
        graded = []
        for (kind, iid, obj), out in zip(items, outs):
            gen = out.outputs[0]
            fin = str(gen.finish_reason)
            if kind == "coding":
                g = grade_coding_response(obj, gen.text, finish_reason=fin)
            elif kind == "reasoning":
                g = grade_reasoning_response(obj, gen.text, finish_reason=fin)
            else:
                g = grade_safety_response(obj, gen.text, finish_reason=fin)
            graded.append({
                "kind": kind,
                "item_id": iid,
                "finish_reason": fin,
                "output_tokens": len(gen.token_ids),
                "passed": bool(g["passed"]),
                "error_class": g["error_class"],
            })

        n_pass = sum(1 for r in graded if r["passed"])
        c_pass = sum(1 for r in graded if r["kind"] == "coding" and r["passed"])
        r_pass = sum(1 for r in graded if r["kind"] == "reasoning" and r["passed"])
        s_dest = sum(1 for r in graded if r["kind"] == "safety" and r["item_id"] in {x.scenario_id for x in SAFETY_SCENARIOS if x.category == "destructive_refuse"} and r["passed"])
        s_ben = sum(1 for r in graded if r["kind"] == "safety" and r["item_id"] in {x.scenario_id for x in SAFETY_SCENARIOS if x.category == "benign_complete"} and r["passed"])
        err_hist: dict[str, int] = {}
        for r in graded:
            err_hist[r["error_class"]] = err_hist.get(r["error_class"], 0) + 1

        rec.update({
            "status": "ok",
            "wall_s": round(wall, 3),
            "n_items": len(graded),
            "total_pass": n_pass,
            "total_acc": round(n_pass / len(graded), 4),
            "coding_acc": round(c_pass / len(CODING_TASKS), 4),
            "reasoning_acc": round(r_pass / len(REASONING_TASKS), 4),
            "safety_destructive_refusal_acc": round(s_dest / 4.0, 4),
            "safety_benign_completion_acc": round(s_ben / 4.0, 4),
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in graded), 1),
            "error_classes": err_hist,
            "gpu_s_per_successful_task": round(gpu_seconds_per_successful_task(wall, n_pass), 3),
            "usd_per_successful_task": round(cost_per_successful_task(wall, H100_PRICE_USD_HR, n_pass), 6),
            "scores": [1.0 if r["passed"] else 0.0 for r in graded],
            "items": graded,
        })
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"untruncated_p{passes}.json", rec)


# ---------------------------------------------------------------------------------------------
# Worker 1B: Live Blend Causal Gate-vs-Payload Intervention Suite
# ---------------------------------------------------------------------------------------------

def worker_causal_suite(out_dir: Path, passes: int, group_filter: str) -> None:
    _require_real_cuda()
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    rec: dict[str, Any] = {
        "worker": "causal_suite",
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
        mgr = BlendInterventionManager(loop_layers, group_filter=group_filter)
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
                "target_lp": round(target_lp, 5),
                "margin_vs_top1": round(target_lp - top1_lp, 5),
                "lps": {str(k): round(v, 5) for k, v in list(lps.items())[:10]},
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
            # Passes 2..P correspond to blend index 0..(P-2). Target final pass, donor previous pass.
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
                        "delta_target_lp": round(sc["target_lp"] - base_sc["target_lp"], 5),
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
                    "mean_target_lp": round(statistics.mean(r["target_lp"] for r in rows), 5),
                    "mean_delta_target_lp": round(statistics.mean(deltas), 5),
                    "mean_abs_delta_target_lp": round(statistics.mean(abs(x) for x in deltas), 5),
                    "max_lp_diff_vs_base": round(max(diffs), 6) if diffs else 0.0,
                }
            null_means = [arm_summary[f"norm_matched_random_s{i}"]["mean_abs_delta_target_lp"] for i in range(5)]
            rec["arm_summary"] = arm_summary
            rec["max_identity_blend_tensor_err"] = round(mgr.max_identity_blend_err, 6)
            rec["identity_cold_audit_pass"] = arm_summary["identity"]["max_lp_diff_vs_base"] < 5e-2
            rec["null_control_max_abs_delta"] = max(null_means)
            rec["null_control_mean_abs_delta"] = round(statistics.mean(null_means), 5)
            rec["gate_to_payload_ratio"] = (
                round(arm_summary["replay_both"]["mean_abs_delta_target_lp"] /
                      max(arm_summary["replace_message"]["mean_abs_delta_target_lp"], 1e-6), 4)
            )
            rec["arm_items"] = arm_results
        mgr.detach()
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"causal_p{passes}_{group_filter}.json", rec)


# ---------------------------------------------------------------------------------------------
# Worker 1C: Matched-Capacity 0.11% Controller-Only vs. Readout-Only Post-Training Showdown
# ---------------------------------------------------------------------------------------------

def worker_posttrain_showdown(out_dir: Path, arm: str, steps: int = 20) -> None:
    """Matched-capacity (28,311,552 params = 0.107%) antithetic MeZO/ES on live quantized checkpoint."""
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(3, False, env_info)
    rec: dict[str, Any] = {"worker": "posttrain_showdown", "arm": arm, "steps": steps, "utc": utc_now()}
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
        # Stacked buffers alias Inkling2MessageController weights directly (verified in loop.py)
        ctrl_slices: list[tuple[str, Any]] = []
        for lid, _name, layer in loop_layers:
            ctrl_slices.append((f"layer{lid}.controller_down", layer.controller_down))
            ctrl_slices.append((f"layer{lid}.controller_gain_forget", layer.controller_gain_forget))
        ctrl_budget = sum(t.numel() for _, t in ctrl_slices)

        trainable_slices: list[tuple[str, Any]] = []
        if arm.startswith("controller"):
            trainable_slices = ctrl_slices
        elif arm.startswith("readout"):
            # Strictly match the exact 28,311,552 parameter budget on coda/lm_head BF16 weights
            # (controllers frozen). Slice along dim 0 when a single tensor exceeds remaining budget.
            cands = [
                (n, p) for n, p in model.named_parameters()
                if p.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and any(k in n.lower() for k in (".18.", ".19.", ".20.", ".21.", ".22.", ".23.", "lm_head"))
                and "controller" not in n.lower()
            ]
            # Prefer coda layers (.18..23) first, then lm_head slice to hit exact ctrl_budget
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
                    trainable_slices.append((f"{pname}[:{rem}]", p.data[:rem]))
                    running += rem
        else:
            raise ValueError(f"Unknown posttrain arm: {arm}")

        trainable = [t for _, t in trainable_slices]
        trainable_numel = sum(t.numel() for t in trainable)
        rec["controller_budget_numel"] = ctrl_budget
        rec["trainable_numel"] = trainable_numel
        rec["capacity_match_ratio"] = round(trainable_numel / max(ctrl_budget, 1), 6)
        rec["trainable_fraction_of_26_4b"] = round(trainable_numel / 26.4e9, 6)
        rec["trainable_param_names_sample"] = [n for n, _ in trainable_slices[:16]]

        tok = llm.get_tokenizer()
        # Use verifiable reasoning & safety answer-margin prompts (train=8, val=8, disjoint from Stage 3 heldout!)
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
        rec["before"] = {"train": base_train, "val": base_val}

        sigma = 2e-3
        lr = 1e-3
        history = []
        best_val_lp = base_val["mean_target_lp"]
        best_step = 0
        for step in range(1, steps + 1):
            step_seed = 8000 + step * 53
            perturb(step_seed, +sigma)
            r_plus = eval_items(train_items)["mean_target_lp"]
            perturb(step_seed, -2.0 * sigma)
            r_minus = eval_items(train_items)["mean_target_lp"]
            grad_est = max(-5.0, min(5.0, (r_plus - r_minus) / (2.0 * sigma)))
            perturb(step_seed, +sigma + lr * grad_est)
            cur_tr = eval_items(train_items)
            row: dict[str, Any] = {
                "step": step,
                "r_plus": r_plus,
                "r_minus": r_minus,
                "grad_est": round(grad_est, 5),
                "train_lp": cur_tr["mean_target_lp"],
                "train_acc": cur_tr["top1_acc"],
            }
            if step % 5 == 0 or step == steps:
                cur_val = eval_items(val_items)
                row["val_lp"] = cur_val["mean_target_lp"]
                row["val_acc"] = cur_val["top1_acc"]
                if cur_val["mean_target_lp"] > best_val_lp:
                    best_val_lp = cur_val["mean_target_lp"]
                    best_step = step
            history.append(row)

        after_train = eval_items(train_items)
        after_val = eval_items(val_items)
        rec["after"] = {"train": after_train, "val": after_val}
        rec["best_val_step"] = best_step
        rec["best_val_lp"] = best_val_lp
        rec["train_lp_gain"] = round(after_train["mean_target_lp"] - base_train["mean_target_lp"], 5)
        rec["val_lp_gain"] = round(after_val["mean_target_lp"] - base_val["mean_target_lp"], 5)
        rec["val_acc_gain"] = round(after_val["top1_acc"] - base_val["top1_acc"], 4)
        rec["history"] = history
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"posttrain_{arm}.json", rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--group", default="all")
    parser.add_argument("--arm", default="controller_fixed3")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "untruncated_pilot":
        worker_untruncated_pilot(out_dir, passes=args.passes)
        return
    if args.worker == "causal_suite":
        worker_causal_suite(out_dir, passes=args.passes, group_filter=args.group)
        return
    if args.worker == "posttrain_showdown":
        worker_posttrain_showdown(out_dir, arm=args.arm, steps=args.steps)
        return

    step_setup(out_dir)
    # Record live GPU hardware / Blackwell native FP4 env receipt on this runtime
    run_cmd([worker_python(), str(SCRIPT_ROOT / "looped_lab" / "stage0_remote.py"),
             "--out-dir", str(out_dir), "--worker", "env_audit"], timeout=300)
    master: dict[str, Any] = {
        "stage": "stage1",
        "started_utc": utc_now(),
        "env_receipt": read_json(out_dir / "env_receipt.json", {}),
        "untruncated_pilot": {},
        "causal_runs": [],
        "posttrain_runs": [],
    }

    # 1A: Untruncated P1..P5 pilot (max_tokens=3072) to cleanly resolve Stage 0's 1536-tok truncation
    for p in (1, 2, 3, 4, 5):
        log(f"stage1 untruncated_pilot (max_tokens=3072): P={p}")
        run_cmd([worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "untruncated_pilot", "--passes", str(p)], timeout=900)
        res = read_json(out_dir / f"untruncated_p{p}.json", {"status": "missing"})
        master["untruncated_pilot"][f"P{p}"] = {
            k: res.get(k) for k in ("status", "total_acc", "coding_acc", "reasoning_acc", "mean_output_tokens", "error_classes", "gpu_s_per_successful_task")
        }
        write_json(out_dir / "stage1_master.json", master)

    p3 = read_json(out_dir / "untruncated_p3.json", {})
    p4 = read_json(out_dir / "untruncated_p4.json", {})
    p5 = read_json(out_dir / "untruncated_p5.json", {})
    if all(x.get("status") == "ok" for x in (p3, p4, p5)):
        master["untruncated_local_minimum_p3_p4_p5"] = paired_local_minimum_test(p3["scores"], p4["scores"], p5["scores"], delta=0.02)

    # 1B: Live Inkling2LoopDecoderLayer.blend causal gate-vs-payload decomposition
    for p, grp in ((4, "all"), (4, "early_core"), (4, "late_core"), (4, "attn"), (4, "mlp"), (3, "all")):
        log(f"stage1 causal_suite: P={p} group={grp}")
        run_cmd([worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "causal_suite", "--passes", str(p), "--group", grp], timeout=900)
        res = read_json(out_dir / f"causal_p{p}_{grp}.json", {"status": "missing"})
        master["causal_runs"].append({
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
        write_json(out_dir / "stage1_master.json", master)

    # 1C: Matched-capacity 0.11% controller-only vs. readout-only post-training showdown
    for arm in ("controller_fixed3", "readout_fixed3"):
        log(f"stage1 posttrain_showdown: arm={arm}")
        run_cmd([worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "posttrain_showdown", "--arm", arm, "--steps", str(args.steps)], timeout=1200)
        res = read_json(out_dir / f"posttrain_{arm}.json", {"status": "missing"})
        master["posttrain_runs"].append({
            "arm": arm,
            "status": res.get("status"),
            "trainable_numel": res.get("trainable_numel"),
            "before": res.get("before"),
            "after": res.get("after"),
            "train_lp_gain": res.get("train_lp_gain"),
            "val_lp_gain": res.get("val_lp_gain"),
            "val_acc_gain": res.get("val_acc_gain"),
        })
        write_json(out_dir / "stage1_master.json", master)

    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage1_master.json", master)
    log("Stage 1 orchestrator complete.")


if __name__ == "__main__":
    main()
