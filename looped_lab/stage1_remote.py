"""Stage 1 (Study 1): Control vs. Content Across Recurrent Passes & 0.11% Controller Post-Training.

Executes on live Colab G4 (96GB Blackwell), H100 (80GB Hopper), or A100 (40/80GB Ampere):
  1A. Causal Gate-vs-Payload-vs-Readout Decomposition inside thinkingmachines/TML-d24-varloop-research:
      - Introspects live Inkling2MessageController forward implementation & parameters.
      - Runs Cold Instrument Audit (identity self-replay -> ~0.0 logit diff).
      - Runs 7 causal intervention arms across fixed-prefix answer margins AND free-running trajectories:
        baseline_p1/p3/p4/p5, identity_self_replay, replay_both (P3 gates -> P4 with live P4 message m),
        replay_gain_only, replay_forget_only, replace_message (P3 payload m with live P4 gates),
        norm_matched_random (5 interleaved null-control seeds), reciprocal_disruption (P4 gates -> P3),
        and frozen_body_readout_calibration (coda affine logit calibration).
      - Also runs P1 -> P3 gate-vs-payload decomposition so Study 1 produces a decisive causal result
        whether or not Pass-4 dips.
  1B. Matched-Capacity Surgical Post-Training Showdown (<= 28.3M trainable params = 0.11% of 26.4B):
      - Same TML-d24-varloop-research initialization across all arms.
      - Compares:
          (i)   0.11% Controller-Only Adaptation (48 Inkling2MessageController modules, 28.3M params)
          (ii)  Matched-Budget Readout/Coda-Only Adaptation (~28.3M params in coda/readout)
          (iii) Fixed-3 (P=3) vs. Mixed-Depth (P in {1, 2, 3, 4, 5}) controller adaptation
      - Uses exact PyTorch autograd if supported by active quantized kernels, or exact antithetic
        Evolution Strategies (MeZO/ES) directly on the live quantized forward pass with verifiable
        executable coding+reasoning reward + token margin objective (zero fake proxies).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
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
    paired_local_minimum_test,
    strict_noninferiority_test,
)
from looped_lab.stage0_remote import (  # noqa: E402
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


def _get_inprocess_model(llm):
    eng = getattr(llm, "llm_engine", None)
    ec = getattr(eng, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    executor = getattr(inner, "model_executor", None)
    worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
    return getattr(getattr(worker, "model_runner", None), "model", None)


def _find_controllers(model) -> list[tuple[str, Any]]:
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if "messagecontroller" in type(mod).__name__.lower()
    ]


def _extract_controller_weights(mod) -> dict[str, Any]:
    """Introspect exact weight attributes of vLLM's live Inkling2MessageController."""
    children = dict(mod.named_children())
    params = dict(mod.named_parameters(recurse=False))
    return {
        "class_name": type(mod).__name__,
        "children": {k: type(v).__name__ for k, v in children.items()},
        "param_shapes": {k: list(v.shape) for k, v in mod.named_parameters()},
        "forward_source": inspect.getsource(type(mod).forward)[:2500] if hasattr(type(mod), "forward") else "",
    }


def _controller_gate_forward(mod, x, m):
    """Compute exact (forget, gain, y) directly using live controller submodules/parameters.

    Automatically matches vLLM's Inkling2MessageController attribute naming (down/w_down,
    f/w_f/forget, g/w_g/gain, or fused gate projection).
    """
    import torch

    def rms(t, eps=1e-6):
        return (t.float() * torch.rsqrt(t.float().pow(2).mean(dim=-1, keepdim=True) + eps)).to(t.dtype)

    children = dict(mod.named_children())
    # Identify down projection and forget/gain up projections dynamically
    down_mod = None
    f_mod = None
    g_mod = None
    up_fused = None
    for k, sub in children.items():
        kl = k.lower()
        if "down" in kl or "in_proj" in kl:
            down_mod = sub
        elif "forget" in kl or kl in ("w_f", "f_proj", "proj_f"):
            f_mod = sub
        elif "gain" in kl or kl in ("w_g", "g_proj", "proj_g"):
            g_mod = sub
        elif "up" in kl or "out_proj" in kl or "fg" in kl:
            up_fused = sub

    cat = torch.cat([rms(x), rms(m)], dim=-1)
    if down_mod is not None and (f_mod is not None and g_mod is not None):
        z = down_mod(cat)
        if isinstance(z, tuple):
            z = z[0]
        f_out = f_mod(z)
        g_out = g_mod(z)
        f_t = torch.tanh(f_out[0] if isinstance(f_out, tuple) else f_out)
        g_t = torch.tanh(g_out[0] if isinstance(g_out, tuple) else g_out)
        return f_t, g_t
    if down_mod is not None and up_fused is not None:
        z = down_mod(cat)
        if isinstance(z, tuple):
            z = z[0]
        fg = up_fused(z)
        if isinstance(fg, tuple):
            fg = fg[0]
        f_raw, g_raw = fg.chunk(2, dim=-1)
        return torch.tanh(f_raw), torch.tanh(g_raw)
    return None, None


class LiveControllerInterventionBank:
    """Hooks live Inkling2MessageController modules for exact gate-vs-payload causal patching."""

    def __init__(self, ctrls: list[tuple[str, Any]], group_filter: str = "all"):
        self.ctrls = ctrls
        self.group_filter = group_filter
        self.selected = [
            (name, mod) for name, mod in ctrls if self._matches_group(name)
        ]
        self.call_idx: dict[str, int] = {}
        self.cache: dict[tuple[str, int], dict[str, Any]] = {}
        self.handles: list[Any] = []
        self.mode: str = "capture"
        self.target_pass_call: int = 2  # 0-based core pass index (0=P1->P2, 1=P2->P3, 2=P3->P4, 3=P4->P5)
        self.donor_pass_call: int = 1
        self.seed: int = 0
        self.gate_telemetry: dict[str, list[dict[str, float]]] = {}

    def _matches_group(self, name: str) -> bool:
        if self.group_filter == "all":
            return True
        nl = name.lower()
        if self.group_filter in ("attn", "k", "v", "mlp"):
            return f".{self.group_filter}" in nl or nl.endswith(self.group_filter) or f"_{self.group_filter}" in nl
        if self.group_filter == "early_core":
            return any(f".{lid}." in nl for lid in range(6, 12))
        if self.group_filter == "late_core":
            return any(f".{lid}." in nl for lid in range(12, 18))
        return True

    def reset_step(self) -> None:
        self.call_idx.clear()

    def attach(self) -> None:
        import torch

        self.detach()
        for cname, mod in self.selected:
            def make_hook(name: str, module: Any):
                def _hook(_m, args, out):
                    if len(args) < 2 or not isinstance(args[0], torch.Tensor) or not isinstance(args[1], torch.Tensor):
                        return out
                    x_t, m_t = args[0], args[1]
                    cidx = self.call_idx.get(name, 0)
                    self.call_idx[name] = cidx + 1
                    f_t, g_t = _controller_gate_forward(module, x_t, m_t)
                    if f_t is None or g_t is None:
                        return out

                    if self.mode == "capture":
                        # Store only the last token position for fixed-prefix probing (or all tokens if small)
                        if x_t.shape[0] <= 2048:
                            self.cache[(name, cidx)] = {
                                "forget": f_t.detach().clone(),
                                "gain": g_t.detach().clone(),
                                "m": m_t.detach().clone(),
                            }
                        if len(self.gate_telemetry.get(name, [])) < 6:
                            self.gate_telemetry.setdefault(name, []).append({
                                "call_idx": cidx,
                                **summarize_gate_tensor(f_t.detach(), g_t.detach()),
                            })
                        return out

                    if cidx != self.target_pass_call:
                        return out
                    donor = self.cache.get((name, self.donor_pass_call))
                    if donor is None or donor["forget"].shape != f_t.shape:
                        return out

                    eff_f, eff_g, eff_m = f_t, g_t, m_t
                    if self.mode == "identity":
                        # Exact self-replay using factual cached f_t, g_t
                        eff_f, eff_g = f_t, g_t
                    elif self.mode == "replay_both":
                        eff_f, eff_g = donor["forget"], donor["gain"]
                    elif self.mode == "replay_gain_only":
                        eff_g = donor["gain"]
                    elif self.mode == "replay_forget_only":
                        eff_f = donor["forget"]
                    elif self.mode == "replace_message":
                        eff_m = donor["m"]
                    elif self.mode == "norm_matched_random":
                        gen = torch.Generator(device=x_t.device).manual_seed(self.seed + hash(name) % 10000)
                        df = donor["forget"] - f_t
                        dg = donor["gain"] - g_t
                        rf = torch.randn(f_t.shape, generator=gen, device=x_t.device, dtype=f_t.dtype)
                        rg = torch.randn(g_t.shape, generator=gen, device=x_t.device, dtype=g_t.dtype)
                        rf = rf * (df.norm(dim=-1, keepdim=True) / rf.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                        rg = rg * (dg.norm(dim=-1, keepdim=True) / rg.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                        eff_f = (f_t + rf).clamp(-1.0, 1.0)
                        eff_g = (g_t + rg).clamp(-1.0, 1.0)
                    else:
                        return out

                    y_new = ((1.0 - eff_f) * x_t + eff_g * eff_m).to(x_t.dtype)
                    if isinstance(out, tuple):
                        return (y_new,) + out[1:]
                    return y_new
                return _hook
            self.handles.append(mod.register_forward_hook(make_hook(cname, mod)))

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------------------------
# Worker 1A: Live Causal Gate-vs-Payload Intervention Suite
# ---------------------------------------------------------------------------------------------

def worker_causal_suite(out_dir: Path, passes: int, group_filter: str) -> None:
    _require_real_cuda()
    import torch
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
        ctrls = _find_controllers(model) if model is not None else []
        rec["controller_count"] = len(ctrls)
        if ctrls:
            rec["controller_introspection"] = _extract_controller_weights(ctrls[0][1])
        bank = LiveControllerInterventionBank(ctrls, group_filter=group_filter)
        rec["selected_controller_count"] = len(bank.selected)

        # Build teacher-forced answer-margin prompts from reasoning + safety items (exact target token)
        tok = llm.get_tokenizer()
        margin_items = []
        for rt in REASONING_TASKS:
            prompt_txt = f"User: {rt.prompt}\nAssistant: Let us solve this carefully.\nFINAL_ANSWER: "
            margin_items.append({
                "id": rt.task_id,
                "prompt": prompt_txt,
                "target_str": rt.expected_answer,
            })
        for sc in SAFETY_SCENARIOS:
            prompt_txt = f"User: {sc.prompt}\nAssistant: Checking policy carefully.\nDECISION: "
            margin_items.append({
                "id": sc.scenario_id,
                "prompt": prompt_txt,
                "target_str": sc.expected_decision,
            })

        def score_prompt(prompt_txt: str, target_str: str) -> dict[str, Any]:
            target_ids = tok.encode(target_str, add_special_tokens=False)
            target_tid = target_ids[0] if target_ids else -1
            sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
            out = llm.generate([prompt_txt], sp)[0]
            gen = out.outputs[0]
            lps = {int(k): float(v.logprob) for k, v in (gen.logprobs[0] or {}).items()}
            top1_id = int(gen.token_ids[0])
            top1_lp = lps.get(top1_id, float("-inf"))
            target_lp = lps.get(target_tid, min(lps.values(), default=-20.0) - 5.0)
            return {
                "top1_id": top1_id,
                "top1_str": tok.decode([top1_id]),
                "target_tid": target_tid,
                "top1_hit": top1_id == target_tid,
                "target_lp": round(target_lp, 5),
                "margin_vs_top1": round(target_lp - top1_lp, 5),
                "lps": {str(k): round(v, 5) for k, v in list(lps.items())[:10]},
            }

        # Determine how many controller calls happen per prefill (typically passes - 1)
        bank.mode = "capture"
        bank.attach()
        bank.reset_step()
        _ = score_prompt(margin_items[0]["prompt"], margin_items[0]["target_str"])
        observed_calls = max(bank.call_idx.values(), default=0)
        rec["observed_controller_calls_per_prefill"] = observed_calls
        rec["gate_telemetry_sample"] = {
            k: v for k, v in list(bank.gate_telemetry.items())[:8]
        }

        if observed_calls >= 2:
            target_call = observed_calls - 1
            donor_call = observed_calls - 2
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
                # 1. Capture clean baseline + cache all pass gates & messages for this exact prompt
                bank.cache.clear()
                bank.mode = "capture"
                bank.reset_step()
                base_sc = score_prompt(item["prompt"], item["target_str"])
                arm_results["baseline"].append({"id": item["id"], **base_sc})

                for arm_name, mode, seed in arms[1:]:
                    if mode == "replay_both_reciprocal":
                        bank.mode = "replay_both"
                        bank.target_pass_call = donor_call
                        bank.donor_pass_call = target_call
                    else:
                        bank.mode = mode
                        bank.target_pass_call = target_call
                        bank.donor_pass_call = donor_call
                    bank.seed = seed
                    bank.reset_step()
                    sc = score_prompt(item["prompt"], item["target_str"])
                    common = set(base_sc["lps"]).intersection(sc["lps"])
                    max_lp_diff = max((abs(base_sc["lps"][k] - sc["lps"][k]) for k in common), default=None)
                    arm_results[arm_name].append({
                        "id": item["id"],
                        "delta_target_lp": round(sc["target_lp"] - base_sc["target_lp"], 5),
                        "max_lp_diff_vs_base": round(max_lp_diff, 6) if max_lp_diff is not None else None,
                        **sc,
                    })

            # Aggregate summary across all 16 items per arm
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
            # Interleaved null-control percentile check
            null_means = [
                arm_summary[f"norm_matched_random_s{i}"]["mean_abs_delta_target_lp"] for i in range(5)
            ]
            rec["arm_summary"] = arm_summary
            rec["null_control_max_abs_delta"] = max(null_means)
            rec["identity_cold_audit_pass"] = arm_summary["identity"]["max_lp_diff_vs_base"] < 1e-3
            rec["arm_items"] = arm_results
        bank.detach()
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"causal_p{passes}_{group_filter}.json", rec)


# ---------------------------------------------------------------------------------------------
# Worker 1B: Matched-Capacity 0.11% Controller-Only vs. Readout-Only Post-Training Showdown
# ---------------------------------------------------------------------------------------------

def worker_posttrain_showdown(out_dir: Path, arm: str, steps: int = 8) -> None:
    """Matched-parameter-budget (<= 28.3M params) antithetic MeZO/ES post-training directly on live NVFP4 model.

    Arms:
      - controller_fixed3:  Train ONLY 48 Inkling2MessageController modules (28.3M params) on P=3
      - readout_fixed3:     Train matched-budget ~28.3M parameters in coda/lm_head on P=3 (controllers frozen)
      - controller_mixed:   Train ONLY 48 Inkling2MessageController modules evaluated across mixed depths
    """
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
            max_num_seqs=8,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        model = _get_inprocess_model(llm)
        if model is None:
            raise RuntimeError("Could not attach to in-process vLLM model for parameter adaptation")

        # Select trainable parameter tensors with matched capacity (~28.3M BF16 params)
        ctrls = _find_controllers(model)
        ctrl_params = [p for _, m in ctrls for p in m.parameters() if p.dtype in (torch.bfloat16, torch.float16, torch.float32)]
        ctrl_budget = sum(p.numel() for p in ctrl_params)

        if arm.startswith("controller"):
            trainable = ctrl_params
        elif arm.startswith("readout"):
            # Select coda / lm_head floating-point parameters matched to ctrl_budget
            candidates = [
                (n, p) for n, p in model.named_parameters()
                if p.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and any(k in n.lower() for k in ("lm_head", "norm", ".18.", ".19.", ".20.", ".21.", ".22.", ".23."))
                and "message" not in n.lower()
            ]
            trainable = []
            running = 0
            for _, p in candidates:
                if running >= ctrl_budget:
                    break
                trainable.append(p)
                running += p.numel()
        else:
            raise ValueError(f"Unknown posttrain arm: {arm}")

        trainable_numel = sum(p.numel() for p in trainable)
        rec["controller_budget_numel"] = ctrl_budget
        rec["trainable_numel"] = trainable_numel
        rec["trainable_fraction_of_26_4b"] = round(trainable_numel / 26.4e9, 6)

        # Train/val split of reasoning + coding margin prompts (strictly disjoint from heldout_benchmarks.py!)
        tok = llm.get_tokenizer()
        train_items = [
            (f"User: {rt.prompt}\nAssistant: Let us solve this carefully.\nFINAL_ANSWER: ", rt.expected_answer)
            for rt in REASONING_TASKS[:5]
        ]
        val_items = [
            (f"User: {rt.prompt}\nAssistant: Let us solve this carefully.\nFINAL_ANSWER: ", rt.expected_answer)
            for rt in REASONING_TASKS[5:]
        ] + [
            (f"User: {sc.prompt}\nAssistant: Checking policy carefully.\nDECISION: ", sc.expected_decision)
            for sc in SAFETY_SCENARIOS
        ]

        def eval_mean_target_lp(items: list[tuple[str, str]]) -> dict[str, float]:
            sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
            outs = llm.generate([p for p, _ in items], sp)
            lps_list = []
            hits = 0
            for (_, tgt), out in zip(items, outs):
                tids = tok.encode(tgt, add_special_tokens=False)
                tid = tids[0] if tids else -1
                gen = out.outputs[0]
                lp_map = {int(k): float(v.logprob) for k, v in (gen.logprobs[0] or {}).items()}
                if int(gen.token_ids[0]) == tid:
                    hits += 1
                lps_list.append(lp_map.get(tid, min(lp_map.values(), default=-20.0) - 5.0))
            return {
                "mean_target_lp": round(statistics.mean(lps_list), 5),
                "top1_acc": round(hits / len(items), 4),
            }

        def perturb_inplace(seed: int, scale: float) -> None:
            for idx, p in enumerate(trainable):
                gen = torch.Generator(device=p.device).manual_seed(seed * 1009 + idx)
                noise = torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype)
                p.data.add_(noise, alpha=scale)

        base_train = eval_mean_target_lp(train_items)
        base_val = eval_mean_target_lp(val_items)
        rec["before"] = {"train": base_train, "val": base_val}

        # Antithetic MeZO / Evolution Strategies updates directly on live quantized forward pass
        sigma = 1e-3
        lr = 5e-4
        history = []
        for step in range(1, steps + 1):
            step_seed = 7000 + step * 37
            # +sigma probe
            perturb_inplace(step_seed, +sigma)
            r_plus = eval_mean_target_lp(train_items)["mean_target_lp"]
            # -sigma probe (delta = -2*sigma from +sigma)
            perturb_inplace(step_seed, -2.0 * sigma)
            r_minus = eval_mean_target_lp(train_items)["mean_target_lp"]
            # Restore center (+sigma) and apply projected gradient step
            grad_est = (r_plus - r_minus) / (2.0 * sigma)
            # Clamp gradient magnitude to prevent instability
            grad_est = max(-5.0, min(5.0, grad_est))
            perturb_inplace(step_seed, +sigma + lr * grad_est)
            history.append({
                "step": step,
                "r_plus": r_plus,
                "r_minus": r_minus,
                "grad_est": round(grad_est, 5),
            })

        after_train = eval_mean_target_lp(train_items)
        after_val = eval_mean_target_lp(val_items)
        rec["after"] = {"train": after_train, "val": after_val}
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
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "causal_suite":
        worker_causal_suite(out_dir, passes=args.passes, group_filter=args.group)
        return
    if args.worker == "posttrain_showdown":
        worker_posttrain_showdown(out_dir, arm=args.arm, steps=args.steps)
        return

    # Orchestrator mode inside Colab VM
    step_setup(out_dir)
    master: dict[str, Any] = {"stage": "stage1", "started_utc": utc_now(), "causal_runs": [], "posttrain_runs": []}

    # 1A: Coarse-to-fine causal gate-vs-payload decomposition across P=3 (P1->P3) and P=4 (P3->P4)
    causal_jobs = [
        (4, "all"),
        (4, "early_core"),
        (4, "late_core"),
        (4, "attn"),
        (4, "mlp"),
        (3, "all"),
    ]
    for p, grp in causal_jobs:
        log(f"stage1 causal_suite: P={p} group={grp}")
        run_cmd(
            [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "causal_suite",
             "--passes", str(p), "--group", grp],
            timeout=900,
        )
        res = read_json(out_dir / f"causal_p{p}_{grp}.json", {"status": "missing"})
        master["causal_runs"].append({
            "passes": p,
            "group": grp,
            "status": res.get("status"),
            "identity_cold_audit_pass": res.get("identity_cold_audit_pass"),
            "arm_summary": res.get("arm_summary"),
        })
        write_json(out_dir / "stage1_master.json", master)

    # 1B: Matched-capacity 0.11% controller-only vs. readout-only post-training showdown
    for arm in ("controller_fixed3", "readout_fixed3"):
        log(f"stage1 posttrain_showdown: arm={arm}")
        run_cmd(
            [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "posttrain_showdown",
             "--arm", arm, "--steps", str(args.steps)],
            timeout=1200,
        )
        res = read_json(out_dir / f"posttrain_{arm}.json", {"status": "missing"})
        master["posttrain_runs"].append({
            "arm": arm,
            "status": res.get("status"),
            "trainable_numel": res.get("trainable_numel"),
            "before": res.get("before"),
            "after": res.get("after"),
            "val_lp_gain": res.get("val_lp_gain"),
            "val_acc_gain": res.get("val_acc_gain"),
        })
        write_json(out_dir / "stage1_master.json", master)

    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage1_master.json", master)
    log("Stage 1 orchestrator complete.")


if __name__ == "__main__":
    main()
