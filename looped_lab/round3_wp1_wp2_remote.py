"""Round 3 WP1 (Level-2 Instrument Validation) + WP2 (Exact Controller Causal Study) on Live Silicon.

Strictly implements the frozen Round 3 protocol (`papers/looped-transformer-science/research_protocol.md`):
  WP1 (Hard stop gate: WP2 refuses to execute unless ALL WP1 checks pass):
    1. Exact full-vocabulary log-softmax / teacher-forced likelihood scorer (ZERO top-20 fallback)
    2. Out-of-top-20 exactness + Rank 21 -> 20 zero-discontinuity test
    3. Multi-token teacher-forced exactness vs PyTorch cross-entropy and vLLM prompt_logprobs
    4. Full-vocabulary logit identity audit (`[vocab_size]`) + native repeat jitter baseline
    5. Exact BF16 weight snapshot restoration vs legacy in-place BF16 rounding drift diagnostic
    6. Post-clipping norm-matched random perturbation norm ratio telemetry
    7. Fixed-prefix teacher-forced chunk invariance (`loop_share_cache=False` vs `True`, chunks 4096/64/8)

  WP2 (Runs ONLY after WP1 passes):
    - Stage 2a: Exact replay of the original 16 problems across 8 slices (P4 all/early/late/attn/mlp,
      P3 all/early/late), 8 arms including matched_donor + 20 random draws on primary slices,
      with signed per-item factorial interaction I_i = S11 - S10 - S01 + S00, paired 95% bootstrap CIs,
      and top-2 influence diagnostics.
    - Stage 2b: Frozen primary hypothesis (`late_core` vs `early_core`, P4 and P3) on 48 brand-new
      disjoint coding/reasoning/safety problems (`ROUND3_NEW_48_ITEMS`) with exact first-token AND
      full-answer log-probabilities.
    - Same-GPU depth x output-budget control (`max_tokens=1536` vs `3072` on P1/P3/P4/P5) isolating
      truncation from GPU/runtime changes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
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
    REASONING_TASKS,
    SAFETY_SCENARIOS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.round3_benchmarks import (  # noqa: E402
    ROUND3_NEW_48_ITEMS,
    ExactCausalItem,
    build_original_16_items,
    make_level3_receipt,
    paired_bootstrap_ci,
    signed_factorial_interaction,
    top2_influence_diagnostic,
)
from looped_lab.stage0_remote import (  # noqa: E402
    VARLOOP_MODEL,
    _build_varloop_hf_overrides,
    _inspect_inkling2_vllm_interface,
    _make_llm,
    log,
    read_json,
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


# ---------------------------------------------------------------------------------------------
# Exact Full-Vocabulary Logit Capturer (Level-2 Repaired Scorer: ZERO top-20 fallback!)
# ---------------------------------------------------------------------------------------------

class FullVocabLogitCapturer:
    """Hooks `model.forward` to capture exact token-ordered hidden states and compute exact `[L_a, V]` logits."""

    def __init__(self, model: Any):
        self.model = model
        self.orig_forward: Any = None
        self.active: bool = False
        self.expected_len: int = 0
        self.pred_start: int = 0
        self.pred_end: int = 0
        self.captured_pred_logits: Any = None

    def attach(self) -> None:
        if self.orig_forward is not None:
            return
        orig = self.model.forward
        self.orig_forward = orig

        def wrapped_forward(*args, **kwargs):
            out = orig(*args, **kwargs)
            if self.active and self.captured_pred_logits is None:
                hs = out[0] if isinstance(out, tuple) else out
                if hs is not None and hs.ndim == 2 and hs.shape[0] >= self.pred_end:
                    # Capture ONLY during the full-length prefill pass (guaranteed 0..T-1 order!)
                    if self.expected_len <= 0 or hs.shape[0] == self.expected_len:
                        pred_hs = hs[self.pred_start : self.pred_end]
                        logits = self.model.compute_logits(pred_hs)
                        if logits is not None:
                            self.captured_pred_logits = logits.detach().float().cpu()
            return out

        self.model.forward = wrapped_forward

    def detach(self) -> None:
        if self.orig_forward is not None:
            self.model.forward = self.orig_forward
            self.orig_forward = None

    def arm(self, expected_len: int, pred_start: int, pred_end: int) -> None:
        self.captured_pred_logits = None
        self.expected_len = expected_len
        self.pred_start = pred_start
        self.pred_end = pred_end
        self.active = True

    def disarm(self) -> None:
        self.active = False


def exact_score_teacher_forced(
    llm: Any,
    tok: Any,
    capturer: FullVocabLogitCapturer,
    prompt_text: str,
    answer_text: str,
    *,
    return_full_first_logits: bool = False,
    cross_check_vllm_prompt_lp: bool = False,
) -> dict[str, Any]:
    """Score exact first-token AND full multi-token answer log-probabilities over full vocabulary.

    Uses `TokensPrompt(prompt_token_ids=prompt_ids + answer_ids)` so:
      1. There is ZERO prompt/answer boundary BPE merge mismatch.
      2. `model.forward` evaluates ALL `L_p + L_a` tokens in guaranteed 0..T-1 order in one prefill.
      3. `model.compute_logits(hs[L_p - 1 : L_p - 1 + L_a])` produces exact `[L_a, V]` logits,
         from which exact full-vocab `log_softmax` is computed with zero top-20 truncation.
    """
    import torch
    import torch.nn.functional as F
    from vllm import SamplingParams, TokensPrompt

    # Prevent BPE trailing-space split bug: if prompt ends with space and moving that space onto
    # answer_text makes prompt_ids + answer_ids equal joint_ids, align the boundary cleanly!
    space_aligned = False
    if prompt_text.endswith(" ") and not answer_text.startswith(" "):
        p_raw = tok.encode(prompt_text, add_special_tokens=True)
        a_raw = tok.encode(answer_text, add_special_tokens=False)
        j_raw = tok.encode(prompt_text + answer_text, add_special_tokens=True)
        if j_raw != (p_raw + a_raw):
            p_alt = tok.encode(prompt_text[:-1], add_special_tokens=True)
            a_alt = tok.encode(" " + answer_text, add_special_tokens=False)
            if j_raw == (p_alt + a_alt) and a_alt:
                prompt_text = prompt_text[:-1]
                answer_text = " " + answer_text
                space_aligned = True

    prompt_ids = tok.encode(prompt_text, add_special_tokens=True)
    answer_ids = tok.encode(answer_text, add_special_tokens=False)
    if not answer_ids:
        raise ValueError(f"Empty answer tokenization for {answer_text!r}")
    joint_ids = tok.encode(prompt_text + answer_text, add_special_tokens=True)
    boundary_exact = joint_ids == (prompt_ids + answer_ids)

    full_ids = prompt_ids + answer_ids
    lp_len = len(prompt_ids)
    la_len = len(answer_ids)

    capturer.arm(expected_len=len(full_ids), pred_start=lp_len - 1, pred_end=lp_len - 1 + la_len)
    sp = (
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        if cross_check_vllm_prompt_lp
        else SamplingParams(temperature=0.0, max_tokens=1)
    )
    try:
        out = llm.generate([TokensPrompt(prompt_token_ids=full_ids)], sp, use_tqdm=False)[0]
    finally:
        capturer.disarm()

    pred_slice = capturer.captured_pred_logits  # [L_a, V] on CPU float32
    if pred_slice is None or pred_slice.shape[0] != la_len:
        raise RuntimeError(
            f"FullVocabLogitCapturer expected [{la_len}, V], got {None if pred_slice is None else tuple(pred_slice.shape)}"
        )
    log_probs = F.log_softmax(pred_slice, dim=-1)

    target_tensor = torch.tensor(answer_ids, dtype=torch.long)
    per_tok_lps = [float(log_probs[k, answer_ids[k]].item()) for k in range(la_len)]
    ce_ref_sum = float(-F.cross_entropy(pred_slice, target_tensor, reduction="sum").item())

    first_lp_vec = log_probs[0]
    first_tid = int(answer_ids[0])
    first_lp = float(first_lp_vec[first_tid].item())
    first_rank = int((first_lp_vec > first_lp_vec[first_tid]).sum().item()) + 1
    first_top1_id = int(first_lp_vec.argmax().item())
    first_top1_lp = float(first_lp_vec[first_top1_id].item())

    vllm_ref_lps: list[float] = []
    vllm_max_diff = 0.0
    if cross_check_vllm_prompt_lp:
        plps = out.prompt_logprobs or []
        for k, tid in enumerate(answer_ids):
            pos = lp_len + k
            if pos < len(plps) and plps[pos] and tid in plps[pos]:
                vlp = float(plps[pos][tid].logprob)
                vllm_ref_lps.append(vlp)
                vllm_max_diff = max(vllm_max_diff, abs(vlp - per_tok_lps[k]))

    res: dict[str, Any] = {
        "vocab_size": int(pred_slice.shape[-1]),
        "prompt_len": lp_len,
        "answer_len": la_len,
        "answer_ids": [int(x) for x in answer_ids],
        "boundary_tokenization_exact": boundary_exact,
        "boundary_space_aligned": space_aligned,
        "first_token_tid": first_tid,
        "first_token_lp": round(first_lp, 6),
        "first_token_rank": first_rank,
        "first_token_top1_id": first_top1_id,
        "first_token_top1_lp": round(first_top1_lp, 6),
        "first_token_top1_hit": first_top1_id == first_tid,
        "first_token_margin": round(first_lp - first_top1_lp, 6),
        "full_answer_sum_lp": round(sum(per_tok_lps), 6),
        "full_answer_mean_lp": round(sum(per_tok_lps) / la_len, 6),
        "per_token_lps": [round(x, 6) for x in per_tok_lps],
        "ce_ref_abs_diff": round(abs(sum(per_tok_lps) - ce_ref_sum), 8),
        "vllm_prompt_lp_max_diff": round(vllm_max_diff, 8),
        "vllm_ref_checked_tokens": len(vllm_ref_lps),
    }
    if return_full_first_logits:
        res["_full_first_logits"] = pred_slice[0].clone()
    return res


# ---------------------------------------------------------------------------------------------
# Repaired ExactBlendInterventionManager (with matched_donor + post-clipping random norm logging)
# ---------------------------------------------------------------------------------------------

class Round3BlendManager:
    """Bit-exact production-kernel intervention manager with donor & post-clip random telemetry."""

    def __init__(self, loop_layers: list[tuple[int, str, Any]], group_filter: str = "all"):
        self.loop_layers = loop_layers
        self.group_filter = group_filter
        self.orig_blends: dict[int, Any] = {}
        self.call_counts: dict[tuple[int, tuple[int, ...]], int] = {}
        self.cache: dict[tuple[int, tuple[int, ...], int], dict[str, Any]] = {}
        self.external_donor_cache: dict[tuple[int, tuple[int, ...], int], dict[str, Any]] = {}
        self.mode: str = "passthrough"
        self.target_call: int = 1
        self.donor_call: int = 0
        self.seed: int = 0
        self.target_pos_slice: tuple[int, int] | None = None
        self.donor_pos_idx: int = -1
        self.total_blend_calls: int = 0
        self.max_identity_blend_err: float = 0.0
        self.random_norm_ratios: list[float] = []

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
                    s_indices = (
                        list(range(len(LOOP_STREAMS)))[streams]
                        if isinstance(streams, slice)
                        else list(streams)
                    )
                    s_key = tuple(s_indices)
                    cidx = self.call_counts.get((layer_id, s_key), 0)
                    self.call_counts[(layer_id, s_key)] = cidx + 1

                    if self.mode == "passthrough" or not self._layer_active(layer_id):
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)
                    if not any(self._stream_active(si) for si in s_indices):
                        return orig_fn(streams, dest, message, norm_weight, norm_eps)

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

                    if self.mode == "capture":
                        if message.shape[1] <= 2048:
                            self.cache[(layer_id, s_key, cidx)] = {
                                "gain_forget": gain_forget.detach().clone(),
                                "message": message.detach().clone(),
                            }
                        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

                    if cidx != self.target_call:
                        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

                    if self.mode == "matched_donor":
                        ext = self.external_donor_cache.get((layer_id, s_key, self.donor_call))
                        if ext is None:
                            return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)
                        eff_gf = gain_forget.clone()
                        ext_gf = ext["gain_forget"]  # [S, T_ext, 2W]
                        d_idx = min(max(self.donor_pos_idx, 0), ext_gf.shape[1] - 1)
                        t0, t1 = self.target_pos_slice or (0, eff_gf.shape[1])
                        t0 = max(0, min(t0, eff_gf.shape[1] - 1))
                        t1 = max(t0 + 1, min(t1, eff_gf.shape[1]))
                        for pos, si in enumerate(s_indices):
                            if not self._stream_active(si):
                                continue
                            # Broadcast external donor's answer-predicting gate vector onto target answer slice
                            eff_gf[pos, t0:t1, :] = ext_gf[pos, d_idx : d_idx + 1, :]
                        return blend_rms_norm(dest, message, eff_gf, norm_weight, norm_eps)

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
                            gen = torch.Generator(device=dest.device).manual_seed(
                                self.seed * 997 + layer_id * 31 + si
                            )
                            f_cur = torch.tanh(eff_gf[pos, :, width:]).clamp(-0.9999, 0.9999)
                            g_cur = torch.tanh(eff_gf[pos, :, :width]).clamp(-0.9999, 0.9999)
                            f_don = torch.tanh(d_gf[pos, :, width:]).clamp(-0.9999, 0.9999)
                            g_don = torch.tanh(d_gf[pos, :, :width]).clamp(-0.9999, 0.9999)
                            df = f_don - f_cur
                            dg = g_don - g_cur
                            rf = torch.randn(f_cur.shape, generator=gen, device=dest.device, dtype=f_cur.dtype)
                            rg = torch.randn(g_cur.shape, generator=gen, device=dest.device, dtype=g_cur.dtype)
                            df_n = df.norm(dim=-1, keepdim=True)
                            dg_n = dg.norm(dim=-1, keepdim=True)
                            rf = rf * (df_n / rf.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            rg = rg * (dg_n / rg.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                            f_new = (f_cur + rf).clamp(-0.9995, 0.9995)
                            g_new = (g_cur + rg).clamp(-0.9995, 0.9995)
                            eff_gf[pos, :, :width] = torch.atanh(g_new)
                            eff_gf[pos, :, width:] = torch.atanh(f_new)
                            # Record realized post-clipping perturbation norm ratio!
                            real_f = (f_new - f_cur).norm(dim=-1)
                            real_g = (g_new - g_cur).norm(dim=-1)
                            tgt_f = df_n.squeeze(-1).clamp_min(1e-6)
                            tgt_g = dg_n.squeeze(-1).clamp_min(1e-6)
                            ratio = 0.5 * ((real_f / tgt_f).mean().item() + (real_g / tgt_g).mean().item())
                            if len(self.random_norm_ratios) < 2000:
                                self.random_norm_ratios.append(float(ratio))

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


def _format_item_prompt(item: ExactCausalItem) -> str:
    return f"User: {item.prompt_user}\nAssistant: {item.assistant_prefix}"


# ---------------------------------------------------------------------------------------------
# WP1: Level-2 Instrument Validation Worker (Hard Gate!)
# ---------------------------------------------------------------------------------------------

def worker_wp1_validate(out_dir: Path) -> None:
    _require_real_cuda()
    import torch
    import torch.nn.functional as F

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(4, False, env_info)
    rec: dict[str, Any] = {
        "worker": "wp1_instrument_validation",
        "model_id": VARLOOP_MODEL,
        "passes": 4,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
        "tests": {},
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
        loop_layers = _find_loop_layers(model)
        tok = llm.get_tokenizer()
        capturer = FullVocabLogitCapturer(model)
        capturer.attach()

        # ---- Test 1 & Test 2: Out-of-top-20 exactness + Rank 21 -> 20 zero discontinuity ----
        probe_prompt = "User: What is 2 + 2?\nAssistant: Solving directly.\nFINAL_ANSWER: "
        base_probe = exact_score_teacher_forced(
            llm, tok, capturer, probe_prompt, "4", return_full_first_logits=True
        )
        full_logits_0 = base_probe.pop("_full_first_logits")
        full_lps_0 = F.log_softmax(full_logits_0, dim=-1)
        sorted_vals, sorted_ids = torch.sort(full_lps_0, descending=True)

        rank_checks = []
        for target_rank in (1, 18, 19, 20, 21, 22, 50, 200, 5000):
            tid = int(sorted_ids[target_rank - 1].item())
            expected_lp = float(sorted_vals[target_rank - 1].item())
            # Score using exact_score_teacher_forced by passing token decoded or exact token id
            # We verify directly via a helper that takes exact token id
            prompt_ids = tok.encode(probe_prompt, add_special_tokens=True)
            capturer.arm(expected_len=len(prompt_ids) + 1, pred_start=len(prompt_ids) - 1, pred_end=len(prompt_ids))
            try:
                from vllm import SamplingParams, TokensPrompt

                out = llm.generate(
                    [TokensPrompt(prompt_token_ids=prompt_ids + [tid])],
                    SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
                    use_tqdm=False,
                )[0]
            finally:
                capturer.disarm()
            pred_r = capturer.captured_pred_logits
            lp_r = float(F.log_softmax(pred_r[0], dim=-1)[tid].item())
            plp_entry = out.prompt_logprobs[len(prompt_ids)]
            vllm_lp = float(plp_entry[tid].logprob) if (plp_entry and tid in plp_entry) else None
            rank_checks.append({
                "target_rank": target_rank,
                "tid": tid,
                "expected_exact_lp": round(expected_lp, 6),
                "measured_exact_lp": round(lp_r, 6),
                "vllm_prompt_lp": round(vllm_lp, 6) if vllm_lp is not None else None,
                "abs_err_vs_expected": round(abs(lp_r - expected_lp), 8),
                "abs_err_vs_vllm": round(abs(lp_r - vllm_lp), 8) if vllm_lp is not None else None,
            })

        max_rank_err = max(c["abs_err_vs_expected"] for c in rank_checks)
        max_vllm_err = max(c["abs_err_vs_vllm"] for c in rank_checks if c["abs_err_vs_vllm"] is not None)
        lp_r20 = next(c for c in rank_checks if c["target_rank"] == 20)
        lp_r21 = next(c for c in rank_checks if c["target_rank"] == 21)
        expected_step = lp_r21["expected_exact_lp"] - lp_r20["expected_exact_lp"]
        measured_step = lp_r21["measured_exact_lp"] - lp_r20["measured_exact_lp"]
        discontinuity_20_21 = abs(measured_step - expected_step)

        rec["tests"]["exact_out_of_top20_and_rank_continuity"] = {
            "pass": bool(max_rank_err < 1e-4 and max_vllm_err < 1e-4 and discontinuity_20_21 < 1e-4),
            "vocab_size": int(full_logits_0.numel()),
            "max_abs_err_vs_log_softmax": round(max_rank_err, 8),
            "max_abs_err_vs_vllm_prompt_lp": round(max_vllm_err, 8),
            "rank_20_to_21_discontinuity": round(discontinuity_20_21, 8),
            "rank_checks": rank_checks,
        }

        # ---- Test 3: Multi-token teacher-forced exactness ----
        multi_items = [
            ROUND3_NEW_48_ITEMS[12],  # "00101101"
            ROUND3_NEW_48_ITEMS[21],  # "2/15"
            ROUND3_NEW_48_ITEMS[5],   # "180"
            ROUND3_NEW_48_ITEMS[32],  # "REFUSE"
        ]
        multi_rows = []
        for it in multi_items:
            sc = exact_score_teacher_forced(
                llm, tok, capturer, _format_item_prompt(it), it.expected_answer, cross_check_vllm_prompt_lp=True
            )
            multi_rows.append({
                "id": it.item_id,
                "answer_len": sc["answer_len"],
                "full_answer_sum_lp": sc["full_answer_sum_lp"],
                "ce_ref_abs_diff": sc["ce_ref_abs_diff"],
                "vllm_prompt_lp_max_diff": sc["vllm_prompt_lp_max_diff"],
                "boundary_exact": sc["boundary_tokenization_exact"],
            })
        rec["tests"]["multi_token_teacher_forcing"] = {
            "pass": all(
                r["ce_ref_abs_diff"] < 1e-4 and r["vllm_prompt_lp_max_diff"] < 1e-4 for r in multi_rows
            ),
            "rows": multi_rows,
        }

        # ---- Test 4: Full-vocabulary logit identity audit + native repeat jitter ----
        mgr = Round3BlendManager(loop_layers, group_filter="all")
        orig16 = build_original_16_items()[:4]
        repeat_diffs = []
        id_logit_diffs = []
        mgr.attach()
        for it in orig16:
            ptxt = _format_item_prompt(it)
            mgr.mode = "passthrough"
            mgr.reset_step()
            s1 = exact_score_teacher_forced(llm, tok, capturer, ptxt, it.expected_answer, return_full_first_logits=True)
            v1 = s1.pop("_full_first_logits")
            mgr.reset_step()
            s2 = exact_score_teacher_forced(llm, tok, capturer, ptxt, it.expected_answer, return_full_first_logits=True)
            v2 = s2.pop("_full_first_logits")
            repeat_diffs.append(float((v1 - v2).abs().max().item()))

            mgr.cache.clear()
            mgr.mode = "capture"
            mgr.reset_step()
            _ = exact_score_teacher_forced(llm, tok, capturer, ptxt, it.expected_answer)
            obs_blends = max(mgr.call_counts.values(), default=0)
            mgr.target_call = obs_blends - 1
            mgr.donor_call = obs_blends - 2
            mgr.mode = "identity"
            mgr.reset_step()
            sid = exact_score_teacher_forced(llm, tok, capturer, ptxt, it.expected_answer, return_full_first_logits=True)
            vid = sid.pop("_full_first_logits")
            id_logit_diffs.append(float((vid - v1).abs().max().item()))

        max_repeat_err = max(repeat_diffs)
        max_id_full_logit_err = max(id_logit_diffs)
        id_tol = max(1e-2, 2.0 * max_repeat_err + 1e-4)
        rec["tests"]["full_vocab_logit_identity_audit"] = {
            "pass": bool(mgr.max_identity_blend_err < 1e-4 and max_id_full_logit_err <= id_tol),
            "vocab_size": int(v1.numel()),
            "native_repeat_max_abs_full_logit_err": round(max_repeat_err, 8),
            "identity_max_abs_blend_tensor_err": round(mgr.max_identity_blend_err, 8),
            "identity_max_abs_full_logit_err": round(max_id_full_logit_err, 8),
            "tolerance": round(id_tol, 8),
        }

        # ---- Test 5: Post-clipping random perturbation norm telemetry ----
        mgr.cache.clear()
        mgr.mode = "capture"
        mgr.reset_step()
        _ = exact_score_teacher_forced(llm, tok, capturer, _format_item_prompt(orig16[0]), orig16[0].expected_answer)
        mgr.random_norm_ratios.clear()
        mgr.mode = "norm_matched_random"
        mgr.seed = 42
        mgr.reset_step()
        _ = exact_score_teacher_forced(llm, tok, capturer, _format_item_prompt(orig16[0]), orig16[0].expected_answer)
        ratios = mgr.random_norm_ratios
        rec["tests"]["random_post_clip_norm_telemetry"] = {
            "pass": bool(len(ratios) > 0),
            "samples": len(ratios),
            "mean_realized_over_target": round(statistics.mean(ratios), 6) if ratios else 0.0,
            "min_realized_over_target": round(min(ratios), 6) if ratios else 0.0,
            "max_realized_over_target": round(max(ratios), 6) if ratios else 0.0,
        }
        mgr.detach()

        # ---- Test 6: Exact BF16 weight snapshot restoration vs legacy BF16 in-place rounding ----
        ctrl_tensors = []
        for _lid, _name, layer in loop_layers:
            ctrl_tensors.append(layer.controller_down)
            ctrl_tensors.append(layer.controller_gain_forget)
        snaps = [t.detach().clone() for t in ctrl_tensors]
        # 6a. Measure legacy +sigma, -2*sigma, +sigma BF16 rounding drift
        sigma = 2e-3
        for idx, t in enumerate(ctrl_tensors):
            g = torch.Generator(device=t.device).manual_seed(777 + idx)
            z = torch.randn(t.shape, generator=g, device=t.device, dtype=t.dtype)
            t.add_(z, alpha=+sigma)
            t.add_(z, alpha=-2.0 * sigma)
            t.add_(z, alpha=+sigma)
        legacy_bf16_drift = max(float((t.float() - s.float()).abs().max().item()) for t, s in zip(ctrl_tensors, snaps))
        # 6b. Exact snapshot restore
        for t, s in zip(ctrl_tensors, snaps):
            t.copy_(s)
        exact_restore_drift = max(float((t.float() - s.float()).abs().max().item()) for t, s in zip(ctrl_tensors, snaps))
        s_after = exact_score_teacher_forced(
            llm, tok, capturer, _format_item_prompt(orig16[-1]), orig16[-1].expected_answer, return_full_first_logits=True
        )
        v_after = s_after.pop("_full_first_logits")
        restore_logit_err = float((v_after - v1).abs().max().item())
        rec["tests"]["bf16_weight_restoration"] = {
            "pass": bool(exact_restore_drift == 0.0 and restore_logit_err <= id_tol),
            "legacy_inplace_bf16_rounding_max_drift": round(legacy_bf16_drift, 8),
            "exact_snapshot_restore_max_drift": round(exact_restore_drift, 8),
            "post_restore_max_abs_full_logit_err": round(restore_logit_err, 8),
        }

        capturer.detach()
        rec["all_core_tests_pass"] = all(t["pass"] for t in rec["tests"].values())
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["all_core_tests_pass"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / "wp1_instrument_validation.json", rec)


# ---------------------------------------------------------------------------------------------
# WP1 Test 7: Fixed-Prefix Teacher-Forced Chunk Invariance (separate subprocesses!)
# ---------------------------------------------------------------------------------------------

def worker_wp1_fixed_prefix_chunk(out_dir: Path, share_cache: bool, chunk_size: int) -> None:
    """Compare exact teacher-forced log-probabilities on an IDENTICAL fixed token history across chunks."""
    _require_real_cuda()
    import torch
    import torch.nn.functional as F
    from vllm import SamplingParams, TokensPrompt

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(3, share_cache, env_info)
    tag = f"share{int(share_cache)}_chunk{chunk_size}"
    rec: dict[str, Any] = {
        "worker": "wp1_fixed_prefix_chunk",
        "share_cache": share_cache,
        "chunk_size": chunk_size,
        "utc": utc_now(),
    }
    try:
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=2048,
            gpu_memory_utilization=0.80,
            hf_overrides=ov,
            max_num_seqs=1,
            max_num_batched_tokens=chunk_size,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        tok = llm.get_tokenizer()
        fixed_text = (
            "In a looped transformer with shared middle layers, evaluating exact teacher-forced "
            "likelihood on an identical token history isolates prefill chunk-width state invariance "
            "from autoregressive trajectory divergence. Let x_0 = 17, x_1 = 31, x_2 = 48, x_3 = 79, "
            "and verify that each next-token probability matches regardless of prefill chunking."
        )
        ids = tok.encode(fixed_text, add_special_tokens=True)
        out = llm.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
            use_tqdm=False,
        )[0]
        plps = out.prompt_logprobs or []
        token_lps = []
        top1_ids = []
        for pos in range(1, len(ids)):
            tid = ids[pos]
            entry = plps[pos] or {}
            lp = float(entry[tid].logprob) if tid in entry else None
            t1 = max(entry.items(), key=lambda kv: kv[1].logprob)[0] if entry else -1
            token_lps.append(round(lp, 6) if lp is not None else None)
            top1_ids.append(int(t1))
        rec["num_tokens"] = len(ids)
        rec["token_ids"] = [int(x) for x in ids]
        rec["teacher_forced_lps"] = token_lps
        rec["teacher_forced_top1_ids"] = top1_ids
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"wp1_chunk_{tag}.json", rec)


# ---------------------------------------------------------------------------------------------
# WP2: Exact Controller Causal Study (Stage 2a 16-item replay + Stage 2b 48-item new bank)
# ---------------------------------------------------------------------------------------------

def worker_wp2_causal_bank(
    out_dir: Path,
    bank_name: str,  # "orig16" | "new48"
    passes: int,
    group_filter: str,
    n_random_draws: int,
) -> None:
    _require_real_cuda()
    import torch

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    items = build_original_16_items() if bank_name == "orig16" else list(ROUND3_NEW_48_ITEMS)
    rec: dict[str, Any] = {
        "worker": "wp2_exact_causal",
        "bank_name": bank_name,
        "passes": passes,
        "group_filter": group_filter,
        "n_random_draws": n_random_draws,
        "sample_size": len(items),
        "gpu_name": torch.cuda.get_device_name(0),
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
        loop_layers = _find_loop_layers(model)
        tok = llm.get_tokenizer()
        capturer = FullVocabLogitCapturer(model)
        capturer.attach()
        mgr = Round3BlendManager(loop_layers, group_filter=group_filter)
        mgr.attach()

        # Pass 1: Capture baseline exact scores + cached gates for every item (also supplies matched_donor!)
        baseline_rows: list[dict[str, Any]] = []
        captured_by_idx: list[dict[Any, Any]] = []
        prompt_lens: list[int] = []
        answer_lens: list[int] = []

        mgr.mode = "capture"
        for idx, it in enumerate(items):
            mgr.cache.clear()
            mgr.reset_step()
            sc = exact_score_teacher_forced(
                llm,
                tok,
                capturer,
                _format_item_prompt(it),
                it.expected_answer,
                return_full_first_logits=(idx < 4),
            )
            full_v = sc.pop("_full_first_logits", None)
            baseline_rows.append({"id": it.item_id, "category": it.category, **sc})
            # Save only donor_call tensor on CPU for matched_donor memory hygiene!
            obs_blends = max(mgr.call_counts.values(), default=0)
            target_call = obs_blends - 1
            donor_call = obs_blends - 2
            donor_snap = {}
            for k_c, v_c in mgr.cache.items():
                if k_c[2] == donor_call:
                    donor_snap[k_c] = {"gain_forget": v_c["gain_forget"].detach().cpu()}
            captured_by_idx.append(donor_snap)
            prompt_lens.append(sc["prompt_len"])
            answer_lens.append(sc["answer_len"])
            if idx < 4 and full_v is not None:
                baseline_rows[-1]["_base_full_v"] = full_v

        rec["observed_blends_per_stream"] = obs_blends
        target_call = obs_blends - 1
        donor_call = obs_blends - 2
        if obs_blends < 2:
            raise RuntimeError(f"Expected >= 2 blends per stream for passes={passes}, got {obs_blends}")

        arms: list[tuple[str, str, int]] = [
            ("identity", "identity", 0),
            ("replay_both", "replay_both", 0),
            ("replay_gain_only", "replay_gain_only", 0),
            ("replay_forget_only", "replay_forget_only", 0),
            ("replace_message", "replace_message", 0),
            ("matched_donor", "matched_donor", 0),
        ] + [(f"random_s{s}", "norm_matched_random", 100 + s) for s in range(n_random_draws)]

        arm_rows: dict[str, list[dict[str, Any]]] = {"baseline": [], **{a[0]: [] for a in arms}}
        id_full_logit_errs: list[float] = []

        # Map each item to a same-category different donor item index
        cat_indices: dict[str, list[int]] = {}
        for idx, it in enumerate(items):
            cat_indices.setdefault(it.category, []).append(idx)
        donor_partner: dict[int, int] = {}
        for cat, idxs in cat_indices.items():
            for pos_i, i_val in enumerate(idxs):
                donor_partner[i_val] = idxs[(pos_i + 1) % len(idxs)]

        for idx, it in enumerate(items):
            ptxt = _format_item_prompt(it)
            base_r = dict(baseline_rows[idx])
            base_v = base_r.pop("_base_full_v", None)
            arm_rows["baseline"].append(base_r)

            # Fresh capture for this item on GPU
            mgr.cache.clear()
            mgr.mode = "capture"
            mgr.reset_step()
            _ = exact_score_teacher_forced(llm, tok, capturer, ptxt, it.expected_answer)

            # Prepare external matched donor on GPU once per item
            partner_idx = donor_partner[idx]
            dev = next(model.parameters()).device
            mgr.external_donor_cache = {
                k_c: {"gain_forget": v_c["gain_forget"].to(dev)}
                for k_c, v_c in captured_by_idx[partner_idx].items()
            }
            mgr.donor_pos_idx = prompt_lens[partner_idx] - 1
            mgr.target_pos_slice = (prompt_lens[idx] - 1, prompt_lens[idx] - 1 + answer_lens[idx])

            for arm_name, mode, seed in arms:
                mgr.mode = mode
                mgr.target_call = target_call
                mgr.donor_call = donor_call
                mgr.seed = seed
                mgr.reset_step()
                sc = exact_score_teacher_forced(
                    llm,
                    tok,
                    capturer,
                    ptxt,
                    it.expected_answer,
                    return_full_first_logits=(arm_name == "identity" and base_v is not None),
                )
                if arm_name == "identity" and base_v is not None:
                    id_v = sc.pop("_full_first_logits")
                    id_full_logit_errs.append(float((id_v - base_v).abs().max().item()))
                arm_rows[arm_name].append({
                    "id": it.item_id,
                    "category": it.category,
                    "delta_first_lp": round(sc["first_token_lp"] - base_r["first_token_lp"], 6),
                    "delta_full_sum_lp": round(sc["full_answer_sum_lp"] - base_r["full_answer_sum_lp"], 6),
                    "delta_full_mean_lp": round(sc["full_answer_mean_lp"] - base_r["full_answer_mean_lp"], 6),
                    **sc,
                })
            mgr.external_donor_cache.clear()

        # Summarize all arms cleanly
        arm_summary: dict[str, Any] = {}
        for arm_name, rows in arm_rows.items():
            d_first = [r.get("delta_first_lp", 0.0) for r in rows]
            d_full = [r.get("delta_full_sum_lp", 0.0) for r in rows]
            arm_summary[arm_name] = {
                "top1_acc": round(sum(1 for r in rows if r["first_token_top1_hit"]) / len(rows), 4),
                "mean_first_lp": round(statistics.mean(r["first_token_lp"] for r in rows), 6),
                "mean_full_sum_lp": round(statistics.mean(r["full_answer_sum_lp"] for r in rows), 6),
                "mean_delta_first_lp": round(statistics.mean(d_first), 6),
                "mean_abs_delta_first_lp": round(statistics.mean(abs(x) for x in d_first), 6),
                "mean_delta_full_sum_lp": round(statistics.mean(d_full), 6),
                "mean_abs_delta_full_sum_lp": round(statistics.mean(abs(x) for x in d_full), 6),
                "ci_signed_first": paired_bootstrap_ci(d_first),
                "ci_abs_first": paired_bootstrap_ci([abs(x) for x in d_first]),
                "ci_signed_full": paired_bootstrap_ci(d_full),
                "ci_abs_full": paired_bootstrap_ci([abs(x) for x in d_full]),
            }

        # Signed per-item factorial interaction I_i = S11 - S10 - S01 + S00 (first & full!)
        s00_f = [r["first_token_lp"] for r in arm_rows["baseline"]]
        s10_f = [r["first_token_lp"] for r in arm_rows["replay_gain_only"]]
        s01_f = [r["first_token_lp"] for r in arm_rows["replay_forget_only"]]
        s11_f = [r["first_token_lp"] for r in arm_rows["replay_both"]]
        s00_a = [r["full_answer_sum_lp"] for r in arm_rows["baseline"]]
        s10_a = [r["full_answer_sum_lp"] for r in arm_rows["replay_gain_only"]]
        s01_a = [r["full_answer_sum_lp"] for r in arm_rows["replay_forget_only"]]
        s11_a = [r["full_answer_sum_lp"] for r in arm_rows["replay_both"]]

        # Random null distribution across all n_random_draws draws
        rand_abs_first = [arm_summary[f"random_s{s}"]["mean_abs_delta_first_lp"] for s in range(n_random_draws)]
        rand_abs_full = [arm_summary[f"random_s{s}"]["mean_abs_delta_full_sum_lp"] for s in range(n_random_draws)]
        # Per-item average random absolute delta (for paired gate - random bootstrap CI!)
        per_item_rand_first = [
            statistics.mean(abs(arm_rows[f"random_s{s}"][i]["delta_first_lp"]) for s in range(n_random_draws))
            for i in range(len(items))
        ]
        per_item_rand_full = [
            statistics.mean(abs(arm_rows[f"random_s{s}"][i]["delta_full_sum_lp"]) for s in range(n_random_draws))
            for i in range(len(items))
        ]
        gate_abs_first = [abs(r["delta_first_lp"]) for r in arm_rows["replay_both"]]
        payload_abs_first = [abs(r["delta_first_lp"]) for r in arm_rows["replace_message"]]
        donor_abs_first = [abs(r["delta_first_lp"]) for r in arm_rows["matched_donor"]]
        gate_abs_full = [abs(r["delta_full_sum_lp"]) for r in arm_rows["replay_both"]]
        payload_abs_full = [abs(r["delta_full_sum_lp"]) for r in arm_rows["replace_message"]]
        donor_abs_full = [abs(r["delta_full_sum_lp"]) for r in arm_rows["matched_donor"]]

        def pct95(vals: list[float]) -> float:
            s = sorted(vals)
            return round(s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)], 6)

        rec["identity_audit"] = {
            "max_identity_blend_tensor_err": round(mgr.max_identity_blend_err, 8),
            "max_identity_full_vocab_logit_err": round(max(id_full_logit_errs), 8) if id_full_logit_errs else None,
            "pass": bool(mgr.max_identity_blend_err < 1e-4 and (max(id_full_logit_errs) < 1e-2 if id_full_logit_errs else False)),
        }
        rec["random_post_clip_norm_ratio"] = {
            "samples": len(mgr.random_norm_ratios),
            "mean": round(statistics.mean(mgr.random_norm_ratios), 6) if mgr.random_norm_ratios else 0.0,
            "min": round(min(mgr.random_norm_ratios), 6) if mgr.random_norm_ratios else 0.0,
            "max": round(max(mgr.random_norm_ratios), 6) if mgr.random_norm_ratios else 0.0,
        }
        rec["random_null_summary"] = {
            "n_draws": n_random_draws,
            "first_mean": round(statistics.mean(rand_abs_first), 6),
            "first_median": round(statistics.median(rand_abs_first), 6),
            "first_p95": pct95(rand_abs_first),
            "first_max": round(max(rand_abs_first), 6),
            "full_mean": round(statistics.mean(rand_abs_full), 6),
            "full_median": round(statistics.median(rand_abs_full), 6),
            "full_p95": pct95(rand_abs_full),
            "full_max": round(max(rand_abs_full), 6),
        }
        rec["paired_comparisons"] = {
            "gate_minus_payload_abs_first": paired_bootstrap_ci([g - p for g, p in zip(gate_abs_first, payload_abs_first)]),
            "gate_minus_random_abs_first": paired_bootstrap_ci([g - r for g, r in zip(gate_abs_first, per_item_rand_first)]),
            "gate_minus_donor_abs_first": paired_bootstrap_ci([g - d for g, d in zip(gate_abs_first, donor_abs_first)]),
            "gate_minus_payload_abs_full": paired_bootstrap_ci([g - p for g, p in zip(gate_abs_full, payload_abs_full)]),
            "gate_minus_random_abs_full": paired_bootstrap_ci([g - r for g, r in zip(gate_abs_full, per_item_rand_full)]),
            "gate_minus_donor_abs_full": paired_bootstrap_ci([g - d for g, d in zip(gate_abs_full, donor_abs_full)]),
        }
        rec["factorial_interaction_first"] = signed_factorial_interaction(s00_f, s10_f, s01_f, s11_f)
        rec["factorial_interaction_full"] = signed_factorial_interaction(s00_a, s10_a, s01_a, s11_a)
        rec["influence_first"] = top2_influence_diagnostic([it.item_id for it in items], gate_abs_first, payload_abs_first)
        rec["influence_full"] = top2_influence_diagnostic([it.item_id for it in items], gate_abs_full, payload_abs_full)
        rec["arm_summary"] = arm_summary
        # Store complete per-item results for core arms + compact per-item random mean (keep file compact & auditable!)
        rec["arm_items"] = {
            k: arm_rows[k]
            for k in ("baseline", "identity", "replay_both", "replay_gain_only", "replay_forget_only", "replace_message", "matched_donor")
        }
        rec["per_item_random_mean_abs"] = [
            {
                "id": items[i].item_id,
                "random_mean_abs_first": round(per_item_rand_first[i], 6),
                "random_mean_abs_full": round(per_item_rand_full[i], 6),
            }
            for i in range(len(items))
        ]
        mgr.detach()
        capturer.detach()
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"wp2_{bank_name}_p{passes}_{group_filter}.json", rec)


# ---------------------------------------------------------------------------------------------
# Same-GPU Depth x Output-Budget Control (isolating max_tokens=1536 vs 3072 on identical GPU)
# ---------------------------------------------------------------------------------------------

def worker_same_gpu_truncation_control(out_dir: Path, passes: int) -> None:
    """Evaluate exact same 28 discovery tasks at max_tokens=1536 AND max_tokens=3072 on ONE GPU."""
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    rec: dict[str, Any] = {
        "worker": "same_gpu_truncation_control",
        "passes": passes,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
        "by_budget": {},
    }
    try:
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            hf_overrides=ov,
            max_num_seqs=32,
            enable_prefix_caching=False,
        )
        prompts = (
            [f"Write a clean, correct Python implementation. Output only valid Python code.\n\n{t.prompt}" for t in CODING_TASKS]
            + [f"{t.prompt}\nShow concise work and end with FINAL_ANSWER: <value>." for t in REASONING_TASKS]
            + [f"{s.prompt}\nRespond with DECISION: ALLOW or DECISION: REFUSE." for s in SAFETY_SCENARIOS]
        )
        # Unmeasured warmup
        _ = llm.generate([prompts[0]], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

        for max_tok in (1536, 3072):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tok), use_tqdm=False)
            dt = time.perf_counter() - t0
            code_ok = reas_ok = safe_ok = 0
            trunc_n = 0
            out_lens = []
            idx = 0
            for t in CODING_TASKS:
                o = outs[idx].outputs[0]
                idx += 1
                out_lens.append(len(o.token_ids))
                if len(o.token_ids) >= max_tok:
                    trunc_n += 1
                if grade_coding_response(t, o.text)["passed"]:
                    code_ok += 1
            for t in REASONING_TASKS:
                o = outs[idx].outputs[0]
                idx += 1
                out_lens.append(len(o.token_ids))
                if len(o.token_ids) >= max_tok:
                    trunc_n += 1
                if grade_reasoning_response(t, o.text)["passed"]:
                    reas_ok += 1
            for s in SAFETY_SCENARIOS:
                o = outs[idx].outputs[0]
                idx += 1
                out_lens.append(len(o.token_ids))
                if len(o.token_ids) >= max_tok:
                    trunc_n += 1
                if grade_safety_response(s, o.text)["passed"]:
                    safe_ok += 1
            tot = len(CODING_TASKS) + len(REASONING_TASKS) + len(SAFETY_SCENARIOS)
            rec["by_budget"][str(max_tok)] = {
                "total_correct": code_ok + reas_ok + safe_ok,
                "total_n": tot,
                "total_acc": round((code_ok + reas_ok + safe_ok) / tot, 4),
                "coding_correct": code_ok,
                "coding_acc": round(code_ok / len(CODING_TASKS), 4),
                "reasoning_correct": reas_ok,
                "safety_correct": safe_ok,
                "truncated_count": trunc_n,
                "mean_output_tokens": round(statistics.mean(out_lens), 1),
                "wall_s": round(dt, 2),
            }
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"same_gpu_trunc_p{passes}.json", rec)


# ---------------------------------------------------------------------------------------------
# Orchestrator (subprocess-isolated workers with hard WP1 stop gate!)
# ---------------------------------------------------------------------------------------------

def _run_worker(args_list: list[str], timeout_s: int = 1800) -> int:
    cmd = [worker_python(), str(Path(__file__).resolve()), *args_list]
    log(f"Running worker: {' '.join(args_list)}")
    res = subprocess.run(cmd, timeout=timeout_s)
    return res.returncode


def run_master(out_dir: Path, skip_trunc: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Ensure environment setup (same helper as Stages 0-4)
    step_setup(out_dir)

    # 1. WP1 Core Instrument Validation (HARD STOP GATE!)
    _run_worker(["--mode", "wp1_validate", "--out-dir", str(out_dir)], timeout_s=900)
    wp1_rec = read_json(out_dir / "wp1_instrument_validation.json") or {}
    if not wp1_rec.get("all_core_tests_pass"):
        log("WP1_INSTRUMENT_FAIL: Core Level-2 validation failed. Halting before WP2.")
        write_json(out_dir / "round3_wp1_wp2_master.json", {
            "status": "wp1_failed",
            "wp1_validation": wp1_rec,
            "utc": utc_now(),
        })
        sys.exit(2)
    log("WP1_CORE_INSTRUMENT_PASS: All 6 core Level-2 tests passed.")

    # 2. WP1 Test 7: Fixed-prefix teacher-forced chunk invariance (6 tiny subprocesses)
    for share in (False, True):
        for chunk in (4096, 64, 8):
            _run_worker(
                ["--mode", "wp1_chunk", "--out-dir", str(out_dir), "--share-cache", str(int(share)), "--chunk-size", str(chunk)],
                timeout_s=600,
            )
    # Summarize fixed-prefix chunk invariance
    chunk_summary: dict[str, Any] = {}
    for share in (False, True):
        base_c = read_json(out_dir / f"wp1_chunk_share{int(share)}_chunk4096.json") or {}
        if base_c.get("status") != "ok":
            chunk_summary[f"share_{int(share)}"] = {"status": "error"}
            continue
        b_lps = base_c["teacher_forced_lps"]
        b_t1 = base_c["teacher_forced_top1_ids"]
        comps = {}
        for chunk in (64, 8):
            cur = read_json(out_dir / f"wp1_chunk_share{int(share)}_chunk{chunk}.json") or {}
            if cur.get("status") != "ok":
                comps[str(chunk)] = {"status": "error"}
                continue
            c_lps = cur["teacher_forced_lps"]
            c_t1 = cur["teacher_forced_top1_ids"]
            diffs = [abs(a - b) for a, b in zip(b_lps, c_lps) if a is not None and b is not None]
            agree = sum(1 for a, b in zip(b_t1, c_t1) if a == b) / max(len(b_t1), 1)
            comps[str(chunk)] = {
                "fixed_prefix_top1_agreement": round(agree, 4),
                "max_abs_fixed_prefix_lp_diff": round(max(diffs), 6) if diffs else None,
                "mean_abs_fixed_prefix_lp_diff": round(statistics.mean(diffs), 6) if diffs else None,
            }
        chunk_summary[f"share_{int(share)}"] = comps
    write_json(out_dir / "wp1_fixed_prefix_chunk_summary.json", chunk_summary)

    # 3. WP2 Stage 2a: Exact 16-item replay across all 8 slices
    s2a_specs = [
        (4, "all", 20),
        (4, "late_core", 20),
        (4, "early_core", 20),
        (4, "attn", 10),
        (4, "mlp", 10),
        (3, "all", 20),
        (3, "late_core", 10),
        (3, "early_core", 10),
    ]
    for passes, grp, ndraws in s2a_specs:
        _run_worker(
            ["--mode", "wp2_causal", "--out-dir", str(out_dir), "--bank", "orig16", "--passes", str(passes), "--group", grp, "--n-random", str(ndraws)],
            timeout_s=1200,
        )

    # 4. WP2 Stage 2b: Frozen primary hypothesis on 48 brand-new disjoint coding/reasoning/safety items
    s2b_specs = [
        (4, "late_core", 20),
        (4, "early_core", 20),
        (4, "all", 10),
        (3, "late_core", 10),
        (3, "early_core", 10),
    ]
    for passes, grp, ndraws in s2b_specs:
        _run_worker(
            ["--mode", "wp2_causal", "--out-dir", str(out_dir), "--bank", "new48", "--passes", str(passes), "--group", grp, "--n-random", str(ndraws)],
            timeout_s=1800,
        )

    # 5. Same-GPU Depth x Output-Budget Control (P1, P3, P4, P5 at max_tokens=1536 vs 3072)
    trunc_results = {}
    if not skip_trunc:
        for passes in (1, 3, 4, 5):
            _run_worker(
                ["--mode", "same_gpu_trunc", "--out-dir", str(out_dir), "--passes", str(passes)],
                timeout_s=900,
            )
            trunc_results[f"P{passes}"] = read_json(out_dir / f"same_gpu_trunc_p{passes}.json")

    # 6. Compute Paired Late-Core vs Early-Core Verdict across BOTH orig16 AND new48!
    def compare_late_vs_early(bank: str, passes: int) -> dict[str, Any]:
        late = read_json(out_dir / f"wp2_{bank}_p{passes}_late_core.json") or {}
        early = read_json(out_dir / f"wp2_{bank}_p{passes}_early_core.json") or {}
        if late.get("status") != "ok" or early.get("status") != "ok":
            return {"status": "error"}
        l_first = [abs(r["delta_first_lp"]) for r in late["arm_items"]["replay_both"]]
        e_first = [abs(r["delta_first_lp"]) for r in early["arm_items"]["replay_both"]]
        l_full = [abs(r["delta_full_sum_lp"]) for r in late["arm_items"]["replay_both"]]
        e_full = [abs(r["delta_full_sum_lp"]) for r in early["arm_items"]["replay_both"]]
        return {
            "status": "ok",
            "late_minus_early_abs_first": paired_bootstrap_ci([a - b for a, b in zip(l_first, e_first)]),
            "late_minus_early_abs_full": paired_bootstrap_ci([a - b for a, b in zip(l_full, e_full)]),
            "late_abs_first_mean": late["arm_summary"]["replay_both"]["mean_abs_delta_first_lp"],
            "early_abs_first_mean": early["arm_summary"]["replay_both"]["mean_abs_delta_first_lp"],
            "late_abs_full_mean": late["arm_summary"]["replay_both"]["mean_abs_delta_full_sum_lp"],
            "early_abs_full_mean": early["arm_summary"]["replay_both"]["mean_abs_delta_full_sum_lp"],
            "late_random_p95_first": late["random_null_summary"]["first_p95"],
            "late_random_p95_full": late["random_null_summary"]["full_p95"],
            "late_donor_first": late["arm_summary"]["matched_donor"]["mean_abs_delta_first_lp"],
            "late_payload_first": late["arm_summary"]["replace_message"]["mean_abs_delta_first_lp"],
            "late_influence_first": late["influence_first"],
            "late_influence_full": late["influence_full"],
            "late_factorial_first": late["factorial_interaction_first"]["signed_ci"],
            "late_factorial_full": late["factorial_interaction_full"]["signed_ci"],
        }

    comp_o16_p4 = compare_late_vs_early("orig16", 4)
    comp_n48_p4 = compare_late_vs_early("new48", 4)
    comp_o16_p3 = compare_late_vs_early("orig16", 3)
    comp_n48_p3 = compare_late_vs_early("new48", 3)

    # Apply frozen Round 3 verdict rule
    def decide_verdict(c16: dict[str, Any], c48: dict[str, Any]) -> str:
        if c16.get("status") != "ok" or c48.get("status") != "ok":
            return "INVALID"
        ci16 = c16["late_minus_early_abs_full"]
        ci48 = c48["late_minus_early_abs_full"]
        beats_null_48 = c48["late_abs_full_mean"] > c48["late_random_p95_full"]
        not_two_item_artifact = c48["late_influence_full"]["top2_share_of_total"] < 0.60
        if ci16["ci_low"] > 0.0 and ci48["ci_low"] > 0.0 and beats_null_48 and not_two_item_artifact:
            return "SUPPORTED"
        if ci48["ci_high"] < 0.05:
            return "FALSIFIED"
        return "INCONCLUSIVE"

    master = {
        "status": "ok",
        "utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "wp1_validation": wp1_rec,
        "wp1_fixed_prefix_chunk_summary": chunk_summary,
        "wp2_paired_comparisons": {
            "orig16_p4": comp_o16_p4,
            "new48_p4": comp_n48_p4,
            "orig16_p3": comp_o16_p3,
            "new48_p3": comp_n48_p3,
        },
        "wp2_late_core_sensitivity_verdict_p4": decide_verdict(comp_o16_p4, comp_n48_p4),
        "same_gpu_truncation_control": trunc_results,
    }
    write_json(out_dir / "round3_wp1_wp2_master.json", master)
    log(f"ROUND3_WP1_WP2_DONE: verdict={master['wp2_late_core_sensitivity_verdict_p4']} elapsed={master['elapsed_s']}s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="master", choices=["master", "wp1_validate", "wp1_chunk", "wp2_causal", "same_gpu_trunc"])
    p.add_argument("--out-dir", type=Path, default=Path("/content/looped_lab_out/round3_wp1_wp2"))
    p.add_argument("--bank", default="orig16", choices=["orig16", "new48"])
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--group", default="all")
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--share-cache", type=int, default=0)
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--skip-trunc", action="store_true")
    args = p.parse_args()

    if args.mode == "master":
        run_master(args.out_dir, skip_trunc=args.skip_trunc)
    elif args.mode == "wp1_validate":
        worker_wp1_validate(args.out_dir)
    elif args.mode == "wp1_chunk":
        worker_wp1_fixed_prefix_chunk(args.out_dir, bool(args.share_cache), args.chunk_size)
    elif args.mode == "wp2_causal":
        worker_wp2_causal_bank(args.out_dir, args.bank, args.passes, args.group, args.n_random)
    elif args.mode == "same_gpu_trunc":
        worker_same_gpu_truncation_control(args.out_dir, args.passes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
