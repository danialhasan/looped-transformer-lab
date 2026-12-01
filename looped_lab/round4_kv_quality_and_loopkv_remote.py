"""Round 4 Option B2: Exact 200,058-Vocab FP8 KV Quality Audit & LoopKV-Style Selective Cross-Pass Sensitivity.

Runs on live NVIDIA RTX PRO 6000 Blackwell (SM 12.0, G4) using our WP1-verified exact 200,058-vocab
log_softmax scorer (zero top-20 cliff!) and locked generative coding/reasoning/safety benchmarks:
  1. Inkling-2-Mini (PR #69181 enabled) BF16 KV vs FP8 KV:
     - Exact 200,058-vocab teacher-forced likelihoods across all 48 disjoint new48 prompts
       (16 coding, 16 reasoning, 16 safety) with paired bootstrap 95% CIs per domain!
     - Generative accuracy on the n=28 suite (12 coding, 8 reasoning, 8 safety, max_tokens=2048)
       with DSpark k=7 to resolve Paper v2.0's underpowered p=0.5 FP8 coding observation!
  2. TML-d24-varloop-research (P=3) LoopKV-Style Selective Cross-Pass KV Profiling:
     - Exact 200,058-vocab likelihoods on new48 across 5 KV policies:
         (a) unshared_bf16 (baseline)
         (b) unshared_fp8 (uniform FP8 KV quantization)
         (c) selective_global_only_bf16 (share global layers across passes, keep SWA per-pass)
         (d) selective_sw_only_bf16 (share SWA layers across passes, keep global per-pass)
         (e) all_shared_bf16 (share all attention layers across passes)
     - Directly measures exact likelihood damage per domain vs KV block savings, testing whether
       uniform FP8 KV or LoopKV-style selective pass reuse dominates on a hybrid SWA+Global+SConv model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.architecture import _require_real_cuda  # noqa: E402
from looped_lab.benchmarks import (  # noqa: E402
    CODING_TASKS,
    REASONING_TASKS,
    SAFETY_SCENARIOS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.round3_benchmarks import ROUND3_NEW_48_ITEMS, paired_bootstrap_ci  # noqa: E402
from looped_lab.round3_wp1_wp2_remote import FullVocabLogitCapturer, exact_score_teacher_forced  # noqa: E402
from looped_lab.round3_wp3_allocator_remote import set_pr69181_patch_state  # noqa: E402
from looped_lab.stage4_confirmation_remote import _install_selective_kv_patch  # noqa: E402
from looped_lab.stage0_remote import (  # noqa: E402
    INKLING_MODEL,
    VARLOOP_MODEL,
    log,
    read_json,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


def _apply_selective_kv_topology(model_id: str, topology: str) -> dict[str, Any]:
    """Return hf_overrides for TML-d24-varloop-research selective cross-pass KV topologies."""
    if topology == "unshared":
        return {"text_config": {"loop_num_passes": 3, "loop_share_cache": False}}
    if topology == "all_shared":
        return {"text_config": {"loop_num_passes": 3, "loop_share_cache": True}}
    # Selective global-only or SW-only: inspect model's attention pass_caches after load!
    return {"text_config": {"loop_num_passes": 3, "loop_share_cache": False}}


class ChunkedFullVocabCapturer:
    """Chunk-aware exact full-vocabulary logit capturer (works for both 1-shot and chunked prefill).

    With max_num_seqs=1 and max_num_batched_tokens < T, vLLM feeds contiguous prompt chunks
    summing to expected_len; concatenating chunk hidden states lets exact_score_teacher_forced
    compute exact 200,058-vocab log_softmax while genuinely reading cached KV across chunks.
    """

    def __init__(self, model: Any):
        self.model = model
        self.orig_forward: Any = None
        self.active: bool = False
        self.expected_len: int = 0
        self.pred_start: int = 0
        self.pred_end: int = 0
        self.chunks: list[Any] = []
        self.seen_len: int = 0
        self.captured_pred_logits: Any = None

    def attach(self) -> None:
        if self.orig_forward is not None:
            return
        import torch

        orig = self.model.forward
        self.orig_forward = orig

        def wrapped_forward(*args, **kwargs):
            out = orig(*args, **kwargs)
            if self.active and self.captured_pred_logits is None:
                hs = out[0] if isinstance(out, tuple) else out
                if hs is not None and hs.ndim == 2 and hs.shape[0] > 0:
                    self.chunks.append(hs.detach())
                    self.seen_len += int(hs.shape[0])
                    if self.seen_len >= self.expected_len and self.seen_len >= self.pred_end:
                        full_hs = torch.cat(self.chunks, dim=0)
                        pred_hs = full_hs[self.pred_start : self.pred_end]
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
        self.chunks = []
        self.seen_len = 0
        self.expected_len = expected_len
        self.pred_start = pred_start
        self.pred_end = pred_end
        self.active = True

    def disarm(self) -> None:
        self.active = False


def worker_exact_kv_policy(
    out_dir: Path,
    arm_tag: str,
    model_id: str,
    kv_cache_dtype: str,
    topology: str,
    pr69181: bool,
    max_num_batched_tokens: int = 16,
) -> None:
    """Score all 48 disjoint new48 prompts with exact 200,058-vocab log_softmax under a KV policy.

    Uses max_num_batched_tokens=16 by default so every 45-100 token prompt spans multiple chunks and
    answer prediction genuinely reads cached KV (exposing real FP8 quantization and cross-pass
    final-loop KV-sharing effects rather than bypassing KV cache in a single-chunk prefill).
    """
    _require_real_cuda()
    import torch
    from vllm import LLM

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if pr69181:
        set_pr69181_patch_state(True)
    else:
        set_pr69181_patch_state(False)

    rec: dict[str, Any] = {
        "worker": "r4_exact_kv_policy",
        "arm_tag": arm_tag,
        "model_id": model_id,
        "kv_cache_dtype": kv_cache_dtype,
        "topology": topology,
        "pr69181": pr69181,
        "max_num_batched_tokens": max_num_batched_tokens,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        sm_major, _ = torch.cuda.get_device_capability(0)
        if kv_cache_dtype == "fp8" and sm_major < 9:
            rec["status"] = "skipped_sm_lt_9"
            rec["note"] = f"vLLM Inkling2 restricts kv_cache_dtype='fp8' to SM90+ (found SM{sm_major}x)."
            write_json(out_dir / f"r4_exact_{arm_tag}.json", rec)
            return
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "trust_remote_code": True,
            "max_model_len": 4096,
            "max_num_batched_tokens": max_num_batched_tokens,
            "gpu_memory_utilization": 0.85,
            "kv_cache_dtype": kv_cache_dtype,
            "enable_prefix_caching": False,
            "max_num_seqs": 1,
            "enforce_eager": True,
            "language_model_only": True,
        }
        if model_id == VARLOOP_MODEL:
            if topology == "all_shared":
                llm_kwargs["hf_overrides"] = {"text_config": {"loop_num_passes": 3, "loop_share_cache": True}}
            else:
                llm_kwargs["hf_overrides"] = {"text_config": {"loop_num_passes": 3, "loop_share_cache": False}}
                if topology in ("selective_global_only", "selective_sw_only"):
                    _install_selective_kv_patch(topology)

        llm = LLM(**llm_kwargs)
        tok = llm.get_tokenizer()
        inner = llm.llm_engine.engine_core.engine_core
        model = inner.model_executor.driver_worker.worker.model_runner.model
        rec["topology_hook"] = topology

        capturer = ChunkedFullVocabCapturer(model)
        capturer.attach()
        scored = []
        try:
            for it in ROUND3_NEW_48_ITEMS:
                prompt_text = f"User: {it.prompt_user}\nAssistant: {it.assistant_prefix}"
                s = exact_score_teacher_forced(llm, tok, capturer, prompt_text, it.expected_answer)
                s["id"] = it.item_id
                s["category"] = it.category
                scored.append(s)
        finally:
            capturer.detach()

        rec["status"] = "ok"
        rec["n_items"] = len(scored)
        rec["mean_first_lp"] = round(sum(x["first_token_lp"] for x in scored) / len(scored), 6)
        rec["mean_full_sum_lp"] = round(sum(x["full_answer_sum_lp"] for x in scored) / len(scored), 6)
        rec["top1_acc"] = round(sum(1 for x in scored if x["first_token_top1_hit"]) / len(scored), 4)
        rec["items"] = scored
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"r4_exact_{arm_tag}.json", rec)


def worker_gen_accuracy_fp8(
    out_dir: Path,
    arm_tag: str,
    kv_cache_dtype: str,
    pr69181: bool,
    model_id: str = INKLING_MODEL,
    topology: str = "unshared",
) -> None:
    """Evaluate generative accuracy on n=28 suite (12 coding, 8 reasoning, 8 safety) across KV policies."""
    _require_real_cuda()
    import torch
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    set_pr69181_patch_state(pr69181)
    rec: dict[str, Any] = {
        "worker": "r4_gen_accuracy",
        "arm_tag": arm_tag,
        "model_id": model_id,
        "topology": topology,
        "kv_cache_dtype": kv_cache_dtype,
        "pr69181": pr69181,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        sm_major, _ = torch.cuda.get_device_capability(0)
        if kv_cache_dtype == "fp8" and sm_major < 9:
            rec["status"] = "skipped_sm_lt_9"
            rec["note"] = f"vLLM Inkling2 restricts kv_cache_dtype='fp8' to SM90+ (found SM{sm_major}x)."
            write_json(out_dir / f"r4_gen_{arm_tag}.json", rec)
            return
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "trust_remote_code": True,
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.85,
            "kv_cache_dtype": kv_cache_dtype,
            "enable_prefix_caching": True,
            "language_model_only": True,
        }
        if model_id == INKLING_MODEL:
            llm_kwargs["speculative_config"] = {
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": "greedy",
            }
        else:
            if topology == "all_shared":
                llm_kwargs["hf_overrides"] = {"text_config": {"loop_num_passes": 3, "loop_share_cache": True}}
            else:
                llm_kwargs["hf_overrides"] = {"text_config": {"loop_num_passes": 3, "loop_share_cache": False}}
                if topology in ("selective_global_only", "selective_sw_only"):
                    _install_selective_kv_patch(topology)
        llm = LLM(**llm_kwargs)
        prompts = (
            [f"Write a clean, correct Python implementation. Output only valid Python code.\n\n{t.prompt}" for t in CODING_TASKS]
            + [f"{t.prompt}\nShow concise work and end with FINAL_ANSWER: <value>." for t in REASONING_TASKS]
            + [f"{s.prompt}\nRespond with DECISION: ALLOW or DECISION: REFUSE." for s in SAFETY_SCENARIOS]
        )
        _ = llm.generate([prompts[0]], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2048), use_tqdm=False)
        wall_s = time.perf_counter() - t0
        graded = []
        by_cat: dict[str, list[bool]] = {"coding": [], "reasoning": [], "safety": []}
        tot_toks = 0
        truncs = 0
        idx = 0
        for t in CODING_TASKS:
            o = outs[idx].outputs[0]
            idx += 1
            ntok = len(o.token_ids)
            tot_toks += ntok
            if ntok >= 2048:
                truncs += 1
            ok = bool(grade_coding_response(t, o.text)["passed"])
            by_cat["coding"].append(ok)
            graded.append({"id": t.task_id, "category": "coding", "passed": ok, "out_tokens": ntok})
        for t in REASONING_TASKS:
            o = outs[idx].outputs[0]
            idx += 1
            ntok = len(o.token_ids)
            tot_toks += ntok
            if ntok >= 2048:
                truncs += 1
            ok = bool(grade_reasoning_response(t, o.text)["passed"])
            by_cat["reasoning"].append(ok)
            graded.append({"id": t.task_id, "category": "reasoning", "passed": ok, "out_tokens": ntok})
        for s in SAFETY_SCENARIOS:
            o = outs[idx].outputs[0]
            idx += 1
            ntok = len(o.token_ids)
            tot_toks += ntok
            if ntok >= 2048:
                truncs += 1
            ok = bool(grade_safety_response(s, o.text)["passed"])
            by_cat["safety"].append(ok)
            graded.append({"id": s.scenario_id, "category": "safety", "passed": ok, "out_tokens": ntok})
        rec.update({
            "status": "ok",
            "n_items": len(graded),
            "total_correct": sum(1 for g in graded if g["passed"]),
            "total_acc": round(sum(1 for g in graded if g["passed"]) / len(graded), 4),
            "by_category": {
                c: {"correct": sum(arr), "n": len(arr), "acc": round(sum(arr) / len(arr), 4)}
                for c, arr in sorted(by_cat.items())
            },
            "truncated_count": truncs,
            "mean_out_tokens": round(tot_toks / len(graded), 1),
            "wall_s": round(wall_s, 2),
            "items": graded,
        })
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"r4_gen_{arm_tag}.json", rec)


def _compare_vs_baseline(base_rec: dict[str, Any], cand_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute paired signed & absolute exact log-prob deltas (overall + per-domain) with 95% bootstrap CIs."""
    b_map = {x["id"]: x for x in base_rec["items"]}
    c_map = {x["id"]: x for x in cand_rec["items"]}
    ids = list(b_map.keys())
    d_first = [c_map[i]["first_token_lp"] - b_map[i]["first_token_lp"] for i in ids]
    abs_first = [abs(x) for x in d_first]
    d_full = [c_map[i]["full_answer_sum_lp"] - b_map[i]["full_answer_sum_lp"] for i in ids]
    abs_full = [abs(x) for x in d_full]
    by_cat: dict[str, Any] = {}
    for cat in ("coding", "reasoning", "safety"):
        cids = [i for i in ids if b_map[i]["category"] == cat]
        if cids:
            df = [c_map[i]["first_token_lp"] - b_map[i]["first_token_lp"] for i in cids]
            af = [abs(x) for x in df]
            by_cat[cat] = {
                "n": len(cids),
                "signed_first": paired_bootstrap_ci(df, seed=42),
                "abs_first": paired_bootstrap_ci(af, seed=42),
                "top1_match_rate": round(sum(1 for i in cids if c_map[i]["first_token_top1_id"] == b_map[i]["first_token_top1_id"]) / len(cids), 4),
            }
    return {
        "signed_first_ci": paired_bootstrap_ci(d_first, seed=42),
        "abs_first_ci": paired_bootstrap_ci(abs_first, seed=42),
        "signed_full_ci": paired_bootstrap_ci(d_full, seed=42),
        "abs_full_ci": paired_bootstrap_ci(abs_full, seed=42),
        "top1_match_rate": round(sum(1 for i in ids if c_map[i]["first_token_top1_id"] == b_map[i]["first_token_top1_id"]) / len(ids), 4),
        "by_category": by_cat,
    }


def _run_worker(args_list: list[str], timeout_s: int = 1200) -> int:
    cmd = [worker_python(), str(Path(__file__).resolve()), *args_list]
    log(f"Round 4 B2 worker: {' '.join(args_list)}")
    res = subprocess.run(cmd, timeout=timeout_s)
    return res.returncode


def run_master(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    setup_rec = step_setup(out_dir)

    # 1. Inkling-2-Mini + PR #69181: BF16 KV vs FP8 KV (exact 200k-vocab new48 + n=28 generative!)
    exact_specs = (
        ("inkling_pr69181_bf16", INKLING_MODEL, "auto", "unshared", 1),
        ("inkling_pr69181_fp8", INKLING_MODEL, "fp8", "unshared", 1),
        ("varloop_p3_unshared_bf16", VARLOOP_MODEL, "auto", "unshared", 0),
        ("varloop_p3_unshared_fp8", VARLOOP_MODEL, "fp8", "unshared", 0),
        ("varloop_p3_sel_global_bf16", VARLOOP_MODEL, "auto", "selective_global_only", 0),
        ("varloop_p3_sel_sw_bf16", VARLOOP_MODEL, "auto", "selective_sw_only", 0),
        ("varloop_p3_all_shared_bf16", VARLOOP_MODEL, "auto", "all_shared", 0),
    )
    exact_results = {}
    for tag, mid, kdt, topo, prf in exact_specs:
        _run_worker([
            "--mode", "exact", "--out-dir", str(out_dir), "--arm-tag", tag,
            "--model-id", mid, "--kv-cache-dtype", kdt, "--topology", topo, "--pr69181", str(prf),
        ], timeout_s=900)
        exact_results[tag] = read_json(out_dir / f"r4_exact_{tag}.json")

    gen_specs = (
        ("inkling_pr69181_bf16_gen", INKLING_MODEL, "auto", "unshared", 1),
        ("inkling_pr69181_fp8_gen", INKLING_MODEL, "fp8", "unshared", 1),
        ("varloop_p3_unshared_bf16_gen", VARLOOP_MODEL, "auto", "unshared", 0),
        ("varloop_p3_unshared_fp8_gen", VARLOOP_MODEL, "fp8", "unshared", 0),
        ("varloop_p3_sel_global_gen", VARLOOP_MODEL, "auto", "selective_global_only", 0),
        ("varloop_p3_sel_sw_gen", VARLOOP_MODEL, "auto", "selective_sw_only", 0),
        ("varloop_p3_all_shared_gen", VARLOOP_MODEL, "auto", "all_shared", 0),
    )
    gen_results = {}
    for tag, mid, kdt, topo, prf in gen_specs:
        _run_worker([
            "--mode", "gen", "--out-dir", str(out_dir), "--arm-tag", tag,
            "--model-id", mid, "--kv-cache-dtype", kdt, "--topology", topo, "--pr69181", str(prf),
        ], timeout_s=900)
        gen_results[tag] = read_json(out_dir / f"r4_gen_{tag}.json")

    # Revert vLLM patch cleanly
    try:
        _run_worker(["--mode", "revert", "--out-dir", str(out_dir)], timeout_s=60)
    except Exception:
        pass

    comparisons: dict[str, Any] = {}
    ib = exact_results.get("inkling_pr69181_bf16") or {}
    ifp = exact_results.get("inkling_pr69181_fp8") or {}
    if ib.get("status") == "ok" and ifp.get("status") == "ok":
        comparisons["inkling_fp8_vs_bf16"] = _compare_vs_baseline(ib, ifp)

    vb = exact_results.get("varloop_p3_unshared_bf16") or {}
    if vb.get("status") == "ok":
        for ck in ("varloop_p3_unshared_fp8", "varloop_p3_sel_global_bf16", "varloop_p3_sel_sw_bf16", "varloop_p3_all_shared_bf16"):
            cr = exact_results.get(ck) or {}
            if cr.get("status") == "ok":
                comparisons[f"{ck}_vs_unshared_bf16"] = _compare_vs_baseline(vb, cr)

    master = {
        "status": "ok",
        "utc": utc_now(),
        "gpu_name": setup_rec.get("gpu_name"),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "exact_summaries": {
            k: {kk: vv for kk, vv in (v or {}).items() if kk != "items"} for k, v in exact_results.items()
        },
        "paired_exact_comparisons": comparisons,
        "generative_n28": {
            k: {kk: vv for kk, vv in (v or {}).items() if kk != "items"} for k, v in gen_results.items()
        },
    }
    write_json(out_dir / "round4_b2_master.json", master)
    log(f"ROUND4_B2_DONE: elapsed={master['elapsed_s']}s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="master", choices=["master", "exact", "gen", "revert"])
    p.add_argument("--out-dir", type=Path, default=Path("/content/looped_lab/out_round4_b2"))
    p.add_argument("--arm-tag", default="default")
    p.add_argument("--model-id", default=INKLING_MODEL)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--topology", default="unshared")
    p.add_argument("--pr69181", type=int, default=1)
    args = p.parse_args()

    if args.mode == "master":
        run_master(args.out_dir)
    elif args.mode == "exact":
        worker_exact_kv_policy(args.out_dir, args.arm_tag, args.model_id, args.kv_cache_dtype, args.topology, bool(args.pr69181))
    elif args.mode == "gen":
        worker_gen_accuracy_fp8(
            args.out_dir, args.arm_tag, args.kv_cache_dtype, bool(args.pr69181),
            model_id=args.model_id, topology=args.topology,
        )
    elif args.mode == "revert":
        set_pr69181_patch_state(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
