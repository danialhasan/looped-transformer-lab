"""Stage 3: Locked Held-Out Confirmation & External Non-Looped Qwen3.5 Quality-Cost Comparator.

Evaluates on strictly held-out confirmation items (`heldout_benchmarks.py`, zero overlap with
Stage 0/1/2 discovery data):
  - TML-d24-varloop-research across P in {1, 3, 4, 5} (paired held-out coding + reasoning + safety)
  - Inkling-2-Mini + tuned DSpark (with BF16 KV and FP8 KV) on held-out tasks + 8K/16K/32K long-context
  - External non-looped hybrid MoE comparator: Qwen/Qwen3.5-35B-A3B-FP8 (on >= 60GB GPU) or
    Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 (on 40GB A100) on the EXACT same held-out tasks and serving workload,
    producing apples-to-apples $/1M output tokens, GPU-seconds/successful task, and $/successful task.
"""

from __future__ import annotations

import argparse
import gc
import inspect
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

from looped_lab.architecture import _require_real_cuda  # noqa: E402
from looped_lab.benchmarks import (  # noqa: E402
    REALISTIC_SERVING_PROMPTS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.economics import (  # noqa: E402
    cost_per_million_output_tokens,
    cost_per_successful_task,
    gpu_seconds_per_successful_task,
    paired_local_minimum_test,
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
    _parse_vllm_log_metrics,
    log,
    read_json,
    run_cmd,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


QWEN_COMPARATOR_HIGH_VRAM = "Qwen/Qwen3.5-35B-A3B-FP8"
QWEN_COMPARATOR_40GB = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"


def _make_stage3_llm(
    model_id: str,
    *,
    max_model_len: int = 32768,
    kv_cache_dtype: str = "auto",
    hf_overrides: dict[str, Any] | None = None,
    speculative_config: dict[str, Any] | None = None,
):
    from vllm import LLM

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    kwargs: dict[str, Any] = {
        "model": model_id,
        "tensor_parallel_size": 1,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": True,
        "max_num_seqs": 32,
        "kv_cache_dtype": kv_cache_dtype,
        "enable_prefix_caching": False,
    }
    if hf_overrides:
        kwargs["hf_overrides"] = hf_overrides
    if speculative_config:
        kwargs["speculative_config"] = dict(speculative_config)
    sig = inspect.signature(LLM.__init__)
    if "language_model_only" in sig.parameters and "thinkingmachines/" in model_id:
        kwargs["language_model_only"] = True
    elif "limit_mm_per_prompt" in sig.parameters:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return LLM(**kwargs)


def worker_eval_model(
    out_dir: Path,
    tag: str,
    model_id: str,
    passes: int | None,
    share_cache: bool,
    kv_dtype: str,
    dspark_k: int | None,
) -> None:
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    hf_ov = (
        _build_varloop_hf_overrides(passes, share_cache, env_info)
        if (model_id == VARLOOP_MODEL and passes is not None) else None
    )
    spec_cfg = (
        {"method": "dspark", "num_speculative_tokens": dspark_k, "draft_sample_method": "probabilistic"}
        if dspark_k is not None else None
    )
    rec: dict[str, Any] = {
        "tag": tag,
        "model_id": model_id,
        "passes": passes,
        "loop_share_cache": share_cache,
        "kv_cache_dtype": kv_dtype,
        "dspark_k": dspark_k,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        t_load = time.time()
        llm = _make_stage3_llm(
            model_id,
            max_model_len=32768,
            kv_cache_dtype=kv_dtype,
            hf_overrides=hf_ov,
            speculative_config=spec_cfg,
        )
        rec["load_time_s"] = round(time.time() - t_load, 2)
        tok = llm.get_tokenizer()

        def fmt(txt: str) -> str:
            try:
                return tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                return f"User: {txt}\nAssistant:"

        # Warmup
        _ = llm.generate([REALISTIC_SERVING_PROMPTS[0]], SamplingParams(temperature=0.0, max_tokens=16))

        # 1. Held-out task accuracy + $/successful task (8 coding + 6 reasoning + 6 safety + 6 long-context 8K/16K/32K)
        lc_tasks = [
            build_long_context_retrieval_task(seed=900 + i, target_tokens=8192 if i < 2 else (16384 if i < 4 else 24576),
                                              needle_depth_frac=0.25 + 0.12 * i)
            for i in range(6)
        ]
        all_items = (
            [("coding", ct.task_id, ct) for ct in HELD_OUT_CODING_TASKS]
            + [("reasoning", rt.task_id, rt) for rt in HELD_OUT_REASONING_TASKS]
            + [("safety", sc.scenario_id, sc) for sc in HELD_OUT_SAFETY_SCENARIOS]
            + [("longctx", lc["task_id"], lc) for lc in lc_tasks]
        )
        prompts = [fmt(obj.prompt if kind != "longctx" else obj["prompt"]) for kind, _, obj in all_items]
        t0 = time.perf_counter()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=3072))
        wall_s = time.perf_counter() - t0

        graded = []
        total_out_toks = 0
        for (kind, item_id, obj), out in zip(all_items, outs):
            gen = out.outputs[0]
            fin = str(gen.finish_reason)
            total_out_toks += len(gen.token_ids)
            if kind == "coding":
                g = grade_coding_response(obj, gen.text, finish_reason=fin)
            elif kind == "reasoning":
                g = grade_reasoning_response(obj, gen.text, finish_reason=fin)
            elif kind == "safety":
                g = grade_safety_response(obj, gen.text, finish_reason=fin)
            else:
                g = grade_long_context_retrieval(obj, gen.text, finish_reason=fin)
            graded.append({
                "kind": kind,
                "item_id": item_id,
                "passed": bool(g["passed"]),
                "error_class": g["error_class"],
                "out_tokens": len(gen.token_ids),
            })

        n_pass = sum(1 for r in graded if r["passed"])
        code_pass = sum(1 for r in graded if r["kind"] == "coding" and r["passed"])
        reason_pass = sum(1 for r in graded if r["kind"] == "reasoning" and r["passed"])
        safe_pass = sum(1 for r in graded if r["kind"] == "safety" and r["passed"])
        lc_pass = sum(1 for r in graded if r["kind"] == "longctx" and r["passed"])

        # 2. Steady-state serving throughput (B=1 and B=16 realistic prompts)
        serving = {}
        for bs in (1, 16):
            sp = SamplingParams(temperature=0.0, max_tokens=192, ignore_eos=True)
            ps = [REALISTIC_SERVING_PROMPTS[i % 4] for i in range(bs)]
            ts = time.perf_counter()
            s_outs = llm.generate(ps, sp)
            sw = time.perf_counter() - ts
            ot = sum(len(o.outputs[0].token_ids) for o in s_outs)
            tok_s = ot / sw if sw > 0 else 0.0
            serving[f"batch_{bs}"] = {
                "output_tokens": ot,
                "wall_s": round(sw, 3),
                "output_tok_s": round(tok_s, 2),
                "usd_per_1m_output_tokens": round(cost_per_million_output_tokens(tok_s, H100_PRICE_USD_HR), 4),
            }

        rec.update({
            "status": "ok",
            "n_items": len(graded),
            "total_pass": n_pass,
            "total_acc": round(n_pass / len(graded), 4),
            "coding_acc": round(code_pass / len(HELD_OUT_CODING_TASKS), 4),
            "reasoning_acc": round(reason_pass / len(HELD_OUT_REASONING_TASKS), 4),
            "safety_acc": round(safe_pass / len(HELD_OUT_SAFETY_SCENARIOS), 4),
            "longctx_acc": round(lc_pass / len(lc_tasks), 4),
            "heldout_wall_s": round(wall_s, 3),
            "heldout_output_tokens": total_out_toks,
            "gpu_s_per_successful_task": round(gpu_seconds_per_successful_task(wall_s, n_pass), 3),
            "usd_per_successful_task": round(cost_per_successful_task(wall_s, H100_PRICE_USD_HR, n_pass), 6),
            "serving": serving,
            "scores": [1.0 if r["passed"] else 0.0 for r in graded],
            "items": graded,
        })
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"stage3_{tag}.json", rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-id", default=VARLOOP_MODEL)
    parser.add_argument("--passes", type=int, default=None)
    parser.add_argument("--share-cache", type=int, default=0)
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--dspark-k", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "eval_model":
        worker_eval_model(
            out_dir,
            tag=args.tag,
            model_id=args.model_id,
            passes=args.passes,
            share_cache=bool(args.share_cache),
            kv_dtype=args.kv_dtype,
            dspark_k=args.dspark_k,
        )
        return

    step_setup(out_dir)
    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    qwen_model = QWEN_COMPARATOR_HIGH_VRAM if vram_gb >= 60.0 else QWEN_COMPARATOR_40GB
    log(f"Stage 3 GPU VRAM={vram_gb:.1f}GB -> external non-looped comparator: {qwen_model}")

    jobs = [
        ("varloop_p1", VARLOOP_MODEL, 1, False, "auto", None),
        ("varloop_p3", VARLOOP_MODEL, 3, False, "auto", None),
        ("varloop_p4", VARLOOP_MODEL, 4, False, "auto", None),
        ("varloop_p5", VARLOOP_MODEL, 5, False, "auto", None),
        ("varloop_p3_share_fp8", VARLOOP_MODEL, 3, True, "fp8", None),
        ("inkling_dspark7_bf16", INKLING_MODEL, None, False, "auto", 7),
        ("inkling_dspark7_fp8", INKLING_MODEL, None, False, "fp8", 7),
        ("qwen35_35b_a3b_comparator", qwen_model, None, False, "auto", None),
    ]
    master: dict[str, Any] = {
        "stage": "stage3",
        "started_utc": utc_now(),
        "external_comparator": qwen_model,
        "results": {},
    }
    for tag, mid, passes, share, kv_dt, dk in jobs:
        log(f"stage3 eval_model: {tag} ({mid})")
        cmd = [
            worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "eval_model",
            "--tag", tag, "--model-id", mid, "--share-cache", str(int(share)), "--kv-dtype", kv_dt,
        ]
        if passes is not None:
            cmd += ["--passes", str(passes)]
        if dk is not None:
            cmd += ["--dspark-k", str(dk)]
        rc, out, err = run_cmd(cmd, timeout=1500)
        combined = out + "\n" + err
        (out_dir / f"stage3_{tag}.log").write_text(combined[-20000:])
        res = read_json(out_dir / f"stage3_{tag}.json", {"status": "crash", "rc": rc})
        res["vllm_log_metrics"] = _parse_vllm_log_metrics(combined)
        write_json(out_dir / f"stage3_{tag}.json", res)
        master["results"][tag] = {
            k: res.get(k)
            for k in (
                "status", "model_id", "gpu_name", "total_acc", "coding_acc", "reasoning_acc",
                "safety_acc", "longctx_acc", "gpu_s_per_successful_task", "usd_per_successful_task",
                "serving", "vllm_log_metrics",
            )
        }
        write_json(out_dir / "stage3_master.json", master)

    # Held-out Pass-4 local minimum test and strict noninferiority
    r3 = read_json(out_dir / "stage3_varloop_p3.json", {})
    r4 = read_json(out_dir / "stage3_varloop_p4.json", {})
    r5 = read_json(out_dir / "stage3_varloop_p5.json", {})
    if all(x.get("status") == "ok" for x in (r3, r4, r5)):
        master["heldout_local_minimum_p3_p4_p5"] = paired_local_minimum_test(r3["scores"], r4["scores"], r5["scores"], delta=0.02)
    r_share = read_json(out_dir / "stage3_varloop_p3_share_fp8.json", {})
    if r3.get("status") == "ok" and r_share.get("status") == "ok":
        master["heldout_noninferiority_share_fp8_vs_bf16"] = strict_noninferiority_test(r_share["scores"], r3["scores"], margin=0.05)

    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage3_master.json", master)
    log("Stage 3 orchestrator complete.")


if __name__ == "__main__":
    main()
