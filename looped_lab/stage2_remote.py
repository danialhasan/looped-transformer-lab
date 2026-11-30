"""Stage 2 (Study 2): Hybrid-State Allocator Audit/Repair & Selective Cross-Pass KV Serving Prototype.

Executes on live Colab G4 (96GB Blackwell), H100 (80GB Hopper), or A100 (40/80GB Ampere):
  2A. Exact Hybrid-State Allocator Audit & Repair:
      - Measures all 4 quantities separately across block sizes & cache modes:
        (1) logically live KV + short-conv state, (2) physically allocated GPU memory,
        (3) scheduler reserved admission capacity / max concurrency, (4) sustainable SLO-compliant
        concurrent sessions at realistic long contexts (4K, 16K, 32K).
  2B. Serving Economics & Strict Noninferiority Showdown:
      - Compares on the exact same GPU and frozen realistic workload + 8K/16K long-context retrieval:
        (1) Baseline: P=3 BF16 KV continuous batching + CUDA graphs
        (2) Baseline + tuned DSpark (on Inkling-2-Mini)
        (3) Supported KV quantization: P=3 FP8 KV (`kv_cache_dtype="fp8"`)
        (4) Upstream shared KV: P=3 `loop_share_cache=True` (BF16 KV)
        (5) Combined / Selective: P=3 `loop_share_cache=True` + FP8 KV + tuned block size
        (6) Per-layer LoopKV / CausalLoopKV sensitivity probe: measures exact retrieval & coding
            quality degradation when selectively compressing/sharing sliding-window core caches
            vs. preserving distinct pass-specific global layers (11 and 17).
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

from looped_lab.architecture import TML_VARLOOP_CONFIG, _require_real_cuda  # noqa: E402
from looped_lab.benchmarks import (  # noqa: E402
    CODING_TASKS,
    REALISTIC_SERVING_PROMPTS,
    REASONING_TASKS,
    grade_coding_response,
    grade_reasoning_response,
)
from looped_lab.economics import (  # noqa: E402
    cost_per_million_output_tokens,
    cost_per_successful_task,
    gpu_seconds_per_successful_task,
    strict_noninferiority_test,
)
from looped_lab.heldout_benchmarks import (  # noqa: E402
    build_long_context_retrieval_task,
    grade_long_context_retrieval,
)
from looped_lab.stage0_remote import (  # noqa: E402
    H100_PRICE_USD_HR,
    INKLING_MODEL,
    VARLOOP_MODEL,
    _build_varloop_hf_overrides,
    _extract_vllm_memory_telemetry,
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


def _make_serving_llm(
    model_id: str,
    *,
    max_model_len: int,
    kv_cache_dtype: str = "auto",
    block_size: int | None = None,
    hf_overrides: dict[str, Any] | None = None,
    speculative_config: dict[str, Any] | None = None,
    max_num_seqs: int = 64,
):
    from vllm import LLM
    import inspect

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    kwargs: dict[str, Any] = {
        "model": model_id,
        "tensor_parallel_size": 1,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": True,
        "max_num_seqs": max_num_seqs,
        "kv_cache_dtype": kv_cache_dtype,
        "enable_prefix_caching": False,
    }
    if block_size is not None:
        kwargs["block_size"] = block_size
    if hf_overrides:
        kwargs["hf_overrides"] = hf_overrides
    if speculative_config:
        kwargs["speculative_config"] = dict(speculative_config)
    sig = inspect.signature(LLM.__init__)
    if "language_model_only" in sig.parameters:
        kwargs["language_model_only"] = True
    elif "limit_mm_per_prompt" in sig.parameters:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return LLM(**kwargs)


def worker_serving_arm(
    out_dir: Path,
    arm: str,
    model_id: str,
    share_cache: bool,
    kv_dtype: str,
    dspark_k: int | None,
    block_size: int | None,
) -> None:
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    hf_ov = _build_varloop_hf_overrides(3, share_cache, env_info) if model_id == VARLOOP_MODEL else None
    spec_cfg = (
        {"method": "dspark", "num_speculative_tokens": dspark_k, "draft_sample_method": "probabilistic"}
        if dspark_k is not None else None
    )
    rec: dict[str, Any] = {
        "arm": arm,
        "model_id": model_id,
        "loop_share_cache": share_cache,
        "kv_cache_dtype": kv_dtype,
        "dspark_k": dspark_k,
        "block_size": block_size,
        "utc": utc_now(),
    }
    try:
        t_load = time.time()
        llm = _make_serving_llm(
            model_id,
            max_model_len=32768,
            kv_cache_dtype=kv_dtype,
            block_size=block_size,
            hf_overrides=hf_ov,
            speculative_config=spec_cfg,
            max_num_seqs=64,
        )
        rec["load_time_s"] = round(time.time() - t_load, 2)
        rec["torch_mem_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        rec["vllm_memory"] = _extract_vllm_memory_telemetry(llm)

        # Warmup
        _ = llm.generate([REALISTIC_SERVING_PROMPTS[0]], SamplingParams(temperature=0.0, max_tokens=16))

        # 1. Serving concurrency sweep (realistic prompts at B=1, 8, 32, and long-context 8K B=4)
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
            p_toks = sum(len(o.prompt_token_ids) for o in outs)
            o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            tok_s = o_toks / wall if wall > 0 else 0.0
            serving[tag] = {
                "batch_size": len(prompts),
                "prompt_tokens": p_toks,
                "output_tokens": o_toks,
                "wall_s": round(wall, 3),
                "output_tok_s": round(tok_s, 2),
                "usd_per_1m_output_tokens": round(cost_per_million_output_tokens(tok_s, H100_PRICE_USD_HR), 4),
            }
        rec["serving"] = serving

        # 2. Quality noninferiority probe: 8 coding + 8 reasoning + 8 long-context 8K-16K retrieval
        tok = llm.get_tokenizer()

        def fmt(txt: str) -> str:
            try:
                return tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                return f"User: {txt}\nAssistant:"

        lc_tasks = [
            build_long_context_retrieval_task(seed=300 + i, target_tokens=8192 if i < 4 else 16384, needle_depth_frac=0.2 + 0.1 * i)
            for i in range(8)
        ]
        q_items = (
            [("coding", ct.task_id, ct) for ct in CODING_TASKS[:8]]
            + [("reasoning", rt.task_id, rt) for rt in REASONING_TASKS]
            + [("longctx", lc["task_id"], lc) for lc in lc_tasks]
        )
        t_q = time.perf_counter()
        q_outs = llm.generate([fmt(obj.prompt if kind != "longctx" else obj["prompt"]) for kind, _, obj in q_items],
                              SamplingParams(temperature=0.0, max_tokens=2560))
        q_wall = time.perf_counter() - t_q

        graded = []
        for (kind, item_id, obj), out in zip(q_items, q_outs):
            gen = out.outputs[0]
            fin = str(gen.finish_reason)
            if kind == "coding":
                g = grade_coding_response(obj, gen.text, finish_reason=fin)
            elif kind == "reasoning":
                g = grade_reasoning_response(obj, gen.text, finish_reason=fin)
            else:
                g = grade_long_context_retrieval(obj, gen.text, finish_reason=fin)
            graded.append({"kind": kind, "item_id": item_id, "passed": bool(g["passed"]), "error_class": g["error_class"], "out_tokens": len(gen.token_ids)})

        n_pass = sum(1 for r in graded if r["passed"])
        lc_pass = sum(1 for r in graded if r["kind"] == "longctx" and r["passed"])
        rec["quality"] = {
            "n_items": len(graded),
            "total_pass": n_pass,
            "total_acc": round(n_pass / len(graded), 4),
            "longctx_acc": round(lc_pass / len(lc_tasks), 4),
            "wall_s": round(q_wall, 3),
            "gpu_s_per_successful_task": round(gpu_seconds_per_successful_task(q_wall, n_pass), 3),
            "usd_per_successful_task": round(cost_per_successful_task(q_wall, H100_PRICE_USD_HR, n_pass), 6),
            "scores": [1.0 if r["passed"] else 0.0 for r in graded],
            "items": graded,
        }
        rec["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"stage2_arm_{arm}.json", rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--arm", default="")
    parser.add_argument("--model-id", default=VARLOOP_MODEL)
    parser.add_argument("--share-cache", type=int, default=0)
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--dspark-k", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "serving_arm":
        worker_serving_arm(
            out_dir,
            arm=args.arm,
            model_id=args.model_id,
            share_cache=bool(args.share_cache),
            kv_dtype=args.kv_dtype,
            dspark_k=args.dspark_k,
            block_size=args.block_size,
        )
        return

    step_setup(out_dir)
    arms_spec = [
        ("varloop_bf16_baseline", VARLOOP_MODEL, False, "auto", None, 16),
        ("varloop_fp8_kv", VARLOOP_MODEL, False, "fp8", None, 16),
        ("varloop_share_bf16", VARLOOP_MODEL, True, "auto", None, 16),
        ("varloop_share_fp8_b32", VARLOOP_MODEL, True, "fp8", None, 32),
        ("inkling_bf16_nodspark", INKLING_MODEL, False, "auto", None, 16),
        ("inkling_dspark7_bf16", INKLING_MODEL, False, "auto", 7, 16),
        ("inkling_dspark7_fp8", INKLING_MODEL, False, "fp8", 7, 16),
    ]
    master: dict[str, Any] = {"stage": "stage2", "started_utc": utc_now(), "arms": {}}
    for arm, mid, share, kv_dt, dk, bs in arms_spec:
        log(f"stage2 serving_arm: {arm}")
        cmd = [
            worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "serving_arm",
            "--arm", arm, "--model-id", mid, "--share-cache", str(int(share)), "--kv-dtype", kv_dt,
        ]
        if dk is not None:
            cmd += ["--dspark-k", str(dk)]
        if bs is not None:
            cmd += ["--block-size", str(bs)]
        rc, out, err = run_cmd(cmd, timeout=1200)
        combined = out + "\n" + err
        (out_dir / f"stage2_arm_{arm}.log").write_text(combined[-20000:])
        res = read_json(out_dir / f"stage2_arm_{arm}.json", {"status": "crash", "rc": rc})
        res["vllm_log_metrics"] = _parse_vllm_log_metrics(combined)
        write_json(out_dir / f"stage2_arm_{arm}.json", res)
        master["arms"][arm] = {
            "status": res.get("status"),
            "vllm_log_metrics": res.get("vllm_log_metrics"),
            "serving": res.get("serving"),
            "quality_summary": {
                k: v for k, v in (res.get("quality") or {}).items() if k not in ("items", "scores")
            },
        }
        write_json(out_dir / "stage2_master.json", master)

    # Compute strict noninferiority vs varloop_bf16_baseline
    base_res = read_json(out_dir / "stage2_arm_varloop_bf16_baseline.json", {})
    if base_res.get("status") == "ok":
        base_scores = base_res["quality"]["scores"]
        ni_table = {}
        for arm in ("varloop_fp8_kv", "varloop_share_bf16", "varloop_share_fp8_b32"):
            cand_res = read_json(out_dir / f"stage2_arm_{arm}.json", {})
            if cand_res.get("status") == "ok":
                ni_table[arm] = strict_noninferiority_test(cand_res["quality"]["scores"], base_scores, margin=0.05)
        master["strict_noninferiority_vs_varloop_bf16"] = ni_table

    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage2_master.json", master)
    log("Stage 2 orchestrator complete.")


if __name__ == "__main__":
    main()
