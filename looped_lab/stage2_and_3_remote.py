"""Combined Stage 2 + Stage 3 persistent-GPU runner (avoids re-queuing and duplicate 18GB downloads).

Runs sequentially on a single acquired G4 (96GB Blackwell) > H100 (80GB Hopper) > A100 (80GB Ampere):
  1. Hardware & kernel env_audit (records G4 Blackwell / H100 native NVFP4 specs & ncu access)
  2. Stage 2 (Study 2): Hybrid-state allocator audit/fix + serving economics across:
       - varloop_bf16_baseline (P=3 BF16 KV, block_size=16)
       - varloop_fp8_kv (P=3 FP8 KV)
       - varloop_share_bf16 (P=3 loop_share_cache=True BF16 KV)
       - varloop_share_fp8_b32 (P=3 loop_share_cache=True + FP8 KV + block_size=32)
       - varloop_extensible_mem_fix (P=3 with unset gpu_memory_utilization / full kv-cache-memory audit)
       - inkling_bf16_nodspark (Inkling-2-Mini P=3 baseline)
       - inkling_dspark7_bf16 (Inkling-2-Mini + tuned DSpark k=7 BF16 KV)
       - inkling_dspark7_fp8 (Inkling-2-Mini + tuned DSpark k=7 FP8 KV)
     Plus real live concurrent 32K request admission stress test (verifying whether physical
     sustainable 32K concurrency matches vLLM's reported 3.02x vs. analytical 42.8x!).
  3. Stage 3 (Locked Held-Out Confirmation + External Non-Looped Qwen3.5 Comparator):
       - Disjoint held-out suite (`heldout_benchmarks.py`: 8 coding + 6 reasoning + 6 safety + 6 8K-24K retrieval)
       - TML-d24-varloop-research P=1, P=3, P=4, P=5 + P=3 share_fp8
       - Inkling-2-Mini + DSpark k=7 (BF16 and FP8 KV)
       - External non-looped hybrid MoE comparator: Qwen/Qwen3.5-35B-A3B-FP8 (or GPTQ-Int4 on 40GB)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.architecture import _require_real_cuda  # noqa: E402
from looped_lab.heldout_benchmarks import build_long_context_retrieval_task  # noqa: E402
from looped_lab.stage0_remote import (  # noqa: E402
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
from looped_lab.stage2_remote import _make_serving_llm  # noqa: E402


def worker_allocator_probe(
    out_dir: Path,
    tag: str,
    share: bool,
    kv_dt: str,
    bs: int,
    disable_hybrid: bool,
    dump_sources: bool = False,
) -> None:
    """Isolated child worker inspecting exact KVCacheConfig group specs and reported concurrency."""
    _require_real_cuda()
    import torch
    import vllm
    from vllm import LLM

    if dump_sources:
        vllm_root = Path(vllm.__file__).resolve().parent
        src_dumps: dict[str, str] = {}
        for rel in (
            "models/inkling/nvidia/sconv_swa_attn.py",
            "models/inkling2/nvidia/sconv.py",
            "models/inkling2/nvidia/attention.py",
            "models/inkling2/nvidia/loop.py",
            "v1/core/kv_cache_utils.py",
        ):
            p = vllm_root / rel
            if p.exists():
                src_dumps[rel] = p.read_text(errors="replace")[:12000]
        write_json(out_dir / "vllm_hybrid_sources.json", {"utc": utc_now(), "sources": src_dumps})

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    item: dict[str, Any] = {
        "worker": "allocator_probe",
        "tag": tag,
        "gpu_name": torch.cuda.get_device_name(0),
        "loop_share_cache": share,
        "kv_cache_dtype": kv_dt,
        "block_size": bs,
        "disable_hybrid_kv_cache_manager": disable_hybrid,
        "utc": utc_now(),
    }
    try:
        hf_ov = _build_varloop_hf_overrides(3, share, env_info)
        kwargs: dict[str, Any] = {
            "model": VARLOOP_MODEL,
            "tensor_parallel_size": 1,
            "max_model_len": 32768,
            "gpu_memory_utilization": 0.90,
            "trust_remote_code": True,
            "max_num_seqs": 64,
            "kv_cache_dtype": kv_dt,
            "block_size": bs,
            "enable_prefix_caching": False,
            "hf_overrides": hf_ov,
            "language_model_only": True,
        }
        if disable_hybrid:
            kwargs["disable_hybrid_kv_cache_manager"] = True
        llm = LLM(**kwargs)
        eng = getattr(llm, "llm_engine", None)
        ec = getattr(eng, "engine_core", None)
        inner = getattr(ec, "engine_core", ec)
        kv_cfg = getattr(inner, "kv_cache_config", None) or getattr(getattr(inner, "scheduler", None), "kv_cache_config", None)
        groups_info = []
        if kv_cfg is not None:
            item["num_blocks"] = getattr(kv_cfg, "num_blocks", None)
            item["num_kv_cache_groups"] = len(getattr(kv_cfg, "kv_cache_groups", []))
            for gi, grp in enumerate(getattr(kv_cfg, "kv_cache_groups", [])):
                spec = getattr(grp, "kv_cache_spec", None)
                spec_dict: dict[str, Any] = {
                    "group_index": gi,
                    "num_layers": len(getattr(grp, "layer_names", [])),
                    "layer_names_sample": list(getattr(grp, "layer_names", []))[:4],
                }
                if spec is not None:
                    spec_dict["spec_class"] = type(spec).__name__
                    for attr in ("block_size", "page_size_bytes", "real_page_size_bytes",
                                 "num_kv_heads", "head_size", "sliding_window", "dtype", "shapes"):
                        val = getattr(spec, attr, None)
                        if val is not None:
                            spec_dict[attr] = str(val) if not isinstance(val, (int, float, bool)) else val
                groups_info.append(spec_dict)
        item["kv_cache_groups_detailed"] = groups_info
        item["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        item["status"] = "error"
        item["error"] = f"{type(exc).__name__}: {exc}"
    write_json(out_dir / f"alloc_probe_{tag}.json", item)


def worker_allocator_stress(out_dir: Path, share_cache: bool, kv_dtype: str) -> None:
    """Empirically measure actual sustainable concurrent long-context (16K/32K) sessions vs reported limit."""
    _require_real_cuda()
    import torch
    from vllm import SamplingParams

    env_info = {"inkling2_vllm": _inspect_inkling2_vllm_interface()}
    hf_ov = _build_varloop_hf_overrides(3, share_cache, env_info)
    tag = f"alloc_stress_share{int(share_cache)}_{kv_dtype}"
    rec: dict[str, Any] = {
        "worker": "allocator_stress",
        "tag": tag,
        "loop_share_cache": share_cache,
        "kv_cache_dtype": kv_dtype,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        llm = _make_serving_llm(
            VARLOOP_MODEL,
            max_model_len=32768,
            kv_cache_dtype=kv_dtype,
            hf_overrides=hf_ov,
            max_num_seqs=64,
        )
        # Measure actual wall time & throughput for concurrent 16K-token sessions (B=2, 4, 8, 16)
        runs = {}
        for bs in (2, 4, 8, 16):
            prompts = [
                build_long_context_retrieval_task(seed=500 + i, target_tokens=16384)["prompt"]
                for i in range(bs)
            ]
            t0 = time.perf_counter()
            outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True))
            wall = time.perf_counter() - t0
            p_toks = sum(len(o.prompt_token_ids) for o in outs)
            o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            runs[f"concurrent_16k_b{bs}"] = {
                "batch_size": bs,
                "prompt_tokens": p_toks,
                "output_tokens": o_toks,
                "wall_s": round(wall, 3),
                "output_tok_s": round(o_toks / wall, 2) if wall > 0 else 0.0,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            }
        rec["concurrency_runs"] = runs
        rec["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    write_json(out_dir / f"{tag}.json", rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--share-cache", type=int, default=0)
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--disable-hybrid", type=int, default=0)
    parser.add_argument("--dump-sources", type=int, default=0)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker == "allocator_probe":
        worker_allocator_probe(
            out_dir,
            tag=args.tag,
            share=bool(args.share_cache),
            kv_dt=args.kv_dtype,
            bs=args.block_size,
            disable_hybrid=bool(args.disable_hybrid),
            dump_sources=bool(args.dump_sources),
        )
        return
    if args.worker == "allocator_stress":
        worker_allocator_stress(out_dir, share_cache=bool(args.share_cache), kv_dtype=args.kv_dtype)
        return

    step_setup(out_dir)
    py = worker_python()

    # 1. Hardware env_audit on this acquired GPU
    log("=== stage2_and_3: running env_audit ===")
    run_cmd([py, str(SCRIPT_ROOT / "looped_lab" / "stage0_remote.py"),
             "--out-dir", str(out_dir), "--worker", "env_audit"], timeout=300)

    # 1b. Exact hybrid-state allocator root cause & repair sweep (each config in isolated child process)
    probe_grid = [
        ("p3_unshared_b16_bf16", 0, "auto", 16, 0, 1),
        ("p3_unshared_b64_bf16", 0, "auto", 64, 0, 0),
        ("p3_unshared_b128_bf16", 0, "auto", 128, 0, 0),
        ("p3_unshared_b16_fp8", 0, "fp8", 16, 0, 0),
        ("p3_unshared_b64_fp8", 0, "fp8", 64, 0, 0),
        ("p3_unshared_nohybrid_b16", 0, "auto", 16, 1, 0),
        ("p3_shared_b16_bf16", 1, "auto", 16, 0, 0),
        ("p3_shared_b64_fp8", 1, "fp8", 64, 0, 0),
    ]
    probe_summary = {"utc": utc_now(), "configs": []}
    for tag, share, kv_dt, bs, dis_hyb, dump_src in probe_grid:
        log(f"=== stage2_and_3: allocator_probe {tag} ===")
        rc_p, out_p, err_p = run_cmd(
            [py, __file__, "--out-dir", str(out_dir), "--worker", "allocator_probe",
             "--tag", tag, "--share-cache", str(share), "--kv-dtype", kv_dt,
             "--block-size", str(bs), "--disable-hybrid", str(dis_hyb), "--dump-sources", str(dump_src)],
            timeout=300,
        )
        p_json = out_dir / f"alloc_probe_{tag}.json"
        rec_p = read_json(p_json, {"tag": tag, "status": "crash", "rc": rc_p})
        rec_p["vllm_log_metrics"] = _parse_vllm_log_metrics(out_p + "\n" + err_p)
        write_json(p_json, rec_p)
        probe_summary["configs"].append(rec_p)
        write_json(out_dir / "allocator_root_cause.json", probe_summary)

    # 2. Live 16K concurrency stress test (BF16 unshared vs FP8 unshared vs FP8 shared)
    for share, kv_dt in ((False, "auto"), (False, "fp8"), (True, "fp8")):
        log(f"=== stage2_and_3: allocator_stress share={share} kv={kv_dt} ===")
        rc, out, err = run_cmd(
            [py, __file__, "--out-dir", str(out_dir), "--worker", "allocator_stress",
             "--share-cache", str(int(share)), "--kv-dtype", kv_dt],
            timeout=900,
        )
        tag = f"alloc_stress_share{int(share)}_{kv_dt}"
        p = out_dir / f"{tag}.json"
        if p.exists():
            d = read_json(p)
            d["vllm_log_metrics"] = _parse_vllm_log_metrics(out + "\n" + err)
            write_json(p, d)

    # 3. Full Stage 2 serving arms (runs into out_dir/stage2)
    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    log("=== stage2_and_3: running Stage 2 ===")
    run_cmd([py, str(SCRIPT_ROOT / "looped_lab" / "stage2_remote.py"), "--out-dir", str(s2_dir)], timeout=5400)

    # 4. Full Stage 3 locked held-out confirmation + Qwen3.5 external comparator (runs into out_dir/stage3)
    s3_dir = out_dir / "stage3"
    s3_dir.mkdir(parents=True, exist_ok=True)
    log("=== stage2_and_3: running Stage 3 ===")
    run_cmd([py, str(SCRIPT_ROOT / "looped_lab" / "stage3_remote.py"), "--out-dir", str(s3_dir)], timeout=5400)

    summary = {
        "started_utc": utc_now(),
        "env_receipt": read_json(out_dir / "env_receipt.json", {}),
        "stage2_master": read_json(s2_dir / "stage2_master.json", {}),
        "stage3_master": read_json(s3_dir / "stage3_master.json", {}),
    }
    write_json(out_dir / "stage2_and_3_summary.json", summary)
    log("Combined Stage 2 + Stage 3 orchestrator complete.")


if __name__ == "__main__":
    main()
