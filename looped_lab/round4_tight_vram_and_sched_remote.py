"""Round 4 Option B1: Tight-VRAM (48 GB-eq) KV Saturation, 64K Capacity, and 96 GB Scheduling Pareto Sweep.

Executes on live NVIDIA RTX PRO 6000 Blackwell (SM 12.0, G4) to resolve the two open serving
questions identified at the end of Round 3:
  1. Tight-VRAM Saturation Regime (gpu_memory_utilization=0.50, ~48 GB GPU / 21-24 GiB KV pool):
     Compares Stock b8192 BF16, Tuned b2048 BF16, PR #69181 b8192 BF16, PR #69181 b2048 BF16,
     and PR #69181 b2048 FP8 KV across strictly disjoint workloads (8k_c16, 16k_c16, 24k_c12, 32k_c6)
     where Stock b8192 actually hits 100% KV capacity saturation, queueing, and preemption.
  2. 64K Long-Context Capacity & Live 13-Group Introspection (max_model_len=65536, tight 0.50 VRAM):
     Tests whether Stock b8192 fails or collapses at 64K while PR #69181 BF16 and PR #69181 FP8 boot
     with multi-request 64K concurrency.
  3. 96 GB High-Concurrency Chunk-Prefill vs Decode Scheduling Pareto Sweep (PR #69181, 16k_c48 & 24k_c16):
     Sweeps (max_num_batched_tokens, max_num_seqs) in {(1024, 256), (4096, 256), (4096, 16), (2048, 16)}
     to complement WP4's (2048, 256) and (8192, 256) measurements and locate the SLO-optimal recipe.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.request import urlopen

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.architecture import _require_real_cuda  # noqa: E402
from looped_lab.round3_wp3_allocator_remote import (  # noqa: E402
    _build_realistic_long_prompt,
    _gpu_mem_mib,
    _run_serving_suite_against_server,
    _scrape_metrics,
    set_pr69181_patch_state,
)
from looped_lab.stage0_remote import (  # noqa: E402
    INKLING_MODEL,
    _parse_vllm_log_metrics,
    log,
    read_json,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


def summarize_group_blocks(kv_groups: list[dict[str, Any]], max_model_len: int = 32768) -> dict[str, Any]:
    """Summarize live 13-group vLLM admission blocks into conv, SWA, global, and DSpark totals."""
    conv_b = 0
    swa_b = 0
    full_b = 0
    dsp_b = 0
    for g in kv_groups:
        adm = g.get("max_admission_blocks_per_request")
        cls_name = str(g.get("manager_cls", ""))
        bs = int(g.get("block_size") or 64)
        if g.get("is_conv"):
            conv_b += int(adm or 0)
        elif adm is None:
            full_b += max_model_len // max(bs, 1)
        elif "DFlash" in cls_name:
            dsp_b += int(adm)
        else:
            swa_b += int(adm)
    tot = conv_b + swa_b + full_b + dsp_b
    return {
        "conv_blocks": conv_b,
        "swa_blocks": swa_b,
        "global_attn_blocks": full_b,
        "dspark_blocks": dsp_b,
        "total_blocks": tot,
        "conv_share_pct": round(100.0 * conv_b / max(tot, 1), 2),
    }


def worker_boot_capacity_64k(
    out_dir: Path,
    arm_tag: str,
    pr69181: bool,
    max_num_batched_tokens: int,
    kv_cache_dtype: str,
    gpu_mem_util: float,
    max_model_len: int,
) -> None:
    """Introspect live 13-group admission blocks and KV capacity under tight VRAM or 64K context."""
    _require_real_cuda()
    import torch
    from vllm import LLM

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    patch_info = set_pr69181_patch_state(pr69181)
    rec: dict[str, Any] = {
        "worker": "r4_boot_capacity",
        "arm_tag": arm_tag,
        "pr69181": pr69181,
        "max_num_batched_tokens": max_num_batched_tokens,
        "kv_cache_dtype": kv_cache_dtype,
        "gpu_memory_utilization": gpu_mem_util,
        "max_model_len": max_model_len,
        "gpu_name": torch.cuda.get_device_name(0),
        "patch_info": patch_info,
        "utc": utc_now(),
    }
    try:
        llm = LLM(
            model=INKLING_MODEL,
            trust_remote_code=True,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_mem_util,
            kv_cache_dtype=kv_cache_dtype,
            enable_prefix_caching=True,
            language_model_only=True,
            enforce_eager=True,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": "probabilistic",
            },
        )
        ec = llm.llm_engine.engine_core.engine_core
        sched = ec.scheduler
        mgr = sched.kv_cache_manager
        bp = getattr(mgr, "block_pool", None)
        total_gpu_blocks = int(getattr(bp, "num_gpu_blocks", 0)) if bp is not None else 0
        st_mgrs = list(mgr.coordinator.single_type_managers)
        kv_groups = []
        for gid, sm in enumerate(st_mgrs):
            grp = getattr(sm, "kv_cache_group", None)
            l_names = list(getattr(grp, "layer_names", ())) if grp is not None else []
            cls_name = type(sm).__name__
            is_conv = any("conv" in ln.lower() for ln in l_names) or "Sconv" in cls_name
            max_adm = getattr(sm, "max_admission_blocks_per_request", None)
            kv_groups.append({
                "group_id": gid,
                "manager_cls": cls_name,
                "is_conv": is_conv,
                "num_layers": len(l_names),
                "block_size": int(getattr(sm, "block_size", 0)),
                "max_admission_blocks_per_request": int(max_adm) if max_adm is not None else None,
            })
        blk_sum = summarize_group_blocks(kv_groups, max_model_len=max_model_len)
        rec.update({
            "status": "ok",
            "boot_succeeded": True,
            "total_gpu_blocks": total_gpu_blocks,
            "block_summary": blk_sum,
            "est_max_concurrency_x": round(total_gpu_blocks / max(blk_sum["total_blocks"], 1), 2),
            "kv_groups": kv_groups,
        })
    except Exception as exc:  # noqa: BLE001
        rec.update({
            "status": "boot_failed",
            "boot_succeeded": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        })
    write_json(out_dir / f"r4_cap_{arm_tag}.json", rec)


def worker_live_serve_custom(
    out_dir: Path,
    arm_tag: str,
    pr69181: bool,
    max_num_batched_tokens: int,
    kv_cache_dtype: str,
    gpu_mem_util: float,
    max_num_seqs: int,
    profile: str,
    port: int,
) -> None:
    """Run live vllm serve repeated-trial benchmark under tight VRAM or high-concurrency scheduling."""
    _require_real_cuda()
    import torch

    patch_info = set_pr69181_patch_state(pr69181)
    srv_log = out_dir / f"vllm_serve_{arm_tag}.log"
    rec: dict[str, Any] = {
        "worker": "r4_live_serve_custom",
        "arm_tag": arm_tag,
        "pr69181": pr69181,
        "max_num_batched_tokens": max_num_batched_tokens,
        "kv_cache_dtype": kv_cache_dtype,
        "gpu_memory_utilization": gpu_mem_util,
        "max_num_seqs": max_num_seqs,
        "profile": profile,
        "patch_info": patch_info,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }

    try:
        import aiohttp  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aiohttp"], check=True)

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", INKLING_MODEL,
        "--trust-remote-code",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", "32768",
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--max-num-seqs", str(max_num_seqs),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--kv-cache-dtype", kv_cache_dtype,
        "--enable-prefix-caching",
        "--language-model-only",
        "--speculative-config",
        json.dumps({"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}),
    ]

    proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

        ready = False
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 360:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited prematurely with rc={proc.returncode}")
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(3)
        if not ready:
            raise TimeoutError("vllm serve did not become healthy within 360s")

        rec["server_ready_s"] = round(time.perf_counter() - t0, 2)
        log_txt = srv_log.read_text(encoding="utf-8", errors="replace")
        rec["vllm_startup_metrics"] = _parse_vllm_log_metrics(log_txt)

        if profile == "tight48":
            workloads = [
                ("8k_c16", 8192, 16, 128),
                ("16k_c16", 16384, 16, 128),
                ("24k_c12", 24576, 12, 128),
                ("30k_c6", 28672, 6, 128),
            ]
        elif profile == "sched96":
            workloads = [
                ("16k_c16", 16384, 16, 128),
                ("16k_c48", 16384, 48, 128),
                ("24k_c16", 24576, 16, 128),
            ]
        else:
            raise ValueError(f"Unknown profile: {profile}")

        res = asyncio.run(_run_serving_suite_against_server(port, INKLING_MODEL, workloads, n_repeats=3))
        rec.update(res)
        final_log = srv_log.read_text(encoding="utf-8", errors="replace")
        rec["jit_warning_count"] = final_log.count("jit_monitor")
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
        if srv_log.exists():
            rec["server_log_tail"] = srv_log.read_text(encoding="utf-8", errors="replace")[-2500:]
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
    write_json(out_dir / f"r4_serve_{arm_tag}.json", rec)


def _run_worker(args_list: list[str], timeout_s: int = 1500) -> int:
    cmd = [worker_python(), str(Path(__file__).resolve()), *args_list]
    log(f"Round 4 B1 worker: {' '.join(args_list)}")
    res = subprocess.run(cmd, timeout=timeout_s)
    return res.returncode


def run_master(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    setup_rec = step_setup(out_dir)

    # 1. 64K Long-Context Capacity & 48 GB Tight-VRAM Boot Introspection
    cap_specs = (
        ("cap64k_tight50_stock_b8192_bf16", 0, 8192, "auto", 0.50, 65536),
        ("cap64k_tight50_tuned_b2048_bf16", 0, 2048, "auto", 0.50, 65536),
        ("cap64k_tight50_pr69181_b8192_bf16", 1, 8192, "auto", 0.50, 65536),
        ("cap64k_tight50_pr69181_b2048_bf16", 1, 2048, "auto", 0.50, 65536),
        ("cap64k_tight50_pr69181_b2048_fp8", 1, 2048, "fp8", 0.50, 65536),
        ("cap32k_tight50_pr69181_b2048_fp8", 1, 2048, "fp8", 0.50, 32768),
    )
    cap_results = {}
    for tag, prf, mbt, kdt, util, mlen in cap_specs:
        _run_worker([
            "--mode", "cap", "--out-dir", str(out_dir), "--arm-tag", tag,
            "--pr69181", str(prf), "--max-num-batched-tokens", str(mbt),
            "--kv-cache-dtype", kdt, "--gpu-mem-util", str(util), "--max-model-len", str(mlen),
        ], timeout_s=420)
        cap_results[tag] = read_json(out_dir / f"r4_cap_{tag}.json")

    # 2. Tight-VRAM (gpu_memory_utilization=0.50, ~48 GB GPU eq.) 5-Arm Live vllm serve Showdown
    tight_specs = (
        ("tight50_stock_b8192_bf16", 0, 8192, "auto", 0.50, 256),
        ("tight50_tuned_b2048_bf16", 0, 2048, "auto", 0.50, 256),
        ("tight50_pr69181_b8192_bf16", 1, 8192, "auto", 0.50, 256),
        ("tight50_pr69181_b2048_bf16", 1, 2048, "auto", 0.50, 256),
        ("tight50_pr69181_b2048_fp8", 1, 2048, "fp8", 0.50, 256),
    )
    tight_results = {}
    for idx_s, (tag, prf, mbt, kdt, util, mseqs) in enumerate(tight_specs):
        _run_worker([
            "--mode", "serve", "--out-dir", str(out_dir), "--arm-tag", tag,
            "--pr69181", str(prf), "--max-num-batched-tokens", str(mbt),
            "--kv-cache-dtype", kdt, "--gpu-mem-util", str(util),
            "--max-num-seqs", str(mseqs), "--profile", "tight48", "--port", str(8200 + idx_s),
        ], timeout_s=1500)
        tight_results[tag] = read_json(out_dir / f"r4_serve_{tag}.json")

    # 3. 96 GB High-Concurrency Chunk-Prefill & Admission Scheduling Pareto Sweep (PR #69181)
    sched_specs = (
        ("sched96_pr69181_b1024_s256", 1, 1024, "auto", 0.90, 256),
        ("sched96_pr69181_b4096_s256", 1, 4096, "auto", 0.90, 256),
        ("sched96_pr69181_b4096_s16", 1, 4096, "auto", 0.90, 16),
        ("sched96_pr69181_b2048_s16", 1, 2048, "auto", 0.90, 16),
    )
    sched_results = {}
    for idx_s, (tag, prf, mbt, kdt, util, mseqs) in enumerate(sched_specs):
        _run_worker([
            "--mode", "serve", "--out-dir", str(out_dir), "--arm-tag", tag,
            "--pr69181", str(prf), "--max-num-batched-tokens", str(mbt),
            "--kv-cache-dtype", kdt, "--gpu-mem-util", str(util),
            "--max-num-seqs", str(mseqs), "--profile", "sched96", "--port", str(8220 + idx_s),
        ], timeout_s=1500)
        sched_results[tag] = read_json(out_dir / f"r4_serve_{tag}.json")

    # 4. Run Option B2 (native SM120 FP8 KV quality & chunked/generative LoopKV selective audit) in same G4 VM!
    b2_script = SCRIPT_ROOT / "looped_lab" / "round4_kv_quality_and_loopkv_remote.py"
    b2_out = out_dir / "b2_quality"
    log("Starting Round 4 B2 (FP8 KV + LoopKV selective cross-pass quality audit) in same Blackwell G4 VM...")
    b2_rc = subprocess.run(
        [worker_python(), str(b2_script), "--mode", "master", "--out-dir", str(b2_out)],
        timeout=3600,
    ).returncode
    b2_master = read_json(b2_out / "round4_b2_master.json")

    # Revert vLLM patch cleanly
    try:
        _run_worker(["--mode", "revert", "--out-dir", str(out_dir)], timeout_s=60)
    except Exception:
        pass

    master = {
        "status": "ok",
        "utc": utc_now(),
        "gpu_name": setup_rec.get("gpu_name"),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "capacity_64k_sweep": cap_results,
        "tight_vram_serving": tight_results,
        "sched96_pareto_serving": sched_results,
        "b2_exit_code": b2_rc,
        "b2_quality_master": b2_master,
    }
    write_json(out_dir / "round4_b1_master.json", master)
    log(f"ROUND4_B1_DONE: elapsed={master['elapsed_s']}s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="master", choices=["master", "cap", "serve", "revert"])
    p.add_argument("--out-dir", type=Path, default=Path("/content/looped_lab/out_round4_b1"))
    p.add_argument("--arm-tag", default="default")
    p.add_argument("--pr69181", type=int, default=0)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--gpu-mem-util", type=float, default=0.50)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--profile", default="tight48")
    p.add_argument("--port", type=int, default=8200)
    args = p.parse_args()

    if args.mode == "master":
        run_master(args.out_dir)
    elif args.mode == "cap":
        worker_boot_capacity_64k(
            args.out_dir, args.arm_tag, bool(args.pr69181),
            args.max_num_batched_tokens, args.kv_cache_dtype, args.gpu_mem_util, args.max_model_len,
        )
    elif args.mode == "serve":
        worker_live_serve_custom(
            args.out_dir, args.arm_tag, bool(args.pr69181),
            args.max_num_batched_tokens, args.kv_cache_dtype, args.gpu_mem_util,
            args.max_num_seqs, args.profile, args.port,
        )
    elif args.mode == "revert":
        set_pr69181_patch_state(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
