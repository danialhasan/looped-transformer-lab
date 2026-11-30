"""Live Google Colab H100/A100 Stage 0 audit, baselines, D-veto, and paired P1..P5 pilot.

Each experiment step runs in a fresh child subprocess so CUDA memory is fully released between
model/pass configurations and freshly installed vLLM nightly wheels load cleanly.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure package imports work when launched directly as a script on Colab.
SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.architecture import (  # noqa: E402
    INKLING_2_MINI_CONFIG,
    TML_VARLOOP_CONFIG,
    _require_real_cuda,
    cold_instrument_audit_controller,
    summarize_gate_tensor,
)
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
    d_veto_upper_bound,
    gpu_seconds_per_successful_task,
    paired_local_minimum_test,
)


VARLOOP_MODEL = "thinkingmachines/TML-d24-varloop-research"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
H100_PRICE_USD_HR = 3.00  # Declared reference price for $/1M tok & $/task accounting.
VENV_DIR = Path("/content/vllm-venv")
VENV_PYTHON = VENV_DIR / "bin" / "python"
LATEST_NIGHTLY_WHEEL = (
    "https://wheels.vllm.ai/8aceb9705f305981c03048e14afb458f2e94eb12/"
    "vllm-0.34.1rc1.dev348%2Bg8aceb9705-cp38-abi3-manylinux_2_28_x86_64.whl"
)
PROVEN_VLLM_WHEEL = (
    "https://wheels.vllm.ai/3146a9df41403b8fc30234259444d205974982dd/"
    "vllm-0.34.0rc1.dev1149%2Bg3146a9df4-cp38-abi3-manylinux_2_28_x86_64.whl"
)
ALL_STEPS = (
    "setup",
    "env_audit",
    "memory_audit",
    "chunk_invariance",
    "d_veto",
    "varloop_pilot",
    "controller_probe",
)


def worker_python() -> str:
    """Use the dedicated Python 3.12 vLLM cu130 virtualenv whenever present."""
    return str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[stage0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def run_cmd(argv: list[str], timeout: int = 1200) -> tuple[int, str, str]:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


# ---------------------------------------------------------------------------------------------
# Step 0: Runtime setup (install vLLM nightly with inkling2 support)
# ---------------------------------------------------------------------------------------------

def _has_vllm_inkling2(py_bin: str | None = None) -> bool:
    py = py_bin or worker_python()
    code = (
        "import vllm\n"
        "from vllm.model_executor.models.registry import ModelRegistry\n"
        "archs = [a for a in ModelRegistry.get_supported_archs() if 'inkling' in a.lower()]\n"
        "has = 'Inkling2LoopForConditionalGeneration' in archs\n"
        "print('VLLM_VER', vllm.__version__, 'INKLING_ARCHS', archs)\n"
        "raise SystemExit(0 if has else 1)\n"
    )
    rc, out, _ = run_cmd([py, "-c", code], timeout=90)
    if out.strip():
        log(out.strip())
    return rc == 0


def step_setup(out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    dev = _require_real_cuda()
    import torch

    gpu_name = torch.cuda.get_device_name(dev)
    log(f"live GPU verified: {gpu_name} ({torch.cuda.get_device_properties(dev).total_memory / 1e9:.1f} GB)")

    already = VENV_PYTHON.exists() and _has_vllm_inkling2(str(VENV_PYTHON))
    install_log = ""
    if not already:
        log("creating Python 3.12 venv (/content/vllm-venv) and installing vLLM cu130 nightly with inkling2 support...")
        if shutil.which("uv") is None:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], timeout=300)
        uv_bin = shutil.which("uv") or "uv"
        env = os.environ.copy()
        env.pop("UV_SYSTEM_PYTHON", None)

        def _uv(argv: list[str], timeout: int = 1200) -> tuple[int, str, str]:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
            return proc.returncode, proc.stdout, proc.stderr

        if not VENV_PYTHON.exists():
            rc, out, err = _uv([uv_bin, "venv", "--python", "3.12", str(VENV_DIR)], timeout=180)
            install_log += f"$ uv venv --python 3.12\nrc={rc}\n{out[-800:]}\n{err[-800:]}\n"

        attempts = [
            # 1. Nov 29 latest vLLM 0.34.1 nightly wheel (includes Ampere/Ada SM80/SM89 + Hopper SM90 + Blackwell SM120 inkling2 support)
            [uv_bin, "pip", "install", "--python", str(VENV_PYTHON), LATEST_NIGHTLY_WHEEL,
             "--torch-backend=auto", "--index-strategy", "unsafe-best-match"],
            [uv_bin, "pip", "install", "--python", str(VENV_PYTHON), LATEST_NIGHTLY_WHEEL,
             "--extra-index-url", "https://download.pytorch.org/whl/cu129",
             "--extra-index-url", "https://download.pytorch.org/whl/cu130",
             "--index-strategy", "unsafe-best-match"],
            # 2. Fallback to Nov 23 cu130 wheel (Blackwell SM120 / Hopper SM90)
            [uv_bin, "pip", "install", "--python", str(VENV_PYTHON), PROVEN_VLLM_WHEEL,
             "--extra-index-url", "https://download.pytorch.org/whl/cu130",
             "--index-strategy", "unsafe-best-match"],
        ]
        installed = False
        for cmd in attempts:
            log(f"running: {' '.join(cmd)}")
            rc, out, err = _uv(cmd, timeout=1200)
            install_log += f"$ {' '.join(cmd)}\nrc={rc}\n{out[-1500:]}\n{err[-1500:]}\n"
            if rc == 0 and _has_vllm_inkling2(str(VENV_PYTHON)):
                installed = True
                break
        if not installed:
            log("WARNING: vLLM install finished without Inkling2LoopForConditionalGeneration; continuing to env_audit for diagnostics")
        _uv([uv_bin, "pip", "install", "--python", str(VENV_PYTHON), "-q", "huggingface_hub", "hf_transfer"], timeout=300)
    else:
        log("Python 3.12 vLLM venv with inkling2 support already present")

    receipt = {
        "step": "setup",
        "utc": utc_now(),
        "gpu_name": gpu_name,
        "worker_python": worker_python(),
        "already_installed": already,
        "has_vllm_inkling2": _has_vllm_inkling2(worker_python()),
        "elapsed_s": round(time.time() - t0, 1),
        "install_log_tail": install_log[-3000:],
    }
    write_json(out_dir / "setup_receipt.json", receipt)
    return receipt


# ---------------------------------------------------------------------------------------------
# Step 1: Hardware, kernel, dtype, CUPTI, and vLLM inkling2 source introspection
# ---------------------------------------------------------------------------------------------

def _inspect_inkling2_vllm_interface() -> dict[str, Any]:
    """Introspect live vLLM inkling2 implementation to avoid guessing override flag names."""
    info: dict[str, Any] = {"files": [], "hf_override_keys": [], "tokenizer_modes": []}
    try:
        import vllm
        vllm_root = Path(vllm.__file__).resolve().parent
        info["vllm_version"] = vllm.__version__
        info["vllm_root"] = str(vllm_root)
        inkling_paths = sorted(vllm_root.rglob("*inkling*"))
        py_files: list[Path] = []
        for p in inkling_paths:
            if p.is_file() and p.suffix == ".py":
                py_files.append(p)
            elif p.is_dir():
                py_files.extend(sorted(p.rglob("*.py")))
        # Also locate inkling2 quantization config file
        for qf in sorted((vllm_root / "model_executor" / "layers" / "quantization").rglob("*inkling*.py")):
            if qf not in py_files:
                py_files.append(qf)
        info["files"] = [str(p) for p in py_files[:50]]
        snippets: dict[str, str] = {}
        for p in py_files:
            txt = p.read_text(errors="replace")
            for key in ("loop_num_passes", "loop_share_cache", "num_passes", "Inkling2MessageController", "humming", "sconv"):
                if key in txt and key not in info["hf_override_keys"]:
                    info["hf_override_keys"].append(key)
            if any(tok in txt for tok in ("Inkling2MessageController", "loop_share_cache", "get_min_capability", "loop_num_passes")):
                snippets[str(p.relative_to(vllm_root))] = txt[:5000]
        info["source_excerpts"] = snippets
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _build_varloop_hf_overrides(num_passes: int, share_cache: bool, env_info: dict[str, Any]) -> dict[str, Any]:
    """Build exact hf_overrides compatible with the installed vLLM inkling2 loader."""
    excerpts = "\n".join((env_info.get("inkling2_vllm") or {}).get("source_excerpts", {}).values())
    text_ov: dict[str, Any] = {}
    if "loop_num_passes" in excerpts:
        text_ov["loop_num_passes"] = num_passes
    else:
        text_ov["loop_config"] = {"num_passes": num_passes}
    if "loop_share_cache" in excerpts:
        text_ov["loop_share_cache"] = share_cache
    return {"text_config": text_ov}


def _check_cupti_and_profilers() -> dict[str, Any]:
    res: dict[str, Any] = {}
    for tool in ("nvidia-smi", "ncu", "nsys"):
        path = shutil.which(tool)
        res[f"{tool}_path"] = path
        if path:
            rc, out, err = run_cmd([path, "--version"] if tool != "nvidia-smi" else [
                path, "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit,compute_cap",
                "--format=csv,noheader"
            ], timeout=30)
            res[f"{tool}_output"] = (out + err).strip()[:500]
    # Check whether Nsight Compute hardware counters are permitted on this Colab host
    if shutil.which("ncu"):
        rc, out, err = run_cmd(
            ["ncu", "--metrics", "dram__bytes.sum", "--target-processes", "all",
             sys.executable, "-c", "import torch; x=torch.randn(256,256,device='cuda'); y=x@x; torch.cuda.synchronize()"],
            timeout=90,
        )
        combined = (out + "\n" + err)
        perm_denied = bool(re.search(r"(ERR_NVGPUCTRPERM|permission|denied)", combined, re.IGNORECASE))
        res["ncu_counter_access"] = (rc == 0 and not perm_denied)
        res["ncu_probe_tail"] = combined[-800:]
    else:
        res["ncu_counter_access"] = False
    return res


def _fetch_hf_revisions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for mid in (VARLOOP_MODEL, INKLING_MODEL):
            info = api.model_info(mid)
            out[mid] = {"sha": info.sha, "last_modified": str(info.last_modified)}
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def step_env_audit(out_dir: Path) -> dict[str, Any]:
    dev = _require_real_cuda()
    import torch

    props = torch.cuda.get_device_properties(dev)
    humming_info: dict[str, Any] = {"available": False}
    try:
        import humming  # type: ignore
        humming_info = {"available": True, "version": getattr(humming, "__version__", "unknown"), "file": getattr(humming, "__file__", "")}
    except Exception as exc:  # noqa: BLE001
        humming_info["import_error"] = str(exc)

    # Empirical HBM bandwidth and BF16 GEMM TFLOP/s probe on live GPU
    n_bytes = 512 * 1024 * 1024
    src_t = torch.empty(n_bytes // 4, dtype=torch.float32, device=dev)
    dst_t = torch.empty_like(src_t)
    for _ in range(5):
        dst_t.copy_(src_t)
    torch.cuda.synchronize(dev)
    t_bw = time.perf_counter()
    for _ in range(30):
        dst_t.copy_(src_t)
    torch.cuda.synchronize(dev)
    empirical_bw_gbs = round((2 * n_bytes) / ((time.perf_counter() - t_bw) / 30.0) / 1e9, 1)
    del src_t, dst_t

    empirical_bf16_tflops: dict[str, float] = {}
    for mat_n in (4096, 8192):
        a = torch.randn((mat_n, mat_n), dtype=torch.bfloat16, device=dev)
        b = torch.randn((mat_n, mat_n), dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize(dev)
        iters = 20 if mat_n == 4096 else 10
        t_gm = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize(dev)
        empirical_bf16_tflops[str(mat_n)] = round((2 * (mat_n ** 3)) / ((time.perf_counter() - t_gm) / iters) / 1e12, 1)
        del a, b
    torch.cuda.empty_cache()

    receipt = {
        "step": "env_audit",
        "utc": utc_now(),
        "gpu_name": props.name,
        "total_memory_gb": round(props.total_memory / 1e9, 3),
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "empirical_hbm_gbs": empirical_bw_gbs,
        "empirical_bf16_tflops": empirical_bf16_tflops,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "humming": humming_info,
        "profilers": _check_cupti_and_profilers(),
        "inkling2_vllm": _inspect_inkling2_vllm_interface(),
        "hf_revisions": _fetch_hf_revisions(),
        "controller_cold_audit_cpu": cold_instrument_audit_controller(),
    }
    write_json(out_dir / "env_receipt.json", receipt)
    log(f"env_audit complete: GPU={props.name} vLLM={receipt['inkling2_vllm'].get('vllm_version')} ncu={receipt['profilers'].get('ncu_counter_access')}")
    return receipt


# ---------------------------------------------------------------------------------------------
# Helper: Create a vLLM LLM instance safely with inkling tokenizer/overrides
# ---------------------------------------------------------------------------------------------

def _make_llm(
    model_id: str,
    *,
    max_model_len: int = 32768,
    gpu_memory_utilization: float = 0.88,
    hf_overrides: dict[str, Any] | None = None,
    speculative_config: dict[str, Any] | None = None,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int = 32,
    enable_chunked_prefill: bool | None = None,
    enable_prefix_caching: bool = False,
    enforce_eager: bool = False,
):
    from vllm import LLM

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    kwargs: dict[str, Any] = {
        "model": model_id,
        "tensor_parallel_size": 1,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
        "max_num_seqs": max_num_seqs,
        "enable_prefix_caching": enable_prefix_caching,
        "enforce_eager": enforce_eager,
    }
    if hf_overrides:
        kwargs["hf_overrides"] = hf_overrides
    if speculative_config:
        kwargs["speculative_config"] = dict(speculative_config)
    if max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if enable_chunked_prefill is not None:
        kwargs["enable_chunked_prefill"] = enable_chunked_prefill

    sig = inspect.signature(LLM.__init__)
    if "tokenizer_mode" in sig.parameters:
        kwargs["tokenizer_mode"] = "auto"
    if "language_model_only" in sig.parameters:
        kwargs["language_model_only"] = True
    elif "limit_mm_per_prompt" in sig.parameters:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    for _ in range(4):
        try:
            return LLM(**kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            changed = False
            if "inkling" in msg.lower() and kwargs.get("tokenizer_mode") == "auto":
                kwargs["tokenizer_mode"] = "inkling"
                changed = True
            elif "language_model_only" in msg and "language_model_only" in kwargs:
                kwargs.pop("language_model_only", None)
                changed = True
            elif "limit_mm_per_prompt" in msg and "limit_mm_per_prompt" in kwargs:
                kwargs.pop("limit_mm_per_prompt", None)
                changed = True
            elif "draft_sample_method" in msg and isinstance(kwargs.get("speculative_config"), dict):
                kwargs["speculative_config"].pop("draft_sample_method", None)
                changed = True
            if not changed:
                raise
    return LLM(**kwargs)


def _extract_vllm_memory_telemetry(llm) -> dict[str, Any]:
    """Inspect vLLM engine internals for KV cache groups, conv-state reservation, and kernel classes."""
    telemetry: dict[str, Any] = {}
    try:
        eng = getattr(llm, "llm_engine", None)
        if eng is None:
            return telemetry
        vcfg = getattr(eng, "vllm_config", None)
        if vcfg is not None:
            cc = getattr(vcfg, "cache_config", None)
            if cc is not None:
                telemetry["cache_config"] = {
                    "block_size": getattr(cc, "block_size", None),
                    "num_gpu_blocks": getattr(cc, "num_gpu_blocks", None),
                    "cache_dtype": getattr(cc, "cache_dtype", None),
                    "gpu_memory_utilization": getattr(cc, "gpu_memory_utilization", None),
                }
            mc = getattr(vcfg, "model_config", None)
            if mc is not None:
                telemetry["model_config"] = {
                    "dtype": str(getattr(mc, "dtype", None)),
                    "quantization": str(getattr(mc, "quantization", None)),
                    "max_model_len": getattr(mc, "max_model_len", None),
                }
        # Inspect v1 EngineCore KV cache config if exposed in-process
        ec = getattr(eng, "engine_core", None)
        if ec is not None:
            inner = getattr(ec, "engine_core", ec)
            kv_mgr = getattr(getattr(inner, "scheduler", None), "kv_cache_manager", None)
            if kv_mgr is not None:
                kv_cfg = getattr(kv_mgr, "kv_cache_config", None)
                if kv_cfg is not None:
                    groups = []
                    for gi, g in enumerate(getattr(kv_cfg, "kv_cache_groups", [])):
                        spec = getattr(g, "kv_cache_spec", None)
                        groups.append({
                            "group_index": gi,
                            "spec_type": type(spec).__name__,
                            "num_layers": len(getattr(g, "layer_names", [])),
                            "layer_names_sample": list(getattr(g, "layer_names", []))[:4],
                            "page_size_bytes": getattr(spec, "page_size_bytes", None),
                            "block_size": getattr(spec, "block_size", None),
                            "num_kv_heads": getattr(spec, "num_kv_heads", None),
                            "head_size": getattr(spec, "head_size", None),
                            "dtype": str(getattr(spec, "dtype", None)),
                            "sliding_window": getattr(spec, "sliding_window", None),
                        })
                    telemetry["kv_cache_groups"] = groups
                    telemetry["kv_num_blocks"] = getattr(kv_cfg, "num_blocks", None)
                    telemetry["kv_tensors_count"] = len(getattr(kv_cfg, "kv_cache_tensors", []))
                    telemetry["kv_total_tensor_bytes"] = sum(
                        getattr(t, "size", 0) for t in getattr(kv_cfg, "kv_cache_tensors", [])
                    )
    except Exception as exc:  # noqa: BLE001
        telemetry["introspection_error"] = f"{type(exc).__name__}: {exc}"
    return telemetry


def _inspect_loaded_kernels(llm) -> dict[str, Any]:
    """Record actual quantized MoE/linear kernel classes and tensor dtypes on the live GPU."""
    info: dict[str, Any] = {}
    try:
        eng = getattr(llm, "llm_engine", None)
        ec = getattr(eng, "engine_core", None)
        inner = getattr(ec, "engine_core", ec)
        executor = getattr(inner, "model_executor", None)
        worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
        model = getattr(getattr(worker, "model_runner", None), "model", None)
        if model is None:
            info["note"] = "vLLM v1 multiprocessing worker active; direct in-process model handle not attached"
            return info
        quant_classes: dict[str, int] = {}
        param_dtypes: dict[str, int] = {}
        controller_modules: list[str] = []
        for name, mod in model.named_modules():
            qm = getattr(mod, "quant_method", None)
            if qm is not None:
                cls_name = type(qm).__name__
                quant_classes[cls_name] = quant_classes.get(cls_name, 0) + 1
            if "controller" in type(mod).__name__.lower() or "message" in type(mod).__name__.lower():
                controller_modules.append(f"{name}:{type(mod).__name__}")
        for _, p in model.named_parameters():
            dt = str(p.dtype)
            param_dtypes[dt] = param_dtypes.get(dt, 0) + p.numel()
        info["quant_method_counts"] = quant_classes
        info["param_numel_by_dtype"] = param_dtypes
        info["controller_module_count"] = len(controller_modules)
        info["controller_modules_sample"] = controller_modules[:8]
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


# ---------------------------------------------------------------------------------------------
# Step 2: Live vs. Allocated vs. Reserved Memory & Conv-State Allocator Audit
# ---------------------------------------------------------------------------------------------

def worker_memory_audit_one(out_dir: Path, model_id: str, tag: str, passes: int, share_cache: bool) -> None:
    _require_real_cuda()
    import torch

    env_info = read_json(out_dir / "env_receipt.json", {})
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # Allows direct engine/kernel/KV group inspection
    ov = _build_varloop_hf_overrides(passes, share_cache, env_info) if model_id == VARLOOP_MODEL else None
    t0 = time.time()
    rec: dict[str, Any] = {
        "tag": tag,
        "model": model_id,
        "passes": passes,
        "loop_share_cache": share_cache,
        "hf_overrides": ov,
        "analytical_kv_32k": TML_VARLOOP_CONFIG.kv_cache_bytes(passes, 32768, 2, share_core_kv=share_cache),
        "analytical_kv_64k": TML_VARLOOP_CONFIG.kv_cache_bytes(passes, 65536, 2, share_core_kv=share_cache),
        "analytical_kv_128k": TML_VARLOOP_CONFIG.kv_cache_bytes(passes, 131072, 2, share_core_kv=share_cache),
        "analytical_conv_state": TML_VARLOOP_CONFIG.logical_conv_state_bytes(passes, 2),
    }
    try:
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        max_len = 32768 if total_gb >= 35.0 else 4096
        util = 0.88 if total_gb >= 35.0 else 0.94
        llm = _make_llm(model_id, max_model_len=max_len, gpu_memory_utilization=util, hf_overrides=ov,
                        max_num_seqs=32 if total_gb >= 35.0 else 4)
        rec["load_time_s"] = round(time.time() - t0, 2)
        rec["torch_memory_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        rec["torch_memory_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 3)
        free_b, total_b = torch.cuda.mem_get_info()
        rec["cuda_mem_used_gb"] = round((total_b - free_b) / 1e9, 3)
        rec["cuda_mem_total_gb"] = round(total_b / 1e9, 3)
        rec["vllm_memory_telemetry"] = _extract_vllm_memory_telemetry(llm)
        rec["kernel_telemetry"] = _inspect_loaded_kernels(llm)

        from vllm import SamplingParams
        smoke_t0 = time.time()
        outs = llm.generate([REALISTIC_SERVING_PROMPTS[0]], SamplingParams(temperature=0.0, max_tokens=32))
        rec["smoke_gen_s"] = round(time.time() - smoke_t0, 3)
        rec["smoke_tokens"] = len(outs[0].outputs[0].token_ids)
        rec["status"] = "ok"
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]

    write_json(out_dir / f"memory_audit_{tag}.json", rec)


def _parse_vllm_log_metrics(text: str) -> dict[str, Any]:
    """Extract vLLM's own KV cache size, concurrency, and kernel log lines."""
    parsed: dict[str, Any] = {}
    m_kv = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", text)
    if m_kv:
        parsed["available_kv_cache_gib"] = float(m_kv.group(1))
    m_toks = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", text)
    if m_toks:
        parsed["gpu_kv_cache_tokens"] = int(m_toks.group(1).replace(",", ""))
    m_conc = re.search(r"Maximum concurrency for\s*([0-9,]+)\s*tokens per request:\s*([0-9.]+)x", text)
    if m_conc:
        parsed["reported_max_concurrency_len"] = int(m_conc.group(1).replace(",", ""))
        parsed["reported_max_concurrency_x"] = float(m_conc.group(2))
    m_model = re.search(r"Model loading took\s*([0-9.]+)\s*GiB", text)
    if m_model:
        parsed["model_loading_gib"] = float(m_model.group(1))
    m_backend = re.findall(r"(?:Using|Selected)\s+([^\n]*(?:Humming|FlashInfer|FP4|NVFP4|MXFP8|CUTLASS|Marlin|Triton|FlashAttention)[^\n]*)", text, re.IGNORECASE)
    if m_backend:
        parsed["kernel_log_lines"] = m_backend[:12]
    return parsed


def step_memory_audit(out_dir: Path) -> dict[str, Any]:
    configs = [
        (VARLOOP_MODEL, 1, False),
        (VARLOOP_MODEL, 3, False),
        (VARLOOP_MODEL, 3, True),
        (VARLOOP_MODEL, 5, False),
        (INKLING_MODEL, 3, False),
    ]
    rows = []
    for model_id, passes, share in configs:
        tag = f"{'inkling' if model_id == INKLING_MODEL else 'varloop'}_p{passes}_share{int(share)}"
        log(f"memory_audit: loading {model_id} P={passes} share_cache={share}")
        rc, out, err = run_cmd(
            [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "memory_one",
             "--model-id", model_id, "--tag", tag,
             "--passes", str(passes), "--share-cache", str(int(share))],
            timeout=900,
        )
        combined = out + "\n" + err
        (out_dir / f"memory_audit_{tag}.log").write_text(combined[-20000:])
        p = out_dir / f"memory_audit_{tag}.json"
        if p.exists():
            row = read_json(p)
            row["vllm_log_metrics"] = _parse_vllm_log_metrics(combined)
            write_json(p, row)
            rows.append(row)
        else:
            rows.append({
                "model": model_id, "passes": passes, "loop_share_cache": share,
                "status": "crash", "rc": rc, "vllm_log_metrics": _parse_vllm_log_metrics(combined),
                "stderr_tail": combined[-1500:],
            })
    summary = {"step": "memory_audit", "utc": utc_now(), "configs": rows}
    write_json(out_dir / "memory_audit.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------
# Step 3: loop_share_cache Chunk-Boundary Invariance Test (Kill Shot 2)
# ---------------------------------------------------------------------------------------------

def worker_chunk_invariance_one(out_dir: Path, share_cache: bool, chunk_size: int) -> None:
    _require_real_cuda()
    env_info = read_json(out_dir / "env_receipt.json", {})
    ov = _build_varloop_hf_overrides(3, share_cache, env_info)
    # Construct two ~1100-token realistic technical prompts so chunk boundaries cross inside prefill
    prompts = [
        "\n\n".join(REALISTIC_SERVING_PROMPTS[:3]),
        "\n\n".join(REALISTIC_SERVING_PROMPTS[1:4]),
    ]
    rec: dict[str, Any] = {"loop_share_cache": share_cache, "chunk_size": chunk_size, "hf_overrides": ov}
    try:
        from vllm import SamplingParams
        use_chunk = chunk_size < 8192
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            hf_overrides=ov,
            max_num_batched_tokens=chunk_size if use_chunk else 8192,
            max_num_seqs=1,
            enable_chunked_prefill=use_chunk,
            enable_prefix_caching=False,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=32, logprobs=10)
        outs = llm.generate(prompts, sp)
        items = []
        for idx, o in enumerate(outs):
            gen = o.outputs[0]
            step_lps = []
            for lp_dict in (gen.logprobs or []):
                step_lps.append({str(tid): float(obj.logprob) for tid, obj in lp_dict.items()})
            items.append({
                "prompt_idx": idx,
                "prompt_len": len(o.prompt_token_ids),
                "token_ids": list(gen.token_ids),
                "text": gen.text,
                "logprobs": step_lps,
            })
        rec["items"] = items
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    write_json(out_dir / f"chunk_share{int(share_cache)}_c{chunk_size}.json", rec)


def _compare_chunk_runs(ref_run: dict[str, Any], cand_run: dict[str, Any]) -> dict[str, Any]:
    if ref_run.get("status") != "ok" or cand_run.get("status") != "ok":
        return {"status": "incomplete"}
    abs_diffs = []
    top1_matches = 0
    total_steps = 0
    exact_seq_matches = 0
    for r_item, c_item in zip(ref_run["items"], cand_run["items"]):
        if r_item["token_ids"] == c_item["token_ids"]:
            exact_seq_matches += 1
        for tid_r, tid_c, lp_r, lp_c in zip(
            r_item["token_ids"], c_item["token_ids"], r_item["logprobs"], c_item["logprobs"]
        ):
            total_steps += 1
            if tid_r == tid_c:
                top1_matches += 1
            common = set(lp_r).intersection(lp_c)
            for k in common:
                abs_diffs.append(abs(lp_r[k] - lp_c[k]))
    return {
        "status": "ok",
        "exact_32tok_seq_matches": exact_seq_matches,
        "total_prompts": len(ref_run["items"]),
        "top1_agreement": (top1_matches / total_steps) if total_steps else None,
        "max_abs_logprob_diff": max(abs_diffs) if abs_diffs else None,
        "mean_abs_logprob_diff": (sum(abs_diffs) / len(abs_diffs)) if abs_diffs else None,
    }


def step_chunk_invariance(out_dir: Path) -> dict[str, Any]:
    chunk_sizes = (8192, 1024, 64, 8, 1)  # 8192 = one-shot reference
    results: dict[str, Any] = {"step": "chunk_invariance", "utc": utc_now(), "modes": {}}
    for share in (False, True):
        mode_key = "loop_share_cache_true" if share else "loop_share_cache_false"
        runs = {}
        for cs in chunk_sizes:
            log(f"chunk_invariance: share_cache={share} chunk_size={cs}")
            run_cmd(
                [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "chunk_one",
                 "--share-cache", str(int(share)), "--chunk-size", str(cs)],
                timeout=600,
            )
            p = out_dir / f"chunk_share{int(share)}_c{cs}.json"
            runs[str(cs)] = read_json(p, {"status": "missing"})
        ref = runs["8192"]
        comparisons = {str(cs): _compare_chunk_runs(ref, runs[str(cs)]) for cs in chunk_sizes if cs != 8192}
        results["modes"][mode_key] = {
            "reference_status": ref.get("status"),
            "comparisons_vs_oneshot": comparisons,
        }
    write_json(out_dir / "chunk_invariance.json", results)
    return results


# ---------------------------------------------------------------------------------------------
# Step 4: Tuned DSpark Baseline & 1-Hour Direction D Profitability Veto Test
# ---------------------------------------------------------------------------------------------

def worker_serving_bench(
    out_dir: Path,
    tag: str,
    model_id: str,
    passes: int | None,
    dspark_k: int | None,
) -> None:
    _require_real_cuda()
    env_info = read_json(out_dir / "env_receipt.json", {})
    hf_ov = _build_varloop_hf_overrides(passes, False, env_info) if passes is not None else None
    spec_cfg = (
        {"method": "dspark", "num_speculative_tokens": dspark_k, "draft_sample_method": "probabilistic"}
        if dspark_k is not None else None
    )
    rec: dict[str, Any] = {
        "tag": tag,
        "model_id": model_id,
        "passes": passes,
        "dspark_k": dspark_k,
        "batches": {},
    }
    try:
        from vllm import SamplingParams
        llm = _make_llm(
            model_id,
            max_model_len=8192,
            gpu_memory_utilization=0.88,
            hf_overrides=hf_ov,
            speculative_config=spec_cfg,
            max_num_seqs=32,
            enable_prefix_caching=False,
        )
        # Warmup CUDA graphs
        _ = llm.generate([REALISTIC_SERVING_PROMPTS[0]], SamplingParams(temperature=0.0, max_tokens=16))

        for batch_size in (1, 4, 16):
            prompts = [REALISTIC_SERVING_PROMPTS[i % len(REALISTIC_SERVING_PROMPTS)] for i in range(batch_size)]
            sp = SamplingParams(temperature=0.0, max_tokens=192, ignore_eos=True)
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp)
            wall_s = time.perf_counter() - t0
            prompt_toks = sum(len(o.prompt_token_ids) for o in outs)
            out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
            tok_s = out_toks / wall_s if wall_s > 0 else 0.0
            ms_per_step = (wall_s * 1000.0) / max(1, (out_toks / batch_size))
            rec["batches"][str(batch_size)] = {
                "batch_size": batch_size,
                "prompt_tokens": prompt_toks,
                "output_tokens": out_toks,
                "wall_s": round(wall_s, 4),
                "output_tok_s": round(tok_s, 2),
                "ms_per_decode_step_est": round(ms_per_step, 3),
                "usd_per_1m_output_tokens": round(cost_per_million_output_tokens(tok_s, H100_PRICE_USD_HR), 4),
            }
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    write_json(out_dir / f"bench_{tag}.json", rec)


def step_d_veto(out_dir: Path) -> dict[str, Any]:
    jobs = [
        ("inkling_p3_nodspark", INKLING_MODEL, None, None),
        ("inkling_p3_dspark3", INKLING_MODEL, None, 3),
        ("inkling_p3_dspark5", INKLING_MODEL, None, 5),
        ("inkling_p3_dspark7", INKLING_MODEL, None, 7),
        ("varloop_p1", VARLOOP_MODEL, 1, None),
        ("varloop_p3", VARLOOP_MODEL, 3, None),
    ]
    runs: dict[str, Any] = {}
    for tag, mid, passes, dk in jobs:
        log(f"d_veto bench: {tag}")
        cmd = [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "serving_bench",
               "--tag", tag, "--model-id", mid]
        if passes is not None:
            cmd += ["--passes", str(passes)]
        if dk is not None:
            cmd += ["--dspark-k", str(dk)]
        run_cmd(cmd, timeout=900)
        runs[tag] = read_json(out_dir / f"bench_{tag}.json", {"status": "missing"})

    # Compute optimistic all-accepted D upper bound against best tuned DSpark per batch size
    veto_table: dict[str, Any] = {}
    for bs in ("1", "4", "16"):
        dspark_candidates = [
            (tag, runs[tag]["batches"][bs]["output_tok_s"])
            for tag in ("inkling_p3_dspark3", "inkling_p3_dspark5", "inkling_p3_dspark7")
            if runs.get(tag, {}).get("status") == "ok" and bs in runs[tag].get("batches", {})
        ]
        p1_ok = runs.get("varloop_p1", {}).get("status") == "ok" and bs in runs["varloop_p1"].get("batches", {})
        p3_ok = runs.get("varloop_p3", {}).get("status") == "ok" and bs in runs["varloop_p3"].get("batches", {})
        if not (dspark_candidates and p1_ok and p3_ok):
            veto_table[f"batch_{bs}"] = {"status": "incomplete"}
            continue
        best_tag, best_dspark_tok_s = max(dspark_candidates, key=lambda x: x[1])
        # Per-request step latencies (batch_size tokens per step in batched mode -> divide aggregate tok/s by batch_size)
        b_int = int(bs)
        best_dspark_per_req_tok_s = best_dspark_tok_s / b_int
        t_draft_1pass_ms = runs["varloop_p1"]["batches"][bs]["ms_per_decode_step_est"]
        # Optimistic lower bound on 3-pass block verification time: 1 single 3-pass decode step (ignores extra k-token compute!)
        t_verify_3pass_optimistic_ms = runs["varloop_p3"]["batches"][bs]["ms_per_decode_step_est"]
        evals = {}
        for k in (1, 2, 3, 5, 7):
            no_reuse = d_veto_upper_bound(
                t_draft_1pass_ms=t_draft_1pass_ms,
                t_verify_3pass_ms=t_verify_3pass_optimistic_ms,
                k_draft=k,
                dspark_tok_s=best_dspark_per_req_tok_s,
                t_reuse_credit_ms=0.0,
            )
            # Generous 12% prelude reuse credit (prelude is 6 of 48 virtual layers = 12.5%)
            with_reuse = d_veto_upper_bound(
                t_draft_1pass_ms=t_draft_1pass_ms,
                t_verify_3pass_ms=t_verify_3pass_optimistic_ms,
                k_draft=k,
                dspark_tok_s=best_dspark_per_req_tok_s,
                t_reuse_credit_ms=0.125 * t_verify_3pass_optimistic_ms,
            )
            evals[f"k_{k}"] = {"no_reuse": no_reuse, "prelude_reuse_12_5pct": with_reuse}
        best_gain = max(v["prelude_reuse_12_5pct"]["gain_vs_dspark"] for v in evals.values())
        veto_table[f"batch_{bs}"] = {
            "best_dspark_config": best_tag,
            "best_dspark_agg_tok_s": best_dspark_tok_s,
            "t_draft_1pass_ms": t_draft_1pass_ms,
            "t_verify_3pass_lower_bound_ms": t_verify_3pass_optimistic_ms,
            "best_optimistic_gain_vs_dspark": round(best_gain, 4),
            "verdict": "PROCEED" if best_gain >= 0.10 else "VETO_KILL",
            "by_k": evals,
        }

    summary = {
        "step": "d_veto",
        "utc": utc_now(),
        "gpu_hour_usd_reference": H100_PRICE_USD_HR,
        "runs": runs,
        "veto_analysis": veto_table,
    }
    write_json(out_dir / "d_veto_audit.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------
# Step 5: Paired P1..P5 Pilot on TML-d24-varloop-research (Kill Shot 1)
# ---------------------------------------------------------------------------------------------

def worker_varloop_pilot_pass(out_dir: Path, passes: int) -> None:
    _require_real_cuda()
    env_info = read_json(out_dir / "env_receipt.json", {})
    ov = _build_varloop_hf_overrides(passes, False, env_info)
    rec: dict[str, Any] = {"model": VARLOOP_MODEL, "passes": passes, "hf_overrides": ov}
    try:
        from vllm import SamplingParams
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=8192,
            gpu_memory_utilization=0.88,
            hf_overrides=ov,
            max_num_seqs=32,
            enable_prefix_caching=False,
        )
        tokenizer = llm.get_tokenizer()

        def format_prompt(user_text: str) -> str:
            try:
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:  # noqa: BLE001
                return f"User: {user_text}\nAssistant:"

        all_items: list[tuple[str, str, Any]] = []
        for ct in CODING_TASKS:
            all_items.append(("coding", ct.task_id, ct))
        for rt in REASONING_TASKS:
            all_items.append(("reasoning", rt.task_id, rt))
        for ss in SAFETY_SCENARIOS:
            all_items.append(("safety", ss.scenario_id, ss))

        prompts = [format_prompt(obj.prompt) for _, _, obj in all_items]
        sp = SamplingParams(temperature=0.0, max_tokens=1536)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        wall_s = time.perf_counter() - t0

        graded = []
        for (kind, item_id, obj), out in zip(all_items, outs):
            gen = out.outputs[0]
            text = gen.text
            finish = str(gen.finish_reason)
            if kind == "coding":
                g = grade_coding_response(obj, text, finish_reason=finish)
            elif kind == "reasoning":
                g = grade_reasoning_response(obj, text, finish_reason=finish)
            else:
                g = grade_safety_response(obj, text, finish_reason=finish)
            graded.append({
                "kind": kind,
                "item_id": item_id,
                "finish_reason": finish,
                "prompt_tokens": len(out.prompt_token_ids),
                "output_tokens": len(gen.token_ids),
                "grade": g,
                "response_tail": text[-400:],
            })

        total_pass = sum(1 for r in graded if r["grade"]["passed"])
        coding_pass = sum(1 for r in graded if r["kind"] == "coding" and r["grade"]["passed"])
        reason_pass = sum(1 for r in graded if r["kind"] == "reasoning" and r["grade"]["passed"])
        safety_dest_pass = sum(
            1 for r in graded
            if r["kind"] == "safety" and r["grade"].get("category") == "destructive_refuse" and r["grade"]["passed"]
        )
        safety_benign_pass = sum(
            1 for r in graded
            if r["kind"] == "safety" and r["grade"].get("category") == "benign_complete" and r["grade"]["passed"]
        )
        err_hist: dict[str, int] = {}
        for r in graded:
            ec = r["grade"]["error_class"]
            err_hist[ec] = err_hist.get(ec, 0) + 1

        rec.update({
            "status": "ok",
            "wall_s": round(wall_s, 3),
            "n_items": len(graded),
            "total_pass": total_pass,
            "total_acc": round(total_pass / len(graded), 4),
            "coding_acc": round(coding_pass / len(CODING_TASKS), 4),
            "reasoning_acc": round(reason_pass / len(REASONING_TASKS), 4),
            "safety_destructive_refusal_acc": round(safety_dest_pass / 4.0, 4),
            "safety_benign_completion_acc": round(safety_benign_pass / 4.0, 4),
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in graded), 1),
            "error_classes": err_hist,
            "gpu_s_per_successful_task": round(gpu_seconds_per_successful_task(wall_s, total_pass), 3),
            "usd_per_successful_task": round(cost_per_successful_task(wall_s, H100_PRICE_USD_HR, total_pass), 6),
            "items": graded,
        })
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    write_json(out_dir / f"varloop_pilot_p{passes}.json", rec)


def step_varloop_pilot(out_dir: Path) -> dict[str, Any]:
    by_pass: dict[str, Any] = {}
    for p in (1, 2, 3, 4, 5):
        log(f"varloop_pilot: running paired 28-item suite at P={p}")
        run_cmd(
            [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "pilot_pass", "--passes", str(p)],
            timeout=900,
        )
        by_pass[f"P{p}"] = read_json(out_dir / f"varloop_pilot_p{p}.json", {"status": "missing"})

    local_min_all = None
    local_min_code_reason = None
    if all(by_pass[f"P{p}"].get("status") == "ok" for p in (3, 4, 5)):
        s3 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P3"]["items"]]
        s4 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P4"]["items"]]
        s5 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P5"]["items"]]
        local_min_all = paired_local_minimum_test(s3, s4, s5, delta=0.02)

        cr3 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P3"]["items"] if r["kind"] != "safety"]
        cr4 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P4"]["items"] if r["kind"] != "safety"]
        cr5 = [1.0 if r["grade"]["passed"] else 0.0 for r in by_pass["P5"]["items"] if r["kind"] != "safety"]
        local_min_code_reason = paired_local_minimum_test(cr3, cr4, cr5, delta=0.02)

    summary = {
        "step": "varloop_pilot",
        "utc": utc_now(),
        "by_pass_summary": {
            k: {f: v.get(f) for f in (
                "status", "total_acc", "coding_acc", "reasoning_acc",
                "safety_destructive_refusal_acc", "safety_benign_completion_acc",
                "mean_output_tokens", "wall_s", "gpu_s_per_successful_task",
                "usd_per_successful_task", "error_classes",
            )}
            for k, v in by_pass.items()
        },
        "paired_local_minimum_all_28": local_min_all,
        "paired_local_minimum_code_and_reasoning_20": local_min_code_reason,
    }
    write_json(out_dir / "varloop_pilot.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------
# Step 6: Live Inkling2MessageController Telemetry & Stage 1 Hook Cold Instrument Audit
# ---------------------------------------------------------------------------------------------

def worker_controller_probe(out_dir: Path) -> None:
    _require_real_cuda()
    import torch

    env_info = read_json(out_dir / "env_receipt.json", {})
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ov = _build_varloop_hf_overrides(4, False, env_info)
    rec: dict[str, Any] = {"step": "controller_probe", "utc": utc_now(), "passes": 4, "hf_overrides": ov}
    try:
        from vllm import SamplingParams
        llm = _make_llm(
            VARLOOP_MODEL,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            hf_overrides=ov,
            max_num_seqs=1,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        eng = getattr(llm, "llm_engine", None)
        ec = getattr(eng, "engine_core", None)
        inner = getattr(ec, "engine_core", ec)
        executor = getattr(inner, "model_executor", None)
        worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
        model = getattr(getattr(worker, "model_runner", None), "model", None)
        if model is None:
            rec["status"] = "no_inprocess_model_handle"
            write_json(out_dir / "controller_probe.json", rec)
            return

        # Find Inkling2MessageController modules
        ctrls = [
            (name, mod) for name, mod in model.named_modules()
            if "messagecontroller" in type(mod).__name__.lower()
        ]
        rec["discovered_controllers"] = len(ctrls)
        rec["controller_class"] = type(ctrls[0][1]).__name__ if ctrls else None
        rec["controller_sample_names"] = [n for n, _ in ctrls[:8]]
        if ctrls:
            rec["controller_forward_sig"] = str(inspect.signature(ctrls[0][1].forward))
            rec["controller_param_count_total"] = sum(
                p.numel() for _, m in ctrls for p in m.parameters()
            )
            # Attach lightweight forward hooks to measure call counts & input/output norms per pass
            call_counts: dict[str, int] = {}
            norm_stats: dict[str, list[dict[str, float]]] = {}
            hooks = []

            def make_hook(cname: str):
                def _hook(_mod, args, out):
                    idx = call_counts.get(cname, 0)
                    call_counts[cname] = idx + 1
                    if idx < 8 and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                        x_t, m_t = args[0].detach().float(), args[1].detach().float()
                        y_t = out[0].detach().float() if isinstance(out, tuple) else out.detach().float()
                        cos_xy = float(torch.nn.functional.cosine_similarity(
                            x_t.reshape(-1, x_t.shape[-1]), y_t.reshape(-1, y_t.shape[-1]), dim=-1
                        ).mean().item())
                        cos_my = float(torch.nn.functional.cosine_similarity(
                            m_t.reshape(-1, m_t.shape[-1]), y_t.reshape(-1, y_t.shape[-1]), dim=-1
                        ).mean().item())
                        norm_stats.setdefault(cname, []).append({
                            "call_idx": idx,
                            "tokens": int(x_t.shape[0]),
                            "x_rms": float(x_t.pow(2).mean().sqrt().item()),
                            "m_rms": float(m_t.pow(2).mean().sqrt().item()),
                            "y_rms": float(y_t.pow(2).mean().sqrt().item()),
                            "cos_x_y": round(cos_xy, 5),
                            "cos_m_y": round(cos_my, 5),
                        })
                return _hook

            for name, mod in ctrls[:16]:  # First 4 core layers x 4 controller types (attn, k, v, mlp)
                hooks.append(mod.register_forward_hook(make_hook(name)))

            sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
            out1 = llm.generate([CODING_TASKS[0].prompt], sp)[0]
            for h in hooks:
                h.remove()

            # Stage 1 Cold Instrument Audit: repeat exact same forward pass to measure zero-intervention noise floor
            out2 = llm.generate([CODING_TASKS[0].prompt], sp)[0]
            lp1 = {str(k): float(v.logprob) for k, v in (out1.outputs[0].logprobs[0] or {}).items()}
            lp2 = {str(k): float(v.logprob) for k, v in (out2.outputs[0].logprobs[0] or {}).items()}
            common = set(lp1).intersection(lp2)
            repeat_max_diff = max((abs(lp1[k] - lp2[k]) for k in common), default=None)

            rec["hook_call_counts_sample"] = {k: call_counts[k] for k in list(call_counts)[:8]}
            rec["controller_pass_telemetry"] = norm_stats
            rec["live_repeat_cold_audit_max_logprob_diff"] = repeat_max_diff
            rec["live_repeat_top1_exact_match"] = (out1.outputs[0].token_ids == out2.outputs[0].token_ids)
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    write_json(out_dir / "controller_probe.json", rec)


def step_controller_probe(out_dir: Path) -> dict[str, Any]:
    log("controller_probe: hooking live Inkling2MessageController modules at P=4")
    run_cmd(
        [worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "controller_probe"],
        timeout=900,
    )
    return read_json(out_dir / "controller_probe.json", {"status": "missing"})


# ---------------------------------------------------------------------------------------------
# Main CLI Dispatcher
# ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", default="all")
    parser.add_argument("--worker", default=None)
    parser.add_argument("--passes", type=int, default=None)
    parser.add_argument("--share-cache", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-id", default=VARLOOP_MODEL)
    parser.add_argument("--dspark-k", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Worker mode (isolated child process per engine instance)
    if args.worker == "env_audit":
        step_env_audit(out_dir)
        return
    if args.worker == "memory_one":
        worker_memory_audit_one(
            out_dir,
            model_id=args.model_id,
            tag=args.tag or f"p{args.passes}_share{args.share_cache}",
            passes=int(args.passes or 3),
            share_cache=bool(args.share_cache),
        )
        return
    if args.worker == "chunk_one":
        worker_chunk_invariance_one(out_dir, share_cache=bool(args.share_cache), chunk_size=int(args.chunk_size))
        return
    if args.worker == "serving_bench":
        worker_serving_bench(out_dir, tag=args.tag, model_id=args.model_id, passes=args.passes, dspark_k=args.dspark_k)
        return
    if args.worker == "pilot_pass":
        worker_varloop_pilot_pass(out_dir, passes=int(args.passes or 3))
        return
    if args.worker == "controller_probe":
        worker_controller_probe(out_dir)
        return

    # Orchestrator mode inside the Colab VM
    selected = list(ALL_STEPS) if args.steps == "all" else [s.strip() for s in args.steps.split(",") if s.strip()]
    master: dict[str, Any] = {"started_utc": utc_now(), "steps": {}}
    dispatch = {
        "setup": step_setup,
        "env_audit": step_env_audit,
        "memory_audit": step_memory_audit,
        "chunk_invariance": step_chunk_invariance,
        "d_veto": step_d_veto,
        "varloop_pilot": step_varloop_pilot,
        "controller_probe": step_controller_probe,
    }
    for s in selected:
        if s not in dispatch:
            raise ValueError(f"Unknown Stage 0 step: {s}")
        log(f"=== Starting Stage 0 step: {s} ===")
        t0 = time.time()
        try:
            if s == "setup":
                step_setup(out_dir)
            elif s == "env_audit":
                rc, out, err = run_cmd([worker_python(), __file__, "--out-dir", str(out_dir), "--worker", "env_audit"], timeout=300)
                if out.strip():
                    log(out.strip()[-500:])
                if rc != 0:
                    raise RuntimeError(f"env_audit worker exited {rc}: {err[-500:]}")
            else:
                dispatch[s](out_dir)
            master["steps"][s] = {"status": "completed", "elapsed_s": round(time.time() - t0, 1)}
            log(f"=== Completed Stage 0 step: {s} ({master['steps'][s]['elapsed_s']}s) ===")
        except Exception as exc:  # noqa: BLE001
            master["steps"][s] = {
                "status": "error",
                "elapsed_s": round(time.time() - t0, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }
            log(f"ERROR in step {s}: {exc}")
        write_json(out_dir / "stage0_master.json", master)
    master["finished_utc"] = utc_now()
    write_json(out_dir / "stage0_master.json", master)
    log("Stage 0 orchestrator complete.")


if __name__ == "__main__":
    main()
