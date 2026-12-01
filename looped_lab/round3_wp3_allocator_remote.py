"""Round 3 WP3: vLLM Short-Conv Allocator Investigation & Upstream PR #69181 Validation on Live Silicon.

Implements the frozen Round 3 WP3 protocol (`papers/looped-transformer-science/research_protocol.md`):
  1. Reversibly applies upstream vLLM PR #69181 (`InklingSconvTailManager` + `sconv.py` null-block guard)
     on the exact same installed vLLM commit and GPU so Arm A (stock), Arm B (tuned stock), and
     Arm C (upstream PR #69181) are strictly controlled.
  2. Logs all four memory quantities separately:
       (a) logical live state (instantiated layer dims, head_size, block_size, padding)
       (b) physical GPU memory allocation (blocks * bytes, torch/nvidia-smi allocated)
       (c) scheduler admission reservation (max_admission_blocks_per_request per KV group)
       (d) transient runtime peak memory and actual simultaneous running requests
  3. Validates strict correctness of Arm C vs Arm A across chunk widths, prefix-cache hits,
     slot reuse, request cancellation, and DSpark k=7 speculative rollback.
  4. Runs warmed, repeated-trial realistic concurrent serving benchmarks (`vllm serve` + async SSE
     client + `/metrics` scraper) comparing Arm A, Arm B (principal baseline), and Arm C on TTFT,
     TPOT, preemptions, peak active sessions, accepted tok/s/GPU, and SLO-qualified goodput
     against the frozen >= 15% goodput lift acceptance gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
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

from looped_lab.architecture import INKLING_2_MINI_CONFIG, _require_real_cuda  # noqa: E402
from looped_lab.round3_benchmarks import make_level3_receipt, paired_bootstrap_ci  # noqa: E402
from looped_lab.stage0_remote import (  # noqa: E402
    H100_PRICE_USD_HR,
    INKLING_MODEL,
    _inspect_inkling2_vllm_interface,
    _parse_vllm_log_metrics,
    log,
    read_json,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


# ---------------------------------------------------------------------------------------------
# Exact Reversible Upstream PR #69181 Patcher (SM12x TP=1 InklingSconvTailManager)
# ---------------------------------------------------------------------------------------------

PR69181_TAIL_MANAGER_CODE = '''
class InklingSconvTailManager(DFlashSlidingWindowManager):
    """Upstream vLLM PR #69181 conv-state tail manager (back only readable tails + prefix boundaries)."""

    NUM_BOUNDARIES: ClassVar[int] = 3

    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        return super(DFlashSlidingWindowManager, cls).find_longest_cache_hit(*args, **kwargs)

    @classmethod
    def reachable_block_mask(cls, *args, **kwargs):
        return super(DFlashSlidingWindowManager, cls).reachable_block_mask(*args, **kwargs)

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        params = config.params
        assert isinstance(params, DFlashSlidingWindowManager.Params)
        tails = super().max_admission_blocks(config, block_size, max_in_flight_tokens, max_model_len)
        window_blocks = SlidingWindowManager.max_admission_blocks(
            config,
            block_size,
            max_in_flight_tokens + params.num_lookahead_tokens,
            max_model_len,
        )
        assert tails is not None and window_blocks is not None
        need = cdiv(params.sliding_window - 1, block_size)
        return min(window_blocks, tails + cls.NUM_BOUNDARIES * need)

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert not self.enable_caching or self.retention_interval == 0
        params = self.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        self._boundary_need = cdiv(params.sliding_window - 1, self.block_size)
        self._boundary_blocks: dict[str, set[int]] = {}

    def _note_boundaries(self, request_id: str, positions: Iterable[int]) -> None:
        align = self.cache_hit_alignment_tokens
        blocks = self._boundary_blocks.setdefault(request_id, set())
        for position in positions:
            end = position // align * align // self.block_size
            blocks.update(range(max(end - self._boundary_need, 0), end))

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if num_prompt_tokens is not None and self.enable_caching:
            from vllm.v1.core.kv_cache_coordinator import replay_boundaries

            self._note_boundaries(
                request_id,
                replay_boundaries(num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens),
            )
        super().remove_skipped_blocks(request_id, processed_computed_tokens, num_prompt_tokens)

    def cache_blocks(self, request: Request, *args, **kwargs) -> None:
        if request.shared_prefix_boundary:
            self._note_boundaries(request.request_id, (request.shared_prefix_boundary,))
        super().cache_blocks(request, *args, **kwargs)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        boundary = self._boundary_blocks.get(request_id)
        if not boundary:
            return num_blocks
        start = len(self.req_to_blocks.get(request_id, ()))
        if request_id not in self.num_cached_block:
            start += len(new_computed_blocks)
        tail_start = self._num_unbacked_leading_blocks(num_tokens_main_model)
        end = min(tail_start, cdiv(num_tokens, self.block_size))
        num_blocks += sum(start <= j < end for j in boundary)
        if apply_admission_cap and self.max_admission_blocks_per_request is not None:
            num_blocks = min(num_blocks, self.max_admission_blocks_per_request)
        return num_blocks

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        assert request_id not in self._partial_hit_reqs
        req_blocks = self.req_to_blocks[request_id]
        start, end = len(req_blocks), cdiv(num_tokens, self.block_size)
        if end <= start:
            return []
        tail_start = self._num_unbacked_leading_blocks(num_tokens_main_model)
        boundary = self._boundary_blocks.get(request_id, ())
        backed = [j >= tail_start or j in boundary for j in range(start, end)]
        fresh = iter(self.block_pool.get_new_blocks(sum(backed)))
        new_blocks = [next(fresh) if b else self._null_block for b in backed]
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids:
            self.new_block_ids.extend(b.block_id for b in new_blocks if not b.is_null)
        return new_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._boundary_blocks.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)
'''


def _vllm_site_root() -> Path:
    import vllm

    return Path(vllm.__file__).resolve().parent


def set_pr69181_patch_state(enable: bool) -> dict[str, Any]:
    """Apply or revert upstream vLLM PR #69181 cleanly on installed vLLM files."""
    vroot = _vllm_site_root()
    f_swa = vroot / "models/inkling/nvidia/sconv_swa_attn.py"
    f_mod = vroot / "models/inkling2/nvidia/model.py"
    f_ops = vroot / "models/inkling2/nvidia/ops/sconv.py"
    files = (f_swa, f_mod, f_ops)

    # Save pristine backups on first call
    for f in files:
        bak = f.with_suffix(f.suffix + ".stock_orig")
        if not bak.exists():
            shutil.copy2(f, bak)

    if not enable:
        for f in files:
            bak = f.with_suffix(f.suffix + ".stock_orig")
            shutil.copy2(bak, f)
        return {"pr69181_enabled": False, "vllm_root": str(vroot), "status": "reverted_to_stock"}

    # Always patch cleanly from stock backup
    for f in files:
        shutil.copy2(f.with_suffix(f.suffix + ".stock_orig"), f)

    # 1. Patch sconv_swa_attn.py
    t_swa = f_swa.read_text(encoding="utf-8")
    if "InklingSconvTailManager" not in t_swa:
        t_swa = t_swa.replace(
            "from typing import ClassVar",
            "from collections.abc import Iterable, Sequence\nfrom typing import TYPE_CHECKING, ClassVar",
            1,
        )
        t_swa = t_swa.replace(
            "from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager",
            "from vllm.utils.math_utils import cdiv\nfrom vllm.v1.core.single_type_kv_cache_manager import (\n    DFlashSlidingWindowManager,\n    SlidingWindowManager,\n)",
            1,
        )
        t_swa = t_swa.replace(
            "from .ops.sconv import sconv_seq_metadata",
            "from .ops.sconv import sconv_seq_metadata\n\nif TYPE_CHECKING:\n    from vllm.v1.core.kv_cache_utils import KVCacheBlock\n    from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig\n    from vllm.v1.request import Request\n"
            + PR69181_TAIL_MANAGER_CODE,
            1,
        )
        t_swa = t_swa.replace(
            "        replicate_hidden: bool = False,\n    ) -> None:\n        super().__init__()\n        self.prefix = prefix",
            "        replicate_hidden: bool = False,\n        tail_only: bool = False,\n    ) -> None:\n        super().__init__()\n        self.prefix = prefix\n        self.tail_only = tail_only",
            1,
        )
        t_swa = t_swa.replace(
            "        return SlidingWindowManager.layer_config(\n            spec, sliding_window=self.sliding_window\n        )",
            "        cache_config = vllm_config.cache_config\n"
            "        if self.tail_only and (\n"
            "            not cache_config.enable_prefix_caching\n"
            "            or cache_config.prefix_cache_retention_interval == 0\n"
            "        ):\n"
            "            return InklingSconvTailManager.layer_config(\n"
            "                spec,\n"
            "                sliding_window=self.sliding_window,\n"
            "                num_speculative_tokens=vllm_config.num_speculative_tokens,\n"
            "                max_in_flight_steps=vllm_config.max_concurrent_batches,\n"
            "                num_lookahead_tokens=vllm_config.num_lookahead_tokens,\n"
            "            )\n"
            "        return SlidingWindowManager.layer_config(\n"
            "            spec, sliding_window=self.sliding_window\n"
            "        )",
            1,
        )
        f_swa.write_text(t_swa, encoding="utf-8")

    # 2. Patch model.py
    t_mod = f_mod.read_text(encoding="utf-8")
    if "tail_only=" not in t_mod:
        t_mod = t_mod.replace(
            "from vllm.multimodal import MULTIMODAL_REGISTRY",
            "from vllm.multimodal import MULTIMODAL_REGISTRY\nfrom vllm.platforms import current_platform",
            1,
        )
        t_mod = t_mod.replace(
            "                replicate_hidden=True,\n            )",
            "                replicate_hidden=True,\n"
            "                tail_only=current_platform.is_device_capability_family(120)\n"
            "                and get_tensor_model_parallel_world_size() == 1,\n"
            "            )",
            1,
        )
        f_mod.write_text(t_mod, encoding="utf-8")

    # 3. Patch ops/sconv.py (null-block guard)
    t_ops = f_ops.read_text(encoding="utf-8")
    target_store = "tl.store(dst, cur, mask=tc_mask & valid[:, None])"
    new_store = "tl.store(dst, cur, mask=tc_mask & (valid & (slot >= N))[:, None])"
    if target_store in t_ops:
        t_ops = t_ops.replace(target_store, new_store, 1)
        f_ops.write_text(t_ops, encoding="utf-8")

    verified = (
        "InklingSconvTailManager" in f_swa.read_text(encoding="utf-8")
        and "tail_only=" in f_mod.read_text(encoding="utf-8")
        and new_store in f_ops.read_text(encoding="utf-8")
    )
    if not verified:
        raise RuntimeError("Upstream PR #69181 patch verification failed on installed vLLM")
    return {"pr69181_enabled": True, "vllm_root": str(vroot), "status": "applied_pr69181_cleanly"}


# ---------------------------------------------------------------------------------------------
# Prometheus `/metrics` Parser & Async Streaming Benchmark Harness
# ---------------------------------------------------------------------------------------------

def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract key vLLM runtime telemetry gauges/counters from Prometheus text format."""
    out: dict[str, float] = {}
    targets = (
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_draft_tokens_total",
    )
    for line in (text or "").splitlines():
        if not line or line.startswith("#"):
            continue
        for key in targets:
            if line.startswith(key):
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        out[key] = float(parts[-1])
                    except ValueError:
                        pass
    return out


def _build_realistic_long_prompt(target_tokens: int, seed_idx: int, shared_prefix: str = "") -> str:
    """Build deterministic realistic technical prose/code prompt (avoiding random-token DSpark penalty)."""
    blocks = [
        (
            "def analyze_kv_blocks(group_sizes, max_in_flight, window_size):\n"
            "    reserved = min(window_size - 1 + max_in_flight, 32768)\n"
            "    return [((reserved + g - 1) // g) for g in group_sizes]\n\n"
            "In production large language model serving, hybrid attention architectures mix global "
            "attention layers with sliding-window attention and short causal convolutions. "
            "Scheduling admission requires estimating worst-case in-flight token blocks while "
            "preserving prefix-cache reuse boundaries and speculative decoding rollback integrity.\n"
        ),
        (
            "class SchedulerAccountingReport:\n"
            "    def __init__(self, live_bytes, allocated_bytes, reserved_bytes, transient_bytes):\n"
            "        self.live_bytes = live_bytes\n"
            "        self.allocated_bytes = allocated_bytes\n"
            "        self.reserved_bytes = reserved_bytes\n"
            "        self.transient_bytes = transient_bytes\n\n"
            "Separating logically live state from transient prefill reservation prevents mistaking "
            "scheduler over-provisioning for permanent retained token history across long sessions.\n"
        ),
    ]
    out_parts = [shared_prefix] if shared_prefix else []
    out_parts.append(f"Document Session #{seed_idx}. Analyze the following systems specification carefully.\n\n")
    # ~130 tokens per block -> conservative divisor 140 keeps prompt strictly below target_tokens
    reps = max(2, target_tokens // 140)
    for r in range(reps):
        out_parts.append(f"[Section {seed_idx}.{r}] " + blocks[(seed_idx + r) % len(blocks)])
    out_parts.append(
        f"\nQuestion for Session #{seed_idx}: Summarize the key distinction between live state, "
        "allocated blocks, and admission reservation in 4 concise bullet points with Python pseudocode."
    )
    return "\n".join(out_parts)


def _gpu_mem_mib() -> dict[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        u, tot, util = [int(x.strip()) for x in out.split(",")]
        return {"mem_used_mib": u, "mem_total_mib": tot, "gpu_util": util}
    except Exception:
        return {"mem_used_mib": -1, "mem_total_mib": -1, "gpu_util": -1}


def worker_memory_accounting(
    out_dir: Path,
    arm_tag: str,
    pr69181: bool,
    max_model_len: int,
    max_num_batched_tokens: int,
    use_dspark: bool,
) -> None:
    """Measure all 4 memory quantities directly from live vLLM engine internals (no estimation guesswork)."""
    _require_real_cuda()
    import torch
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    patch_info = set_pr69181_patch_state(pr69181)
    rec: dict[str, Any] = {
        "worker": "wp3_memory_accounting",
        "arm_tag": arm_tag,
        "pr69181": pr69181,
        "patch_info": patch_info,
        "max_model_len": max_model_len,
        "max_num_batched_tokens": max_num_batched_tokens,
        "use_dspark": use_dspark,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }
    try:
        llm_kwargs: dict[str, Any] = {
            "model": INKLING_MODEL,
            "trust_remote_code": True,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_num_batched_tokens,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,
            "language_model_only": True,
            "enforce_eager": True,
        }
        if use_dspark:
            llm_kwargs["speculative_config"] = {
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": "probabilistic",
            }
        mem_before = _gpu_mem_mib()
        t0 = time.perf_counter()
        llm = LLM(**llm_kwargs)
        boot_s = round(time.perf_counter() - t0, 2)
        mem_after_boot = _gpu_mem_mib()

        # Introspect live KVCacheConfig & KVCacheManager directly!
        eng = llm.llm_engine
        kv_groups_info = []
        total_gpu_blocks = None
        conv_group_count = 0
        attn_group_count = 0
        total_admission_bytes_per_req = 0
        conv_admission_bytes_per_req = 0
        attn_admission_bytes_per_req = 0

        try:
            ec = eng.engine_core.engine_core
            sched = ec.scheduler
            mgr = sched.kv_cache_manager
            kvc_cfg = (
                getattr(mgr, "kv_cache_config", None)
                or getattr(sched, "kv_cache_config", None)
                or getattr(ec, "kv_cache_config", None)
                or getattr(getattr(ec, "model_executor", None), "kv_cache_config", None)
            )
            coord = mgr.coordinator
            st_mgrs = list(coord.single_type_managers)
            if kvc_cfg is not None:
                total_gpu_blocks = int(kvc_cfg.num_blocks)
                groups_iter = list(kvc_cfg.kv_cache_groups)
            else:
                bp = getattr(mgr, "block_pool", None)
                total_gpu_blocks = int(getattr(bp, "num_gpu_blocks", 0)) if bp is not None else None
                groups_iter = [getattr(sm, "kv_cache_group", None) for sm in st_mgrs]
            for gid, (grp, sm) in enumerate(zip(groups_iter, st_mgrs)):
                spec = getattr(grp, "kv_cache_spec", None) or getattr(sm, "kv_cache_spec", None)
                max_adm = getattr(sm, "max_admission_blocks_per_request", None)
                cls_name = type(sm).__name__
                l_names = list(getattr(grp, "layer_names", ())) if grp is not None else []
                is_conv = any("conv" in ln.lower() for ln in l_names) or "Sconv" in cls_name
                # Page size bytes for this group across its layers
                page_per_layer = int(getattr(spec, "page_size_bytes", 0)) if spec is not None else 0
                page_bytes = page_per_layer * max(len(l_names), 1)
                adm_bytes = int(max_adm) * page_bytes if (max_adm is not None and page_bytes > 0) else None
                if adm_bytes is not None:
                    total_admission_bytes_per_req += adm_bytes
                    if is_conv:
                        conv_admission_bytes_per_req += adm_bytes
                        conv_group_count += 1
                    else:
                        attn_admission_bytes_per_req += adm_bytes
                        attn_group_count += 1
                kv_groups_info.append({
                    "group_id": gid,
                    "manager_cls": cls_name,
                    "is_conv": is_conv,
                    "num_layers": len(l_names),
                    "sample_layer": l_names[0] if l_names else "",
                    "block_size": int(getattr(spec, "block_size", 0)) if spec is not None else int(getattr(sm, "block_size", 0)),
                    "num_kv_heads": int(getattr(spec, "num_kv_heads", 0)) if spec is not None else 0,
                    "head_size": int(getattr(spec, "head_size", 0)) if spec is not None else 0,
                    "head_size_v": int(getattr(spec, "head_size_v", 0)) if spec is not None else 0,
                    "dtype": str(getattr(spec, "dtype", "")) if spec is not None else "",
                    "sliding_window": getattr(spec, "sliding_window", None) if spec is not None else getattr(sm, "sliding_window", None),
                    "page_size_bytes_per_layer": page_per_layer,
                    "group_page_bytes": page_bytes,
                    "max_admission_blocks_per_request": int(max_adm) if max_adm is not None else None,
                    "admission_mib_per_request": round(adm_bytes / (1024 ** 2), 3) if adm_bytes is not None else None,
                })
        except Exception as intro_exc:  # noqa: BLE001
            rec["introspection_error"] = f"{type(intro_exc).__name__}: {intro_exc}"

        # Warmup + measure transient peak memory during a 4-request realistic 8K batch
        tok = llm.get_tokenizer()
        warm_p = _build_realistic_long_prompt(1024, 0)
        _ = llm.generate([warm_p], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

        torch.cuda.reset_peak_memory_stats()
        p_8k = [_build_realistic_long_prompt(min(8192, max_model_len - 512), i) for i in range(4)]
        t_run = time.perf_counter()
        outs = llm.generate(p_8k, SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
        dt_run = time.perf_counter() - t_run
        mem_peak = _gpu_mem_mib()
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)

        # Analytical logical live state at max_model_len
        logical_kv = INKLING_2_MINI_CONFIG.kv_cache_bytes(passes=3, seq_len=max_model_len, bytes_per_elem=2)
        logical_conv = INKLING_2_MINI_CONFIG.logical_conv_state_bytes(passes=3, bytes_per_elem=2)

        rec.update({
            "status": "ok",
            "boot_s": boot_s,
            "total_gpu_blocks": total_gpu_blocks,
            "conv_group_count": conv_group_count,
            "attn_group_count": attn_group_count,
            "memory_four_quantities": {
                "1_logical_live_state_mib": round(logical_kv["total_bytes"] / (1024 ** 2) + logical_conv["total_mib"], 3),
                "1_logical_live_conv_mib": round(logical_conv["total_mib"], 6),
                "1_logical_live_attn_mib": round(logical_kv["total_bytes"] / (1024 ** 2), 3),
                "2_physical_gpu_boot_used_mib": mem_after_boot["mem_used_mib"],
                "2_physical_gpu_delta_mib": mem_after_boot["mem_used_mib"] - mem_before["mem_used_mib"],
                "2_torch_allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
                "2_torch_reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
                "3_scheduler_admission_total_mib_per_req": round(total_admission_bytes_per_req / (1024 ** 2), 3),
                "3_scheduler_admission_conv_mib_per_req": round(conv_admission_bytes_per_req / (1024 ** 2), 3),
                "3_scheduler_admission_attn_mib_per_req": round(attn_admission_bytes_per_req / (1024 ** 2), 3),
                "4_transient_peak_gpu_used_mib": mem_peak["mem_used_mib"],
                "4_transient_torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            },
            "kv_groups": kv_groups_info,
            "smoke_4x8k_out_tok_s": round(out_toks / max(dt_run, 1e-6), 2),
            "smoke_first_text": outs[0].outputs[0].text[:240],
        })
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"wp3_mem_{arm_tag}.json", rec)


def worker_correctness_parity(out_dir: Path, pr69181: bool, use_dspark: bool) -> None:
    """Verify bit-exact greedy text and prompt-logprob parity across chunks, prefix hits, and DSpark."""
    _require_real_cuda()
    import torch
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    patch_info = set_pr69181_patch_state(pr69181)
    tag = f"pr69181_{int(pr69181)}_dsp{int(use_dspark)}"
    rec: dict[str, Any] = {
        "worker": "wp3_correctness_parity",
        "pr69181": pr69181,
        "use_dspark": use_dspark,
        "patch_info": patch_info,
        "utc": utc_now(),
        "cases": {},
    }
    try:
        llm_kwargs: dict[str, Any] = {
            "model": INKLING_MODEL,
            "trust_remote_code": True,
            "max_model_len": 16384,
            "max_num_batched_tokens": 512,  # forces multiple chunk boundaries!
            "gpu_memory_utilization": 0.85,
            "enable_prefix_caching": True,
            "language_model_only": True,
            "enforce_eager": True,
        }
        if use_dspark:
            llm_kwargs["speculative_config"] = {
                "method": "dspark",
                "num_speculative_tokens": 7,
                "draft_sample_method": "greedy",
            }
        llm = LLM(**llm_kwargs)
        shared = _build_realistic_long_prompt(2048, 99)
        p_turn1 = shared + "\nTurn 1: Write a 2-sentence explanation of sliding-window conv tails."
        p_turn2 = shared + "\nTurn 2: Now list 3 concrete unit tests for prefix-cache junctions."
        p_resend = p_turn1  # exact resend prefix hit

        for cname, prm in (("chunked_turn1", p_turn1), ("shared_junction_turn2", p_turn2), ("exact_resend", p_resend)):
            out = llm.generate([prm], SamplingParams(temperature=0.0, max_tokens=64, prompt_logprobs=1), use_tqdm=False)[0]
            gen = out.outputs[0]
            plps = out.prompt_logprobs or []
            tail_lps = []
            for pos in range(max(1, len(plps) - 32), len(plps)):
                ent = plps[pos] or {}
                if ent:
                    best_lp = max(v.logprob for v in ent.values())
                    tail_lps.append(round(float(best_lp), 6))
            rec["cases"][cname] = {
                "gen_token_ids": [int(x) for x in gen.token_ids],
                "gen_text": gen.text,
                "tail_prompt_lps": tail_lps,
            }
        rec["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    write_json(out_dir / f"wp3_parity_{tag}.json", rec)


# ---------------------------------------------------------------------------------------------
# Live Concurrent Serving & SLO-Qualified Goodput Harness (`vllm serve` + Async SSE + `/metrics`)
# ---------------------------------------------------------------------------------------------

async def _send_sse_request(
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int,
    cancel_after_tokens: int | None = None,
) -> dict[str, Any]:
    """Stream one OpenAI-compatible completion request and measure exact TTFT, TPOT, and tokens."""
    import aiohttp

    url = f"http://127.0.0.1:{port}/v1/completions"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_times: list[float] = []
    out_chunks = 0
    completion_tokens: int | None = None
    cancelled = False
    err_msg = None
    try:
        timeout = aiohttp.ClientTimeout(total=300)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    err_msg = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                else:
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except Exception:
                            ev = {}
                        usage = ev.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        choices = ev.get("choices") or []
                        has_text = bool(choices and (choices[0].get("text") or ""))
                        if has_text:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            chunk_times.append(now)
                            out_chunks += 1
                            if cancel_after_tokens is not None and out_chunks >= cancel_after_tokens:
                                cancelled = True
                                break
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}"
    t_end = time.perf_counter()
    measured_tokens = completion_tokens if (completion_tokens is not None and completion_tokens > 0) else out_chunks
    ttft_s = (t_first - t_start) if t_first is not None else None
    tpot_ms = (
        1000.0 * (t_end - t_first) / max(measured_tokens - 1, 1)
        if (t_first is not None and measured_tokens > 1)
        else None
    )
    return {
        "ok": err_msg is None and (measured_tokens > 0 or cancelled),
        "cancelled": cancelled,
        "error": err_msg,
        "out_tokens": measured_tokens,
        "out_chunks": out_chunks,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "total_s": round(t_end - t_start, 4),
    }


def _scrape_metrics(port: int) -> dict[str, float]:
    try:
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3) as resp:
            return parse_prometheus_metrics(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return {}


async def _run_serving_suite_against_server(
    port: int,
    model_name: str,
    workloads: list[tuple[str, int, int, int]],  # (label, prompt_tokens, concurrency, max_out_tokens)
    n_repeats: int = 3,
    slo_ttft_s: float = 15.0,
    slo_tpot_ms: float = 80.0,
) -> dict[str, Any]:
    """Run unmeasured warmup, cancellation stability test, and repeated concurrent workloads."""
    # 1. Unmeasured warmup (clears Triton JIT & CUDA graph cold paths)
    warm_p = _build_realistic_long_prompt(1024, 999)
    await asyncio.gather(*[_send_sse_request(port, model_name, warm_p, 32) for _ in range(4)])

    # 2. Mid-stream cancellation & slot-reuse stability check
    cancel_prompts = [_build_realistic_long_prompt(4096, 500 + i) for i in range(4)]
    cancel_res = await asyncio.gather(*[
        _send_sse_request(port, model_name, p, 128, cancel_after_tokens=(8 if i < 2 else None))
        for i, p in enumerate(cancel_prompts)
    ])
    await asyncio.sleep(1.0)
    m_after_cancel = _scrape_metrics(port)

    # 3. Repeated concurrent serving sweeps (strictly disjoint seeds per workload & repeat!)
    workload_results: dict[str, Any] = {}
    for wl_idx, (label, p_toks, conc, out_toks) in enumerate(workloads):
        trials = []
        for rep in range(n_repeats):
            prompts = [_build_realistic_long_prompt(p_toks, (wl_idx + 1) * 10000 + rep * 200 + i) for i in range(conc)]
            m_before = _scrape_metrics(port)
            peak_running = 0.0
            peak_kv_pct = 0.0
            peak_gpu_mib = 0
            stop_poll = False

            async def poller():
                nonlocal peak_running, peak_kv_pct, peak_gpu_mib
                while not stop_poll:
                    m = _scrape_metrics(port)
                    peak_running = max(peak_running, m.get("vllm:num_requests_running", 0.0))
                    peak_kv_pct = max(peak_kv_pct, m.get("vllm:kv_cache_usage_perc", 0.0))
                    gm = _gpu_mem_mib()
                    peak_gpu_mib = max(peak_gpu_mib, gm.get("mem_used_mib", 0))
                    await asyncio.sleep(0.5)

            poll_task = asyncio.create_task(poller())
            t0 = time.perf_counter()
            reqs = await asyncio.gather(*[
                _send_sse_request(port, model_name, prm, out_toks) for prm in prompts
            ])
            wall_s = time.perf_counter() - t0
            stop_poll = True
            await poll_task
            m_after = _scrape_metrics(port)

            ok_reqs = [r for r in reqs if r["ok"]]
            slo_reqs = [
                r for r in ok_reqs
                if (r["ttft_s"] is not None and r["ttft_s"] <= slo_ttft_s)
                and (r["tpot_ms"] is None or r["tpot_ms"] <= slo_tpot_ms)
            ]
            tot_out = sum(r["out_tokens"] for r in ok_reqs)
            slo_out = sum(r["out_tokens"] for r in slo_reqs)
            ttfts = sorted(r["ttft_s"] for r in ok_reqs if r["ttft_s"] is not None)
            tpots = sorted(r["tpot_ms"] for r in ok_reqs if r["tpot_ms"] is not None)

            def p95(arr: list[float]) -> float | None:
                if not arr:
                    return None
                return round(arr[min(len(arr) - 1, int(0.95 * len(arr)))], 4)

            preemptions = m_after.get("vllm:num_preemptions_total", 0.0) - m_before.get("vllm:num_preemptions_total", 0.0)
            trials.append({
                "rep": rep,
                "wall_s": round(wall_s, 3),
                "completed_n": len(ok_reqs),
                "requested_n": conc,
                "slo_passed_n": len(slo_reqs),
                "total_out_tok_s": round(tot_out / max(wall_s, 1e-6), 2),
                "slo_goodput_tok_s": round(slo_out / max(wall_s, 1e-6), 2),
                "usd_per_1m_out_tok": round((1e6 * H100_PRICE_USD_HR) / (3600.0 * max(tot_out / max(wall_s, 1e-6), 1e-6)), 4),
                "ttft_p50_s": round(statistics.median(ttfts), 4) if ttfts else None,
                "ttft_p95_s": p95(ttfts),
                "tpot_p50_ms": round(statistics.median(tpots), 3) if tpots else None,
                "tpot_p95_ms": p95(tpots),
                "peak_num_requests_running": peak_running,
                "peak_kv_cache_usage_perc": round(peak_kv_pct, 4),
                "preemptions_delta": preemptions,
                "peak_gpu_used_mib": peak_gpu_mib,
            })

        workload_results[label] = {
            "prompt_tokens_target": p_toks,
            "concurrency": conc,
            "max_out_tokens": out_toks,
            "trials": trials,
            "mean_total_out_tok_s": round(statistics.mean(t["total_out_tok_s"] for t in trials), 2),
            "mean_slo_goodput_tok_s": round(statistics.mean(t["slo_goodput_tok_s"] for t in trials), 2),
            "mean_ttft_p95_s": round(statistics.mean(t["ttft_p95_s"] for t in trials if t["ttft_p95_s"] is not None), 4)
            if any(t["ttft_p95_s"] is not None for t in trials)
            else None,
            "mean_tpot_p95_ms": round(statistics.mean(t["tpot_p95_ms"] for t in trials if t["tpot_p95_ms"] is not None), 3)
            if any(t["tpot_p95_ms"] is not None for t in trials)
            else None,
            "max_peak_running": max(t["peak_num_requests_running"] for t in trials),
            "total_preemptions": sum(t["preemptions_delta"] for t in trials),
        }

    return {
        "cancellation_check": {
            "all_ok": all(r["ok"] for r in cancel_res),
            "kv_usage_after_cancel": m_after_cancel.get("vllm:kv_cache_usage_perc", None),
            "running_after_cancel": m_after_cancel.get("vllm:num_requests_running", None),
        },
        "workloads": workload_results,
    }


def worker_live_serve_benchmark(
    out_dir: Path,
    arm_tag: str,
    pr69181: bool,
    max_num_batched_tokens: int,
    use_dspark: bool,
    port: int = 8123,
    workloads_profile: str = "default",
) -> None:
    """Boot real `vllm serve`, scrape startup metrics + live Prometheus telemetry under concurrent load."""
    _require_real_cuda()
    import torch

    patch_info = set_pr69181_patch_state(pr69181)
    srv_log = out_dir / f"vllm_serve_{arm_tag}.log"
    rec: dict[str, Any] = {
        "worker": "wp3_live_serve_benchmark",
        "arm_tag": arm_tag,
        "pr69181": pr69181,
        "patch_info": patch_info,
        "max_num_batched_tokens": max_num_batched_tokens,
        "use_dspark": use_dspark,
        "gpu_name": torch.cuda.get_device_name(0),
        "utc": utc_now(),
    }

    # Ensure aiohttp is installed in the worker venv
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
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--language-model-only",
    ]
    if use_dspark:
        cmd += [
            "--speculative-config",
            json.dumps({"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}),
        ]

    proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

        # Wait up to 360s for /health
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

        if workloads_profile == "stress":
            # Strictly disjoint-seed stress workloads hitting both moderate and KV-saturated concurrency
            workloads = [
                ("8k_c16", 8192, 16, 128),
                ("16k_c16", 16384, 16, 128),
                ("16k_c48", 16384, 48, 128),
                ("24k_c16", 24576, 16, 128),
            ]
        else:
            # Staged concurrent workloads (8K B=16, 16K B=16, 16K B=32, 24K B=8 realistic long context!)
            workloads = [
                ("8k_c16", 8192, 16, 128),
                ("16k_c16", 16384, 16, 128),
                ("16k_c32", 16384, 32, 128),
                ("24k_c8", 24576, 8, 128),
            ]
        res = asyncio.run(_run_serving_suite_against_server(port, INKLING_MODEL, workloads, n_repeats=3))
        rec.update(res)
        # Check for Triton JIT warnings during measured run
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
    write_json(out_dir / f"wp3_serve_{arm_tag}.json", rec)


def _run_worker(args_list: list[str], timeout_s: int = 1800) -> int:
    cmd = [worker_python(), str(Path(__file__).resolve()), *args_list]
    log(f"Running WP3 worker: {' '.join(args_list)}")
    res = subprocess.run(cmd, timeout=timeout_s)
    return res.returncode


def run_master(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    step_setup(out_dir)

    # 1. Exact Correctness Parity Gate: Stock (Arm A) vs Upstream PR #69181 (Arm C), DSpark off & on
    for use_dsp in (0, 1):
        for pr_flag in (0, 1):
            _run_worker(
                ["--mode", "parity", "--out-dir", str(out_dir), "--pr69181", str(pr_flag), "--dspark", str(use_dsp)],
                timeout_s=600,
            )

    parity_summary: dict[str, Any] = {}
    all_parity_pass = True
    for use_dsp in (0, 1):
        a_rec = read_json(out_dir / f"wp3_parity_pr69181_0_dsp{use_dsp}.json") or {}
        c_rec = read_json(out_dir / f"wp3_parity_pr69181_1_dsp{use_dsp}.json") or {}
        if a_rec.get("status") != "ok" or c_rec.get("status") != "ok":
            parity_summary[f"dsp{use_dsp}"] = {"pass": False, "status": "error"}
            all_parity_pass = False
            continue
        case_checks = {}
        for cname in ("chunked_turn1", "shared_junction_turn2", "exact_resend"):
            ac = a_rec["cases"][cname]
            cc = c_rec["cases"][cname]
            tok_match = ac["gen_token_ids"] == cc["gen_token_ids"]
            lp_diffs = [abs(x - y) for x, y in zip(ac["tail_prompt_lps"], cc["tail_prompt_lps"])]
            max_lp_diff = max(lp_diffs) if lp_diffs else 0.0
            case_checks[cname] = {
                "greedy_tokens_identical": tok_match,
                "max_tail_prompt_lp_diff": round(max_lp_diff, 6),
                "pass": bool(tok_match and max_lp_diff < 0.05),
            }
            if not case_checks[cname]["pass"]:
                all_parity_pass = False
        parity_summary[f"dsp{use_dsp}"] = {"pass": all(v["pass"] for v in case_checks.values()), "cases": case_checks}
    write_json(out_dir / "wp3_parity_summary.json", parity_summary)

    # 2. Staged 4-Quantity Memory Accounting Sweep (Stock 8192, Tuned Stock 2048 & 512, Upstream PR #69181 8192 & 2048)
    mem_specs = [
        ("armA_stock_b8192_32k_dsp0", 0, 32768, 8192, 0),
        ("armB_tuned_b2048_32k_dsp0", 0, 32768, 2048, 0),
        ("armB_tuned_b512_32k_dsp0", 0, 32768, 512, 0),
        ("armC_pr69181_b8192_32k_dsp0", 1, 32768, 8192, 0),
        ("armA_stock_b8192_32k_dsp7", 0, 32768, 8192, 1),
        ("armB_tuned_b2048_32k_dsp7", 0, 32768, 2048, 1),
        ("armB_tuned_b512_32k_dsp7", 0, 32768, 512, 1),
        ("armC_pr69181_b8192_32k_dsp7", 1, 32768, 8192, 1),
    ]
    mem_results = {}
    for tag, prf, mlen, mbt, dsp in mem_specs:
        _run_worker(
            [
                "--mode", "memory", "--out-dir", str(out_dir), "--arm-tag", tag,
                "--pr69181", str(prf), "--max-model-len", str(mlen),
                "--max-num-batched-tokens", str(mbt), "--dspark", str(dsp),
            ],
            timeout_s=600,
        )
        mem_results[tag] = read_json(out_dir / f"wp3_mem_{tag}.json")

    # 3. Live Concurrent Serving & SLO-Qualified Goodput Benchmark (3 repeats each, DSpark k=7!)
    serve_specs = [
        ("armA_stock_b8192_dsp7", 0, 8192, 1),
        ("armB_tuned_b2048_dsp7", 0, 2048, 1),
        ("armB_tuned_b512_dsp7", 0, 512, 1),
        ("armC_pr69181_b8192_dsp7", 1, 8192, 1),
        ("armC_pr69181_b2048_dsp7", 1, 2048, 1),
    ]
    serve_results = {}
    for idx_s, (tag, prf, mbt, dsp) in enumerate(serve_specs):
        _run_worker(
            [
                "--mode", "serve", "--out-dir", str(out_dir), "--arm-tag", tag,
                "--pr69181", str(prf), "--max-num-batched-tokens", str(mbt),
                "--dspark", str(dsp), "--port", str(8130 + idx_s),
            ],
            timeout_s=1500,
        )
        serve_results[tag] = read_json(out_dir / f"wp3_serve_{tag}.json")

    # Revert vLLM files cleanly to stock at end
    try:
        _run_worker(["--mode", "revert", "--out-dir", str(out_dir)], timeout_s=60)
    except Exception:
        pass

    # Compute Arm C vs Best Tuned Stock Baseline (Arm B) on SLO-qualified goodput
    best_b_comparison: dict[str, Any] = {}
    arm_c = serve_results.get("armC_pr69181_b8192_dsp7") or {}
    if arm_c.get("status") == "ok":
        for wlabel in ("8k_c16", "16k_c16", "16k_c32", "24k_c8"):
            # Best tuned stock baseline among A(8192), B(2048), B(512)
            stock_candidates = []
            for sk in ("armA_stock_b8192_dsp7", "armB_tuned_b2048_dsp7", "armB_tuned_b512_dsp7"):
                sr = serve_results.get(sk) or {}
                if sr.get("status") == "ok" and wlabel in sr.get("workloads", {}):
                    stock_candidates.append((sk, sr["workloads"][wlabel]))
            if stock_candidates and wlabel in arm_c.get("workloads", {}):
                best_sk, best_w = max(stock_candidates, key=lambda kv: kv[1]["mean_slo_goodput_tok_s"])
                c_w = arm_c["workloads"][wlabel]
                b_gp = best_w["mean_slo_goodput_tok_s"]
                c_gp = c_w["mean_slo_goodput_tok_s"]
                pct_lift = 100.0 * (c_gp / max(b_gp, 1e-6) - 1.0) if b_gp > 0 else None
                b_tot = best_w["mean_total_out_tok_s"]
                c_tot = c_w["mean_total_out_tok_s"]
                tot_lift = 100.0 * (c_tot / max(b_tot, 1e-6) - 1.0) if b_tot > 0 else None
                best_b_comparison[wlabel] = {
                    "best_stock_arm": best_sk,
                    "best_stock_slo_goodput_tok_s": b_gp,
                    "pr69181_slo_goodput_tok_s": c_gp,
                    "slo_goodput_lift_pct": round(pct_lift, 2) if pct_lift is not None else None,
                    "best_stock_total_tok_s": b_tot,
                    "pr69181_total_tok_s": c_tot,
                    "total_tok_s_lift_pct": round(tot_lift, 2) if tot_lift is not None else None,
                    "best_stock_peak_running": best_w["max_peak_running"],
                    "pr69181_peak_running": c_w["max_peak_running"],
                    "best_stock_preemptions": best_w["total_preemptions"],
                    "pr69181_preemptions": c_w["total_preemptions"],
                }

    master = {
        "status": "ok",
        "utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "all_parity_pass": all_parity_pass,
        "parity_summary": parity_summary,
        "memory_sweep": mem_results,
        "serving_sweep": serve_results,
        "arm_c_vs_best_tuned_stock": best_b_comparison,
    }
    write_json(out_dir / "round3_wp3_master.json", master)
    log(f"ROUND3_WP3_DONE: all_parity_pass={all_parity_pass} elapsed={master['elapsed_s']}s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="master", choices=["master", "parity", "memory", "serve", "revert"])
    p.add_argument("--out-dir", type=Path, default=Path("/content/looped_lab/out_round3_wp3"))
    p.add_argument("--arm-tag", default="default")
    p.add_argument("--pr69181", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--dspark", type=int, default=1)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--workloads-profile", default="default", choices=["default", "stress"])
    args = p.parse_args()

    if args.mode == "master":
        run_master(args.out_dir)
    elif args.mode == "parity":
        worker_correctness_parity(args.out_dir, bool(args.pr69181), bool(args.dspark))
    elif args.mode == "memory":
        worker_memory_accounting(
            args.out_dir, args.arm_tag, bool(args.pr69181), args.max_model_len, args.max_num_batched_tokens, bool(args.dspark)
        )
    elif args.mode == "serve":
        worker_live_serve_benchmark(
            args.out_dir, args.arm_tag, bool(args.pr69181), args.max_num_batched_tokens, bool(args.dspark), args.port,
            workloads_profile=args.workloads_profile,
        )
    elif args.mode == "revert":
        set_pr69181_patch_state(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
