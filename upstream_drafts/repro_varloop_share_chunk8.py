#!/usr/bin/env python3
"""Minimal standalone reproducer: fixed-prefix chunk-size divergence under loop_share_cache=True.

Model: thinkingmachines/TML-d24-varloop-research (SHA 91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d)
vLLM:  0.34.1rc1.dev348+g8aceb9705 (commit 8aceb9705f305981c03048e14afb458f2e94eb12)

Removes autoregressive rollout compounding completely by evaluating teacher-forced exact
prompt log-probabilities on a fixed prefix across max_num_batched_tokens in {4096, 64, 8}.

Observed on NVIDIA A100-SXM4-80GB (vLLM 0.34.1rc1.dev348+g8aceb9705):
  - loop_share_cache=False, chunk=8 vs 4096: max |delta logP| = 0.4271 nats (96.3% top-1 agreement)
  - loop_share_cache=True,  chunk=8 vs 4096: max |delta logP| = 5.5316 nats (87.8% top-1 agreement)

Usage:
  python3 repro_varloop_share_chunk8.py --out-json repro_out.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
FIXED_PREFIX = (
    "In hybrid looped-transformer inference, a shared block of layers executes multiple "
    "recurrent passes over each token while short causal convolutions maintain a four-token "
    "sliding window. When cross-pass key-value cache sharing is enabled alongside small "
    "chunked-prefill widths, teacher-forced token log-probabilities on an identical fixed "
    "prefix should remain invariant to max_num_batched_tokens up to floating-point rounding. "
    "Let x_0 = 17, x_1 = 43, and compute (x_0 * x_1 + 19) mod 97 step by step: "
    "17 * 43 = 731, 731 + 19 = 750, 750 mod 97 = 71."
)


def _score_one(loop_share_cache: bool, chunk_size: int, out_path: Path) -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_ID,
        trust_remote_code=True,
        max_model_len=4096,
        max_num_batched_tokens=chunk_size,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.80,
        max_num_seqs=1,
        enforce_eager=True,
        language_model_only=True,
        hf_overrides={
            "text_config": {
                "loop_num_passes": 3,
                "loop_share_cache": bool(loop_share_cache),
            }
        },
    )
    out = llm.generate(
        [FIXED_PREFIX],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )[0]
    token_ids = list(out.prompt_token_ids)
    plps = out.prompt_logprobs or []
    rows = []
    for idx in range(1, len(token_ids)):
        tid = int(token_ids[idx])
        ent = plps[idx] or {}
        tok_lp = float(ent[tid].logprob) if tid in ent else None
        top1_tid = max(ent, key=lambda k: ent[k].logprob) if ent else None
        rows.append({"pos": idx, "tid": tid, "lp": tok_lp, "top1_tid": int(top1_tid) if top1_tid is not None else None})
    out_path.write_text(
        json.dumps(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "loop_share_cache": bool(loop_share_cache),
                "chunk_size": chunk_size,
                "n_positions": len(rows),
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _compare(ref: dict, cand: dict) -> dict:
    diffs = []
    agree = 0
    total = 0
    for r, c in zip(ref["rows"], cand["rows"]):
        if r["lp"] is not None and c["lp"] is not None:
            diffs.append(abs(r["lp"] - c["lp"]))
            total += 1
            if r["top1_tid"] == c["top1_tid"]:
                agree += 1
    return {
        "compared_positions": total,
        "fixed_prefix_top1_agreement": round(agree / max(total, 1), 4),
        "max_abs_lp_diff": round(max(diffs) if diffs else 0.0, 6),
        "mean_abs_lp_diff": round(sum(diffs) / max(len(diffs), 1), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--share", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--out-json", type=Path, default=Path("repro_varloop_share_chunk8.json"))
    args = ap.parse_args()

    if args.worker:
        _score_one(bool(args.share), args.chunk, args.out_json)
        return 0

    tmp_dir = args.out_json.resolve().parent / "_repro_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for share in (0, 1):
        sub = {}
        for chunk in (4096, 64, 8):
            fp = tmp_dir / f"share{share}_chunk{chunk}.json"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", "--share", str(share), "--chunk", str(chunk), "--out-json", str(fp)],
                check=True,
            )
            sub[chunk] = json.loads(fp.read_text(encoding="utf-8"))
        results[f"share_{share}"] = {
            "64_vs_4096": _compare(sub[4096], sub[64]),
            "8_vs_4096": _compare(sub[4096], sub[8]),
        }
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
