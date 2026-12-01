"""Round 3 WP4: Independent Replication in a Fresh GPU Environment.

Re-runs the principal surviving WP2 exact-causal comparison (`new48` P4 late_core vs early_core)
and/or principal surviving WP3 allocator comparison (Stock vs Tuned Stock vs Upstream PR #69181 on SM12x)
in a brand-new GPU session with fresh process isolation, pinned dependencies, and independent
statistical calculations to rule out environment or ordering artifacts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.round3_benchmarks import paired_bootstrap_ci  # noqa: E402
from looped_lab.stage0_remote import (  # noqa: E402
    log,
    read_json,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


def _run_py(script_name: str, args_list: list[str], timeout_s: int = 1800) -> int:
    script = SCRIPT_ROOT / "looped_lab" / script_name
    cmd = [worker_python(), str(script), *args_list]
    log(f"WP4 running: {script_name} {' '.join(args_list)}")
    res = subprocess.run(cmd, timeout=timeout_s)
    return res.returncode


def run_replication(out_dir: Path, run_wp2: bool = True, run_wp3: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    setup_rec = step_setup(out_dir)

    gpu_name = str(setup_rec.get("gpu_name", "unknown"))
    is_sm120 = "blackwell" in gpu_name.lower() or "pro 6000" in gpu_name.lower() or "5090" in gpu_name.lower()
    rec: dict[str, Any] = {
        "worker": "wp4_independent_replication",
        "utc": utc_now(),
        "gpu_name": gpu_name,
        "is_sm120": is_sm120,
        "wp2_replication": {},
        "wp3_replication": {},
    }

    if run_wp2:
        # 1. Re-verify WP1 core instrument gate in this fresh environment
        _run_py("round3_wp1_wp2_remote.py", ["--mode", "wp1_validate", "--out-dir", str(out_dir)], timeout_s=900)
        wp1 = read_json(out_dir / "wp1_instrument_validation.json") or {}
        rec["wp2_replication"]["wp1_fresh_pass"] = bool(wp1.get("all_core_tests_pass"))
        if wp1.get("all_core_tests_pass"):
            # 2. Independently replicate P4 late_core vs early_core AND P3 late_core on new48
            for passes, grp in ((4, "late_core"), (4, "early_core"), (3, "late_core")):
                _run_py(
                    "round3_wp1_wp2_remote.py",
                    [
                        "--mode", "wp2_causal", "--out-dir", str(out_dir),
                        "--bank", "new48", "--passes", str(passes), "--group", grp, "--n-random", "10",
                    ],
                    timeout_s=1800,
                )
            late = read_json(out_dir / "wp2_new48_p4_late_core.json") or {}
            early = read_json(out_dir / "wp2_new48_p4_early_core.json") or {}
            p3_late = read_json(out_dir / "wp2_new48_p3_late_core.json") or {}
            if late.get("status") == "ok" and early.get("status") == "ok":
                lb_full = {r["id"]: r["full_answer_sum_lp"] for r in late["arm_items"]["baseline"]}
                lg_full = {r["id"]: r["full_answer_sum_lp"] for r in late["arm_items"]["replay_both"]}
                eb_full = {r["id"]: r["full_answer_sum_lp"] for r in early["arm_items"]["baseline"]}
                eg_full = {r["id"]: r["full_answer_sum_lp"] for r in early["arm_items"]["replay_both"]}
                lb_first = {r["id"]: r["first_token_lp"] for r in late["arm_items"]["baseline"]}
                lg_first = {r["id"]: r["first_token_lp"] for r in late["arm_items"]["replay_both"]}
                eb_first = {r["id"]: r["first_token_lp"] for r in early["arm_items"]["baseline"]}
                eg_first = {r["id"]: r["first_token_lp"] for r in early["arm_items"]["replay_both"]}
                ids = list(lb_full.keys())
                l_full = [abs(lg_full[i] - lb_full[i]) for i in ids]
                e_full = [abs(eg_full[i] - eb_full[i]) for i in ids]
                l_first = [abs(lg_first[i] - lb_first[i]) for i in ids]
                e_first = [abs(eg_first[i] - eb_first[i]) for i in ids]
                rec["wp2_replication"].update({
                    "status": "ok",
                    "late_minus_early_abs_full": paired_bootstrap_ci([a - b for a, b in zip(l_full, e_full)]),
                    "late_minus_early_abs_first": paired_bootstrap_ci([a - b for a, b in zip(l_first, e_first)]),
                    "p4_late_gate_abs_first": late["arm_summary"]["replay_both"]["mean_abs_delta_first_lp"],
                    "p4_late_payload_abs_first": late["arm_summary"]["replace_message"]["mean_abs_delta_first_lp"],
                    "p4_late_random_abs_first": late["random_null_summary"]["first_mean"],
                    "p4_late_paired": late["paired_comparisons"],
                    "late_abs_full_mean": late["arm_summary"]["replay_both"]["mean_abs_delta_full_sum_lp"],
                    "early_abs_full_mean": early["arm_summary"]["replay_both"]["mean_abs_delta_full_sum_lp"],
                    "late_random_p95_full": late["random_null_summary"]["full_p95"],
                    "late_influence_full": late["influence_full"],
                    "late_factorial_full": late["factorial_interaction_full"]["signed_ci"],
                    "identity_pass": bool(late["identity_audit"]["pass"] and early["identity_audit"]["pass"]),
                })
                if p3_late.get("status") == "ok":
                    rec["wp2_replication"]["p3_late_summary"] = {
                        "gate_abs_first": p3_late["arm_summary"]["replay_both"]["mean_abs_delta_first_lp"],
                        "payload_abs_first": p3_late["arm_summary"]["replace_message"]["mean_abs_delta_first_lp"],
                        "donor_abs_first": p3_late["arm_summary"]["matched_donor"]["mean_abs_delta_first_lp"],
                        "random_abs_first": p3_late["random_null_summary"]["first_mean"],
                        "paired_comparisons": p3_late["paired_comparisons"],
                        "factorial_first": p3_late["factorial_interaction_first"]["signed_ci"],
                    }
            else:
                rec["wp2_replication"]["status"] = "error"

    if run_wp3 and is_sm120:
        # 1. Fixed 4-quantity live KV/conv scheduler admission introspection across all 5 configurations
        mem_specs = (
            ("rep_mem_stock_b8192_dsp7", 0, 8192),
            ("rep_mem_tuned_b2048_dsp7", 0, 2048),
            ("rep_mem_tuned_b512_dsp7", 0, 512),
            ("rep_mem_pr69181_b8192_dsp7", 1, 8192),
            ("rep_mem_pr69181_b2048_dsp7", 1, 2048),
        )
        rec["wp3_memory_introspection"] = {}
        for tag, prf, mbt in mem_specs:
            _run_py(
                "round3_wp3_allocator_remote.py",
                [
                    "--mode", "memory", "--out-dir", str(out_dir), "--arm-tag", tag,
                    "--pr69181", str(prf), "--max-model-len", "32768",
                    "--max-num-batched-tokens", str(mbt), "--dspark", "1",
                ],
                timeout_s=600,
            )
            rec["wp3_memory_introspection"][tag] = read_json(out_dir / f"wp3_mem_{tag}.json")

        # 2. Fresh-VM strictly disjoint-seed KV-stress replication comparing Stock, Tuned, and PR #69181
        for idx_s, (tag, prf, mbt) in enumerate((
            ("rep_stock_b8192_dsp7", 0, 8192),
            ("rep_tuned_b2048_dsp7", 0, 2048),
            ("rep_pr69181_b8192_dsp7", 1, 8192),
            ("rep_pr69181_b2048_dsp7", 1, 2048),
        )):
            _run_py(
                "round3_wp3_allocator_remote.py",
                [
                    "--mode", "serve", "--out-dir", str(out_dir), "--arm-tag", tag,
                    "--pr69181", str(prf), "--max-num-batched-tokens", str(mbt),
                    "--dspark", "1", "--port", str(8160 + idx_s),
                    "--workloads-profile", "stress",
                ],
                timeout_s=1500,
            )
            rec["wp3_replication"][tag] = read_json(out_dir / f"wp3_serve_{tag}.json")
        _run_py("round3_wp3_allocator_remote.py", ["--mode", "revert", "--out-dir", str(out_dir)], timeout_s=60)
    elif run_wp3:
        rec["wp3_replication"] = {
            "status": "skipped_non_sm120",
            "note": f"PR #69181 targets SM12x TP=1; replicated WP2 cross-architecture on {gpu_name}.",
        }

    rec["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    rec["status"] = "ok"
    write_json(out_dir / "round3_wp4_master.json", rec)
    log(f"ROUND3_WP4_DONE: gpu={gpu_name} elapsed={rec['elapsed_s']}s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("/content/looped_lab/out_round3_wp4"))
    p.add_argument("--skip-wp2", action="store_true")
    p.add_argument("--skip-wp3", action="store_true")
    args = p.parse_args()
    run_replication(args.out_dir, run_wp2=not args.skip_wp2, run_wp3=not args.skip_wp3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
