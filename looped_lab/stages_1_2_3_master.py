"""Single-session sequential executor for Stage 1 -> Stage 2 -> Stage 3 on Colab G4/H100/A100.

Eliminates redundant 503 queue waits, vLLM installs, and 18.2 GiB Hugging Face downloads across
stages while keeping every stage isolated in its own child worker processes and output subdirectory.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from looped_lab.stage0_remote import (  # noqa: E402
    log,
    read_json,
    run_cmd,
    step_setup,
    utc_now,
    worker_python,
    write_json,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = out_dir / "stage1"
    s23_dir = out_dir / "stage2_3"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s23_dir.mkdir(parents=True, exist_ok=True)

    master: dict[str, Any] = {"started_utc": utc_now(), "stages": {}}
    write_json(out_dir / "all_stages_master.json", master)

    # 0. Setup Python 3.12 vLLM 0.34.1 + torch cu130 ONCE
    t0 = time.time()
    step_setup(out_dir)
    py = worker_python()
    master["stages"]["setup"] = {"status": "ok", "elapsed_s": round(time.time() - t0, 1)}
    write_json(out_dir / "all_stages_master.json", master)

    # 1. Env audit on acquired GPU
    t0 = time.time()
    log("=== ALL-IN-ONE: env_audit ===")
    run_cmd([py, str(SCRIPT_ROOT / "looped_lab" / "stage0_remote.py"),
             "--out-dir", str(out_dir), "--worker", "env_audit"], timeout=300)
    master["stages"]["env_audit"] = {"status": "ok", "elapsed_s": round(time.time() - t0, 1)}
    write_json(out_dir / "all_stages_master.json", master)

    # 2. Stage 1 (Study 1: untruncated P1..P5 + live blend() causal suite + 0.11% controller post-training)
    t0 = time.time()
    log("=== ALL-IN-ONE: launching Stage 1 ===")
    rc1, _, err1 = run_cmd(
        [py, str(SCRIPT_ROOT / "looped_lab" / "stage1_remote.py"), "--out-dir", str(s1_dir)],
        timeout=5400,
    )
    master["stages"]["stage1"] = {
        "rc": rc1,
        "elapsed_s": round(time.time() - t0, 1),
        "err_tail": err1[-600:] if rc1 != 0 else "",
    }
    write_json(out_dir / "all_stages_master.json", master)
    log(f"=== ALL-IN-ONE: Stage 1 finished rc={rc1} ({master['stages']['stage1']['elapsed_s']}s) ===")

    # 3. Stage 2 + Stage 3 (Study 2 allocator stress + serving arms + Stage 3 held-out + Qwen3.5 comparator)
    t0 = time.time()
    log("=== ALL-IN-ONE: launching Stage 2 + Stage 3 ===")
    rc23, _, err23 = run_cmd(
        [py, str(SCRIPT_ROOT / "looped_lab" / "stage2_and_3_remote.py"), "--out-dir", str(s23_dir)],
        timeout=10800,
    )
    master["stages"]["stage2_3"] = {
        "rc": rc23,
        "elapsed_s": round(time.time() - t0, 1),
        "err_tail": err23[-600:] if rc23 != 0 else "",
    }
    master["finished_utc"] = utc_now()
    write_json(out_dir / "all_stages_master.json", master)
    log(f"=== ALL-IN-ONE: Stage 2+3 finished rc={rc23} ({master['stages']['stage2_3']['elapsed_s']}s) ===")


if __name__ == "__main__":
    main()
