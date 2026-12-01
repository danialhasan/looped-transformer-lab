"""Websocket-drop-proof detached Google Colab GPU runner with CU budget enforcement."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEFAULT_CFG = "/tmp/colab-looped-stage0.json"
DEFAULT_SESSION = "looped-gpu"
DEFAULT_GPUS = ("G4", "H100", "A100")
REMOTE_ROOT = "/content/looped_lab"
REMOTE_OUT = f"{REMOTE_ROOT}/out"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[looped_colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_capacity_error(text: str) -> bool:
    """Fallback to A100 is allowed only on HTTP 503 capacity unavailability."""
    return bool(re.search(r"(\b503\b|Service Unavailable)", text or ""))


def parse_cu_balance(usage_stdout: str) -> float | None:
    match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_stdout or "")
    return float(match.group(1)) if match else None


def parse_cu_rate(usage_stdout: str) -> float | None:
    match = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", usage_stdout or "")
    return float(match.group(1)) if match else None


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


class DetachedColabSession:
    """Manages an isolated Colab GPU session with guaranteed teardown and detached polling."""

    def __init__(
        self,
        cfg: str = DEFAULT_CFG,
        name: str = DEFAULT_SESSION,
        colab_bin: str | None = None,
        runner: Callable[[list[str], int], tuple[int, str, str]] | None = None,
    ):
        self.cfg = cfg
        self.name = name
        self.colab = colab_bin or os.environ.get(
            "LOOPED_COLAB_BIN", str(Path.home() / ".local" / "bin" / "colab")
        )
        self.runner = runner or self._default_run
        self.gpu: str | None = None
        self.started = False
        self._stopped = False

    def _default_run(self, argv: list[str], timeout: int) -> tuple[int, str, str]:
        env = os.environ.copy()
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout, proc.stderr

    def cmd(self, *args: str, timeout: int = 180) -> tuple[int, str, str]:
        return self.runner([self.colab, "--config", self.cfg, *args], timeout)

    def usage(self) -> dict[str, float | str | None]:
        rc, out, err = self.cmd("usage", timeout=60)
        text = out + "\n" + err
        return {
            "rc": rc,
            "balance_cu": parse_cu_balance(text),
            "rate_cu_per_hr": parse_cu_rate(text),
            "raw": text.strip(),
            "checked_utc": utc_now(),
        }

    def install_trap(self) -> None:
        atexit.register(self.stop)

        def _handle(signum, _frame):
            log(f"received signal {signum}; stopping Colab session {self.name}")
            self.stop()
            sys.exit(128 + signum)

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def start(
        self,
        gpus: tuple[str, ...] = DEFAULT_GPUS,
        high_mem_modes: tuple[bool, ...] = (False, True),
        acquire_rounds: int = 1,
        round_sleep_s: int = 45,
    ) -> str:
        self.install_trap()
        rejected_combos: set[tuple[str, bool]] = set()
        for round_idx in range(1, max(1, acquire_rounds) + 1):
            attempted_any = False
            for gpu in gpus:
                # G4, H100, and L4 use single native high-RAM shape (passing --high-mem causes HTTP 400).
                modes = (False,) if gpu.upper() in ("L4", "G4", "H100") else high_mem_modes
                for hm in modes:
                    if (gpu, hm) in rejected_combos:
                        continue
                    attempted_any = True
                    label = f"{gpu} (high-mem)" if hm else f"{gpu} (standard)"
                    log(f"round {round_idx}/{acquire_rounds}: requesting Colab {label} session '{self.name}' (config {self.cfg})")
                    args = ["new", "-s", self.name, "--gpu", gpu]
                    if hm:
                        args.append("--high-mem")
                    rc, out, err = self.cmd(*args, timeout=240)
                    if rc == 0:
                        self.gpu = gpu
                        self.started = True
                        log(f"started Colab session '{self.name}' on {label}")
                        return gpu
                    combined = out + "\n" + err
                    if is_capacity_error(combined):
                        log(f"GPU {label} unavailable (HTTP 503); trying next option")
                        continue
                    low = combined.lower()
                    if any(
                        tok in low
                        for tok in (
                            "no such host",
                            "dial tcp",
                            "network is unreachable",
                            "connection reset",
                            "temporary failure in name resolution",
                            "i/o timeout",
                            "tls handshake timeout",
                            "eof",
                        )
                    ):
                        log(f"transient network/offline error requesting {label}; will retry on next round")
                        continue
                    if "Backend rejected accelerator" in combined or "400" in combined:
                        log(f"GPU {label} rejected by backend (shape/entitlement); skipping this option")
                        rejected_combos.add((gpu, hm))
                        continue
                    raise RuntimeError(f"colab new failed on {label} without capacity 503: {combined[-1200:]}")
            if not attempted_any:
                raise RuntimeError(f"All requested GPU/shape combinations rejected across {gpus}")
            if round_idx < acquire_rounds:
                log(f"all GPU tiers returned 503 in round {round_idx}; sleeping {round_sleep_s}s before retry")
                time.sleep(round_sleep_s)
        raise RuntimeError(f"No Colab capacity available across {gpus} after {acquire_rounds} round(s)")

    def upload(self, local: Path, remote: str) -> None:
        rc, out, err = self.cmd("upload", "-s", self.name, str(local), remote, timeout=300)
        if rc != 0:
            raise RuntimeError(f"colab upload failed ({rc}): {(out + err)[-1000:]}")

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = self.cmd("download", "-s", self.name, remote, str(local), timeout=300)
        if rc != 0:
            raise RuntimeError(f"colab download failed ({rc}): {(out + err)[-1000:]}")

    def exec_short(self, code: str, timeout: int = 30, retries: int = 3) -> str:
        """Execute a short non-blocking Python snippet via -f <tmpfile> with strict timeout & retries."""
        import tempfile
        last_err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab_short_", delete=False) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)
        try:
            for attempt in range(1, retries + 1):
                try:
                    rc, out, err = self.cmd(
                        "exec", "-s", self.name, "--timeout", str(timeout), "-f", str(tmp_path),
                        timeout=timeout + 35,
                    )
                except subprocess.TimeoutExpired as exc:
                    rc, out, err = 124, "", f"local subprocess timeout after {timeout + 35}s: {exc}"
                if rc == 0:
                    return out
                last_err = (out + "\n" + err)[-1200:]
                log(f"exec_short attempt {attempt}/{retries} failed (rc={rc}): {last_err[:240]}")
                if attempt < retries:
                    time.sleep(5)
            raise RuntimeError(f"exec_short failed after {retries} attempts: {last_err}")
        finally:
            tmp_path.unlink(missing_ok=True)

    def run_detached_python(
        self,
        remote_script: str,
        script_args: list[str],
        log_path: str = "/tmp/stage0_remote.log",
        pid_path: str = "/tmp/stage0_remote.pid",
        exit_path: str = "/tmp/stage0_remote.exit",
        poll_interval_s: int = 25,
        max_wall_s: int = 5400,
        deadlock_timeout_s: int = 900,
        cu_cap: float | None = 268.0,
        start_cu: float | None = None,
    ) -> dict[str, object]:
        """Launch a long GPU job detached on Colab with nvidia-smi + log-byte deadlock detection.

        Never uses a long blocking `colab exec`. Genuine long silent GPU runs (gpu_util > 0%)
        are never falsely killed, while true deadlocks (BOTH log bytes frozen AND gpu_util == 0%
        for >= deadlock_timeout_s consecutive seconds, default 15 min) are detected and killed.
        """
        launch_code = (
            "import os, shlex, subprocess\n"
            f"log_p = {log_path!r}\n"
            f"pid_p = {pid_path!r}\n"
            f"exit_p = {exit_path!r}\n"
            "for p in (log_p, pid_p, exit_p):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"cmd = ['python3', '-u', {remote_script!r}] + {script_args!r}\n"
            "shell_cmd = ' '.join(shlex.quote(c) for c in cmd) + f' > {log_p} 2>&1; echo $? > {exit_p}'\n"
            "proc = subprocess.Popen(['bash', '-c', shell_cmd], start_new_session=True)\n"
            "open(pid_p, 'w').write(str(proc.pid))\n"
            "print('LAUNCHED_PID', proc.pid, flush=True)\n"
        )
        out = self.exec_short(launch_code, timeout=30)
        log(out.strip())

        t0 = time.time()
        offset = 0
        last_activity_t = t0
        last_poll_t = t0
        last_cu_check_t = t0
        consecutive_poll_errors = 0
        final_rc = None
        deadlock_detected = False
        last_gpu_sample: dict[str, object] = {}

        while True:
            elapsed = time.time() - t0
            if elapsed > max_wall_s:
                raise TimeoutError(f"Detached Colab job exceeded max_wall_s={max_wall_s}s")
            time.sleep(poll_interval_s)
            now_wake = time.time()
            if (now_wake - last_poll_t) > max(120, poll_interval_s * 4):
                log(f"detected local host sleep/pause gap ({int(now_wake - last_poll_t)}s); resetting idle timer")
                last_activity_t = now_wake
            last_poll_t = now_wake
            poll_code = (
                "import json, os, subprocess\n"
                f"log_p, pid_p, exit_p, off = {log_path!r}, {pid_path!r}, {exit_path!r}, {offset}\n"
                "pid = int(open(pid_p).read().strip()) if os.path.exists(pid_p) else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "exit_code = int(open(exit_p).read().strip()) if os.path.exists(exit_p) else None\n"
                "chunk = ''\n"
                "new_off = off\n"
                "if os.path.exists(log_p):\n"
                "    with open(log_p, 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(65536)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "gpu_util, mem_used, mem_total = None, None, None\n"
                "try:\n"
                "    g = subprocess.check_output(\n"
                "        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],\n"
                "        text=True, timeout=5\n"
                "    ).strip().splitlines()[0]\n"
                "    parts = [p.strip() for p in g.split(',')]\n"
                "    gpu_util, mem_used, mem_total = int(parts[0]), int(parts[1]), int(parts[2])\n"
                "except Exception:\n"
                "    pass\n"
                "print('POLL_JSON ' + json.dumps({\n"
                "    'alive': alive, 'exit_code': exit_code, 'offset': new_off, 'chunk': chunk,\n"
                "    'gpu_util': gpu_util, 'mem_used_mib': mem_used, 'mem_total_mib': mem_total\n"
                "}), flush=True)\n"
            )
            try:
                poll_out = self.exec_short(poll_code, timeout=30, retries=2)
                if consecutive_poll_errors > 0:
                    log(f"reconnected after {consecutive_poll_errors} offline/transient poll errors; resetting idle timer")
                    last_activity_t = time.time()
                consecutive_poll_errors = 0
            except RuntimeError as exc:
                msg = str(exc)
                if "appears to be lost (404/401)" in msg or "not found" in msg:
                    log(f"fatal Colab session loss detected: {msg[:240]}")
                    raise
                consecutive_poll_errors += 1
                log(f"transient/offline poll error ({consecutive_poll_errors}/120): {exc}")
                if consecutive_poll_errors >= 120:
                    raise
                continue

            line = next((ln for ln in reversed(poll_out.splitlines()) if ln.startswith("POLL_JSON ")), None)
            if line is None:
                log(f"unexpected poll output: {poll_out[-300:]}")
                continue
            status = json.loads(line[len("POLL_JSON "):])
            new_offset = int(status["offset"])
            log_grew = new_offset > offset
            offset = new_offset
            gpu_util = status.get("gpu_util")
            mem_used = status.get("mem_used_mib")
            mem_total = status.get("mem_total_mib")
            last_gpu_sample = {"gpu_util": gpu_util, "mem_used_mib": mem_used, "mem_total_mib": mem_total}

            if log_grew or (gpu_util is not None and gpu_util > 0):
                last_activity_t = time.time()

            if status["chunk"]:
                for log_line in status["chunk"].splitlines():
                    print(f"  [remote] {log_line}", flush=True)
            else:
                idle_s = int(time.time() - last_activity_t)
                log(f"heartbeat: alive={status['alive']} log_bytes={offset} gpu_util={gpu_util}% mem={mem_used}/{mem_total}MiB idle={idle_s}s")

            # Periodic CU guardrail check every 5 minutes
            now_t = time.time()
            if cu_cap is not None and start_cu is not None and (now_t - last_cu_check_t) >= 300:
                last_cu_check_t = now_t
                u = self.usage()
                if u["balance_cu"] is not None:
                    spent = max(0.0, start_cu - float(u["balance_cu"]))
                    log(f"CU check: spent~={spent:.2f} / cap={cu_cap:.1f} (rate={u['rate_cu_per_hr']}/hr)")
                    if spent >= cu_cap * 0.92:
                        log("approaching CU cap; terminating remote job cleanly to preserve budget")
                        self.exec_short(
                            f"import os, signal\npid=int(open({pid_path!r}).read())\nos.killpg(pid, signal.SIGTERM)\n",
                            timeout=25,
                        )
                        final_rc = -15
                        break

            if status["exit_code"] is not None:
                final_rc = int(status["exit_code"])
                log(f"detached job exited with code {final_rc} after {elapsed:.1f}s")
                break
            if not status["alive"]:
                log(f"detached process no longer alive after {elapsed:.1f}s without exit file")
                final_rc = -1
                break

            # True deadlock check: BOTH log_bytes frozen AND gpu_util == 0% for >= deadlock_timeout_s
            idle_duration = time.time() - last_activity_t
            if idle_duration >= deadlock_timeout_s and (gpu_util == 0):
                deadlock_detected = True
                log(
                    f"DEADLOCK DETECTED: log frozen at {offset} bytes and gpu_util==0% for {idle_duration:.0f}s "
                    f"(>= {deadlock_timeout_s}s); terminating remote process group"
                )
                try:
                    self.exec_short(
                        f"import os, signal\npid=int(open({pid_path!r}).read())\nos.killpg(pid, signal.SIGKILL)\n",
                        timeout=25,
                    )
                except Exception:  # noqa: BLE001
                    pass
                final_rc = -9
                break

        return {
            "exit_code": final_rc,
            "elapsed_s": round(time.time() - t0, 1),
            "deadlock_detected": deadlock_detected,
            "last_gpu_sample": last_gpu_sample,
        }

    def stop(self) -> dict[str, str]:
        if self._stopped:
            return {"status": "already_stopped"}
        self._stopped = True
        if self.started:
            rc, out, err = self.cmd("stop", "-s", self.name, timeout=180)
            log(f"stop '{self.name}' rc={rc} {(out + err).strip()[-200:]}")
        # Verify zero leaked sessions on server
        _, s_out, s_err = self.cmd("sessions", timeout=90)
        server_status = (s_out + s_err).strip()
        log(f"server sessions check: {server_status}")
        return {"checked_utc": utc_now(), "server_status": server_status}


def build_stage0_bundle(dest: Path) -> Path:
    """Package looped_lab Python package into a clean tar.gz for remote execution."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    pkg_dir = ROOT / "looped_lab"
    with tarfile.open(dest, "w:gz") as tar:
        for path in sorted(pkg_dir.glob("*.py")):
            tar.add(path, arcname=f"looped_lab/{path.name}")
    return dest


def run_remote_stage(
    stage_name: str,
    remote_script_name: str,
    script_args: list[str] | None = None,
    *,
    gpus: tuple[str, ...] = DEFAULT_GPUS,
    cu_cap: float = 268.0,
    max_wall_s: int = 5400,
    cfg: str | None = None,
    session_name: str | None = None,
    acquire_rounds: int = 12,
    round_sleep_s: int = 45,
) -> dict[str, object]:
    """Execute any stage script on live Colab G4/H100/A100 with full CU accounting and receipt download."""
    stage_dir = RESULTS_DIR / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_stage0_bundle(ROOT / ".scratch" / f"{stage_name}_bundle.tgz")
    cfg_path = cfg or f"/tmp/colab-looped-{stage_name}.json"
    sess_name = session_name or f"looped-{stage_name}"

    sess = DetachedColabSession(cfg=cfg_path, name=sess_name)
    usage_before = sess.usage()
    start_cu = usage_before["balance_cu"]
    log(f"CU before {stage_name}: {start_cu} (cap: {cu_cap})")

    run_summary: dict[str, object] = {
        "stage": stage_name,
        "started_utc": utc_now(),
        "requested_gpus": list(gpus),
        "remote_script": remote_script_name,
        "script_args": list(script_args or []),
        "cu_cap": cu_cap,
        "usage_before": usage_before,
    }
    remote_out = f"{REMOTE_ROOT}/out_{stage_name}"
    remote_log = f"/tmp/{stage_name}_remote.log"
    remote_pid = f"/tmp/{stage_name}_remote.pid"
    remote_exit = f"/tmp/{stage_name}_remote.exit"
    try:
        gpu = sess.start(gpus=gpus, acquire_rounds=acquire_rounds, round_sleep_s=round_sleep_s)
        run_summary["assigned_gpu_tier"] = gpu
        sess.upload(bundle, f"/content/{stage_name}_bundle.tgz")
        extract_code = (
            "import os, tarfile\n"
            f"os.makedirs({remote_out!r}, exist_ok=True)\n"
            f"with tarfile.open('/content/{stage_name}_bundle.tgz', 'r:gz') as tar:\n"
            f"    tar.extractall({REMOTE_ROOT!r})\n"
            "print('STAGE_BUNDLE_READY')\n"
        )
        out = sess.exec_short(extract_code, timeout=60)
        if "STAGE_BUNDLE_READY" not in out:
            raise RuntimeError(f"Bundle extraction failed: {out}")

        full_args = ["--out-dir", remote_out] + list(script_args or [])
        try:
            exec_meta = sess.run_detached_python(
                remote_script=f"{REMOTE_ROOT}/looped_lab/{remote_script_name}",
                script_args=full_args,
                log_path=remote_log,
                pid_path=remote_pid,
                exit_path=remote_exit,
                poll_interval_s=25,
                max_wall_s=max_wall_s,
                cu_cap=cu_cap,
                start_cu=start_cu,
            )
            run_summary["remote_exec"] = exec_meta
        except Exception as exc:  # noqa: BLE001
            run_summary["remote_exec_error"] = f"{type(exc).__name__}: {exc}"
            log(f"remote_exec interrupted ({run_summary['remote_exec_error']}); salvaging completed receipts before teardown")
            raise
        finally:
            if sess.started:
                try:
                    pack_code = (
                        "import os, tarfile\n"
                        f"with tarfile.open('/content/{stage_name}_receipts.tgz', 'w:gz') as tar:\n"
                        f"    if os.path.exists({remote_out!r}): tar.add({remote_out!r}, arcname='out')\n"
                        f"    if os.path.exists({remote_log!r}): tar.add({remote_log!r}, arcname='{stage_name}_remote.log')\n"
                        "print('RECEIPTS_PACKED')\n"
                    )
                    sess.exec_short(pack_code, timeout=120)
                    local_tgz = stage_dir / f"{stage_name}_receipts.tgz"
                    sess.download(f"/content/{stage_name}_receipts.tgz", local_tgz)
                    with tarfile.open(local_tgz, "r:gz") as tar:
                        for member in tar.getmembers():
                            if member.isfile():
                                dest_name = member.name[4:] if member.name.startswith("out/") else member.name
                                dest_path = stage_dir / dest_name
                                dest_path.parent.mkdir(parents=True, exist_ok=True)
                                src = tar.extractfile(member)
                                if src is not None:
                                    dest_path.write_bytes(src.read())
                    local_tgz.unlink(missing_ok=True)
                    log(f"downloaded receipts into {stage_dir}")
                except Exception as dl_exc:  # noqa: BLE001
                    run_summary["download_error"] = f"{type(dl_exc).__name__}: {dl_exc}"
                    log(f"receipt salvage error: {dl_exc}")
    finally:
        teardown = sess.stop()
        usage_after = sess.usage()
        run_summary["teardown"] = teardown
        run_summary["usage_after"] = usage_after
        if start_cu is not None and usage_after["balance_cu"] is not None:
            spent = round(max(0.0, float(start_cu) - float(usage_after["balance_cu"])), 3)
            run_summary["measured_cu_spent"] = spent
            elapsed_hr = max((run_summary.get("remote_exec") or {}).get("elapsed_s", 1.0) / 3600.0, 1e-4)
            run_summary["measured_cu_per_hr"] = round(spent / elapsed_hr, 2)
        run_summary["finished_utc"] = utc_now()
        write_json(stage_dir / f"{stage_name}_run_receipt.json", run_summary)
        log(f"wrote {stage_dir / f'{stage_name}_run_receipt.json'}")
    return run_summary


def run_stage0(
    gpus: tuple[str, ...] = DEFAULT_GPUS,
    steps: str = "all",
    cu_cap: float = 268.0,
    max_wall_s: int = 5400,
    cfg: str = DEFAULT_CFG,
    session_name: str = DEFAULT_SESSION,
    acquire_rounds: int = 12,
) -> dict[str, object]:
    """Execute Stage 0 on live Colab G4/H100/A100 with full CU accounting and receipt download."""
    return run_remote_stage(
        stage_name="stage0",
        remote_script_name="stage0_remote.py",
        script_args=["--steps", steps],
        gpus=gpus,
        cu_cap=cu_cap,
        max_wall_s=max_wall_s,
        cfg=cfg,
        session_name=session_name,
        acquire_rounds=acquire_rounds,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s0 = sub.add_parser("stage0", help="Run Stage 0 H100/A100 Day-1 audit and baselines")
    s0.add_argument("--gpus", default="G4,H100,A100", help="Comma-separated GPU fallback order")
    s0.add_argument("--steps", default="all", help="Comma-separated steps or 'all'")
    s0.add_argument("--cu-cap", type=float, default=268.0, help="Hard CU cap (default 268 = 10% of 2680)")
    s0.add_argument("--max-wall-s", type=int, default=5400, help="Maximum wall-clock seconds")
    s0.add_argument("--cfg", default=DEFAULT_CFG)
    s0.add_argument("--session", default=DEFAULT_SESSION)
    s0.add_argument("--acquire-rounds", type=int, default=12, help="Number of 503 retry rounds")

    run_p = sub.add_parser("run-stage", help="Run any named stage script with G4 > H100 > A100 priority")
    run_p.add_argument("--stage", required=True, help="Stage name (e.g. stage1, stage2, stage3)")
    run_p.add_argument("--script", required=True, help="Script filename inside looped_lab/")
    run_p.add_argument("--gpus", default="G4,H100,A100")
    run_p.add_argument("--cu-cap", type=float, default=536.0)
    run_p.add_argument("--max-wall-s", type=int, default=7200)
    run_p.add_argument("--acquire-rounds", type=int, default=20)
    run_p.add_argument("--extra-args", nargs="*", default=[])

    args = parser.parse_args(argv)
    if args.cmd == "stage0":
        gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
        res = run_stage0(
            gpus=gpus,
            steps=args.steps,
            cu_cap=args.cu_cap,
            max_wall_s=args.max_wall_s,
            cfg=args.cfg,
            session_name=args.session,
            acquire_rounds=args.acquire_rounds,
        )
        rc = (res.get("remote_exec") or {}).get("exit_code")
        if rc not in (0, None):
            sys.exit(int(rc))
    elif args.cmd == "run-stage":
        gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
        res = run_remote_stage(
            stage_name=args.stage,
            remote_script_name=args.script,
            script_args=list(args.extra_args),
            gpus=gpus,
            cu_cap=args.cu_cap,
            max_wall_s=args.max_wall_s,
            acquire_rounds=args.acquire_rounds,
        )
        rc = (res.get("remote_exec") or {}).get("exit_code")
        if rc not in (0, None):
            sys.exit(int(rc))


if __name__ == "__main__":
    main()
