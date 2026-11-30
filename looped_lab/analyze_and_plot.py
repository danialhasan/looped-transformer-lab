"""Receipt-driven analysis and publication chart generator for looped-transformer-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def generate_stage0_charts(stage0_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot = _read(stage0_dir / "varloop_pilot.json")
    d_veto = _read(stage0_dir / "d_veto_audit.json")

    if pilot and pilot.get("by_pass_summary"):
        passes = [1, 2, 3, 4, 5]
        by_p = pilot["by_pass_summary"]
        valid = [p for p in passes if by_p.get(f"P{p}", {}).get("status") == "ok"]
        if valid:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
            tot = [100.0 * (by_p[f"P{p}"]["total_acc"] or 0.0) for p in valid]
            cod = [100.0 * (by_p[f"P{p}"]["coding_acc"] or 0.0) for p in valid]
            rea = [100.0 * (by_p[f"P{p}"]["reasoning_acc"] or 0.0) for p in valid]
            ax1.plot(valid, tot, marker="o", lw=2.4, color="#0b3d7a", label="Overall (28 paired items)")
            ax1.plot(valid, cod, marker="s", lw=1.8, ls="--", color="#257de0", label="Executable coding (12)")
            ax1.plot(valid, rea, marker="^", lw=1.8, ls=":", color="#f47230", label="Verifiable reasoning (8)")
            ax1.set_xticks(valid)
            ax1.set_xticklabels([f"P{p}" for p in valid])
            ax1.set_ylim(0, 105)
            ax1.set_ylabel("Accuracy (%)")
            ax1.set_title("A. Paired accuracy across recurrent passes (TML-d24-varloop)")
            ax1.grid(axis="y", color="#e6e6e6")
            ax1.spines[["top", "right"]].set_visible(False)
            ax1.legend(frameon=False, fontsize=8.5)

            gpu_s = [by_p[f"P{p}"].get("gpu_s_per_successful_task") or 0.0 for p in valid]
            ax2.bar([f"P{p}" for p in valid], gpu_s, color="#257de0", width=0.55)
            for idx, val in enumerate(gpu_s):
                ax2.text(idx, val + max(gpu_s) * 0.02, f"{val:.1f}s", ha="center", va="bottom", fontsize=8.5)
            ax2.set_ylabel("GPU-seconds per successful task")
            ax2.set_title("B. Compute cost per successful task by pass count")
            ax2.grid(axis="y", color="#e6e6e6")
            ax2.spines[["top", "right"]].set_visible(False)

            fig.tight_layout()
            p_out = out_dir / "stage0_varloop_pilot.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)

    if d_veto and d_veto.get("veto_analysis"):
        va = d_veto["veto_analysis"]
        batches = [b for b in ("batch_1", "batch_4", "batch_16") if va.get(b, {}).get("best_dspark_agg_tok_s")]
        if batches:
            fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.6))
            xs = list(range(len(batches)))
            dspark_vals = [va[b]["best_dspark_agg_tok_s"] for b in batches]
            opt_d_vals = [
                va[b]["best_dspark_agg_tok_s"] * (1.0 + va[b]["best_optimistic_gain_vs_dspark"])
                for b in batches
            ]
            w = 0.34
            ax.bar([x - w / 2 for x in xs], dspark_vals, width=w, color="#0b3d7a", label="Measured tuned 3-layer DSpark")
            ax.bar([x + w / 2 for x in xs], opt_d_vals, width=w, color="#f47230", label="Optimistic 100%-accept Direction D upper bound")
            ax.set_xticks(xs)
            ax.set_xticklabels([b.replace("batch_", "Batch ") for b in batches])
            ax.set_ylabel("Aggregate output tokens / second")
            ax.set_title("Direction D self-speculation profitability veto vs. tuned DSpark")
            ax.grid(axis="y", color="#e6e6e6")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
            fig.tight_layout()
            p_out = out_dir / "stage0_d_veto.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)

    return written


def generate_stage1_charts(stage1_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    master = _read(stage1_dir / "stage1_master.json")
    if not master:
        return written

    causal = [r for r in master.get("causal_runs", []) if r.get("status") == "ok" and r.get("arm_summary")]
    if causal:
        ref = causal[0]["arm_summary"]
        arm_keys = [
            ("identity", "Identity\n(Cold Audit)"),
            ("replay_both", "Replay P3\nGates Only"),
            ("replay_gain_only", "Replay\nGain Only"),
            ("replay_forget_only", "Replay\nForget Only"),
            ("replace_message", "Replace Full\n2304-d Payload"),
            ("reciprocal_deep_to_prev", "Reciprocal\nP4 -> P3"),
        ]
        present = [(k, lbl) for k, lbl in arm_keys if k in ref]
        if present:
            fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
            vals = [ref[k]["mean_abs_delta_target_lp"] for k, _ in present]
            colors = ["#888888" if k == "identity" else ("#257de0" if "replay" in k else "#f47230") for k, _ in present]
            ax.bar([lbl for _, lbl in present], vals, color=colors, width=0.58)
            null_vals = [ref[f"norm_matched_random_s{i}"]["mean_abs_delta_target_lp"] for i in range(5) if f"norm_matched_random_s{i}" in ref]
            if null_vals:
                ax.axhline(max(null_vals), color="#c0392b", ls="--", lw=1.6, label=f"Norm-matched random null ceiling ({max(null_vals):.3f})")
                ax.legend(frameon=False, fontsize=9)
            ax.set_ylabel("Mean |delta target log-probability|")
            ax.set_title(f"Study 1 causal decomposition: Gate control vs. 2304-dim payload (P={causal[0]['passes']}, {causal[0]['group']})")
            ax.grid(axis="y", color="#e6e6e6")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            p_out = out_dir / "stage1_causal_decomposition.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)
    return written


def generate_stage2_3_charts(stage2_dir: Path, stage3_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    s3 = _read(stage3_dir / "stage3_master.json")
    if s3 and s3.get("results"):
        ok_rows = [(tag, r) for tag, r in s3["results"].items() if r.get("status") == "ok" and r.get("usd_per_successful_task") is not None]
        if ok_rows:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
            labels = [t.replace("_", "\n") for t, _ in ok_rows]
            accs = [100.0 * (r["total_acc"] or 0.0) for _, r in ok_rows]
            costs = [1000.0 * (r["usd_per_successful_task"] or 0.0) for _, r in ok_rows]  # millidollars / task
            colors = ["#f47230" if "qwen" in t else "#257de0" for t, _ in ok_rows]
            ax1.bar(labels, accs, color=colors, width=0.58)
            ax1.set_ylim(0, 105)
            ax1.set_ylabel("Held-out accuracy (%)")
            ax1.set_title("A. Held-out accuracy (coding + reasoning + safety + long-context)")
            ax1.grid(axis="y", color="#e6e6e6")
            ax1.spines[["top", "right"]].set_visible(False)

            ax2.bar(labels, costs, color=colors, width=0.58)
            ax2.set_ylabel("Cost per successful task (USD x 1e-3)")
            ax2.set_title("B. Economic cost per successful task (lower is better)")
            ax2.grid(axis="y", color="#e6e6e6")
            ax2.spines[["top", "right"]].set_visible(False)

            fig.tight_layout()
            p_out = out_dir / "stage3_cost_quality_frontier.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(RESULTS))
    args = parser.parse_args(argv)
    rdir = Path(args.results_dir)
    figs = rdir / "figures"
    written = []
    written.extend(generate_stage0_charts(rdir / "stage0", figs))
    written.extend(generate_stage1_charts(rdir / "stage1", figs))
    written.extend(generate_stage2_3_charts(rdir / "stage2", rdir / "stage3", figs))
    print(json.dumps({"generated_figures": [str(p) for p in written]}, indent=2))


if __name__ == "__main__":
    main()
