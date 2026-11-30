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


def generate_stage1_charts(stage1_dir: Path, stage0_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    master = _read(stage1_dir / "stage1_master.json")
    if not master:
        return written

    # 1A: Untruncated P1..P5 curve (with Stage 0 1536-tok overlay when available)
    untrunc = master.get("untruncated_pilot") or {}
    valid_p = [p for p in (1, 2, 3, 4, 5) if untrunc.get(f"P{p}", {}).get("status") == "ok"]
    if valid_p:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
        tot = [100.0 * (untrunc[f"P{p}"]["total_acc"] or 0.0) for p in valid_p]
        cod = [100.0 * (untrunc[f"P{p}"]["coding_acc"] or 0.0) for p in valid_p]
        rea = [100.0 * (untrunc[f"P{p}"]["reasoning_acc"] or 0.0) for p in valid_p]
        ax1.plot(valid_p, tot, marker="o", lw=2.5, color="#0b3d7a", label="Overall untruncated (max 3072 tok)")
        ax1.plot(valid_p, cod, marker="s", lw=1.9, ls="--", color="#257de0", label="Coding (12)")
        ax1.plot(valid_p, rea, marker="^", lw=1.9, ls=":", color="#f47230", label="Reasoning (8)")
        s0_pilot = _read(stage0_dir / "varloop_pilot.json")
        if s0_pilot and s0_pilot.get("by_pass_summary"):
            s0_tot = [100.0 * (s0_pilot["by_pass_summary"].get(f"P{p}", {}).get("total_acc") or 0.0) for p in valid_p]
            ax1.plot(valid_p, s0_tot, marker="x", lw=1.4, ls="-.", color="#999999", label="Stage 0 capped (max 1536 tok)")
        ax1.set_xticks(valid_p)
        ax1.set_xticklabels([f"P{p}" for p in valid_p])
        ax1.set_ylim(0, 105)
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_title("A. Untruncated accuracy across recurrent passes")
        ax1.grid(axis="y", color="#e6e6e6")
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.legend(frameon=False, fontsize=8.5)

        toks = [untrunc[f"P{p}"].get("mean_output_tokens") or 0.0 for p in valid_p]
        ax2.bar([f"P{p}" for p in valid_p], toks, color="#257de0", width=0.55)
        for idx, val in enumerate(toks):
            ax2.text(idx, val + max(toks) * 0.02, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax2.set_ylabel("Mean output tokens per item")
        ax2.set_title("B. Reasoning + response length by pass count")
        ax2.grid(axis="y", color="#e6e6e6")
        ax2.spines[["top", "right"]].set_visible(False)

        fig.tight_layout()
        p_out = out_dir / "stage1_untruncated_sawtooth.png"
        fig.savefig(p_out, dpi=200)
        plt.close(fig)
        written.append(p_out)

    # 1B: Causal gate-vs-payload decomposition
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
            fig, ax = plt.subplots(1, 1, figsize=(10.4, 4.8))
            vals = [ref[k]["mean_abs_delta_target_lp"] for k, _ in present]
            colors = ["#888888" if k == "identity" else ("#257de0" if "replay" in k else "#f47230") for k, _ in present]
            ax.bar([lbl for _, lbl in present], vals, color=colors, width=0.58)
            for idx, v in enumerate(vals):
                ax.text(idx, v + max(vals, default=0.1) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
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

    # 1C: Matched-capacity 0.11% controller-only vs. readout-only post-training
    pt_runs = [r for r in master.get("posttrain_runs", []) if r.get("status") == "ok"]
    if pt_runs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
        arm_names = [r["arm"].replace("_", "\n") for r in pt_runs]
        tr_gains = [r.get("train_lp_gain") or 0.0 for r in pt_runs]
        va_gains = [r.get("val_lp_gain") or 0.0 for r in pt_runs]
        xs = list(range(len(pt_runs)))
        w = 0.34
        ax1.bar([x - w / 2 for x in xs], tr_gains, width=w, color="#0b3d7a", label="Train target log-prob gain")
        ax1.bar([x + w / 2 for x in xs], va_gains, width=w, color="#257de0", label="Validation target log-prob gain")
        ax1.axhline(0.0, color="#666666", lw=0.9)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(arm_names)
        ax1.set_ylabel("Delta mean target log-probability")
        ax1.set_title("A. Matched-capacity (28.31M / 0.11%) post-training gains")
        ax1.grid(axis="y", color="#e6e6e6")
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.legend(frameon=False, fontsize=8.5)

        for r in pt_runs:
            full_r = _read(stage1_dir / f"posttrain_{r['arm']}.json") or {}
            hist = full_r.get("history") or []
            if hist:
                steps = [h["step"] for h in hist]
                lps = [h["train_lp"] for h in hist]
                ax2.plot(steps, lps, marker="o", lw=2.0, label=r["arm"])
        ax2.set_xlabel("Antithetic ES optimization step")
        ax2.set_ylabel("Train mean target log-probability")
        ax2.set_title("B. Optimization trajectory across steps")
        ax2.grid(axis="y", color="#e6e6e6")
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.legend(frameon=False, fontsize=8.5)

        fig.tight_layout()
        p_out = out_dir / "stage1_posttrain_showdown.png"
        fig.savefig(p_out, dpi=200)
        plt.close(fig)
        written.append(p_out)
    return written


def generate_stage2_3_charts(stage2_dir: Path, stage3_dir: Path, alloc_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 2: Allocator root cause & serving economics
    s2 = _read(stage2_dir / "stage2_master.json")
    alloc = _read(alloc_dir / "allocator_root_cause.json")
    if s2 and s2.get("arms"):
        ok_arms = [(a, r) for a, r in s2["arms"].items() if r.get("status") == "ok" and r.get("serving")]
        if ok_arms:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
            labels = [a.replace("_", "\n") for a, _ in ok_arms]
            b1 = [r["serving"].get("interactive_b1", {}).get("output_tok_s", 0.0) for _, r in ok_arms]
            b32 = [r["serving"].get("saturated_b32", {}).get("output_tok_s", 0.0) for _, r in ok_arms]
            xs = list(range(len(ok_arms)))
            w = 0.36
            ax1.bar([x - w / 2 for x in xs], b1, width=w, color="#0b3d7a", label="Interactive B=1")
            ax1.bar([x + w / 2 for x in xs], b32, width=w, color="#257de0", label="Batched B=32")
            ax1.set_xticks(xs)
            ax1.set_xticklabels(labels, fontsize=8)
            ax1.set_ylabel("Output tokens / second")
            ax1.set_title("A. Study 2 serving throughput by configuration")
            ax1.grid(axis="y", color="#e6e6e6")
            ax1.spines[["top", "right"]].set_visible(False)
            ax1.legend(frameon=False, fontsize=8.5)

            conc = [
                (r.get("vllm_log_metrics") or {}).get("reported_max_concurrency_x") or 0.0
                for _, r in ok_arms
            ]
            ax2.bar(xs, conc, color="#f47230", width=0.55)
            for idx, v in enumerate(conc):
                ax2.text(idx, v + max(conc, default=1.0) * 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.5)
            ax2.set_xticks(xs)
            ax2.set_xticklabels(labels, fontsize=8)
            ax2.set_ylabel("Reported max concurrency @ 32K tokens (x)")
            ax2.set_title("B. Scheduler 32K admission concurrency by arm")
            ax2.grid(axis="y", color="#e6e6e6")
            ax2.spines[["top", "right"]].set_visible(False)

            fig.tight_layout()
            p_out = out_dir / "stage2_serving_economics.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)

    if alloc and alloc.get("configs"):
        ok_cfg = [c for c in alloc["configs"] if c.get("status") == "ok" and (c.get("vllm_log_metrics") or {}).get("reported_max_concurrency_x")]
        if ok_cfg:
            fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.8))
            lbls = [c["tag"].replace("_", "\n") for c in ok_cfg]
            vals = [c["vllm_log_metrics"]["reported_max_concurrency_x"] for c in ok_cfg]
            ax.bar(lbls, vals, color="#257de0", width=0.56)
            for idx, v in enumerate(vals):
                ax.text(idx, v + max(vals) * 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.5)
            ax.set_ylabel("Reported max 32K concurrency (x)")
            ax.set_title("Hybrid KV + conv_state allocator concurrency across block sizes, FP8 KV, and cache modes")
            ax.grid(axis="y", color="#e6e6e6")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            p_out = out_dir / "stage2_allocator_probe.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)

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
            for idx, v in enumerate(accs):
                ax1.text(idx, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
            ax1.set_ylim(0, 108)
            ax1.set_ylabel("Held-out accuracy (%)")
            ax1.set_title("A. Held-out accuracy (coding + reasoning + safety + long-context)")
            ax1.grid(axis="y", color="#e6e6e6")
            ax1.spines[["top", "right"]].set_visible(False)

            ax2.bar(labels, costs, color=colors, width=0.58)
            for idx, v in enumerate(costs):
                ax2.text(idx, v + max(costs) * 0.02, f"${v:.2f}m", ha="center", va="bottom", fontsize=8)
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


def generate_stage4_charts(stage4_dir: Path, stage3_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    m4 = _read(stage4_dir / "stage4_master.json")
    if not m4:
        return written

    # 4A: Bit-exact causal gate-vs-payload decomposition (Panel A: P4 all arms, Panel B: layer & stream localization)
    exact_runs = [r for r in m4.get("exact_causal", []) if r.get("status") == "ok" and r.get("arm_summary")]
    if exact_runs:
        by_key = {(r["passes"], r["group"]): r for r in exact_runs}
        p4_all = by_key.get((4, "all"), exact_runs[0])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))
        arm_keys = [
            ("identity", "Identity\n(Cold Audit)"),
            ("replay_both", "Replay\nBoth Gates"),
            ("replay_gain_only", "Gain\nOnly"),
            ("replay_forget_only", "Forget\nOnly"),
            ("replace_message", "2304-d\nPayload"),
            ("reciprocal_deep_to_prev", "Reciprocal\nP4 -> P3"),
        ]
        ref = p4_all["arm_summary"]
        present = [(k, lbl) for k, lbl in arm_keys if k in ref]
        vals = [ref[k]["mean_abs_delta_target_lp"] for k, _ in present]
        colors = ["#888888" if k == "identity" else ("#0b3d7a" if k == "replay_both" else ("#257de0" if "replay" in k else "#f47230")) for k, _ in present]
        xs = list(range(len(present)))
        ax1.bar(xs, vals, color=colors, width=0.58)
        for idx, v in enumerate(vals):
            ax1.text(idx, v + max(vals, default=0.1) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        null_max = p4_all.get("null_control_max_abs_delta") or 0.0
        ax1.axhline(null_max, color="#c0392b", ls="--", lw=1.6, label=f"5-seed random null max ({null_max:.3f})")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.set_xticks(xs)
        ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.5)
        ax1.set_ylabel("Mean |delta target log-probability|")
        ax1.set_title("A. Bit-exact P=4 causal patch (identity error = 0.000)")
        ax1.grid(axis="y", color="#e6e6e6")
        ax1.spines[["top", "right"]].set_visible(False)

        loc_order = [
            ((4, "all"), "All Core\n(L6-17)"),
            ((4, "early_core"), "Early Core\n(L6-11)"),
            ((4, "late_core"), "Late Core\n(L12-17)"),
            ((4, "attn"), "Attn/K/V\nStreams"),
            ((4, "mlp"), "MLP\nStream"),
        ]
        loc_rows = [(lbl, by_key[k]) for k, lbl in loc_order if k in by_key]
        if loc_rows:
            lxs = list(range(len(loc_rows)))
            w = 0.27
            g_vals = [r["arm_summary"]["replay_both"]["mean_abs_delta_target_lp"] for _, r in loc_rows]
            p_vals = [r["arm_summary"]["replace_message"]["mean_abs_delta_target_lp"] for _, r in loc_rows]
            n_vals = [r["null_control_max_abs_delta"] for _, r in loc_rows]
            ax2.bar([x - w for x in lxs], g_vals, width=w, color="#0b3d7a", label="Replay gates only")
            ax2.bar(lxs, p_vals, width=w, color="#f47230", label="Replace 2304-d payload")
            ax2.bar([x + w for x in lxs], n_vals, width=w, color="#c0392b", alpha=0.75, label="5-seed random null max")
            ax2.set_xticks(lxs)
            ax2.set_xticklabels([lbl for lbl, _ in loc_rows], fontsize=8.5)
            ax2.set_ylabel("Mean |delta target log-probability|")
            ax2.set_title("B. Causal localization: Late core (L12-17) & Attention")
            ax2.grid(axis="y", color="#e6e6e6")
            ax2.spines[["top", "right"]].set_visible(False)
            ax2.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        p_out = out_dir / "stage4_exact_causal.png"
        fig.savefig(p_out, dpi=200)
        plt.close(fig)
        written.append(p_out)

    # 4B: Clean 3-seed pure-BF16 matched-capacity post-training showdown
    pt4 = [r for r in m4.get("clean_posttrain", []) if r.get("status") == "ok"]
    if pt4:
        ctrl = [r for r in pt4 if r["arm"] == "controller_bf16"]
        read = [r for r in pt4 if r["arm"] == "readout_bf16_pure"]
        if ctrl and read:
            import statistics
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
            xs = [0, 1]
            labels = ["0.11% Loop Controllers\n(28.31M BF16)", "0.11% Coda Readout\n(28.31M pure BF16)"]
            tr_means = [statistics.mean(r["train_lp_gain"] for r in ctrl), statistics.mean(r["train_lp_gain"] for r in read)]
            ho_means = [statistics.mean(r["heldout_lp_gain"] for r in ctrl), statistics.mean(r["heldout_lp_gain"] for r in read)]
            ax1.bar(xs, tr_means, color=["#0b3d7a", "#f47230"], width=0.48)
            for idx, group in enumerate((ctrl, read)):
                for r in group:
                    ax1.scatter([idx], [r["train_lp_gain"]], color="#111111", zorder=5, s=28)
            ax1.axhline(0.0, color="#666666", lw=0.9)
            ax1.set_xticks(xs)
            ax1.set_xticklabels(labels, fontsize=9)
            ax1.set_ylabel("Mean train target log-prob gain (3 seeds)")
            ax1.set_title("A. Optimization gain (matched 28.31M pure BF16)")
            ax1.grid(axis="y", color="#e6e6e6")
            ax1.spines[["top", "right"]].set_visible(False)

            ax2.bar(xs, ho_means, color=["#0b3d7a", "#f47230"], width=0.48)
            for idx, group in enumerate((ctrl, read)):
                for r in group:
                    ax2.scatter([idx], [r["heldout_lp_gain"]], color="#111111", zorder=5, s=28)
            ax2.axhline(0.0, color="#666666", lw=0.9)
            ax2.set_xticks(xs)
            ax2.set_xticklabels(labels, fontsize=9)
            ax2.set_ylabel("Mean held-out target log-prob gain (3 seeds)")
            ax2.set_title("B. Strictly held-out generalization (3/3 vs. 1/3 positive)")
            ax2.grid(axis="y", color="#e6e6e6")
            ax2.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            p_out = out_dir / "stage4_posttrain_3seed.png"
            fig.savefig(p_out, dpi=200)
            plt.close(fig)
            written.append(p_out)

    # 4C: Exact vLLM Planner 32K Reservation Decomposition (isolating 13.28 GiB conv_state over-reservation!)
    import re
    topo_specs = [
        ("unshared_auto", "Unshared\n(48 attn + 48 conv)"),
        ("selective_global_only_auto", "Share Global\n(44 attn + 48 conv)"),
        ("selective_sw_only_auto", "Share SWA\n(28 attn + 48 conv)"),
        ("all_shared_auto", "Share All KV\n(24 attn + 48 conv)"),
    ]
    topo_gibs = []
    for fname, lbl in topo_specs:
        d = _read(stage4_dir / f"selective_kv_{fname}.json") or {}
        m = re.search(r"\(([0-9.]+)\s+GiB KV cache is needed", d.get("error") or "")
        if m:
            topo_gibs.append((lbl, float(m.group(1)), "#257de0"))
    qwen = m4.get("qwen_comparator") or {}
    if topo_gibs:
        topo_gibs.append(("Analytical\nLive KV+Conv", 1.159, "#1b9e77"))
        if qwen.get("status") == "ok" and (qwen.get("vllm_log_metrics") or {}).get("reported_max_concurrency_x"):
            q_gib = qwen["vllm_log_metrics"]["available_kv_cache_gib"] / qwen["vllm_log_metrics"]["reported_max_concurrency_x"]
            topo_gibs.append(("Qwen3.5-35B-A3B\n(GDN, same A100)", round(q_gib, 2), "#f47230"))
        fig, ax = plt.subplots(1, 1, figsize=(11.2, 4.8))
        xs = list(range(len(topo_gibs)))
        ax.bar(xs, [v for _, v, _ in topo_gibs], color=[c for _, _, c in topo_gibs], width=0.56)
        for idx, (_, v, _) in enumerate(topo_gibs):
            ax.text(idx, v + 0.35, f"{v:.2f} GiB", ha="center", va="bottom", fontsize=8.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for lbl, _, _ in topo_gibs], fontsize=8.5)
        ax.set_ylabel("vLLM KV reservation per 32K request (GiB)")
        ax.set_title("Hybrid allocator isolation: 13.28 GiB conv_state over-reservation blocks all attention-KV sharing")
        ax.set_ylim(0, 17.8)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        p_out = out_dir / "stage4_allocator_isolation.png"
        fig.savefig(p_out, dpi=200)
        plt.close(fig)
        written.append(p_out)

    # 4D: Combined Stage 3 + Qwen3.5 comparator frontier if Qwen succeeded
    s3 = _read(stage3_dir / "stage3_master.json")
    if qwen.get("status") == "ok" and s3 and s3.get("results"):
        rows = [(t, r) for t, r in s3["results"].items() if r.get("status") == "ok" and r.get("usd_per_successful_task") is not None]
        rows.append(("qwen35_35b_a3b_int4", qwen))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
        xs = list(range(len(rows)))
        labels = [t.replace("_", "\n") for t, _ in rows]
        accs = [100.0 * (r["total_acc"] or 0.0) for _, r in rows]
        costs = [1000.0 * (r["usd_per_successful_task"] or 0.0) for _, r in rows]
        colors = ["#f47230" if "qwen" in t else "#257de0" for t, _ in rows]
        ax1.bar(xs, accs, color=colors, width=0.58)
        for idx, v in enumerate(accs):
            ax1.text(idx, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels, fontsize=8)
        ax1.set_ylim(0, 108)
        ax1.set_ylabel("Held-out accuracy (%)")
        ax1.set_title("A. Held-out accuracy (N=26): Looped Inkling-2 vs. Qwen3.5-35B-A3B")
        ax1.grid(axis="y", color="#e6e6e6")
        ax1.spines[["top", "right"]].set_visible(False)

        ax2.bar(xs, costs, color=colors, width=0.58)
        for idx, v in enumerate(costs):
            ax2.text(idx, v + max(costs) * 0.02, f"${v:.2f}m", ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, fontsize=8)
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
    s0_dir = rdir / "stage0"
    # Support both separate stage dirs and single-session stages_1_2_3/ layout
    s1_dir = rdir / "stages_1_2_3" / "stage1" if (rdir / "stages_1_2_3" / "stage1" / "stage1_master.json").exists() else rdir / "stage1"
    s23_root = rdir / "stages_1_2_3" / "stage2_3"
    s2_dir = s23_root / "stage2" if (s23_root / "stage2" / "stage2_master.json").exists() else rdir / "stage2"
    s3_dir = s23_root / "stage3" if (s23_root / "stage3" / "stage3_master.json").exists() else rdir / "stage3"
    alloc_dir = s23_root if (s23_root / "allocator_root_cause.json").exists() else rdir / "stage2"
    s4_dir = rdir / "stage4"

    written = []
    written.extend(generate_stage0_charts(s0_dir, figs))
    written.extend(generate_stage1_charts(s1_dir, s0_dir, figs))
    written.extend(generate_stage2_3_charts(s2_dir, s3_dir, alloc_dir, figs))
    written.extend(generate_stage4_charts(s4_dir, s3_dir, figs))
    print(json.dumps({"generated_figures": [str(p) for p in written]}, indent=2))


if __name__ == "__main__":
    main()
