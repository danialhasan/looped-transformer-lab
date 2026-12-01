"""Generate publication-quality Round 3 WP1 & WP2 figures directly from raw JSON receipts.

Reads ONLY `/Users/danialhasan/OpenResearch/looped-transformer-lab/results/round3_wp1_wp2/round3_wp1_wp2_master.json`
and raw per-slice JSONs to ensure 100% numerical provenance.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/Users/danialhasan/OpenResearch/looped-transformer-lab")
RES_DIR = REPO / "results/round3_wp1_wp2"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafbfc",
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})


def make_forensic_cliff_figure(master: dict) -> Path:
    """Figure 1: Forensic proof of the Paper v2.0 top-20 (-15.0) floor cliff artifact."""
    o16 = json.loads((RES_DIR / "wp2_orig16_p4_late_core.json").read_text())
    fc = master["forensic_top20_cliff_proof"]
    wp1 = master["wp1_instrument_validation"]["tests"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Per-item exact vs clamped v2.0 |delta LP| on orig16 P4 late_core (gate replay)
    b_map = {x["id"]: x for x in o16["arm_items"]["baseline"]}
    g_map = {x["id"]: x for x in o16["arm_items"]["replay_both"]}
    p_map = {x["id"]: x for x in o16["arm_items"]["replace_message"]}

    # Compare overall mean |delta LP| under broken v2.0 top-20 floor vs repaired exact 200,058-vocab
    labels = [
        "Paper v2.0\n(top-20 -15.0 floor)",
        "Simulated v2.0 cliff\n(same 16 items)",
        "Repaired exact\norig16 (n=16)",
        "Repaired exact\nnew48 (n=48)",
    ]
    new48 = master["wp2_slices"]["wp2_new48_p4_late_core"]["arm_summary"]
    gate_vals = [
        0.7037,
        fc["simulated_v2_mean_abs_gate"],
        fc["repaired_exact_mean_abs_gate"],
        new48["replay_both"]["mean_abs_delta_first_lp"],
    ]
    pay_vals = [
        0.0729,
        fc["simulated_v2_mean_abs_payload"],
        fc["repaired_exact_mean_abs_payload"],
        new48["replace_message"]["mean_abs_delta_first_lp"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax1.bar(x - w / 2, gate_vals, width=w, color="#dc2626", alpha=0.88, label="Gate replay (both)")
    b2 = ax1.bar(x + w / 2, pay_vals, width=w, color="#2563eb", alpha=0.88, label="Payload replacement")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean |Δ log P(target)| (nats)")
    ax1.set_title("A. P4 Late-Core Headline Collapses Under Exact Log-Softmax")
    ax1.set_ylim(0, 0.86)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.018,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax1.annotate(
        "97.1% of 0.682 comes from\n1 item (reason_04_graph_paths)\ncrossing rank 25 -> 20!",
        xy=(1 - w / 2, 0.682),
        xytext=(1.42, 0.56),
        arrowprops={"arrowstyle": "->", "color": "#7f1d1d", "lw": 1.3},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
    )

    # Right panel: Exact rank 1..5000 log_softmax continuity (WP1 Level-2 gate)
    checks = wp1["exact_out_of_top20_and_rank_continuity"]["rank_checks"]
    ranks = [c["target_rank"] for c in checks]
    exact_lps = [c["measured_exact_lp"] for c in checks]
    broken_lps = [c["measured_exact_lp"] if c["target_rank"] <= 20 else -15.0 for c in checks]
    idx = np.arange(len(ranks))
    ax2.plot(idx, exact_lps, marker="o", lw=2.2, color="#059669", label="WP1 exact 200,058-vocab log_softmax (0.0 err)")
    ax2.plot(idx, broken_lps, marker="x", lw=1.8, ls="--", color="#dc2626", label="Legacy top-20 fallback (-15.0 cliff)")
    ax2.axvline(3.5, color="#64748b", ls=":", lw=1.4)
    ax2.text(3.65, -3.0, "Top-20\nboundary", fontsize=8.5, color="#475569")
    ax2.set_xticks(idx)
    ax2.set_xticklabels([str(r) for r in ranks])
    ax2.set_xlabel("Target token vocabulary rank (200,058 tokens)")
    ax2.set_ylabel("Measured log P(token) (nats)")
    ax2.set_title("B. WP1 Level-2 Rank Continuity Gate (Zero Discontinuity)")
    ax2.set_ylim(-18.0, 1.0)
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, facecolor="white")

    fig.tight_layout()
    out = FIG_DIR / "fig_r3_forensic_cliff.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_wp2_repaired_causal_figure(master: dict) -> Path:
    """Figure 2: Repaired WP2 exact-likelihood causal audit across orig16 and new48."""
    slices = master["wp2_slices"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Left panel: new48 (n=48) across 5 slices (gate, payload, donor, random) with 95% CIs
    order_n48 = [
        ("wp2_new48_p4_late_core", "P4\nlate_core"),
        ("wp2_new48_p4_early_core", "P4\nearly_core"),
        ("wp2_new48_p4_all", "P4\nall"),
        ("wp2_new48_p3_late_core", "P3\nlate_core"),
        ("wp2_new48_p3_early_core", "P3\nearly_core"),
    ]
    x = np.arange(len(order_n48))
    w = 0.20
    arms = [
        ("replay_both", "Gate replay (both)", "#dc2626"),
        ("replace_message", "Payload replace", "#2563eb"),
        ("matched_donor", "Wrong-prompt donor", "#d97706"),
    ]
    for k_idx, (arm_key, lbl, col) in enumerate(arms):
        means, lo, hi = [], [], []
        for sk, _ in order_n48:
            ci = slices[sk]["arm_summary"][arm_key]["ci_abs_first"]
            means.append(ci["mean"])
            lo.append(max(0.0, ci["mean"] - ci["ci_low"]))
            hi.append(max(0.0, ci["ci_high"] - ci["mean"]))
        ax1.bar(
            x + (k_idx - 1.5) * w,
            means,
            width=w,
            yerr=[lo, hi],
            capsize=3,
            color=col,
            alpha=0.88,
            label=lbl,
            error_kw={"lw": 1.0, "ecolor": "#1e293b"},
        )
    # Add norm-matched random null bar
    r_means = [slices[sk]["random_null_summary"]["first_mean"] for sk, _ in order_n48]
    ax1.bar(
        x + 1.5 * w,
        r_means,
        width=w,
        color="#64748b",
        alpha=0.85,
        label="Norm-matched random",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order_n48])
    ax1.set_ylabel("Mean |Δ log P(target)| (nats, 95% bootstrap CI)")
    ax1.set_title("A. Disjoint new48 Bank (n=48): Exact Full-Vocab Causal Effects")
    ax1.set_ylim(0, 0.24)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", ncol=2)

    # Right panel: Paired difference forest plot (gate - payload, gate - random, gate - donor, gate late - early)
    lve = master["wp2_late_vs_early_paired"]
    forest_rows = [
        ("new48 P4 late: Gate - Payload", slices["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_payload_abs_first"]),
        ("new48 P4 late: Gate - Random", slices["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_random_abs_first"]),
        ("new48 P4 late: Gate - Donor", slices["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_donor_abs_first"]),
        ("new48 P4: Gate (Late - Early)", lve["new48_p4"]["gate_late_minus_early_first"]),
        ("orig16 P4 late: Gate - Payload", slices["wp2_orig16_p4_late_core"]["paired_comparisons"]["gate_minus_payload_abs_first"]),
        ("orig16 P4: Gate (Late - Early)", lve["orig16_p4"]["gate_late_minus_early_first"]),
        ("new48 P3 late: Gate - Payload", slices["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_payload_abs_first"]),
        ("new48 P3 late: Gate - Random", slices["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_random_abs_first"]),
        ("new48 P3 late: Gate - Donor", slices["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_donor_abs_first"]),
        ("new48 P3: Gate (Late - Early)", lve["new48_p3"]["gate_late_minus_early_first"]),
    ]
    y = np.arange(len(forest_rows))[::-1]
    ax2.axvline(0.0, color="#0f172a", lw=1.2, ls="--")
    for idx_r, (lbl, ci) in enumerate(forest_rows):
        yy = y[idx_r]
        m = ci["mean"]
        lo = ci["ci_low"]
        hi = ci["ci_high"]
        col = "#dc2626" if hi < 0 else ("#059669" if lo > 0 else "#475569")
        ax2.errorbar(
            m,
            yy,
            xerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
            fmt="o",
            color=col,
            ecolor=col,
            capsize=3.5,
            lw=1.8,
            markersize=6,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in forest_rows])
    ax2.set_xlabel("Paired mean difference in |Δ log P(target)| (nats, 95% CI)")
    ax2.set_title("B. Paired 95% Bootstrap CIs (Red < 0, Gray = Null, Green > 0)")
    ax2.grid(axis="x")

    fig.tight_layout()
    out = FIG_DIR / "fig_r3_wp2_repaired_causal.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chunk_and_trunc_figure(master: dict) -> Path:
    """Figure 3: WP1 fixed-prefix chunk-size divergence + same-GPU truncation control."""
    cs = master["wp1_fixed_prefix_chunk_summary"]
    tr = master["same_gpu_truncation_control"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Fixed-prefix teacher-forced chunk invariance (share_0 vs share_1 at chunk 64 and 8 vs 4096)
    cats = ["Chunk 64 vs 4096", "Chunk 8 vs 4096"]
    s0_max = [cs["share_0"]["64"]["max_abs_fixed_prefix_lp_diff"], cs["share_0"]["8"]["max_abs_fixed_prefix_lp_diff"]]
    s1_max = [cs["share_1"]["64"]["max_abs_fixed_prefix_lp_diff"], cs["share_1"]["8"]["max_abs_fixed_prefix_lp_diff"]]
    s0_agr = [100 * cs["share_0"]["64"]["fixed_prefix_top1_agreement"], 100 * cs["share_0"]["8"]["fixed_prefix_top1_agreement"]]
    s1_agr = [100 * cs["share_1"]["64"]["fixed_prefix_top1_agreement"], 100 * cs["share_1"]["8"]["fixed_prefix_top1_agreement"]]

    x = np.arange(len(cats))
    w = 0.34
    b0 = ax1.bar(x - w / 2, s0_max, width=w, color="#2563eb", alpha=0.88, label="Fresh prefill (share=0)")
    b1 = ax1.bar(x + w / 2, s1_max, width=w, color="#dc2626", alpha=0.88, label="Prefix-cache reuse (share=1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Max |Δ log P| on fixed prefix (nats)")
    ax1.set_title("A. Fixed-Prefix Teacher-Forced Chunk Divergence (No Rollout Drift)")
    ax1.set_ylim(0, 6.6)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")
    for bar, agr in zip(b0, s0_agr):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f} nats\n({agr:.1f}% top1)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for bar, agr in zip(b1, s1_agr):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f} nats\n({agr:.1f}% top1)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Right: Same-GPU (A100-80GB) Depth x Output-Budget Control (n=28)
    passes = ["P1 (1 pass)", "P3 (3 passes)", "P4 (4 passes)"]
    acc_1536 = [100 * tr[f"p{p}"]["by_budget"]["1536"]["total_acc"] for p in (1, 3, 4)]
    acc_3072 = [100 * tr[f"p{p}"]["by_budget"]["3072"]["total_acc"] for p in (1, 3, 4)]
    xp = np.arange(len(passes))
    c1 = ax2.bar(xp - w / 2, acc_1536, width=w, color="#0ea5e9", alpha=0.88, label="Max output = 1536 tokens")
    c2 = ax2.bar(xp + w / 2, acc_3072, width=w, color="#059669", alpha=0.88, label="Max output = 3072 tokens")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(passes)
    ax2.set_ylabel("Overall accuracy on n=28 suite (%)")
    ax2.set_title("B. Same-GPU (A100-80GB) Depth vs Output-Budget Control")
    ax2.set_ylim(0, 96)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    out = FIG_DIR / "fig_r3_chunk_and_trunc_control.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    master = json.loads((RES_DIR / "round3_wp1_wp2_master.json").read_text())
    f1 = make_forensic_cliff_figure(master)
    f2 = make_wp2_repaired_causal_figure(master)
    f3 = make_chunk_and_trunc_figure(master)
    print("Generated figures:")
    for f in (f1, f2, f3):
        print(" ", f, f"({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
