"""Generate publication-quality Round 3 WP3 & WP4 figures directly from raw JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/Users/danialhasan/OpenResearch/looped-transformer-lab")
WP12_DIR = REPO / "results/round3_wp1_wp2"
WP3_DIR = REPO / "results/round3_wp3"
WP4_DIR = REPO / "results/round3_wp4"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.3,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafbfc",
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})


def make_wp3_allocator_and_serving_figure() -> Path:
    """Figure 4: Live 13-group scheduler admission blocks + WP4 disjoint-seed SLO goodput & KV occupancy."""
    wp4 = json.loads((WP4_DIR / "round3_wp4_master.json").read_text())
    wp3 = json.loads((WP3_DIR / "round3_wp3_master.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15, 1.0]})

    # Panel A: Stacked 32K admission blocks per request (from live WP4 introspection!)
    mem_order = [
        ("rep_mem_stock_b8192_dsp7", "Stock\nb8192"),
        ("rep_mem_tuned_b2048_dsp7", "Tuned\nb2048"),
        ("rep_mem_tuned_b512_dsp7", "Tuned\nb512"),
        ("rep_mem_pr69181_b8192_dsp7", "PR #69181\nb8192"),
        ("rep_mem_pr69181_b2048_dsp7", "PR #69181\nb2048"),
    ]
    conv_b, swa_b, full_b, dsp_b = [], [], [], []
    for k, _ in mem_order:
        gs = wp4["wp3_memory_introspection"][k]["kv_groups"]
        conv_b.append(sum(g["max_admission_blocks_per_request"] for g in gs if g["is_conv"]))
        swa_b.append(sum(g["max_admission_blocks_per_request"] for g in gs if not g["is_conv"] and g["max_admission_blocks_per_request"] is not None and "DFlash" not in g["manager_cls"]))
        full_b.append(sum(32768 // g["block_size"] for g in gs if g["max_admission_blocks_per_request"] is None))
        dsp_b.append(sum(g["max_admission_blocks_per_request"] for g in gs if "DFlash" in g["manager_cls"]))

    x = np.arange(len(mem_order))
    c_arr, s_arr, f_arr, d_arr = np.array(conv_b), np.array(swa_b), np.array(full_b), np.array(dsp_b)
    ax1.bar(x, c_arr, color="#dc2626", alpha=0.90, label="Short-conv (6 groups)")
    ax1.bar(x, s_arr, bottom=c_arr, color="#2563eb", alpha=0.88, label="SWA attn (5 groups)")
    ax1.bar(x, f_arr, bottom=c_arr + s_arr, color="#059669", alpha=0.88, label="Global attn (1 group)")
    ax1.bar(x, d_arr, bottom=c_arr + s_arr + f_arr, color="#d97706", alpha=0.88, label="DSpark k=7 (1 group)")
    totals = c_arr + s_arr + f_arr + d_arr
    conc_labels = ["3.05x", "10.52x", "25.74x", "12.33x", "25.41x"]
    for i, (tot, cl) in enumerate(zip(totals, conc_labels)):
        ax1.text(i, tot + 180, f"{int(tot):,}\n({cl})", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in mem_order])
    ax1.set_ylabel("32K admission blocks / request (live vLLM)")
    ax1.set_title("A. Conv Admission Drops 85.5x (6,156 -> 72 blks)")
    ax1.set_ylim(0, 9500)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.7)

    # Panel B: WP4 Strictly Disjoint-Seed SLO-Qualified Goodput (TTFT<=15s, TPOT<=80ms)
    wls = ["8k_c16", "16k_c16", "16k_c48", "24k_c16"]
    arms = [
        ("rep_stock_b8192_dsp7", "Stock b8192", "#94a3b8"),
        ("rep_tuned_b2048_dsp7", "Tuned b2048", "#2563eb"),
        ("rep_pr69181_b8192_dsp7", "PR #69181 b8192", "#dc2626"),
        ("rep_pr69181_b2048_dsp7", "PR #69181 b2048", "#059669"),
    ]
    xw = np.arange(len(wls))
    bw = 0.20
    for idx_a, (ak, lbl, col) in enumerate(arms):
        means = [wp4["wp3_replication"][ak]["workloads"][w]["mean_slo_goodput_tok_s"] for w in wls]
        stds = [
            float(np.std([t["slo_goodput_tok_s"] for t in wp4["wp3_replication"][ak]["workloads"][w]["trials"]], ddof=1))
            for w in wls
        ]
        ax2.bar(
            xw + (idx_a - 1.5) * bw,
            means,
            width=bw,
            yerr=stds,
            capsize=2.5,
            color=col,
            alpha=0.90,
            label=lbl,
            error_kw={"lw": 0.9, "ecolor": "#1e293b"},
        )
    ax2.set_xticks(xw)
    ax2.set_xticklabels(["8K\nc=16", "16K\nc=16", "16K\nc=48", "24K\nc=16"])
    ax2.set_ylabel("SLO-qualified goodput (tok/s, mean ± SD)")
    ax2.set_title("B. WP4 Disjoint-Seed SLO Goodput (Blackwell G4)")
    ax2.set_ylim(0, 385)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel C: Live Peak KV Cache Utilization (%) across WP4 disjoint stress workloads
    for idx_a, (ak, lbl, col) in enumerate(arms):
        peak_kvs = [
            max(t["peak_kv_cache_usage_perc"] * 100.0 for t in wp4["wp3_replication"][ak]["workloads"][w]["trials"])
            for w in wls
        ]
        ax3.plot(xw, peak_kvs, marker="o", lw=2.1, markersize=6, color=col, label=lbl)
    ax3.set_xticks(xw)
    ax3.set_xticklabels(["8K\nc=16", "16K\nc=16", "16K\nc=48", "24K\nc=16"])
    ax3.set_ylabel("Peak live KV cache occupancy (%)")
    ax3.set_title("C. Live KV Occupancy Drops 2.2x-5.1x (No OOM)")
    ax3.set_ylim(0, 80)
    ax3.grid(True)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.8)

    fig.tight_layout()
    out = FIG_DIR / "fig_r3_wp3_allocator_and_serving.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def make_wp4_cross_arch_figure() -> Path:
    """Figure 5: Cross-architecture replication (A100-SXM4-80GB vs Blackwell G4 SM120) on new48."""
    wp12 = json.loads((WP12_DIR / "round3_wp1_wp2_master.json").read_text())
    wp4 = json.loads((WP4_DIR / "round3_wp4_master.json").read_text())

    rows = [
        ("P4 late: Gate - Payload", wp12["wp2_slices"]["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_payload_abs_first"], wp4["wp2_replication"]["p4_late_paired"]["gate_minus_payload_abs_first"]),
        ("P4 late: Gate - Random", wp12["wp2_slices"]["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_random_abs_first"], wp4["wp2_replication"]["p4_late_paired"]["gate_minus_random_abs_first"]),
        ("P4 late: Gate - Donor", wp12["wp2_slices"]["wp2_new48_p4_late_core"]["paired_comparisons"]["gate_minus_donor_abs_first"], wp4["wp2_replication"]["p4_late_paired"]["gate_minus_donor_abs_first"]),
        ("P4: Gate (Late - Early)", wp12["wp2_late_vs_early_paired"]["new48_p4"]["gate_late_minus_early_first"], wp4["wp2_replication"]["late_minus_early_abs_first"]),
        ("P3 late: Gate - Payload", wp12["wp2_slices"]["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_payload_abs_first"], wp4["wp2_replication"]["p3_late_summary"]["paired_comparisons"]["gate_minus_payload_abs_first"]),
        ("P3 late: Gate - Random", wp12["wp2_slices"]["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_random_abs_first"], wp4["wp2_replication"]["p3_late_summary"]["paired_comparisons"]["gate_minus_random_abs_first"]),
        ("P3 late: Gate - Donor", wp12["wp2_slices"]["wp2_new48_p3_late_core"]["paired_comparisons"]["gate_minus_donor_abs_first"], wp4["wp2_replication"]["p3_late_summary"]["paired_comparisons"]["gate_minus_donor_abs_first"]),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    y = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color="#0f172a", lw=1.2, ls="--")
    off = 0.16
    for i, (lbl, ci_a100, ci_g4) in enumerate(rows):
        yy = y[i]
        ax.errorbar(
            ci_a100["mean"], yy + off,
            xerr=[[max(0.0, ci_a100["mean"] - ci_a100["ci_low"])], [max(0.0, ci_a100["ci_high"] - ci_a100["mean"])]],
            fmt="o", color="#2563eb", ecolor="#2563eb", capsize=3.5, lw=1.8, markersize=6,
            label="WP2: NVIDIA A100-SXM4-80GB" if i == 0 else None,
        )
        ax.errorbar(
            ci_g4["mean"], yy - off,
            xerr=[[max(0.0, ci_g4["mean"] - ci_g4["ci_low"])], [max(0.0, ci_g4["ci_high"] - ci_g4["mean"])]],
            fmt="s", color="#dc2626", ecolor="#dc2626", capsize=3.5, lw=1.8, markersize=6,
            label="WP4: NVIDIA RTX PRO 6000 Blackwell (G4)" if i == 0 else None,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Paired mean difference on new48 (n=48, first-token |Δ log P|, 95% bootstrap CI)")
    ax.set_title("Cross-Architecture Causal Replication: A100-80GB (WP2) vs Blackwell G4 (WP4)")
    ax.grid(axis="x")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    out = FIG_DIR / "fig_r3_wp4_cross_arch_replication.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    f4 = make_wp3_allocator_and_serving_figure()
    f5 = make_wp4_cross_arch_figure()
    for f in (f4, f5):
        print("Generated:", f, f"({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
