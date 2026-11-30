"""Serving economics, D-veto upper bound, problem-clustered CIs, and noninferiority tests."""

from __future__ import annotations

import math
import random
from typing import Sequence


def cost_per_million_output_tokens(goodput_tok_s: float, gpu_hour_usd: float) -> float:
    """Compute $/1M output tokens at declared GPU-hour price r and measured output goodput g."""
    if goodput_tok_s <= 0.0:
        return math.inf
    return (1_000_000.0 * gpu_hour_usd) / (3600.0 * goodput_tok_s)


def gpu_seconds_per_successful_task(total_gpu_seconds: float, successful_tasks: int) -> float:
    """Economic efficiency accounting for failed attempts and reasoning length."""
    if successful_tasks <= 0:
        return math.inf
    return float(total_gpu_seconds) / float(successful_tasks)


def cost_per_successful_task(total_gpu_seconds: float, gpu_hour_usd: float, successful_tasks: int) -> float:
    """Compute $/successful task including failed attempts and prefill overhead."""
    if successful_tasks <= 0:
        return math.inf
    total_cost_usd = (float(total_gpu_seconds) / 3600.0) * float(gpu_hour_usd)
    return total_cost_usd / float(successful_tasks)


def d_veto_upper_bound(
    t_draft_1pass_ms: float,
    t_verify_3pass_ms: float,
    k_draft: int,
    dspark_tok_s: float,
    t_reuse_credit_ms: float = 0.0,
    min_required_gain: float = 0.10,
) -> dict[str, float | int | str | bool]:
    """Optimistic all-drafts-accepted upper bound for 1-pass self-speculation (Direction D).

    Sets acceptance probability to 100%, removes rejection/rollback/scheduling overhead,
    credits the +1 bonus token emitted by verification, and subtracts any valid
    intermediate computation reuse (`t_reuse_credit_ms`). If even this strict upper bound
    cannot beat tuned bundled 3-layer DSpark by `min_required_gain`, Direction D is killed.
    """
    if t_draft_1pass_ms <= 0.0 or t_verify_3pass_ms <= 0.0 or k_draft < 1 or dspark_tok_s <= 0.0:
        raise ValueError("Timings, k_draft, and dspark_tok_s must be strictly positive")
    t_cycle_ms = (k_draft * t_draft_1pass_ms) + t_verify_3pass_ms - t_reuse_credit_ms
    if t_cycle_ms <= 0.0:
        raise ValueError("t_reuse_credit_ms cannot exceed drafting plus verification time")
    useful_tokens = k_draft + 1
    optimistic_tok_s = (useful_tokens * 1000.0) / t_cycle_ms
    ratio_vs_dspark = optimistic_tok_s / dspark_tok_s
    gain_vs_dspark = ratio_vs_dspark - 1.0
    verdict = "PROCEED" if gain_vs_dspark >= min_required_gain else "VETO_KILL"
    return {
        "k_draft": k_draft,
        "t_draft_1pass_ms": t_draft_1pass_ms,
        "t_verify_3pass_ms": t_verify_3pass_ms,
        "t_reuse_credit_ms": t_reuse_credit_ms,
        "t_cycle_ms": t_cycle_ms,
        "useful_tokens": useful_tokens,
        "optimistic_d_tok_s": optimistic_tok_s,
        "dspark_tok_s": dspark_tok_s,
        "ratio_vs_dspark": ratio_vs_dspark,
        "gain_vs_dspark": gain_vs_dspark,
        "min_required_gain": min_required_gain,
        "verdict": verdict,
        "killed": verdict == "VETO_KILL",
    }


def paired_discordance(a: Sequence[float], b: Sequence[float]) -> float:
    """Fraction of paired items where two binary/scored depth conditions disagree."""
    if len(a) != len(b) or not a:
        raise ValueError("Paired sequences must be non-empty and equal length")
    return sum(1 for x, y in zip(a, b) if x != y) / float(len(a))


def planning_sample_size(discordance: float, delta: float = 0.02) -> int | None:
    """Rough paired-binary planning sample size: n ~ (1.96 + 0.84)^2 * d / delta^2."""
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    if discordance <= 0.0:
        return None
    return int(math.ceil(((1.96 + 0.84) ** 2) * discordance / (delta ** 2)))


def _paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Problem-clustered paired bootstrap mean and (1 - alpha) percentile CI."""
    n = len(diffs)
    if n == 0:
        raise ValueError("diffs must be non-empty")
    mean_val = sum(diffs) / float(n)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / float(n))
    boots.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    return mean_val, boots[lo_idx], boots[hi_idx]


def paired_local_minimum_test(
    scores_p3: Sequence[float],
    scores_p4: Sequence[float],
    scores_p5: Sequence[float],
    delta: float = 0.02,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Test whether pass 4 is a genuine local minimum: BOTH (A3 - A4 > delta) AND (A5 - A4 > delta).

    Each element represents one problem's mean score (clustering stochastic repeats within problems).
    """
    n = len(scores_p3)
    if n == 0 or len(scores_p4) != n or len(scores_p5) != n:
        raise ValueError("scores_p3, scores_p4, scores_p5 must be non-empty and equal length")
    diff_34 = [a - b for a, b in zip(scores_p3, scores_p4)]
    diff_54 = [c - b for c, b in zip(scores_p5, scores_p4)]
    curv = [0.5 * (a + c) - b for a, b, c in zip(scores_p3, scores_p4, scores_p5)]

    m34, lo34, hi34 = _paired_bootstrap_ci(diff_34, n_boot=n_boot, seed=seed)
    m54, lo54, hi54 = _paired_bootstrap_ci(diff_54, n_boot=n_boot, seed=seed + 1)
    mc, loc, hic = _paired_bootstrap_ci(curv, n_boot=n_boot, seed=seed + 2)

    d34 = paired_discordance(scores_p3, scores_p4)
    d54 = paired_discordance(scores_p5, scores_p4)

    arm34_confirmed = lo34 > delta
    arm54_confirmed = lo54 > delta
    arm34_ruled_out = hi34 < delta
    arm54_ruled_out = hi54 < delta

    if arm34_confirmed and arm54_confirmed:
        verdict = "LOCAL_MINIMUM_CONFIRMED"
    elif arm34_ruled_out or arm54_ruled_out:
        verdict = "LOCAL_MINIMUM_REJECTED"
    else:
        verdict = "INCONCLUSIVE_UNDERPOWERED"

    return {
        "n_problems": n,
        "delta": delta,
        "mean_p3": sum(scores_p3) / float(n),
        "mean_p4": sum(scores_p4) / float(n),
        "mean_p5": sum(scores_p5) / float(n),
        "a3_minus_a4": {"mean": m34, "ci95": [lo34, hi34], "discordance": d34, "n_for_power": planning_sample_size(d34, delta)},
        "a5_minus_a4": {"mean": m54, "ci95": [lo54, hi54], "discordance": d54, "n_for_power": planning_sample_size(d54, delta)},
        "curvature": {"mean": mc, "ci95": [loc, hic]},
        "both_arms_confirmed": arm34_confirmed and arm54_confirmed,
        "verdict": verdict,
    }


def strict_noninferiority_test(
    cand_scores: Sequence[float],
    base_scores: Sequence[float],
    margin: float = 0.02,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Strict noninferiority check: 95% lower confidence bound on (cand - base) must exceed -margin."""
    if len(cand_scores) != len(base_scores) or not cand_scores:
        raise ValueError("cand_scores and base_scores must be non-empty and equal length")
    diffs = [c - b for c, b in zip(cand_scores, base_scores)]
    mean_diff, lo, hi = _paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "n_problems": len(diffs),
        "margin": margin,
        "mean_diff": mean_diff,
        "ci95": [lo, hi],
        "noninferior": lo > -margin,
    }
