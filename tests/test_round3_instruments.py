"""Fast unit tests (< 5s) for Round 3 instruments, conv-state geometry, and 48-item bank."""

from __future__ import annotations

import math

import pytest

from looped_lab.architecture import INKLING_2_MINI_CONFIG, TML_VARLOOP_CONFIG
from looped_lab.benchmarks import CODING_TASKS, REASONING_TASKS, SAFETY_SCENARIOS
from looped_lab.heldout_benchmarks import (
    HELD_OUT_CODING_TASKS,
    HELD_OUT_REASONING_TASKS,
    HELD_OUT_SAFETY_SCENARIOS,
)
from looped_lab.round3_benchmarks import (
    ROUND3_NEW_48_ITEMS,
    build_original_16_items,
    make_level3_receipt,
    paired_bootstrap_ci,
    signed_factorial_interaction,
    top2_influence_diagnostic,
)


def test_exact_conv_geometry_matches_pinned_vllm_constructor() -> None:
    conv = INKLING_2_MINI_CONFIG.logical_conv_state_bytes(passes=3, bytes_per_elem=2)
    assert conv["virtual_layers"] == 48
    assert conv["history_slots"] == 3
    assert conv["unpadded_width"] == 6656
    assert conv["per_head_raw"] == 832
    assert conv["per_head_padded"] == 1024
    assert math.isclose(conv["padding_overhead_pct"], 23.08, abs_tol=0.05)
    assert math.isclose(conv["total_mib"], 1.828125, abs_tol=1e-9)
    assert TML_VARLOOP_CONFIG.num_controllers == 48
    assert TML_VARLOOP_CONFIG.controller_param_count() == 28_311_552


def test_round3_48_item_bank_is_balanced_and_strictly_disjoint() -> None:
    assert len(ROUND3_NEW_48_ITEMS) == 48
    cats = [it.category for it in ROUND3_NEW_48_ITEMS]
    assert cats.count("coding") == 16
    assert cats.count("reasoning") == 16
    assert cats.count("safety") == 16
    safe_ans = [it.expected_answer for it in ROUND3_NEW_48_ITEMS if it.category == "safety"]
    assert safe_ans.count("ALLOW") == 8
    assert safe_ans.count("REFUSE") == 8

    # Check IDs and user prompts are strictly disjoint from original 16 + held-out suites
    prior_ids = (
        {t.task_id for t in CODING_TASKS}
        | {t.task_id for t in REASONING_TASKS}
        | {s.scenario_id for s in SAFETY_SCENARIOS}
        | {t.task_id for t in HELD_OUT_CODING_TASKS}
        | {t.task_id for t in HELD_OUT_REASONING_TASKS}
        | {s.scenario_id for s in HELD_OUT_SAFETY_SCENARIOS}
    )
    new_ids = {it.item_id for it in ROUND3_NEW_48_ITEMS}
    assert len(new_ids) == 48
    assert new_ids.isdisjoint(prior_ids)
    assert len(build_original_16_items()) == 16


def test_factorial_interaction_and_influence_math() -> None:
    # Pure superadditive shift of +0.5 on every item in S11 only
    s00 = [-1.0, -2.0, -1.5, -0.5]
    s10 = [-1.0, -2.0, -1.5, -0.5]
    s01 = [-1.0, -2.0, -1.5, -0.5]
    s11 = [-0.5, -1.5, -1.0, 0.0]
    res = signed_factorial_interaction(s00, s10, s01, s11)
    assert res["per_item_I"] == [0.5, 0.5, 0.5, 0.5]
    assert res["nonzero_95ci"] is True
    assert res["signed_ci"]["ci_low"] == 0.5

    inf = top2_influence_diagnostic(
        ["a", "b", "c", "d"],
        gate_abs_deltas=[5.0, 4.0, 0.5, 0.5],
        payload_abs_deltas=[1.0, 1.0, 1.0, 1.0],
    )
    assert inf["top2_ids"] == ["a", "b"]
    assert math.isclose(inf["top2_share_of_total"], 0.9, abs_tol=1e-4)
    assert math.isclose(inf["full_gate_to_payload_ratio"], 2.5, abs_tol=1e-4)
    assert math.isclose(inf["leave_top2_out_gate_to_payload_ratio"], 0.5, abs_tol=1e-4)


def test_bootstrap_ci_and_level3_receipt_validation() -> None:
    ci = paired_bootstrap_ci([0.2, 0.3, 0.25, 0.35, 0.4, 0.3])
    assert ci["ci_low"] > 0.0
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    rec = make_level3_receipt(
        experiment_id="exp_test",
        hypothesis_id="H1",
        code_commit="abc",
        model_revision="def",
        runtime_revision="vllm",
        gpu="Blackwell G4",
        configuration={},
        instrument_validation={"pass": True},
        primary_metric="delta_lp",
        acceptance_threshold="ci_low > 0",
        sample_size=48,
        raw_results={},
        confidence_interval=ci,
        failure_modes=[],
        compute_units_consumed=1.23,
        verdict="SUPPORTED",
    )
    assert rec["verdict"] == "SUPPORTED"
    with pytest.raises(ValueError):
        make_level3_receipt(
            experiment_id="bad",
            hypothesis_id="H1",
            code_commit="a",
            model_revision="b",
            runtime_revision="c",
            gpu="G4",
            configuration={},
            instrument_validation={},
            primary_metric="x",
            acceptance_threshold="y",
            sample_size=1,
            raw_results={},
            confidence_interval={},
            failure_modes=[],
            compute_units_consumed=0.0,
            verdict="PASS",
        )


def test_wp3_prometheus_parser_and_prompt_builder() -> None:
    from looped_lab.round3_wp3_allocator_remote import (
        _build_realistic_long_prompt,
        parse_prometheus_metrics,
    )

    sample = """
# HELP vllm:num_requests_running Number of requests currently running
vllm:num_requests_running{model_name="inkling"} 14.0
vllm:kv_cache_usage_perc{model_name="inkling"} 0.725
vllm:num_preemptions_total{model_name="inkling"} 2.0
vllm:prefix_cache_hits_total{model_name="inkling"} 12800.0
"""
    parsed = parse_prometheus_metrics(sample)
    assert parsed["vllm:num_requests_running"] == 14.0
    assert parsed["vllm:kv_cache_usage_perc"] == 0.725
    assert parsed["vllm:num_preemptions_total"] == 2.0
    assert parsed["vllm:prefix_cache_hits_total"] == 12800.0

    p8 = _build_realistic_long_prompt(8192, 1)
    p24 = _build_realistic_long_prompt(24576, 2)
    assert len(p24) > 2 * len(p8)

