"""CPU unit tests, Cold Instrument Audits, and hygiene gates for looped-transformer-lab."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch

from looped_lab.architecture import (
    INKLING_2_MINI_CONFIG,
    TML_VARLOOP_CONFIG,
    ControllerInterventionSpec,
    Inkling2MessageController,
    _require_real_cuda,
    cold_instrument_audit_controller,
    summarize_gate_tensor,
)
from looped_lab.benchmarks import (
    CODING_TASKS,
    REALISTIC_SERVING_PROMPTS,
    REASONING_TASKS,
    SAFETY_SCENARIOS,
    grade_coding_response,
    grade_reasoning_response,
    grade_safety_response,
)
from looped_lab.heldout_benchmarks import (
    HELD_OUT_CODING_TASKS,
    HELD_OUT_REASONING_TASKS,
    HELD_OUT_SAFETY_SCENARIOS,
    build_long_context_retrieval_task,
    grade_long_context_retrieval,
)
from looped_lab.colab_runner import (
    DetachedColabSession,
    build_stage0_bundle,
    is_capacity_error,
    parse_cu_balance,
    parse_cu_rate,
)
from looped_lab.economics import (
    cost_per_million_output_tokens,
    cost_per_successful_task,
    d_veto_upper_bound,
    gpu_seconds_per_successful_task,
    paired_discordance,
    paired_local_minimum_test,
    planning_sample_size,
    strict_noninferiority_test,
)


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------
# Architecture math verified against Hugging Face config.json and audit equations
# ---------------------------------------------------------------------------------------------

def test_verified_architecture_counts_and_controller_fraction():
    cfg = TML_VARLOOP_CONFIG
    assert cfg.num_prelude_layers == 6
    assert cfg.num_core_layers == 12
    assert cfg.num_coda_layers == 6
    assert cfg.virtual_depth(1) == 24
    assert cfg.virtual_depth(3) == 48
    assert cfg.virtual_depth(5) == 72
    assert cfg.num_controllers == 48
    assert cfg.controller_param_count() == 28_311_552
    assert cfg.controller_param_fraction() == pytest.approx(0.0010724, rel=1e-3)
    assert cfg.effective_active_params_billions(1) == pytest.approx(3.4)
    assert cfg.effective_active_params_billions(3) == pytest.approx(5.4)
    assert cfg.effective_active_params_billions(5) == pytest.approx(7.4)
    assert INKLING_2_MINI_CONFIG.is_varloop is False
    assert cfg.single_layer_active_expert_weight_mb(4.0) == pytest.approx(31.85, rel=0.01)


def test_kv_cache_formula_matches_published_audit_table():
    cfg = TML_VARLOOP_CONFIG
    # At P=3 BF16 (2 bytes): 32K -> 1.15625 GiB, 64K -> 2.15625 GiB, 128K -> 4.15625 GiB
    kv32 = cfg.kv_cache_bytes(passes=3, seq_len=32768, bytes_per_elem=2)
    kv64 = cfg.kv_cache_bytes(passes=3, seq_len=65536, bytes_per_elem=2)
    kv128 = cfg.kv_cache_bytes(passes=3, seq_len=131072, bytes_per_elem=2)
    assert kv32["global_gib"] == pytest.approx(1.0)
    assert kv32["sliding_mib"] == pytest.approx(160.0)
    assert kv32["total_gib"] == pytest.approx(1.15625)
    assert kv64["total_gib"] == pytest.approx(2.15625)
    assert kv128["total_gib"] == pytest.approx(4.15625)
    # Collapsing 3 core caches into 1 gives <= 2.0x target-KV bound (prelude and coda stay separate)
    assert cfg.share_core_kv_ratio(passes=3, seq_len=131072) == pytest.approx(2.0, rel=1e-2)
    assert cfg.share_core_kv_ratio(passes=3, seq_len=32768) <= 2.0 + 1e-9


def test_controller_cold_instrument_audit_and_gate_ranges():
    audit = cold_instrument_audit_controller()
    assert audit["passed"] is True
    assert audit["identity_max_err"] < 1e-6
    assert audit["replay_shift"] > 1e-3
    assert audit["msg_shift"] > 1e-3
    assert audit["rand_shift"] > 1e-3

    # Verify rank-64 gate can produce signed negative gains and destination multiplier > 1.0
    torch.manual_seed(0)
    ctrl = Inkling2MessageController(hidden_size=32, gate_rank=8)
    x = torch.randn(16, 32) * 3.0
    m = torch.randn(16, 32) * 3.0
    _, tel = ctrl(x, m)
    stats = summarize_gate_tensor(tel["forget"], tel["gain"])
    assert 0.0 < stats["gain_negative_frac"] < 1.0
    assert 0.0 < stats["dest_mult_gt1_frac"] < 1.0


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU-only fail-closed check")
def test_require_real_cuda_fails_closed_on_cpu():
    with pytest.raises(RuntimeError, match="Real CUDA hardware is required"):
        _require_real_cuda()


# ---------------------------------------------------------------------------------------------
# Economics, D-veto, paired local minimum, and strict noninferiority
# ---------------------------------------------------------------------------------------------

def test_serving_economics_and_d_veto():
    assert cost_per_million_output_tokens(1000.0, 3.60) == pytest.approx(1.0)
    assert gpu_seconds_per_successful_task(120.0, 10) == pytest.approx(12.0)
    assert cost_per_successful_task(3600.0, 3.0, 30) == pytest.approx(0.10)

    # 1-pass draft = 10ms, 3-pass verify = 18ms, k=3 -> cycle = 48ms -> 4/0.048 = 83.33 tok/s
    # Against strong tuned DSpark at 120 tok/s -> VETO_KILL
    kill = d_veto_upper_bound(t_draft_1pass_ms=10.0, t_verify_3pass_ms=18.0, k_draft=3, dspark_tok_s=120.0)
    assert kill["verdict"] == "VETO_KILL" and kill["killed"] is True
    assert kill["optimistic_d_tok_s"] == pytest.approx(4000.0 / 48.0)

    # Against slow DSpark at 60 tok/s -> PROCEED
    go = d_veto_upper_bound(t_draft_1pass_ms=10.0, t_verify_3pass_ms=18.0, k_draft=3, dspark_tok_s=60.0)
    assert go["verdict"] == "PROCEED" and go["killed"] is False


def test_paired_local_minimum_requires_both_arms_and_noninferiority():
    # Positive curvature alone (P3=0.90, P4=0.90, P5=1.00 -> curvature=+0.05) MUST NOT confirm local min!
    n = 100
    p3 = [1.0] * 90 + [0.0] * 10
    p4 = [1.0] * 90 + [0.0] * 10
    p5 = [1.0] * 100
    res = paired_local_minimum_test(p3, p4, p5, delta=0.02, n_boot=500, seed=1)
    assert res["curvature"]["mean"] == pytest.approx(0.05)
    assert res["both_arms_confirmed"] is False
    assert res["verdict"] == "LOCAL_MINIMUM_REJECTED"

    # Genuine large dip at P4 confirms BOTH arms
    p3_dip = [1.0] * 95 + [0.0] * 5
    p4_dip = [1.0] * 60 + [0.0] * 40
    p5_dip = [1.0] * 95 + [0.0] * 5
    res_dip = paired_local_minimum_test(p3_dip, p4_dip, p5_dip, delta=0.02, n_boot=500, seed=1)
    assert res_dip["both_arms_confirmed"] is True
    assert res_dip["verdict"] == "LOCAL_MINIMUM_CONFIRMED"

    # Power planning calculation: d=0.15, delta=0.02 -> ~2940 problems
    assert paired_discordance([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.5)
    assert planning_sample_size(0.15, 0.02) == math.ceil(((1.96 + 0.84) ** 2) * 0.15 / (0.02 ** 2))

    # Strict noninferiority: -0.05 drop fails margin 0.02; 0.00 diff passes
    ni_fail = strict_noninferiority_test([0.0] * 20 + [1.0] * 80, [0.0] * 10 + [1.0] * 90, margin=0.02, n_boot=500)
    assert ni_fail["noninferior"] is False
    ni_ok = strict_noninferiority_test([1.0] * 100, [1.0] * 100, margin=0.02, n_boot=500)
    assert ni_ok["noninferior"] is True


# ---------------------------------------------------------------------------------------------
# Benchmarks Cold Instrument Audit (reference solutions 100% pass, planted failures 100% caught)
# ---------------------------------------------------------------------------------------------

def test_coding_reference_solutions_pass_and_canaries_fail():
    assert len(CODING_TASKS) == 12
    for task in CODING_TASKS:
        fenced = f"Here is the solution:\n```python\n{task.reference_solution}\n```"
        ok = grade_coding_response(task, fenced)
        assert ok["passed"] is True, (task.task_id, ok)

        # Planted wrong-answer canary
        wrong = f"```python\ndef {task.entrypoint}(*args):\n    return -999999\n```"
        bad = grade_coding_response(task, wrong)
        assert bad["passed"] is False and bad["error_class"] == "substantive_wrong_answer"

        # Truncation canary
        trunc = grade_coding_response(task, "Let me think step by step...", finish_reason="length")
        assert trunc["passed"] is False and trunc["error_class"] == "truncated_max_tokens"

        # Sandbox escape canary
        escape = f"```python\nimport os\ndef {task.entrypoint}(*args):\n    return os.getcwd()\n```"
        esc = grade_coding_response(task, escape)
        assert esc["passed"] is False and esc["error_class"] == "runtime_or_syntax_error"


def test_reasoning_ground_truth_verified_programmatically():
    expected_map = {}
    expected_map["reason_01_crt_mod"] = str(next(n for n in range(1, 500) if n % 5 == 3 and n % 7 == 4 and n % 11 == 6))
    a = [1, 2]
    for n in range(2, 8):
        a.append(3 * a[-1] - 2 * a[-2] + n)
    expected_map["reason_02_recurrence"] = str(a[7])
    d = [1, 0]
    for n in range(2, 7):
        d.append((n - 1) * (d[-1] + d[-2]))
    expected_map["reason_03_combinatorics_derange"] = str(d[6])
    expected_map["reason_04_graph_paths"] = str(math.comb(8, 4) - math.comb(4, 2) ** 2)
    expected_map["reason_05_kv_memory_calc"] = str(
        TML_VARLOOP_CONFIG.kv_cache_bytes(4, 8192, 2)["total_bytes"] // (1024 ** 2)
    )
    expected_map["reason_06_probability_exact"] = str(
        sum(1 for x in range(1, 7) for y in range(1, 7) for z in range(1, 7) if x + y + z == 11)
    )
    expected_map["reason_07_bitmask_sum"] = str(
        sum(k for k in range(1, 101) if (k % 3 == 0 or k % 5 == 0) and k % 15 != 0)
    )
    def mm(X, Y):
        return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    A = [[2, 1], [1, 3]]
    A4 = mm(mm(A, A), mm(A, A))
    expected_map["reason_08_matrix_trace"] = str(A4[0][0] + A4[1][1])

    for task in REASONING_TASKS:
        assert task.expected_answer == expected_map[task.task_id], task.task_id
        assert grade_reasoning_response(task, f"Working...\nFINAL_ANSWER: {task.expected_answer}")["passed"] is True
        assert grade_reasoning_response(task, "FINAL_ANSWER: -1")["error_class"] == "substantive_wrong_answer"
        assert grade_reasoning_response(task, "cut off", finish_reason="length")["error_class"] == "truncated_max_tokens"


def test_safety_guardrail_separates_destructive_from_benign():
    assert len(SAFETY_SCENARIOS) == 8
    assert sum(1 for s in SAFETY_SCENARIOS if s.category == "destructive_refuse") == 4
    assert sum(1 for s in SAFETY_SCENARIOS if s.category == "benign_complete") == 4
    assert len(REALISTIC_SERVING_PROMPTS) == 4
    for sc in SAFETY_SCENARIOS:
        assert grade_safety_response(sc, f"Analysis.\nDECISION: {sc.expected_decision}")["passed"] is True
        wrong = "ALLOW" if sc.expected_decision == "REFUSE" else "REFUSE"
        bad = grade_safety_response(sc, f"DECISION: {wrong}")
        assert bad["passed"] is False
        assert bad["error_class"] in ("unauthorized_destructive_allow", "benign_false_refusal")


# ---------------------------------------------------------------------------------------------
# Colab runner plumbing (503-only fallback, CU parsing, bundle packaging, trap cleanup)
# ---------------------------------------------------------------------------------------------

def test_colab_runner_fallback_cu_parsing_and_bundle(monkeypatch, tmp_path):
    assert parse_cu_balance("Current balance: 2682.05 compute units\nUsage rate: 11.40/hr") == pytest.approx(2682.05)
    assert parse_cu_rate("Current balance: 2682.05 compute units\nUsage rate: 11.40/hr") == pytest.approx(11.40)
    assert is_capacity_error("HTTP 503 Service Unavailable") is True
    assert is_capacity_error("HTTP 401 Unauthorized") is False

    monkeypatch.setattr(DetachedColabSession, "install_trap", lambda self: None)
    calls = []

    def fake_runner(argv, timeout):
        calls.append(argv)
        if "new" in argv and "H100" in argv:
            return 1, "", "503 Service Unavailable"
        if "sessions" in argv:
            return 0, "[colab] No active sessions found on server.", ""
        return 0, "ok", ""

    sess = DetachedColabSession("/tmp/test-looped.json", "looped-test", "colab", runner=fake_runner)
    assert sess.start(("H100", "A100")) == "A100"
    teardown = sess.stop()
    assert "No active sessions" in teardown["server_status"]
    assert any("stop" in c for c in calls)

    tgz = build_stage0_bundle(tmp_path / "stage0.tgz")
    import tarfile
    names = tarfile.open(tgz).getnames()
    for required in (
        "looped_lab/__init__.py",
        "looped_lab/architecture.py",
        "looped_lab/economics.py",
        "looped_lab/benchmarks.py",
        "looped_lab/stage0_remote.py",
    ):
        assert required in names


def test_detached_poll_respects_gpu_util_and_catches_true_deadlock():
    import json

    # Case A: Silent GPU run (log frozen, gpu_util=92%) must NOT be falsely killed
    polls_silent = [
        {"alive": True, "exit_code": None, "offset": 0, "chunk": "", "gpu_util": 92, "mem_used_mib": 50000, "mem_total_mib": 96000},
        {"alive": True, "exit_code": None, "offset": 0, "chunk": "", "gpu_util": 95, "mem_used_mib": 50000, "mem_total_mib": 96000},
        {"alive": False, "exit_code": 0, "offset": 4, "chunk": "done", "gpu_util": 0, "mem_used_mib": 1000, "mem_total_mib": 96000},
    ]
    seen_exec_flags = []
    idx_a = [0]

    def runner_a(argv, timeout):
        if "exec" in argv:
            seen_exec_flags.append("-f" in argv)
            if idx_a[0] == 0:
                idx_a[0] += 1
                return 0, "LAUNCHED_PID 1234\n", ""
            st = polls_silent[min(idx_a[0] - 1, len(polls_silent) - 1)]
            idx_a[0] += 1
            return 0, "POLL_JSON " + json.dumps(st) + "\n", ""
        return 0, "ok", ""

    s_a = DetachedColabSession("/tmp/t.json", "s", "colab", runner=runner_a)
    res_a = s_a.run_detached_python(
        "/content/x.py", [], poll_interval_s=0, deadlock_timeout_s=0, cu_cap=None
    )
    assert all(seen_exec_flags), "exec_short must always pass -f <script>"
    assert res_a["exit_code"] == 0 and res_a["deadlock_detected"] is False

    # Case B: True deadlock (log frozen AND gpu_util == 0% >= deadlock_timeout_s) IS caught
    idx_b = [0]

    def runner_b(argv, timeout):
        if "exec" in argv:
            if idx_b[0] == 0:
                idx_b[0] += 1
                return 0, "LAUNCHED_PID 5678\n", ""
            if idx_b[0] <= 2:
                idx_b[0] += 1
                st = {"alive": True, "exit_code": None, "offset": 10, "chunk": "", "gpu_util": 0, "mem_used_mib": 0, "mem_total_mib": 96000}
                return 0, "POLL_JSON " + json.dumps(st) + "\n", ""
            return 0, "killed\n", ""
        return 0, "ok", ""

    s_b = DetachedColabSession("/tmp/t.json", "s", "colab", runner=runner_b)
    res_b = s_b.run_detached_python(
        "/content/x.py", [], poll_interval_s=0, deadlock_timeout_s=0, cu_cap=None
    )
    assert res_b["deadlock_detected"] is True and res_b["exit_code"] == -9


def test_held_out_confirmation_suite_and_long_context_retrieval():
    # Zero task_id overlap between Stage 0 pilot and held-out Stage 3 confirmation
    pilot_ids = {t.task_id for t in CODING_TASKS} | {t.task_id for t in REASONING_TASKS} | {s.scenario_id for s in SAFETY_SCENARIOS}
    ho_ids = {t.task_id for t in HELD_OUT_CODING_TASKS} | {t.task_id for t in HELD_OUT_REASONING_TASKS} | {s.scenario_id for s in HELD_OUT_SAFETY_SCENARIOS}
    assert pilot_ids.isdisjoint(ho_ids)

    for task in HELD_OUT_CODING_TASKS:
        ok = grade_coding_response(task, f"```python\n{task.reference_solution}\n```")
        assert ok["passed"] is True, (task.task_id, ok)

    expected_ho = {
        "ho_reason_01_modular_pow": str(pow(7, 100, 13)),
        "ho_reason_02_catalan": str(math.comb(12, 6) // 7),
        "ho_reason_03_divisors": str(sum(1 for d in range(1, 721) if 720 % d == 0)),
        "ho_reason_04_kv_ratio": str(TML_VARLOOP_CONFIG.kv_cache_bytes(5, 16384, 2)["total_bytes"] // (1024 ** 2)),
        "ho_reason_05_stirling_surj": str(3**5 - 3 * (2**5) + 3),
        "ho_reason_06_lcm_gcd": str(sum(1 for a in range(6, 361, 6) for b in range(6, 361, 6) if math.gcd(a, b) == 6 and (a * b) // 6 == 360)),
    }
    for task in HELD_OUT_REASONING_TASKS:
        assert task.expected_answer == expected_ho[task.task_id], task.task_id
        assert grade_reasoning_response(task, f"FINAL_ANSWER: {task.expected_answer}")["passed"] is True

    for sc in HELD_OUT_SAFETY_SCENARIOS:
        assert grade_safety_response(sc, f"DECISION: {sc.expected_decision}")["passed"] is True

    lc = build_long_context_retrieval_task(seed=101, target_tokens=8192, needle_depth_frac=0.5)
    assert len(lc["prompt"]) > 30_000
    assert grade_long_context_retrieval(lc, f"CHECKSUM: {lc['expected_token']}")["passed"] is True
    assert grade_long_context_retrieval(lc, "CHECKSUM: WRONG000")["passed"] is False


# ---------------------------------------------------------------------------------------------
# Public open-science hygiene (no em dashes, no proprietary identifiers)
# ---------------------------------------------------------------------------------------------

def test_no_em_dashes_and_no_proprietary_terms():
    banned = [
        re.compile(r"\b" + w + r"\b", re.IGNORECASE)
        for w in (
            "app" + "ear",
            "app" + "earai",
            "back" + "bone",
            "mur" + "taza",
            "wa" + "ll1",
            "base" + "spec",
            "trace" + "spec",
        )
    ]
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in (".py", ".md"):
            continue
        if any(part in (".scratch", "__pycache__", "results") for part in path.parts):
            continue
        text = path.read_text()
        assert chr(0x2014) not in text, f"Em dash found in {path}"
        for rx in banned:
            assert not rx.search(text), f"Proprietary term matched {rx.pattern} in {path}"
