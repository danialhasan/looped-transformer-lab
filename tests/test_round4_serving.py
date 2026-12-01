"""Fast CPU unit tests for Round 4 Option B scripts and Option C reproducer."""

from __future__ import annotations

import pathlib
import py_compile

from looped_lab.round4_tight_vram_and_sched_remote import summarize_group_blocks
from looped_lab.round4_kv_quality_and_loopkv_remote import ChunkedFullVocabCapturer, _compare_vs_baseline


def test_round4_scripts_compile_and_have_zero_em_dashes():
    root = pathlib.Path(__file__).resolve().parents[1]
    targets = [
        root / "looped_lab/round4_tight_vram_and_sched_remote.py",
        root / "looped_lab/round4_kv_quality_and_loopkv_remote.py",
        root / "upstream_drafts/repro_varloop_share_chunk8.py",
    ]
    for p in targets:
        assert p.exists(), f"Missing {p}"
        py_compile.compile(str(p), doraise=True)
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em dash in {p}"


def test_summarize_group_blocks_matches_live_wp4_geometry():
    # Live WP4 PR #69181 b8192 13-group geometry
    groups = (
        [{"is_conv": True, "manager_cls": "InklingSconvTailManager", "block_size": 16, "max_admission_blocks_per_request": 12}] * 6
        + [{"is_conv": False, "manager_cls": "SlidingWindowManager", "block_size": 64, "max_admission_blocks_per_request": 273}] * 5
        + [{"is_conv": False, "manager_cls": "FullAttentionManager", "block_size": 64, "max_admission_blocks_per_request": None}]
        + [{"is_conv": False, "manager_cls": "DFlashSlidingWindowManager", "block_size": 64, "max_admission_blocks_per_request": 54}]
    )
    res_32k = summarize_group_blocks(groups, max_model_len=32768)
    assert res_32k["conv_blocks"] == 72
    assert res_32k["swa_blocks"] == 1365
    assert res_32k["global_attn_blocks"] == 512
    assert res_32k["dspark_blocks"] == 54
    assert res_32k["total_blocks"] == 2003

    res_64k = summarize_group_blocks(groups, max_model_len=65536)
    assert res_64k["global_attn_blocks"] == 1024
    assert res_64k["total_blocks"] == 2515


def test_compare_vs_baseline_exact_deltas():
    base = {
        "items": [
            {"id": "c1", "category": "coding", "first_token_lp": -1.0, "full_answer_sum_lp": -2.0, "first_token_top1_id": 10},
            {"id": "r1", "category": "reasoning", "first_token_lp": -0.5, "full_answer_sum_lp": -0.5, "first_token_top1_id": 20},
            {"id": "s1", "category": "safety", "first_token_lp": -0.1, "full_answer_sum_lp": -0.2, "first_token_top1_id": 30},
        ]
    }
    cand = {
        "items": [
            {"id": "c1", "category": "coding", "first_token_lp": -1.2, "full_answer_sum_lp": -2.4, "first_token_top1_id": 10},
            {"id": "r1", "category": "reasoning", "first_token_lp": -0.5, "full_answer_sum_lp": -0.5, "first_token_top1_id": 21},
            {"id": "s1", "category": "safety", "first_token_lp": -0.1, "full_answer_sum_lp": -0.2, "first_token_top1_id": 30},
        ]
    }
    comp = _compare_vs_baseline(base, cand)
    assert abs(comp["signed_first_ci"]["mean"] - (-0.2 / 3.0)) < 1e-5
    assert comp["top1_match_rate"] == round(2 / 3, 4)
    assert set(comp["by_category"].keys()) == {"coding", "reasoning", "safety"}


def test_chunked_full_vocab_capturer_concatenates_chunks():
    import torch

    class DummyModel:
        def forward(self, x):
            return x * 2.0

        def compute_logits(self, hs):
            return hs + 1.0

    m = DummyModel()
    cap = ChunkedFullVocabCapturer(m)
    cap.attach()
    cap.arm(expected_len=10, pred_start=7, pred_end=10)
    # Simulate 3 chunks of sizes 4, 4, 2 summing to 10
    m.forward(torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3))
    assert cap.captured_pred_logits is None
    m.forward(torch.arange(4 * 3, 8 * 3, dtype=torch.float32).reshape(4, 3))
    assert cap.captured_pred_logits is None
    m.forward(torch.arange(8 * 3, 10 * 3, dtype=torch.float32).reshape(2, 3))
    assert cap.captured_pred_logits is not None
    assert tuple(cap.captured_pred_logits.shape) == (3, 3)
    expected = torch.arange(7 * 3, 10 * 3, dtype=torch.float32).reshape(3, 3) * 2.0 + 1.0
    assert torch.allclose(cap.captured_pred_logits, expected)
    cap.detach()
