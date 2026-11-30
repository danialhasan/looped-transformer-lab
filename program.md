# Looped Transformer Lab Research Program

This laboratory applies the **AI Science Protocol (v1.0)** to the Thinking Machines looped Mixture-of-Experts (MoE) architecture family (`thinkingmachines/TML-d24-varloop-research` and `thinkingmachines/Inkling-2-Mini`) across three linked research pillars:

1. **Mechanistic Interpretability:** Causally decompose recurrent pass behavior into full-dimensional message content `m`, the `0.11%` rank-64 `Inkling2MessageController` (`gain`/`forget`) gates, and coda readout.
2. **Inference Engineering:** Measure live vs. allocated vs. reserved recurrent state, audit `loop_share_cache` chunk semantics, execute the optimistic `D` self-speculation veto test against tuned `DSpark`, and test whether causally guided preservation of pass-specific global key-value state improves real serving economics (`$/1M output tokens`, sustainable concurrent sessions, and `$/successful task`).
3. **Post-Training:** Test surgical `0.11%` controller-only reinforcement learning and supervised fine-tuning (`28.3M` parameters) against matched-budget readout adaptation and compression-aware adaptation.

## Operating Discipline

- **Live Silicon First:** Local Apple Silicon (`16 GB` RAM) runs unit tests, data preparation, economics analysis, and Cold Instrument Audits of reference math. Every model-weight, latency, memory, and accuracy claim runs on real Google Colab `H100` (with explicit `A100` fallback only on HTTP `503`) guarded by `_require_real_cuda()`.
- **Colab Compute Hygiene:** Every remote job uses an isolated config (`/tmp/colab-looped-*.json`), detached `nohup` execution with resilient heartbeat polling (immune to Jupyter websocket drops), an `EXIT`/`INT`/`TERM` teardown trap, before/after `colab usage` CU accounting, and a mandatory post-run verification that `colab sessions` returns zero active server assignments.
- **3-Layer Epistemic Memory:**
  - Layer 1 (Immutable Contract): `FALSIFICATION_CONTRACTS.md`
  - Layer 2 (Living Methodology): `results/methodology.md` (updated with empirical pitfalls and verified invariants)
  - Layer 3 (Append-Only Research Log): `results/research_log.md` (verbatim JSON machine readouts strictly separated from prose interpretation, plus dead-hypothesis entries)
- **Three-Layer Close-Out Target:** Every major track closes with (1) receipt-verified paper/report (`verify_numbers.py`), (2) executable benchmark and charts, and (3) a procedural reward-safe reinforcement learning / verification harness.
