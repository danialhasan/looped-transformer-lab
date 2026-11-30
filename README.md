# Looped Transformer Lab

An open-science research laboratory investigating recurrent depth, message control, serving economics, and surgical post-training on the Thinking Machines looped Mixture-of-Experts (MoE) family:

- **Primary causal laboratory:** `thinkingmachines/TML-d24-varloop-research` (variable `1` to `5` recurrent core passes)
- **Deployment confirmation target:** `thinkingmachines/Inkling-2-Mini` (fixed `3` passes with bundled 3-layer `DSpark` multi-token prediction speculator)

All preregistered hypotheses, numeric kill switches, and staged Google Colab compute-unit (CU) caps are locked before running live GPU sweeps in [`FALSIFICATION_CONTRACTS.md`](FALSIFICATION_CONTRACTS.md).

## Verified Architecture Facts

Confirmed directly from the primary Hugging Face `config.json` files and the `vLLM` `inkling2` loop implementation:

- **Physical depth:** `24` transformer layers partitioned into prelude (`0..5`, run once), shared loop core (`6..17`, run `P` times, restarting each pass from the prelude output), and coda (`18..23`, run once). At `P = 3`, virtual depth is `48` layers.
- **Parameters:** `26.4B` total parameters (`128` routed experts, top-`8` active per token, `intermediate_size = 1152`, `hidden_size = 2304`), `3.4B` base active at `P = 1` plus `1.0B` effective active per additional core pass (`5.4B` at `P = 3`).
- **Rank-64 gate controller (not a payload bottleneck):** Each of the `12` core layers has `4` `Inkling2MessageController` modules (`attn`, `k`, `v`, `mlp`; `48` total, `28,311,552` parameters = `0.11%` of `26.4B`):
  - `z = W_down([RMS(x), RMS(m)])` in `R^64`
  - `y = (1 - tanh(W_f z)) * x + tanh(W_g z) * m` in `R^2304`
  - Full `2304`-dimensional message `m` bypasses the rank-64 projection; `1 - tanh(W_f z)` lies in `(0, 2)` and `tanh(W_g z)` lies in `(-1, +1)`, enabling signed feedback, amplification, or suppression.
- **Hybrid attention and key-value (KV) cache:** `5:1` ratio of sliding-window attention (`window = 1024`, `20` physical layers) to global full attention (`4` physical layers: `[5, 11, 17, 23]`), `24` query heads, `8` KV heads, `head_dim = 128`, short causal convolution (`kernel_size = 4`). Logical 16-bit brain floating-point (BF16) target KV memory per request at `P` passes and length `L` is:
  - `M(P, L) = 2048 * 2 * ((2 + 2P) * L + (10 + 10P) * min(L, 1024))` bytes (`1.156 GiB` at `32K`, `2.156 GiB` at `64K`, `4.156 GiB` at `128K` for `P = 3`).

## Quick Start

```bash
# 1. Run local CPU unit tests and Cold Instrument Audits (< 5 seconds)
/opt/homebrew/bin/python3.11 -m pytest tests/ -v

# 2. Run Stage 0 H100 Audit, Baselines, D-Veto, and Paired P1..P5 Pilot (<= 268 CU cap)
/opt/homebrew/bin/python3.11 -m looped_lab.colab_runner stage0 --cu-cap 268
```

## Stage 0 Live H100 Receipts

*Pending first live Google Colab H100 execution (`Stage 0 <= 268 CU`). Results will be populated directly from raw JSON receipts under `results/stage0/`.*

## Repository Layout

```text
looped-transformer-lab/
├── FALSIFICATION_CONTRACTS.md  # Preregistered kill switches, power rules, and CU budget gates
├── program.md                  # AI Science Protocol v1.0 execution workflow
├── looped_lab/
│   ├── architecture.py         # Exact Inkling-2-Mini / varloop config, KV math, controller math & audit
│   ├── economics.py            # Serving economics ($/1M tok, $/task), D-veto upper bound, clustered CIs
│   ├── benchmarks.py           # Paired executable coding, reasoning, safety guardrail, and serving corpora
│   ├── colab_runner.py         # Websocket-drop-proof detached Colab GPU orchestrator with CU tracking
│   └── stage0_remote.py        # Live H100 Stage 0 audit, chunk invariance, DSpark/D-veto, and P1..P5 pilot
├── results/                    # Raw JSON receipts, methodology.md, and append-only research_log.md
└── tests/
    └── test_looped_lab.py      # CPU unit tests, Cold Instrument Audits, and hygiene checks
```
