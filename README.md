# Looped Transformer Lab

![Live 13-group short-convolution admission breakdown and Blackwell G4 SLO goodput](figures/fig_r3_wp3_allocator_and_serving.png)

An open-science empirical laboratory evaluating recurrent depth, causal message control, fixed-prefix chunk invariance, and short-convolution serving allocation on Thinking Machines Lab's open-weight looped Mixture-of-Experts (MoE) checkpoints (`thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`) across live NVIDIA A100-SXM4-80GB and NVIDIA RTX PRO 6000 Blackwell Server Edition (`Colab G4`, `96 GB`, `SM 12.0`) silicon.

All Round 3 work packages (`WP0` through `WP4`, `28.05` Colab Compute Units spent out of `300.0` authorized; `0` active virtual machines) enforce Three-Level Verification: Level 1 numerical provenance, Level 2 pre-experiment measurement-instrument validation, and Level 3 claim-sufficiency ledgers.

## Quick Start (1-Command Verification)

```bash
# Run local CPU unit tests, architecture checks, and Round 3 instrument/statistic guards (< 2s)
python3 -m pytest tests/ -v
```

To reproduce the Round 3 live GPU work packages on Google Colab (`G4` Blackwell `SM 12.0` / `A100-80GB`):

```bash
python3 looped_lab/colab_runner.py run-stage --stage round3_wp1_wp2 --script round3_wp1_wp2_remote.py --gpus G4,H100,A100 --cu-cap 45
python3 looped_lab/colab_runner.py run-stage --stage round3_wp3 --script round3_wp3_allocator_remote.py --gpus G4 --cu-cap 60
python3 looped_lab/colab_runner.py run-stage --stage round3_wp4 --script round3_wp4_replicate_remote.py --gpus G4 --cu-cap 45
```

## Round 3 Headline Findings (Receipt-Verified Across Two GPU Architectures)

1. **Upstream vLLM Pull Request `#69181` cuts short-conv admission `85.5x` bit-exactly on Blackwell `G4` (`SM 12.0`, `TP = 1`, `DSpark k = 7`):**
   - **Bit-exact parity & cancellation:** `6/6` parity cases (chunked prefill, shared prefix junction, exact resend; DSpark off and on) matched stock vLLM with identical greedy tokens and `0.0` max tail prompt log-probability difference. Mid-stream cancellation left `0.0%` residual KV occupancy.
   - **Live 13-group scheduler introspection:** Although logical 3-slot short-conv state across `48` layer visits requires only `1.828125 MiB` (`D_raw = 832 -> 1,024`), stock `SlidingWindowManager` at `max_num_batched_tokens = 8192` reserves **`6,156` conv admission blocks per 32K request** (`76.1%` of `8,087` total blocks). Tuning `max_num_batched_tokens` to `2048` / `512` cuts conv blocks to `1,548` / `396` (with prefill throughput penalties at `512`), whereas PR `#69181` (`InklingSconvTailManager` plus `ops/sconv.py` null-block guard) cuts conv admission **`85.5x` to `72` blocks (`3.6%`)**, lifting 32K KV capacity **`4.04x`** at `b8192` (`100,099 -> 404,144` tokens, `3.05x -> 12.33x`) and **`8.32x`** at `b2048` (`832,677` tokens, `25.41x`).
   - **Live `vllm serve` SLO goodput (`TTFT <= 15s`, `TPOT <= 80ms`, 3 repeats):** PR `#69181 b8192` lifted SLO goodput **`+28.06%`** over best tuned stock at WP3 `16k_c16` (`165.31` vs `129.09 tok/s`) and **`+48.8%`** over tuned `b2048` (`+37.3%` over stock `b8192`) on strictly disjoint WP4 `8k_c16` (`319.97` vs `215.03` / `233.03 tok/s`). Under high concurrency (`16k_c48`, `24k_c16`), PR `#69181 b2048` led all arms (`56.58` and `71.51 tok/s`) with peak live KV occupancy at `11.5%-13.0%` (`0` preemptions), showing that 96 GB Blackwell `G4` is prefill-vs-decode scheduling bound rather than KV-capacity bound once PR `#69181` is applied.

2. **Forensic Retraction & Cross-Architecture Falsification of Paper v2.0 Gate Dominance (`WP1`, `WP2`, `WP4`):**
   - ![Forensic proof of the top-20 cliff and WP1 rank continuity gate](figures/fig_r3_forensic_cliff.png)
   - **Why Paper v2.0's `3.87x` / `0.704`-nat headline collapsed:** Re-scoring the exact `16` prompts from Paper v2.0 with exact `200,058`-vocabulary `log_softmax` (`0.0` error across ranks `1` to `5,000`, `0.0` full-vocab identity logit error) proved that **`97.14%`** of the simulated v2.0 Pass-4 late-core gate effect (`0.6821` nats) came from one prompt (`reason_04_graph_paths`) crossing the legacy top-20 `-15.0` floor cliff (baseline rank `25`, true gate shift `+0.3013` nats vs clamped `+10.6014` nats; payload moved `+0.2556` nats to rank `22` and registered `0.0000`). WP1 also measured `0.0078125` maximum weight drift under legacy in-place BF16 `+s,-2s,+s` restoration versus `0.0` under exact tensor snapshots.
   - **Cross-architecture falsification (`A100-80GB` + `Blackwell G4`):** On both `orig16` (`0.0564` gate vs `0.0804` payload) and a strictly disjoint `48`-prompt bank `new48` (`16` coding, `16` reasoning, `16` safety), Pass-4 late-core gate replay shifted target log-probability *less* than payload replacement (`0.0522` vs `0.1070`, paired difference `-0.0548 [-0.1045, -0.0100]`) and norm-matched random noise (`0.0700`, diff `-0.0178 [-0.0363, -0.0015]`). Independent Blackwell `G4` replication confirmed null/negative gate-minus-payload and late-minus-early effects at both Pass 4 (`0.0772` vs `0.0903` payload and `0.0943` random) and Pass 3 (`0.1180` vs `0.1107` payload, `0.1207` donor, `0.1037` random). Paper v2.0's Study 1B controller-only post-training claim remains permanently `INVALID` and retracted.

3. **Surviving Controlled Inference Findings (`WP1` & `WP2`):**
   - **Fixed-prefix teacher-forced chunk divergence:** Removing rollout compounding confirms fresh prefill (`share=0`) varies by `0.4271` nats max (`96.3%` top-1) between chunk `8` and `4096`, whereas prefix-cache reuse (`share=1`) blows up `13.0x` to **`5.5316` nats max** (`87.8%` top-1).
   - **Same-GPU (`A100-80GB`, `n = 28`) depth x budget control:** Accuracy rises monotonically from `P1` (`50.0%` at both `1536` and `3072` tokens) to `P3` (`67.9%` / `75.0%`) to `P4` (`78.6%` / `78.6%`), confirming `P1 -> P4` gains are not solely truncation or GPU-mismatch artifacts (`P5` hit the 900s subprocess timeout and is reported as incomplete).

## Round 3 Artifacts & Papers

- **Receipts:** `results/round3_wp1_wp2/round3_wp1_wp2_master.json`, `results/round3_wp3/round3_wp3_master.json`, `results/round3_wp4/round3_wp4_master.json`, and `results/round3_compute_ledger.json`.
- **Audited Papers (`danialhasan/papers`):**
  - `ai-science-protocol-v2.1/` (full corrected `v2.1` + 15-item `CORRECTIONS.md` + Level 1/2/3 `verify_numbers.py`)
  - `ai-research-engineering/` (Paper A: Three-Level Verification & Roofline Benchmarking)
  - `looped-transformer-science/` (Paper B: Looped-Transformer Empirical Science + `ROUND4_PROPOSAL.md`)

## License

MIT License. See [LICENSE](LICENSE).
