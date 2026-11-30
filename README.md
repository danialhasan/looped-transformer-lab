# Looped Transformer Lab

![Bit-exact causal gate-vs-payload decomposition across recurrent passes](results/figures/stage4_exact_causal.png)

An open-science empirical laboratory evaluating recurrent depth, low-rank message control, hybrid serving economics, and surgical post-training on Thinking Machines Lab's open-weight looped Mixture-of-Experts (MoE) checkpoints (`thinkingmachines/TML-d24-varloop-research` and `thinkingmachines/Inkling-2-Mini`) across three live NVIDIA GPU architectures: **NVIDIA A100-SXM4-80GB**, **NVIDIA RTX PRO 6000 Blackwell Server Edition (Colab G4, 96 GB)**, and **NVIDIA A100-SXM4-40GB** (`vLLM 0.34.1`, total campaign spend `17.78` Google Colab compute units (CU) across Stages 0 to 4).

All hypotheses, falsification criteria, and staged compute budgets were locked before live execution in [`FALSIFICATION_CONTRACTS.md`](FALSIFICATION_CONTRACTS.md).

## Headline Findings (Receipt-Verified on Live Silicon)

1. **The 0.11% rank-64 message controller is a late-core causal switch (`6/6` cold audits passed at `0.000000` identity error):** Replaying only pass-3 gates into pass 4 shifts target log-probability by `0.4927` (`3.19x` above the 5-seed norm-matched random null ceiling of `0.1546`, and `1.055x` the shift from replacing the entire `2,304`-dimensional payload `0.4669`). The effect is superadditive across joint `(forget, gain)` (`0.4927` vs. `0.0917` gain-only and `0.0839` forget-only) and concentrates in **late core layers 12 to 17** (`0.4688`, `3.87x` gate-to-payload) and **attention streams (`attn/k/v`, `0.4181`)**, while early core layers (`6` to `11`, `0.0441`) and Multi-Layer Perceptron (MLP) streams (`0.1095`) stay below random null ceilings.
2. **Matched-capacity `0.11%` (`28,311,552` pure 16-bit brain floating-point (BF16) parameters) controller-only post-training generalizes cleanly across 3 seeds:** After blind auditing removed a quantization-scale confound (`w13_weight_amax`) from the coda baseline, 20 steps of forward-only zeroth-order optimization (MeZO / antithetic evolution strategies) on the 48 loop controllers gained `+1.544` mean train log-probability and `+0.256` mean strictly held-out log-probability (`3/3` seeds positive), outperforming matched pure-BF16 coda readout weights (`+0.344` train, `-0.146` held-out, `2/3` seeds negative).
3. **Stage 0's odd-even pass sawtooth was a truncation confound:** At `max_tokens = 1536`, `TML-d24-varloop` exhibited an apparent sawtooth (`60.7% -> 50.0% -> 67.9% -> 57.1% -> 64.3%`). Raising `max_tokens` to `3072` on Blackwell G4 eliminated the sawtooth: overall accuracy rose monotonically (`60.7% -> 67.9% -> 75.0% -> 78.6% -> 78.6%`, coding `16.7% -> 58.3%`) while mean output length fell (`1,437 -> 1,048` tokens), showing deeper latent passes trade chain-of-thought verbosity for accuracy.
4. **Upstream `vLLM` over-reserves short-convolution state by `5,375x`, capping 32K concurrency at `2.08x` on 96 GB Blackwell:** `InklingConvState` registers 48 unshared `block_size = 4` sliding-window layers with power-of-two padded `head_size = 2048`. Unified against `block_size = 16` attention groups, vLLM charges `6 * 4 + 5 + 1 = 30` blocks per 16 tokens (`15.69 GiB` per 32K request vs. `1.159 GiB` logical KV plus conv state). Across four selective attention-sharing topologies on 40 GB A100, vLLM still demanded `15.69 -> 15.19 -> 14.62 -> 13.86 GiB`, isolating `13.28 GiB` of pure `conv_state` bloat (`2.53 MiB` live). On the exact same 40 GB A100 with `12.02 GiB` KV cache, `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (Gated DeltaNet) booted at `15.03x` 32K concurrency (`0.80 GiB` per request).
5. **Serving economics & negative results:**
   - **Chunk invariance (`Kill Shot 2`):** Enabling `loop_share_cache=True` dropped chunk-boundary top-1 agreement from `98.4%-100.0%` to `18.8%-20.3%` at `chunk_size = 8/1` (max log-probability diff `11.61`), disqualifying it from exact lossless speculation.
   - **Self-speculation veto (`Kill Shot 3`):** One-pass self-drafting (`227.1 tok/s`, `4.40 ms/tok`) is slower than bundled `DSpark k=7` (`281.2 tok/s`, `3.56 ms/tok` on A100-80GB), triggering a hard interactive `VETO_KILL` (`-26.8%` even at `100%` acceptance).
   - **Held-out `$/successful task` (`N = 26` disjoint coding, reasoning, safety, and 8K to 24K retrieval tasks):** `Inkling-2-Mini + DSpark k=7` reached `88.5%` accuracy at `$0.001084` per successful task (`BF16` KV on Blackwell G4, `B=16: 1,578.6 tok/s`; Blackwell native `FP8` KV pushed `B=1` to `354.5 tok/s` and `B=32` to `2,800.6 tok/s` at `$0.298/1M` output tokens, with a coding dip `75% -> 50%`), compared to `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` at `69.2%` and `$0.002187` per task on A100-40GB.

## Quick Start (1-Command Verification)

```bash
# Run local CPU unit tests, architecture checks, and Cold Instrument Audits (< 2s)
python3 -m pytest tests/ -v && python3 -m looped_lab.analyze_and_plot
```

To reproduce any stage on live Google Colab GPUs (`G4 > H100 > A100` with detached polling, live `nvidia-smi` deadlock detection, and hard CU caps):

```bash
python3 -m looped_lab.colab_runner stage0 --gpus G4,H100,A100 --cu-cap 268
python3 -m looped_lab.colab_runner run-stage --stage stages_1_2_3 --script stages_1_2_3_master.py --gpus G4,H100,A100 --cu-cap 1500
python3 -m looped_lab.colab_runner run-stage --stage stage4 --script stage4_confirmation_remote.py --gpus G4,H100,A100 --cu-cap 300
```

## Detailed Empirical Tables

### Study 1A: Bit-Exact Causal Gate-vs-Payload Decomposition (`A100-40GB`, `identity err = 0.000`)

| Slice | Identity Err | Replay Both Gates | Gain Only | Forget Only | Replace 2304-d Payload | 5-Seed Random Null Max | Gate / Payload Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P=4`, All Core (`L6-17`) | `0.000` | **`0.493`** | `0.092` | `0.084` | `0.467` | `0.155` | **`1.055x`** (`3.19x` null) |
| `P=4`, Early Core (`L6-11`) | `0.000` | `0.044` | `0.039` | `0.064` | `0.120` | `0.048` | `0.369x` (below null) |
| `P=4`, Late Core (`L12-17`) | `0.000` | **`0.469`** | `0.082` | `0.062` | `0.121` | `0.184` | **`3.870x`** (`2.55x` null) |
| `P=4`, Attention Streams (`attn/k/v`) | `0.000` | **`0.418`** | `0.079` | `0.043` | `0.436` | `0.380` | `0.960x` (above null) |
| `P=4`, MLP Stream | `0.000` | `0.110` | `0.059` | `0.045` | `0.385` | `0.134` | `0.284x` (below null) |
| `P=3`, All Core (`L6-17`) | `0.000` | `0.449` | `0.399` | `0.125` | `0.429` | `0.737` | `1.048x` (below null) |

### Study 1B: 3-Seed Pure-BF16 Matched-Capacity Post-Training (`28,311,552` Params = `0.107%`)

![3-seed pure-BF16 matched-capacity post-training showdown](results/figures/stage4_posttrain_3seed.png)

| Arm (`28,311,552` BF16 params) | Seed 0 Train / Held-Out | Seed 1 Train / Held-Out | Seed 2 Train / Held-Out | Mean Train Gain | Mean Held-Out Gain |
|---|---:|---:|---:|---:|---:|
| **`controller_bf16` (48 loop controllers)** | `+0.991` / **`+0.285`** | `+1.571` / **`+0.160`** | `+2.069` / **`+0.322`** | **`+1.544`** | **`+0.256`** (`3/3` positive) |
| `readout_bf16_pure` (coda layers 18 to 23) | `-0.119` / `-0.323` | `+0.376` / `+0.062` | `+0.775` / `-0.176` | `+0.344` | `-0.146` (`2/3` negative) |

### Study 2: Hybrid Allocator Isolation & Cross-Pass KV Topologies (`32,768`-Token Request)

![Hybrid allocator isolation proving 13.28 GiB conv_state over-reservation](results/figures/stage4_allocator_isolation.png)

| Configuration | Hardware | vLLM Reserved per 32K Req | Analytical Live KV+Conv | 32K Concurrency |
|---|---|---:|---:|---:|
| `TML-d24-varloop` `P=3` unshared (`48` attn + `48` conv) | `A100-40GB` / `A100-80GB` | `15.69 GiB` | `1.159 GiB` | `< 1x` (40G) / `3.02x` (80G) |
| `TML-d24-varloop` `P=3` `selective_global_only` (`44` attn + `48` conv) | `A100-40GB` | `15.19 GiB` (`-0.50 GiB`) | `0.659 GiB` | `< 1x` |
| `TML-d24-varloop` `P=3` `selective_sw_only` (`28` attn + `48` conv) | `A100-40GB` | `14.62 GiB` (`-1.07 GiB`) | `1.081 GiB` | `< 1x` |
| `TML-d24-varloop` `P=3` `all_shared` (`24` attn + `48` conv) | `A100-40GB` / `G4-96GB` | `13.86 GiB` (`-1.83 GiB`) | `0.581 GiB` | `< 1x` (40G) / `2.45x` (G4) |
| `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` (Gated DeltaNet) | `A100-40GB` (`12.02 GiB` KV) | **`0.80 GiB`** | n/a | **`15.03x`** |

### Study 3: Locked Held-Out Quality-Cost Frontier (`N = 26`: 8 Coding, 6 Reasoning, 6 Safety, 6 Long-Context 8K to 24K)

![Held-out quality-cost frontier comparing looped Inkling-2 vs Qwen3.5-35B-A3B](results/figures/stage3_cost_quality_frontier.png)

| Model & Serving Arm | Hardware | Held-Out Acc | Coding | Long-Ctx (8K-24K) | `B=1` tok/s | `B=16` tok/s | GPU-s / Task | USD / Task (`$3/hr` ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TML-d24-varloop` `P=1` (`BF16`) | Blackwell G4 | `69.2%` | `12.5%` | `100.0%` | `282.6` | `883.3` | `1.549` | `$0.001290` |
| `TML-d24-varloop` `P=3` (`BF16`) | Blackwell G4 | `80.8%` | `50.0%` | `100.0%` | `144.1` | `1,356.1` | `2.041` | `$0.001700` |
| `TML-d24-varloop` `P=4` (`BF16`) | Blackwell G4 | `76.9%` | `50.0%` | `100.0%` | `116.7` | `1,098.2` | `2.684` | `$0.002237` |
| `TML-d24-varloop` `P=5` (`BF16`) | Blackwell G4 | `84.6%` | `62.5%` | `100.0%` | `98.5` | `920.9` | `3.068` | `$0.002557` |
| `TML-d24-varloop` `P=3` `share + FP8 KV` | Blackwell G4 | **`88.5%`** | **`75.0%`** | `100.0%` | `145.0` | `1,364.3` | `1.644` | `$0.001370` |
| `Inkling-2-Mini + DSpark k=7` (`BF16 KV`) | Blackwell G4 | **`88.5%`** | **`75.0%`** | `100.0%` | `193.0` | **`1,578.6`** | **`1.301`** | **`$0.001084`** |
| `Inkling-2-Mini + DSpark k=7` (`FP8 KV`) | Blackwell G4 | `80.8%` | `50.0%` | `100.0%` | **`354.5`** | `748.1` | `1.474` | `$0.001229` |
| `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | `A100-40GB` | `69.2%` | `50.0%` | `100.0%` | `139.5` | `1,339.1` | `2.625` | `$0.002187` |

## Repository Layout

```text
looped-transformer-lab/
├── FALSIFICATION_CONTRACTS.md          # Preregistered kill switches, power rules, and CU budget gates
├── program.md                          # AI Science Protocol v1.0 execution workflow
├── looped_lab/
│   ├── architecture.py                 # Exact Inkling-2-Mini / varloop config, KV math, controller math & audit
│   ├── economics.py                    # Serving economics ($/1M tok, $/task), D-veto upper bound, clustered CIs
│   ├── benchmarks.py                   # Discovery suite (12 coding, 8 reasoning, 8 safety, 4 serving prompts)
│   ├── heldout_benchmarks.py           # Strictly disjoint Stage 3 confirmation suite + 8K-24K retrieval
│   ├── colab_runner.py                 # Detached Colab GPU orchestrator with nvidia-smi deadlock detection
│   ├── stage0_remote.py                # Stage 0: env/ncu audit, memory audit, chunk invariance, D-veto, pilot
│   ├── stage1_remote.py                # Stage 1: untruncated P1..P5 sweep, causal suite, post-training
│   ├── stage2_remote.py                # Stage 2: serving throughput & quality noninferiority showdown
│   ├── stage3_remote.py                # Stage 3: locked held-out confirmation + Qwen3.5 comparator
│   ├── stage2_and_3_remote.py          # Combined Stage 2+3 runner with isolated hybrid allocator probes
│   ├── stages_1_2_3_master.py          # Single-session Stages 1->2->3 orchestrator
│   ├── stage4_confirmation_remote.py   # Stage 4: bit-exact causal, 3-seed pure-BF16 posttrain, selective KV, Qwen3.5
│   └── analyze_and_plot.py             # Receipt-driven publication figure generator
├── results/
│   ├── methodology.md                  # Living methodology & empirically verified dead-end anti-patterns
│   ├── research_log.md                 # Append-only verbatim machine readouts (Entries 000 to 003)
│   ├── figures/                        # Visually verified PNG charts
│   ├── stage0/                         # Live A100-80GB receipts
│   ├── stages_1_2_3/                   # Live Blackwell G4 (96 GB) receipts
│   └── stage4/                         # Live A100-40GB confirmation & repair receipts
└── tests/
    └── test_looped_lab.py              # CPU unit tests, Cold Instrument Audits, and hygiene checks
```

## License

MIT License.
