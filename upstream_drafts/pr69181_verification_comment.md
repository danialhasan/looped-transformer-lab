# Draft Upstream Verification Comment for vLLM PR `#69181`

> **DRAFT ONLY: DO NOT POST EXTERNALLY WITHOUT EXPLICIT HUMAN APPROVAL.**
> **Target:** `https://github.com/vllm-project/vllm/pull/69181` (`[Perf][Model] Inkling 2: back only readable sconv-state blocks on SM12x`, inspected at head SHA `b8596d0dd78d441b1841c5557bffeb2d75da5dda`)

---

## Independent End-to-End SM120 (`TP=1`) Verification Report

Tested PR `#69181` (`InklingSconvTailManager` + `ops/sconv.py` null-block store guard) directly on top of vLLM `0.34.1rc1.dev348+g8aceb9705` (`torch==2.14.0+cu130`) on an **NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB`, `SM 12.0`, `TP=1`)** serving `thinkingmachines/Inkling-2-Mini` (`DSpark k=7` enabled and disabled).

### 1. Correctness Parity & Cancellation Safety (`6/6` Bit-Exact)

Compared stock vLLM vs PR `#69181` at `max_num_batched_tokens=512` (forcing chunked prefill boundaries), `--enable-prefix-caching`, across three multi-turn cases (`chunked_turn1`, `shared_junction_turn2`, `exact_resend`), both with `DSpark k=7` off and on:

| Mode | Case | Greedy Tokens Identical | Max Tail Prompt `\|delta log P\|` | Status |
|---|---|---:|---:|---|
| `DSpark=off` | `chunked_turn1` / `shared_junction_turn2` / `exact_resend` | `3/3` (`True`) | `0.000000` | PASS |
| `DSpark k=7` | `chunked_turn1` / `shared_junction_turn2` / `exact_resend` | `3/3` (`True`) | `0.000000` | PASS |

Mid-stream client cancellation (`4` concurrent 4K requests, cancelling `2` after `8` streamed tokens) left `0.0%` residual `vllm:kv_cache_usage_perc` and `0` running requests across every server arm.

### 2. Live 13-Group Scheduler Admission Breakdown (`32K` Context, `DSpark k=7`)

Direct introspection of `kv_cache_manager.coordinator.single_type_managers` confirms an **`85.5x` reduction in per-request short-conv admission blocks** at `max_num_batched_tokens=8192` (and `21.5x` at `2048`), invariant to chunk width:

| Configuration | Conv Manager | Conv Blks/Req (6 grps) | SWA + Global + DSpark Blks | Total 32K Blks/Req | Conv Share | `vllm serve` KV Tokens (`32K` Conc.) |
|---|---|---:|---:|---:|---:|---:|
| Stock `b8192` | `SlidingWindowManager` | `6,156` | `1,365 + 512 + 54` | `8,087` | `76.1%` | `100,099` (`3.05x`) |
| Tuned `b2048` | `SlidingWindowManager` | `1,548` | `405 + 512 + 54` | `2,519` | `61.5%` | `344,772` (`10.52x`) |
| Tuned `b512` | `SlidingWindowManager` | `396` | `165 + 512 + 34` | `1,107` | `35.8%` | `843,502` (`25.74x`) |
| **PR `#69181` `b8192`** | **`InklingSconvTailManager`** | **`72`** | `1,365 + 512 + 54` | **`2,003`** | **`3.6%`** | **`404,144` (`12.33x`, `4.04x` gain)** |
| **PR `#69181` `b2048`** | **`InklingSconvTailManager`** | **`72`** | `405 + 512 + 54` | **`1,043`** | **`6.9%`** | **`832,677` (`25.41x`, `8.32x` gain)** |

### 3. Live `vllm serve` Repeated-Trial SLO Goodput (`TTFT <= 15s`, `TPOT <= 80ms`, `3` Repeats)

Measured with OpenAI SSE streaming (`stream_options={"include_usage": True}`) and strictly disjoint cross-workload prompt seeds on `96 GB` Blackwell `G4`:

- **Moderate concurrency (`8k_c16`):** PR `#69181 b8192` achieved **`319.97 tok/s`** (`19.7%` peak KV) vs stock `b8192` (`233.03 tok/s`, `44.0%` peak KV, **`+37.3%`**) and tuned stock `b2048` (`215.03 tok/s`, **`+48.8%`**). On WP3 `16k_c16`, PR `#69181 b8192` delivered **`165.31 tok/s`** vs best tuned stock `129.09 tok/s` (**`+28.06%`**).
- **High concurrency (`16k_c48`, `24k_c16`):** PR `#69181 b2048` led all arms (`56.58` and `71.51 tok/s`, `11.5%-13.0%` peak KV, `0` preemptions), showing that on `96 GB` VRAM once PR `#69181` removes the conv admission wall, `b8192` hits chunked-prefill vs decode TPOT interference (`133-158ms`) while `b2048` stays well under SLO (`42-51ms`).

### 4. Follow-Up Code Observation: Extending `tail_only` to Ampere (`SM 8.0 / 8.6`) and Ada (`SM 8.9`) at `TP=1`

While inspecting `vllm/models/inkling2/nvidia/` on `main` alongside PR `#69181`, we noticed that `model.py` currently gates `tail_only` to `current_platform.is_device_capability_family(120) and get_tensor_model_parallel_world_size() == 1`. However, `ops/conv_mix.py` dispatches to the exact same Triton `short_conv` -> `_conv` path on **every non-Hopper, non-SM10x architecture** at `TP=1`:

- `vllm/models/inkling2/nvidia/model.py` sets `self.allreduce_workspace = None` and `self.seq_parallel = None` whenever `get_tensor_model_parallel_world_size() == 1`, so `all_reduce_conv_mix` and `inkling2_seq_parallel_conv_mix` are never invoked.
- `vllm/models/inkling2/nvidia/ops/conv_mix.py` checks `if not any(current_platform.is_device_capability_family(f) for f in (90, 100)):` and falls through to Triton `short_conv` -> `_conv` (which already carries PR `#69181`'s `slot >= N` null-block store mask).
- `vllm/models/inkling2/nvidia/attention.py` invokes Triton `attention_prologue` -> `_conv` unconditionally across architectures.

On an **NVIDIA A100-SXM4-40GB (`SM 8.0`, `TP=1`)**, stock vLLM currently fails to boot `thinkingmachines/Inkling-2-Mini` at `max_model_len=16384` (`ValueError: To serve at least one request with the models's max seq len (16384), 17.02 GiB KV cache is needed, which is larger than the available KV cache memory (12.84 GiB)`). Aligning the `tail_only` guard in `model.py` with `ops/conv_mix.py` (`not any(current_platform.is_device_capability_family(f) for f in (90, 100)) and get_tensor_model_parallel_world_size() == 1`) extends the `85.5x` short-conv admission reduction to Ampere (`A100-40GB / A100-80GB / A10`) and Ada (`L4 / L40S / RTX 4090`) single-GPU deployments as well.

Reproducible harness and raw JSON receipts: `https://github.com/danialhasan/looped-transformer-lab` (scripts `round3_wp3_allocator_remote.py`, `round3_wp4_replicate_remote.py`, `round4_tight_vram_and_sched_remote.py`, `round4_kv_quality_and_loopkv_remote.py`).
