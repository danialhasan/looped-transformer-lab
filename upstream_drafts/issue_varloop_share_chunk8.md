# Draft Upstream vLLM Issue: Fixed-Prefix Chunk-Size Log-Probability Divergence Under `loop_share_cache=True` (`Inkling2LoopForConditionalGeneration`)

> **DRAFT ONLY: DO NOT POST EXTERNALLY WITHOUT EXPLICIT HUMAN APPROVAL.**

## Summary

When serving `thinkingmachines/TML-d24-varloop-research` (`Inkling2LoopForConditionalGeneration`) with `loop_share_cache=True`, reducing `max_num_batched_tokens` causes a `5.53`-nat maximum log-probability divergence (`87.8%` top-1 agreement) **even under fixed-prefix teacher forcing** (no autoregressive rollout compounding and `enable_prefix_caching=False`). With `loop_share_cache=False`, the exact same fixed prefix and chunk sizes diverge by at most `0.43` nats (`96.3%` top-1 agreement).

## Environment

- **vLLM:** `0.34.1rc1.dev348+g8aceb9705` (commit `8aceb9705f305981c03048e14afb458f2e94eb12`)
- **PyTorch:** `2.14.0+cu130`
- **GPU:** NVIDIA A100-SXM4-80GB (`enforce_eager=True`, `enable_prefix_caching=False`, `max_num_seqs=1`)
- **Model:** `thinkingmachines/TML-d24-varloop-research` (HF commit `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`, `loop_num_passes=3`)

## Measured Fixed-Prefix Teacher-Forced Results (Zero Rollout Drift)

Comparison against `max_num_batched_tokens=4096` on the exact same fixed prefix:

| `loop_share_cache` | `max_num_batched_tokens` vs `4096` | Fixed-Prefix Top-1 Agreement | Mean `\|delta log P\|` (nats) | Max `\|delta log P\|` (nats) |
|---|---|---:|---:|---:|
| `False` | `64` | `96.34%` | `0.0652` | `0.5163` |
| `False` | `8` | `96.34%` | `0.0498` | `0.4271` |
| `True` | `64` | `92.68%` | `0.0737` | `0.5163` |
| `True` | `8` | **`87.80%`** | **`0.2659`** | **`5.5316`** |

Under `loop_share_cache=True`, switching `max_num_batched_tokens` from `4096` to `8` amplifies maximum fixed-prefix log-probability divergence by **13.0x** (`0.4271 -> 5.5316` nats). Under autoregressive greedy generation (`max_tokens=64`, Stage 0 smoke test), this divergence compounds to `18.75%` top-1 agreement (`11.61` max log-prob drift).

## Minimal Standalone Reproducer

See [`repro_varloop_share_chunk8.py`](repro_varloop_share_chunk8.py) (zero external dependencies beyond `vllm` and `torch`):

```bash
python3 repro_varloop_share_chunk8.py --out-json repro_out.json
```

## Suspected Root Cause

With `loop_share_cache=True`, later loop passes overwrite shared KV cache slots for chunk tokens before subsequent chunks execute pass 0, so tokens in chunk $k > 0$ attend to final-pass (pass $P-1$) keys/values from earlier chunks instead of pass-$p$ keys/values during chunked prefill. This makes output probabilities depend on arbitrary chunk boundaries whenever `max_num_batched_tokens < prompt_len`.

## Related Receipts

- Raw JSON receipts: `results/round3_wp1_wp2/wp1_fixed_prefix_chunk_summary.json` and `wp1_chunk_share{0,1}_chunk{4096,64,8}.json` in `danialhasan/looped-transformer-lab`.
