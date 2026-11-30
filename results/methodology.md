# Living Methodology (Layer 2 Epistemic Memory)

Updated empirically as each stage completes on real silicon.

## Verified Pre-Run Invariants
1. **Rank-64 controller is a gate bottleneck, NOT a payload bottleneck:** `z = W_down([RMS(x), RMS(m)])` in `R^64` computes elementwise `forget = tanh(W_f z)` and `gain = tanh(W_g z)`, while the full `2304`-dim message `m` enters `y = (1 - forget) * x + gain * m` directly.
2. **Depth-consistent coda cache discipline:** Never evaluate pass-`p` hidden states through pass-`5` coda KV/conv caches. Every depth sweep runs with fresh depth-consistent coda histories.
3. **Analytical target-KV memory ceiling:** `M(P, L) = 2048 * b * ((2 + 2P) * L + (10 + 10P) * min(L, 1024))`. Collapsing 3 looped core KV caches into 1 reduces target-attention KV by at most `2.0x` (prelude/coda remain separate).
4. **Realistic text for DSpark benchmarks:** Random-token prompts artificially crush `DSpark` acceptance; always benchmark serving baselines and `D`-veto bounds on realistic code/engineering text.
5. **Cold Instrument Audits catch oracle bugs before GPU spend:** Local CPU audits caught 3 manual arithmetic errors in reasoning answers and 2 edge-case counts in coding fixtures before burning 0.01 CU.

## Dead-End Anti-Patterns (Never Repeat)
- Never use bare blocking `colab exec --timeout 1800` for >10 minute GPU runs (Jupyter websockets drop silently); always use chunked exec or detached `nohup` polling (`DetachedColabSession`).
- Never treat differences between `TML-d24-varloop-research` and `Inkling-2-Mini` as a controlled post-training ablation (their training differs beyond pass count).
- Never accept positive curvature `(A3 + A5)/2 - A4 > 0` alone as proof of a Pass-4 local minimum; require BOTH arms `A3 - A4 > delta` AND `A5 - A4 > delta`.
