# Append-Only Research Log (Layer 3 Epistemic Memory)

Verbatim machine readouts are strictly separated from prose interpretation.

---

## Entry 000: Pre-Registration and Cold Instrument Audit (2026-11-29 UTC)

### Verbatim Machine Readout
```json
{
  "colab_balance_cu_before_stage0": 2682.05,
  "active_colab_sessions_before_stage0": 0,
  "local_pytest_passed": 11,
  "local_pytest_failed": 0,
  "controller_cold_audit_cpu": "PASS",
  "hf_config_varloop_http": 200,
  "hf_config_inkling2_http": 200,
  "verified_controller_params": 28311552,
  "verified_controller_fraction_of_26_4b": 0.0010724
}
```

### Interpretation
- Pre-committed falsification contracts locked in `FALSIFICATION_CONTRACTS.md` prior to launching Stage 0.
- Confirmed Colab CLI supports `--gpu G4` (96GB Blackwell native NVFP4) alongside `H100`, `A100`, `L4`, `T4`.
- Stage 0 launched on isolated session `looped-g4` (`/tmp/colab-looped-stage0.json`) targeting `G4,H100,A100` under `268.0` CU hard cap.
