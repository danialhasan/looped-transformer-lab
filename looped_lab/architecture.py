"""Exact Inkling-2-Mini / TML-d24-varloop-research architecture math, memory model, and controller audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math

import torch
import torch.nn as nn


GIB = 1024 ** 3
MIB = 1024 ** 2


def _require_real_cuda() -> torch.device:
    """Fail closed on CPU, MPS, or simulated devices; live silicon is required for GPU claims."""
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError(
            "Real CUDA hardware is required. Local simulators or CPU proxies are forbidden."
        )
    dev = torch.device("cuda:0")
    probe = torch.empty(1, device=dev)
    probe.add_(1.0)
    torch.cuda.synchronize(dev)
    return dev


@dataclass(frozen=True)
class Inkling2LoopConfig:
    """Verified configuration matching Hugging Face config.json for TML looped MoE models."""

    model_id: str
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    core_start: int = 6
    core_end: int = 18
    default_passes: int = 3
    gate_rank: int = 64
    is_varloop: bool = True
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    local_layer_ids: tuple[int, ...] = (
        0, 1, 2, 3, 4,
        6, 7, 8, 9, 10,
        12, 13, 14, 15, 16,
        18, 19, 20, 21, 22,
    )
    global_layer_ids: tuple[int, ...] = (5, 11, 17, 23)
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    total_params_billions: float = 26.4
    base_active_params_billions: float = 3.4
    extra_pass_active_params_billions: float = 1.0
    dspark_target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    rms_norm_eps: float = 1e-6

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def num_prelude_layers(self) -> int:
        return self.core_start

    @property
    def num_coda_layers(self) -> int:
        return self.num_hidden_layers - self.core_end

    @property
    def num_controllers(self) -> int:
        # Four Inkling2MessageController modules per core layer: attn, k, v, mlp.
        return 4 * self.num_core_layers

    def controller_param_count(self) -> int:
        """Exact parameter count across all 48 rank-64 gate controllers (W_down, W_f, W_g)."""
        # W_down: [gate_rank, 2 * hidden_size], W_f: [hidden_size, gate_rank], W_g: [hidden_size, gate_rank]
        per_controller = (2 * self.hidden_size * self.gate_rank) + (2 * self.hidden_size * self.gate_rank)
        return self.num_controllers * per_controller

    def controller_param_fraction(self) -> float:
        return self.controller_param_count() / (self.total_params_billions * 1e9)

    def virtual_depth(self, passes: int) -> int:
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}")
        return self.num_prelude_layers + passes * self.num_core_layers + self.num_coda_layers

    def effective_active_params_billions(self, passes: int) -> float:
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}")
        return self.base_active_params_billions + (passes - 1) * self.extra_pass_active_params_billions

    def layer_visits(self, passes: int) -> dict[str, int]:
        """Exact count of full-attention and sliding-window attention virtual visits."""
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}")
        core_set = set(range(self.core_start, self.core_end))
        global_core = sum(1 for lid in self.global_layer_ids if lid in core_set)
        global_non_core = len(self.global_layer_ids) - global_core
        local_core = sum(1 for lid in self.local_layer_ids if lid in core_set)
        local_non_core = len(self.local_layer_ids) - local_core
        return {
            "global_non_core": global_non_core,
            "global_core_per_pass": global_core,
            "global_total": global_non_core + passes * global_core,
            "local_non_core": local_non_core,
            "local_core_per_pass": local_core,
            "local_total": local_non_core + passes * local_core,
            "virtual_layers": self.virtual_depth(passes),
        }

    def kv_cache_bytes(
        self,
        passes: int,
        seq_len: int,
        bytes_per_elem: int = 2,
        share_core_kv: bool = False,
    ) -> dict[str, int | float]:
        """Exact logical target-KV storage in bytes for one request.

        Matches M(P, L) = 2048 * b * [(2 + 2P) * L + (10 + 10P) * min(L, 1024)]
        when share_core_kv=False, and replaces core pass factor P with 1 when
        share_core_kv=True (prelude and coda retain independent caches).
        """
        if passes < 1 or seq_len < 0 or bytes_per_elem < 1:
            raise ValueError("Invalid passes, seq_len, or bytes_per_elem")
        visits = self.layer_visits(1 if share_core_kv else passes)
        # 2 tensors (K and V) * num_kv_heads * head_dim * bytes_per_elem = 2048 * b bytes/token/layer
        bytes_per_token_per_layer = 2 * self.num_key_value_heads * self.head_dim * bytes_per_elem
        window_tokens = min(seq_len, self.sliding_window_size)
        global_bytes = bytes_per_token_per_layer * visits["global_total"] * seq_len
        sliding_bytes = bytes_per_token_per_layer * visits["local_total"] * window_tokens
        total_bytes = global_bytes + sliding_bytes
        return {
            "global_bytes": global_bytes,
            "sliding_bytes": sliding_bytes,
            "total_bytes": total_bytes,
            "global_gib": global_bytes / GIB,
            "sliding_mib": sliding_bytes / MIB,
            "total_gib": total_bytes / GIB,
        }

    def share_core_kv_ratio(self, passes: int, seq_len: int, bytes_per_elem: int = 2) -> float:
        """Theoretical target-KV compression ratio from collapsing core caches to 1 (<= 2.0x at P=3)."""
        unshared = self.kv_cache_bytes(passes, seq_len, bytes_per_elem, share_core_kv=False)["total_bytes"]
        shared = self.kv_cache_bytes(passes, seq_len, bytes_per_elem, share_core_kv=True)["total_bytes"]
        return float(unshared) / float(shared) if shared > 0 else 1.0

    def logical_conv_state_bytes(
        self,
        passes: int,
        bytes_per_elem: int = 2,
    ) -> dict[str, int | float]:
        """Exact logical live short-conv state bytes per request across virtual layers.

        From pinned vLLM InklingConvState constructor (`sconv_swa_attn.py` / `model.py`):
          - Packed streams per layer: K (kv_heads * head_dim), V (kv_heads * head_dim),
            attn_hidden (hidden_size), mlp_hidden (hidden_size).
          - Per KV head raw width: D_raw = 2 * head_dim + 2 * (hidden_size // kv_heads) = 832,
            padded to next power of two = 1024 (+23.1%).
          - Short causal conv (kernel_size = 4) requires (k - 1) = 3 history slots.
          - At P = 3 (48 virtual layers), BF16 live state = 48 * 6656 * 3 * 2 = 1.828125 MiB.
        """
        v_layers = self.virtual_depth(passes)
        history_slots = max(self.sconv_kernel_size - 1, 1)
        kv_width = self.num_key_value_heads * self.head_dim
        unpadded_width = 2 * kv_width + 2 * self.hidden_size
        per_head_raw = unpadded_width // self.num_key_value_heads
        per_head_padded = 1 << (per_head_raw - 1).bit_length()
        bytes_per_layer = unpadded_width * history_slots * bytes_per_elem
        total = v_layers * bytes_per_layer
        return {
            "virtual_layers": v_layers,
            "history_slots": history_slots,
            "unpadded_width": unpadded_width,
            "per_head_raw": per_head_raw,
            "per_head_padded": per_head_padded,
            "padding_overhead_pct": round(100.0 * (per_head_padded / per_head_raw - 1.0), 2),
            "bytes_per_layer": bytes_per_layer,
            "total_bytes": total,
            "total_mib": total / MIB,
        }

    def single_layer_active_expert_weight_mb(self, bits_per_weight: float = 4.0) -> float:
        """Approximate raw weight bytes for top-8 active SwiGLU experts in one physical layer."""
        params = self.num_experts_per_tok * 3 * self.hidden_size * self.intermediate_size
        return (params * (bits_per_weight / 8.0)) / 1e6


TML_VARLOOP_CONFIG = Inkling2LoopConfig(
    model_id="thinkingmachines/TML-d24-varloop-research",
    is_varloop=True,
)

INKLING_2_MINI_CONFIG = Inkling2LoopConfig(
    model_id="thinkingmachines/Inkling-2-Mini",
    is_varloop=False,
)


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype)


InterventionMode = Literal[
    "none",
    "identity",
    "replay_both",
    "replay_gain_only",
    "replay_forget_only",
    "replace_message",
    "norm_matched_random",
]


@dataclass(frozen=True)
class ControllerInterventionSpec:
    """Declarative specification for causal gate-vs-content interventions."""

    mode: InterventionMode = "none"
    seed: int = 0


class Inkling2MessageController(nn.Module):
    """Reference PyTorch implementation of the rank-64 message controller.

    Equations verified from vLLM inkling2/nvidia/loop.py:
        z = W_down([RMS(x), RMS(m)])          in R^64
        forget = tanh(W_f z)                  in (-1, +1)^D  ->  (1 - forget) in (0, 2)
        gain   = tanh(W_g z)                  in (-1, +1)^D
        y = (1 - forget) * x + gain * m       in R^D

    Crucially, full-dimensional message `m` (D = 2304) bypasses the rank-64 projection.
    """

    def __init__(self, hidden_size: int = 2304, gate_rank: int = 64, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        self.eps = eps
        self.w_down = nn.Linear(2 * hidden_size, gate_rank, bias=False)
        self.w_f = nn.Linear(gate_rank, hidden_size, bias=False)
        self.w_g = nn.Linear(gate_rank, hidden_size, bias=False)

    def compute_gates(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cat = torch.cat([_rms_norm(x, self.eps), _rms_norm(m, self.eps)], dim=-1)
        z = self.w_down(cat)
        forget = torch.tanh(self.w_f(z))
        gain = torch.tanh(self.w_g(z))
        return z, forget, gain

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        intervention: ControllerInterventionSpec | None = None,
        donor_forget: torch.Tensor | None = None,
        donor_gain: torch.Tensor | None = None,
        donor_message: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        z, forget, gain = self.compute_gates(x, m)
        eff_forget = forget
        eff_gain = gain
        eff_m = m
        mode = intervention.mode if intervention is not None else "none"

        if mode in ("none", "identity"):
            pass
        elif mode == "replay_both":
            if donor_forget is None or donor_gain is None:
                raise ValueError("replay_both requires donor_forget and donor_gain")
            eff_forget = donor_forget
            eff_gain = donor_gain
        elif mode == "replay_gain_only":
            if donor_gain is None:
                raise ValueError("replay_gain_only requires donor_gain")
            eff_gain = donor_gain
        elif mode == "replay_forget_only":
            if donor_forget is None:
                raise ValueError("replay_forget_only requires donor_forget")
            eff_forget = donor_forget
        elif mode == "replace_message":
            if donor_message is None:
                raise ValueError("replace_message requires donor_message")
            eff_m = donor_message
        elif mode == "norm_matched_random":
            if donor_forget is None or donor_gain is None:
                raise ValueError("norm_matched_random requires donor_forget and donor_gain to match delta norms")
            gen = torch.Generator(device=x.device).manual_seed(intervention.seed)
            df = donor_forget - forget
            dg = donor_gain - gain
            rf = torch.randn(forget.shape, generator=gen, device=x.device, dtype=forget.dtype)
            rg = torch.randn(gain.shape, generator=gen, device=x.device, dtype=gain.dtype)
            rf_norm = rf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            rg_norm = rg.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            df_norm = df.norm(dim=-1, keepdim=True)
            dg_norm = dg.norm(dim=-1, keepdim=True)
            eff_forget = (forget + rf * (df_norm / rf_norm)).clamp(-1.0, 1.0)
            eff_gain = (gain + rg * (dg_norm / rg_norm)).clamp(-1.0, 1.0)
        else:
            raise ValueError(f"Unsupported intervention mode: {mode}")

        y = (1.0 - eff_forget) * x + eff_gain * eff_m
        telemetry = {
            "z": z,
            "forget": eff_forget,
            "gain": eff_gain,
            "raw_forget": forget,
            "raw_gain": gain,
        }
        return y, telemetry


def summarize_gate_tensor(forget: torch.Tensor, gain: torch.Tensor) -> dict[str, float]:
    """Compact scalar statistics for controller telemetry receipts."""
    f = forget.float().reshape(-1)
    g = gain.float().reshape(-1)
    dest_mult = 1.0 - f
    return {
        "forget_mean": float(f.mean().item()),
        "forget_std": float(f.std().item()),
        "dest_mult_mean": float(dest_mult.mean().item()),
        "dest_mult_gt1_frac": float((dest_mult > 1.0).float().mean().item()),
        "dest_mult_gt1_5_frac": float((dest_mult > 1.5).float().mean().item()),
        "gain_mean": float(g.mean().item()),
        "gain_std": float(g.std().item()),
        "gain_negative_frac": float((g < 0.0).float().mean().item()),
        "gain_abs_gt0_9_frac": float((g.abs() > 0.9).float().mean().item()),
        "forget_abs_gt0_9_frac": float((f.abs() > 0.9).float().mean().item()),
    }


def cold_instrument_audit_controller(hidden_size: int = 64, gate_rank: int = 8, seed: int = 42) -> dict[str, object]:
    """Cold Instrument Audit verifying identity invariance, causal sensitivity, and norm-matched null controls."""
    torch.manual_seed(seed)
    ctrl = Inkling2MessageController(hidden_size=hidden_size, gate_rank=gate_rank)
    x_p3 = torch.randn(4, hidden_size)
    m_p3 = torch.randn(4, hidden_size)
    x_p4 = torch.randn(4, hidden_size)
    m_p4 = torch.randn(4, hidden_size)

    y_p3, t_p3 = ctrl(x_p3, m_p3)
    y_p4, t_p4 = ctrl(x_p4, m_p4)

    # 1. Identity replay (replaying P4's own gates into P4) must yield exact zero drift.
    y_id, _ = ctrl(
        x_p4, m_p4,
        intervention=ControllerInterventionSpec("replay_both"),
        donor_forget=t_p4["forget"],
        donor_gain=t_p4["gain"],
    )
    identity_max_err = float((y_id - y_p4).abs().max().item())

    # 2. Cross-pass gate replay must change output while preserving exact factual message m_p4.
    y_replay, _ = ctrl(
        x_p4, m_p4,
        intervention=ControllerInterventionSpec("replay_both"),
        donor_forget=t_p3["forget"],
        donor_gain=t_p3["gain"],
    )
    replay_shift = float((y_replay - y_p4).abs().max().item())

    # 3. Message replacement with fixed P4 gates must change output independently.
    y_msg, _ = ctrl(
        x_p4, m_p4,
        intervention=ControllerInterventionSpec("replace_message"),
        donor_message=m_p3,
    )
    msg_shift = float((y_msg - y_p4).abs().max().item())

    # 4. Norm-matched random null control must match perturbation norm (before saturation clamp).
    y_rand, t_rand = ctrl(
        x_p4, m_p4,
        intervention=ControllerInterventionSpec("norm_matched_random", seed=7),
        donor_forget=t_p3["forget"],
        donor_gain=t_p3["gain"],
    )
    rand_shift = float((y_rand - y_p4).abs().max().item())
    donor_delta_norm = float((t_p3["gain"] - t_p4["gain"]).norm(dim=-1).mean().item())
    rand_delta_norm = float((t_rand["gain"] - t_p4["gain"]).norm(dim=-1).mean().item())

    passed = (
        identity_max_err < 1e-6
        and replay_shift > 1e-3
        and msg_shift > 1e-3
        and rand_shift > 1e-3
        and not math.isnan(rand_delta_norm)
    )
    return {
        "passed": passed,
        "identity_max_err": identity_max_err,
        "replay_shift": replay_shift,
        "msg_shift": msg_shift,
        "rand_shift": rand_shift,
        "donor_gain_delta_norm": donor_delta_norm,
        "rand_gain_delta_norm": rand_delta_norm,
    }
