"""Open-science laboratory for looped Mixture-of-Experts transformers."""

from .architecture import (
    INKLING_2_MINI_CONFIG,
    TML_VARLOOP_CONFIG,
    ControllerInterventionSpec,
    Inkling2LoopConfig,
    Inkling2MessageController,
    _require_real_cuda,
)

__all__ = [
    "INKLING_2_MINI_CONFIG",
    "TML_VARLOOP_CONFIG",
    "ControllerInterventionSpec",
    "Inkling2LoopConfig",
    "Inkling2MessageController",
    "_require_real_cuda",
]
