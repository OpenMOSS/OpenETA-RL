"""Compute-agnostic training memory & parallelism configuration for ETA-RL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainMemoryConfig:
    """Hardware-agnostic parallelism & optimizer-offload settings for FSDP2 RLVR training."""

    ulysses_sp: int = 1
    dp_size: int = 1
    context_tokens: int = 32768
    max_tokens_per_gpu: int = 16384
    step_wise_optimizer_offload: bool = False
    optimizer_cpu_offload: bool = False
    per_microbatch_reduce_scatter: bool = False
    gradient_checkpointing: bool = True
    activation_offload: bool = False
    admitted: bool = True
    track: str = "control"
    hbm_limit_gib: float = 0.0
    host_limit_gib: float = 0.0
    estimated_peak_hbm_gib: float = 0.0
    estimated_peak_host_gib: float = 0.0
    rejection_reason: str = ""
