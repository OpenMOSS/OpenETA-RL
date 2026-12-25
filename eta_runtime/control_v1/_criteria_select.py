"""Deterministic per-group selection of public success criteria."""

from __future__ import annotations

import hashlib
import math
import os

DEFAULT_CRITERIA_DROPOUT_RATE = 0.0


def should_expose_success_criteria(
    explicit: bool | None = None,
    *,
    variant: str = "",
    seed: int = 0,
    default_dropout_rate: float = 0.0,
) -> bool:
    """Resolve whether per-episode ``success_criteria`` should be exposed.

    Precedence:
    1. Explicit caller boolean (``explicit=True|False``).
    2. Explicit env override ``ETA_EXPOSE_SUCCESS_CRITERIA`` in ``0/false/no/off`` or ``1/true/yes/on``.
    3. Deterministic per-GRPO-group ``(variant, seed)`` criteria dropout using
       ``ETA_SUCCESS_CRITERIA_DROPOUT_RATE`` (if set) or ``default_dropout_rate`` (e.g. 0.25 in RL training,
       0.0 in standalone backend). Locked identically across all episodes sharing ``(variant, seed)`` and
       domain-separated from ``curobo_mode`` / ``curobo_interface``.
    """
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("ETA_EXPOSE_SUCCESS_CRITERIA", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw not in ("", "auto", "dropout"):
        raise ValueError(
            f"Unknown ETA_EXPOSE_SUCCESS_CRITERIA={raw!r}; expected 0/1/true/false/auto"
        )
    raw_rate = os.environ.get("ETA_SUCCESS_CRITERIA_DROPOUT_RATE", "").strip()
    rate = float(raw_rate) if raw_rate else float(default_dropout_rate)
    if not math.isfinite(rate) or not (0.0 <= rate <= 1.0):
        raise ValueError(f"criteria dropout rate must be in [0.0, 1.0], got {rate!r}")
    if rate <= 0.0:
        return True
    if rate >= 1.0:
        return False
    bucket = (
        int(hashlib.sha256(f"criteria_dropout:{variant}:{int(seed)}".encode("utf-8")).hexdigest()[:8], 16)
        / float(0xFFFFFFFF)
    )
    return bucket >= rate
