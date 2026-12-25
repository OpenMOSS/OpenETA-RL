"""Pass-only, effort-conditioned, channel-weighted length regularization for RLVR.

Implements the final training-stage length-shaping algorithm:
- Deterministic per-group reasoning-effort selection (``low`` / ``medium`` / ``xhigh``),
  invariant across episodes, compaction chains, and retries within a GRPO group.
- Channel-weighted effective output token cost:
  ``T_eff = w_think * think + w_tool * tool + w_content * (content + handoff) + 1.0 * stop``,
  defaulting to ``(1.0, 1.0, 5.0)`` to penalize verbose text/handoff inflation while keeping
  deliberation and tool calls unpenalized relative to each other.
- Pass-only, group-pass-gated (``min_group_passes=2``) continuous length deduction anchored
  at the online group median ``L_q = median(T_eff of passing episodes)``:
  - Failures (``verifier_reward < 0.5``) always receive ``0.0`` (zero premature-give-up bias).
  - Non-binary multi-probe tasks preserve their raw verifier reward.
  - Passing episodes with missing/incomplete token accounting fail closed to ``1.0 - c_max``
    (never earning a free short-pass bonus).
  - Groups with fewer than ``min_group_passes`` passing episodes skip the length deduction
    (``1.0``) so hard tasks retain pure task-solving signal.
  - Otherwise, each passing episode receives
    ``1.0 - min(c_max, k(b) * T_eff / L_q)`` where ``k(b) = k0 * exp(-(b - b_min) / tau)``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import statistics
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from eta_rl.contracts.episode_summary import infer_task_and_family

if TYPE_CHECKING:
    from eta_rl.rl.trajectory_records import SparseTrajectoryInput

REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "xhigh")
EFFORT_SCALAR_B: dict[str, float] = {
    "low": 50.0,
    "medium": 75.0,
    "xhigh": 100.0,
}

DEFAULT_C_MAX: float = 0.10
DEFAULT_K0: float = 0.025
DEFAULT_B_MIN: float = 50.0
DEFAULT_TAU: float = 25.0 / math.log(2.0)  # k(low)=0.025, k(medium)=0.0125, k(xhigh)=0.00625
DEFAULT_CHANNEL_WEIGHTS: tuple[float, float, float] = (1.0, 1.0, 5.0)
DEFAULT_MIN_GROUP_PASSES: int = 2
LENGTH_REG_MODES: tuple[str, ...] = ("off", "pass_only")

_BINARY_FAMILIES = frozenset({"libero", "robosuite", "robocasa", "robotwin", "vlabench"})
_NON_BINARY_FAMILIES = frozenset({"obstacle_wipe", "obstaclewipe", "case_a", "case_b"})


def parse_length_reg_mode(raw: str | None) -> str:
    """Validate length-regularization mode (``'pass_only'`` or ``'off'``)."""
    mode = str(raw or "pass_only").strip().lower() or "pass_only"
    if mode == "pass_only":
        return "pass_only"
    if mode in ("off", "none"):
        return "off"
    raise ValueError(f"Unsupported length_reg mode {raw!r}; expected one of {LENGTH_REG_MODES}")


def parse_channel_weights(raw: str | Sequence[float] | None) -> tuple[float, float, float]:
    """Parse channel weights ``(w_think, w_tool, w_content)`` as 3 finite floats >= 0 with sum > 0."""
    if raw is None:
        return DEFAULT_CHANNEL_WEIGHTS
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return DEFAULT_CHANNEL_WEIGHTS
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 3 or any(not p for p in parts):
            raise ValueError(
                f"Invalid channel_weights {raw!r}; expected 'w_think,w_tool,w_content'"
            )
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid channel_weights {raw!r}: {exc}") from exc
    elif isinstance(raw, (list, tuple)):
        if len(raw) != 3 or any(isinstance(v, bool) for v in raw):
            raise ValueError(f"Invalid channel_weights {raw!r}; expected 3 floats")
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid channel_weights {raw!r}: {exc}") from exc
    else:
        raise ValueError(f"Invalid channel_weights {raw!r}; expected string or 3-tuple")
    if any(not math.isfinite(v) or v < 0.0 for v in vals) or sum(vals) <= 0.0:
        raise ValueError(
            f"Invalid channel_weights {raw!r}; expected 3 finite floats >= 0.0 with sum > 0.0"
        )
    return (vals[0], vals[1], vals[2])


def parse_min_group_passes(raw: str | int | None) -> int:
    """Validate minimum passing episodes required to activate the group length gate (>= 1)."""
    if raw is None:
        return DEFAULT_MIN_GROUP_PASSES
    if isinstance(raw, bool):
        raise ValueError(f"Invalid min_group_passes {raw!r}; expected integer >= 1")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return DEFAULT_MIN_GROUP_PASSES
        try:
            val = int(text)
        except ValueError as exc:
            raise ValueError(f"Invalid min_group_passes {raw!r}; expected integer >= 1") from exc
    else:
        raise ValueError(f"Invalid min_group_passes {raw!r}; expected integer >= 1")
    if val < 1:
        raise ValueError(f"Invalid min_group_passes {raw!r}; expected integer >= 1")
    return val


def parse_reasoning_effort_mix(raw: str | None) -> tuple[tuple[str, float], ...]:
    """Parse ``'low:0.25,medium:0.5,xhigh:0.25'`` into normalized ``((effort, prob), ...)``."""
    text = str(raw or "").strip()
    if not text or text.lower() in ("off", "none"):
        return ()
    entries: list[tuple[str, float]] = []
    seen: set[str] = set()
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid effort_mix entry {item!r}; expected 'effort:weight'")
        eff_raw, w_raw = item.split(":", 1)
        eff = eff_raw.strip().lower()
        if eff not in REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported effort {eff!r} in effort_mix; expected one of {REASONING_EFFORTS}"
            )
        if eff in seen:
            raise ValueError(f"Duplicate effort {eff!r} in effort_mix")
        seen.add(eff)
        w = float(w_raw.strip())
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid weight {w_raw!r} for effort {eff!r}")
        if w > 0.0:
            entries.append((eff, w))
    total = sum(w for _, w in entries)
    if total <= 0.0:
        raise ValueError(f"effort_mix has no positive weights: {raw!r}")
    return tuple((eff, w / total) for eff, w in entries)


def resolve_group_reasoning_effort(
    group_uid: str,
    *,
    explicit_effort: str | None = None,
    default_effort: str = "medium",
    effort_mix: Sequence[tuple[str, float]] = (),
) -> str:
    """Resolve one deterministic reasoning effort for a GRPO group (invariant across retries)."""
    explicit = str(explicit_effort or "").strip().lower()
    if explicit:
        if explicit not in REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported group reasoning_effort {explicit!r}; expected one of {REASONING_EFFORTS}"
            )
        return explicit
    if effort_mix:
        digest = hashlib.sha256(str(group_uid).encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "big") / float(1 << 64)
        acc = 0.0
        for eff, prob in effort_mix:
            acc += float(prob)
            if u < acc:
                return eff
        return effort_mix[-1][0]
    eff = str(default_effort or "medium").strip().lower() or "medium"
    if eff not in REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported default reasoning_effort {eff!r}; expected one of {REASONING_EFFORTS}"
        )
    return eff


def effort_penalty_slope(
    reasoning_effort: str,
    *,
    k0: float = DEFAULT_K0,
    b_min: float = DEFAULT_B_MIN,
    tau: float = DEFAULT_TAU,
) -> float:
    """Compute effort-conditioned penalty slope ``k(b) = k0 * exp(-(b - b_min) / tau)``."""
    eff = str(reasoning_effort or "medium").strip().lower() or "medium"
    b_val = float(EFFORT_SCALAR_B.get(eff, 75.0))
    return float(k0) * math.exp(-(b_val - float(b_min)) / float(tau))


def compute_effective_output_tokens(
    *,
    output_tokens: int | None,
    channel_counts: tuple[int, int, int, int, int] | None = None,
    weights: tuple[float, float, float] = DEFAULT_CHANNEL_WEIGHTS,
) -> float | None:
    """Compute channel-weighted effective token cost ``T_eff``.

    ``channel_counts`` is ``(think, tool, handoff, content, stop)``; when provided and
    consistent with ``output_tokens``, applies ``(w_think, w_tool, w_content)`` with
    ``handoff`` folded into ``content`` and ``stop`` weighted by ``1.0``.
    """
    if output_tokens is None or isinstance(output_tokens, bool) or int(output_tokens) <= 0:
        return None
    ep_out = int(output_tokens)
    if channel_counts is not None and sum(channel_counts) == ep_out:
        c_think, c_tool, c_handoff, c_content, c_stop = channel_counts
        w_think, w_tool, w_content = weights
        return (
            float(w_think) * float(c_think)
            + float(w_tool) * float(c_tool)
            + float(w_content) * float(c_content + c_handoff)
            + 1.0 * float(c_stop)
        )
    return float(ep_out)


def _extract_channel_counts(ri: Mapping[str, Any]) -> tuple[int, int, int, int, int] | None:
    """Extract ``(think, tool, handoff, content, stop)`` counts from flat keys or nested ``channel_tokens``."""
    flat_keys = ("think_tokens", "tool_tokens", "handoff_tokens", "content_tokens", "stop_tokens")
    if all(k in ri for k in flat_keys):
        raw_vals = [ri[k] for k in flat_keys]
    elif isinstance(ch := ri.get("channel_tokens"), Mapping):
        short_keys = ("think", "tool", "handoff", "content", "stop")
        if not all(k in ch for k in short_keys):
            return None
        raw_vals = [ch[k] for k in short_keys]
    else:
        return None
    out: list[int] = []
    for v in raw_vals:
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            return None
        out.append(v)
    return (out[0], out[1], out[2], out[3], out[4])


def _is_binary_task(task_id: str) -> bool:
    if not task_id:
        return True
    canon_task, family = infer_task_and_family(variant=task_id, data_source=task_id)
    canon_l = str(canon_task or "").strip().lower()
    raw_l = str(task_id or "").strip().lower()
    if (
        family in _NON_BINARY_FAMILIES
        or canon_l in _NON_BINARY_FAMILIES
        or "obstacle_wipe" in raw_l
        or "obstaclewipe" in raw_l
    ):
        return False
    return not family or family in _BINARY_FAMILIES


def apply_group_length_regularization(
    trajs: Sequence[SparseTrajectoryInput],
    records: Sequence[dict[str, Any]],
    *,
    mode: str = "pass_only",
    weights: tuple[float, float, float] | None = None,
    min_group_passes: int | None = None,
    c_max: float = DEFAULT_C_MAX,
    k0: float = DEFAULT_K0,
    b_min: float = DEFAULT_B_MIN,
    tau: float = DEFAULT_TAU,
) -> tuple[list[SparseTrajectoryInput], list[dict[str, Any]]]:
    """Apply pass-only, effort-conditioned, channel-weighted group length regularization.

    Idempotent across re-scoring calls and consistent across all compaction chains sharing
    an ``episode_idx``.
    """
    default_mode = parse_length_reg_mode(mode)
    has_explicit_ep = any(t.episode_idx is not None for t in trajs)

    # Pass 1: collect eligible binary episodes and online passing-set T_eff values.
    eligible_info: dict[int, dict[str, Any]] = {}
    passing_t_eff: list[float] = []
    for idx, rec in enumerate(records):
        ri = rec.get("reward_info") if isinstance(rec.get("reward_info"), Mapping) else {}
        is_inf = float(rec.get("is_infra", ri.get("is_infra", 0.0))) >= 0.5
        if is_inf:
            continue
        task_id = str(ri.get("task_id") or ri.get("variant") or "")
        eligible_flag = ri.get("length_reg_eligible")
        if eligible_flag is not None and not bool(eligible_flag):
            continue
        if not _is_binary_task(task_id):
            continue

        rec_mode = parse_length_reg_mode(ri.get("length_reg_mode") or default_mode)
        rec_weights = (
            parse_channel_weights(weights)
            if weights is not None
            else parse_channel_weights(ri.get("length_reg_channel_weights"))
        )
        rec_min_passes = (
            parse_min_group_passes(min_group_passes)
            if min_group_passes is not None
            else parse_min_group_passes(ri.get("length_reg_min_group_passes"))
        )
        eff = str(ri.get("reasoning_effort") or rec.get("reasoning_effort") or "medium").strip().lower() or "medium"

        raw_v_obj = ri.get("verifier_reward")
        if raw_v_obj is None:
            raw_v_obj = rec.get("reward", ri.get("reward", 0.0))
        raw_v = float(raw_v_obj)

        raw_out = ri.get("episode_output_tokens")
        if isinstance(raw_out, bool) or not isinstance(raw_out, (int, float)) or int(raw_out) <= 0:
            ep_out_int: int | None = None
        else:
            ep_out_int = int(raw_out)

        t_eff = compute_effective_output_tokens(
            output_tokens=ep_out_int,
            channel_counts=_extract_channel_counts(ri),
            weights=rec_weights,
        )
        if raw_v >= 0.5 and t_eff is not None:
            passing_t_eff.append(t_eff)

        ep_val = rec.get("episode_idx", rec.get("sample_index")) if has_explicit_ep else idx
        ep_key = int(ep_val) if ep_val is not None else idx
        eligible_info[idx] = {
            "ep_key": ep_key,
            "mode": rec_mode,
            "weights": rec_weights,
            "min_group_passes": rec_min_passes,
            "eff": eff,
            "raw_v": raw_v,
            "t_eff": t_eff,
        }

    group_pass_count = len(passing_t_eff)
    median_ref: float | None = max(1.0, float(statistics.median(passing_t_eff))) if passing_t_eff else None

    # Pass 2: score each eligible episode and collect updated train_reward per episode_idx.
    new_records: list[dict[str, Any]] = []
    train_reward_by_ep: dict[int, float] = {}
    for idx, rec in enumerate(records):
        info = eligible_info.get(idx)
        if info is None:
            new_records.append(rec)
            continue

        rec_mode = info["mode"]
        rec_weights = info["weights"]
        rec_min_passes = info["min_group_passes"]
        eff = info["eff"]
        raw_v = info["raw_v"]
        t_eff = info["t_eff"]

        shaped_r: float | None
        train_r: float
        gate_active = False
        ref_tokens: float | None = None
        k_b_val: float | None = None

        if raw_v < 0.5:
            shaped_r = 0.0
            train_r = 0.0 if rec_mode == "pass_only" else raw_v
        elif t_eff is None:
            # Fail closed on missing/incomplete token accounting even when below min_group_passes.
            shaped_r = None
            train_r = round(1.0 - float(c_max), 6) if rec_mode == "pass_only" else raw_v
        elif group_pass_count < rec_min_passes:
            shaped_r = 1.0
            train_r = 1.0 if rec_mode == "pass_only" else raw_v
        else:
            assert median_ref is not None
            k_b = effort_penalty_slope(eff, k0=k0, b_min=b_min, tau=tau)
            deduction = min(float(c_max), k_b * t_eff / median_ref)
            shaped_r = round(1.0 - deduction, 6)
            train_r = shaped_r if rec_mode == "pass_only" else raw_v
            gate_active = True
            ref_tokens = round(median_ref, 6)
            k_b_val = round(k_b, 6)

        ri = dict(rec.get("reward_info") or {})
        ri.update(
            verifier_reward=raw_v,
            length_reg_reward=shaped_r,
            train_reward=train_r,
            effective_output_tokens=round(t_eff, 6) if t_eff is not None else None,
            length_reg_channel_weights=[float(rec_weights[0]), float(rec_weights[1]), float(rec_weights[2])],
            length_reg_min_group_passes=int(rec_min_passes),
            length_reg_group_pass_count=group_pass_count,
            length_reg_group_ref_tokens=ref_tokens,
            length_reg_gate_active=gate_active,
            length_reg_c_max=float(c_max),
        )
        if k_b_val is not None:
            ri["length_reg_k_b"] = k_b_val

        new_records.append({**rec, "reward_info": ri})
        train_reward_by_ep[info["ep_key"]] = train_r

    # Pass 3: update all non-infra SparseTrajectoryInput chains belonging to each episode_idx.
    new_trajs: list[SparseTrajectoryInput] = []
    for t_idx, traj in enumerate(trajs):
        t_ep = int(traj.episode_idx) if has_explicit_ep and traj.episode_idx is not None else t_idx
        if float(traj.is_infra) < 0.5 and t_ep in train_reward_by_ep:
            new_trajs.append(dataclasses.replace(traj, reward=train_reward_by_ep[t_ep]))
        else:
            new_trajs.append(traj)

    return new_trajs, new_records
