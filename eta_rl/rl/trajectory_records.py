"""Trajectory result records and the sparse int32+fp16 top-K codec."""

from __future__ import annotations

import json
import math
import os
import struct
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:  # pragma: no cover - lightweight 0-GPU CPU bridges do not require torch
    torch = None  # type: ignore[assignment]
    safetensors_load_file = None  # type: ignore[assignment]
    safetensors_save_file = None  # type: ignore[assignment]

from eta_rl.contracts.episode_summary import _extract_episode_record
from eta_rl.contracts.health import episode_task_health
from eta_rl.contracts.stats import is_infra_episode
from eta_rl.contracts.fs import atomic_write_file, compute_sha256_file


DEFAULT_TOPK = 32
_MASK_FIELDS = ("response_mask", "tool_call_error_mask", "repetition_mask")


class BusError(RuntimeError):
    """Base error for trajectory bus operations."""


class CodecAlignmentError(BusError):
    """Raised when sparse top-K packing detects misaligned or malformed tensors."""


@dataclass(frozen=True)
class GroupClassification:
    """Rollout-side group gradient signal classification (ReplayBuffer parity)."""

    status: str  # "mid" | "all0" | "all1" | "all_const" | "all_infra"
    valid_count: int
    total_count: int
    shared_metric: float | None
    keep_tensors: bool


def classify_group(
    rewards: Sequence[float],
    is_infra: Sequence[float] | None = None,
) -> GroupClassification:
    """Classify a rollout group identically to ``ReplayBuffer._classify_group``.

    Non-infra trajectories are those with ``is_infra < 0.5``, finite reward, and
    ``reward != -999.0``. ``<= 1`` valid entries or zero variance carry no
    within-group contrast and are filtered from heavy tensor storage while
    preserving audit logs.
    """
    infra_flags = [0.0] * len(rewards) if is_infra is None else [float(x) for x in is_infra]
    if len(infra_flags) != len(rewards):
        raise ValueError(
            f"rewards length ({len(rewards)}) != is_infra length ({len(infra_flags)})"
        )
    valid = [
        float(r)
        for r, inf in zip(rewards, infra_flags)
        if math.isfinite(inf) and inf < 0.5 and math.isfinite(float(r)) and float(r) != -999.0
    ]
    total = len(rewards)
    if not valid:
        return GroupClassification(
            status="all_infra",
            valid_count=0,
            total_count=total,
            shared_metric=0.0,
            keep_tensors=False,
        )
    if len(valid) == 1 or max(valid) == min(valid):
        val = float(valid[0])
        if val <= 0.0:
            status = "all0"
        elif val >= 1.0:
            status = "all1"
        else:
            status = "all_const"
        return GroupClassification(
            status=status,
            valid_count=len(valid),
            total_count=total,
            shared_metric=val,
            keep_tensors=False,
        )
    return GroupClassification(
        status="mid",
        valid_count=len(valid),
        total_count=total,
        shared_metric=None,
        keep_tensors=True,
    )


@dataclass(frozen=True)
class SparseTrajectoryInput:
    """Single trajectory payload prior to sparse ``int32+fp16`` group packing."""

    prompt_ids: Sequence[int]
    response_ids: Sequence[int]
    response_mask: Sequence[int]
    rollout_log_probs: Sequence[float]
    topk_ids: np.ndarray | torch.Tensor
    topk_log_probs: np.ndarray | torch.Tensor
    tool_call_error_mask: Sequence[int] | None = None
    repetition_mask: Sequence[int] | None = None
    reward: float = 0.0
    is_infra: float = 0.0
    harness: str = "pi"
    multi_modal_bytes: bytes = b""
    episode_idx: int | None = None
    chain_idx: int = 0


@dataclass(frozen=True)
class UnpackedTrajectory:
    """Reconstructed dense per-trajectory tensors after sparse safetensors decode."""

    prompt_ids: torch.Tensor            # int32 [P]
    response_ids: torch.Tensor          # int32 [R]
    response_mask: torch.Tensor         # uint8 [R]
    tool_call_error_mask: torch.Tensor  # uint8 [R]
    repetition_mask: torch.Tensor       # uint8 [R]
    rollout_log_probs: torch.Tensor     # float32 [R]
    topk_ids: torch.Tensor              # int32 [R, K]
    topk_log_probs: torch.Tensor        # archive dtype [R, K] (FP16 or legacy BF16)
    lm_positions_nnz: torch.Tensor      # int32 [nnz], each = prompt_len - 1 + resp_idx
    nnz_resp_indices: torch.Tensor      # int32 [nnz]
    multi_modal_bytes: bytes
    episode_idx: int = 0
    chain_idx: int = 0


def _canonical_is_infra(reward: float, is_infra: float) -> float:
    return 1.0 if is_infra_episode(reward, is_infra) else 0.0


def _resolve_episode_indices(trajectories: Sequence[SparseTrajectoryInput]) -> list[int]:
    """Resolve explicit ``episode_idx`` or default 1:1 row indices for legacy callers."""
    has_explicit = [t.episode_idx is not None for t in trajectories]
    if any(has_explicit) and not all(has_explicit):
        raise CodecAlignmentError("Cannot mix explicit and implicit episode_idx within one group")
    if not any(has_explicit):
        return list(range(len(trajectories)))
    out: list[int] = []
    for idx, t in enumerate(trajectories):
        ep = int(t.episode_idx)  # type: ignore[arg-type]
        if ep < 0:
            raise CodecAlignmentError(f"traj[{idx}].episode_idx must be >= 0, got {ep}")
        if int(t.chain_idx) < 0:
            raise CodecAlignmentError(f"traj[{idx}].chain_idx must be >= 0, got {t.chain_idx}")
        out.append(ep)
    return out


def _episode_timed_out(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    if "timed_out" in rec and rec["timed_out"] is not None:
        return bool(rec["timed_out"])
    if "timeout" in rec and rec["timeout"] is not None:
        return bool(rec["timeout"])
    ri = rec.get("reward_info") if isinstance(rec.get("reward_info"), dict) else {}
    verdict = ri.get("verdict_report") if isinstance(ri.get("verdict_report"), dict) else {}
    term = str(
        ri.get("termination_reason")
        or rec.get("termination_kind")
        or rec.get("termination_reason")
        or ""
    ).strip().lower()
    return bool(
        ri.get("timed_out")
        or ri.get("timeout")
        or ri.get("timed_out_before_first_response")
        or verdict.get("timed_out")
        or verdict.get("timed_out_before_first_response")
        or rec.get("agent_status") == "agent_timeout"
        or term in ("timeout", "timed_out", "agent_timeout", "run_timeout")
    )


def _align_records_to_episodes(
    episode_records: Sequence[dict[str, Any]],
    unique_eps: Sequence[int],
) -> list[dict[str, Any] | None]:
    """Align heterogeneous episode records (``episode_idx``/``sample_index``/``ep`` or positional) to ``unique_eps``."""
    by_ep: dict[int, dict[str, Any]] = {}
    positional: list[dict[str, Any]] = []
    for rec in episode_records:
        if not isinstance(rec, dict):
            continue
        raw_ep = rec.get("episode_idx", rec.get("sample_index", rec.get("ep")))
        if raw_ep is not None:
            try:
                by_ep.setdefault(int(raw_ep), rec)
                continue
            except (TypeError, ValueError):
                pass
        positional.append(rec)
    rest = iter(positional)
    return [by_ep[int(e)] if int(e) in by_ep else next(rest, None) for e in unique_eps]


def _extract_stats_episode_metadata(
    episode_records: Sequence[dict[str, Any]],
    unique_eps: Sequence[int],
    *,
    lease_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract per-episode ``timeouts`` and group ``data_source`` / ``variant`` for ``stats/``."""
    timeouts: list[bool] | None = None
    criteria_exposed: list[bool | None] | None = None
    health_episodes = []
    if episode_records:
        timeouts = []
        criteria_exposed = []
        for ep_idx, rec in zip(unique_eps, _align_records_to_episodes(episode_records, unique_eps), strict=True):
            timeouts.append(_episode_timed_out(rec))
            if rec is None:
                criteria_exposed.append(None)
                continue
            ri = rec.get("reward_info")
            raw_ce = ri.get("success_criteria_exposed") if isinstance(ri, dict) else None
            criteria_exposed.append(bool(raw_ce) if isinstance(raw_ce, bool) else None)
            if "reward" in rec or (isinstance(ri, dict) and "reward" in ri):
                ep = _extract_episode_record(ep_path="", session=rec, traj={}, step_pv=0, fallback_rec=rec)
                health_episodes.append({**ep, "timeout": timeouts[-1], "episode_id": ep["episode_id"] or str(ep_idx)})

    data_source = ""
    variant = ""
    for rec in episode_records:
        if not isinstance(rec, dict):
            continue
        ri = rec.get("reward_info") if isinstance(rec.get("reward_info"), dict) else {}
        verdict = ri.get("verdict_report") if isinstance(ri.get("verdict_report"), dict) else {}
        if not data_source:
            cand_ds = str(ri.get("data_source") or rec.get("data_source") or "").strip()
            if cand_ds and cand_ds not in ("noray", "unknown"):
                data_source = cand_ds
        if not variant:
            cand_var = str(
                ri.get("variant")
                or rec.get("variant")
                or verdict.get("variant")
                or ri.get("task_type")
                or ""
            ).strip()
            if cand_var:
                variant = cand_var
        if data_source and variant:
            break

    if isinstance(lease_payload, dict):
        if not data_source:
            data_source = str(lease_payload.get("data_source") or "").strip()
        if not variant:
            variant = str(lease_payload.get("variant") or "").strip()
        if (not data_source or not variant) and isinstance(lease_payload.get("episodes"), list):
            for ep_spec in lease_payload["episodes"]:
                if not isinstance(ep_spec, dict):
                    continue
                ep_task = ep_spec.get("task") if isinstance(ep_spec.get("task"), dict) else {}
                tools_task = (
                    (ep_spec.get("tools_kwargs") or {}).get("task")
                    if isinstance(ep_spec.get("tools_kwargs"), dict)
                    else {}
                )
                if not isinstance(tools_task, dict):
                    tools_task = {}
                if not data_source:
                    data_source = str(
                        ep_spec.get("data_source")
                        or ep_task.get("data_source")
                        or tools_task.get("data_source")
                        or ""
                    ).strip()
                if not variant:
                    variant = str(
                        ep_spec.get("variant")
                        or ep_task.get("variant")
                        or tools_task.get("variant")
                        or ep_task.get("task_type")
                        or tools_task.get("task_type")
                        or ""
                    ).strip()
                if data_source and variant:
                    break

    if not data_source:
        for rec in episode_records:
            if isinstance(rec, dict) and rec.get("data_source"):
                data_source = str(rec["data_source"]).strip()
                break

    meta: dict[str, Any] = {
        "data_source": data_source,
        "variant": variant,
        "release_sha": os.environ.get("ETA_RELEASE_SHA", "").strip(),
    }
    if isinstance(lease_payload, dict):
        for ts_key in ("claimed_at", "dispatched_at"):
            if lease_payload.get(ts_key) is not None:
                meta[ts_key] = lease_payload[ts_key]
    if timeouts is not None:
        meta["timeouts"] = timeouts
    if criteria_exposed is not None and any(v is not None for v in criteria_exposed):
        meta["success_criteria_exposed"] = criteria_exposed
    health = episode_task_health(health_episodes)
    health.pop("witness_path")
    health.update(timeout=sum(timeouts or ()), sf_known=health["sf_known"] and len(health_episodes) == len(unique_eps))
    meta["task_health"] = health
    return meta


def _extract_episode_level_outcomes(
    trajectories: Sequence[SparseTrajectoryInput],
) -> tuple[list[int], list[int], list[float], list[float], dict[int, list[SparseTrajectoryInput]]]:
    """Group trajectories by ``episode_idx`` and verify consistent episode-level reward/is_infra."""
    ep_indices = _resolve_episode_indices(trajectories)
    grouped: dict[int, list[SparseTrajectoryInput]] = {}
    unique_eps: list[int] = []
    for ep_idx, traj in zip(ep_indices, trajectories, strict=True):
        if ep_idx not in grouped:
            grouped[ep_idx] = []
            unique_eps.append(ep_idx)
        grouped[ep_idx].append(traj)

    episode_rewards: list[float] = []
    episode_is_infra: list[float] = []
    for ep_idx in unique_eps:
        chains = grouped[ep_idx]
        inf_flags = [_canonical_is_infra(c.reward, c.is_infra) for c in chains]
        if len(set(inf_flags)) > 1:
            raise CodecAlignmentError(
                f"Inconsistent is_infra flags across chains of episode_idx={ep_idx}: {inf_flags}"
            )
        ep_inf = inf_flags[0]
        if ep_inf < 0.5:
            r0 = float(chains[0].reward)
            for c in chains[1:]:
                if float(c.reward) != r0:
                    raise CodecAlignmentError(
                        f"Inconsistent rewards across chains of episode_idx={ep_idx}: "
                        f"{[float(x.reward) for x in chains]}"
                    )
            ep_rew = r0
        else:
            r0 = float(chains[0].reward)
            ep_rew = r0 if math.isfinite(r0) else -999.0
        episode_rewards.append(ep_rew)
        episode_is_infra.append(ep_inf)

    return ep_indices, unique_eps, episode_rewards, episode_is_infra, grouped


def _classify_train_and_raw_outcomes(
    episode_records: Sequence[dict[str, Any]],
    unique_eps: Sequence[int],
    train_rewards: Sequence[float],
    is_infra: Sequence[float],
) -> tuple[list[float], GroupClassification]:
    """Recover per-episode raw verifier rewards aligned to ``unique_eps`` and require both raw and train contrast for admission."""
    aligned = _align_records_to_episodes(episode_records, unique_eps)
    raw_rewards: list[float] = []
    for rec, t_rew, inf in zip(aligned, train_rewards, is_infra, strict=True):
        if float(inf) >= 0.5 or not isinstance(rec, dict):
            raw_rewards.append(float(t_rew))
            continue
        ri = rec.get("reward_info") if isinstance(rec.get("reward_info"), dict) else {}
        raw_v = ri.get("verifier_reward")
        if raw_v is None:
            raw_v = rec.get("reward", ri.get("reward"))
        try:
            raw_rewards.append(float(t_rew) if raw_v is None else float(raw_v))
        except (TypeError, ValueError):
            raw_rewards.append(float(t_rew))
    raw_cls = classify_group(raw_rewards, is_infra)
    if not raw_cls.keep_tensors:
        return raw_rewards, raw_cls
    return raw_rewards, replace(raw_cls, keep_tensors=classify_group(train_rewards, is_infra).keep_tensors)


def _build_audit_jsonl(
    episode_records: Sequence[dict[str, Any]],
    *,
    group_uid: str,
    attempt: int,
    policy_epoch: int,
    policy_version: int,
    classification: str,
) -> bytes:
    lines = [
        json.dumps(
            {
                **rec,
                "group_uid": group_uid,
                "attempt": attempt,
                "policy_epoch": policy_epoch,
                "policy_version": policy_version,
                "classification": classification,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        for rec in episode_records
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def read_safetensors_total_seq_tokens(path: str | Path) -> int | None:
    """Read total sequence tokens (prompt + response) from a safetensors header without loading tensors."""
    try:
        with open(path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
        p_len = int((hdr.get("prompt_ids") or {}).get("shape", [0])[0])
        r_len = int((hdr.get("response_ids") or {}).get("shape", [0])[0])
        tot = p_len + r_len
        return tot if tot > 0 else None
    except Exception:
        return None


def apply_legacy_token_byte_size(control_dir: Path, rec: dict[str, Any]) -> None:
    """When opt-in ``legacy_token_byte_size.json`` exists, set bus ``byte_size`` to ``total_seq_tokens``."""
    toks = int(rec.get("total_seq_tokens") or 0)
    if toks > 0 and (control_dir / "legacy_token_byte_size.json").is_file():
        rec.setdefault("file_byte_size", int(rec.get("byte_size") or 0))
        rec["byte_size"] = toks


def _build_ready_index(
    trajectories: Sequence[SparseTrajectoryInput],
    episode_indices: list[int],
    episode_rewards: Sequence[float],
    episode_is_infra: Sequence[float],
    *,
    episode_records: Sequence[dict[str, Any]] = (),
    group_uid: str,
    attempt: int,
    owner_node_id: str,
    policy_epoch: int,
    policy_version: int,
    payload_path: str,
    payload_sha256: str,
    byte_size: int,
) -> dict[str, Any]:
    """Build the index for the sanitized trajectories written to the ready payload."""
    total_seq_tokens = sum(
        int(torch.as_tensor(t.prompt_ids).numel()) + int(torch.as_tensor(t.response_ids).numel())
        for t in trajectories
    )
    infos = (rec.get("reward_info") for rec in episode_records)
    stamps = {(ri.get("config_gen", 0), ri.get("config_digest", "")) if isinstance(ri, dict) else (0, "") for ri in infos}
    if len(stamps) > 1:
        raise ValueError(f"Mixed config generations within group {group_uid}: {stamps}")
    gen, digest = next(iter(stamps), (0, ""))
    return {
        **({"config_gen": gen, "config_digest": digest} if gen > 0 else {}),
        "schema_version": 2,
        "group_uid": group_uid,
        "attempt": attempt,
        "owner_node_id": owner_node_id,
        "policy_epoch": policy_epoch,
        "policy_version": policy_version,
        "payload_path": payload_path,
        "payload_sha256": payload_sha256,
        "byte_size": byte_size,
        "total_seq_tokens": total_seq_tokens,
        "num_episodes": len(episode_rewards),
        "num_trajectories": len(trajectories),
        "episode_rewards": [float(r) for r in episode_rewards],
        "episode_is_infra": [float(x) for x in episode_is_infra],
        "episode_indices": episode_indices,
        "chain_indices": [int(t.chain_idx) for t in trajectories],
        "harnesses": [t.harness for t in trajectories],
        "rewards": [float(t.reward) for t in trajectories],
        "is_infra": [float(t.is_infra) for t in trajectories],
        "created_at": time.time(),
    }


def _extract_record_harnesses(episode_records: Sequence[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for rec in episode_records:
        ep = rec.get("eval_episode") if isinstance(rec.get("eval_episode"), dict) else rec
        out.append(str(ep.get("harness") or ep.get("runner_name") or rec.get("harness") or rec.get("runner_name") or ""))
    return out


def _eval_stats_outcomes(episode_records: Sequence[dict[str, Any]]) -> tuple:
    episodes = [record.get("eval_episode") or record for record in episode_records]
    indices = [int(ep.get("episode_idx", i)) for i, ep in enumerate(episodes)]
    rewards = [float(ep.get("verifier_reward", ep.get("reward", 0.0))) for ep in episodes]
    infra = [float(ep.get("is_infra", 0.0)) for ep in episodes]
    return indices, rewards, infra, replace(classify_group(rewards, infra), keep_tensors=False)


def _build_stats_record(
    trajectories: Sequence[SparseTrajectoryInput],
    episode_indices: list[int],
    episode_rewards: Sequence[float],
    episode_is_infra: Sequence[float],
    *,
    group_uid: str,
    attempt: int,
    owner_node_id: str,
    slot_id: int,
    policy_epoch: int,
    policy_version: int,
    classification: GroupClassification,
    episode_metadata: dict[str, Any],
    train_rewards: Sequence[float] | None = None,
    eval_episodes: list[dict] | None = None,
    episode_harnesses: Sequence[str] | None = None,
    worker_precision: str = "",
    policy_digest: str = "",
) -> dict[str, Any]:
    """Summarize the original episodes and trajectory rows for stats readers."""
    health = episode_metadata["task_health"]
    if not health["sf_known"]:
        health.update(valid=classification.valid_count, passed=sum(
            r >= 1 and not is_infra_episode(r, inf) for r, inf in zip(episode_rewards, episode_is_infra)
        ))
    rec: dict[str, Any] = {
        "group_uid": group_uid,
        "attempt": attempt,
        "node_id": owner_node_id,
        "slot_id": int(slot_id),
        "policy_epoch": policy_epoch,
        "policy_version": policy_version,
        "status": classification.status,
        "valid_count": classification.valid_count,
        "total_count": classification.total_count,
        "num_episodes": len(episode_rewards),
        "num_trajectories": len(trajectories),
        "rewards": [float(r) for r in episode_rewards],
        "is_infra": [float(x) for x in episode_is_infra],
        "trajectory_rewards": [float(t.reward) for t in trajectories],
        "trajectory_is_infra": [_canonical_is_infra(t.reward, t.is_infra) for t in trajectories],
        "episode_indices": episode_indices,
        "harnesses": [t.harness for t in trajectories] or ([str(h) for h in episode_harnesses] if episode_harnesses else []),
        **episode_metadata,
        "recorded_at": time.time(),
    }
    if eval_episodes is not None:
        rec["episodes"] = eval_episodes
        if eval_episodes:
            rec.update({field: eval_episodes[0][field]
                        for field in ("run_id", "plan_sha256", "checkpoint_digest", "release_sha", "mode")})
            rec["harnesses"] = [ep["harness"] for ep in eval_episodes]
    if train_rewards is not None and [float(r) for r in train_rewards] != rec["rewards"]:
        rec["train_rewards"] = [float(r) for r in train_rewards]
    if worker_precision:
        rec["worker_precision"] = str(worker_precision)
    if policy_digest:
        rec["policy_digest"] = str(policy_digest)
    return rec


def _infer_group_topk(trajectories: Sequence[SparseTrajectoryInput]) -> int:
    for t in trajectories:
        tk = t.topk_ids
        if hasattr(tk, "ndim"):
            if int(tk.ndim) == 2 and int(tk.shape[1]) > 0:
                return int(tk.shape[1])
        else:
            arr = np.asarray(tk)
            if arr.ndim == 2 and arr.shape[1] > 0:
                return int(arr.shape[1])
    return DEFAULT_TOPK


def _sanitize_mixed_trajectories(
    trajectories: Sequence[SparseTrajectoryInput],
) -> list[SparseTrajectoryInput]:
    """Zero-mask ``is_infra`` / ``-999`` trajectories (all-or-nothing per ``episode_idx``)."""
    ep_indices = _resolve_episode_indices(trajectories)
    bad_eps: set[int] = set()
    for ep_idx, t in zip(ep_indices, trajectories, strict=True):
        if _canonical_is_infra(t.reward, t.is_infra) >= 0.5:
            bad_eps.add(ep_idx)

    k_dim = _infer_group_topk(trajectories) if bad_eps else DEFAULT_TOPK
    out: list[SparseTrajectoryInput] = []
    for ep_idx, t in zip(ep_indices, trajectories, strict=True):
        if ep_idx in bad_eps:
            r_len = len(t.response_ids)
            out.append(
                SparseTrajectoryInput(
                    prompt_ids=t.prompt_ids,
                    response_ids=t.response_ids,
                    response_mask=[0] * r_len,
                    tool_call_error_mask=[0] * r_len if t.tool_call_error_mask is not None else None,
                    repetition_mask=[0] * r_len if t.repetition_mask is not None else None,
                    rollout_log_probs=[0.0] * r_len,
                    topk_ids=np.zeros((0, k_dim), dtype=np.int32),
                    topk_log_probs=np.zeros((0, k_dim), dtype=np.float32),
                    reward=t.reward,
                    is_infra=1.0,
                    harness=t.harness,
                    multi_modal_bytes=t.multi_modal_bytes,
                    episode_idx=t.episode_idx,
                    chain_idx=t.chain_idx,
                )
            )
        else:
            out.append(replace(t, is_infra=0.0))
    return out


def _as_int32_1d(seq: Sequence[int] | np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(seq, torch.Tensor):
        if seq.ndim != 1:
            raise CodecAlignmentError(f"{name} must be 1D, got shape {tuple(seq.shape)}")
        if seq.is_floating_point() or seq.dtype == torch.bool:
            raise CodecAlignmentError(f"{name} must be integer tensor, got {seq.dtype}")
        return seq.to(dtype=torch.int32).contiguous()
    arr = np.asarray(seq)
    if arr.ndim != 1:
        raise CodecAlignmentError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        return torch.zeros(0, dtype=torch.int32)
    if arr.dtype == object or arr.dtype.kind not in ("i", "u"):
        raise CodecAlignmentError(f"{name} must contain integer token IDs, got dtype={arr.dtype}")
    return torch.from_numpy(arr.astype(np.int32, copy=False)).contiguous()


def _as_uint8_mask(seq: Sequence[int] | np.ndarray | torch.Tensor, length: int, name: str) -> np.ndarray:
    if isinstance(seq, torch.Tensor):
        if seq.ndim != 1:
            raise CodecAlignmentError(f"{name} must be 1D, got shape {tuple(seq.shape)}")
        arr = seq.detach().cpu().numpy()
    else:
        arr = np.asarray(seq)
        if arr.ndim != 1:
            raise CodecAlignmentError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.shape[0] != length:
        raise CodecAlignmentError(f"{name} length {arr.shape[0]} != response length {length}")
    if arr.size == 0:
        return np.zeros(0, dtype=np.uint8)
    if arr.dtype == bool:
        return arr.astype(np.uint8)
    if arr.dtype.kind not in ("i", "u"):
        raise CodecAlignmentError(f"{name} must contain binary {{0, 1}} values, got dtype={arr.dtype}")
    if np.any((arr != 0) & (arr != 1)):
        raise CodecAlignmentError(f"{name} contains values outside {{0, 1}} (e.g. negative sentinel)")
    return arr.astype(np.uint8)


def _pack_mask_bits(chunks: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.packbits(np.concatenate(chunks), bitorder="little").copy())


def _unpack_mask_bits(tensors: dict[str, torch.Tensor], key: str, length: int) -> np.ndarray:
    return np.unpackbits(tensors[key].numpy(), bitorder="little")[:length] if length else np.zeros(0, dtype=np.uint8)


def fp16_topk_log_probs(values: torch.Tensor) -> torch.Tensor:
    """Saturate finite negatives in FP32 (BF16 rounds -65504 to -65536). Keep -inf padding."""
    if values.dtype == torch.float16:
        return values
    lp = values.float()
    return torch.where(lp.isneginf(), lp, lp.clamp_min(torch.finfo(torch.float16).min)).half()


def pack_sparse_group_tensors(
    trajectories: Sequence[SparseTrajectoryInput],
    *,
    topk: int = DEFAULT_TOPK,
) -> dict[str, torch.Tensor]:
    """Pack an episode group into sparse ``int32+fp16`` tensors for safetensors.

    Only trainable positions (``response_mask == 1``) store ``rollout_log_probs``,
    ``topk_ids_nnz`` (``int32``), and ``topk_log_probs_nnz`` (``float16``),
    paired with explicit ``lm_positions_nnz = prompt_len - 1 + resp_idx`` checks.
    """
    if not trajectories:
        raise CodecAlignmentError("Cannot pack an empty trajectory group")

    ep_indices = _resolve_episode_indices(trajectories)
    ch_indices = [int(traj.chain_idx) for traj in trajectories]

    prompt_chunks: list[torch.Tensor] = []
    resp_chunks: list[torch.Tensor] = []
    prompt_lens: list[int] = []
    resp_lens: list[int] = []
    nnz_counts: list[int] = []
    mask_chunks: dict[str, list[np.ndarray]] = {name: [] for name in _MASK_FIELDS}
    lp_nnz_chunks: list[torch.Tensor] = []
    topk_ids_nnz_chunks: list[torch.Tensor] = []
    topk_lp_nnz_chunks: list[torch.Tensor] = []
    lm_pos_nnz_chunks: list[torch.Tensor] = []
    resp_idx_nnz_chunks: list[torch.Tensor] = []
    mm_chunks: list[bytes] = []
    mm_lens: list[int] = []

    for idx, traj in enumerate(trajectories):
        p_ids = _as_int32_1d(traj.prompt_ids, f"traj[{idx}].prompt_ids")
        r_ids = _as_int32_1d(traj.response_ids, f"traj[{idx}].response_ids")
        p_len = int(p_ids.numel())
        r_len = int(r_ids.numel())
        if p_len < 1:
            raise CodecAlignmentError(f"traj[{idx}] prompt_ids must be non-empty for prompt_len-1 alignment")

        for name, chunks in mask_chunks.items():
            mask = getattr(traj, name)
            chunks.append(
                np.zeros(r_len, dtype=np.uint8) if mask is None and name != "response_mask"
                else _as_uint8_mask(mask, r_len, f"traj[{idx}].{name}")
            )
        r_mask_np = mask_chunks["response_mask"][-1]

        nnz_idx_np = np.flatnonzero(r_mask_np == 1).astype(np.int32)
        nnz = int(nnz_idx_np.shape[0])

        lp_arr = torch.as_tensor(traj.rollout_log_probs, dtype=torch.float32)
        if lp_arr.ndim != 1 or lp_arr.numel() != r_len:
            raise CodecAlignmentError(
                f"traj[{idx}].rollout_log_probs shape {tuple(lp_arr.shape)} != ({r_len},)"
            )
        tk_ids_t = torch.as_tensor(traj.topk_ids, dtype=torch.int32)
        tk_lp_t = torch.as_tensor(traj.topk_log_probs)

        if tk_ids_t.ndim != 2 or tk_ids_t.shape[1] != topk:
            raise CodecAlignmentError(
                f"traj[{idx}].topk_ids shape {tuple(tk_ids_t.shape)} != (*, {topk})"
            )
        if tk_lp_t.shape != tk_ids_t.shape:
            raise CodecAlignmentError(
                f"traj[{idx}].topk_log_probs shape {tuple(tk_lp_t.shape)} != {tuple(tk_ids_t.shape)}"
            )

        if tk_ids_t.shape[0] == r_len:
            nnz_idx_t = torch.from_numpy(nnz_idx_np).to(dtype=torch.long)
            tk_ids_nnz = tk_ids_t.index_select(0, nnz_idx_t)
            tk_lp_nnz = tk_lp_t.index_select(0, nnz_idx_t)
        elif tk_ids_t.shape[0] == nnz:
            tk_ids_nnz = tk_ids_t
            tk_lp_nnz = tk_lp_t
        else:
            raise CodecAlignmentError(
                f"traj[{idx}].topk_ids rows {tk_ids_t.shape[0]} matches neither R={r_len} nor nnz={nnz}"
            )

        nnz_idx_t = torch.from_numpy(nnz_idx_np).to(dtype=torch.int32)
        lp_nnz = lp_arr.index_select(0, nnz_idx_t.to(dtype=torch.long))
        if int(lp_nnz.numel()) > 0 and not bool(torch.isfinite(lp_nnz).all().item()):
            raise ValueError(
                f"traj[{idx}] (episode_idx={traj.episode_idx}) contains non-finite active rollout_log_probs"
            )
        tk_lp_nnz = fp16_topk_log_probs(tk_lp_nnz)
        # Validate after rounding so even positive overflow is rejected.
        if int(tk_lp_nnz.numel()) > 0 and bool((torch.isnan(tk_lp_nnz) | torch.isposinf(tk_lp_nnz)).any().item()):
            raise ValueError(
                f"traj[{idx}] (episode_idx={traj.episode_idx}) contains NaN/+inf active topk_log_probs"
            )
        lm_pos_nnz = (p_len - 1) + nnz_idx_t

        prompt_chunks.append(p_ids)
        resp_chunks.append(r_ids)
        prompt_lens.append(p_len)
        resp_lens.append(r_len)
        nnz_counts.append(nnz)
        lp_nnz_chunks.append(lp_nnz)
        topk_ids_nnz_chunks.append(tk_ids_nnz.contiguous())
        topk_lp_nnz_chunks.append(tk_lp_nnz.contiguous())
        lm_pos_nnz_chunks.append(lm_pos_nnz)
        resp_idx_nnz_chunks.append(nnz_idx_t)
        mm_bytes = bytes(traj.multi_modal_bytes)
        mm_chunks.append(mm_bytes)
        mm_lens.append(len(mm_bytes))

    mm_joined = b"".join(mm_chunks)
    mm_tensor = (
        torch.frombuffer(bytearray(mm_joined), dtype=torch.uint8).clone()
        if mm_joined
        else torch.zeros(0, dtype=torch.uint8)
    )
    total_nnz = sum(nnz_counts)

    return {
        "meta_topk": torch.tensor([topk], dtype=torch.int32),
        "prompt_ids": torch.cat(prompt_chunks),
        "response_ids": torch.cat(resp_chunks) if sum(resp_lens) > 0 else torch.zeros(0, dtype=torch.int32),
        "prompt_lens": torch.tensor(prompt_lens, dtype=torch.int32),
        "response_lens": torch.tensor(resp_lens, dtype=torch.int32),
        "nnz_counts": torch.tensor(nnz_counts, dtype=torch.int32),
        **{f"{name}_bits": _pack_mask_bits(chunks) for name, chunks in mask_chunks.items()},
        "rollout_log_probs_nnz": torch.cat(lp_nnz_chunks) if total_nnz > 0 else torch.zeros(0, dtype=torch.float32),
        "topk_ids_nnz": torch.cat(topk_ids_nnz_chunks, dim=0) if total_nnz > 0 else torch.zeros((0, topk), dtype=torch.int32),
        "topk_log_probs_nnz": torch.cat(topk_lp_nnz_chunks, dim=0) if total_nnz > 0 else torch.zeros((0, topk), dtype=torch.float16),
        "lm_positions_nnz": torch.cat(lm_pos_nnz_chunks) if total_nnz > 0 else torch.zeros(0, dtype=torch.int32),
        "resp_indices_nnz": torch.cat(resp_idx_nnz_chunks) if total_nnz > 0 else torch.zeros(0, dtype=torch.int32),
        "multi_modal_bytes": mm_tensor,
        "multi_modal_lens": torch.tensor(mm_lens, dtype=torch.int32),
        "episode_indices": torch.tensor(ep_indices, dtype=torch.int32),
        "chain_indices": torch.tensor(ch_indices, dtype=torch.int32),
    }


def unpack_sparse_group_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    strict_finite: bool = False,
) -> list[UnpackedTrajectory]:
    """Decode sparse group tensors and verify ``prompt_len - 1 + resp_idx`` alignment."""
    topk = int(tensors["meta_topk"].item())
    prompt_lens = [int(x) for x in tensors["prompt_lens"].tolist()]
    resp_lens = [int(x) for x in tensors["response_lens"].tolist()]
    nnz_counts = [int(x) for x in tensors["nnz_counts"].tolist()]
    mm_lens = [int(x) for x in tensors["multi_modal_lens"].tolist()]
    n_rows = len(prompt_lens)
    if not (len(resp_lens) == len(nnz_counts) == len(mm_lens) == n_rows):
        raise CodecAlignmentError(
            "Mismatched row counts across prompt_lens/response_lens/nnz_counts/multi_modal_lens"
        )

    if "episode_indices" in tensors:
        ep_indices = [int(x) for x in tensors["episode_indices"].tolist()]
        if len(ep_indices) != n_rows:
            raise CodecAlignmentError(
                f"episode_indices length ({len(ep_indices)}) != row count ({n_rows})"
            )
    else:
        # Backward-compatible default for safetensors without episode_indices.
        ep_indices = list(range(n_rows))

    if "chain_indices" in tensors:
        ch_indices = [int(x) for x in tensors["chain_indices"].tolist()]
        if len(ch_indices) != n_rows:
            raise CodecAlignmentError(
                f"chain_indices length ({len(ch_indices)}) != row count ({n_rows})"
            )
    else:
        ch_indices = [0] * n_rows

    if any(p < 1 for p in prompt_lens):
        raise CodecAlignmentError("prompt_lens must all be >= 1")
    if any(r < 0 for r in resp_lens) or any(n < 0 for n in nnz_counts) or any(m < 0 for m in mm_lens):
        raise CodecAlignmentError("response_lens, nnz_counts, and multi_modal_lens must be >= 0")
    if any(ep < 0 for ep in ep_indices) or any(ch < 0 for ch in ch_indices):
        raise CodecAlignmentError("episode_indices and chain_indices must be >= 0")

    total_prompt = sum(prompt_lens)
    total_resp = sum(resp_lens)
    total_nnz = sum(nnz_counts)
    total_mm = sum(mm_lens)

    resp_mask_flat, err_mask_flat, rep_mask_flat = (
        _unpack_mask_bits(tensors, f"{name}_bits", total_resp) for name in _MASK_FIELDS
    )

    p_all = tensors["prompt_ids"]
    r_all = tensors["response_ids"]
    lp_nnz_all = tensors["rollout_log_probs_nnz"]
    tk_ids_nnz_all = tensors["topk_ids_nnz"]
    tk_lp_nnz_all = tensors["topk_log_probs_nnz"]
    lm_pos_nnz_all = tensors["lm_positions_nnz"]
    r_idx_nnz_all = tensors["resp_indices_nnz"]
    mm_all = tensors["multi_modal_bytes"].numpy().tobytes()

    if int(p_all.numel()) != total_prompt:
        raise CodecAlignmentError(f"prompt_ids length {int(p_all.numel())} != sum(prompt_lens) {total_prompt}")
    if int(r_all.numel()) != total_resp:
        raise CodecAlignmentError(f"response_ids length {int(r_all.numel())} != sum(response_lens) {total_resp}")
    if any(mask.size != total_resp for mask in (resp_mask_flat, err_mask_flat, rep_mask_flat)):
        raise CodecAlignmentError("Bitpacked mask shorter than sum(response_lens)")
    if tk_ids_nnz_all.shape != (total_nnz, topk) or tk_lp_nnz_all.shape != (total_nnz, topk):
        raise CodecAlignmentError(f"Packed top-K tensors must have shape ({total_nnz}, {topk})")
    if not (lp_nnz_all.shape == lm_pos_nnz_all.shape == r_idx_nnz_all.shape == (total_nnz,)):
        raise CodecAlignmentError(f"Packed nnz tensor length mismatch against sum(nnz_counts)={total_nnz}")
    if len(mm_all) != total_mm:
        raise CodecAlignmentError(f"multi_modal_bytes length {len(mm_all)} != sum(multi_modal_lens) {total_mm}")
    if strict_finite:
        if int(lp_nnz_all.numel()) > 0 and not bool(torch.isfinite(lp_nnz_all).all().item()):
            raise ValueError("Unpacked rollout_log_probs_nnz contains non-finite values")
        if int(tk_lp_nnz_all.numel()) > 0 and bool(
            (torch.isnan(tk_lp_nnz_all) | torch.isposinf(tk_lp_nnz_all)).any().item()
        ):
            raise ValueError("Unpacked topk_log_probs_nnz contains NaN/+inf values")

    out: list[UnpackedTrajectory] = []
    p_off = 0
    r_off = 0
    n_off = 0
    mm_off = 0
    for p_len, r_len, nnz, mm_len, ep_idx, ch_idx in zip(
        prompt_lens, resp_lens, nnz_counts, mm_lens, ep_indices, ch_indices, strict=True
    ):
        p_ids = p_all[p_off : p_off + p_len]
        r_ids = r_all[r_off : r_off + r_len]
        r_mask_np = resp_mask_flat[r_off : r_off + r_len]
        err_mask_np = err_mask_flat[r_off : r_off + r_len]
        rep_mask_np = rep_mask_flat[r_off : r_off + r_len]

        expected_idx = np.flatnonzero(r_mask_np == 1).astype(np.int32)
        if int(expected_idx.shape[0]) != nnz:
            raise CodecAlignmentError(
                f"Bitpacked response_mask nnz={expected_idx.shape[0]} != recorded nnz={nnz}"
            )

        r_idx_nnz = r_idx_nnz_all[n_off : n_off + nnz]
        lm_pos_nnz = lm_pos_nnz_all[n_off : n_off + nnz]
        expected_idx_t = torch.from_numpy(expected_idx)
        if not torch.equal(r_idx_nnz, expected_idx_t):
            raise CodecAlignmentError("Unpacked resp_indices_nnz mismatch against response_mask")
        expected_lm_pos = (p_len - 1) + expected_idx_t
        if not torch.equal(lm_pos_nnz, expected_lm_pos):
            raise CodecAlignmentError(
                "lm_positions_nnz violates prompt_len - 1 + resp_idx alignment"
            )

        dense_lp = torch.zeros(r_len, dtype=torch.float32)
        dense_tk_ids = torch.zeros((r_len, topk), dtype=torch.int32)
        # Keep legacy BF16 archives readable without a lossy intermediate cast.
        dense_tk_lp = tk_lp_nnz_all.new_zeros((r_len, topk))
        if nnz > 0:
            idx_long = r_idx_nnz.to(dtype=torch.long)
            dense_lp.index_copy_(0, idx_long, lp_nnz_all[n_off : n_off + nnz])
            dense_tk_ids.index_copy_(0, idx_long, tk_ids_nnz_all[n_off : n_off + nnz])
            dense_tk_lp.index_copy_(0, idx_long, tk_lp_nnz_all[n_off : n_off + nnz])

        out.append(
            UnpackedTrajectory(
                prompt_ids=p_ids,
                response_ids=r_ids,
                response_mask=torch.from_numpy(r_mask_np.copy()),
                tool_call_error_mask=torch.from_numpy(err_mask_np.copy()),
                repetition_mask=torch.from_numpy(rep_mask_np.copy()),
                rollout_log_probs=dense_lp,
                topk_ids=dense_tk_ids,
                topk_log_probs=dense_tk_lp,
                lm_positions_nnz=lm_pos_nnz,
                nnz_resp_indices=r_idx_nnz,
                multi_modal_bytes=mm_all[mm_off : mm_off + mm_len],
                episode_idx=ep_idx,
                chain_idx=ch_idx,
            )
        )
        p_off += p_len
        r_off += r_len
        n_off += nnz
        mm_off += mm_len

    return out


def save_sparse_group_safetensors(
    target: str | Path,
    trajectories: Sequence[SparseTrajectoryInput],
    *,
    topk: int = DEFAULT_TOPK,
) -> tuple[Path, str, int]:
    """Atomically save packed sparse group tensors to *target* safetensors file."""
    path = Path(target)
    tensors = pack_sparse_group_tensors(trajectories, topk=topk)
    atomic_write_file(path, lambda tmp: safetensors_save_file(tensors, str(tmp)))
    return path, compute_sha256_file(path), path.stat().st_size


def load_sparse_group_safetensors(
    path: str | Path,
    *,
    strict_finite: bool = False,
) -> list[UnpackedTrajectory]:
    """Load and verify a sparse group safetensors payload."""
    tensors = safetensors_load_file(str(path), device="cpu")
    return unpack_sparse_group_tensors(tensors, strict_finite=strict_finite)
