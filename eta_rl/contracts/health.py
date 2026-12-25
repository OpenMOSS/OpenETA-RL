"""Pure episode/group task-health summary helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eta_rl.contracts.catalog import bucket_for_uid
from eta_rl.contracts.stats import is_infra_episode

_SF_FIELDS = dict(
    sf="submit_fail",
    sf_bd="sf_believed_done",
    sf_gu="sf_gave_up",
    sf_to="sf_task_only",
    sf_both="sf_both",
    sf_fv="sf_force_veto_only",
    sf_iu="sf_intent_unknown",
)


def normalize_sha8(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    return s[:8] if s else ""


def episode_task_health(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [ep for ep in episodes if not ep.get("is_infra")]
    witness = max(
        valid or episodes or [{}],
        key=lambda ep: (
            bool(ep.get("sf_force_veto_only")),
            bool(ep.get("submit_fail")),
            bool(ep.get("timeout")),
            not ep.get("passed", False),
        ),
    )
    return dict(
        valid=len(valid),
        passed=sum(bool(ep.get("passed")) for ep in valid),
        timeout=sum(bool(ep.get("timeout")) for ep in episodes),
        sf_known=bool(episodes) and all("submit_fail" in ep for ep in valid),
        witness_ep_id=witness.get("episode_id") or "",
        witness_path=witness.get("path") or "",
        **{k: sum(bool(ep.get(field)) for ep in valid) for k, field in _SF_FIELDS.items()},
    )


def stats_task_health(rec: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(health := rec.get("task_health"), dict) and "valid" in health:
        return health
    flags = rec.get("is_infra") or []
    valid = [
        r
        for i, r in enumerate(rec.get("rewards") or [])
        if r is not None
        and not is_infra_episode(float(r), float(flags[i] or 0) if i < len(flags) else 0)
    ]
    return dict(
        valid=len(valid),
        passed=sum(float(r) >= 1 for r in valid),
        timeout=sum(map(bool, rec.get("timeouts") or rec.get("timed_out") or [])),
        sf_known=False,
        **dict.fromkeys(_SF_FIELDS, 0),
    )


def group_audit_path(pv: int, uid: str, attempt: int) -> Path:
    return Path(f"step_{pv}") / bucket_for_uid(uid) / f"{uid}_a{attempt}" / "audit.jsonl"


def sum_group_health(groups: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {k: sum(g.get(k, 0) for g in groups) for k in ("valid", "passed", "timeout", *_SF_FIELDS)}
