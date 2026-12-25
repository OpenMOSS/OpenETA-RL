"""Canonical infra/group classification and unified local POSIX + OSS ``bus/stats`` readers."""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def is_infra_episode(reward: float, is_infra: float = 0.0, *, check_nonfinite: bool = True) -> bool:
    """Return True if an episode is infrastructure-invalid (matches ``bus._canonical_is_infra``)."""
    if check_nonfinite:
        is_infra, reward = float(is_infra), float(reward)
        if not (math.isfinite(is_infra) and math.isfinite(reward)):
            return True
    return bool(is_infra > 0.0 or reward == -999.0)


def classify_group_rewards(
    rewards: Sequence[float],
    is_infra_flags: Sequence[float] | None = None,
) -> str:
    """Classify group rewards as ``all_infra`` / ``all0`` / ``all1`` / ``all_const`` / ``mid``."""
    flags = [0.0] * len(rewards) if is_infra_flags is None else [float(x) for x in is_infra_flags]
    if len(flags) != len(rewards):
        raise ValueError(
            f"rewards length ({len(rewards)}) != is_infra_flags length ({len(flags)})"
        )
    valid = [
        float(r)
        for r, inf in zip(rewards, flags)
        if not is_infra_episode(r, inf)
    ]
    if not valid:
        return "all_infra"
    if len(valid) == 1 or max(valid) == min(valid):
        val = valid[0]
        if val <= 0.0:
            return "all0"
        if val >= 1.0:
            return "all1"
        return "all_const"
    return "mid"


def iter_eval_stats(
    stats_root: str | Path,
    cursors: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Incrementally read new JSONL records from local POSIX ``bus/stats/*/*.jsonl``.

    Maintains byte-offset cursors keyed by relative path under *stats_root*, resets
    to ``0`` on file truncation, and ignores incomplete trailing lines without a
    terminating newline.
    """
    root = Path(stats_root)
    updated: dict[str, int] = {str(k): int(v) for k, v in (cursors or {}).items()}
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records, updated

    for stats_path in sorted(root.glob("*/*.jsonl")):
        try:
            source = stats_path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(source.st_mode):
            continue
        key = stats_path.relative_to(root).as_posix()
        legacy_bus_key = f"bus/stats/{key}"
        legacy_abs_key = str(stats_path)
        legacy_hit: str | None = None
        if key in updated:
            raw_offset = updated[key]
        elif legacy_bus_key in updated:
            raw_offset = updated[legacy_bus_key]
            legacy_hit = legacy_bus_key
        elif legacy_abs_key in updated:
            raw_offset = updated[legacy_abs_key]
            legacy_hit = legacy_abs_key
        else:
            raw_offset = 0
        offset = max(0, int(raw_offset))
        if source.st_size == offset:
            updated[key] = offset
            if legacy_hit:
                updated.pop(legacy_hit, None)
            continue
        try:
            with open(stats_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                file_size = fh.tell()
                if file_size < offset:
                    offset = 0
                    updated[key] = 0
                    if legacy_hit:
                        updated.pop(legacy_hit, None)
                if file_size == offset:
                    updated[key] = offset
                    if legacy_hit:
                        updated.pop(legacy_hit, None)
                    continue
                fh.seek(offset)
                raw = fh.read()
        except OSError:
            continue

        last_nl = raw.rfind(b"\n")
        if last_nl == -1:
            updated[key] = offset
            if legacy_hit:
                updated.pop(legacy_hit, None)
            continue
        updated[key] = offset + last_nl + 1
        if legacy_hit:
            updated.pop(legacy_hit, None)
        chunk = raw[: last_nl + 1].decode("utf-8", errors="replace")
        for line in chunk.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(rec, dict):
                records.append(rec)

    return records, updated


def _record_sort_key(rec: Mapping[str, Any]) -> tuple[float, int]:
    ts_raw = rec.get("recorded_at", rec.get("created_at", rec.get("ts", 0.0)))
    try:
        ts = float(ts_raw) if ts_raw is not None else 0.0
    except (TypeError, ValueError):
        ts = 0.0
    pv_raw = rec.get("policy_version", -1)
    try:
        pv = int(pv_raw) if pv_raw is not None and not isinstance(pv_raw, bool) else -1
    except (TypeError, ValueError):
        pv = -1
    return (ts if math.isfinite(ts) else 0.0, pv)


def iter_oss_stats(
    store: Any,
    *,
    prefix: str = "bus",
    max_records: int = 200,
) -> list[dict[str, Any]]:
    """Read group stat JSON objects from OSS ``<prefix>/stats/<bkt>/grp_*.json``."""
    clean_prefix = prefix.strip("/")
    stats_prefix = f"{clean_prefix}/stats/" if clean_prefix else "stats/"

    if max_records > 0 and hasattr(store, "list_keys_with_mtime"):
        entries = [
            (k, int(mt))
            for k, mt in store.list_keys_with_mtime(stats_prefix)
            if k.endswith(".json")
        ]
        entries.sort(key=lambda item: (item[1], item[0]))
        keys = [k for k, _ in entries[-max_records:]]
    else:
        all_keys = sorted(k for k in store.list_keys(stats_prefix) if k.endswith(".json"))
        if max_records > 0 and len(all_keys) > max_records:
            keys = [all_keys[int(i * len(all_keys) / max_records)] for i in range(max_records)]
        else:
            keys = all_keys

    records: list[dict[str, Any]] = []
    for key in keys:
        got = store.get_with_etag(key)
        if got is None:
            continue
        try:
            rec = json.loads(got[0].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if isinstance(rec, dict):
            records.append(rec)

    records.sort(key=_record_sort_key)
    return records


__all__ = [
    "classify_group_rewards",
    "is_infra_episode",
    "iter_eval_stats",
    "iter_oss_stats",
]
