"""Canonical shared catalog constants and pure-stdlib utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SHARED_ROOT = os.environ.get("ETA_SHARED_ROOT", "")
DEFAULT_RELEASES_ROOT = f"{DEFAULT_SHARED_ROOT}/releases"

CONTROL_V1_LEGACY_FLOOR_MIN_S = 480.0
CONTROL_V1_PRODUCTION_TIMEOUT_S = 1200.0
CONTROL_V1_STANDARD_MIN_TIMEOUT_S = 6400.0
ULTRA_LONG_HORIZON_MIN_TIMEOUT_S = 8000.0
LONG_HORIZON_MIN_TIMEOUT_S = ULTRA_LONG_HORIZON_MIN_TIMEOUT_S

CONTROL_V1_STANDARD_OUTPUT_TOKEN_BUDGET = 250_000
ULTRA_LONG_HORIZON_OUTPUT_TOKEN_BUDGET = 320_000

DEFAULT_SLOW_GPU_TIMEOUT_MIN_TOKENS = 120_000
DEFAULT_SLOW_GPU_TIMEOUT_MAX_TPS = 15.0
DEFAULT_SLOW_GPU_TIMEOUT_MIN_VLLM_FRAC = 0.50
DEFAULT_SLOW_GPU_TIMEOUT_MIN_MEAN_TURN_S = 10.0

ULTRA_LONG_HORIZON_VARIANTS: frozenset[str] = frozenset({
    "robosuite:Door",
    "libero:libero_90:8",
    "libero:libero_90:42",
    "libero:libero_90:88",
    "robocasa:FryingPanAdjustment",
    "robocasa:AddIceCubes",
    "robocasa:TurnOnSinkFaucet",
    "robocasa:PickPlaceMicrowaveToCounter",
    "robotwin:place_can_basket",
    "robotwin:place_object_basket",
    "robotwin:lift_pot",
})


# Mirrors ``eta_runtime.control_v1.robosuite_env.ROBOSUITE_TASK_ALIASES`` (pure-stdlib copy; drift-tested).
_ROBOSUITE_TASK_ALIASES: dict[str, str] = {
    "lift": "Lift",
    "stack": "Stack",
    "door": "Door",
    "nut_square": "NutAssemblySquare",
    "nut_round": "NutAssemblyRound",
    "tool_hang": "ToolHang",
    "pick_place_can": "PickPlaceCan",
    "pick_place_bread": "PickPlaceBread",
    "pick_place_cereal": "PickPlaceCereal",
    "pick_place_milk": "PickPlaceMilk",
    "pick_place_single": "PickPlaceSingle",
}


def _robosuite_key(name: str) -> str:
    return name.strip().lower().replace("_", "").replace("-", "")


_ROBOSUITE_LOOKUP: dict[str, str] = {
    **{_robosuite_key(alias): canon for alias, canon in _ROBOSUITE_TASK_ALIASES.items()},
    **{_robosuite_key(canon): canon for canon in _ROBOSUITE_TASK_ALIASES.values()},
}


def canonicalize_control_v1_variant(variant: str) -> str:
    """Resolve robosuite aliases and LIBERO integer indices to bare task identities.

    Apply BEFORE timeout, family, curriculum, and holdout checks.
    """
    v = strip_track_prefix(variant).strip()
    prefix, sep, rest = v.partition(":")
    kind = prefix.strip().lower()
    if sep and kind in ("libero", "libero_pro", "libero_pro2"):
        suite, _, raw_index = rest.partition(":")
        try:
            index = int(raw_index)
        except ValueError as exc:
            raise ValueError(f"Invalid LIBERO variant {variant!r}: expected an integer task index") from exc
        if not suite.strip() or index < 0:
            raise ValueError(f"Invalid LIBERO variant {variant!r}: expected a suite and nonnegative task index")
        # The runtime routes libero_pro to LIBERO and libero_pro2 to its own backend.
        backend = "libero" if kind == "libero_pro" else kind
        return f"{backend}:{suite.strip()}:{index}"
    if sep and kind != "robosuite":
        return v
    canon = _ROBOSUITE_LOOKUP.get(_robosuite_key(rest if sep else v))
    return f"robosuite:{canon}" if canon else v


def is_ood_holdout_variant(variant: str, holdout: Iterable[str | Mapping[str, Any]]) -> bool:
    """Return True iff canonical *variant* matches a canonicalized holdout entry (str or ``{"variant": ...}``)."""
    target = canonicalize_control_v1_variant(variant)
    for item in holdout:
        raw = (item.get("variant") or item.get("data_source") or "") if isinstance(item, Mapping) else item
        if raw and canonicalize_control_v1_variant(str(raw)) == target:
            return True
    return False


def load_ood_holdout_variants(path: Path) -> list[str]:
    """Load ordered variant names from a flat, grouped, or JSONL holdout manifest."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]

    if isinstance(raw, dict):
        for key in ("rows", "tasks", "variants", "ood_variants", "holdout"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raw = [
                item for key, items in raw.items()
                if key.endswith("_ood") and isinstance(items, list)
                for item in items
            ] or [raw]

    variants: list[str] = []
    for item in raw if isinstance(raw, list) else [raw]:
        if isinstance(item, dict):
            item = item.get("variant") or item.get("data_source") or item.get("task_id")
        if isinstance(item, str) and (variant := item.strip()):
            variants.append(variant)
    return variants


def effective_task_timeout_s(variant: str, base_timeout_s: float) -> float:
    """Apply the Track A unscaled wall-clock floor (8000s Tier-2 ultra-long, 6400s standard)."""
    canon = canonicalize_control_v1_variant(variant)
    floor = (
        ULTRA_LONG_HORIZON_MIN_TIMEOUT_S
        if canon in ULTRA_LONG_HORIZON_VARIANTS
        else CONTROL_V1_STANDARD_MIN_TIMEOUT_S
    )
    return max(float(base_timeout_s), floor)


def effective_task_output_token_budget(
    variant: str,
    *,
    track: str = "control_v1",
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Return per-episode output-token budget (``None`` disables token-budget cutoff).

    Defaults to 320k for ultra-long tasks and 250k for standard tasks.
    Env overrides ``ETA_EPISODE_OUTPUT_TOKEN_BUDGET_STANDARD`` and
    ``ETA_EPISODE_OUTPUT_TOKEN_BUDGET_ULTRA_LONG`` accept ``<= 0`` to disable.
    """
    src_env = os.environ if env is None else env
    if track and str(track).strip():
        normalize_track(track)
    is_ultra_long = False
    if str(variant or "").strip():
        try:
            is_ultra_long = canonicalize_control_v1_variant(str(variant)) in ULTRA_LONG_HORIZON_VARIANTS
        except ValueError:
            is_ultra_long = False
    env_key = (
        "ETA_EPISODE_OUTPUT_TOKEN_BUDGET_ULTRA_LONG"
        if is_ultra_long
        else "ETA_EPISODE_OUTPUT_TOKEN_BUDGET_STANDARD"
    )
    raw = src_env.get(env_key)
    if raw is not None and str(raw).strip() != "":
        try:
            parsed = int(str(raw).strip())
        except ValueError:
            parsed = None
        if parsed is not None:
            return parsed if parsed > 0 else None
    return (
        ULTRA_LONG_HORIZON_OUTPUT_TOKEN_BUDGET
        if is_ultra_long
        else CONTROL_V1_STANDARD_OUTPUT_TOKEN_BUDGET
    )


def slow_gpu_timeout_thresholds(
    env: Mapping[str, str] | None = None,
) -> tuple[int, float, float, float]:
    """Resolve ``(min_tokens, max_tps, min_vllm_frac, min_mean_turn_s)`` for ``hardware_slow_timeout``."""
    src_env = os.environ if env is None else env

    def _parse_int(key: str, default: int) -> int:
        raw = src_env.get(key)
        if raw is None or not str(raw).strip():
            return default
        try:
            return int(str(raw).strip())
        except ValueError:
            return default

    def _parse_float(key: str, default: float) -> float:
        raw = src_env.get(key)
        if raw is None or not str(raw).strip():
            return default
        try:
            val = float(str(raw).strip())
        except ValueError:
            return default
        return val if math.isfinite(val) else default

    return (
        _parse_int("ETA_SLOW_GPU_TIMEOUT_MIN_TOKENS", DEFAULT_SLOW_GPU_TIMEOUT_MIN_TOKENS),
        _parse_float("ETA_SLOW_GPU_TIMEOUT_MAX_TPS", DEFAULT_SLOW_GPU_TIMEOUT_MAX_TPS),
        _parse_float("ETA_SLOW_GPU_TIMEOUT_MIN_VLLM_FRAC", DEFAULT_SLOW_GPU_TIMEOUT_MIN_VLLM_FRAC),
        _parse_float("ETA_SLOW_GPU_TIMEOUT_MIN_MEAN_TURN_S", DEFAULT_SLOW_GPU_TIMEOUT_MIN_MEAN_TURN_S),
    )


def effective_max_episode_timeout_s(track: str, base_timeout_s: float) -> float:
    """Return the worst-case unscaled production episode timeout for the track."""
    base = float(base_timeout_s)
    normalize_track(track)
    return max(base, ULTRA_LONG_HORIZON_MIN_TIMEOUT_S)


def rollout_reload_drain_grace_s(
    episode_timeout_s: float, timeout_scale: float, episode_concurrency: int
) -> float:
    """Allow all waves of an eight-episode group to drain before a reload."""
    waves = math.ceil(8 / max(1, episode_concurrency))
    return waves * episode_timeout_s * timeout_scale + 300.0

OPEN_HARNESSES: tuple[str, ...] = (
    "pi",
    "codex",
    "kimi_code",
    "opencode",
    "deepseek_harness",
)

DEFAULT_CONTROL_V1_VARIANTS: tuple[str, ...] = (
    "case_a",
    "clear",
    "case_b",
    "robosuite:Lift",
    "robosuite:Stack",
    "robosuite:Door",
    "robosuite:NutAssemblySquare",
    "robosuite:PickPlaceCan",
    "robosuite:PickPlaceSingle",
    *(
        f"libero:{suite}:{idx}"
        for suite in ("libero_spatial", "libero_object", "libero_goal")
        for idx in range(10)
    ),
    "robocasa:OpenBlenderLid",
    "robocasa:CloseBlenderLid",
    "robocasa:TurnOnStove",
    "robocasa:TurnOffStove",
    "robocasa:TurnOnMicrowave",
    "robocasa:TurnOffMicrowave",
    "robocasa:PickPlaceCounterToSink",
    "robocasa:CoffeeSetupMug",
    "robocasa:StartCoffeeMachine",
    "robotwin:adjust_bottle",
    "robotwin:place_empty_cup",
    "robotwin:lift_pot",
    "robotwin:stack_blocks_two",
    "robotwin:stack_bowls_two",
    "robotwin:handover_block",
    "robotwin:place_object_scale",
    "robotwin:place_container_plate",
    "robotwin:click_bell",
    "robotwin:turn_switch",
)

_TRACK_ALIASES: dict[str, str] = {
    "a": "control_v1",
    "track_a": "control_v1",
    "control": "control_v1",
    "control_v1": "control_v1",
}

_TRACK_SHORT: dict[str, str] = {
    "control_v1": "cv1",
}


def normalize_track(track: str) -> str:
    """Resolve short track aliases (``a``, ``track_a``, etc.) to canonical track names."""
    key = track.strip().lower().replace("-", "_")
    if key not in _TRACK_ALIASES:
        raise ValueError(f"Unknown track {track!r}; expected one of {sorted(_TRACK_SHORT)}")
    return _TRACK_ALIASES[key]


def track_short(track: str) -> str:
    """Return the 3-char compact track code (``cv1``)."""
    canon = normalize_track(track)
    return _TRACK_SHORT[canon]


def default_code_dir(
    track: str = "control_v1",
    *,
    releases_root: str = DEFAULT_RELEASES_ROOT,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve release code directory from env overrides or ``releases/current-<track>``."""
    environ = os.environ if env is None else env
    for env_key in ("ETA_RELEASE_DIR", "ETA_CODE_DIR", "CODE"):
        val = str(environ.get(env_key) or "").strip()
        if val:
            return val
    canon = normalize_track(track)
    return f"{releases_root.rstrip('/')}/current-{canon}"


def bucket_for_uid(uid: str) -> str:
    """Return deterministic 2-hex-char SHA-256 bucket ``00..ff`` matching ``bus.bucket_for_uid``."""
    return hashlib.sha256(uid.encode("utf-8")).hexdigest()[:2]


def format_rollout_node_id(slot_idx: int, incarnation: int) -> str:
    """Format canonical local rollout node ID ``rol-{slot:03d}-i{inc}``."""
    return f"rol-{int(slot_idx):03d}-i{int(incarnation)}"


def utc_iso(ts: float | None = None) -> str:
    """Format UTC timestamp as ISO-8601 ``YYYY-MM-DDTHH:MM:SZ``."""
    eff = time.time() if ts is None else float(ts)
    return datetime.fromtimestamp(eff, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json_optional(path: str | Path) -> Any:
    """Read and parse JSON from *path*, returning ``None`` on missing or unreadable files."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_jsonl_dicts(path: str | Path) -> list[dict[str, Any]]:
    """Read valid JSON-object lines from *path*, skipping blanks and corrupt lines."""
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def strip_track_prefix(raw: str) -> str:
    """Strip leading ``eta/<track>/`` prefix if present."""
    s = str(raw or "").strip()
    if s.startswith("eta/"):
        parts = s.split("/", 2)
        if len(parts) == 3 and parts[2]:
            return parts[2]
    return s


def infer_task_and_family(
    *,
    variant: str = "",
    data_source: str = "",
    family: str = "",
    task_type: str = "",
    episode_id: str = "",
) -> tuple[str, str]:
    """Derive canonical ``(task, family)`` from session/traj/task metadata."""
    cand = strip_track_prefix(variant) or strip_track_prefix(task_type)
    if not cand and data_source and data_source not in ("noray", "unknown"):
        cand = strip_track_prefix(data_source)
    if not cand and ":" in episode_id:
        cand = episode_id.split(":", 1)[0]
    task = canonicalize_control_v1_variant(cand) if cand else "unknown"
    if task in ("clear", "case_a", "case_b", "case_c") or task.lower().startswith("wipe"):
        return task, "obstacle_wipe"
    if ":" in task:
        prefix = task.split(":", 1)[0]
        return task, ("libero" if prefix in ("libero", "libero_pro", "libero_pro2") else prefix)
    return task, (family if family and family not in ("control_v1", "unknown") else "other")


def infer_task_family(
    task_or_ds: str | Mapping[str, Any] = "",
    *,
    variant: str = "",
    data_source: str = "",
    family: str = "",
    task_type: str = "",
    episode_id: str = "",
) -> str:
    """Infer canonical task family from a task/data_source string or metadata mapping."""
    if isinstance(task_or_ds, Mapping):
        _, fam = infer_task_and_family(
            variant=variant or str(task_or_ds.get("variant") or ""),
            data_source=data_source or str(task_or_ds.get("data_source") or ""),
            family=family or str(task_or_ds.get("family") or ""),
            task_type=task_type or str(task_or_ds.get("task_type") or ""),
            episode_id=episode_id or str(task_or_ds.get("episode_id") or ""),
        )
        return fam
    raw = str(task_or_ds or "")
    _, fam = infer_task_and_family(
        variant=variant or raw,
        data_source=data_source or raw,
        family=family,
        task_type=task_type,
        episode_id=episode_id,
    )
    return fam


def _patch_episode_task_cfgs(episodes: list[Any], *, set_fields: Mapping[str, Any] = (), pop_keys: tuple[str, ...] = ()) -> list[Any]:
    updates = dict(set_fields)
    if not updates and not pop_keys:
        return episodes
    out: list[Any] = []
    for ep in episodes:
        if isinstance(ep, dict):
            ep_c = dict(ep)
            tk = ep_c.get("tools_kwargs")
            if isinstance(tk, dict) and isinstance(tk.get("task"), dict):
                tc = {**tk["task"], **updates}
                for pk in pop_keys:
                    tc.pop(pk, None)
                ep_c["tools_kwargs"] = {**tk, "task": tc}
            elif isinstance(ep_c.get("task"), dict):
                tc = {**ep_c["task"], **updates}
                for pk in pop_keys:
                    tc.pop(pk, None)
                ep_c["task"] = tc
            out.append(ep_c)
        else:
            out.append(ep)
    return out


def expand_row_to_group_payload(
    row: Mapping[str, Any],
    *,
    track: str,
    harness: str | None = None,
    group_size: int = 8,
    curobo_mode: bool | None = None,
    default_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Expand a dataset/curriculum row or pre-built payload into a canonical group payload."""
    canon = normalize_track(track)
    n_eps = max(1, int(group_size))

    def data_source(payload: Mapping[str, Any], episodes: list[Any]) -> str:
        if explicit := payload.get("data_source") or row.get("data_source"):
            return str(explicit)
        ep = episodes[0] if episodes and isinstance(episodes[0], Mapping) else {}
        tools = ep.get("tools_kwargs")
        tools_task = tools.get("task") if isinstance(tools, Mapping) else None
        for source in (payload, row, ep, ep.get("task"), tools_task):
            if isinstance(source, Mapping) and (variant := strip_track_prefix(source.get("variant") or source.get("task_type") or "")):
                return f"eta/{canon}/{variant}"
        return canon

    def _parse_bool_flag(raw_val: Any) -> bool:
        if isinstance(raw_val, bool):
            return raw_val
        if raw_val is None:
            return False
        if isinstance(raw_val, (int, float)):
            return bool(raw_val)
        if isinstance(raw_val, str):
            s = raw_val.strip().lower()
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("", "0", "false", "no", "off", "none", "null"):
                return False
        raise ValueError(f"Invalid boolean flag value for raw_benchmark_prompt: {raw_val!r}")

    def _normalize_control_v1_task_cfg(cfg: dict[str, Any]) -> None:
        cfg.pop("exploration_hint", None)
        if "raw_benchmark_prompt" in cfg:
            raw_bool = _parse_bool_flag(cfg.get("raw_benchmark_prompt"))
            cfg["raw_benchmark_prompt"] = raw_bool
            if raw_bool:
                cfg["expose_success_criteria"] = False

    prebuilt = row.get("payload")
    if not isinstance(prebuilt, Mapping) or not isinstance(prebuilt.get("episodes"), list):
        prebuilt = row
    if isinstance(prebuilt.get("episodes"), list):
        payload = dict(prebuilt)
        payload.update({k: row[k] for k in ("harness", "variant", "task_id") if k in row and k not in payload})
        payload.setdefault("track", canon)
        payload.setdefault("harness", str(harness or payload.get("harness") or OPEN_HARNESSES[0]))
        payload["data_source"] = data_source(prebuilt, payload["episodes"])
        ep_cfgs = []
        for ep in payload["episodes"]:
            if isinstance(ep, dict):
                tk = ep.get("tools_kwargs") if isinstance(ep.get("tools_kwargs"), dict) else None
                t_cfg = (
                    tk.get("task")
                    if (tk is not None and isinstance(tk.get("task"), dict))
                    else (ep.get("task") if isinstance(ep.get("task"), dict) else None)
                )
                if t_cfg is not None:
                    ep_cfgs.append(t_cfg)
        if ep_cfgs:
            first = ep_cfgs[0]
            locked_raw = _parse_bool_flag(first.get("raw_benchmark_prompt"))
            raw_flags = {_parse_bool_flag(c.get("raw_benchmark_prompt")) for c in ep_cfgs}
            patch_fields: dict[str, Any] = {}
            if len(raw_flags) > 1 or any(
                "raw_benchmark_prompt" in c and not isinstance(c.get("raw_benchmark_prompt"), bool)
                for c in ep_cfgs
            ):
                patch_fields["raw_benchmark_prompt"] = locked_raw
            if locked_raw:
                if any(c.get("expose_success_criteria") is not False for c in ep_cfgs):
                    patch_fields["expose_success_criteria"] = False
            elif len(ep_cfgs) > 1:
                keys = {(str(c.get("variant") or ""), int(c.get("seed", 0) or 0)) for c in ep_cfgs}
                exps = {c.get("expose_success_criteria") for c in ep_cfgs}
                if len(keys) > 1 or len(exps) > 1:
                    locked = first.get("expose_success_criteria")
                    if locked is None:
                        from eta_runtime.control_v1._criteria_select import (
                            DEFAULT_CRITERIA_DROPOUT_RATE,
                            should_expose_success_criteria,
                        )
                        locked = should_expose_success_criteria(
                            None,
                            variant=str(first.get("variant") or payload.get("variant") or ""),
                            seed=int(first.get("seed", 0) or 0),
                            default_dropout_rate=DEFAULT_CRITERIA_DROPOUT_RATE,
                        )
                    patch_fields["expose_success_criteria"] = bool(locked)
            if patch_fields:
                payload["episodes"] = _patch_episode_task_cfgs(
                    payload["episodes"],
                    set_fields=patch_fields,
                )
        payload["episodes"] = _patch_episode_task_cfgs(
            payload["episodes"], pop_keys=("exploration_hint",)
        )
        return payload

    extra_info = row.get("extra_info") if isinstance(row.get("extra_info"), Mapping) else {}
    tools_kwargs = (
        extra_info.get("tools_kwargs") if isinstance(extra_info.get("tools_kwargs"), Mapping) else {}
    )
    eff_harness = str(
        harness or row.get("harness") or extra_info.get("harness") or OPEN_HARNESSES[0]
    )

    task_obj = tools_kwargs.get("task")
    has_prompt = "prompt" in row or "raw_prompt" in row
    if isinstance(task_obj, Mapping) and has_prompt:
        task_cfg = dict(task_obj)
        _normalize_control_v1_task_cfg(task_cfg)
        if curobo_mode is not None:
            task_cfg["curobo_mode"] = bool(curobo_mode)
        if default_timeout_s is not None and "timeout_s" not in task_cfg:
            task_cfg["timeout_s"] = float(default_timeout_s)
        raw_prompt = row["prompt"] if "prompt" in row else row["raw_prompt"]
        episodes: list[dict[str, Any]] = [
            {
                "tools_kwargs": {"task": dict(task_cfg)},
                "raw_prompt": raw_prompt,
                "harness": eff_harness,
                "episode_index": ep_i,
                "sample_index": ep_i,
                "model_name": "Qwen3.8-27B",
            }
            for ep_i in range(n_eps)
        ]
    else:
        task_row = dict(row)
        _normalize_control_v1_task_cfg(task_row)
        if curobo_mode is not None:
            task_row["curobo_mode"] = bool(curobo_mode)
        if default_timeout_s is not None and "timeout_s" not in task_row:
            task_row["timeout_s"] = float(default_timeout_s)
        episodes = [
            {
                "task": dict(task_row),
                "harness": eff_harness,
                "episode_index": ep_i,
            }
            for ep_i in range(n_eps)
        ]

    payload = {
        "track": canon,
        "harness": eff_harness,
        "data_source": data_source(row, episodes),
        "episodes": episodes,
    }
    for meta_key in ("variant", "task_id", "seed"):
        if meta_key in row and row[meta_key] is not None:
            payload[meta_key] = row[meta_key]
    return payload


__all__ = [
    "CONTROL_V1_STANDARD_MIN_TIMEOUT_S",
    "CONTROL_V1_STANDARD_OUTPUT_TOKEN_BUDGET",
    "DEFAULT_CONTROL_V1_VARIANTS",
    "DEFAULT_SLOW_GPU_TIMEOUT_MAX_TPS",
    "DEFAULT_SLOW_GPU_TIMEOUT_MIN_MEAN_TURN_S",
    "DEFAULT_SLOW_GPU_TIMEOUT_MIN_TOKENS",
    "DEFAULT_SLOW_GPU_TIMEOUT_MIN_VLLM_FRAC",
    "DEFAULT_RELEASES_ROOT",
    "DEFAULT_SHARED_ROOT",
    "LONG_HORIZON_MIN_TIMEOUT_S",
    "OPEN_HARNESSES",
    "ULTRA_LONG_HORIZON_MIN_TIMEOUT_S",
    "ULTRA_LONG_HORIZON_OUTPUT_TOKEN_BUDGET",
    "ULTRA_LONG_HORIZON_VARIANTS",
    "bucket_for_uid",
    "canonicalize_control_v1_variant",
    "default_code_dir",
    "effective_max_episode_timeout_s",
    "effective_task_output_token_budget",
    "effective_task_timeout_s",
    "expand_row_to_group_payload",
    "format_rollout_node_id",
    "infer_task_and_family",
    "infer_task_family",
    "is_ood_holdout_variant",
    "load_ood_holdout_variants",
    "normalize_track",
    "read_json_optional",
    "read_jsonl_dicts",
    "slow_gpu_timeout_thresholds",
    "strip_track_prefix",
    "track_short",
    "utc_iso",
]


def _safe_pos_int(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    v = int(val)
    return v if v > 0 else 0


def infer_ood_population(ood: Any, *, expected_ood_groups: int = 0) -> str | None:
    """Derive canonical OOD population tag (e.g. ``'16g'``, ``'72t'``) for fair delta comparison."""
    if not isinstance(ood, dict):
        return None
    explicit = str(ood.get("ood_population") or "").strip()
    if explicit:
        return explicit
    n_groups = _safe_pos_int(ood.get("n_groups"))
    n_unique = _safe_pos_int(ood.get("n_unique_tasks"))
    if n_unique == 0 and isinstance(ood.get("unique_tasks"), list):
        n_unique = len({str(t) for t in ood["unique_tasks"] if t})
    exp_tasks = _safe_pos_int(ood.get("expected_tasks_count"))
    exp_groups = _safe_pos_int(expected_ood_groups)
    n_total = _safe_pos_int(ood.get("n_total"))
    has_pr = isinstance(ood.get("pass_rate"), (int, float)) and not isinstance(ood.get("pass_rate"), bool)
    if n_total == 0 and not has_pr and n_groups == 0 and n_unique == 0 and exp_tasks == 0:
        return None
    if max(n_unique, exp_tasks, n_groups, exp_groups) >= 72:
        t_cnt = n_unique or exp_tasks or n_groups or exp_groups
        return "72t" if 72 in (n_unique, exp_tasks, n_groups, exp_groups) else f"{t_cnt}t"
    if n_groups > 0:
        return f"{n_groups}g"
    if exp_groups > 0:
        return f"{exp_groups}g"
    if n_unique > 0:
        return f"{n_unique}t"
    return "legacy"


def entry_ood_population(entry: Any) -> str | None:
    """Resolve the comparison population of a persisted eval ledger entry."""
    if not isinstance(entry, dict):
        return None
    explicit = str(entry.get("ood_population") or "").strip()
    if explicit:
        return explicit
    population = infer_ood_population(entry.get("ood"))
    if population and population != "legacy":
        return population
    groups = _safe_pos_int(entry.get("ood_target_groups")) or _safe_pos_int(entry.get("ood_groups_expected"))
    return infer_ood_population({"n_groups": groups}) or population
