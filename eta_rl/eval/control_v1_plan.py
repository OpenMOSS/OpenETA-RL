"""Pure deterministic Control V1 evaluation planner (OOD-72 & Full-Bench 438t).

Guarantees bit-for-bit parity with the frozen clean MCP manifests and legacy
local OOD-72 / local Full-Bench 438t dispatch payloads without importing
any cloud scheduler, local wrapper, or GPU runtime.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import sys
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any

from eta_rl.contracts.catalog import (
    effective_task_timeout_s,
    expand_row_to_group_payload,
    infer_task_and_family,
)
from eta_rl.contracts.fs import canonical_json_bytes

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_datasets_dir() -> Path:
    rel = Path("share/eta-rl/datasets/control_v1")
    for cand in (_REPO_ROOT / "datasets/control_v1", _REPO_ROOT / rel, Path(sys.prefix) / rel):
        if (cand / "ood72.json").is_file():
            return cand
    with contextlib.suppress(PackageNotFoundError):
        dist = distribution("eta-rl")
        for entry in dist.files or ():
            if entry.as_posix().endswith("share/eta-rl/datasets/control_v1/ood72.json"):
                return Path(dist.locate_file(entry)).parent
    return _REPO_ROOT / "datasets/control_v1"


_DATASETS_DIR = _resolve_datasets_dir()

CANONICAL_MANIFESTS: dict[str, Path] = {
    "ood72": _DATASETS_DIR / "ood72.json",
    "fullbench438": _DATASETS_DIR / "fullbench438.json",
}

_VALID_PROFILES = ("full", "pose_only")
_VALID_TOOL_CONTRACTS = ("clean", "v1", "legacy_pilot")
_VALID_CUROBO_INTERFACES = ("mcp", "lib")
_VALID_REASONING_EFFORTS = ("low", "medium", "xhigh")


def canonical_json_sha256(obj: Any) -> str:
    """Return lowercase SHA-256 hex digest of canonical UTF-8 JSON for *obj*."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def eval_plan_digest(plan: Mapping[str, Any]) -> str:
    """Hash the frozen plan body, excluding the digest and derived totals."""
    return canonical_json_sha256({k: v for k, v in plan.items() if k not in ("n_groups", "n_episodes", "plan_sha256")})


def load_eval_manifest(suite: str, *, manifest_path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    """Load and fail-closed verify a frozen Control V1 benchmark manifest.

    Returns ``(manifest_dict, manifest_sha256)``.
    """
    if manifest_path is not None:
        path = Path(manifest_path)
    else:
        key = str(suite or "").strip().lower()
        if key not in CANONICAL_MANIFESTS:
            raise ValueError(f"Unknown eval suite {suite!r}; expected one of {sorted(CANONICAL_MANIFESTS)}")
        path = CANONICAL_MANIFESTS[key]
    if not path.is_file():
        raise FileNotFoundError(f"Eval manifest not found: {path}")

    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise ValueError(f"Unsupported eval manifest schema in {path}")
    tasks = doc.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Eval manifest {path} has empty or invalid 'tasks'")
    expected_roster_sha = str(doc.get("roster_sha256") or "").strip()
    actual_roster_sha = canonical_json_sha256(tasks)
    if expected_roster_sha and actual_roster_sha != expected_roster_sha:
        raise ValueError(
            f"Eval manifest roster checksum mismatch in {path}: "
            f"expected {expected_roster_sha}, got {actual_roster_sha}"
        )
    return doc, canonical_json_sha256(doc)


@dataclasses.dataclass(frozen=True)
class EvalPlan:
    """Deterministic, transport-agnostic evaluation plan."""

    schema_version: int
    suite: str
    track: str
    step: int
    preset: str
    group_size: int
    manifest_sha256: str
    roster_sha256: str
    effective_profile: dict[str, Any]
    profile_sha256: str
    groups: list[dict[str, Any]]
    plan_sha256: str

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_episodes(self) -> int:
        return sum(len(g["payload"].get("episodes") or []) for g in self.groups)

    def expected_group_uids(self) -> list[str]:
        return [str(g["group_uid"]) for g in self.groups]

    def expected_tasks(self) -> list[str]:
        out: list[str] = []
        for g in self.groups:
            pl = g["payload"]
            eps = pl.get("episodes")
            ep0 = eps[0] if isinstance(eps, list) and eps and isinstance(eps[0], dict) else {}
            tk = ep0.get("tools_kwargs") if isinstance(ep0.get("tools_kwargs"), dict) else {}
            t_obj = tk.get("task") if isinstance(tk.get("task"), dict) else {}
            var = str(t_obj.get("variant") or ep0.get("variant") or pl.get("variant") or g.get("variant") or "").strip()
            ds = str(ep0.get("data_source") or pl.get("data_source") or "").strip()
            out.append(infer_task_and_family(variant=var, data_source=ds)[0])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "suite": self.suite,
            "track": self.track,
            "step": self.step,
            "preset": self.preset,
            "group_size": self.group_size,
            "n_groups": self.n_groups,
            "n_episodes": self.n_episodes,
            "manifest_sha256": self.manifest_sha256,
            "roster_sha256": self.roster_sha256,
            "effective_profile": self.effective_profile,
            "profile_sha256": self.profile_sha256,
            "plan_sha256": self.plan_sha256,
            "groups": self.groups,
        }


def _resolve_profile(
    manifest: Mapping[str, Any],
    *,
    preset: str | None,
    tool_contract: str | None,
    profile: str | None,
    curobo_mode: bool | None,
    curobo_mode_prob: float | None,
    curobo_interface: str | None,
    raw_benchmark_prompt: bool | None,
    expose_success_criteria: bool | None,
    reasoning_effort: str | None,
    base_timeout_s: float | None,
) -> tuple[str, dict[str, Any]]:
    presets = manifest.get("presets") or {}
    chosen_preset = str(preset or manifest.get("default_preset") or "").strip()
    if chosen_preset not in presets:
        raise ValueError(
            f"Unknown preset {chosen_preset!r} for suite {manifest.get('suite')!r}; "
            f"expected one of {sorted(presets)}"
        )
    eff = copy.deepcopy(dict(presets[chosen_preset]))

    if tool_contract is not None:
        eff["tool_contract"] = str(tool_contract)
    if profile is not None:
        eff["profile"] = str(profile)
    if curobo_mode is not None:
        eff["curobo_mode"] = bool(curobo_mode)
        eff["curobo_mode_prob"] = None
    elif curobo_mode_prob is not None:
        eff["curobo_mode"] = None
        eff["curobo_mode_prob"] = float(curobo_mode_prob)
    if curobo_interface is not None:
        eff["curobo_interface"] = str(curobo_interface)
    if raw_benchmark_prompt is not None:
        eff["raw_benchmark_prompt"] = bool(raw_benchmark_prompt)
    if expose_success_criteria is not None:
        eff["expose_success_criteria"] = bool(expose_success_criteria)
    if reasoning_effort is not None:
        eff["reasoning_effort"] = str(reasoning_effort)
    if base_timeout_s is not None:
        eff["base_timeout_s"] = float(base_timeout_s)

    # Raw benchmark prompt always suppresses verifier criteria disclosure at runtime.
    if eff.get("raw_benchmark_prompt"):
        eff["expose_success_criteria"] = False

    if eff.get("tool_contract") not in _VALID_TOOL_CONTRACTS:
        raise ValueError(f"Invalid tool_contract={eff.get('tool_contract')!r}")
    if eff.get("profile") not in _VALID_PROFILES:
        raise ValueError(f"Invalid profile={eff.get('profile')!r}")
    if eff.get("curobo_interface") not in _VALID_CUROBO_INTERFACES:
        raise ValueError(f"Invalid curobo_interface={eff.get('curobo_interface')!r}")
    if eff.get("reasoning_effort") is not None and eff["reasoning_effort"] not in _VALID_REASONING_EFFORTS:
        raise ValueError(f"Invalid reasoning_effort={eff.get('reasoning_effort')!r}")
    return chosen_preset, eff


def plan_eval_suite(
    suite: str,
    *,
    step: int,
    preset: str | None = None,
    manifest_path: Path | str | None = None,
    tool_contract: str | None = None,
    profile: str | None = None,
    curobo_mode: bool | None = None,
    curobo_mode_prob: float | None = None,
    curobo_interface: str | None = None,
    raw_benchmark_prompt: bool | None = None,
    expose_success_criteria: bool | None = None,
    reasoning_effort: str | None = None,
    base_timeout_s: float | None = None,
    model_name: str = "Qwen3.8-27B",
) -> EvalPlan:
    """Compile a frozen manifest and effective toggles into a deterministic ``EvalPlan``."""
    from eta_rl.contracts.control_v1_rows import make_control_v1_rows

    manifest, manifest_sha = load_eval_manifest(suite, manifest_path=manifest_path)
    suite_name = str(manifest["suite"])
    group_size = int(manifest["group_size"])
    uid_template = str(manifest["uid_template"])
    chosen_preset, eff = _resolve_profile(
        manifest,
        preset=preset,
        tool_contract=tool_contract,
        profile=profile,
        curobo_mode=curobo_mode,
        curobo_mode_prob=curobo_mode_prob,
        curobo_interface=curobo_interface,
        raw_benchmark_prompt=raw_benchmark_prompt,
        expose_success_criteria=expose_success_criteria,
        reasoning_effort=reasoning_effort,
        base_timeout_s=base_timeout_s,
    )

    tc = str(eff["tool_contract"])
    prof = str(eff["profile"])
    cur_mode = eff.get("curobo_mode")
    cur_prob = eff.get("curobo_mode_prob")
    cur_ifc = str(eff["curobo_interface"])
    raw_p = bool(eff.get("raw_benchmark_prompt", False))
    exp_c = eff.get("expose_success_criteria")
    eff_effort = eff.get("reasoning_effort")
    base_to = float(eff.get("base_timeout_s", 1200.0))

    groups: list[dict[str, Any]] = []
    for entry in manifest["tasks"]:
        slot_idx = int(entry["slot_idx"])
        suite_tag = str(entry["suite_tag"])
        variant = str(entry["variant"])
        harness = str(entry["harness"])
        seeds = [int(s) for s in entry["seeds"]]
        if len(seeds) != group_size:
            raise ValueError(f"Task {variant!r} expected {group_size} seeds, got {len(seeds)}")

        group_uid = uid_template.format(step=int(step), preset=chosen_preset, slot_idx=slot_idx)
        distinct_seeds = len(set(seeds)) > 1

        if not distinct_seeds:
            # Exact OOD-72 legacy_v1 parity path: single-seed row expanded to group_size repeats.
            ep_seed = seeds[0]
            built = make_control_v1_rows(
                [variant],
                [ep_seed],
                harness=harness,
                profile=prof,
                timeout_s=base_to,
                curobo_mode=bool(cur_mode) if cur_mode is not None else False,
                curobo_mode_prob=float(cur_prob) if cur_prob is not None else None,
                tool_contract=tc,
                curobo_interface=cur_ifc,
                raw_benchmark_prompt=raw_p,
            )[0]
            if exp_c is not None:
                built["extra_info"]["tools_kwargs"]["task"]["expose_success_criteria"] = bool(exp_c)
            payload = expand_row_to_group_payload(
                copy.deepcopy(built),
                track="control_v1",
                harness=harness,
                group_size=group_size,
            )
            payload.setdefault("variant", variant)
            payload.setdefault("seed", ep_seed)
            for ep in payload["episodes"]:
                ep.setdefault("seed", ep_seed)
                if exp_c is not None:
                    tk = ep.get("tools_kwargs", {}).get("task")
                    if isinstance(tk, dict):
                        tk["expose_success_criteria"] = bool(exp_c)
        else:
            # Exact Full-Bench 438t paired-seed parity path: distinct seed per episode slot.
            timeout_s = effective_task_timeout_s(variant, base_to)
            rows = make_control_v1_rows(
                [variant],
                seeds,
                harness=harness,
                profile=prof,
                timeout_s=timeout_s,
                curobo_mode=bool(cur_mode) if cur_mode is not None else False,
                curobo_mode_prob=float(cur_prob) if cur_prob is not None else None,
                tool_contract=tc,
                curobo_interface=cur_ifc,
                raw_benchmark_prompt=raw_p,
            )
            episodes: list[dict[str, Any]] = []
            for ep_idx, r in enumerate(rows):
                tk = r["extra_info"]["tools_kwargs"]["task"]
                if exp_c is not None:
                    tk["expose_success_criteria"] = bool(exp_c)
                if raw_p:
                    tk["raw_benchmark_prompt"] = True
                episodes.append(
                    {
                        "episode_index": ep_idx,
                        "sample_index": ep_idx,
                        "seed": int(seeds[ep_idx]),
                        "harness": harness,
                        "model_name": model_name,
                        "raw_prompt": r["prompt"],
                        "tools_kwargs": {"task": tk},
                    }
                )
            prebuilt = {
                "track": "control_v1",
                "variant": variant,
                "seed": int(seeds[0]),
                "harness": harness,
                "data_source": f"eta/control_v1/{variant}",
                "episodes": episodes,
            }
            payload = expand_row_to_group_payload(
                prebuilt,
                track="control_v1",
                group_size=group_size,
            )

        group_entry: dict[str, Any] = {
            "slot_idx": slot_idx,
            "group_uid": group_uid,
            "suite_tag": suite_tag,
            "variant": variant,
            "harness": harness,
            "seeds": seeds,
            "payload": payload,
        }
        if eff_effort is not None:
            group_entry["reasoning_effort"] = eff_effort
            for ep in payload.get("episodes") or []:
                if isinstance(ep, dict):
                    ep["reasoning_effort"] = eff_effort
                    tk_obj = ep.get("tools_kwargs")
                    if isinstance(tk_obj, dict) and isinstance(tk_obj.get("task"), dict):
                        tk_obj["task"]["reasoning_effort"] = eff_effort
        groups.append(group_entry)

    eff = {**eff, "model_name": str(model_name or "Qwen3.8-27B")}
    profile_sha = canonical_json_sha256(eff)
    plan_body = {
        "schema_version": 1,
        "suite": suite_name,
        "track": "control_v1",
        "step": int(step),
        "preset": chosen_preset,
        "group_size": group_size,
        "manifest_sha256": manifest_sha,
        "roster_sha256": str(manifest["roster_sha256"]),
        "effective_profile": eff,
        "profile_sha256": profile_sha,
        "groups": groups,
    }
    return EvalPlan(
        schema_version=1,
        suite=suite_name,
        track="control_v1",
        step=int(step),
        preset=chosen_preset,
        group_size=group_size,
        manifest_sha256=manifest_sha,
        roster_sha256=str(manifest["roster_sha256"]),
        effective_profile=eff,
        profile_sha256=profile_sha,
        groups=groups,
        plan_sha256=canonical_json_sha256(plan_body),
    )
