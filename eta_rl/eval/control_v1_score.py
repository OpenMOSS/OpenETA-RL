"""Unified, cloud-agnostic Control V1 evaluation scorer (local / local / local).

Combines:
  1. Finalized-attempt stats + session-log reconciliation;
  2. Multi-suite Full-Bench & OOD-72 reporting (distinguishing standard LIBERO
     from LIBERO-PRO, reporting RoboCasa 16-Atomic vs Extra-31, ``attempt==1``
     preemption-bias auditing, infra%, harness breakdown, and missing groups).
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eta_rl.contracts.catalog import bucket_for_uid, infer_task_and_family, read_json_optional
from eta_rl.contracts.episode_summary import (
    _extract_episode_record,
    _file_signature,
    _regular_file_stat,
)
from eta_rl.contracts.health import (
    episode_task_health,
    group_audit_path,
    normalize_sha8,
    stats_task_health,
    sum_group_health,
)
from eta_rl.contracts.stats import is_infra_episode, iter_eval_stats
from eta_rl.eval.control_v1_plan import eval_plan_digest

OOD_GROUP_SIZE = 8
_SESS_DIR_RE = re.compile(r"^session-(.+)-a(\d+)-ep(\d+)$")

Episode = tuple[bool, str, str, bool, str, str]

STD_LIBERO_SUITES: frozenset[str] = frozenset({
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
})

ROBOCASA_16_ATOMIC: frozenset[str] = frozenset({
    "CoffeeSetupMug",
    "CoffeeServeMug",
    "StartCoffeeMachine",
    "TurnOnStove",
    "TurnOffStove",
    "TurnOnSinkFaucet",
    "TurnOffSinkFaucet",
    "TurnSinkSpout",
    "TurnOnMicrowave",
    "TurnOffMicrowave",
    "PickPlaceCabinetToCounter",
    "PickPlaceCounterToSink",
    "PickPlaceSinkToCounter",
    "PickPlaceMicrowaveToCounter",
    "PickPlaceCounterToStove",
    "PickPlaceStoveToCounter",
})


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _task_set(tasks: Any) -> set[str]:
    return {str(task) for task in tasks if task} if isinstance(tasks, list) else set()


def _criteria_mode_label(raw: Any) -> str:
    if isinstance(raw, bool):
        return "public_criteria" if raw else "instruction_only"
    if isinstance(raw, str) and raw in ("public_criteria", "instruction_only"):
        return raw
    return ""


def _stats_cover_group(rank: tuple[int, int], fact: dict, *, group_size: int = OOD_GROUP_SIZE) -> bool:
    return rank[1] >= group_size and fact["finalized"] and fact["task"] != "unknown" and fact.get("sf_known", False)


def classify_control_v1_suite(variant: str) -> tuple[str, str]:
    """Return ``(top_suite, sub_suite)`` cleanly separating LIBERO Std vs LIBERO-PRO."""
    if variant.startswith("libero_pro2:"):
        parts = variant.split(":")
        return "libero_pro2", f"libero_pro2:{parts[1]}" if len(parts) >= 2 else "libero_pro2"
    if variant.startswith("libero:"):
        parts = variant.split(":")
        suite = parts[1] if len(parts) >= 2 else ""
        if suite in STD_LIBERO_SUITES:
            return "libero_std", suite
        for pert in ("_object", "_swap", "_task", "_lan", "_env"):
            if suite.endswith(pert):
                return "libero_pro", f"libero_pro{pert}"
        return "libero_other", suite
    if variant.startswith("robocasa:"):
        task = variant.split(":", 1)[1]
        return "robocasa", "robocasa_atomic16" if task in ROBOCASA_16_ATOMIC else "robocasa_extra31"
    if variant.startswith("robotwin:"):
        return "robotwin", "robotwin"
    if variant.startswith("robosuite:"):
        return "robosuite", "robosuite"
    return "other", "other"


def ood_session_signatures(logs_dir: Path) -> list[list[int] | None]:
    """Return file stat signatures for session fallback invalidation checks."""
    return [
        _file_signature(_regular_file_stat(d / name))
        for d in sorted(logs_dir.glob("step_*/session-*"))
        for name in ("session.json", "traj.json")
    ]


def collect_ood_group_facts(
    ood_dir: Path,
    manifest: dict[str, Any],
    *,
    track_sessions: bool = False,
) -> tuple[dict, list, list, int, int, list | None, dict]:
    """Reconcile episode outcomes and task health at the highest attempt of each group."""
    step = int(manifest.get("step") or 0)
    exp_uids = _task_set(manifest["expected_group_uids"]) if "expected_group_uids" in manifest else None
    logs_root = ood_dir / "uni_agent_logs"
    log_attempts: dict[str, tuple[int, dict[int, dict]]] = {}
    unkeyed_logs: list[Episode] = []

    best: dict[str, tuple[tuple[int, int], list[Episode], dict]] = {}
    unkeyed_stats_eps: list[Episode] = []
    unkeyed_stats_rows = 0
    records, offsets = iter_eval_stats(ood_dir / "bus" / "stats")
    for rec in records:
        gid = str(rec.get("group_uid") or "").strip()
        if exp_uids is not None and gid and gid not in exp_uids:
            continue
        att = int(rec.get("attempt", 1) or 1)
        rews, infs = list(rec.get("rewards") or []), list(rec.get("is_infra") or [])
        task_id, fam = infer_task_and_family(
            variant=str(rec.get("variant") or ""),
            data_source=str(rec.get("data_source") or ""),
        )
        har_default = str(rec.get("harness") or "unknown")
        har_list = rec.get("harnesses") if isinstance(rec.get("harnesses"), list) else None
        crit_raw = rec.get("success_criteria_exposed")
        crit_list = crit_raw if isinstance(crit_raw, list) else None
        crit_default = _criteria_mode_label(crit_raw)
        s_eps: list[Episode] = []
        for i, r in enumerate(rews):
            rew_v = math.nan if r is None else float(r)
            inf_v = float(infs[i]) if (i < len(infs) and infs[i] is not None) else 0.0
            inf_flag = is_infra_episode(rew_v, inf_v)
            p = (not inf_flag) and (rew_v >= 1.0)
            har_ep = str(har_list[i]) if (har_list and i < len(har_list) and har_list[i]) else har_default
            cm_ep = _criteria_mode_label(crit_list[i]) if (crit_list and i < len(crit_list)) else crit_default
            s_eps.append((inf_flag, fam, har_ep, p, task_id, cm_ep))
        if not gid:
            unkeyed_stats_rows += 1
            unkeyed_stats_eps.extend(s_eps)
            continue
        rank = (att, len(s_eps))
        if gid not in best or rank >= best[gid][0]:
            health = stats_task_health(rec)
            witness = health.get("witness_path") or str(
                logs_root / group_audit_path(int(rec.get("policy_version", step)), gid, att)
            )
            finalized = rec.get("finalized") is not False and rec.get("status") not in (
                "pending",
                "running",
                "in_progress",
                "incomplete",
                "partial",
            )
            best[gid] = (
                rank,
                s_eps,
                dict(
                    health,
                    finalized=finalized,
                    task=task_id,
                    sha8=normalize_sha8(rec.get("release_sha")),
                    witness_path=witness,
                ),
            )

    signatures = None
    if (
        track_sessions
        and sum(_stats_cover_group(rank, fact) for rank, _, fact in best.values()) < manifest["ood_target_groups"]
    ):
        signatures = ood_session_signatures(logs_root)
    if logs_root.is_dir():

        def _sess_sort_key(p: Path) -> tuple[int, str, str]:
            pname = p.parent.name
            step_num = int(pname[5:]) if pname.startswith("step_") and pname[5:].isdigit() else -1
            return (step_num, pname, p.name)

        for sess_dir in sorted(logs_root.glob("step_*/session-*"), key=_sess_sort_key):
            sess = _as_dict(read_json_optional(sess_dir / "session.json"))
            m_sdir = _SESS_DIR_RE.fullmatch(sess_dir.name)
            gid = str(sess.get("group_uid") or (m_sdir.group(1) if m_sdir else "")).strip()
            raw_att = sess.get("attempt")
            att = int(raw_att) if raw_att is not None else (int(m_sdir.group(2)) if m_sdir else 1)
            if sess.get("finalized") is False or (exp_uids is not None and gid and gid not in exp_uids):
                continue
            if gid in best and (old_rank := best[gid][0])[0] >= att and _stats_cover_group(old_rank, best[gid][2]):
                continue
            traj = _as_dict(read_json_optional(sess_dir / "traj.json"))
            ri = _as_dict(_as_dict(traj.get("info")).get("reward_info"))
            verdict = _as_dict(ri.get("verdict_report"))
            gid = str(sess.get("group_uid") or ri.get("group_uid") or gid).strip()
            if exp_uids is not None and gid and gid not in exp_uids:
                continue
            if raw_att is None and ri.get("attempt") is not None:
                att = int(ri["attempt"])
            ep_keys = ("episode_idx", "episode_index", "sample_index", "session_index")
            raw_ep = next(
                (m[k] for m in (sess, ri) for k in ep_keys if m.get(k) is not None and not isinstance(m[k], bool)),
                None,
            )
            ep_idx = int(raw_ep) if raw_ep is not None else (int(m_sdir.group(3)) if m_sdir else None)
            slot = None
            if gid and ep_idx is not None:
                best_att, slot = log_attempts.setdefault(gid, (att, {}))
                if att < best_att:
                    continue
                if att > best_att:
                    slot = {}
                    log_attempts[gid] = att, slot
            if not (
                sess.get("reward_score") is not None
                or ri.get("reward") is not None
                or "success" in verdict
                or "passed" in verdict
                or sess.get("agent_status") is not None
                or sess.get("termination_kind") is not None
                or bool(ri.get("harness_invalid"))
            ):
                continue
            term = sess.get("termination_kind") or ri.get("termination_reason")
            if term in ("in_progress", "incomplete", "running") or (
                sess.get("finished") is False and not (term or sess.get("agent_status") or ri.get("timed_out"))
            ):
                continue
            ep = _extract_episode_record(ep_path=str(sess_dir / "traj.json"), session=sess, traj=traj, step_pv=step)
            ep["criteria_mode"] = _criteria_mode_label(ri.get("success_criteria_exposed"))
            if slot is None:
                unkeyed_logs.append(tuple(ep[k] for k in ("is_infra", "family", "harness", "passed", "task", "criteria_mode")))
            elif ep_idx not in slot or slot[ep_idx]["is_infra"] or not ep["is_infra"]:
                slot[ep_idx] = ep

    log_won = False
    for gid, (attempt, by_index) in log_attempts.items():
        logs = [by_index[i] for i in sorted(by_index)]
        eps = [tuple(ep[k] for k in ("is_infra", "family", "harness", "passed", "task", "criteria_mode")) for ep in logs]
        rank = (attempt, len(eps))
        old_rank, _, old = best.get(gid, ((-1, 0), [], {}))
        if rank >= old_rank:
            health = episode_task_health(logs)
            same_attempt = attempt == old_rank[0]
            if same_attempt and old.get("sf_known") and old.get("sf", 0) > health["sf"]:
                health.update({k: v for k, v in old.items() if k.startswith("sf")})
            if same_attempt:
                health["timeout"] = max(health["timeout"], old.get("timeout", 0))
            if same_attempt and old["task"] != "unknown":
                task, family = infer_task_and_family(variant=old["task"])
                eps = [
                    (inf, fam, har, passed, t, cm) if t != "unknown" else (inf, family, har, passed, task, cm)
                    for inf, fam, har, passed, t, cm in eps
                ]
            best[gid] = (
                rank,
                eps,
                dict(
                    health,
                    task=eps[0][4] if eps else old.get("task", "unknown"),
                    finalized=bool(logs) and (not same_attempt or old["finalized"]),
                    sha8=next(
                        (normalize_sha8(ep["release_sha"]) for ep in logs if ep.get("release_sha")),
                        old.get("sha8", "") if same_attempt else "",
                    ),
                ),
            )
            log_won = True
    if track_sessions and signatures is None and log_won:
        signatures = ood_session_signatures(logs_root)
    facts = {
        gid: dict(fact, group_uid=gid, attempt=rank[0], episodes=rank[1], pv=step)
        for gid, (rank, _, fact) in sorted(best.items())
    }
    groups = [best[gid][1] for gid in facts if facts[gid]["finalized"] and best[gid][1]]
    return facts, groups, max(unkeyed_stats_eps, unkeyed_logs, key=len), unkeyed_stats_rows, len(unkeyed_logs), signatures, offsets


def collect_ood_metrics(ood_dir: Path) -> dict[str, Any]:
    """Score a local/local OOD directory with exact parity to legacy ``_milestone_metrics``."""
    manifest = _as_dict(read_json_optional(ood_dir / "bus" / "ood_manifest.json"))
    facts, groups, unkeyed, unkeyed_stats_rows, unkeyed_logs_count, *_ = collect_ood_group_facts(ood_dir, manifest)
    all_eps = [ep for eps in groups for ep in eps] if groups else unkeyed
    by_task: dict[str, list[dict]] = defaultdict(list)
    for fact in facts.values():
        if fact["finalized"] and fact["episodes"] and fact["task"] != "unknown":
            by_task[fact["task"]].append(fact)

    by_fam: dict[str, list[bool]] = defaultdict(list)
    by_har: dict[str, list[bool]] = defaultdict(list)
    by_crit: dict[str, list[bool]] = defaultdict(list)
    task_passes = defaultdict(list)
    n_total = n_passed = 0
    unique_valid_tasks: set[str] = set()
    for is_inf, fam, har, passed, task_id, cm in all_eps:
        if is_inf:
            continue
        n_total += 1
        n_passed += passed
        by_fam[fam].append(passed)
        by_har[har].append(passed)
        if cm:
            by_crit[cm].append(passed)
        if task_id and task_id != "unknown":
            unique_valid_tasks.add(task_id)
            task_passes[task_id].append(passed)

    def pass_rates(buckets: dict[str, list[bool]]) -> dict[str, Any]:
        return {k: {"pass_rate": round(sum(v) / float(len(v)), 4), "n": len(v)} for k, v in sorted(buckets.items())}

    out: dict[str, Any] = {
        "pass_rate": round(n_passed / float(n_total), 4) if n_total else None,
        "n_passed": n_passed,
        "n_total": n_total,
        "n_episodes": len(all_eps),
        "n_unique_tasks": len(unique_valid_tasks),
        "unique_tasks": sorted(unique_valid_tasks),
        "by_family": pass_rates(by_fam),
        "by_harness": pass_rates(by_har),
        **({"by_criteria_mode": pass_rates(by_crit)} if by_crit else {}),
        "by_task": {
            task: {
                **sum_group_health(rows),
                "n_passed": sum(passes),
                "n_total": len(passes),
                "pass_rate": round(sum(passes) / len(passes), 4) if passes else None,
                "sf_known_valid": sum(g["valid"] for g in rows if g.get("sf_known")),
                "witness_paths": [g["witness_path"] for g in rows if g.get("witness_path")],
            }
            for task in sorted(set(by_task) | set(task_passes))
            for rows, passes in ((by_task.get(task, []), task_passes.get(task, [])),)
        },
        **(
            {
                "missing_group_uids": sorted(
                    _task_set(manifest["expected_group_uids"])
                    - {gid for gid, fact in facts.items() if fact["finalized"] and fact["episodes"]}
                )
            }
            if "expected_group_uids" in manifest
            else {}
        ),
    }
    if exp_set := _task_set(manifest.get("expected_tasks")):
        out["expected_tasks_count"] = len(exp_set)
        out["missing_tasks"] = sorted(exp_set - unique_valid_tasks)
    if unkeyed_stats_rows:
        out["unkeyed_stats_rows"] = unkeyed_stats_rows
    if unkeyed_logs_count:
        out["unkeyed_logs_count"] = unkeyed_logs_count
    if groups:
        out["n_groups"] = len(groups)
        out["min_group_episodes"] = min(map(len, groups))
        out["min_group_valid_episodes"] = min(sum(not ep[0] for ep in eps) for eps in groups)
    return out


def score_stats_records(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_group_uids: Sequence[str] | None = None,
    expected_policy_version: int | None = None,
    expected_plan_sha256: str | None = None,
    exclude_libero_env: bool = True,
) -> dict[str, Any]:
    """Score normalized bus stats records across suites, sub-suites, harnesses, and tasks.

    Keeps highest ``attempt`` per ``group_uid`` (tie-breaking on more episodes),
    uses ``is_infra_episode`` + ``reward >= 1.0`` pass semantics, fails closed
    when ``expected_policy_version`` or ``expected_plan_sha256`` mismatches, and
    reports both overall Valid SR and ``attempt==1`` Valid SR.
    """
    exp_set = set(expected_group_uids) if expected_group_uids is not None else None
    dedup: dict[str, tuple[tuple[int, int], Mapping[str, Any]]] = {}
    for rec in records:
        gid = str(rec.get("group_uid") or "").strip()
        if not gid:
            continue
        if exp_set is not None and gid not in exp_set:
            continue
        if rec.get("finalized") is False or rec.get("status") in (
            "pending",
            "running",
            "in_progress",
            "incomplete",
            "partial",
        ):
            continue
        if expected_policy_version is not None:
            raw_pv = rec.get("policy_version")
            if raw_pv is None or int(raw_pv) != int(expected_policy_version):
                raise ValueError(
                    f"Policy version mismatch for {gid}: expected {expected_policy_version}, got {raw_pv!r}"
                )
        if expected_plan_sha256:
            rec_plan = str(rec.get("plan_sha256") or "").strip()
            if rec_plan and rec_plan != expected_plan_sha256:
                raise ValueError(
                    f"Plan SHA mismatch for {gid}: expected {expected_plan_sha256}, got {rec_plan!r}"
                )
        att = int(rec.get("attempt") or 1)
        n_ep = len(rec.get("rewards") or [])
        rank = (att, n_ep)
        prev = dedup.get(gid)
        if prev is None or rank >= prev[0]:
            dedup[gid] = (rank, rec)

    excluded_env = 0
    clean: list[Mapping[str, Any]] = []
    for _, rec in dedup.values():
        var = str(rec.get("variant") or "")
        if exclude_libero_env and "_env:" in var:
            excluded_env += 1
            continue
        clean.append(rec)

    ep = ok = inf = a1_v = a1_ok = retries = exp_t = exp_n = 0
    pvs: collections.Counter[str] = collections.Counter()
    rels: collections.Counter[str] = collections.Counter()
    by_top: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    by_sub: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    by_har: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    by_var: dict[str, dict[str, Any]] = {}

    for rec in clean:
        var = str(rec.get("variant") or "")
        if not var:
            var, _ = infer_task_and_family(variant="", data_source=str(rec.get("data_source") or ""))
        top, sub = classify_control_v1_suite(var)
        rewards = list(rec.get("rewards") or [])
        is_infra = list(rec.get("is_infra") or [])
        n_ep = len(rewards)
        n_inf = 0
        n_ok = 0
        for i, raw_r in enumerate(rewards):
            rew_v = math.nan if raw_r is None else float(raw_r)
            inf_v = float(is_infra[i]) if (i < len(is_infra) and is_infra[i] is not None) else 0.0
            inf_flag = is_infra_episode(rew_v, inf_v)
            if inf_flag:
                n_inf += 1
            elif rew_v >= 1.0:
                n_ok += 1
        n_v = max(0, n_ep - n_inf)
        har_list = rec.get("harnesses")
        har = str(har_list[0]) if (isinstance(har_list, list) and har_list) else str(rec.get("harness") or "unknown")
        pvs[str(rec.get("policy_version"))] += 1
        rels[str(rec.get("release_sha") or "")[:12]] += 1
        sce = rec.get("success_criteria_exposed")
        if isinstance(sce, list):
            exp_n += len(sce)
            exp_t += sum(1 for x in sce if bool(x))
        att = int(rec.get("attempt") or 1)
        if att > 1:
            retries += 1
        else:
            a1_v += n_v
            a1_ok += n_ok

        ep += n_ep
        ok += n_ok
        inf += n_inf
        for bucket_map, key in ((by_top, top), (by_sub, sub)):
            bucket_map[key][0] += 1
            bucket_map[key][1] += n_ep
            bucket_map[key][2] += n_ok
            bucket_map[key][3] += n_inf
        by_har[har][0] += n_ep
        by_har[har][1] += n_ok
        by_har[har][2] += n_inf
        th = _as_dict(rec.get("task_health"))
        by_var[var] = {
            "group_uid": str(rec.get("group_uid") or ""),
            "ok": n_ok,
            "valid": n_v,
            "ep": n_ep,
            "inf": n_inf,
            "sr": round(100.0 * n_ok / n_v, 1) if n_v else 0.0,
            "har": har,
            "pv": rec.get("policy_version"),
            "attempt": att,
            "sf": int(th.get("sf") or 0),
            "sf_bd": int(th.get("sf_bd") or 0),
            "sf_gu": int(th.get("sf_gu") or 0),
            "sf_fv": int(th.get("sf_fv") or 0),
            "timeout": int(th.get("timeout") or 0),
        }

    valid = max(0, ep - inf)

    def _fmt_suite_map(m: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "groups": v[0],
                "eps": v[1],
                "ok": v[2],
                "valid": v[1] - v[3],
                "inf": v[3],
                "sr": round(100.0 * v[2] / max(1, v[1] - v[3]), 2),
            }
            for k, v in sorted(m.items())
        }

    out: dict[str, Any] = {
        "groups": len(clean),
        "eps": ep,
        "valid": valid,
        "ok": ok,
        "inf": inf,
        "infra_pct": round(100.0 * inf / max(1, ep), 2),
        "valid_sr": round(100.0 * ok / max(1, valid), 2),
        "raw_sr": round(100.0 * ok / max(1, ep), 2),
        "a1_valid_sr": round(100.0 * a1_ok / max(1, a1_v), 2),
        "retry_groups": retries,
        "criteria_exposed_pct": round(100.0 * exp_t / max(1, exp_n), 1),
        "excluded_env_groups": excluded_env,
        "pv": dict(pvs),
        "rel": dict(rels),
        "by_top": _fmt_suite_map(by_top),
        "by_sub": _fmt_suite_map(by_sub),
        "by_harness": {
            h: {
                "ok": v[1],
                "valid": v[0] - v[2],
                "inf": v[2],
                "sr": round(100.0 * v[1] / max(1, v[0] - v[2]), 2),
            }
            for h, v in sorted(by_har.items())
        },
        "by_variant": by_var,
    }
    if exp_set is not None:
        out["expected_groups"] = len(exp_set)
        out["missing_group_uids"] = sorted(exp_set - set(dedup.keys()))
    return out


def score_eval_roster(
    plan: Mapping[str, Any], identity: Mapping[str, Any], *,
    started: Iterable[Mapping[str, Any]] = (), done: Iterable[Mapping[str, Any]] = (),
    stats: Iterable[Mapping[str, Any]] = (), mode: str = "screen",
) -> dict[str, Any]:
    """Reconcile immutable outcomes against the full, frozen evaluation population."""
    pins = ("run_id", "plan_sha256", "checkpoint_digest", "release_sha")
    if mode not in ("screen", "formal") or identity.get("mode") != mode or any(
        not isinstance(identity.get(key), str) or not identity[key].strip() for key in pins
    ):
        raise ValueError("Missing or invalid pinned eval identity")
    if eval_plan_digest(plan) != identity["plan_sha256"] or plan.get("plan_sha256") != identity["plan_sha256"]:
        raise ValueError("Frozen eval plan SHA mismatch")
    if plan.get("step") != identity.get("step"):
        raise ValueError("Frozen eval plan step mismatch")
    groups = {g["group_uid"]: g for g in plan["groups"]}
    slots = {(uid, i): g for uid, g in groups.items() for i in range(len(g["payload"]["episodes"]))}
    if not slots or len(groups) != len(plan["groups"]):
        raise ValueError("Empty eval roster or duplicate planned groups")

    def index(rows, *, legacy=False):
        indexed = {}
        for rec in rows:
            if rec.get("finalized") is False:
                continue
            idx = rec.get("episode_idx")
            key = (rec.get("group_uid"), idx)
            if type(idx) is not int or key not in slots or key in indexed:
                raise ValueError(f"Duplicate or out-of-roster episode {key}")
            if (
                any(rec.get(field) != identity[field] for field in pins)
                or rec.get("mode", mode) != mode
                or rec.get("policy_version", plan["step"]) != plan["step"]
            ):
                raise ValueError(f"Pinned eval identity mismatch for {key}")
            execution_id = rec.get("execution_id")
            if not legacy and (not isinstance(execution_id, str) or not execution_id.strip()):
                raise ValueError(f"Missing execution_id for {key}")
            group = slots[key]
            for field, expected in (("seed", group["seeds"][idx]), ("harness", group["harness"]),
                                    ("variant", group["variant"])):
                if rec.get(field, expected) != expected:
                    raise ValueError(f"Eval {field} mismatch for {key}")
            indexed[key] = rec
        return indexed

    def stats_rows():
        for rec in stats:
            if rec.get("finalized") is False or "episodes" not in rec:
                continue
            uid = rec.get("group_uid")
            if uid not in groups:
                raise ValueError(f"Stats for unplanned group {uid}")
            episodes = rec["episodes"]
            if not isinstance(episodes, list) or any(not isinstance(ep, Mapping) for ep in episodes):
                raise ValueError(f"Invalid eval stats episodes for {uid}")
            for ep in episodes:
                if ep.get("group_uid", uid) != uid or any(k in rec and k in ep and rec[k] != ep[k] for k in pins):
                    raise ValueError(f"Conflicting eval stats header for {uid}")
                yield {**rec, **ep, "episode_idx": ep.get("episode_idx")}

    starts, completions, mirrors = index(started), index(done), index(stats_rows(), legacy=True)
    roster: dict[str, int | None] = {}
    counts: collections.Counter[str] = collections.Counter()
    infra_reasons: collections.Counter[str] = collections.Counter()
    for key, group in slots.items():
        start, finish, mirror = starts.get(key), completions.get(key), mirrors.get(key)
        if (finish and not start) or len({
            rec["execution_id"] for rec in (start, finish, mirror) if rec and rec.get("execution_id")
        }) > 1:
            raise ValueError(f"Conflicting or orphaned eval execution for {key}")
        if finish and mirror and any(finish[k] != mirror[k] for k in ("verifier_reward", "is_infra")):
            raise ValueError(f"Conflicting eval outcomes for {key}")
        result = finish or (mirror if start is None else None)
        outcome = None
        if result:
            reward, inf = float(result["verifier_reward"]), result["is_infra"]
            if inf not in (True, False) or (not inf and (not math.isfinite(reward) or reward == -999.0)):
                raise ValueError(f"Invalid eval outcome for {key}")
            if inf:
                counts["infra_unresolved"] += 1
                infra_reasons[result.get("infra_reason") or result.get("termination_kind") or "unknown"] += 1
            else:
                outcome = int(reward >= 1.0)
                counts["S" if outcome else "F"] += 1
        else:
            counts["preempted_unresolved" if start else "unstarted_missing"] += 1
        idx = key[1]
        pair_key = json.dumps([group["slot_idx"], group["variant"], group["seeds"][idx], idx])
        if pair_key in roster:
            raise ValueError(f"Duplicate paired roster slot {pair_key}")
        roster[pair_key] = outcome

    n, s, f = len(slots), counts["S"], counts["F"]
    u = n - s - f
    return {
        "mode": mode, "status": "INCOMPLETE_FORMAL_BOUNDS_ONLY" if mode == "formal" and u else "BOUNDS",
        "N": n, "S": s, "F": f, "U": u,
        **{k: counts[k] for k in ("preempted_unresolved", "infra_unresolved", "unstarted_missing")},
        "infra_reasons": dict(infra_reasons), "sr_lower": s / n, "sr_upper": (s + u) / n,
        "interval_width_pp": 100.0 * u / n, "complete_case_sr": s / (s + f) if s + f else None,
        "roster": roster,
    }


def compute_paired_manski_delta(
    roster_a: Mapping[str, int | None], roster_b: Mapping[str, int | None],
) -> dict[str, float]:
    """Bound B minus A across the same planned slots (None denotes unresolved)."""
    if not roster_a or roster_a.keys() != roster_b.keys():
        raise ValueError("Paired bounds require identical non-empty planned slots")
    lower = upper = 0
    for key, a in roster_a.items():
        b = roster_b[key]
        lower += (0 if b is None else b) - (1 if a is None else a)
        upper += (1 if b is None else b) - (0 if a is None else a)
    return {"delta_lower": lower / len(roster_a), "delta_upper": upper / len(roster_a)}


def _read_eval_markers(keys, records, kind: str):
    for key, rec in zip(keys, records, strict=True):
        uid, idx = rec["group_uid"], rec["episode_idx"]
        if not str(key).endswith(f"/eval_ep_{kind}/{bucket_for_uid(uid)}/{uid}/ep_{idx}.json"):
            raise ValueError(f"Eval marker does not match its key: {key}")
        yield rec


def _verify_eval_identity_metadata(
    meta: Mapping[str, Any],
    *,
    source: str,
    expected_plan_sha256: str | None = None,
    expected_suite: str | None = None,
    expected_preset: str | None = None,
    expected_policy_version: int | None = None,
) -> None:
    if expected_plan_sha256:
        actual = str(meta.get("plan_sha256") or "").strip()
        if actual != expected_plan_sha256:
            raise ValueError(
                f"Eval plan_sha256 mismatch in {source}: expected {expected_plan_sha256}, got {actual!r}"
            )
    if expected_suite and meta.get("suite") and str(meta["suite"]) != expected_suite:
        raise ValueError(f"Eval suite mismatch in {source}: expected {expected_suite!r}, got {meta['suite']!r}")
    if expected_preset and meta.get("preset") and str(meta["preset"]) != expected_preset:
        raise ValueError(f"Eval preset mismatch in {source}: expected {expected_preset!r}, got {meta['preset']!r}")
    if expected_policy_version is not None and meta.get("step") is not None:
        if int(meta["step"]) != int(expected_policy_version):
            raise ValueError(
                f"Eval step mismatch in {source}: expected {expected_policy_version}, got {meta['step']!r}"
            )


def score_eval_dir(
    eval_dir: Path,
    *,
    expected_group_uids: Sequence[str] | None = None,
    expected_policy_version: int | None = None,
    expected_plan_sha256: str | None = None,
    expected_suite: str | None = None,
    expected_preset: str | None = None,
    mode: str = "legacy",
) -> dict[str, Any]:
    """Score a local or local eval directory (``<eval_dir>/bus/stats``)."""
    bus_dir = eval_dir / "bus"
    stats_dir = bus_dir / "stats" if (bus_dir / "stats").is_dir() else eval_dir
    if mode != "legacy":
        def read(path):
            return json.loads(path.read_bytes())

        records, _ = iter_eval_stats(stats_dir)
        done_keys = sorted(bus_dir.glob("eval_ep_done/*/*/*.json"))
        done = list(_read_eval_markers(done_keys, map(read, done_keys), "done"))
        started_keys = sorted(bus_dir.glob("eval_ep_started/*/*/*.json"))
        started = _read_eval_markers(started_keys, map(read, started_keys), "started")
        plan, identity = read(bus_dir / "eval_plan.json"), read(bus_dir / "eval_identity.json")
        _verify_eval_identity_metadata(identity, source=str(bus_dir), expected_plan_sha256=expected_plan_sha256)
        return score_eval_roster(plan, identity, started=started, done=done, stats=records, mode=mode)
    identity = _as_dict(read_json_optional(bus_dir / "eval_identity.json"))
    manifest = _as_dict(read_json_optional(bus_dir / "ood_manifest.json"))
    if expected_plan_sha256:
        if not identity and not manifest:
            raise ValueError(
                f"Cannot verify plan_sha256={expected_plan_sha256}: missing bus/eval_identity.json in {eval_dir}"
            )
        if identity:
            _verify_eval_identity_metadata(
                identity,
                source=str(bus_dir / "eval_identity.json"),
                expected_plan_sha256=expected_plan_sha256,
                expected_suite=expected_suite,
                expected_preset=expected_preset,
                expected_policy_version=expected_policy_version,
            )
        if manifest and (not identity or any(k in manifest for k in ("plan_sha256", "suite", "preset", "step"))):
            _verify_eval_identity_metadata(
                manifest,
                source=str(bus_dir / "ood_manifest.json"),
                expected_plan_sha256=expected_plan_sha256 if (not identity or "plan_sha256" in manifest) else None,
                expected_suite=expected_suite,
                expected_preset=expected_preset,
                expected_policy_version=expected_policy_version,
            )
    records, _ = iter_eval_stats(stats_dir)
    if expected_group_uids is None and isinstance(manifest.get("expected_group_uids"), list):
        expected_group_uids = [str(x) for x in manifest["expected_group_uids"]]
    return score_stats_records(
        records,
        expected_group_uids=expected_group_uids,
        expected_policy_version=expected_policy_version,
        expected_plan_sha256=expected_plan_sha256,
    )



def format_score_markdown(report: Mapping[str, Any], *, title: str = "Control V1 Eval Report") -> str:
    """Render a compact Markdown summary from ``score_stats_records`` output."""
    if "sr_lower" in report:
        complete_case_sr = report["complete_case_sr"]
        complete_case = "N/A" if complete_case_sr is None else f"{complete_case_sr:.2%}"
        return (
            f"# {title}\n\n"
            f"**{report['status']}** · {report['mode']}\n\n"
            f"- **Manski SR interval** · [{report['sr_lower']:.2%}, {report['sr_upper']:.2%}] "
            f"({report['interval_width_pp']:.2f} pp wide)\n"
            f"- **Planned** · {report['N']} ({report['S']} successes, {report['F']} failures, {report['U']} unresolved)\n"
            f"- **Unresolved** · {report['preempted_unresolved']} preempted, "
            f"{report['infra_unresolved']} infra, {report['unstarted_missing']} unstarted\n"
            f"- **Complete-case SR** · {complete_case}\n"
        )
    lines = [
        f"# {title}",
        "",
        f"- **Groups**: `{report['groups']}`"
        + (f" / `{report['expected_groups']}`" if "expected_groups" in report else "")
        + f" | **Valid SR**: **`{report['valid_sr']:.2f}%`** (`{report['ok']}/{report['valid']}`)"
        + f" | **`attempt==1` SR**: `{report['a1_valid_sr']:.2f}%`"
        + f" | **Infra**: `{report['infra_pct']:.2f}%` (`{report['inf']}/{report['eps']}`)",
        "",
        "## By Suite",
        "| Suite | Groups | Valid Eps | Valid SR | Infra |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in (report.get("by_top") or {}).items():
        lines.append(f"| `{k}` | {v['groups']} | {v['valid']} | **{v['sr']:.2f}%** | {v['inf']} |")
    lines += [
        "",
        "## By Sub-Suite",
        "| Sub-Suite | Groups | Valid Eps | Valid SR | Infra |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in (report.get("by_sub") or {}).items():
        lines.append(f"| `{k}` | {v['groups']} | {v['valid']} | **{v['sr']:.2f}%** | {v['inf']} |")
    lines += [
        "",
        "## By Harness",
        "| Harness | Valid Eps | Valid SR | Infra |",
        "|---|---:|---:|---:|",
    ]
    for h, v in (report.get("by_harness") or {}).items():
        lines.append(f"| `{h}` | {v['valid']} | **{v['sr']:.2f}%** | {v['inf']} |")
    return "\n".join(lines) + "\n"
