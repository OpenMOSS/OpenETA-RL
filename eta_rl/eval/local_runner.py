"""Standalone local evaluator for Control V1 (Clean MCP + 5 stock open harnesses).

Runs planned Control V1 benchmark groups locally against any OpenAI-compatible
inference server (e.g., vLLM or SGLang) with zero cloud/cluster dependencies,
writing finalized group stats to ``<output_dir>/bus/stats/local/eval_stats.jsonl``
compatible with ``eta_rl.eval.control_v1_score.score_eval_dir``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eta_rl.contracts.catalog import infer_task_and_family
from eta_rl.contracts.stats import iter_eval_stats
from eta_rl.harnesses.open_harnesses import (
    OPEN_MCP_HARNESSES,
    _sweep_uid_processes,
    _sweep_uid_tmp_entries,
    archive_episode_desk,
    harden_episode_desk_permissions,
    release_episode_uid,
    reserve_episode_uid,
    run_open_harness_against_gateway,
)
from eta_rl.rl.reward import apply_crash_invalid_reward, verdict_to_reward_payload
from eta_runtime.control_v1.backend import ControlV1Backend
from eta_runtime.control_v1.curobo_bridge import (
    EpisodeCuroboProxyServer,
    resolve_curobo_rpc_url,
    stage_curobo_client_pkg,
)
from eta_runtime.control_v1.mcp_server import running_control_v1_http_server
from eta_runtime.control_v1.pi_runner import build_prompts_from_metadata, resolve_venv_python
from eta_runtime.landlock import landlock_abi_version, stage_robot_sdk


async def run_single_episode(
    *,
    episode_spec: Mapping[str, Any],
    base_url: str,
    model_name: str,
    api_key: str,
    artifacts_root: Path,
    curobo_rpc_url: str | None = None,
) -> dict[str, Any]:
    """Execute one Control V1 episode under a stock open coding harness with kernel Landlock."""
    tk = dict(episode_spec.get("tools_kwargs") or {})
    task_cfg = dict(tk.get("task") or {})
    variant = str(task_cfg.get("variant") or episode_spec.get("variant") or "").strip()
    harness = str(episode_spec.get("harness") or "pi").strip()
    if harness not in OPEN_MCP_HARNESSES:
        raise ValueError(f"Unsupported harness {harness!r}; expected one of {OPEN_MCP_HARNESSES}")

    seed = int(task_cfg.get("seed", 0))
    tool_contract = str(task_cfg.get("tool_contract") or "clean")
    profile = str(task_cfg.get("profile") or "full")
    curobo_mode = bool(task_cfg.get("curobo_mode", True))
    curobo_interface = str(task_cfg.get("curobo_interface") or "mcp")
    raw_prompt = bool(task_cfg.get("raw_benchmark_prompt", False))
    expose_criteria = bool(task_cfg.get("expose_success_criteria", True)) and not raw_prompt
    reasoning_effort = str(
        task_cfg.get("reasoning_effort") or episode_spec.get("reasoning_effort") or "medium"
    )
    timeout_s = float(task_cfg.get("timeout_s") or 1800.0)

    ep_id = f"eval-{variant.replace(':', '_')}-s{seed}-{secrets.token_hex(4)}"
    local_desk_root = Path(os.environ.get("LOCAL_DESK_ROOT", tempfile.gettempdir()))
    local_desk_root.mkdir(parents=True, exist_ok=True)
    desk = Path(tempfile.mkdtemp(prefix="eta_eval_", dir=str(local_desk_root)))
    workspace = desk / "workspace"
    client_cfg_dir = desk / "client_cfg"
    artifacts_dir = desk / "artifacts"
    tmp_digest = hashlib.sha256(f"{ep_id}:{desk.resolve()}".encode()).hexdigest()[:16]
    short_tmp_dir = Path(f"/tmp/eta-tmp-{tmp_digest}")

    for d in (workspace, client_cfg_dir, artifacts_dir, short_tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    short_tmp_dir.chmod(0o700)

    uid: int | None = None
    lock_fd: int | None = None
    uid_swept = False
    cleaned = False
    if os.geteuid() == 0:
        uid, lock_fd = reserve_episode_uid(desk)
        os.chown(short_tmp_dir, uid, uid, follow_symlinks=False)

    enable_landlock = landlock_abi_version() >= 1
    t0 = time.monotonic()
    backend: ControlV1Backend | None = None
    curobo_proxy: EpisodeCuroboProxyServer | None = None
    try:
        py_bin = resolve_venv_python(os.environ.get("ETA_CONTROL_PYTHON") or sys.executable)
        backend = await asyncio.to_thread(
            ControlV1Backend,
            episode_id=ep_id,
            variant=variant,
            seed=seed,
            workspace_dir=workspace,
            artifact_dir=artifacts_dir,
            profile=profile,
            render_offscreen=True,
            expose_depth_files=False,
            tool_contract=tool_contract,
            episode_uid=uid,
            uid=uid,
            curobo_mode=curobo_mode,
            curobo_interface=curobo_interface,
            timeout_s=timeout_s,
            expose_success_criteria=expose_criteria,
            raw_benchmark_prompt=raw_prompt,
        )
        if uid is not None:
            await asyncio.to_thread(
                lambda: harden_episode_desk_permissions(
                    desk,
                    workspace_dir=workspace,
                    artifact_dir=artifacts_dir,
                    client_cfg_dir=client_cfg_dir,
                    uid=uid,
                )
            )

        meta = await asyncio.to_thread(backend.prompt_metadata)
        curobo_extra_env: dict[str, str] = {}
        effective_curobo_interface = "mcp"
        if backend.curobo_mode and curobo_interface == "lib":
            resolved_rpc = curobo_rpc_url or (await asyncio.to_thread(resolve_curobo_rpc_url))[0]
            robot_ymls = backend.authorized_curobo_robot_ymls()
            if not resolved_rpc or not robot_ymls:
                raise RuntimeError("curobo_interface='lib' requires ETA_CUROBO_RPC_URL and exported cuRobo YAML(s).")
            pylib_dir = await asyncio.to_thread(stage_curobo_client_pkg, short_tmp_dir / "pylib")
            curobo_proxy = EpisodeCuroboProxyServer(
                short_tmp_dir,
                uid,
                robot_ymls,
                rpc_url=resolved_rpc,
                event_logger=backend.log_curobo_lib_event,
            )
            sock_path = curobo_proxy.start()
            existing_pypath = os.environ.get("PYTHONPATH", "")
            curobo_extra_env = {
                "PYTHONPATH": os.pathsep.join(p for p in (str(pylib_dir), existing_pypath) if p),
                "ETA_CUROBO_EPISODE_SOCK": str(sock_path),
            }
            effective_curobo = True
            effective_curobo_interface = "lib"
        else:
            effective_curobo = bool(backend.curobo_mode and getattr(backend, "curobo_planner", None) is not None)

        sys_prompt, user_prompt = build_prompts_from_metadata(
            meta,
            episode_id=ep_id,
            python_bin=py_bin,
            profile=profile,
            timeout_s=timeout_s,
            has_curobo=effective_curobo,
            curobo_interface=effective_curobo_interface,
            tool_contract=tool_contract,
            has_robot_sdk=True,
            kernel_sandbox=enable_landlock,
        )
        (artifacts_dir / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")

        robot_sdk_dir = await asyncio.to_thread(stage_robot_sdk)
        sdk_link = workspace / "robot_sdk"
        if sdk_link.is_symlink() or sdk_link.exists():
            sdk_link.unlink(missing_ok=True)
        sdk_link.symlink_to(robot_sdk_dir)

        mcp_token = secrets.token_urlsafe(24)
        cfg = SimpleNamespace(
            timeout_s=timeout_s,
            thinking=reasoning_effort,
            agent=SimpleNamespace(
                model=SimpleNamespace(base_url=base_url, model_name=model_name, api_key=api_key),
                max_turns=None,
            ),
        )

        async with running_control_v1_http_server(
            backend,
            token=mcp_token,
            omit_structured_content_with_images=(harness == "codex"),
            omit_structured_content=(harness == "kimi_code"),
        ) as mcp_url:
            backend._wall_start_monotonic = time.monotonic()
            finished, agent_info = await run_open_harness_against_gateway(
                harness=harness,
                cfg=cfg,
                episode_id=ep_id,
                workspace_dir=workspace,
                client_cfg_dir=client_cfg_dir,
                artifact_dir=artifacts_dir,
                mcp_server_key="control_v1",
                mcp_url=mcp_url,
                mcp_token=mcp_token,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                py_bin=py_bin,
                uid=uid,
                tmp_dir=short_tmp_dir,
                extra_env=curobo_extra_env or None,
                enable_landlock=enable_landlock,
                robot_sdk_dir=robot_sdk_dir,
            )
            uid_swept = True

        verdict, submitted = await asyncio.to_thread(backend.evaluate_with_submit_status)
        verdict_dict = verdict.to_dict() if hasattr(verdict, "to_dict") else dict(verdict)
        passed = bool(verdict_dict.get("success"))
        archive_desk = artifacts_root / ep_id
        rew, acc, extra = verdict_to_reward_payload(
            verdict_dict=verdict_dict,
            variant=variant,
            seed=seed,
            episode_id=ep_id,
            desk=str(archive_desk),
            work_desk=str(desk),
            agent_info=agent_info,
            harness=harness,
            submitted=submitted,
        )
        rew, acc, extra = apply_crash_invalid_reward(
            reward=rew,
            acc=acc,
            extra_info=extra,
            verdict_dict=verdict_dict,
            agent_info=agent_info,
            finished=finished,
            submitted=submitted,
        )
        await archive_episode_desk(
            desk,
            archive_desk,
            artifacts_dir,
            episode_id=ep_id,
            passed=passed,
            sample_rate=1.0,
            fail_sample_rate=1.0,
            symlinks=True,
            artifact_names=("verdict.json", "episode_meta.json", "mcp_events.jsonl", "trace.npz"),
        )
        cleaned = True
        return {
            "episode_id": ep_id,
            "reward": rew,
            "acc": acc,
            "passed": passed,
            "is_infra": bool(rew == -999.0 or extra.get("is_infra") or extra.get("harness_invalid")),
            "harness_invalid": bool(extra.get("harness_invalid")),
            "harness": harness,
            "seed": seed,
            "variant": variant,
            "wall_s": round(time.monotonic() - t0, 2),
            "expose_success_criteria": expose_criteria,
            "extra_info": extra,
        }
    except Exception as exc:
        return {
            "episode_id": ep_id,
            "reward": -999.0,
            "acc": 0.0,
            "passed": False,
            "is_infra": True,
            "harness_invalid": True,
            "error": f"{type(exc).__name__}: {exc}",
            "harness": harness,
            "seed": seed,
            "variant": variant,
            "wall_s": round(time.monotonic() - t0, 2),
            "expose_success_criteria": expose_criteria,
        }
    finally:
        if curobo_proxy is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(curobo_proxy.stop)
        if backend is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(backend.close)
        if uid is not None and not uid_swept:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(_sweep_uid_processes, uid)
                _sweep_uid_tmp_entries(uid)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(shutil.rmtree, short_tmp_dir, ignore_errors=True)
            await asyncio.to_thread(shutil.rmtree, desk, ignore_errors=True)
        if lock_fd is not None:
            release_episode_uid(lock_fd, cleaned=cleaned)


async def run_eval_plan_local(
    *,
    plan_dict: Mapping[str, Any],
    output_dir: Path,
    base_url: str,
    model_name: str,
    api_key: str,
    max_concurrency: int = 1,
    limit_groups: int | None = None,
    curobo_rpc_url: str | None = None,
) -> dict[str, Any]:
    """Run all (or first ``limit_groups``) groups in an EvalPlan locally."""
    stats_root = output_dir / "bus" / "stats"
    local_stats_file = stats_root / "local" / "eval_stats.jsonl"
    artifacts_root = output_dir / "artifacts"
    local_stats_file.parent.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    plan_sha = str(plan_dict.get("plan_sha256") or "")
    existing_uids: set[str] = set()
    existing_recs, _ = iter_eval_stats(stats_root)
    for rec in existing_recs:
        if rec.get("finalized") is not False and rec.get("group_uid"):
            rec_sha = str(rec.get("plan_sha256") or "")
            if not plan_sha or not rec_sha or rec_sha == plan_sha:
                existing_uids.add(str(rec["group_uid"]))

    groups = list(plan_dict.get("groups") or [])
    if limit_groups is not None and limit_groups > 0:
        groups = groups[:limit_groups]

    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    write_lock = asyncio.Lock()
    completed = 0
    skipped = 0

    async def _run_group(group: Mapping[str, Any]) -> None:
        nonlocal completed, skipped
        uid = str(group["group_uid"])
        if uid in existing_uids:
            skipped += 1
            return

        payload = dict(group.get("payload") or {})
        episodes = list(payload.get("episodes") or [])
        ep_results: list[dict[str, Any]] = []
        for ep in episodes:
            async with sem:
                res = await run_single_episode(
                    episode_spec=ep,
                    base_url=base_url,
                    model_name=model_name,
                    api_key=api_key,
                    artifacts_root=artifacts_root / uid,
                    curobo_rpc_url=curobo_rpc_url,
                )
            ep_results.append(res)

        rewards = [-999.0 if r.get("is_infra") else float(r.get("reward", 0.0)) for r in ep_results]
        is_infra = [1.0 if r.get("is_infra") else 0.0 for r in ep_results]
        harnesses = [str(r.get("harness") or "unknown") for r in ep_results]
        criteria = [bool(r.get("expose_success_criteria", True)) for r in ep_results]
        var = str(ep_results[0].get("variant") or payload.get("variant") or "") if ep_results else ""
        ds = str(payload.get("data_source") or f"eta/control_v1/{var}")
        task_id, _ = infer_task_and_family(variant=var, data_source=ds)

        stat_doc = {
            "group_uid": uid,
            "attempt": 1,
            "finalized": True,
            "policy_version": int(plan_dict.get("step") or 0),
            "plan_sha256": plan_sha,
            "variant": var,
            "data_source": ds,
            "task": task_id,
            "harness": harnesses[0] if harnesses else "unknown",
            "harnesses": harnesses,
            "rewards": rewards,
            "is_infra": is_infra,
            "success_criteria_exposed": criteria,
            "num_episodes": len(ep_results),
            "valid_count": sum(1 for f in is_infra if f < 0.5),
            "recorded_at": time.time(),
            "episodes": ep_results,
        }
        line = json.dumps(stat_doc, ensure_ascii=False) + "\n"
        async with write_lock:
            with local_stats_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            existing_uids.add(uid)
            completed += 1

    await asyncio.gather(*(_run_group(g) for g in groups))
    return {
        "completed_groups": completed,
        "skipped_existing": skipped,
        "total_planned": len(groups),
        "stats_dir": str(stats_root),
    }
