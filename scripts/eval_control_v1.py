#!/usr/bin/env python3
"""Unified, portable Control V1 evaluation CLI (`plan`, `preflight`, `run`, `score`).

Evaluates any OpenAI-compatible VLM endpoint (vLLM / SGLang) on the standardized
Control V1 suites (Full-Bench 438t & OOD-72) using the Clean MCP contract and
5 open-source coding harnesses (pi, codex, kimi_code, opencode,
deepseek_harness).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eta_rl.contracts.catalog import OPEN_HARNESSES, bucket_for_uid
from eta_rl.contracts.fs import atomic_write_json
from eta_rl.contracts.stats import iter_eval_stats
from eta_rl.eval.checkpoint import inspect_checkpoint
from eta_rl.eval.control_v1_plan import (
    CANONICAL_MANIFESTS,
    EvalPlan,
    eval_plan_digest,
    load_eval_manifest,
    plan_eval_suite,
)
from eta_rl.eval.control_v1_score import format_score_markdown, score_eval_dir


def _parse_opt_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean true/false, got {raw!r}")


def _git_release_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--suite", choices=sorted(CANONICAL_MANIFESTS), default="fullbench438")
    p.add_argument("--step", type=int, default=0, help="Checkpoint step number for canonical group UIDs.")
    p.add_argument(
        "--preset",
        type=str,
        default="default",
        help="Named preset from the suite manifest (default: default, no_criteria, raw_prompt, curobo_lib).",
    )
    p.add_argument("--manifest", type=str, default=None, help="Optional custom manifest JSON override.")
    p.add_argument("--profile", choices=("full", "pose_only"), default=None)
    p.add_argument("--curobo-mode", type=_parse_opt_bool, default=None, help="true|false override.")
    p.add_argument("--curobo-interface", choices=("mcp", "lib"), default=None)
    p.add_argument("--raw-benchmark-prompt", type=_parse_opt_bool, default=None, help="true|false override.")
    p.add_argument("--expose-criteria", type=_parse_opt_bool, default=None, help="true|false override.")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "xhigh"), default=None)
    p.add_argument("--base-timeout-s", type=float, default=None)
    p.add_argument("--model-name", type=str, default="Qwen3.8-27B")


def _build_plan_from_args(args: argparse.Namespace) -> EvalPlan:
    return plan_eval_suite(
        args.suite,
        step=int(args.step),
        preset=args.preset,
        manifest_path=args.manifest,
        tool_contract="clean",
        profile=args.profile,
        curobo_mode=args.curobo_mode,
        curobo_interface=args.curobo_interface,
        raw_benchmark_prompt=args.raw_benchmark_prompt,
        expose_success_criteria=args.expose_criteria,
        reasoning_effort=args.reasoning_effort,
        base_timeout_s=args.base_timeout_s,
        model_name=args.model_name,
    )


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = _build_plan_from_args(args)
    summary = {
        "suite": plan.suite,
        "step": plan.step,
        "preset": plan.preset,
        "n_groups": plan.n_groups,
        "n_episodes": plan.n_episodes,
        "manifest_sha256": plan.manifest_sha256,
        "roster_sha256": plan.roster_sha256,
        "profile_sha256": plan.profile_sha256,
        "plan_sha256": plan.plan_sha256,
        "effective_profile": plan.effective_profile,
        "sample_uids": [g["group_uid"] for g in plan.groups[:3]],
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["written_to"] = str(out_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    checks: dict[str, Any] = {"release_sha": _git_release_sha(), "manifests": {}, "ok": True}
    for suite_name in sorted(CANONICAL_MANIFESTS):
        doc, sha = load_eval_manifest(suite_name)
        checks["manifests"][suite_name] = {
            "tasks": len(doc["tasks"]),
            "group_size": doc["group_size"],
            "default_preset": doc.get("default_preset"),
            "manifest_sha256": sha[:16],
        }
    if args.checkpoint:
        try:
            checks["checkpoint"] = inspect_checkpoint(Path(args.checkpoint))
        except Exception as exc:
            checks["checkpoint"] = {"error": str(exc)}
            checks["ok"] = False

    harnesses = {}
    for h in OPEN_HARNESSES:
        bin_name = {"kimi_code": "kimi", "deepseek_harness": "dsh"}.get(h, h)
        harnesses[h] = shutil.which(bin_name) is not None
    checks["harnesses_in_path"] = harnesses
    checks["python_executable"] = sys.executable
    checks["mujoco_gl"] = os.environ.get("MUJOCO_GL", "")
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0 if checks["ok"] else 1


def _seed_local_eval_dir(output_dir: Path, *, plan: EvalPlan, release_sha: str, checkpoint_dir: str = "") -> dict[str, Any]:
    bus = output_dir / "bus"
    (bus / "tasks").mkdir(parents=True, exist_ok=True)
    (bus / "stats").mkdir(parents=True, exist_ok=True)

    plan_path = bus / "eval_plan.json"
    atomic_write_json(plan_path, plan.to_dict())

    manifest_doc = {
        "schema_version": 1,
        "suite": plan.suite,
        "step": plan.step,
        "preset": plan.preset,
        "release_sha": release_sha,
        "checkpoint_dir": checkpoint_dir,
        "plan_sha256": plan.plan_sha256,
        "expected_group_uids": plan.expected_group_uids(),
        "expected_tasks": plan.expected_tasks(),
        "created_at": time.time(),
    }
    atomic_write_json(bus / "ood_manifest.json", manifest_doc)

    existing_uids: set[str] = set()
    records, _ = iter_eval_stats(bus / "stats")
    for rec in records:
        if rec.get("finalized") is False:
            continue
        gid = str(rec.get("group_uid") or "").strip()
        if gid:
            existing_uids.add(gid)

    seeded = 0
    now = time.time()
    for g in plan.groups:
        uid = g["group_uid"]
        if uid in existing_uids:
            continue
        task_path = bus / "tasks" / bucket_for_uid(uid) / f"grp_{uid}.json"
        if task_path.is_file():
            continue
        rec: dict[str, Any] = {
            "group_uid": uid,
            "attempt": 1,
            "dispatched_step": int(plan.step),
            "published_at": now,
            "suite_tag": g["suite_tag"],
            "eval_tag": plan.preset,
            "plan_sha256": plan.plan_sha256,
            **g["payload"],
        }
        task_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(task_path, rec)
        seeded += 1

    return {
        "seeded_groups": seeded,
        "skipped_existing": len(plan.groups) - seeded,
        "total_groups": plan.n_groups,
        "plan_path": str(plan_path),
    }


def _cmd_run(args: argparse.Namespace) -> int:
    plan = _build_plan_from_args(args)
    release_sha = _git_release_sha()
    output_dir = Path(args.output_dir).resolve()
    ckpt_info = inspect_checkpoint(Path(args.checkpoint)) if args.checkpoint else None

    preview: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "suite": plan.suite,
        "step": plan.step,
        "preset": plan.preset,
        "n_groups": plan.n_groups,
        "n_episodes": plan.n_episodes,
        "release_sha": release_sha,
        "manifest_sha256": plan.manifest_sha256,
        "profile_sha256": plan.profile_sha256,
        "plan_sha256": plan.plan_sha256,
        "effective_profile": plan.effective_profile,
        "output_dir": str(output_dir),
    }
    if ckpt_info is not None:
        preview["checkpoint"] = ckpt_info
    if args.dry_run:
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        return 0

    seed_info = _seed_local_eval_dir(
        output_dir,
        plan=plan,
        release_sha=release_sha,
        checkpoint_dir=str(Path(args.checkpoint).resolve()) if args.checkpoint else "",
    )
    preview["seeded"] = seed_info

    if args.base_url:
        from eta_rl.eval.local_runner import run_eval_plan_local

        api_key = args.api_key or os.environ.get("ETA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        run_res = asyncio.run(
            run_eval_plan_local(
                plan_dict=plan.to_dict(),
                output_dir=output_dir,
                base_url=args.base_url,
                model_name=args.model_name,
                api_key=api_key,
                max_concurrency=args.max_concurrency,
                limit_groups=args.limit_groups or None,
                curobo_rpc_url=args.curobo_rpc_url or None,
            )
        )
        preview["execution"] = run_res

    print(json.dumps(preview, indent=2, ensure_ascii=False))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    expected_uids: list[str] | None = None
    expected_pv: int | None = None
    expected_plan_sha: str | None = None
    expected_suite: str | None = None
    expected_preset: str | None = None
    if args.plan:
        plan_doc = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        if args.mode != "legacy" and plan_doc.get("plan_sha256") != eval_plan_digest(plan_doc):
            raise ValueError("Invalid plan_sha256 in --plan")
        expected_uids = [str(g["group_uid"]) for g in (plan_doc.get("groups") or [])]
        if plan_doc.get("step") is not None:
            expected_pv = int(plan_doc["step"])
        expected_plan_sha = str(plan_doc.get("plan_sha256") or "").strip() or None
        expected_suite = str(plan_doc.get("suite") or "").strip() or None
        expected_preset = str(plan_doc.get("preset") or "").strip() or None

    report = score_eval_dir(
        Path(args.eval_dir),
        expected_group_uids=expected_uids,
        expected_policy_version=expected_pv,
        expected_plan_sha256=expected_plan_sha,
        expected_suite=expected_suite,
        expected_preset=expected_preset,
        mode=args.mode,
    )

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = format_score_markdown(report, title=args.title)
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    print(md)
    return 2 if report.get("status") == "INCOMPLETE_FORMAL_BOUNDS_ONLY" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Compile a deterministic, verified eval plan (CPU-only).")
    _add_plan_args(p_plan)
    p_plan.add_argument("--out", type=str, default="", help="Optional path to write canonical plan JSON.")
    p_plan.set_defaults(func=_cmd_plan)

    p_pre = sub.add_parser("preflight", help="Verify manifests, checkpoint integrity, and local harnesses.")
    p_pre.add_argument("--checkpoint", type=str, default="", help="Optional standalone HF checkpoint dir.")
    p_pre.set_defaults(func=_cmd_preflight)

    p_run = sub.add_parser("run", help="Seed or execute a verified eval plan locally.")
    _add_plan_args(p_run)
    p_run.add_argument("--checkpoint", type=str, default="", help="Optional HF checkpoint dir for provenance.")
    p_run.add_argument("--output-dir", type=str, required=True, help="Isolated local eval output directory.")
    p_run.add_argument(
        "--base-url",
        type=str,
        default="",
        help="OpenAI-compatible /v1 endpoint (e.g. http://127.0.0.1:8000/v1). Omit to only seed tasks.",
    )
    p_run.add_argument("--api-key", type=str, default="", help="Optional API key (defaults to ETA_LLM_API_KEY/OPENAI_API_KEY).")
    p_run.add_argument("--max-concurrency", type=int, default=1, help="Max concurrent episodes when --base-url is set.")
    p_run.add_argument("--limit-groups", type=int, default=0, help="Optional max groups to run (0 = all).")
    p_run.add_argument("--curobo-rpc-url", type=str, default="", help="Optional cuRobo RPC server URL.")
    p_run.add_argument("--dry-run", action="store_true", help="Validate manifest and profile without writing.")
    p_run.set_defaults(func=_cmd_run)

    p_score = sub.add_parser("score", help="Score a completed local eval run.")
    p_score.add_argument("--eval-dir", type=str, required=True, help="Local eval dir containing bus/stats/.")
    p_score.add_argument("--plan", type=str, default="", help="Optional plan JSON to enforce expected group coverage.")
    p_score.add_argument("--title", type=str, default="Control V1 Eval Report")
    p_score.add_argument("--out-json", type=str, default="")
    p_score.add_argument("--out-md", type=str, default="")
    p_score.add_argument("--mode", choices=("legacy", "screen", "formal"), default="legacy")
    p_score.set_defaults(func=_cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
