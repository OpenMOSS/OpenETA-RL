"""Portable Control V1 evaluation planning, local execution, and scoring."""

from __future__ import annotations

from eta_rl.eval.checkpoint import inspect_checkpoint
from eta_rl.eval.control_v1_plan import (
    CANONICAL_MANIFESTS,
    EvalPlan,
    canonical_json_sha256,
    eval_plan_digest,
    load_eval_manifest,
    plan_eval_suite,
)
from eta_rl.eval.control_v1_score import (
    classify_control_v1_suite,
    collect_ood_group_facts,
    format_score_markdown,
    score_eval_dir,
)

__all__ = [
    "CANONICAL_MANIFESTS",
    "EvalPlan",
    "canonical_json_sha256",
    "classify_control_v1_suite",
    "collect_ood_group_facts",
    "eval_plan_digest",
    "format_score_markdown",
    "inspect_checkpoint",
    "load_eval_manifest",
    "plan_eval_suite",
    "score_eval_dir",
]
