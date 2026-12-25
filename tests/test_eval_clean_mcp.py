"""Offline unit tests for standardized Clean MCP evaluation planning and local scoring."""

from __future__ import annotations

import json
from pathlib import Path

from eta_rl.eval.control_v1_plan import load_eval_manifest, plan_eval_suite
from eta_rl.eval.control_v1_score import format_score_markdown, score_eval_dir
from eta_runtime.control_v1.schemas import (
    ExecuteInput,
    ObserveInput,
    SetControllerInput,
    SubmitInputV1,
    schema_hash,
)


def test_canonical_manifests_default_to_clean_mcp():
    for suite in ("ood72", "fullbench438"):
        doc, sha = load_eval_manifest(suite)
        assert len(sha) == 64
        assert doc["default_preset"] == "default"
        assert "baseline_release" not in doc
        plan = plan_eval_suite(suite, step=0)
        assert plan.preset == "default"
        assert plan.effective_profile["tool_contract"] == "clean"
        assert plan.effective_profile["curobo_mode"] is True
        assert plan.effective_profile["curobo_interface"] == "mcp"
        assert plan.n_groups == len(doc["tasks"])

    # Different models produce distinct plan hashes
    p_a = plan_eval_suite("ood72", step=0, model_name="ModelA")
    p_b = plan_eval_suite("ood72", step=0, model_name="ModelB")
    assert p_a.plan_sha256 != p_b.plan_sha256


def test_clean_mcp_tool_schemas():
    assert "properties" in ObserveInput.model_json_schema()
    assert "properties" in SetControllerInput.model_json_schema()
    assert "properties" in ExecuteInput.model_json_schema()
    assert "properties" in SubmitInputV1.model_json_schema()
    assert len(schema_hash()) >= 8


def test_local_eval_scorer_roundtrip(tmp_path: Path):
    plan = plan_eval_suite("ood72", step=10, preset="default")
    g0 = plan.groups[0]
    uid = g0["group_uid"]
    stat_dir = tmp_path / "bus" / "stats" / "local"
    stat_dir.mkdir(parents=True)
    rec = {
        "group_uid": uid,
        "attempt": 1,
        "finalized": True,
        "policy_version": 10,
        "plan_sha256": plan.plan_sha256,
        "variant": g0["payload"]["variant"],
        "data_source": g0["payload"]["data_source"],
        "harness": "pi",
        "harnesses": ["pi"] * 8,
        "rewards": [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        "is_infra": [0.0] * 8,
        "success_criteria_exposed": [True] * 8,
        "num_episodes": 8,
        "valid_count": 8,
        "task_health": {"valid": 8, "passed": 6, "sf_known": True},
    }
    (stat_dir / "eval_stats.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    report = score_eval_dir(tmp_path, expected_group_uids=[uid], expected_policy_version=10)
    assert report["valid"] == 8
    assert report["ok"] == 6
    assert abs(report["valid_sr"] - 75.0) < 1e-6
    md = format_score_markdown(report, title="Unit Test Eval")
    assert "Unit Test Eval" in md
