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


def test_waypoint_count_requires_checked_tolerance():
    from types import SimpleNamespace

    from eta_runtime.control_v1.mcp_server import _v3_execute_payload

    result = SimpleNamespace(
        observation=SimpleNamespace(step=1, state={}, done=False),
        steps_executed=1, stop_trigger="duration", trace_path="trace_0001.npz",
        remaining_wall_s=None, waypoints_completed=1, guard_events=[], error=None, ik_status=None, policy_info=None,
    )
    for checked in (None, [], ["q_tol_rad"]):
        result.tolerance_checked = checked
        payload = _v3_execute_payload(SimpleNamespace(result=result), enforce_sim_time=False)
        assert payload.get("waypoints_completed") == (1 if checked else None)
        assert ("waypoints_completed" in payload) == bool(checked)


def test_dual_arm_contact_force_stops_follow_capabilities():
    import asyncio
    from types import SimpleNamespace

    from eta_runtime.control_v1.mcp_server import build_control_v1_server

    for enabled in (False, True):
        backend = SimpleNamespace(
            episode_id="test", can_set_controller=False, env=SimpleNamespace(dual_arm=True, q_home=[0.] * 14),
            _supports_force_stops=enabled, _has_ft_sensor=False, _supports_direct_torque=False, curobo_mode=False,
        )
        tools = asyncio.run(build_control_v1_server(backend).list_tools())
        execute = next(tool for tool in tools if tool.name == "execute")
        fields = execute.input_schema["properties"]["stop_conditions"]["properties"]
        for name in ("min_force_n", "max_force_n"):
            assert (name in fields) == enabled


def test_small_harness_windows_bound_generation_and_compaction():
    from eta_rl.harnesses._configs import build_deepseek_harness_patch_yaml, build_kimi_config_toml

    config = {"provider": "local", "base_url": "http://localhost/v1", "model_name": "m", "context_window": 8192}
    kimi = build_kimi_config_toml(**config, max_output_size=99999)
    assert "reserved_context_size = 4096" in kimi and "max_output_size = 2048" in kimi
    deepseek = build_deepseek_harness_patch_yaml(
        **config, mcp_server_key="control", mcp_url="http://localhost/mcp", mcp_token="test", max_tokens=99999,
    )
    assert "maxTokens: 2048" in deepseek
    for field in ("headroomTokens", "retainTokens", "maxTokens"):
        assert f"{field}: 1024" in deepseek
