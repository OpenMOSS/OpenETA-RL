"""Deterministic RLVR reward computation for Control V1 episodes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def verdict_to_reward_payload(
    *,
    verdict_dict: dict[str, Any],
    variant: str,
    seed: int,
    episode_id: str,
    desk: str,
    work_desk: str,
    agent_info: dict[str, Any] | None = None,
    harness: str | None = None,
    submitted: bool | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Map deterministic offline ``VerifierVerdict`` into RL scalar reward + metadata.

    Strictly obeys ``docs/reward-spec.md``:
    * ``accuracy`` (second return value) is ALWAYS strictly binary & non-compensatory
      (``1.0`` iff ``verdict.success``).
    * ``reward`` equals ``1.0 if passed else 0.0`` for single-goal manipulation tasks;
      for two-patch ``ObstacleWipe`` (``total_markers > 1``), averages the two exact
      independent binary patch-completion probes gated by episode safety
      (``float(safety_ok) * (0.5 * (r1 >= 0.85) + 0.5 * (r2 >= 0.85))``) to avoid
      all-zero GRPO starvation without continuous proxy shaping.
    * Workspace isolation for Track A is enforced at the OS kernel level (Landlock
      ABI v1 + ``setpriv``), never via transcript-based static reward zeroing.
    """
    verdict_report = dict(verdict_dict)
    checker_error = str(verdict_report.get("checker_error") or "").strip()
    if checker_error:
        passed = False
        reward = -999.0
        verdict_report["success"] = verdict_report["passed"] = False
    else:
        passed = bool(verdict_report.get("success", False))
        total_markers = int(verdict_report.get("total_markers", 0) or 0)
        if passed:
            reward = 1.0
        elif total_markers > 1:
            reasons_set = {str(r) for r in (verdict_report.get("failure_reasons") or ())}
            safety_ok = (
                int(verdict_report.get("obstacle_collision_steps", 0) or 0) == 0
                and int(verdict_report.get("arm_table_collision_steps", 0) or 0) == 0
                and int(verdict_report.get("force_violation_steps", 0) or 0) == 0
                and "non_finite_force_trace" not in reasons_set
                and "non_finite_torque_trace" not in reasons_set
            )
            r1_ok = float(verdict_report.get("region1_coverage", 0.0) or 0.0) >= 0.85
            r2_ok = float(verdict_report.get("region2_coverage", 0.0) or 0.0) >= 0.85
            reward = float(safety_ok) * (0.5 * float(r1_ok) + 0.5 * float(r2_ok))
        else:
            reward = 0.0
    eff_submitted = bool(submitted if submitted is not None else verdict_report.get("submitted"))
    invalid = bool(checker_error)
    extra_info: dict[str, Any] = {
        "family": "control_v1",
        "variant": variant,
        "seed": seed,
        "episode_id": episode_id,
        "desk": desk,
        "work_desk": work_desk,
        "verdict": "pass" if passed else "fail",
        "verdict_report": verdict_report,
        "coverage": verdict_report.get("coverage", 0.0),
        "failure_reasons": verdict_report.get("failure_reasons", []),
        "sft_eligible": (
            passed and eff_submitted
            and not (agent_info or {}).get("token_budget_exhausted")
            and str((agent_info or {}).get("termination_reason") or "").strip().lower() != "token_budget_exhausted"
        ),
        "harness_invalid": invalid,
        "is_infra": float(invalid),
        "workspace_escape_violation": False,
    }
    if checker_error:
        extra_info["is_crash_invalid"] = True
        extra_info["checker_error"] = checker_error
        extra_info["harness_invalid_reason"] = f"checker_error:{checker_error}"
    if submitted is not None:
        extra_info["submitted"] = bool(submitted)
        verdict_report["submitted"] = bool(submitted)
    if harness is not None:
        extra_info["harness"] = harness
    if agent_info:
        extra_info.update(
            {
                k: v
                for k, v in agent_info.items()
                if k
                in (
                    "steps",
                    "num_tool_calls",
                    "termination_reason",
                    "timeouts",
                    "errors",
                    "exit_code",
                    "timed_out",
                    "token_budget_exhausted",
                    "transport_error",
                )
            }
        )
    if eff_submitted:
        if extra_info.get("timed_out"):
            extra_info["post_submit_timed_out"] = True
            extra_info["timed_out"] = False
        if str(extra_info.get("termination_reason") or "").strip().lower() == "timeout":
            extra_info["termination_reason"] = "completed"
    return reward, float(passed), extra_info


def apply_crash_invalid_reward(
    *,
    reward: float,
    acc: float,
    extra_info: dict[str, Any],
    verdict_dict: dict[str, Any],
    agent_info: dict[str, Any] | None,
    finished: bool | None,
    submitted: bool | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Exclude harness, verifier, and transport failures from training when the outcome is invalid."""
    def invalid_reward(reason: str, **metadata: Any) -> tuple[float, float, dict[str, Any]]:
        updated = dict(extra_info, harness_invalid=True, is_infra=1.0, sft_eligible=False, **metadata)
        updated["harness_invalid_reason"] = reason
        return -999.0, 0.0, updated

    _info = agent_info or {}
    _iv = verdict_dict.get("interventions") or {}
    _obs_calls = int(_iv.get("observe_calls", 0) or 0)
    _exec_calls = int(_iv.get("execute_calls", 0) or 0)
    checker_error = str(verdict_dict.get("checker_error") or extra_info.get("checker_error") or "").strip()
    if _info.get("harness_invalid"):
        return invalid_reward(str(_info.get("harness_invalid_reason") or "harness_invalid"))
    if checker_error:
        return invalid_reward(f"checker_error:{checker_error}", checker_error=checker_error, is_crash_invalid=True)
    _submit_calls = int(_iv.get("submit_calls", 0) or 0)
    _passed = bool(verdict_dict.get("success", verdict_dict.get("passed", False)))
    _submitted = bool(
        (submitted if submitted is not None else False)
        or verdict_dict.get("submitted", False)
        or extra_info.get("submitted", False)
        or _submit_calls > 0
    )
    if _passed or _submitted:
        return reward, acc, extra_info
    _term = str(_info.get("termination_reason") or extra_info.get("termination_reason") or "").strip().lower()
    _gateway_paused = (_term == "gateway_paused") or bool(_info.get("gateway_paused"))
    _transport_error = _info.get("transport_error") if finished is False else None
    if _gateway_paused or _transport_error:
        return invalid_reward(str(
            (_info.get("gateway_pause_error") or "gateway_paused_during_weight_sync")
            if _gateway_paused else f"transport_error:{_transport_error}"
        ))
    _exit_code = _info.get("exit_code")
    _nonzero_exit = _exit_code is not None and int(_exit_code) != 0
    _timed_out = bool(_info.get("timed_out", False))
    if (
        _exec_calls == 0
        and not _timed_out
        and _term not in ("max_turns", "token_budget_exhausted")
        and (_nonzero_exit or (_obs_calls == 0 and finished is False))
    ):
        stage = "before_first_tool_call" if _obs_calls == 0 else "before_first_execute"
        return invalid_reward(f"agent_crashed_{stage}(exit_code={_exit_code})")
    return reward, acc, extra_info
