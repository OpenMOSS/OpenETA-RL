"""Build Control V1 task rows and normalize serialized agent configs."""
from __future__ import annotations

import hashlib

from eta_rl.contracts.catalog import (
    CONTROL_V1_PRODUCTION_TIMEOUT_S,
    canonicalize_control_v1_variant,
    effective_task_timeout_s,
)
from eta_rl.harnesses.open_harnesses import DEFAULT_CONTEXT_WINDOW, MCP_HARNESSES, OPEN_MCP_HARNESSES, RUNNER_NAMES

DEFAULT_CLAUDE_MAX_TURNS = 200

_RUNNER_NAMES = dict(RUNNER_NAMES)


def drop_serialized_nulls(value):
    if isinstance(value, dict):
        return {key: drop_serialized_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [drop_serialized_nulls(item) for item in value]
    return value


def agent_config(harness: str, model: dict | None = None, *, claude_debug: bool = False) -> dict:
    if harness == "react":
        agent = {
            "name": "react",
            "max_steps": 200,
            "tools": [
                {"name": "str_replace_editor"},
                {
                    "name": "stateful_shell",
                    "command_timeout": 120,
                    "env_vars": {
                        "PAGER": "cat",
                        "GIT_PAGER": "cat",
                        "MANPAGER": "cat",
                        "TQDM_DISABLE": "1",
                        "PIP_PROGRESS_BAR": "off",
                    },
                },
                {"name": "submit"},
            ],
            "model": {"max_total_tokens": DEFAULT_CONTEXT_WINDOW},
        }
    elif harness == "claude_code":
        agent = {
            "name": "claude_code",
            "max_turns": DEFAULT_CLAUDE_MAX_TURNS,
            "run_timeout": 4800,
            "verbose": True,
            "extra_env": {
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(DEFAULT_CONTEXT_WINDOW),
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "76000",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32768",
                "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "900000",
                "API_TIMEOUT_MS": "1800000",
            },
            "model": {"max_total_tokens": DEFAULT_CONTEXT_WINDOW},
        }
        if claude_debug:
            agent["extra_args"] = ["--debug"]
    elif harness == "pi":
        agent = {
            "name": "pi",
            "model": {"max_total_tokens": DEFAULT_CONTEXT_WINDOW},
        }
    elif harness in OPEN_MCP_HARNESSES:
        agent = {
            "name": harness,
            "model": {"max_total_tokens": DEFAULT_CONTEXT_WINDOW},
        }
    else:
        raise ValueError(f"unknown ETA harness: {harness}")
    agent["model"].update(model or {})
    return agent


def _describe_variant_embodiment(variant: str, profile: str) -> tuple[str, bool, str]:
    """Return ``(robot_desc, has_set_controller, workstation_desc)`` without importing heavy sims."""
    v = str(variant)
    can_ctrl_profile = profile in ("full", "controller_only")
    if v.startswith("calvin:"):
        return ("7-DoF Franka Panda robot (kinematic)", False, "local Python workstation")
    if v.startswith("simpler:"):
        return ("WidowX-250 / Google Robot (kinematic)", False, "local Python workstation")
    if v.startswith("robotwin:"):
        return ("12-DoF dual-arm ALOHA-AgileX robot (kinematic)", False, "local Python workstation")
    if v.startswith("maniskill3:"):
        if "@" in v:
            robot_uid = v.split("@", 1)[1]
            return (f"ManiSkill3 `{robot_uid}` robot (kinematic)", False, "local Python workstation")
        return ("ManiSkill3 robot (kinematic)", False, "local Python workstation")
    if v.startswith("metaworld:"):
        return ("7-DoF Sawyer robot (kinematic)", False, "local Python workstation")
    if v.startswith("robocasa:"):
        return ("7-DoF stationary-base PandaOmron robot", can_ctrl_profile, "local Python/MuJoCo workstation")
    return ("7-DoF Franka Panda robot", can_ctrl_profile, "local Python/MuJoCo workstation")


DEFAULT_CONTROL_V1_CUROBO_RATIOS: dict[str, float] = {
    "obstacle_wipe": 1.0,
    "robosuite": 0.75,
    "libero": 0.75,
    "robocasa": 0.75,
}


def _variant_curobo_family(variant: str) -> str:
    v = str(variant).strip()
    if v in ("clear", "case_a", "case_b", "case_c"):
        return "obstacle_wipe"
    if v.startswith("robosuite:"):
        return "robosuite"
    if v.startswith(("libero:", "libero_pro:", "libero_pro2:")):
        return "libero"
    if v.startswith("robocasa:"):
        return "robocasa"
    if ":" in v:
        return v.split(":", 1)[0]
    return "other"


def _resolve_group_curobo_mode(
    variant: str,
    seed: int,
    *,
    curobo_mode: bool,
    curobo_mode_prob: float | None,
    curobo_ratios: dict[str, float] | None = None,
) -> bool:
    """Deterministically lock ``curobo_mode`` per ``(variant, seed)`` prompt group for GRPO fairness."""
    family = _variant_curobo_family(variant)
    if curobo_mode_prob is None:
        if curobo_ratios is not None and family in curobo_ratios:
            p = float(curobo_ratios[family])
        else:
            return bool(curobo_mode)
    else:
        base_p = float(curobo_mode_prob)
        if base_p <= 0.0:
            return False
        eff_ratios = DEFAULT_CONTROL_V1_CUROBO_RATIOS if curobo_ratios is None else curobo_ratios
        p = float(eff_ratios.get(family, base_p))
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    bucket = int(hashlib.sha256(f"{variant}:{int(seed)}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return bucket < p


def _resolve_group_curobo_interface(
    variant: str,
    seed: int,
    *,
    curobo_mode: bool,
    curobo_interface: str,
    curobo_lib_prob: float | None,
) -> str:
    """Deterministically lock ``curobo_interface`` per ``(variant, seed)`` prompt group for GRPO fairness."""
    if curobo_interface not in ("mcp", "lib"):
        raise ValueError(f"Unknown curobo_interface {curobo_interface!r}; expected 'mcp' or 'lib'")
    if not curobo_mode:
        return "mcp"
    if curobo_lib_prob is None:
        return curobo_interface
    p = float(curobo_lib_prob)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"curobo_lib_prob must be in [0.0, 1.0], got {curobo_lib_prob!r}")
    if p == 0.0:
        return "mcp"
    if p == 1.0:
        return "lib"
    bucket = int(hashlib.sha256(f"curobo_if:{variant}:{int(seed)}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "lib" if bucket < p else "mcp"


def make_control_v1_rows(
    variants: list[str],
    seeds: list[int],
    *,
    harness: str = "pi",
    profile: str = "full",
    timeout_s: float = 480.0,
    thinking: str = "medium",
    model: dict | None = None,
    claude_debug: bool = False,
    curobo_mode: bool = False,
    curobo_mode_prob: float | None = None,
    curobo_ratios: dict[str, float] | None = None,
    tool_contract: str = "v1",
    curobo_interface: str = "mcp",
    curobo_lib_prob: float | None = None,
    raw_benchmark_prompt: bool = False,
) -> list[dict]:
    """Build native verl/Uni-Agent parquet rows for ``control_v1`` manipulation/wiping tasks."""
    if harness not in MCP_HARNESSES:
        raise ValueError(f"control_v1 requires MCP-capable harness {MCP_HARNESSES}, got {harness!r}")
    if tool_contract not in ("v1", "legacy_pilot", "clean"):
        raise ValueError(f"Unknown tool_contract {tool_contract!r}; expected 'v1', 'legacy_pilot', or 'clean'")
    if curobo_interface not in ("mcp", "lib"):
        raise ValueError(f"Unknown curobo_interface {curobo_interface!r}; expected 'mcp' or 'lib'")

    rows: list[dict] = []
    for raw_variant in variants:
        # Canonicalize robosuite aliases (``tool_hang`` -> ``robosuite:ToolHang``) before timeout/family/curobo.
        variant = canonicalize_control_v1_variant(raw_variant)
        row_timeout_s = (
            effective_task_timeout_s(variant, timeout_s)
            if float(timeout_s) >= CONTROL_V1_PRODUCTION_TIMEOUT_S
            else float(timeout_s)
        )
        robot_desc, has_set_ctrl, ws_desc = _describe_variant_embodiment(variant, profile)
        for seed in seeds:
            row_curobo = _resolve_group_curobo_mode(
                variant,
                int(seed),
                curobo_mode=curobo_mode,
                curobo_mode_prob=curobo_mode_prob,
                curobo_ratios=curobo_ratios,
            )
            row_curobo_interface = _resolve_group_curobo_interface(
                variant,
                int(seed),
                curobo_mode=row_curobo,
                curobo_interface=curobo_interface,
                curobo_lib_prob=curobo_lib_prob,
            )
            base_tools = (
                ["`observe`", "`set_controller`", "`execute`", "`submit`"]
                if has_set_ctrl
                else ["`observe`", "`execute`", "`submit`"]
            )
            if row_curobo and row_curobo_interface == "mcp":
                base_tools.insert(-1, "`curobo_plan_motion`")
                base_tools.insert(-1, "`curobo_solve_ik`")
            tools_str = ", ".join(base_tools)
            prompt_text = (
                f"Control a {robot_desc} on task `{variant}` (seed={seed}) using the "
                f"ETA MCP server ({tools_str}) and your {ws_desc}."
            )
            agent_cfg = agent_config(harness, model, claude_debug=claude_debug)
            if harness == "claude_code":
                # Keep claude_code run_timeout strictly below Ray session_timeout_seconds so
                # timed-out sessions always reach backend.evaluate_offline() cleanly.
                agent_cfg["run_timeout"] = int(row_timeout_s)
            task = {
                "name": "control_v1",
                "variant": variant,
                "seed": int(seed),
                "profile": profile,
                "timeout_s": float(row_timeout_s),
                "thinking": thinking,
                "curobo_mode": bool(row_curobo),
                "tool_contract": tool_contract,
                "curobo_interface": row_curobo_interface,
                **({"raw_benchmark_prompt": True} if raw_benchmark_prompt else {}),
                "sandbox": {"provider": "local"},
                "agent": agent_cfg,
                "metadata": {
                    "family": "control_v1",
                    "variant": variant,
                    "seed": int(seed),
                    "curobo_mode": bool(row_curobo),
                    "tool_contract": tool_contract,
                    "curobo_interface": row_curobo_interface,
                    **({"raw_benchmark_prompt": True} if raw_benchmark_prompt else {}),
                },
            }
            rows.append(
                {
                    "prompt": [{"role": "user", "content": prompt_text}],
                    "agent_name": _RUNNER_NAMES[harness],
                    "data_source": f"eta/control_v1/{variant}",
                    "reward_model": {"style": "rule", "ground_truth": ""},
                    "extra_info": {
                        "tools_kwargs": {"task": task},
                        "task_name": "control_v1",
                        "variant": variant,
                        "seed": int(seed),
                        "harness": harness,
                        "curobo_mode": bool(row_curobo),
                        "tool_contract": tool_contract,
                        "curobo_interface": row_curobo_interface,
                        **({"raw_benchmark_prompt": True} if raw_benchmark_prompt else {}),
                        "eta": {
                            "family": "control_v1",
                            "variant": variant,
                            "difficulty_tier": "standard",
                            "expected_time_s": int(row_timeout_s),
                            "reward_mode": "mechanical",
                            "curobo_mode": bool(row_curobo),
                            "tool_contract": tool_contract,
                            "curobo_interface": row_curobo_interface,
                        },
                    },
                }
            )
    return rows
