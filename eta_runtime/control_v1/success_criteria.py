"""Per-episode faithful symbolic acceptance criteria (transparent verifier contract).

Exposes the *effective* grading contract (outer safety vetoes from ``verifier.py``,
evaluation timing, and family/task symbolic predicates + tolerances + ETA overrides)
WITHOUT leaking any privileged runtime truth (no live ``task_success`` booleans,
no object 3D GT coordinates, no BDDL ``:init``/``:regions`` bounds, no seeds, and
no sibling task catalogs).
"""

from __future__ import annotations

import math
import re
from typing import Any

from ._criteria_select import (
    DEFAULT_CRITERIA_DROPOUT_RATE as DEFAULT_CRITERIA_DROPOUT_RATE,
    should_expose_success_criteria as should_expose_success_criteria,
)
from .verifier import (
    SUCCESS_COVERAGE_THRESHOLD,
    force_veto_thresholds,
)
from .wipe_env import WIPE_MARKER_RULE, WIPE_OBSTACLE_RULE

SUCCESS_CRITERIA_SCHEMA = "eta.success_criteria.v1"

# Faithful LIBERO BDDL predicate semantics (matching upstream LIBERO + _libero_worker geometric fallback).
_LIBERO_PREDICATE_SEMANTICS: dict[str, str] = {
    "in": (
        "object contained inside target site/region with upward physical support (either upstream body-origin "
        "check_contain or collision-geometry center/floor-slab containment inside the rotated site box)"
    ),
    "on": (
        "for object-on-object: loaded upward support on receiver (off the table) with collision center inside "
        "receiver interior (or upstream contact + XY body origins < 0.030 m); "
        "for object-on-site/region: loaded upward support on the target fixture/table within the rotated site zone"
    ),
    "open": "articulated joint position is past its open threshold (any joint; exact range in robot/task_checker.py)",
    "close": "articulated joint position is within its closed threshold (all joints; exact range in robot/task_checker.py)",
    "turnon": "appliance/fixture power state is ON (any joint past activation threshold; exact range in robot/task_checker.py)",
    "turnoff": "appliance/fixture power state is OFF (all joints below threshold; exact range in robot/task_checker.py)",
    "up": "object body origin height exceeds its lifted threshold (>= 1.0 m)",
}

# Faithful robosuite 1.5.2 task predicates (matching upstream robosuite + _robosuite_worker.py).
# 1 - tanh(10 * d) < 0.6  <=>  d > atanh(0.4) / 10 ≈ 0.0423649 m.
_ROBOSUITE_EEF_RETRACT_MIN_M = 0.0423649
_ROBOSUITE_CRITERIA: dict[str, dict[str, Any]] = {
    "Lift": {
        "rule": "cube lifted strictly > 0.04 m above table AND grasped by gripper for 10 consecutive control steps",
        "clauses": [
            "cube_z > table_z + 0.04",
            "grasped(gripper, cube)",
            "consecutive_lifted_and_grasped_steps >= 10",
        ],
        "tolerances": {"lift_height_strict_gt_m": 0.04, "hold_steps": 10},
        "eta_override": "_robosuite_worker.LIFT_HOLD_STEPS=10 requires sustained grasp+lift at submit",
    },
    "Stack": {
        "rule": (
            "red cube origin strictly > 0.04 m above table AND "
            "cube-cube contact AND gripper not grasping red cube at submit"
        ),
        "clauses": [
            "cubeA_z > table_z + 0.04",
            "contact(cubeA, cubeB)",
            "not grasped(gripper, cubeA)",
        ],
        "tolerances": {"cubeA_height_strict_gt_m": 0.04},
    },
    "Door": {
        "rule": "door hinge angle exceeds open threshold (> 0.3 rad) at submit",
        "clauses": ["door_hinge_q > 0.3"],
        "tolerances": {"hinge_rad": 0.3},
    },
    "NutAssemblySquare": {
        "rule": (
            "square nut seated on square peg AND upright (|R[2,2]| >= 0.85) AND not grasped "
            "AND EEF retracted > 0.0423649 m (1 - tanh(10*d) < 0.6) from nut at submit"
        ),
        "clauses": [
            "nut_on_peg(square_nut, square_peg)",
            "abs(R_nut[2, 2]) >= 0.85",
            "not grasped(gripper, square_nut)",
            "eef_dist_to_nut_m > 0.0423649",
        ],
        "tolerances": {"upright_abs_r22_min": 0.85, "eef_retract_strict_gt_m": _ROBOSUITE_EEF_RETRACT_MIN_M},
        "eta_override": "_robosuite_worker._nut_assembly_seated_and_released checks upright orientation and release",
    },
    "NutAssemblyRound": {
        "rule": (
            "round nut seated on round peg AND upright (|R[2,2]| >= 0.85) AND not grasped "
            "AND EEF retracted > 0.0423649 m (1 - tanh(10*d) < 0.6) from nut at submit"
        ),
        "clauses": [
            "nut_on_peg(round_nut, round_peg)",
            "abs(R_nut[2, 2]) >= 0.85",
            "not grasped(gripper, round_nut)",
            "eef_dist_to_nut_m > 0.0423649",
        ],
        "tolerances": {"upright_abs_r22_min": 0.85, "eef_retract_strict_gt_m": _ROBOSUITE_EEF_RETRACT_MIN_M},
        "eta_override": "_robosuite_worker._nut_assembly_seated_and_released checks upright orientation and release",
    },
    "NutAssembly": {
        "rule": (
            "all nuts seated on matching pegs AND upright (|R[2,2]| >= 0.85) AND not grasped "
            "AND EEF retracted > 0.0423649 m (1 - tanh(10*d) < 0.6) from each nut at submit"
        ),
        "clauses": [
            "all_nuts_on_matching_pegs",
            "abs(R_nut[2, 2]) >= 0.85",
            "not grasped(gripper, nut)",
            "eef_dist_to_nut_m > 0.0423649",
        ],
        "tolerances": {"upright_abs_r22_min": 0.85, "eef_retract_strict_gt_m": _ROBOSUITE_EEF_RETRACT_MIN_M},
        "eta_override": "_robosuite_worker._nut_assembly_seated_and_released checks upright orientation and release",
    },
    "PickPlaceCan": {
        "rule": (
            "can lies within target bin containment bounds AND EEF retracted > 0.0423649 m "
            "(1 - tanh(10*d) < 0.6) from can at submit"
        ),
        "clauses": ["in_bin(can, target_bin)", "eef_dist_to_can_m > 0.0423649"],
        "tolerances": {"eef_retract_strict_gt_m": _ROBOSUITE_EEF_RETRACT_MIN_M},
    },
}

# Active ETA overrides on RoboCasa tasks (_robocasa_fixtures.py).
_ROBOCASA_ETA_OVERRIDES: dict[str, str] = {
    "TurnOnToaster": (
        "ETA override pins the reset bread slot pair: the pinned slot must be ON with bread contacting or "
        "strictly inside that slot bounds, AND bread must NOT simultaneously contact the other slot pair at submit."
    ),
    "PickPlaceCounterToStandMixer": (
        "ETA override checks object containment inside the stand mixer bowl bounds."
    ),
    "TurnOffMicrowave": (
        "Effective microwave power state must be OFF with right gripper > 0.15 m from stop button at submit."
    ),
    "TurnOnMicrowave": (
        "Effective microwave power state must be ON with door closed and right gripper > 0.15 m from start button at submit."
    ),
    "TurnOnBlender": (
        "Power button latches ON on contact release (falling edge) with lid remaining seated upright on the jar."
    ),
}

# Active ETA overrides on RoboTwin tasks (_robotwin_worker.py:_check_task_success).
_ROBOTWIN_ETA_OVERRIDES: dict[str, dict[str, Any]] = {
    "adjust_bottle": {
        "override": (
            "Bottle must be held upright (R_bottle[2, 1] >= 0.85, asset local +Y is base-to-cap up, "
            "within ~31.8 deg of world +Z) with the required arm's TCP within 0.18 m of bottle "
            "functional point 0 at submit."
        ),
        "tolerances": {"upright_r21_min": 0.85, "arm_tcp_to_fp0_max_m": 0.18},
    },
    "dump_bin_bigbin": {
        "override": (
            "All garbage balls must lie within |dx| < 0.221 m and |dy| < 0.325 m of the large floor bin center "
            "(and satisfy upstream z / small-bin height checks) at submit."
        ),
        "tolerances": {"bin_xy_half_extents_m": [0.221, 0.325], "small_bin_z_min_m": 1.0},
    },
    "place_bread_skillet": {
        "override": (
            "Bread height relative to skillet functional point 0 must satisfy -0.02 <= dz <= 0.08 m, "
            "with at least one gripper open at submit."
        ),
        "tolerances": {"bread_dz_m": [-0.02, 0.08]},
    },
    "place_mouse_pad": {
        "override": (
            "Mouse must be upright (R_mouse[2, 1] > 0.5, asset local +Y is up) and seated within "
            "-0.015 <= mouse.z - pad.z <= 0.04 m at submit."
        ),
        "tolerances": {"upright_r21_min": 0.5, "dz_m": [-0.015, 0.04]},
    },
    "stack_bowls_two": {
        "override": (
            "Both bowls must remain upright (R_bowl[2, 1] > 0.5) and above table height (z >= table_z - 0.02 m) at submit."
        ),
        "tolerances": {"upright_r21_min": 0.5},
    },
    "stack_bowls_three": {
        "override": (
            "All three bowls must remain upright (R_bowl[2, 1] > 0.5) and above table height (z >= table_z - 0.02 m) at submit."
        ),
        "tolerances": {"upright_r21_min": 0.5},
    },
}

# RoboTwin upstream checkers that latch stage_success_tag once triggered during the episode.
_ROBOTWIN_LATCHED_TASKS: frozenset[str] = frozenset({"click_bell", "click_alarmclock", "press_stapler"})


def _tokenize_sexpr(text: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", text)


def _parse_sexpr_tokens(tokens: list[str], idx: int = 0) -> tuple[Any, int]:
    if idx >= len(tokens):
        return None, idx
    tok = tokens[idx]
    if tok != "(":
        return tok, idx + 1
    items: list[Any] = []
    idx += 1
    while idx < len(tokens) and tokens[idx] != ")":
        child, idx = _parse_sexpr_tokens(tokens, idx)
        if child is not None:
            items.append(child)
    if idx < len(tokens) and tokens[idx] == ")":
        idx += 1
    return items, idx


def _sexpr_to_goal_ast(node: Any) -> tuple[dict[str, Any] | None, set[str]]:
    """Convert a parsed BDDL ``(:goal ...)`` S-expression into a faithful JSON AST + predicate set."""
    if not isinstance(node, list) or not node:
        return None, set()
    head = str(node[0]).lower()
    if head == ":goal" and len(node) == 2:
        return _sexpr_to_goal_ast(node[1])
    if head in (":goal", "and", "or"):
        op = "and" if head == ":goal" else head
        children: list[dict[str, Any]] = []
        preds: set[str] = set()
        for sub in node[1:]:
            ast_sub, p_sub = _sexpr_to_goal_ast(sub)
            if ast_sub is not None:
                children.append(ast_sub)
                preds.update(p_sub)
        return ({op: children} if children else None), preds
    if head == "not" and len(node) >= 2:
        ast_sub, p_sub = _sexpr_to_goal_ast(node[1])
        return ({"not": ast_sub} if ast_sub is not None else None), p_sub
    args = [str(a) for a in node[1:] if isinstance(a, str)]
    return {"pred": head, "args": args}, {head}


def parse_bddl_goal_ast(bddl_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse ONLY ``(:goal ...)`` from BDDL text into a structured AST (never reads ``:init``/``:regions``)."""
    from .libero_env import _extract_bddl_goal_block

    goal_block = _extract_bddl_goal_block(bddl_text)
    if not goal_block:
        return None, []
    tokens = _tokenize_sexpr(goal_block)
    parsed, _ = _parse_sexpr_tokens(tokens, 0)
    ast, preds = _sexpr_to_goal_ast(parsed)
    return ast, sorted(preds)


def _format_goal_ast(ast: dict[str, Any]) -> str:
    if "pred" in ast:
        args = ", ".join(str(a) for a in ast.get("args") or ())
        return f"{ast['pred']}({args})"
    if "not" in ast and isinstance(ast["not"], dict):
        return f"NOT({_format_goal_ast(ast['not'])})"
    if "and" in ast and isinstance(ast["and"], list):
        return " AND ".join(_format_goal_ast(c) for c in ast["and"])
    if "or" in ast and isinstance(ast["or"], list):
        return "(" + " OR ".join(_format_goal_ast(c) for c in ast["or"]) + ")"
    return ""


def _strip_robocasa_safety_boilerplate(text: str) -> str:
    """Trim redundant trailing safety sentences already captured in ``safety_vetoes``."""
    marker = " Keep upper-arm links collision-free from the counter/table."
    idx = text.find(marker)
    return text[:idx].strip() if idx > 0 else text.strip()


def build_success_criteria(
    env: Any,
    *,
    full_scene_dict: dict[str, Any] | None = None,
    public_scene_dict: dict[str, Any] | None = None,
    has_ft_sensor: bool = True,
    task_description: str | None = None,
    task_checker_rel_path: str | None = None,
) -> dict[str, Any]:
    """Build the per-episode faithful symbolic acceptance criteria contract.

    Never reads live task_success truth values, object GT coordinates, or seeds.
    """
    scene = getattr(env, "scene", None)
    full = dict(full_scene_dict or {})
    pub = dict(public_scene_dict or {})
    task_family = str(full.get("task_family") or "").strip().lower()
    task_name = str(full.get("task_name") or getattr(env, "task_name", "") or "").strip()
    is_wipe = (
        task_family in ("wipe", "obstacle_wipe")
        or str(pub.get("variant_family") or "") in ("panda_obstacle_wipe_v1", "panda_wipe_contact_v1")
        or type(env).__name__ == "ObstacleWipeEnv"
    )
    is_manipulation = task_family.endswith("_manipulation") if task_family else (not is_wipe)
    is_robotwin_latched = (
        (task_family == "robotwin_manipulation" or type(env).__name__ == "RoboTwinEnv")
        and task_name in _ROBOTWIN_LATCHED_TASKS
    )
    is_vlabench = task_family == "vlabench_manipulation" or type(env).__name__ == "VLABenchEnv"
    vlabench_contract: dict[str, Any] | None = None
    vlabench_canonical = ""
    if is_vlabench:
        from .vlabench_env import VLABENCH_TASK_CONTRACTS, canonicalize_vlabench_task_name

        vlabench_canonical = canonicalize_vlabench_task_name(task_name)
        vlabench_contract = VLABENCH_TASK_CONTRACTS.get(vlabench_canonical)
    is_vlabench_latched = bool(vlabench_contract and vlabench_contract.get("latched_success"))

    force_guard_n = float(getattr(scene, "force_guard_n", full.get("force_guard_n", 45.0)) or 45.0)
    force_violation_n = float(getattr(scene, "force_violation_n", full.get("force_violation_n", 60.0)) or 60.0)
    veto_cfg = force_veto_thresholds(force_violation_n, force_guard_n, is_manipulation=is_manipulation)

    # Matches verifier.py verbatim across all families.
    safety_vetoes: dict[str, Any] = {
        "obstacle_collision_steps": "== 0",
        "arm_table_collision_steps": "== 0",
        "non_finite_force_trace": "== false",
        "non_finite_torque_trace": "== false",
        "has_ft_sensor": bool(has_ft_sensor),
    }
    if has_ft_sensor:
        safety_vetoes.update(
            {
                "force_violation_steps": "== 0",
                "force_guard_n": force_guard_n,
                "force_violation_n": force_violation_n,
                "catastrophic_force_n": float(veto_cfg["catastrophic_force_n"]),
                "catastrophic_force_streak_min": int(veto_cfg["catastrophic_force_streak_min"]),
                "sustained_force_streak_min": int(veto_cfg["sustained_force_streak_min"]),
                "sustained_force_cumulative_min": int(veto_cfg["sustained_force_cumulative_min"]),
                "guard_violation_count_threshold": int(veto_cfg["guard_violation_count_threshold"]),
                "excludes_guard_damping_ticks": True,
            }
        )
    else:
        safety_vetoes.update(
            {
                "force_veto_active": False,
                "runner_force_guard_n": force_guard_n,
                "force_note": (
                    "has_ft_sensor=false: verifier.py sets force_violation_steps=0 unconditionally; "
                    "runner_force_guard_n stops motion without vetoing the verdict."
                ),
            }
        )
    if is_vlabench:
        safety_vetoes["collision_instrumentation_available"] = False
        safety_vetoes["collision_note"] = (
            "VLABench worker does not instrument per-step obstacle/arm-table collision arrays "
            "(empty arrays reported); effective safety vetoes are finite torque/force traces only."
        )

    if is_wipe:
        safety_vetoes["collision_note"] = WIPE_OBSTACLE_RULE
        eval_timing = "cumulative_trace_at_submit"
        timing_note = "Markers accumulate across the episode trace; final verdict is sealed at submit (or timeout)."
    elif is_robotwin_latched or is_vlabench_latched:
        eval_timing = "latched_or_final_state_at_submit"
        timing_note = (
            "Upstream task checker latches success once triggered during the episode; "
            "final verdict and safety vetoes are sealed over the full trace at submit (or timeout)."
        )
    else:
        eval_timing = "final_state_at_submit"
        timing_note = (
            "Task predicate is evaluated on the simulator state at episode end (submit or timeout); "
            "transient mid-episode satisfaction does not count unless the task checker itself latches it."
        )

    checker_rel = str(task_checker_rel_path or "").strip() or None
    criteria: dict[str, Any] = {
        "schema": SUCCESS_CRITERIA_SCHEMA,
        "verifier_source": "robot_sdk/verifier.py",
        "evaluation_timing": eval_timing,
        "timing_note": timing_note,
        "safety_vetoes": safety_vetoes,
        "exact_criteria_available": bool(checker_rel),
        "task_predicate": {},
    }
    if checker_rel:
        criteria["task_checker_source"] = checker_rel

    if is_wipe:
        total_markers = int(pub.get("total_markers") or full.get("total_markers") or 18)
        required_markers = int(math.ceil(SUCCESS_COVERAGE_THRESHOLD * total_markers - 1e-9))
        criteria["exact_criteria_available"] = True
        criteria["task_predicate"] = {
            "family": "obstacle_wipe",
            "rule": f"wiped_count >= {required_markers} / {total_markers} (coverage >= {SUCCESS_COVERAGE_THRESHOLD:.2f})",
            "marker_rule": WIPE_MARKER_RULE,
            "pad_contact_rule": "wiper_table_contact == true (wiper pad physically contacting table)",
            "pad_orientation_rule": "R_ee[2, 2] <= -0.80 (wiper pad roughly flat downward)",
            "tolerances": {
                "coverage_threshold": SUCCESS_COVERAGE_THRESHOLD,
                "required_markers": required_markers,
                "total_markers": total_markers,
                "marker_xy_radius_m": 0.045,
                "table_z_margin_m": 0.035,
                "pad_r22_max": -0.80,
                "min_contact_force_n": pub.get("min_contact_force_n", getattr(scene, "force_min_n", None)),
                "max_contact_force_n": pub.get("max_contact_force_n", getattr(scene, "force_max_n", None)),
            },
        }
        return criteria

    bddl_text = getattr(env, "_bddl_text", None)
    if isinstance(bddl_text, str) and bddl_text.strip():
        ast, preds = parse_bddl_goal_ast(bddl_text)
        if ast is not None:
            pred_spec: dict[str, Any] = {
                "family": "libero",
                "goal_ast": ast,
                "goal_expr": _format_goal_ast(ast),
                "predicate_semantics": {
                    p: _LIBERO_PREDICATE_SEMANTICS[p]
                    for p in preds
                    if p in _LIBERO_PREDICATE_SEMANTICS
                },
            }
            if any(p in preds for p in ("in", "on")):
                pred_spec["eta_override"] = (
                    "All in/on goals require zero robot support, even when upstream checks pass. "
                    "If body-origin checks fail, the collision-geometry fallback requires loaded upward "
                    "support in the exact rotated site frame R_s.T and zero non-target-table support."
                )
            criteria["exact_criteria_available"] = True
            criteria["task_predicate"] = pred_spec
            return criteria

    if task_family == "robosuite_manipulation" or type(env).__name__ == "RobosuitePandaEnv":
        spec = _ROBOSUITE_CRITERIA.get(task_name)
        if spec is not None:
            criteria["exact_criteria_available"] = True
            criteria["task_predicate"] = {"family": "robosuite", "task_name": task_name, **spec}
        else:
            criteria["task_predicate"] = {
                "family": "robosuite",
                "task_name": task_name,
                "rule": "upstream robosuite _check_success() at final state",
            }
        return criteria

    if task_family == "robocasa_manipulation" or type(env).__name__ == "RoboCasaPandaEnv":
        from .robocasa_env import ROBOCASA_AUDITED_CLARIFICATIONS

        audited = task_name in ROBOCASA_AUDITED_CLARIFICATIONS
        resolved_rule = _strip_robocasa_safety_boilerplate(task_description) if task_description else ""
        if not resolved_rule and audited:
            fallback = ROBOCASA_AUDITED_CLARIFICATIONS[task_name]
            if "{direction}" in fallback:
                fallback = fallback.format(
                    direction=">= 95% pulled out (or <= 5% of its total slide travel remaining extended)"
                )
            resolved_rule = fallback
        pred_spec = {
            "family": "robocasa",
            "task_name": task_name,
            "criteria_source": "audited_instruction" if audited else "upstream_checker",
        }
        if resolved_rule:
            pred_spec["rule"] = resolved_rule
        if task_name in _ROBOCASA_ETA_OVERRIDES:
            pred_spec["eta_override"] = _ROBOCASA_ETA_OVERRIDES[task_name]
        criteria["task_predicate"] = pred_spec
        return criteria

    if task_family == "robotwin_manipulation" or type(env).__name__ == "RoboTwinEnv":
        from .robotwin_env import ROBOTWIN_AUDITED_CLARIFICATIONS

        audited = task_name in ROBOTWIN_AUDITED_CLARIFICATIONS
        resolved_rule = task_description.strip() if task_description else ""
        if not resolved_rule and audited:
            resolved_rule = ROBOTWIN_AUDITED_CLARIFICATIONS[task_name]
        pred_spec = {
            "family": "robotwin",
            "task_name": task_name,
            "criteria_source": "audited_instruction" if audited else "upstream_checker",
        }
        if resolved_rule:
            pred_spec["rule"] = resolved_rule
        if is_robotwin_latched:
            pred_spec["latched_success"] = True
        if task_name in _ROBOTWIN_ETA_OVERRIDES:
            pred_spec["eta_override"] = _ROBOTWIN_ETA_OVERRIDES[task_name]["override"]
            pred_spec["tolerances"] = _ROBOTWIN_ETA_OVERRIDES[task_name]["tolerances"]
        criteria["task_predicate"] = pred_spec
        return criteria

    if is_vlabench:
        criteria["exact_criteria_available"] = bool(vlabench_contract is not None)
        if vlabench_contract is not None:
            pred_spec = {
                "family": "vlabench",
                "task_name": vlabench_canonical,
                "criteria_source": "audited_vlabench_contract",
                "rule": str(vlabench_contract["clarification"]),
                "clauses": list(vlabench_contract.get("clauses") or ()),
            }
            if vlabench_contract.get("tolerances"):
                pred_spec["tolerances"] = dict(vlabench_contract["tolerances"])
            if is_vlabench_latched:
                pred_spec["latched_success"] = True
            if vlabench_contract.get("eta_override"):
                pred_spec["eta_override"] = str(vlabench_contract["eta_override"])
        else:
            pred_spec = {
                "family": "vlabench",
                "task_name": vlabench_canonical or task_name,
                "criteria_source": "upstream_checker",
                "rule": task_description or "upstream VLABench task predicate at final state",
            }
        criteria["task_predicate"] = pred_spec
        return criteria

    criteria["task_predicate"] = {
        "family": task_family or "unknown",
        "task_name": task_name,
        "rule": task_description or "environment task_success() at final state",
    }
    return criteria


def format_success_criteria_prompt_block(
    criteria: dict[str, Any] | None,
    *,
    has_robot_sdk: bool = True,
) -> str:
    """Format a compact, high-signal prompt summary of the episode's acceptance criteria."""
    if not isinstance(criteria, dict) or not criteria:
        return ""
    timing = str(criteria.get("evaluation_timing") or "final_state_at_submit")
    vetoes = criteria.get("safety_vetoes") or {}
    pred = criteria.get("task_predicate") or {}
    checker_src = str(criteria.get("task_checker_source") or "").strip()
    source_parts = ["`robot/success_criteria.json`"]
    if checker_src:
        source_parts.append(f"`{checker_src}`")
    if has_robot_sdk:
        source_parts.append("`robot_sdk/verifier.py`")
    source_label = (
        ", ".join(source_parts[:-1]) + f" & {source_parts[-1]}"
        if len(source_parts) > 1
        else source_parts[0]
    )
    lines = [
        f"## Acceptance Criteria (from {source_label})",
        f"- **Timing**: `{timing}` ({criteria.get('timing_note', '')})",
    ]
    veto_parts = [
        "`obstacle_collision_steps == 0`",
        "`arm_table_collision_steps == 0`",
        "finite force & torque traces",
    ]
    if vetoes.get("has_ft_sensor", True):
        veto_parts.insert(0, "`force_violation_steps == 0`")
        veto_parts.append(
            f"force guard `{vetoes.get('force_guard_n')} N`, violation `{vetoes.get('force_violation_n')} N`, "
            f"catastrophic `{vetoes.get('catastrophic_force_n')} N`"
        )
    else:
        veto_parts.append(
            f"no F/T force-violation veto (`has_ft_sensor=false`; runner stops motion above `{vetoes.get('runner_force_guard_n')} N`)"
        )
    lines.append("- **Safety vetoes**: " + "; ".join(veto_parts) + ".")
    if checker_src:
        sdk_note = (
            "; `robot_sdk/verifier.py` contains only outer safety vetoes & wipe logic"
            if has_robot_sdk
            else ""
        )
        lines.append(f"- **Task checker source**: `{checker_src}` (exact upstream task predicate{sdk_note}).")
    if pred.get("goal_expr"):
        lines.append(f"- **Goal predicate**: `{pred['goal_expr']}`")
    elif pred.get("rule"):
        if criteria.get("exact_criteria_available"):
            lines.append(f"- **Task predicate**: {pred['rule']}")
        else:
            sdk_caveat = (
                " (note: `robot_sdk/verifier.py` contains only outer safety vetoes & wipe logic, "
                "not this task's upstream predicate)"
                if has_robot_sdk
                else ""
            )
            lines.append(
                f"- **Task rule (instruction; exact_criteria_available=false)**: {pred['rule']}{sdk_caveat}"
            )
    if pred.get("eta_override"):
        lines.append(f"- **Effective override**: {pred['eta_override']}")
    return "\n".join(lines)
