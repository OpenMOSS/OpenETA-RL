"""Pure-function deterministic verifier & intervention attribution for control v1.

Reads ONLY persisted episode artifacts (``trace.npz``, ``episode_meta.json``, and
optional ``mcp_events.jsonl``) — never touches a live simulator or online oracle.
Computes all metrics requested in Issue #179 separately:

* task coverage (total + Region 1 + Region 2)
* end-effector tracking error (RMSE & max)
* minimum whole-arm link-to-obstacle clearance & collision counts
* contact force mean (in contact), peak, and violation counts
* joint torque peak ratio & saturation steps
* intervention attribution: pose-only vs IK/posture vs controller structure/gains vs coupled
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from . import _DUAL_MOTION_FIELDS
except ImportError:  # pragma: no cover — flat import from staged robot_sdk/
    _DUAL_MOTION_FIELDS = (
        "left_pose", "right_pose", "left_q_target", "right_q_target", "left_q_waypoints", "right_q_waypoints",
    )

import numpy as np

SUCCESS_COVERAGE_THRESHOLD = 0.85
SUSTAINED_FORCE_STREAK_MIN = 5
SUSTAINED_FORCE_CUMULATIVE_MIN = 8
CATASTROPHIC_FORCE_STREAK_MIN = 2
MANIP_SUSTAINED_FORCE_STREAK_MIN = 15
MANIP_SUSTAINED_FORCE_CUMULATIVE_MIN = 40
MANIP_GUARD_VIOLATION_COUNT_MIN = 25
MANIP_CATASTROPHIC_FORCE_STREAK_MIN = 10
MANIP_CATASTROPHIC_FORCE_MULT = 2.5
MANIP_CATASTROPHIC_FORCE_MIN_N = 250.0
GUARD_DAMPING_MODE = "guard_damping"

_REQUIRED_STEP_CHANNELS = ("force_norm_n", "torque_sat_ratio", "obstacle_collision", "arm_table_collision")
_OPTIONAL_STEP_CHANNELS = (
    "q", "dq", "ee_pos", "ee_quat_wxyz", "target_ee_pos", "cmd_torque", "actuator_force",
    "wrench_world", "min_link_clearance_m", "wiped_count", "controller_mode",
    "task_success_trace", "gripper_width_m",
)


def _max_consecutive_true(mask: np.ndarray) -> int:
    """Return longest consecutive True run length in a 1-D boolean array."""
    if mask.size == 0 or not np.any(mask):
        return 0
    best = 0
    cur = 0
    for flag in mask:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def force_veto_thresholds(
    violation_n: float,
    guard_n: float,
    *,
    is_manipulation: bool,
) -> dict[str, float | int]:
    """Return the single-source-of-truth contact-force veto thresholds for a task family."""
    if is_manipulation:
        return {
            "sustained_force_streak_min": MANIP_SUSTAINED_FORCE_STREAK_MIN,
            "sustained_force_cumulative_min": MANIP_SUSTAINED_FORCE_CUMULATIVE_MIN,
            "guard_violation_count_threshold": MANIP_GUARD_VIOLATION_COUNT_MIN,
            "catastrophic_force_n": round(
                max(max(guard_n, violation_n) * MANIP_CATASTROPHIC_FORCE_MULT, MANIP_CATASTROPHIC_FORCE_MIN_N),
                2,
            ),
            "catastrophic_force_streak_min": MANIP_CATASTROPHIC_FORCE_STREAK_MIN,
        }
    return {
        "sustained_force_streak_min": SUSTAINED_FORCE_STREAK_MIN,
        "sustained_force_cumulative_min": SUSTAINED_FORCE_CUMULATIVE_MIN,
        "guard_violation_count_threshold": 1,
        "catastrophic_force_n": round(max(max(guard_n, violation_n) * 1.5, 185.0), 2),
        "catastrophic_force_streak_min": 1,
    }


def _force_violation_steps(
    transients: int, streak: int, guards: int, peak: float,
    violation_n: float, guard_n: float, is_manipulation: bool,
    catastrophic_streak: int | None = None,
) -> int:
    cfg = force_veto_thresholds(violation_n, guard_n, is_manipulation=is_manipulation)
    sustained_streak_min = int(cfg["sustained_force_streak_min"])
    sustained_cum_min = int(cfg["sustained_force_cumulative_min"])
    guard_count_min = int(cfg["guard_violation_count_threshold"])
    cat_thresh = float(cfg["catastrophic_force_n"])
    cat_streak_min = int(cfg["catastrophic_force_streak_min"])

    if streak >= sustained_streak_min or transients >= sustained_cum_min:
        return transients
    if is_manipulation:
        if catastrophic_streak is None:
            if peak > cat_thresh:
                raise ValueError(
                    "catastrophic_streak is required when is_manipulation=True and peak > catastrophic_force_n"
                )
            eff_cat_streak = 0
        else:
            eff_cat_streak = int(catastrophic_streak)
        catastrophic = eff_cat_streak >= cat_streak_min
    else:
        eff_cat_streak = 1 if peak > cat_thresh else 0
        catastrophic = peak > cat_thresh
    if guards >= guard_count_min or catastrophic:
        return max(
            eff_cat_streak if catastrophic else 0,
            guards,
            transients if guard_n >= violation_n else 0,
        )
    return 0


@dataclass(frozen=True)
class VerifierVerdict:
    schema_version: str
    episode_id: str
    variant: str
    seed: int
    profile: str
    success: bool
    failure_reasons: list[str]
    # Task metrics
    coverage: float
    region1_coverage: float
    region2_coverage: float
    wiped_count: int
    total_markers: int
    # Tracking metrics
    ee_tracking_rmse_m: float | None
    ee_tracking_max_m: float | None
    # Whole-arm clearance & collisions
    min_link_clearance_m: float | None
    obstacle_collision_steps: int
    arm_table_collision_steps: int
    # Contact force metrics
    force_mean_in_contact_n: float
    force_peak_n: float
    force_violation_steps: int
    # Torque & saturation
    torque_peak_ratio: float
    torque_saturation_steps: int
    # Timing & episode stats
    steps_total: int
    sim_time_s: float
    # Intervention attribution
    interventions: dict[str, Any]
    # Optional checker / oracle error diagnostic (fail-closed)
    checker_error: str | None = None
    # Two-tier force diagnostics (transient >force_violation_n ticks vs sustained/guard violations)
    force_transient_steps: int = 0
    max_force_streak_steps: int = 0
    force_guard_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attribute_interventions(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify agent interventions purely from logged MCP tool calls & physical changes."""
    observe_calls = 0
    set_controller_calls = 0
    execute_calls = 0
    submit_calls = 0

    pose_only = 0
    posture_ik = 0
    controller_structure_gains = 0
    coupled = 0
    gripper_only = 0
    repeat = 0

    prev_ctrl: dict[str, Any] | None = None
    pending_posture_change = False
    pending_ctrl_change = False
    controller_modes_used: list[str] = []
    custom_code_hashes: list[str] = []
    unique_ee_targets = 0
    unique_q_targets = 0
    last_motion_sig: str | None = None

    for ev in events:
        if ev.get("type") != "tool_call":
            continue
        tool = ev.get("tool")
        args = ev.get("args") or {}
        if tool == "observe":
            observe_calls += 1
        elif tool == "submit":
            submit_calls += 1
        elif tool == "set_controller":
            set_controller_calls += 1
            after = ev.get("active_controller") or {}
            mode = after.get("mode")
            if mode and (not controller_modes_used or controller_modes_used[-1] != mode):
                controller_modes_used.append(str(mode))
            if after.get("code_sha256"):
                custom_code_hashes.append(str(after["code_sha256"]))
            if prev_ctrl is not None:
                posture_keys = ("q_null", "k_null", "kd_null", "null_weights")
                ctrl_keys = (
                    "mode",
                    "kp_pos",
                    "kp_ori",
                    "damping_ratio",
                    "kp_joint",
                    "kd_joint",
                    "force_target_z_n",
                    "k_force_z",
                    "compliance_z",
                    "code_sha256",
                    "gravity_compensation",
                )
                if any(after.get(k) != prev_ctrl.get(k) for k in posture_keys):
                    pending_posture_change = True
                if any(after.get(k) != prev_ctrl.get(k) for k in ctrl_keys):
                    pending_ctrl_change = True
            else:
                # First explicit set_controller call counts as controller intervention.
                pending_ctrl_change = True
                if after.get("q_null") is not None:
                    pending_posture_change = True
            prev_ctrl = after
        elif tool == "execute":
            execute_calls += 1
            ee_poses = args.get("ee_poses")
            q_target = args.get("q_target")
            q_waypoints = args.get("q_waypoints")
            custom_goal = args.get("custom_goal")
            dual = args.get("dual_arm")
            dual = dual if isinstance(dual, dict) else {}
            dual_motion = {k: dual[k] for k in _DUAL_MOTION_FIELDS if dual.get(k) is not None}
            has_motion = bool(dual_motion) or any(
                x is not None for x in (ee_poses, q_target, q_waypoints, custom_goal)
            )
            unique_ee_targets += len(ee_poses or ()) + sum(k.endswith("_pose") for k in dual_motion)
            unique_q_targets += bool(q_target) + len(q_waypoints or ())
            unique_q_targets += sum(
                len(v) if k.endswith("_q_waypoints") else k.endswith("_q_target")
                for k, v in dual_motion.items()
            )

            has_ctrl = pending_ctrl_change or pending_posture_change
            if has_motion:
                inferred_arm = dual.get("arm")
                if inferred_arm is None and ee_poses is not None:
                    has_l, has_r = dual.get("gripper_left") is not None, dual.get("gripper_right") is not None
                    if has_l ^ has_r:
                        inferred_arm = "left" if has_l else "right"
                motion_sig = json.dumps(
                    {
                        "ee_poses": ee_poses,
                        "q_target": q_target,
                        "q_waypoints": q_waypoints,
                        "custom_goal": custom_goal,
                        "dual_arm": {**dual_motion, "arm": inferred_arm},
                    },
                    sort_keys=True,
                )
                pose_changed = motion_sig != last_motion_sig
                last_motion_sig = motion_sig
                if pose_changed and has_ctrl:
                    coupled += 1
                elif pending_ctrl_change:
                    controller_structure_gains += 1
                elif pending_posture_change:
                    posture_ik += 1
                elif pose_changed:
                    pose_only += 1
                else:
                    repeat += 1
            elif args.get("gripper") is not None or any(
                dual.get(k) is not None for k in ("gripper_left", "gripper_right")
            ):
                if pending_ctrl_change:
                    controller_structure_gains += 1
                elif pending_posture_change:
                    posture_ik += 1
                else:
                    gripper_only += 1
            else:
                if pending_ctrl_change:
                    controller_structure_gains += 1
                elif pending_posture_change:
                    posture_ik += 1
                else:
                    repeat += 1
            pending_posture_change = False
            pending_ctrl_change = False

    return {
        "observe_calls": observe_calls,
        "set_controller_calls": set_controller_calls,
        "execute_calls": execute_calls,
        "submit_calls": submit_calls,
        "pose_only_interventions": pose_only,
        "posture_ik_interventions": posture_ik,
        "controller_structure_gains_interventions": controller_structure_gains,
        "coupled_interventions": coupled,
        "gripper_only_interventions": gripper_only,
        "repeat_interventions": repeat,
        "unique_ee_targets": unique_ee_targets,
        "unique_q_targets": unique_q_targets,
        "controller_modes_sequence": controller_modes_used,
        "custom_code_hashes": sorted(set(custom_code_hashes)),
    }


def verify_episode(
    trace_path: Path | str,
    meta_path: Path | str,
    events_path: Path | str | None = None,
) -> VerifierVerdict:
    """Pure-function deterministic verifier over persisted episode trace & metadata."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    scene = meta["scene"]
    trace = np.load(Path(trace_path), allow_pickle=False)

    timestamps = trace["sim_time_s"] if "sim_time_s" in trace else np.empty(0)
    n_steps = len(timestamps) if timestamps.ndim == 1 else 0
    sim_time_s = float(timestamps[-1]) if n_steps > 0 else 0.0

    task_family = str(scene.get("task_family", "wipe"))
    is_manipulation = task_family.endswith("_manipulation")

    raw_checker_err: Any = meta.get("checker_error")
    if not raw_checker_err and "checker_error" in trace:
        arr_ce = np.asarray(trace["checker_error"])
        raw_checker_err = arr_ce.item() if arr_ce.ndim == 0 else (str(arr_ce.tolist()) if arr_ce.size > 0 else "")
    checker_error: str | None = str(raw_checker_err).strip() if raw_checker_err else None
    if checker_error == "":
        checker_error = None

    if timestamps.ndim != 1:
        checker_error = checker_error or f"invalid_step_channel:sim_time_s:shape={timestamps.shape}"
    has_step_evidence = n_steps > 0
    if has_step_evidence:
        for channel in _REQUIRED_STEP_CHANNELS:
            shape = trace[channel].shape if channel in trace else None
            if shape != (n_steps,):
                checker_error = checker_error or f"invalid_step_channel:{channel}:expected={n_steps}:shape={shape}"
                has_step_evidence = False
                break

    # Task completion metric: either Wipe marker coverage or the environment's success check.
    wiped_mask = np.asarray(trace["final_wiped_mask"], dtype=bool) if "final_wiped_mask" in trace else np.zeros(0, dtype=bool)
    marker_region = np.asarray(trace["marker_region"], dtype=np.int32) if "marker_region" in trace else np.zeros(0, dtype=np.int32)
    final_ok = False
    if checker_error is None and "final_task_success" in trace:
        arr_ok = np.asarray(trace["final_task_success"])
        if arr_ok.dtype != np.bool_ or arr_ok.size != 1:
            if is_manipulation:
                checker_error = f"malformed_final_task_success_dtype:{arr_ok.dtype}"
        else:
            final_ok = bool(arr_ok.item())
    if checker_error is None and n_steps == 0 and (
        final_ok or any(trace[key].size for key in (*_REQUIRED_STEP_CHANNELS, *_OPTIONAL_STEP_CHANNELS) if key in trace)
    ):
        checker_error = "missing_step_evidence:sim_time_s"

    if checker_error is not None:
        total_markers = 1 if is_manipulation else int(wiped_mask.size)
        wiped_count = 0
        coverage = 0.0
        r1_cov = 0.0
        r2_cov = 0.0
    elif is_manipulation:
        total_markers = 1
        wiped_count = 1 if final_ok else 0
        coverage = 1.0 if final_ok else 0.0
        r1_cov = coverage
        r2_cov = coverage
    else:
        total_markers = int(wiped_mask.size)
        wiped_count = int(np.sum(wiped_mask))
        coverage = float(wiped_count / total_markers) if total_markers > 0 else 0.0
        r1_mask = marker_region == 1
        r2_mask = marker_region == 2
        r1_cov = float(np.sum(wiped_mask & r1_mask) / np.sum(r1_mask)) if np.any(r1_mask) else 0.0
        r2_cov = float(np.sum(wiped_mask & r2_mask) / np.sum(r2_mask)) if np.any(r2_mask) else 0.0

    # End-effector tracking error (where target_ee_pos was finite).
    ee_rmse = None
    ee_max = None
    if has_step_evidence and "ee_pos" in trace and "target_ee_pos" in trace:
        ee_pos = np.asarray(trace["ee_pos"], dtype=np.float64)
        tgt_pos = np.asarray(trace["target_ee_pos"], dtype=np.float64)
        valid = np.all(np.isfinite(tgt_pos), axis=1)
        if np.any(valid):
            errs = np.linalg.norm(tgt_pos[valid] - ee_pos[valid], axis=1)
            ee_rmse = round(float(np.sqrt(np.mean(errs**2))), 5)
            ee_max = round(float(np.max(errs)), 5)

    # Clearance & collision metrics.
    min_clearance = None
    if has_step_evidence and "min_link_clearance_m" in trace:
        clr = np.asarray(trace["min_link_clearance_m"], dtype=np.float64)
        finite = clr[np.isfinite(clr)]
        if finite.size > 0:
            min_clearance = round(float(np.min(finite)), 5)
    obs_coll_steps = int(np.sum(trace["obstacle_collision"])) if has_step_evidence else 0
    arm_tbl_coll_steps = int(np.sum(trace["arm_table_collision"])) if has_step_evidence else 0

    # Contact force metrics.
    non_finite_force = False
    if has_step_evidence:
        forces = np.asarray(trace["force_norm_n"], dtype=np.float64)
        non_finite_force = bool(np.any(~np.isfinite(forces)))
        finite_mask = np.isfinite(forces)
        finite_forces = forces[finite_mask]
        in_contact = finite_mask & (forces >= 1.0)
        force_mean = float(np.mean(forces[in_contact])) if np.any(in_contact) else 0.0
        force_peak = float(np.max(finite_forces)) if finite_forces.size > 0 else 0.0
        force_viol_thresh = float(scene["force_violation_n"])
        force_guard_thresh = float(scene.get("force_guard_n", force_viol_thresh + 15.0))
        if bool(scene.get("has_ft_sensor", True)):
            active = finite_mask
            if "controller_mode" in trace and trace["controller_mode"].shape == forces.shape:
                active = finite_mask & (trace["controller_mode"] != GUARD_DAMPING_MODE)
            over_viol_mask = active & (forces > force_viol_thresh)
            over_guard_mask = active & (forces > force_guard_thresh)
            veto_cfg = force_veto_thresholds(
                force_viol_thresh, force_guard_thresh, is_manipulation=is_manipulation
            )
            catastrophic_thresh = float(veto_cfg["catastrophic_force_n"])
            over_cat_mask = active & (forces > catastrophic_thresh)
            force_transient_steps = int(np.sum(over_viol_mask))
            max_force_streak_steps = _max_consecutive_true(over_viol_mask)
            max_catastrophic_streak_steps = _max_consecutive_true(over_cat_mask)
            force_guard_steps = int(np.sum(over_guard_mask))
            force_viol_steps = _force_violation_steps(
                force_transient_steps, max_force_streak_steps, force_guard_steps, force_peak,
                force_viol_thresh, force_guard_thresh, is_manipulation,
                catastrophic_streak=max_catastrophic_streak_steps,
            )
        else:
            force_viol_steps = 0
            force_transient_steps = 0
            max_force_streak_steps = 0
            force_guard_steps = 0
    else:
        force_mean = 0.0
        force_peak = 0.0
        force_viol_steps = 0
        force_transient_steps = 0
        max_force_streak_steps = 0
        force_guard_steps = 0

    # Torque & saturation.
    non_finite_torque = False
    if has_step_evidence:
        sat = np.asarray(trace["torque_sat_ratio"], dtype=np.float64)
        non_finite_torque = bool(np.any(~np.isfinite(sat)))
        finite_sat = sat[np.isfinite(sat)]
        torque_peak_ratio = float(np.max(finite_sat)) if finite_sat.size > 0 else 0.0
        torque_sat_steps = int(np.sum(np.isfinite(sat) & (sat >= 0.99)))
    else:
        torque_peak_ratio = 0.0
        torque_sat_steps = 0

    # Intervention attribution from MCP event log (if provided).
    events: list[dict[str, Any]] = []
    if events_path is not None and Path(events_path).is_file():
        for line in Path(events_path).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                events.append(json.loads(s))
    interventions = attribute_interventions(events)

    failure_reasons: list[str] = []
    if checker_error is not None:
        failure_reasons.append(f"checker_error:{checker_error}")
    elif is_manipulation:
        if coverage < 1.0:
            failure_reasons.append(f"task_success=False ({scene.get('task_name', scene['variant'])})")
    else:
        if coverage < SUCCESS_COVERAGE_THRESHOLD:
            failure_reasons.append(f"coverage {coverage:.2%} < {SUCCESS_COVERAGE_THRESHOLD:.0%}")
    if obs_coll_steps > 0:
        failure_reasons.append(f"obstacle_collision_steps={obs_coll_steps}")
    if arm_tbl_coll_steps > 0:
        failure_reasons.append(f"arm_table_collision_steps={arm_tbl_coll_steps}")
    if force_viol_steps > 0:
        failure_reasons.append(
            f"force_violation_steps={force_viol_steps} "
            f"(peak={force_peak:.1f}N, streak={max_force_streak_steps}, guard={force_guard_steps})"
        )
    if non_finite_force:
        failure_reasons.append("non_finite_force_trace")
    if non_finite_torque:
        failure_reasons.append("non_finite_torque_trace")

    return VerifierVerdict(
        schema_version=str(meta.get("schema_version", "eta.control.v1")),
        episode_id=str(meta["episode_id"]),
        variant=str(scene["variant"]),
        seed=int(scene["seed"]),
        profile=str(meta.get("profile", "full")),
        success=len(failure_reasons) == 0,
        failure_reasons=failure_reasons,
        coverage=round(coverage, 4),
        region1_coverage=round(r1_cov, 4),
        region2_coverage=round(r2_cov, 4),
        wiped_count=wiped_count,
        total_markers=total_markers,
        ee_tracking_rmse_m=ee_rmse,
        ee_tracking_max_m=ee_max,
        min_link_clearance_m=min_clearance,
        obstacle_collision_steps=obs_coll_steps,
        arm_table_collision_steps=arm_tbl_coll_steps,
        force_mean_in_contact_n=round(force_mean, 3),
        force_peak_n=round(force_peak, 3),
        force_violation_steps=force_viol_steps,
        torque_peak_ratio=round(torque_peak_ratio, 4),
        torque_saturation_steps=torque_sat_steps,
        steps_total=n_steps,
        sim_time_s=round(sim_time_s, 4),
        interventions=interventions,
        checker_error=checker_error,
        force_transient_steps=force_transient_steps,
        max_force_streak_steps=max_force_streak_steps,
        force_guard_steps=force_guard_steps,
    )
