"""Pure robot-only ALOHA-AgileX control, kinematics, joint-limit, and contact-force helpers for RoboTwin.

Exposed read-only inside ``workspace/robot_sdk/_robotwin_control.py`` (zero task, scene,
asset, or verifier logic) so agents can inspect exact RoboTwin joint-limit clamping,
Pinocchio IK tolerances/branch rules, gripper slew rate, and 3D arm contact-force filtering.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

if __package__:
    from .control_math import orientation_error_world, quat_wxyz_to_rot
else:
    try:
        from control_math import orientation_error_world, quat_wxyz_to_rot
    except ModuleNotFoundError as exc:
        if exc.name != "control_math":
            raise
        from robot_sdk.control_math import orientation_error_world, quat_wxyz_to_rot

PHYSICS_SUBSTEPS = 4  # 4 x 4 ms (250 Hz) = 16 ms control step (62.5 Hz)
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.09  # 2 * 0.045 m jaw travel from aloha-agilex config.yml
GRIPPER_SLEW_STEP = 0.08  # ~0.20 s full [0, 1] travel at 62.5 Hz
MAX_ARM_JOINT_ABS_RAD = math.pi
ALOHA_JOINT2_MIN_RAD = -0.25  # Physical shoulder-elevation stop near -0.258..-0.261 rad
ALOHA_JOINT3_MIN_RAD = -0.05  # Physical ARX5 elbow stop (fl_link1<->fl_link3 / fl_link2<->fl_link4 contact at -0.05..-0.06 rad; keeps q_home=0.0 interior)
ALOHA_JOINT4_MIN_RAD = -1.82  # ARX5 j4 self-collision onset at -1.83 rad (j5=0) / -1.78 rad (j5=0.8)
ALOHA_JOINT4_MAX_RAD = 1.75  # ARX5 fl_link3<->fl_link5 self-collision onset at +1.74..+1.77 rad
ALOHA_JOINT5_ABS_RAD = 0.5 * math.pi  # ARX5 j5 physically collides with forearm near -1.61 rad
MAX_STEP_DQ_RAD = 0.10  # Cap single-tick Cartesian IK joint step to prevent arm flinging
MAX_CONTINUOUS_IK_DQ_RAD = 3.25  # Allow legitimate ~pi wrist flips while guarding small-step branch jumps
IK_POS_TOL_M = 0.015
IK_ORI_TOL_RAD = 0.15
IK_MAX_ITERATIONS = 120
IK_CONVERGED_POS_TOL_M = 0.005
IK_CONVERGED_ORI_TOL_RAD = 0.05
IK_EARLY_ACCEPT_MAX_DQ_RAD = 0.65
CONTINUOUS_IK_MIN_DQ_ENVELOPE_RAD = 0.65
CONTINUOUS_IK_POS_DQ_GAIN = 9.0
CONTINUOUS_IK_ORI_DQ_GAIN = 1.2
CONTINUOUS_IK_HOLD_POS_TOL_M = 1e-3
CONTINUOUS_IK_HOLD_ORI_TOL_RAD = 1e-2
CONTINUOUS_IK_DLS_DAMPING = 0.01
CONTINUOUS_IK_DLS_MAX_DQ_RAD = 0.08
ALOHA_ELBOW_UP_SEED_ARM: tuple[float, ...] = (0.0, 1.2, 1.6, -1.0, 0.0, 0.0)
ALOHA_ELBOW_DOWN_J2_RAD = 0.50
ALOHA_ELBOW_UP_MIN_J3_RAD = 0.35
ALOHA_ELBOW_CLEARANCE_M = 0.025  # link3 collision sphere radius above tabletop
ALPHA_FT_EMA = 0.25  # 62.5 Hz causal 1st-order low-pass filter on rising contact (~48 ms)
ALPHA_FT_RELEASE_EMA = 0.75  # Fast release decay when contact clears so stale EMA never traps retreats
MAX_SUBSTEP_CONTACT_FORCE_N = 1000.0  # Clamp non-physical single-substep PhysX rigid solver spikes (e.g. 78k N)
MAX_ARM_JOINT_SLEW_RAD_S = 2.5  # Shared ALOHA arm joint-target slew cap (rad/s)
MAX_ARM_JOINT_VEL_RAD_S = 15.0
MIN_SOLVER_VELOCITY_ITERATIONS = 4  # Raise PhysX velocity iterations from 1 -> 4 for 100:1 mass-ratio multi-hull contacts
MAX_DYNAMIC_BODY_LIN_VEL_M_S = 3.0  # Substep safety cap on dynamic scene rigid bodies (> 35 cm freefall 2.62 m/s)
MAX_DYNAMIC_BODY_ANG_VEL_RAD_S = 25.0  # Substep angular-speed safety cap (~4 rev/s) on dynamic scene rigid bodies
ARM_DRIVE_FORCE_LIMIT_NM = 80.0  # Finite PD torque limit for aloha-agilex arm joints (replaces SAPIEN unlimited default)
GRIPPER_DRIVE_FORCE_LIMIT_N = 50.0  # Finite PD force limit for aloha-agilex prismatic finger joints
MAX_ARM_DRIVE_STIFFNESS = 5000.0
MAX_ARM_DRIVE_DAMPING = 500.0
MAX_GRIPPER_DRIVE_STIFFNESS = 5000.0
MAX_GRIPPER_DRIVE_DAMPING = 500.0
MIN_GRIPPER_SLEW_STEP = 0.001
MAX_GRIPPER_SLEW_STEP = 0.2
_FIXED_BASE_LINK_NAMES: frozenset[str] = frozenset({"base_link", "fl_base_link", "fr_base_link", "box_link"})


def _valid_limit_pair(lo: float, hi: float) -> bool:
    return math.isfinite(lo) and math.isfinite(hi) and lo < hi


def _parse_urdf_joint_limits(urdf_text: str) -> dict[str, tuple[float, float]]:
    """Parse finite, ordered joint bounds, retaining entries before malformed XML bounds."""
    limits: dict[str, tuple[float, float]] = {}
    try:
        for joint in ET.fromstring(urdf_text).findall("joint"):
            name, limit = joint.get("name"), joint.find("limit")
            if name and limit is not None and "lower" in limit.attrib and "upper" in limit.attrib:
                lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                if _valid_limit_pair(lo, hi):
                    limits[name] = (lo, hi)
    except Exception:
        pass
    return limits


def _collect_finger_joint_indices(
    active_joints: list[Any],
    arm_joints: dict[str, list[Any]],
    raw_full_qlimits: np.ndarray,
) -> tuple[dict[str, list[int]], dict[str, list[float]]]:
    """Identify prismatic parallel-jaw finger joints per arm, excluding mobile-base wheels."""
    arm_joint_ids = {arm: {id(j) for j in joints} for arm, joints in arm_joints.items()}
    arm_joint_names = {arm: {j.get_name() for j in joints} for arm, joints in arm_joints.items()}
    finger_idx = {arm: [] for arm in ("left", "right")}
    finger_signs = {arm: [] for arm in finger_idx}
    for idx_j, jnt in enumerate(active_joints):
        jname = jnt.get_name()
        jlow = jname.lower()
        if "wheel" in jlow or "castor" in jlow:
            continue
        for arm, prefix in (("left", "fl_"), ("right", "fr_")):
            if id(jnt) in arm_joint_ids[arm] or jname in arm_joint_names[arm]:
                continue
            is_aloha_finger = jname in (f"{prefix}joint7", f"{prefix}joint8")
            is_named_finger = (
                jname.startswith(prefix) or arm in jlow
            ) and ("finger" in jlow or "gripper" in jlow)
            if is_aloha_finger or is_named_finger:
                finger_idx[arm].append(idx_j)
                lo, hi = raw_full_qlimits[idx_j, :2] if idx_j < len(raw_full_qlimits) else (0.0, 0.045)
                lo, hi = float(lo), float(hi)
                sign = -1.0 if math.isfinite(lo) and math.isfinite(hi) and lo < -abs(hi) else 1.0
                finger_signs[arm].append(sign)
                break
    return finger_idx, finger_signs


def _clamp_physical_arm_limits(
    joint_names: list[str],
    raw_qlimits: np.ndarray,
    urdf_limits: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Intersect SAPIEN, URDF and physical limits within ``[-pi, pi]``."""
    out = np.asarray(raw_qlimits, dtype=np.float64).copy()
    for i, jname in enumerate(joint_names):
        sap_lo, sap_hi = float(out[i, 0]), float(out[i, 1])
        abs_cap = ALOHA_JOINT5_ABS_RAD if jname.endswith("_joint5") or jname == "joint5" else MAX_ARM_JOINT_ABS_RAD
        lo, hi = -abs_cap, abs_cap
        for lower, upper in ((sap_lo, sap_hi), urdf_limits.get(jname, (0.0, 0.0))):
            if _valid_limit_pair(lower, upper):
                lo, hi = max(lo, lower), min(hi, upper)
        if jname.endswith("_joint2") or jname == "joint2":
            lo = max(lo, ALOHA_JOINT2_MIN_RAD)
        elif jname.endswith("_joint3") or jname == "joint3":
            lo = max(lo, ALOHA_JOINT3_MIN_RAD)
        elif jname.endswith("_joint4") or jname == "joint4":
            lo = max(lo, ALOHA_JOINT4_MIN_RAD)
            hi = min(hi, ALOHA_JOINT4_MAX_RAD)
        out[i, :2] = (lo, hi) if _valid_limit_pair(lo, hi) else (-abs_cap, abs_cap)
    return out


def _zero_arm_forces() -> dict[str, np.ndarray]:
    return {arm: np.zeros(3, dtype=np.float64) for arm in ("left", "right")}


def _wrap_revolute_angles_to_limits(
    q: np.ndarray,
    q_ref: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Wrap drifted angles toward ``q_ref``, then clamp to ``[lo, hi]``."""
    out = np.asarray(q, dtype=np.float64).copy()
    ref = np.asarray(q_ref, dtype=np.float64)
    two_pi = 2.0 * math.pi
    for j in range(len(out)):
        angle = float(out[j])
        if lo[j] - 0.05 <= angle <= hi[j] + 0.05:
            out[j] = np.clip(angle, lo[j], hi[j])
            continue
        best_val = angle
        best_dist = float("inf")
        for k in (-2, -1, 1, 2):
            cand = angle + k * two_pi
            if lo[j] - 1e-9 <= cand <= hi[j] + 1e-9:
                d = abs(cand - float(ref[j]))
                if d < best_dist:
                    best_dist = d
                    best_val = cand
        out[j] = np.clip(best_val, lo[j], hi[j])
    return out


def _is_elbow_down_arm(q_arm: np.ndarray) -> bool:
    """Return True when ARX5 shoulder is pitched forward (j2>0.5) with elbow-down (j3<0.35)."""
    return (
        len(q_arm) >= 3
        and float(q_arm[1]) > ALOHA_ELBOW_DOWN_J2_RAD
        and float(q_arm[2]) < ALOHA_ELBOW_UP_MIN_J3_RAD
    )


def _rewrite_urdf_arm_limits(
    urdf_text: str,
    clamped_limits: dict[str, tuple[float, float]],
) -> str:
    """Rewrite ``<limit lower=... upper=.../>`` on clamped arm joints inside a URDF XML string."""
    if not clamped_limits:
        return urdf_text
    try:
        root = ET.fromstring(urdf_text)
        changed = False
        for jnt in root.findall("joint"):
            name = jnt.get("name")
            if not name or name not in clamped_limits:
                continue
            lo, hi = clamped_limits[name]
            if (jnt.get("type") or "").lower() == "continuous":
                jnt.set("type", "revolute")
                changed = True
            lim = jnt.find("limit")
            if lim is None:
                lim = ET.SubElement(jnt, "limit", {"effort": "100", "velocity": "3.14"})
            lower, upper = f"{float(lo):.6f}", f"{float(hi):.6f}"
            if lim.get("lower") != lower or lim.get("upper") != upper:
                lim.attrib.update(lower=lower, upper=upper)
                changed = True
        return ET.tostring(root, encoding="unicode") if changed else urdf_text
    except Exception:
        return urdf_text


def _compute_substep_arm_forces(
    contacts: Any,
    all_robot_links: set[Any],
    arm_moving_links: dict[str, set[Any]],
    dt: float,
) -> dict[str, np.ndarray]:
    """Compute net 3D external contact force vector (N) per moving arm on one physics substep.

    Excludes same-arm self-contacts (e.g. parallel-jaw finger closure) and fixed base/box
    mounting contacts, while preserving cross-arm (left moving links <-> right moving links)
    collision impulses and external scene contact impulses so both arms report accurate 3D
    reaction forces.
    """
    eff_dt = max(float(dt), 1e-6)
    net_imp = _zero_arm_forces()
    left_links = arm_moving_links["left"]
    right_links = arm_moving_links["right"]
    for con in contacts:
        bodies = list(con.bodies)
        if len(bodies) < 2:
            continue
        b0, b1 = bodies[0], bodies[1]
        is_cross_arm = (b0 in left_links and b1 in right_links) or (b0 in right_links and b1 in left_links)
        if (b0 in all_robot_links) and (b1 in all_robot_links) and not is_cross_arm:
            continue
        for arm in ("left", "right"):
            arm_links = arm_moving_links[arm]
            in0 = b0 in arm_links
            in1 = b1 in arm_links
            if in0 == in1:
                continue
            sign = 1.0 if in0 else -1.0
            for pt in con.points:
                net_imp[arm] += sign * np.asarray(pt.impulse, dtype=np.float64).reshape(3)
    for arm, impulse in net_imp.items():
        force = impulse / eff_dt
        norm = float(np.linalg.norm(force))
        if not math.isfinite(norm):
            force = np.zeros(3, dtype=np.float64)
        elif norm > MAX_SUBSTEP_CONTACT_FORCE_N:
            force = force * (MAX_SUBSTEP_CONTACT_FORCE_N / norm)
        net_imp[arm] = force
    return net_imp


def _update_filtered_arm_forces(
    filtered_force: dict[str, np.ndarray],
    substep_forces: list[dict[str, np.ndarray]],
    *,
    is_gripper_only: bool = False,
) -> float:
    """Update per-arm 3D EMA contact forces with fast release decay and outlier clamping."""
    if not substep_forces:
        return 0.0
    n = float(len(substep_forces))
    cap = MAX_SUBSTEP_CONTACT_FORCE_N
    for arm in ("left", "right"):
        total = np.zeros(3, dtype=np.float64)
        for sample in substep_forces:
            vec = np.clip(np.asarray(sample[arm], dtype=np.float64).reshape(3), -cap, cap)
            norm = float(np.linalg.norm(vec))
            total += vec * (cap / norm) if norm > cap else vec
        mean_f = total / n
        prev_norm = float(np.linalg.norm(filtered_force[arm]))
        mean_norm = float(np.linalg.norm(mean_f))
        if is_gripper_only and mean_norm < prev_norm:
            filtered_force[arm] = mean_f.copy()
        else:
            alpha = ALPHA_FT_EMA if mean_norm >= prev_norm else ALPHA_FT_RELEASE_EMA
            filtered_force[arm] = (1.0 - alpha) * filtered_force[arm] + alpha * mean_f
    return float(max(np.linalg.norm(filtered_force["left"]), np.linalg.norm(filtered_force["right"])))


def _continuous_ik_max_dq(cart_dist_m: float, ori_dist_rad: float) -> float:
    """Distance-scaled continuity envelope preventing multi-radian IK branch flips."""
    return min(
        MAX_CONTINUOUS_IK_DQ_RAD,
        max(
            CONTINUOUS_IK_MIN_DQ_ENVELOPE_RAD,
            CONTINUOUS_IK_POS_DQ_GAIN * cart_dist_m + CONTINUOUS_IK_ORI_DQ_GAIN * ori_dist_rad,
        ),
    )


def _continuous_ik_dls_step(
    J_ee: np.ndarray,
    r_tcp: np.ndarray,
    e_pos: np.ndarray,
    e_ori: np.ndarray,
    q_cur: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    damping: float = CONTINUOUS_IK_DLS_DAMPING,
    max_dq_rad: float = CONTINUOUS_IK_DLS_MAX_DQ_RAD,
    pos_weight: float = 1.0,
    ori_weight: float = 0.5,
) -> np.ndarray:
    """Single damped-least-squares Jacobian step in TCP frame, capped at ``max_dq_rad``."""
    J_tcp = J_ee.copy()
    J_tcp[:3, :] = J_ee[:3, :] + np.cross(J_ee[3:, :].T, r_tcp).T
    w_vec = np.array(
        [pos_weight, pos_weight, pos_weight, ori_weight, ori_weight, ori_weight],
        dtype=np.float64,
    )
    J_w = J_tcp * w_vec[:, None]
    e_twist = np.concatenate([pos_weight * e_pos, ori_weight * e_ori])
    dq = J_w.T @ np.linalg.solve(J_w @ J_w.T + damping * np.eye(6, dtype=np.float64), e_twist)
    dq_max = float(np.max(np.abs(dq)))
    if dq_max > max_dq_rad:
        dq = dq * (max_dq_rad / dq_max)
    return np.clip(q_cur + dq, lo, hi)


def _quat_wxyz_to_rot_local(q_wxyz: Any) -> np.ndarray:
    """Convert a RoboTwin quaternion, treating near-zero inputs as identity."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    if float(np.linalg.norm(q)) > 1e-12:
        return quat_wxyz_to_rot(q)
    return np.eye(3, dtype=np.float64)


def compute_robotwin_action(
    obs: dict[str, Any],
    goal: dict[str, Any],
    *,
    pos_weight: float = 1.0,
    ori_weight: float = 0.5,
    damping: float = CONTINUOUS_IK_DLS_DAMPING,
    max_dq_rad: float = MAX_STEP_DQ_RAD,
) -> dict[str, Any]:
    """Public SSOT closed-loop controller template for RoboTwin dual-arm robots.

    Copy this file into your workspace and customize this function (or import and wrap it)
    with ``set_controller(mode="custom", code_path=...)``.

    Supports:
    - Joint targets (``left_q_target`` / ``right_q_target`` / ``q_target``)
    - Cartesian TCP pose targets (``left_pose`` / ``right_pose`` / ``left_pos`` / ``right_pos``,
      plus single-arm ``pos`` / ``quat_wxyz`` routed via ``_dual_ee_arm`` / ``arm`` / ``obs['active_arm']``)
      solved via weighted damped-least-squares Jacobian stepping using ``obs['arms'][side]['ee_jacobian']``
    - Gripper width pass-through (``gripper_left_m`` / ``gripper_right_m`` / ``gripper_width_m``)
    - Optional joint PD drive & gripper slew overrides (``left_arm_drive`` / ``right_arm_drive`` /
      ``left_gripper_drive`` / ``right_gripper_drive`` / ``gripper_slew_step``, plus ``arm_drive`` /
      ``gripper_drive`` shorthands applied to both sides unless a side-specific key is set).
      Each drive dict accepts a subset of ``{"stiffness", "damping", "force_limit"}`` (scalar or
      per-joint list for arms; scalar for grippers), clamped to hardware safety bounds.
    """
    arms = obs.get("arms") if isinstance(obs.get("arms"), dict) else {}
    dt = float(obs.get("control_dt_s", 0.016))
    slew_cap = min(float(max_dq_rad), float(MAX_ARM_JOINT_SLEW_RAD_S * dt))

    action: dict[str, Any] = {}
    info: dict[str, Any] = {}
    q_target_all = goal.get("q_target")
    q_target_vec = (
        np.asarray(q_target_all, dtype=np.float64).reshape(-1)
        if q_target_all is not None
        else None
    )
    single_ee_side: str | None = None
    if goal.get("pos") is not None:
        cand_side = goal.get("_dual_ee_arm") or goal.get("arm") or obs.get("active_arm")
        single_ee_side = cand_side if cand_side in ("left", "right") else "right"

    for idx_side, side in enumerate(("left", "right")):
        arm = arms.get(side)
        if not isinstance(arm, dict) or "q" not in arm:
            continue
        q_cur = np.asarray(arm["q"], dtype=np.float64).reshape(-1)
        dof = q_cur.size
        jlim = arm.get("joint_limits_rad")
        if jlim is not None:
            lim_arr = np.asarray(jlim, dtype=np.float64).reshape(dof, 2)
            lo, hi = lim_arr[:, 0], lim_arr[:, 1]
        else:
            lo = np.full(dof, -math.pi, dtype=np.float64)
            hi = np.full(dof, math.pi, dtype=np.float64)

        arm_info: dict[str, Any] = {}
        side_q_goal = goal.get(f"{side}_q_target")
        if side_q_goal is None and q_target_vec is not None and q_target_vec.size == 2 * dof:
            side_q_goal = q_target_vec[idx_side * dof : (idx_side + 1) * dof]

        pose_goal = goal.get(f"{side}_pose")
        pos_goal = (
            pose_goal.get("pos")
            if isinstance(pose_goal, dict) and pose_goal.get("pos") is not None
            else goal.get(f"{side}_pos")
        )
        quat_goal = (
            pose_goal.get("quat_wxyz")
            if isinstance(pose_goal, dict) and pose_goal.get("quat_wxyz") is not None
            else goal.get(f"{side}_quat_wxyz")
        )
        if pos_goal is None and single_ee_side == side:
            pos_goal = goal.get("pos")
            if quat_goal is None:
                quat_goal = goal.get("quat_wxyz")

        if side_q_goal is not None:
            q_tgt = _wrap_revolute_angles_to_limits(
                np.asarray(side_q_goal, dtype=np.float64).reshape(dof), q_cur, lo, hi
            )
            q_next = np.clip(q_cur + np.clip(q_tgt - q_cur, -slew_cap, slew_cap), lo, hi)
            action[f"{side}_q"] = q_next.tolist()
            arm_info["q_residual_max_rad"] = round(float(np.max(np.abs(q_tgt - q_cur))), 5)
        elif pos_goal is not None and arm.get("ee_jacobian") is not None and arm.get("tcp_pos_m") is not None:
            p_cur = np.asarray(arm["tcp_pos_m"], dtype=np.float64).reshape(3)
            p_tgt = np.asarray(pos_goal, dtype=np.float64).reshape(3)
            e_pos = p_tgt - p_cur
            if quat_goal is not None and arm.get("tcp_quat_wxyz") is not None:
                R_cur = _quat_wxyz_to_rot_local(arm["tcp_quat_wxyz"])
                R_tgt = _quat_wxyz_to_rot_local(quat_goal)
                e_ori = orientation_error_world(R_cur, R_tgt, legacy_acos=True)
            else:
                e_ori = np.zeros(3, dtype=np.float64)
            J_ee = np.asarray(arm["ee_jacobian"], dtype=np.float64).reshape(6, dof)
            p_flange = (
                np.asarray(arm["flange_pos_m"], dtype=np.float64).reshape(3)
                if arm.get("flange_pos_m") is not None
                else p_cur
            )
            r_tcp = p_cur - p_flange
            q_next = _continuous_ik_dls_step(
                J_ee,
                r_tcp,
                e_pos,
                e_ori,
                q_cur,
                lo,
                hi,
                damping=damping,
                max_dq_rad=slew_cap,
                pos_weight=pos_weight,
                ori_weight=ori_weight,
            )
            action[f"{side}_q"] = q_next.tolist()
            arm_info["pos_err_m"] = round(float(np.linalg.norm(e_pos)), 5)
            arm_info["ori_err_rad"] = round(float(np.linalg.norm(e_ori)), 5)
        elif pos_goal is not None:
            action[f"{side}_pos"] = [float(v) for v in pos_goal]
            if quat_goal is not None:
                action[f"{side}_quat_wxyz"] = [float(v) for v in quat_goal]

        if arm_info:
            info[side] = arm_info

    if goal.get("gripper_left_m") is not None:
        action["gripper_left"] = float(goal["gripper_left_m"])
    if goal.get("gripper_right_m") is not None:
        action["gripper_right"] = float(goal["gripper_right_m"])
    if "gripper_left" not in action and "gripper_right" not in action and goal.get("gripper_width_m") is not None:
        action["gripper"] = float(goal["gripper_width_m"])
    shared_arm_drive = goal.get("arm_drive")
    shared_gripper_drive = goal.get("gripper_drive")
    for side in ("left", "right"):
        arm_drv = goal.get(f"{side}_arm_drive")
        if arm_drv is None:
            arm_drv = shared_arm_drive
        if arm_drv is not None:
            action[f"{side}_arm_drive"] = dict(arm_drv) if isinstance(arm_drv, dict) else arm_drv
        grip_drv = goal.get(f"{side}_gripper_drive")
        if grip_drv is None:
            grip_drv = shared_gripper_drive
        if grip_drv is not None:
            action[f"{side}_gripper_drive"] = dict(grip_drv) if isinstance(grip_drv, dict) else grip_drv
    slew_step = goal.get("gripper_slew_step")
    if slew_step is not None:
        action["gripper_slew_step"] = slew_step if isinstance(slew_step, bool) else float(slew_step)
    if info:
        action["info"] = info
    return action


def robotwin_gripper_width_from_val(val: float, lo: float, hi: float) -> float:
    """Map normalized RoboTwin gripper value ``[0, 1]`` to metric jaw width (m)."""
    q_finger = float(lo) + float(np.clip(val, 0.0, 1.0)) * (float(hi) - float(lo))
    return float(max(0.0, 2.0 * q_finger))


def robotwin_val_from_gripper_width(width_m: float, lo: float, hi: float) -> float:
    """Map metric jaw width (m) to normalized RoboTwin gripper value ``[0, 1]``."""
    if width_m <= 0.0:
        return 0.0
    half = 0.5 * float(width_m)
    return float(np.clip((half - float(lo)) / max(float(hi) - float(lo), 1e-8), 0.0, 1.0))


def robotwin_step_gripper_val(cur_val: float, target_val: float, max_slew: float = GRIPPER_SLEW_STEP) -> float:
    """Advance RoboTwin normalized gripper command by at most ``max_slew`` per control tick."""
    return float(cur_val) + float(np.clip(float(target_val) - float(cur_val), -float(max_slew), float(max_slew)))


def robotwin_evaluate_ik_candidate(
    *,
    raw_ok: bool,
    fk_ok: bool,
    pos_err_m: float,
    ori_err_rad: float,
    post_err: float,
    elbow_table_pen: bool,
    elbow_down: bool,
    cand_max_dq: float,
    seed_idx: int,
    max_dq_rad: float | None,
) -> tuple[bool, bool, tuple[Any, ...]]:
    """Evaluate admissibility, early-accept, and preference rank for a multi-seed Pinocchio IK candidate."""
    converged = bool(
        raw_ok or (pos_err_m <= IK_CONVERGED_POS_TOL_M and ori_err_rad <= IK_CONVERGED_ORI_TOL_RAD)
    )
    admissible = bool(fk_ok and converged and not elbow_table_pen)
    dq_exceeded = bool(max_dq_rad is not None and cand_max_dq > max_dq_rad)
    early_accept = bool(
        admissible
        and not dq_exceeded
        and (
            (seed_idx == 0 and cand_max_dq <= IK_EARLY_ACCEPT_MAX_DQ_RAD)
            or (max_dq_rad is None and not elbow_down)
        )
    )
    rank: tuple[Any, ...] = (
        not admissible,
        dq_exceeded if admissible else False,
        cand_max_dq if (max_dq_rad is not None and admissible and not dq_exceeded) else 0.0,
        elbow_down if admissible else False,
        post_err,
    )
    return admissible, early_accept, rank


def robotwin_clamp_continuous_ik_step(
    q_cur: np.ndarray,
    q_ik: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    max_allowed_dq: float,
) -> tuple[np.ndarray | None, bool]:
    """Accept global IK inside ``max_allowed_dq`` (capping single-tick step to ``MAX_STEP_DQ_RAD``)."""
    dq_arm = q_ik - q_cur
    max_dq = float(np.max(np.abs(dq_arm)))
    if max_dq > max_allowed_dq:
        return None, False
    q_out = q_ik
    if max_dq > MAX_STEP_DQ_RAD:
        q_out = np.clip(q_cur + dq_arm * (MAX_STEP_DQ_RAD / max_dq), lo, hi)
    return q_out, True


def apply_dual_arm_ik_policy(
    q_cmd: dict[str, Any],
    ik_status: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """Hold both arms at their last targets when a coordinated dual-arm IK solve fails on either arm."""
    dual_ik_failed = len(ik_status) == 2 and not all(status["ok"] for status in ik_status.values())
    if dual_ik_failed:
        return dict.fromkeys(q_cmd), True
    return q_cmd, False
