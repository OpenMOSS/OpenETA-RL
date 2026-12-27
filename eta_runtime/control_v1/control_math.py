"""Standalone pure-NumPy reference control math for Track A robots.

Exposed read-only inside ``workspace/robot_sdk/control_math.py`` and directly
importable from custom closed-loop policies (``from control_math import ...``).
Zero imports from simulator, sandbox, or verifier internals.

Built-in ``osc`` and ``joint_pd`` controllers call these exact functions so a
policy copied into ``workspace/`` starts with bit-exact parity and can freely
modify gains, velocity/force limits, compliance laws, or stopping logic.

Example custom policy (install with ``set_controller(..., mode="custom",
code_path="my_ctrl.py", gravity_compensation=False)``):

    import numpy as np
    from control_math import osc_torque, quat_wxyz_to_rot

    def compute_action(obs, goal):
        target_pos = np.asarray(goal.get("pos", obs["ee_pos_m"]), dtype=np.float64)
        target_R = quat_wxyz_to_rot(goal.get("quat_wxyz", obs["ee_quat_wxyz"]))
        tau, _ = osc_torque(
            obs["q"], obs["dq"], obs["ee_pos_m"], obs["ee_R"],
            target_pos, target_R,
            obs["ee_jacobian"], obs["mass_matrix"], obs["qfrc_bias_nm"],
            kp_pos=(420.0, 420.0, 420.0),
            f_pos_max=70.0,
        )
        return {"torque": tau}
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# === Control primitives (OSC, Joint PD, Nullspace IK) ===

PANDA_TORQUE_LIMITS = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)
MUJOCO_CONTROL_SUBSTEPS = 5
MUJOCO_FT_EMA_ALPHA = 0.35
ROBOCASA_BASE_HOLD_KP = 10.0
ROBOCASA_TORSO_HOLD_KP = 5000.0
ROBOCASA_TORSO_HOLD_KD = 500.0
_OSC_V_POS_MAX_MPS = 0.30
_OSC_W_ORI_MAX_RAD_S = 2.2
_OSC_COMPLIANCE_V_POS_MAX_MPS = 0.16
_OSC_COMPLIANCE_FREE_AIR_DESCEND_MPS = 0.06
_OSC_COMPLIANCE_W_ORI_MAX_RAD_S = 1.2


def robocasa_base_torso_hold_ctrl(
    base_q_init: np.ndarray,
    base_qpos: np.ndarray,
    base_ctrl_low: np.ndarray,
    base_ctrl_high: np.ndarray,
    torso_q_init: float,
    torso_qpos: float,
    torso_qvel: float,
    torso_qfrc_bias: float,
) -> tuple[np.ndarray, float]:
    """Compute stationary PandaOmron mobile-base velocity hold and torso PD+gravity hold controls."""
    base_err = np.asarray(base_q_init, dtype=np.float64) - np.asarray(base_qpos, dtype=np.float64)
    base_ctrl = np.clip(ROBOCASA_BASE_HOLD_KP * base_err, base_ctrl_low, base_ctrl_high)
    t_err = float(torso_q_init) - float(torso_qpos)
    t_derr = -float(torso_qvel)
    torso_ctrl = float(
        ROBOCASA_TORSO_HOLD_KP * t_err + ROBOCASA_TORSO_HOLD_KD * t_derr + float(torso_qfrc_bias)
    )
    return base_ctrl, torso_ctrl

_PANDA_Q7_K = (-2.90, -2.55, -1.45, -1.10, -0.72, -0.52, -0.15, 0.15, 0.40, 1.45, 1.68, 1.82, 2.08, 2.90)
_PANDA_Q6_F = (0.48, 0.14, 0.14, 0.45, 0.745, 0.745, 0.60, 0.31, 0.15, 0.15, 0.28, 0.39, 0.725, 0.725)


def is_panda_torque_limits(raw_limits: Any, dof: int) -> bool:
    arr = np.asarray(raw_limits, dtype=np.float64).reshape(-1)
    return dof == 7 and arr.size == 7 and bool(np.allclose(arr, PANDA_TORQUE_LIMITS, atol=1.0))


def panda_q6_floor_and_grad(q7: float) -> tuple[float, float]:
    """Return piecewise-linear Panda wrist self-collision q6 floor (rad) and dq6_floor/dq7 slope."""
    if q7 <= _PANDA_Q7_K[0]:
        return _PANDA_Q6_F[0], 0.0
    if q7 >= _PANDA_Q7_K[-1]:
        return _PANDA_Q6_F[-1], 0.0
    for i in range(len(_PANDA_Q7_K) - 1):
        if q7 <= _PANDA_Q7_K[i + 1]:
            grad = (_PANDA_Q6_F[i + 1] - _PANDA_Q6_F[i]) / (_PANDA_Q7_K[i + 1] - _PANDA_Q7_K[i])
            return _PANDA_Q6_F[i] + grad * (q7 - _PANDA_Q7_K[i]), grad
    return _PANDA_Q6_F[-1], 0.0


def joint_pd_torque(
    q: Sequence[float] | np.ndarray,
    dq: Sequence[float] | np.ndarray,
    q_target: Sequence[float] | np.ndarray,
    kp_joint: Sequence[float] | np.ndarray = (180.0, 180.0, 160.0, 160.0, 100.0, 80.0, 60.0),
    kd_joint: Sequence[float] | np.ndarray = (24.0, 24.0, 22.0, 22.0, 14.0, 12.0, 8.0),
    qfrc_bias: Sequence[float] | np.ndarray | None = None,
    q_err_clip: float | None = 0.35,
) -> np.ndarray:
    """Joint-space PD torque with optional error clip and gravity/Coriolis feedforward."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    dq_arr = np.asarray(dq, dtype=np.float64).reshape(q_arr.size)
    q_tgt = np.asarray(q_target, dtype=np.float64).reshape(q_arr.size)
    kp = np.asarray(kp_joint, dtype=np.float64)
    kd = np.asarray(kd_joint, dtype=np.float64)
    q_err = q_tgt - q_arr
    if q_err_clip is not None:
        q_err = np.clip(q_err, -float(q_err_clip), float(q_err_clip))
    tau = kp * q_err - kd * dq_arr
    if qfrc_bias is not None:
        tau = tau + np.asarray(qfrc_bias, dtype=np.float64).reshape(q_arr.size)
    return tau


# VLABench panda.xml leaves arm hinge joints unlimited (jnt_limited=0, jnt_range=[0, 0]).
# Share a +/-2*pi planning bound across IK, robot_spec.json, and cuRobo URDF so planners
# have full +/-pi travel headroom from any wrapped start in [-pi, pi].
UNLIMITED_JOINT_PLAN_BOUND_RAD = 2.0 * math.pi
_TAU = 2.0 * math.pi
_MJ_JNT_HINGE = 3


def unlimited_hinge_mask(model: Any, n_arm: int) -> np.ndarray:
    """Return boolean mask of MuJoCo hinge joints with ``jnt_limited == 0``."""
    mask = np.zeros(n_arm, dtype=bool)
    jnt_limited = getattr(model, "jnt_limited", None)
    jnt_type = getattr(model, "jnt_type", None)
    if jnt_limited is None or jnt_type is None:
        return mask
    for i in range(min(n_arm, int(model.njnt))):
        if int(jnt_type[i]) == _MJ_JNT_HINGE and not bool(jnt_limited[i]):
            mask[i] = True
    return mask


def periodic_planning_offset(
    q: Sequence[float] | np.ndarray,
    periodic: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Return per-joint ``2*pi*k`` offset shifting periodic joints into ``[-pi, pi]``."""
    q_arr = np.asarray(q, dtype=np.float64)
    p_mask = np.asarray(periodic, dtype=bool)
    return np.where(p_mask, _TAU * np.rint(q_arr / _TAU), 0.0)


def lift_periodic_nearest(
    q: Sequence[float] | np.ndarray,
    reference: Sequence[float] | np.ndarray,
    periodic: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Lift periodic joints in ``q`` onto the ``2*pi`` branch nearest ``reference``."""
    q_arr = np.asarray(q, dtype=np.float64)
    ref_arr = np.asarray(reference, dtype=np.float64)
    p_mask = np.asarray(periodic, dtype=bool)
    return q_arr + np.where(p_mask, _TAU * np.rint((ref_arr - q_arr) / _TAU), 0.0)


def safe_ik_joint_bounds(
    model: Any,
    n_arm: int,
    *,
    margin: float = 0.05,
    q_init: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-joint IK clip bounds.

    Unlimited hinge joints use a seed-centered ``[q_init - pi, q_init + pi]`` trust region
    when ``q_init`` is provided (preventing artificial clipping on wound joints), falling back
    to ``+/-2*pi`` when ``q_init`` is omitted. Limited joints always use physical limits.
    """
    u_lo = -UNLIMITED_JOINT_PLAN_BOUND_RAD + margin
    u_hi = UNLIMITED_JOINT_PLAN_BOUND_RAD - margin
    j_low = np.full(n_arm, u_lo, dtype=np.float64)
    j_high = np.full(n_arm, u_hi, dtype=np.float64)
    q0 = (
        np.asarray(q_init, dtype=np.float64).reshape(-1)
        if q_init is not None
        else None
    )
    jnt_limited = getattr(model, "jnt_limited", None)
    jnt_type = getattr(model, "jnt_type", None)
    for i in range(min(n_arm, int(model.njnt))):
        limited = bool(jnt_limited[i]) if jnt_limited is not None else True
        lo = float(model.jnt_range[i, 0])
        hi = float(model.jnt_range[i, 1])
        if limited and lo < hi:
            m_lo, m_hi = lo + margin, hi - margin
            j_low[i], j_high[i] = (m_lo, m_hi) if m_lo < m_hi else (lo, hi)
        elif (
            not limited
            and q0 is not None
            and i < q0.size
            and jnt_type is not None
            and int(jnt_type[i]) == _MJ_JNT_HINGE
        ):
            j_low[i] = float(q0[i]) - math.pi
            j_high[i] = float(q0[i]) + math.pi
    return j_low, j_high


def nullspace_ik_step(
    q: Sequence[float] | np.ndarray,
    ee_pos: Sequence[float] | np.ndarray,
    R_cur: np.ndarray,
    target_pos: Sequence[float] | np.ndarray,
    target_R: np.ndarray,
    J: np.ndarray,
    *,
    q_null: Sequence[float] | np.ndarray | None = None,
    k_null: float = 0.0,
    null_weights: Sequence[float] | np.ndarray | None = None,
    ori_weight: float = 0.7,
    damping: float = 2e-3,
    step_size: float = 0.5,
    j_low: Sequence[float] | np.ndarray | None = None,
    j_high: Sequence[float] | np.ndarray | None = None,
    orientation_error: np.ndarray | None = None,
) -> np.ndarray:
    """Single damped-least-squares nullspace IK update in pure NumPy.

    Pass a precomputed world-frame rotation vector when the caller already
    uses it for convergence or needs to preserve its rotation convention.
    """
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    dof = q_arr.size
    J_arr = np.asarray(J, dtype=np.float64).reshape(6, dof)
    ep = np.asarray(target_pos, dtype=np.float64).reshape(3) - np.asarray(ee_pos, dtype=np.float64).reshape(3)
    er = orientation_error_world(R_cur, target_R) if orientation_error is None else orientation_error
    e = np.concatenate([ep, float(ori_weight) * er])
    J_pinv = J_arr.T @ np.linalg.inv(J_arr @ J_arr.T + float(damping) * np.eye(6))
    dq = J_pinv @ e
    if q_null is not None and k_null > 0.0:
        w = np.ones(dof, dtype=np.float64) if null_weights is None else np.asarray(null_weights, dtype=np.float64)
        N = np.eye(dof) - J_pinv @ J_arr
        dq = dq + N @ (float(k_null) * w * (np.asarray(q_null, dtype=np.float64).reshape(dof) - q_arr))
    q_next = q_arr + float(step_size) * dq
    if j_low is not None and j_high is not None:
        q_next = np.clip(q_next, np.asarray(j_low, dtype=np.float64), np.asarray(j_high, dtype=np.float64))
    return q_next


def osc_torque(
    q: Sequence[float] | np.ndarray,
    dq: Sequence[float] | np.ndarray,
    ee_pos: Sequence[float] | np.ndarray,
    R_cur: np.ndarray,
    target_pos: Sequence[float] | np.ndarray,
    target_R: np.ndarray,
    J: np.ndarray,
    M: np.ndarray,
    bias: Sequence[float] | np.ndarray,
    *,
    kp_pos: Sequence[float] | np.ndarray = (320.0, 320.0, 320.0),
    kp_ori: Sequence[float] | np.ndarray = (140.0, 140.0, 140.0),
    damping_ratio: float = 1.0,
    q_null: Sequence[float] | np.ndarray | None = None,
    k_null: float = 12.0,
    kd_null: float = 4.0,
    null_weights: Sequence[float] | np.ndarray | None = None,
    force_target_z_n: float | None = None,
    k_force_z: float = 0.8,
    compliance_z: bool = False,
    f_meas_z: float = 0.0,
    force_int_z: float = 0.0,
    probe_max_vel_mps: float | None = None,
    torque_limits: Sequence[float] | np.ndarray = PANDA_TORQUE_LIMITS,
    v_pos_max: float | None = None,
    w_ori_max: float | None = None,
    f_pos_max: float | None = 45.0,
    f_ori_max: float | None = 25.0,
    f_xy_clip: float | None = 22.0,
    f_z_clip: tuple[float, float] | None = (-24.0, 28.0),
    f_z_contact_clip: tuple[float, float] | None = (-22.0, 24.0),
    apply_wrist_barrier: bool = True,
) -> tuple[np.ndarray, float]:
    """Sentis-Khatib dynamically consistent prioritized OSC torque + updated Z force integral.

    Returns ``(tau_cmd, new_force_int_z)``. To match built-in simulation OSC, use the
    active gains, posture and robot torque limits, and set ``f_pos_max``, ``f_xy_clip``,
    ``f_z_clip`` and ``f_z_contact_clip`` to ``None``.
    """
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    dof = q_arr.size
    dq_arr = np.asarray(dq, dtype=np.float64).reshape(dof)
    ee_p = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    tgt_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
    R_c = np.asarray(R_cur, dtype=np.float64).reshape(3, 3)
    R_t = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
    J_arr = np.asarray(J, dtype=np.float64).reshape(6, dof)
    M_arr = np.asarray(M, dtype=np.float64).reshape(dof, dof)
    bias_arr = np.asarray(bias, dtype=np.float64).reshape(dof)

    Jp = J_arr[:3, :]
    Jr = J_arr[3:, :]
    M_inv = np.linalg.inv(M_arr + 1e-6 * np.eye(dof))

    Lambda_pos = np.linalg.inv(Jp @ M_inv @ Jp.T + 5e-3 * np.eye(3))
    J_bar_p = M_inv @ Jp.T @ Lambda_pos
    N_p = np.eye(dof) - Jp.T @ J_bar_p.T

    Jr_p = Jr @ N_p.T
    Lambda_ori = np.linalg.inv(Jr_p @ M_inv @ Jr_p.T + 2e-2 * np.eye(3))
    J_bar_r = M_inv @ Jr_p.T @ Lambda_ori
    N = N_p @ (np.eye(dof) - Jr_p.T @ J_bar_r.T)

    ep = tgt_p - ee_p
    er = orientation_error_world(R_c, R_t)
    v = J_arr @ dq_arr
    kp = np.array([*kp_pos, *kp_ori], dtype=np.float64)
    kd = 2.0 * float(damping_ratio) * np.sqrt(np.maximum(kp, 0.0))

    kp_p = kp[:3]
    kd_p = np.maximum(kd[:3], 1e-3)
    v_des_p = (kp_p / kd_p) * ep
    probe_cap = float(probe_max_vel_mps) if probe_max_vel_mps is not None else float("inf")
    if compliance_z and force_target_z_n is not None:
        v_xy_cap = min(_OSC_COMPLIANCE_V_POS_MAX_MPS if v_pos_max is None else float(v_pos_max), probe_cap)
        v_xy_norm = float(np.linalg.norm(v_des_p[:2]))
        if v_xy_norm > v_xy_cap:
            v_des_p[:2] = v_des_p[:2] * (v_xy_cap / v_xy_norm)
        if tgt_p[2] <= ee_p[2] + 0.005 and f_meas_z < 0.5:
            v_des_p[2] = float(
                np.clip(v_des_p[2], -min(_OSC_COMPLIANCE_FREE_AIR_DESCEND_MPS, v_xy_cap), v_xy_cap)
            )
        else:
            v_des_p[2] = float(np.clip(v_des_p[2], -v_xy_cap, v_xy_cap))
    else:
        base_v_max = (
            (_OSC_COMPLIANCE_V_POS_MAX_MPS if compliance_z else _OSC_V_POS_MAX_MPS)
            if v_pos_max is None
            else float(v_pos_max)
        )
        eff_v_max = min(base_v_max, probe_cap)
        v_des_norm = float(np.linalg.norm(v_des_p))
        if v_des_norm > eff_v_max:
            v_des_p = v_des_p * (eff_v_max / v_des_norm)
    a_pos = kd_p * (v_des_p - v[:3])

    base_w_max = (
        (_OSC_COMPLIANCE_W_ORI_MAX_RAD_S if compliance_z else _OSC_W_ORI_MAX_RAD_S)
        if w_ori_max is None
        else float(w_ori_max)
    )
    eff_w_max = min(base_w_max, probe_cap / 0.12)
    kp_r = kp[3:]
    kd_r = np.maximum(kd[3:], 1e-3)
    w_des_r = (kp_r / kd_r) * er
    w_des_norm = float(np.linalg.norm(w_des_r))
    if w_des_norm > eff_w_max:
        w_des_r = w_des_r * (eff_w_max / w_des_norm)
    a_ori = kd_r * (w_des_r - (Jr_p @ dq_arr))

    F_pos = Lambda_pos @ a_pos
    F_ori = Lambda_ori @ a_ori

    if compliance_z:
        if f_xy_clip is not None:
            F_pos[:2] = np.clip(F_pos[:2], -float(f_xy_clip), float(f_xy_clip))
        if f_z_clip is not None:
            F_pos[2] = float(np.clip(F_pos[2], float(f_z_clip[0]), float(f_z_clip[1])))
    elif f_pos_max is not None:
        f_pos_norm = float(np.linalg.norm(F_pos))
        if f_pos_norm > float(f_pos_max):
            F_pos = F_pos * (float(f_pos_max) / f_pos_norm)
    if (compliance_z or probe_max_vel_mps is not None) and f_ori_max is not None:
        f_ori_norm = float(np.linalg.norm(F_ori))
        if f_ori_norm > float(f_ori_max):
            F_ori = F_ori * (float(f_ori_max) / f_ori_norm)

    new_force_int_z = float(force_int_z)
    if force_target_z_n is not None:
        f_des = float(force_target_z_n)
        vz = float(v[2])
        if compliance_z:
            if tgt_p[2] > ee_p[2] + 0.02:
                new_force_int_z = 0.0
            elif f_meas_z >= 0.5:
                f_err = f_des - f_meas_z
                new_force_int_z = float(np.clip(new_force_int_z + f_err * 0.01, -8.0, 8.0))
                fb = float(k_force_z) * float(np.clip(f_err, -18.0, 10.0)) + 0.35 * new_force_int_z
                fz_raw = -(f_des + fb) - 125.0 * vz
                F_pos[2] = (
                    float(np.clip(fz_raw, float(f_z_contact_clip[0]), float(f_z_contact_clip[1])))
                    if f_z_contact_clip is not None
                    else float(fz_raw)
                )
        else:
            f_err = f_des - f_meas_z
            new_force_int_z = float(np.clip(new_force_int_z + f_err * 0.01, -8.0, 8.0))
            F_pos[2] -= float(k_force_z) * float(np.clip(f_err, -12.0, 12.0)) + 0.25 * new_force_int_z

    tau_pos = Jp.T @ F_pos
    tau_ori = N_p @ (Jr.T @ F_ori)

    q_null_arr = q_arr if q_null is None else np.asarray(q_null, dtype=np.float64).reshape(dof)
    w_arr = np.ones(dof, dtype=np.float64) if null_weights is None else np.asarray(null_weights, dtype=np.float64)
    q_null_err = np.clip(q_null_arr - q_arr, -0.5, 0.5)
    tau_null = N @ (float(k_null) * w_arr * q_null_err - float(kd_null) * dq_arr)

    tau_lim = 0.98 * np.asarray(torque_limits, dtype=np.float64).reshape(dof)

    def _headroom_scale(base_tau: np.ndarray, delta_tau: np.ndarray) -> float:
        scale = 1.0
        for j_idx in range(len(base_tau)):
            d_val = float(delta_tau[j_idx])
            if abs(d_val) <= 1e-9:
                continue
            lim_j = float(tau_lim[j_idx])
            b_val = float(base_tau[j_idx])
            avail = max(0.0, lim_j - b_val) if d_val > 0.0 else max(0.0, lim_j + b_val)
            s_j = avail / abs(d_val)
            if s_j < scale:
                scale = s_j
        return float(np.clip(scale, 0.0, 1.0))

    bias_c = np.clip(bias_arr, -tau_lim, tau_lim)
    tau_cmd = bias_c.copy()
    alpha_pos = _headroom_scale(tau_cmd, tau_pos)
    tau_cmd = tau_cmd + alpha_pos * tau_pos
    alpha_ori = _headroom_scale(tau_cmd, tau_ori)
    tau_cmd = tau_cmd + alpha_ori * tau_ori
    alpha_null = _headroom_scale(tau_cmd, tau_null)
    tau_cmd = tau_cmd + alpha_null * tau_null

    if apply_wrist_barrier and is_panda_torque_limits(torque_limits, dof):
        fl, grad = panda_q6_floor_and_grad(float(q_arr[6]))
        barriers = (
            (float(q_arr[5]) - fl, (1.0, -grad)),
            (3.7525 - float(q_arr[5]), (-1.0, 0.0)),
        )
        for h, wrist_grad in barriers:
            if h >= 0.18:
                continue
            jh = np.zeros_like(q_arr, dtype=np.float64)
            jh[5:] = wrist_grad
            c = M_inv @ jh
            ddh_min = -2.0 * 35.0 * float(jh @ dq_arr) - (35.0 * 35.0) * h
            ddh_pred = float(c @ (tau_cmd - bias_c))
            if ddh_pred < ddh_min:
                denom = max(float(jh @ c), 1e-4)
                tau_cand = np.clip(tau_cmd + ((ddh_min - ddh_pred) / denom) * jh, -tau_lim, tau_lim)
                rem = ddh_min - float(c @ (tau_cand - bias_c))
                if rem > 0.0:
                    delta = np.where(c == 0.0, tau_cand, np.sign(c) * tau_lim) - tau_cand
                    gain = float(c @ delta)
                    if gain > 0.0:
                        tau_cand += min(1.0, rem / gain) * delta
                tau_cmd = tau_cand

    return tau_cmd, new_force_int_z


def osc_builtin_limits() -> dict[str, Any]:
    """Return the built-in ``osc_torque`` force and velocity saturation defaults."""
    import inspect

    sig = inspect.signature(osc_torque).parameters
    f_z = sig["f_z_clip"].default
    f_zc = sig["f_z_contact_clip"].default
    return {
        "f_pos_max_n": float(sig["f_pos_max"].default),
        "f_ori_max_nm": float(sig["f_ori_max"].default),
        "v_pos_max_mps": _OSC_V_POS_MAX_MPS,
        "w_ori_max_rad_s": _OSC_W_ORI_MAX_RAD_S,
        "compliance_z_f_xy_clip_n": float(sig["f_xy_clip"].default),
        "compliance_z_f_z_clip_n": [float(f_z[0]), float(f_z[1])],
        "compliance_z_f_z_contact_clip_n": [float(f_zc[0]), float(f_zc[1])],
        "compliance_z_v_pos_max_mps": _OSC_COMPLIANCE_V_POS_MAX_MPS,
        "compliance_z_free_air_descend_mps": _OSC_COMPLIANCE_FREE_AIR_DESCEND_MPS,
        "compliance_z_w_ori_max_rad_s": _OSC_COMPLIANCE_W_ORI_MAX_RAD_S,
        "source": "robot_sdk/control_math.py:osc_torque",
    }


# === SE(3) & Gripper CAD Geometry ===


def quat_wxyz_to_rot(q_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to a 3x3 rotation matrix (pure NumPy)."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("quaternion norm must be finite and nonzero")
    w, x, y, z = q / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_wxyz(R: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion ``[w, x, y, z]`` (Shepperd's method, ``w >= 0``)."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-18))
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-18))
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-18))
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("rotation matrix produced degenerate quaternion")
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def quat_mul_wxyz(q1, q2) -> np.ndarray:
    """Compose rotations, applying q2 first."""
    return rot_to_quat_wxyz(quat_wxyz_to_rot(q1) @ quat_wxyz_to_rot(q2))


def _unit3(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("expected a finite, non-degenerate direction")
    return v / length


def quat_from_axes(*, tool_z, tool_x=None, tool_y=None) -> np.ndarray:
    """Align tool Z and the perpendicular projection of exactly one X or Y hint."""
    if (tool_x is None) == (tool_y is None):
        raise ValueError("provide exactly one of tool_x or tool_y")
    z = _unit3(tool_z)
    y = np.cross(z, _unit3(tool_x)) if tool_x is not None else _unit3(tool_y)
    x = _unit3(np.cross(y, z))
    return rot_to_quat_wxyz(np.column_stack((x, np.cross(z, x), z)))


def signed_plane_rotation_rad(n0, n1, axis, *, reference=None) -> float:
    """Signed turn about axis in [-pi, pi]. Optional reference orients both projected normals."""
    a = _unit3(axis)

    def projected(n):
        n = _unit3(n)
        return _unit3(n - (n @ a) * a)

    u, v = projected(n0), projected(n1)
    if reference is not None:
        ref = projected(reference)
        if min(abs(u @ ref), abs(v @ ref)) < 1e-12:
            raise ValueError("reference is perpendicular to a projected normal")
        u, v = u * np.sign(u @ ref), v * np.sign(v @ ref)
    return math.atan2(a @ np.cross(u, v), u @ v)


def orientation_error_world(R_cur: np.ndarray, R_des: np.ndarray, *, legacy_acos: bool = False) -> np.ndarray:
    """Return the world-frame rotation vector from R_cur to R_des in radians.

    RoboTwin uses its original arccos scaling away from a half turn to keep
    existing control updates numerically identical.
    """
    R_err = np.asarray(R_des, dtype=np.float64).reshape(3, 3) @ np.asarray(R_cur, dtype=np.float64).reshape(3, 3).T
    skew = np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    sin_norm = 0.5 * float(np.linalg.norm(skew))
    cos_val = float(np.clip(0.5 * (float(np.trace(R_err)) - 1.0), -1.0, 1.0))
    if legacy_acos:
        angle = math.acos(cos_val)
        if angle < 1e-8:
            return 0.5 * skew
        scale = 2.0 * math.sin(angle)
        # Near a half turn (cos < 0 and tiny skew), route through the robust axis extraction below.
        if abs(scale) >= 1e-8 and (cos_val >= 0.0 or sin_norm > 1e-7):
            return (skew / scale) * angle
    angle = float(np.arctan2(sin_norm, cos_val))
    if sin_norm > 1e-7:
        return (0.5 * angle / sin_norm) * skew
    if cos_val >= 0.0:
        return 0.5 * skew
    # Near pi: extract unit axis from the largest column of (R_err + I) / 2.
    M = 0.5 * (R_err + np.eye(3, dtype=np.float64))
    col_norms = np.linalg.norm(M, axis=0)
    idx = int(np.argmax(col_norms))
    axis = M[:, idx] / max(float(col_norms[idx]), 1e-12)
    return angle * axis


def world_to_base(
    world_xyz: Sequence[float] | np.ndarray,
    base_to_world: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Transform world-frame 3D point(s) ``(3,)`` or ``(..., 3)`` into robot base frame via ``np.linalg.solve``."""
    pts = np.asarray(world_xyz, dtype=np.float64)
    if pts.ndim == 0 or pts.shape[-1] != 3:
        raise ValueError(f"world_xyz must have shape (..., 3), got {pts.shape}")
    T = np.asarray(base_to_world, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"base_to_world must have shape (4, 4), got {T.shape}")
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)
    if flat.shape[0] == 0:
        return np.empty(orig_shape, dtype=np.float64)
    hom = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float64)], axis=1).T
    base_pts = np.linalg.solve(T, hom)[:3].T
    return base_pts.reshape(orig_shape)


def _load_gripper_geometry_from_spec(
    spec_path: str | Path | None = None,
    arm: str | None = None,
) -> dict[str, Any] | None:
    """Best-effort loader for ``gripper_geometry`` from ``robot/robot_spec.json``."""
    candidates: list[Path] = []
    if spec_path is not None:
        candidates.append(Path(spec_path))
    else:
        env_spec = os.environ.get("ETA_ROBOT_SPEC_PATH")
        if env_spec:
            candidates.append(Path(env_spec))
        candidates.extend([Path("robot/robot_spec.json"), Path("robot_spec.json")])
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
            spec = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(spec, dict):
            continue
        if arm and isinstance(spec.get("arms"), dict):
            arm_entry = spec["arms"].get(str(arm))
            if isinstance(arm_entry, dict) and isinstance(arm_entry.get("gripper_geometry"), dict):
                return arm_entry["gripper_geometry"]
        geo = spec.get("gripper_geometry")
        if isinstance(geo, dict):
            return geo
    return None


def gripper_world_bounds(
    ee_pos_m: Sequence[float] | np.ndarray | dict[str, Any],
    ee_quat_wxyz: Sequence[float] | np.ndarray | None = None,
    gripper_width_m: float | None = None,
    gripper_geometry: dict[str, Any] | None = None,
    *,
    pad_offset_m: float = 0.0,
    spec_path: str | Path | None = None,
    arm: str | None = None,
) -> dict[str, Any] | None:
    """Compute exact robot-only world-frame gripper kinematics from static CAD ``gripper_geometry``.

    Pure forward kinematics (zero scene or object information). When
    ``gripper_geometry`` is omitted/``None``, auto-loads ``gripper_geometry``
    from ``robot/robot_spec.json`` (or ``spec_path``). Returns ``None``
    (fail-closed) whenever required CAD geometry fields or inputs are missing or
    non-finite.

    The first argument can also be a proprioception state dict. On dual-arm
    robots, select the arm with `arm` or use the state's `active_arm`.

    Returned fields:
    - ``pad_centers_world_m``: exact world ``[x, y, z]`` centers of both finger pad boxes.
    - ``pad_boxes_world_m``: individual world AABBs ``[{"min": ..., "max": ...}, ...]``
      for each finger pad (use directly to inspect per-pad inner/outer faces).
    - ``pad_aabb_world_m``: exact outer union world AABB ``{"min": ..., "max": ...}``
      of both pad boxes combined (use directly to check table/obstacle clearance).
    - ``palm_box_aabb_world_m``: exact world AABB of ``palm_box_in_grip_site_m`` (conservative
      outer box envelope of the palm housing; exact when axis-aligned, conservative when tilted).
    - ``distal_tip_center_world_m``: exact world ``[x, y, z]`` point on the distal fingertip
      plane along the ``grip_site`` ``+Z`` centerline (when ``finger_tip_overhang_past_grip_site_z_m``
      is declared).
    - ``tool_z_axis_world``: exact unit tool ``+Z`` approach axis in world frame.
    - ``jaw_closing_axis_world``: exact unit jaw closing axis in world frame.
    """
    if isinstance(ee_pos_m, dict):
        state = ee_pos_m
        if (
            isinstance(state.get("state"), dict)
            and "ee_pos_m" not in state
            and "arms" not in state
        ):
            state = state["state"]
        if isinstance(state.get("arms"), dict):
            if arm is None:
                arm = state.get("active_arm")
            state = state["arms"].get(arm, {})
            ee_pos_m = state.get("tcp_pos_m") if state.get("tcp_pos_m") is not None else state.get("ee_pos_m")
            ee_quat_wxyz = state.get("tcp_quat_wxyz") if state.get("tcp_quat_wxyz") is not None else state.get("ee_quat_wxyz")
        else:
            ee_pos_m = state.get("ee_pos_m")
            ee_quat_wxyz = state.get("ee_quat_wxyz")
        if gripper_width_m is None:
            gripper_width_m = state.get("gripper_width_m")
        raw_pad_off = state.get("gripper_pad_offset_m")
        if raw_pad_off is not None:
            pad_offset_m = raw_pad_off
    if gripper_geometry is None:
        gripper_geometry = _load_gripper_geometry_from_spec(spec_path=spec_path, arm=arm)
    if not isinstance(gripper_geometry, dict):
        return None
    try:
        p_ee = np.asarray(ee_pos_m, dtype=np.float64).reshape(3)
        q_ee = np.asarray(ee_quat_wxyz, dtype=np.float64).reshape(4)
        w_val = float(gripper_width_m)
        off_val = float(pad_offset_m)
        if not (np.all(np.isfinite(p_ee)) and np.all(np.isfinite(q_ee)) and np.isfinite(w_val) and np.isfinite(off_val)):
            return None
        w_range = np.asarray(gripper_geometry["width_range_m"], dtype=np.float64).reshape(2)
        w_min, w_max = float(w_range[0]), float(w_range[1])
        if not (np.isfinite(w_min) and np.isfinite(w_max) and w_max > w_min >= 0.0):
            return None
        if w_val < w_min - 0.02 or w_val > w_max + 0.05:
            return None

        axis_raw = np.asarray(gripper_geometry["closing_axis_in_grip_site"], dtype=np.float64).reshape(3)
        axis_norm = float(np.linalg.norm(axis_raw))
        if not (np.all(np.isfinite(axis_raw)) and axis_norm > 1e-12):
            return None
        axis_loc = axis_raw / axis_norm

        pad_centers_open = np.asarray(
            gripper_geometry["finger_pad_center_in_grip_site_at_open_m"], dtype=np.float64
        ).reshape(2, 3)
        pad_half = np.asarray(
            gripper_geometry["finger_pad_half_extents_in_grip_site_m"], dtype=np.float64
        ).reshape(3)
        palm_spec = gripper_geometry["palm_box_in_grip_site_m"]
        if not isinstance(palm_spec, dict):
            return None
        palm_center_loc = np.asarray(palm_spec["center"], dtype=np.float64).reshape(3)
        palm_half_loc = np.asarray(palm_spec["half_extents"], dtype=np.float64).reshape(3)

        if not (
            np.all(np.isfinite(pad_centers_open))
            and np.all(np.isfinite(pad_half))
            and np.all(pad_half > 0.0)
            and np.all(np.isfinite(palm_center_loc))
            and np.all(np.isfinite(palm_half_loc))
            and np.all(palm_half_loc > 0.0)
        ):
            return None
        R = quat_wxyz_to_rot(q_ee)
    except (KeyError, TypeError, ValueError):
        return None

    abs_R = np.abs(R)
    w_delta = 0.5 * (w_max - w_val)
    kinematic_model = str(gripper_geometry.get("kinematic_model") or "prismatic").lower()
    approach_raw = gripper_geometry.get("approach_axis_in_grip_site")
    if approach_raw is not None:
        try:
            app_arr = np.asarray(approach_raw, dtype=np.float64).reshape(3)
            app_norm = float(np.linalg.norm(app_arr))
            approach_loc = app_arr / app_norm if (np.all(np.isfinite(app_arr)) and app_norm > 1e-12) else np.array([0.0, 0.0, 1.0])
        except (TypeError, ValueError):
            approach_loc = np.array([0.0, 0.0, 1.0])
    else:
        approach_loc = np.array([0.0, 0.0, 1.0])

    dz_arc = 0.0
    if kinematic_model == "parallelogram_linkage":
        try:
            crank_len = float(gripper_geometry["linkage_crank_length_m"])
            x_open = float(gripper_geometry["linkage_open_lateral_m"])
            if not (math.isfinite(crank_len) and math.isfinite(x_open) and crank_len > abs(x_open) > 0.0):
                return None
            u_cur = float(np.clip(x_open - w_delta, -crank_len, crank_len))
            dz_arc = math.sqrt(max(0.0, crank_len * crank_len - u_cur * u_cur)) - math.sqrt(
                max(0.0, crank_len * crank_len - x_open * x_open)
            )
        except (KeyError, TypeError, ValueError):
            return None

    pad_half_world = abs_R @ pad_half
    pad_centers_world: list[np.ndarray] = []
    pad_mins: list[np.ndarray] = []
    pad_maxs: list[np.ndarray] = []
    if kinematic_model == "width_table":
        samples = gripper_geometry.get("samples")
        if not isinstance(samples, list) or len(samples) < 2:
            return None
        try:
            widths = np.asarray([float(s["width_m"]) for s in samples], dtype=np.float64)
            if not (np.all(np.isfinite(widths)) and np.all(np.diff(widths) > 0.0)):
                return None
            if w_val < float(widths[0]) - 1e-6 or w_val > float(widths[-1]) + 1e-6:
                return None
            w_clamped = float(np.clip(w_val, widths[0], widths[-1]))
            hi = int(np.searchsorted(widths, w_clamped, side="right"))
            hi = min(max(hi, 1), len(samples) - 1)
            lo = hi - 1
            alpha = (w_clamped - float(widths[lo])) / float(widths[hi] - widths[lo])
            for finger_idx in range(2):
                p0 = np.asarray(samples[lo]["pad_poses_tcp"][finger_idx]["pos"], dtype=np.float64).reshape(3)
                p1 = np.asarray(samples[hi]["pad_poses_tcp"][finger_idx]["pos"], dtype=np.float64).reshape(3)
                q0 = np.asarray(samples[lo]["pad_poses_tcp"][finger_idx].get("quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(4)
                q1 = np.asarray(samples[hi]["pad_poses_tcp"][finger_idx].get("quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(4)
                if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)) and np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
                    return None
                q_interp = _slerp_quat_wxyz(q0, q1, alpha)
                c_loc = (1.0 - alpha) * p0 + alpha * p1 + off_val * axis_loc
                c_world = p_ee + R @ c_loc
                R_world_pad = R @ quat_wxyz_to_rot(q_interp)
                half_w = np.abs(R_world_pad) @ pad_half
                pad_centers_world.append(c_world)
                pad_mins.append(c_world - half_w)
                pad_maxs.append(c_world + half_w)
            t0 = np.asarray(samples[lo]["tip_center_tcp_m"], dtype=np.float64).reshape(3)
            t1 = np.asarray(samples[hi]["tip_center_tcp_m"], dtype=np.float64).reshape(3)
            table_tip_world = p_ee + R @ ((1.0 - alpha) * t0 + alpha * t1)
        except (KeyError, IndexError, TypeError, ValueError):
            return None
    else:
        table_tip_world = None
        for c_open in pad_centers_open:
            sgn = 1.0 if float(np.dot(c_open, axis_loc)) >= 0.0 else -1.0
            c_loc = c_open + (off_val - sgn * w_delta) * axis_loc + dz_arc * approach_loc
            c_world = p_ee + R @ c_loc
            pad_centers_world.append(c_world)
            pad_mins.append(c_world - pad_half_world)
            pad_maxs.append(c_world + pad_half_world)

    pad_aabb_min = np.minimum(pad_mins[0], pad_mins[1])
    pad_aabb_max = np.maximum(pad_maxs[0], pad_maxs[1])

    palm_center_world = p_ee + R @ palm_center_loc
    palm_half_world = abs_R @ palm_half_loc
    palm_aabb_min = palm_center_world - palm_half_world
    palm_aabb_max = palm_center_world + palm_half_world

    tool_z_world = R[:, 2]
    tool_approach_world = R @ approach_loc
    jaw_axis_world = R @ axis_loc

    def _r4(vec: np.ndarray) -> list[float]:
        return [0.0 if round(float(v), 4) == 0.0 else round(float(v), 4) for v in vec]

    out: dict[str, Any] = {
        "pad_centers_world_m": [_r4(pad_centers_world[0]), _r4(pad_centers_world[1])],
        "pad_boxes_world_m": [
            {"min": _r4(pad_mins[0]), "max": _r4(pad_maxs[0])},
            {"min": _r4(pad_mins[1]), "max": _r4(pad_maxs[1])},
        ],
        "pad_aabb_world_m": {"min": _r4(pad_aabb_min), "max": _r4(pad_aabb_max)},
        "palm_box_aabb_world_m": {"min": _r4(palm_aabb_min), "max": _r4(palm_aabb_max)},
        "tool_z_axis_world": _r4(tool_z_world),
        "jaw_closing_axis_world": _r4(jaw_axis_world),
    }
    if not np.allclose(approach_loc, [0.0, 0.0, 1.0], atol=1e-6):
        out["tool_approach_axis_world"] = _r4(tool_approach_world)
    if table_tip_world is not None:
        out["distal_tip_center_world_m"] = _r4(table_tip_world)
        out["pad_midpoint_world_m"] = _r4(0.5 * (pad_centers_world[0] + pad_centers_world[1]))
    else:
        tip_raw = gripper_geometry.get("finger_tip_overhang_past_grip_site_m")
        if tip_raw is None:
            tip_raw = gripper_geometry.get("finger_tip_overhang_past_grip_site_z_m")
        if tip_raw is not None:
            try:
                tip_overhang = float(tip_raw)
            except (TypeError, ValueError):
                tip_overhang = float("nan")
            if np.isfinite(tip_overhang):
                out["distal_tip_center_world_m"] = _r4(p_ee + (tip_overhang + dz_arc) * tool_approach_world)
        if kinematic_model == "parallelogram_linkage":
            out["pad_midpoint_world_m"] = _r4(0.5 * (pad_centers_world[0] + pad_centers_world[1]))
            out["axial_extension_from_open_m"] = round(float(dz_arc), 4)
    return out


def self_occlusion_mask(world_pos_m, bounds: dict[str, Any]) -> np.ndarray:
    """Flag (..., 3) points inside individual pad or palm AABBs from gripper_world_bounds."""
    xyz = np.asarray(world_pos_m)
    if xyz.shape[-1:] != (3,):
        raise ValueError("world_pos_m must have shape (..., 3)")
    mask = np.zeros(xyz.shape[:-1], dtype=bool)
    for box in (*bounds["pad_boxes_world_m"], bounds["palm_box_aabb_world_m"]):
        mask |= np.all((xyz >= box["min"]) & (xyz <= box["max"]), axis=-1)
    return mask


# === Saved-Capture RGB-D Unprojection & Shared Pure-NumPy Geometry ===


def _slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two [w, x, y, z] unit quaternions."""
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        raise ValueError("quaternion norm must be positive")
    a = a / na
    b = b / nb
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.999999:
        out = (1.0 - alpha) * a + alpha * b
        return out / float(np.linalg.norm(out))
    theta = math.acos(min(1.0, max(-1.0, dot)))
    sin_t = math.sin(theta)
    out = (math.sin((1.0 - alpha) * theta) / sin_t) * a + (math.sin(alpha * theta) / sin_t) * b
    return out / float(np.linalg.norm(out))


def quat_wxyz_to_xyzw(q_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) from [w, x, y, z] to [x, y, z, w] (franky Affine order)."""
    arr = np.asarray(q_wxyz, dtype=np.float64)
    if arr.shape[-1] != 4 or not np.all(np.isfinite(arr)):
        raise ValueError("quat_wxyz must have last dim 4 and finite entries")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("quaternion norm must be non-zero")
    q = arr / norms
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0)
    q = q * sign
    return q[..., [1, 2, 3, 0]]


def quat_wxyz_from_xyzw(q_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) from [x, y, z, w] (franky Affine order) to canonical [w, x, y, z]."""
    arr = np.asarray(q_xyzw, dtype=np.float64)
    if arr.shape[-1] != 4 or not np.all(np.isfinite(arr)):
        raise ValueError("quat_xyzw must have last dim 4 and finite entries")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("quaternion norm must be non-zero")
    q = arr / norms
    wxyz = q[..., [3, 0, 1, 2]]
    sign = np.where(wxyz[..., :1] < 0.0, -1.0, 1.0)
    return wxyz * sign


def rpy_xyz_to_quat_wxyz(rpy_rad: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert extrinsic XYZ Euler angles [roll, pitch, yaw] (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)) to [w,x,y,z]."""
    rpy = np.asarray(rpy_rad, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(rpy)):
        raise ValueError("rpy_rad must contain 3 finite numbers")
    cr, sr = math.cos(0.5 * float(rpy[0])), math.sin(0.5 * float(rpy[0]))
    cp, sp = math.cos(0.5 * float(rpy[1])), math.sin(0.5 * float(rpy[1]))
    cy, sy = math.cos(0.5 * float(rpy[2])), math.sin(0.5 * float(rpy[2]))
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    q /= float(np.linalg.norm(q))
    return -q if q[0] < 0.0 else q


def quat_wxyz_to_rpy_xyz(q_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to extrinsic XYZ Euler [roll, pitch, yaw] (rad)."""
    R = quat_wxyz_to_rot(q_wxyz)
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1e-9:
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    else:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def pose_to_matrix(pos: Sequence[float] | np.ndarray, quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous SE(3) matrix from position (3,) and [w, x, y, z] quaternion."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p)):
        raise ValueError("pos must contain 3 finite numbers")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rot(quat_wxyz)
    T[:3, 3] = p
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (pos (3,), quat_wxyz (4,)) from a 4x4 homogeneous SE(3) matrix."""
    M = np.asarray(T, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(M)):
        raise ValueError("transform matrix must be finite")
    q = rot_to_quat_wxyz(M[:3, :3])
    if q[0] < 0.0:
        q = -q
    return M[:3, 3].copy(), q


def transform_points(T_dst_src: np.ndarray, xyz_src: Sequence[float] | np.ndarray) -> np.ndarray:
    """Transform point(s) (3,) or (..., 3) by 4x4 homogeneous matrix T_dst_src."""
    M = np.asarray(T_dst_src, dtype=np.float64).reshape(4, 4)
    pts = np.asarray(xyz_src, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"expected last dim 3, got {pts.shape}")
    return pts @ M[:3, :3].T + M[:3, 3]


def transform_vectors(T_dst_src: np.ndarray, vec_src: Sequence[float] | np.ndarray) -> np.ndarray:
    """Rotate direction vector(s) (3,) or (..., 3) by 3x3 or 4x4 transform without translation."""
    M = np.asarray(T_dst_src, dtype=np.float64)
    R = M[:3, :3]
    v = np.asarray(vec_src, dtype=np.float64)
    if v.shape[-1] != 3:
        raise ValueError(f"expected last dim 3, got {v.shape}")
    return v @ R.T


def base_to_world_points(base_xyz: Sequence[float] | np.ndarray, base_to_world: np.ndarray) -> np.ndarray:
    """Inverse of ``world_to_base``: transform robot-base coordinates into world frame."""
    return transform_points(base_to_world, base_xyz)


def transform_pose(
    pos: Sequence[float] | np.ndarray,
    quat_wxyz: Sequence[float] | np.ndarray,
    T_dst_src: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a pose (pos, quat_wxyz) by 4x4 homogeneous transform T_dst_src."""
    M = np.asarray(T_dst_src, dtype=np.float64).reshape(4, 4)
    return matrix_to_pose(M @ pose_to_matrix(pos, quat_wxyz))


def wrench_base_to_world(
    wrench_base: Sequence[float] | np.ndarray,
    base_to_world: np.ndarray | None = None,
    *,
    robot_on_env_sign: bool = True,
    p_base_src_m: Sequence[float] | np.ndarray | None = None,
    p_base_dst_m: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Convert base-frame 6D wrench [Fx, Fy, Fz, Mx, My, Mz] into world env-on-robot reaction at dst point.

    Franka ``O_F_ext_hat_K`` is expressed in base frame O at stiffness frame K with sign
    positive when the ROBOT exerts force on the environment (``robot_on_env_sign=True``).
    Shifting from point K (``p_base_src_m``) to TCP P (``p_base_dst_m``) and flipping sign yields:
        F_W = -R_W_O @ F_O
        M_W = -R_W_O @ (M_O + (p_O_K - p_O_P) x F_O)
    """
    w = np.asarray(wrench_base, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        raise ValueError("wrench_base must contain 6 finite numbers")
    F_o = w[:3]
    M_o = w[3:]
    if p_base_src_m is not None and p_base_dst_m is not None:
        r_lever = np.asarray(p_base_src_m, dtype=np.float64).reshape(3) - np.asarray(
            p_base_dst_m, dtype=np.float64
        ).reshape(3)
        M_o = M_o + np.cross(r_lever, F_o)
    R_w_o = np.eye(3, dtype=np.float64) if base_to_world is None else np.asarray(base_to_world, dtype=np.float64).reshape(4, 4)[:3, :3]
    sgn = -1.0 if robot_on_env_sign else 1.0
    return np.concatenate([sgn * (R_w_o @ F_o), sgn * (R_w_o @ M_o)])


def parse_manifest_camera(
    manifest: dict[str, Any],
    camera: str,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Parse camera intrinsics, world-frame extrinsics, and pixel-center offset from ``cameras.json``.

    Supports both Sim/Piper (``pixel_origin="corner"`` -> ``delta=0.5``; ``camera_to_world``) and
    FR3 OpenCV calibration (``pixel_origin="center"`` -> ``delta=0.0``; ``camera_to_base`` or ``camera_to_world``).
    """
    cameras = manifest.get("cameras") or {}
    if camera not in cameras or Path(camera).name != camera:
        raise ValueError(f"camera {camera!r} is missing from capture manifest")
    view = cameras[camera]
    conv = manifest.get("convention") if isinstance(manifest.get("convention"), dict) else {}

    pixel_origin = view.get("pixel_origin", conv.get("pixel_origin"))
    pixel_center = view.get("pixel_center", conv.get("pixel_center"))
    pixel_center_offset = view.get("pixel_center_offset", conv.get("pixel_center_offset"))
    if pixel_origin is not None:
        po = str(pixel_origin).strip().lower()
        if po == "corner":
            pixel_offset = 0.5
        elif po == "center":
            pixel_offset = 0.0
        else:
            raise ValueError(f"unknown pixel_origin {pixel_origin!r}; expected 'corner' or 'center'")
    elif pixel_center_offset is not None:
        pixel_offset = float(pixel_center_offset)
        if not math.isfinite(pixel_offset) or pixel_offset not in (0.0, 0.5):
            raise ValueError(f"invalid pixel_center_offset {pixel_center_offset!r}; expected 0.0 or 0.5")
    elif pixel_center is not None:
        pc = str(pixel_center).replace(" ", "").lower()
        if pc in ("u+0.5,v+0.5", "0.5"):
            pixel_offset = 0.5
        elif pc in ("u,v", "0", "0.0"):
            pixel_offset = 0.0
        else:
            raise ValueError(f"unknown pixel_center {pixel_center!r}")
    elif strict:
        raise ValueError("manifest missing explicit pixel_origin ('corner' or 'center') / pixel_center")
    else:
        pixel_offset = 0.5

    b2w_map = {
        str(arm): np.asarray(mat, dtype=np.float64).reshape(4, 4)
        for arm, mat in (manifest.get("base_to_world") or {}).items()
    }
    frame_target = str(view.get("camera_frame_target", conv.get("camera_frame_target", "world"))).strip().lower()
    if "camera_to_world" in view and view["camera_to_world"] is not None:
        T_c2w = np.asarray(view["camera_to_world"], dtype=np.float64).reshape(4, 4)
    elif "camera_to_base" in view and view["camera_to_base"] is not None:
        T_c2b = np.asarray(view["camera_to_base"], dtype=np.float64).reshape(4, 4)
        if "arm" in b2w_map:
            T_b2w = b2w_map["arm"]
        elif len(b2w_map) == 1:
            T_b2w = next(iter(b2w_map.values()))
        elif len(b2w_map) == 0:
            T_b2w = np.eye(4, dtype=np.float64)
        else:
            raise ValueError(
                f"camera {camera!r} uses camera_to_base on multi-arm manifest without explicit arm base_to_world"
            )
        T_c2w = T_b2w @ T_c2b
    else:
        raise ValueError(f"camera {camera!r} missing camera_to_world / camera_to_base in manifest")

    if frame_target not in ("world", "base"):
        raise ValueError(f"unknown camera_frame_target {frame_target!r}; expected 'world' or 'base'")

    width, height = int(view["wh"][0]), int(view["wh"][1])
    K = np.asarray(view["intrinsic"], dtype=np.float64).reshape(3, 3)
    raw_near = view.get("near_m")
    near_m = float(raw_near) if (raw_near is not None and math.isfinite(float(raw_near)) and float(raw_near) > 0.0) else 1e-4
    raw_far = view.get("far_m")
    far_m = float(raw_far) if (raw_far is not None and math.isfinite(float(raw_far)) and float(raw_far) > near_m) else None
    return {
        "width": width,
        "height": height,
        "intrinsic": K,
        "camera_to_world": T_c2w,
        "pixel_offset": pixel_offset,
        "near_m": near_m,
        "far_m": far_m,
        "base_to_world": b2w_map,
        "view": view,
    }


def camera_ray(
    uv: Sequence[float] | np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    pixel_offset: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(origin_world_m, unit_dir_world)`` for single ``(2,)`` or batch ``(N, 2)`` pixels."""
    arr = np.asarray(uv, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 2) if single else arr
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError(f"uv must have shape (2,) or (N, 2) finite numbers, got {arr.shape}")
    K = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    T = np.asarray(camera_to_world, dtype=np.float64).reshape(4, 4)
    hom = np.vstack([pts[:, 0] + float(pixel_offset), pts[:, 1] + float(pixel_offset), np.ones(pts.shape[0])])
    ray_cam = np.linalg.solve(K, hom)
    ray_world = (T[:3, :3] @ ray_cam).T
    unit_dir = ray_world / np.linalg.norm(ray_world, axis=1, keepdims=True)
    origin = T[:3, 3].copy()
    if single:
        return origin, unit_dir[0]
    return np.broadcast_to(origin, unit_dir.shape).copy(), unit_dir


def unproject_pixels(
    uv: Sequence[float] | np.ndarray,
    depth_m: float | Sequence[float] | np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    pixel_offset: float = 0.5,
) -> np.ndarray:
    """Exact OpenCV axial-Z pinhole unprojection ``p_W = t + R @ (K^-1 [u+d, v+d, 1]^T * Z)``."""
    arr = np.asarray(uv, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 2) if single else arr
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"uv must have shape (2,) or (N, 2), got {arr.shape}")
    z = np.asarray(depth_m, dtype=np.float64).reshape(-1)
    if z.size == 1 and pts.shape[0] > 1:
        z = np.full(pts.shape[0], float(z[0]), dtype=np.float64)
    if z.size != pts.shape[0]:
        raise ValueError(f"depth_m size {z.size} does not match uv count {pts.shape[0]}")
    K = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    T = np.asarray(camera_to_world, dtype=np.float64).reshape(4, 4)
    hom = np.vstack([pts[:, 0] + float(pixel_offset), pts[:, 1] + float(pixel_offset), np.ones(pts.shape[0])])
    cam_xyz = np.linalg.solve(K, hom) * z[None, :]
    world_xyz = (T[:3, :3] @ cam_xyz).T + T[:3, 3]
    invalid = ~(np.all(np.isfinite(pts), axis=1) & np.isfinite(z) & (z > 0.0))
    if np.any(invalid):
        world_xyz[invalid] = np.nan
    return world_xyz[0] if single else world_xyz


def project_points(
    world_xyz: Sequence[float] | np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    pixel_offset: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world 3D point(s) ``(3,)`` or ``(N, 3)`` into ``(uv_px, axial_z_m, in_front)``."""
    arr = np.asarray(world_xyz, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 3) if single else arr
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"world_xyz must have shape (3,) or (N, 3), got {arr.shape}")
    K = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    T = np.asarray(camera_to_world, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    p_cam = (pts - t) @ R  # R^T (p_W - t)
    z = p_cam[:, 2]
    in_front = np.all(np.isfinite(pts), axis=1) & np.isfinite(z) & (z > 1e-9)
    uv = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(in_front):
        b = (K @ p_cam[in_front].T).T
        uv[in_front, 0] = b[:, 0] / b[:, 2] - float(pixel_offset)
        uv[in_front, 1] = b[:, 1] / b[:, 2] - float(pixel_offset)
    if single:
        return uv[0], np.asarray(z[0], dtype=np.float64), np.asarray(bool(in_front[0]), dtype=bool)
    return uv, z, in_front


def intersect_plane(
    origin_m: Sequence[float] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    plane: float | Sequence[float] | np.ndarray,
    *,
    plane_point: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Intersect ray ``origin_m + s * direction`` (s > 0) with a horizontal or tilted plane.

    ``plane`` accepts:
      - scalar ``z_m``: horizontal plane ``Z = z_m``;
      - 3-vector normal ``[nx, ny, nz]`` with ``plane_point=[x0, y0, z0]``: ``n · (p - p0) = 0``;
      - 4-vector ``[nx, ny, nz, d]``: plane equation ``nx*x + ny*y + nz*z = d``.
    """
    o = np.asarray(origin_m, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(o)) and np.all(np.isfinite(d))):
        raise ValueError("origin_m and direction must be finite 3-vectors")
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-12:
        raise ValueError("ray direction must be non-zero")
    d = d / d_norm

    if np.isscalar(plane):
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rhs = float(plane)
    else:
        pl = np.asarray(plane, dtype=np.float64).reshape(-1)
        if pl.size == 4:
            n = pl[:3]
            rhs = float(pl[3])
        elif pl.size == 3:
            if plane_point is None:
                raise ValueError("plane_point is required when plane is a 3-vector normal")
            p0 = np.asarray(plane_point, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(p0)):
                raise ValueError("plane_point must be a finite 3-vector")
            n = pl
            rhs = float(np.dot(n, p0))
        else:
            raise ValueError(f"plane must be scalar z_m, 3-vector normal, or 4-vector [nx,ny,nz,d]; got shape {pl.shape}")
    n_norm = float(np.linalg.norm(n))
    if not (np.all(np.isfinite(n)) and math.isfinite(rhs) and n_norm > 1e-12):
        raise ValueError("invalid plane specification")
    n = n / n_norm
    rhs = rhs / n_norm
    denom = float(np.dot(n, d))
    if abs(denom) < 1e-6:
        raise ValueError("ray is nearly parallel to plane")
    s = (rhs - float(np.dot(n, o))) / denom
    if s <= 0.0:
        raise ValueError(f"plane intersection lies behind ray origin (s={s:.6f} <= 0)")
    return o + s * d


def triangulate_rays(
    origins_m: Sequence[Sequence[float]] | np.ndarray,
    unit_dirs: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Least-squares closest point to N >= 2 world-frame 3D rays."""
    O = np.asarray(origins_m, dtype=np.float64).reshape(-1, 3)
    D = np.asarray(unit_dirs, dtype=np.float64).reshape(-1, 3)
    if O.shape[0] < 2 or O.shape != D.shape:
        raise ValueError("triangulate_rays requires at least 2 matching (N, 3) origins and directions")
    if not (np.all(np.isfinite(O)) and np.all(np.isfinite(D))):
        raise ValueError("origins and directions must be finite")
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o_i, d_i in zip(O, D):
        P_i = I3 - np.outer(d_i, d_i)
        A += P_i
        b += P_i @ o_i
    point = np.linalg.solve(A, b)
    per_ray_dist = []
    for o_i, d_i in zip(O, D):
        diff = point - o_i
        perp = diff - float(np.dot(diff, d_i)) * d_i
        per_ray_dist.append(float(np.linalg.norm(perp)))
    return {
        "point_m": point,
        "skew_gap_m": float(2.0 * max(per_ray_dist)) if len(per_ray_dist) == 2 else float(max(per_ray_dist)),
        "per_ray_dist_m": per_ray_dist,
    }


def _unproject_depth_uv(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    pixel_offset: float = 0.5,
    near_m: float = 0.0,
    far_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OpenCV pinhole unprojection shared by pilot observe() and unproject_capture()."""
    u_i = np.asarray(u, dtype=np.int64).reshape(-1)
    v_i = np.asarray(v, dtype=np.int64).reshape(-1)
    n = u_i.shape[0]
    pixel_xy = np.stack([u_i, v_i], axis=1)
    z = np.asarray(depth[v_i, u_i], dtype=np.float64)
    valid = np.isfinite(z) & (z > 0.0) & (z >= float(near_m))
    if far_m is not None:
        valid &= z <= float(far_m)
    depth_m = np.where(valid, z, np.nan)
    world_pos_m = np.full((n, 3), np.nan, dtype=np.float64)
    if np.any(valid):
        world_pos_m[valid] = unproject_pixels(
            pixel_xy[valid],
            z[valid],
            intrinsic,
            camera_to_world,
            pixel_offset=pixel_offset,
        )
    return pixel_xy, depth_m, world_pos_m, valid


def _capture_id(capture_id: str | Path) -> str:
    cid = str(capture_id).removeprefix("obs/").removesuffix("/")
    if not cid or cid == ".." or Path(cid).name != cid:
        raise ValueError(f"invalid capture_id={capture_id!r}")
    return cid


def _load_rgb_array(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        if img.size[::-1] != shape:
            raise ValueError(f"RGB shape {img.size[::-1]} does not match manifest {shape}")
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def unproject_capture(
    capture_id: str,
    camera: str,
    coords: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    normalized: bool = True,
    obs_dir: str | Path = "obs",
    as_grid: bool = False,
    include_rgb: bool = False,
) -> dict[str, Any]:
    """Vectorized NumPy unprojection from a saved capture under ``<obs_dir>/<capture_id>/``.

    Reads ``cameras.json`` and ``<camera>_depth.npy`` and unprojects either arbitrary
    ``(N, 2)`` coordinates (normalized ``[x01, y01]`` in ``[0, 1]`` when ``normalized=True``,
    or pixel ``[u, v]`` when ``normalized=False``) or the full image grid (``coords=None``).
    Honors explicit ``pixel_origin`` (``'corner'`` -> ``+0.5``, ``'center'`` -> ``0.0``) and
    both ``camera_to_world`` and ``camera_to_base`` manifests.
    Set ``include_rgb=True`` for uint8 ``rgb`` aligned with every pixel, including invalid depths.
    """
    if as_grid and coords is not None:
        raise ValueError("as_grid=True requires coords=None (full image grid)")
    capture_dir = Path(obs_dir) / _capture_id(capture_id)
    manifest = json.loads((capture_dir / "cameras.json").read_text(encoding="utf-8"))
    parsed = parse_manifest_camera(manifest, camera, strict=False)
    width, height = parsed["width"], parsed["height"]
    depth = np.load(capture_dir / f"{camera}_depth.npy", allow_pickle=False)
    if depth.shape != (height, width):
        raise ValueError(f"invalid saved depth shape {depth.shape} for camera {camera!r} (expected {(height, width)})")

    if coords is None:
        v, u = np.indices((height, width), dtype=np.int64).reshape(2, -1)
    else:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim == 1 and arr.shape == (2,):
            arr = arr.reshape(1, 2)
        elif arr.size == 0 and arr.shape in ((0,), (0, 2)):
            arr = arr.reshape(0, 2)
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("coords must contain finite numbers")
        if normalized:
            if arr.shape[0] > 0 and (np.any(arr < 0.0) or np.any(arr > 1.0)):
                raise ValueError(
                    "normalized coords must lie in [0.0, 1.0]; pass normalized=False for pixel [u, v] coordinates"
                )
            u = np.rint(arr[:, 0] * (width - 1)).astype(np.int64)
            v = np.rint(arr[:, 1] * (height - 1)).astype(np.int64)
        else:
            u = np.rint(arr[:, 0]).astype(np.int64)
            v = np.rint(arr[:, 1]).astype(np.int64)
            if arr.shape[0] > 0 and (np.any(u < 0) or np.any(u >= width) or np.any(v < 0) or np.any(v >= height)):
                raise ValueError(f"pixel coords out of bounds for image size ({width}, {height})")

    pixel_xy, depth_m, world_pos_m, valid = _unproject_depth_uv(
        depth,
        parsed["intrinsic"],
        parsed["camera_to_world"],
        u,
        v,
        pixel_offset=parsed["pixel_offset"],
        near_m=parsed["near_m"],
        far_m=parsed["far_m"],
    )
    if as_grid:
        pixel_xy = pixel_xy.reshape(height, width, 2)
        depth_m = depth_m.reshape(height, width)
        world_pos_m = world_pos_m.reshape(height, width, 3)
        valid = valid.reshape(height, width)
    result = {
        "pixel_xy": pixel_xy,
        "depth_m": depth_m,
        "world_pos_m": world_pos_m,
        "valid": valid,
        "base_to_world": parsed["base_to_world"],
    }
    if include_rgb:
        rgb = _load_rgb_array(capture_dir / f"{camera}_rgb.png", (height, width))
        result["rgb"] = rgb if as_grid else rgb[v, u]
    return result


# === Legacy V1 Calibrated-Pixel Unprojection ===


def select_patch_depth_m(
    valid_depths: np.ndarray,
    center_depth_m: float,
    *,
    min_depth_m: float = 1e-4,
    max_depth_m: float | None = None,
) -> float:
    """Select metric patch depth preserving thin foreground centers over background medians."""
    z_median = float(np.median(valid_depths))
    d_c = float(center_depth_m)
    patch_span = float(np.max(valid_depths) - np.min(valid_depths)) if valid_depths.size > 1 else 0.0
    center_valid = math.isfinite(d_c) and (d_c >= min_depth_m) and (max_depth_m is None or d_c <= max_depth_m)
    if center_valid and abs(z_median - d_c) > 0.025:
        inliers = valid_depths[np.abs(valid_depths - d_c) <= 0.025]
        return float(np.mean(inliers)) if inliers.size > 0 else d_c
    if not center_valid and patch_span > 0.04:
        return float(np.min(valid_depths))
    return z_median


def unproject_calibrated_pixel(
    *,
    camera_name: str,
    calibration: dict[str, Any],
    rgb: np.ndarray,
    depth_m: np.ndarray,
    u: float,
    v: float,
    normalized: bool = False,
    patch_radius_px: int = 1,
    label: str | None = None,
    active_arm: str = "right",
    check_floor_hit: bool = False,
) -> dict[str, Any]:
    """Unproject a marked camera pixel to 3D world & robot-base coordinates via OpenCV pinhole math."""
    h, w = int(depth_m.shape[0]), int(depth_m.shape[1])
    if normalized:
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return {
                "label": label,
                "camera": camera_name,
                "u_px": -1,
                "v_px": -1,
                "valid": False,
                "note": f"normalized (u={u}, v={v}) out of [0, 1]",
            }
        u_f, v_f = u * (w - 1), v * (h - 1)
    else:
        u_f, v_f = float(u), float(v)

    u_px, v_px = int(round(u_f)), int(round(v_f))
    if not (0 <= u_px < w and 0 <= v_px < h):
        return {
            "label": label,
            "camera": camera_name,
            "u_px": u_px,
            "v_px": v_px,
            "valid": False,
            "note": f"pixel ({u_px}, {v_px}) out of image bounds ({w}x{h})",
        }

    raw_near = calibration.get("near_m")
    near_m = (
        float(raw_near)
        if (raw_near is not None and math.isfinite(float(raw_near)) and float(raw_near) > 0.0)
        else 1e-4
    )
    raw_far = calibration.get("far_m")
    far_m = (
        float(raw_far)
        if (raw_far is not None and math.isfinite(float(raw_far)) and float(raw_far) > near_m)
        else None
    )

    r = max(0, int(patch_radius_px))
    patch = depth_m[max(0, v_px - r) : min(h, v_px + r + 1), max(0, u_px - r) : min(w, u_px + r + 1)]
    valid_mask = np.isfinite(patch) & (patch >= near_m)
    if far_m is not None:
        valid_mask &= patch <= far_m
    valid_depths = patch[valid_mask]
    px_rgb = [int(c) for c in rgb[v_px, u_px, :3]]
    if valid_depths.size == 0:
        return {
            "label": label,
            "camera": camera_name,
            "u_px": u_px,
            "v_px": v_px,
            "rgb": px_rgb,
            "valid": False,
            "note": "no finite metric depth at marked pixel (sky/background)",
        }

    z_c = select_patch_depth_m(
        valid_depths, float(depth_m[v_px, u_px]), min_depth_m=near_m, max_depth_m=far_m
    )
    patch_span = float(np.max(valid_depths) - np.min(valid_depths)) if valid_depths.size > 1 else 0.0

    K = np.asarray(calibration["intrinsic"], dtype=np.float64)
    T_c2w = np.asarray(calibration["camera_to_world"], dtype=np.float64)
    x_c = ((u_px + 0.5) - float(K[0, 2])) * z_c / float(K[0, 0])
    y_c = ((v_px + 0.5) - float(K[1, 2])) * z_c / float(K[1, 1])
    p_cam = np.array([x_c, y_c, z_c, 1.0], dtype=np.float64)
    p_world = (T_c2w @ p_cam)[:3]

    notes: list[str] = []
    if patch_span > 0.04:
        notes.append("depth_edge")
    if valid_depths.size >= 2 and patch_span > 0.12:
        d_min = float(np.min(valid_depths))
        d_max = float(np.max(valid_depths))
        notes.append(
            f"depth discontinuity across patch (min={d_min:.3f}m, max={d_max:.3f}m; "
            "ray may straddle object edge or wicker/mesh gap onto background)"
        )
    if z_c < 0.105 and (
        "eye_in_hand" in camera_name or str(calibration.get("mounted_on", "world")) != "world"
    ):
        notes.append(
            "near-field depth (<0.105m on wrist camera — verify RGB; may be gripper finger/housing or a very close/grasped scene object)"
        )
    if z_c > 2.8:
        notes.append(f"far depth ({z_c:.2f}m > 2.8m; likely background)")
    if check_floor_hit and z_c > 1.45 and abs(float(p_world[2])) <= 0.012:
        notes.append("world z~0.00m floor hit")
    note = "; ".join(notes) if notes else None

    out: dict[str, Any] = {
        "label": label,
        "camera": camera_name,
        "u_px": u_px,
        "v_px": v_px,
        "depth_m": round(z_c, 5),
        "rgb": px_rgb,
        "world_pos_m": np.round(p_world, 5).tolist(),
        "valid": True,
        "note": note,
    }
    if "camera_to_left_base" in calibration and "camera_to_right_base" in calibration:
        T_c2lb = np.asarray(calibration["camera_to_left_base"], dtype=np.float64)
        T_c2rb = np.asarray(calibration["camera_to_right_base"], dtype=np.float64)
        p_lbase = (T_c2lb @ p_cam)[:3]
        p_rbase = (T_c2rb @ p_cam)[:3]
        active_base = p_lbase if active_arm == "left" else p_rbase
        out["base_pos_m"] = np.round(active_base, 5).tolist()
        out["left_base_pos_m"] = np.round(p_lbase, 5).tolist()
        out["right_base_pos_m"] = np.round(p_rbase, 5).tolist()
    else:
        T_c2b = np.asarray(calibration["camera_to_base"], dtype=np.float64)
        p_base = (T_c2b @ p_cam)[:3]
        out["base_pos_m"] = np.round(p_base, 5).tolist()
    return out
