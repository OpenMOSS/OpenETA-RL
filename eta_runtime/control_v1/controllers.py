"""Real-time MuJoCo torque controllers for closed-loop agentic control v1.

All four modes output raw 7-DoF joint torques (N*m) applied at 100 Hz on the
exact MuJoCo Panda model:

1. ``osc``: Dynamic-consistent Operational-Space Control with inertia matrix
   ``Lambda = (J M^-1 J^T + eps I)^-1``, dynamically consistent null-space
   projector ``N = I - J^T J_bar^T``, per-joint null-space posture weights, and
   optional hybrid Z force control (compliant axis + force feedforward/feedback).
2. ``ik_pd``: Damped-least-squares / null-space IK converted to a joint-space
   target tracked by joint PD + gravity/Coriolis compensation, plus optional
   Z force compliance.
3. ``joint_pd``: Direct joint-space PD + gravity/Coriolis compensation tracking
   explicit 7-DoF joint targets ``q_target``.
4. ``custom_torque``: Isolated off-process Python controller ``compute_torque(obs, goal)``
   with optional gravity compensation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import control_math as _math
else:
    import control_math as _math

if TYPE_CHECKING:
    from .sandbox import CustomAction, CustomControllerError as CustomControllerError, SandboxedTorquePolicy
    from .wipe_env import ObstacleWipeEnv

MUJOCO_CONTROL_SUBSTEPS = _math.MUJOCO_CONTROL_SUBSTEPS
MUJOCO_FT_EMA_ALPHA = _math.MUJOCO_FT_EMA_ALPHA
PANDA_TORQUE_LIMITS = _math.PANDA_TORQUE_LIMITS
ROBOCASA_BASE_HOLD_KP = _math.ROBOCASA_BASE_HOLD_KP
ROBOCASA_TORSO_HOLD_KD = _math.ROBOCASA_TORSO_HOLD_KD
ROBOCASA_TORSO_HOLD_KP = _math.ROBOCASA_TORSO_HOLD_KP
_is_panda_torque_limits = _math.is_panda_torque_limits
_panda_q6_floor_and_grad = _math.panda_q6_floor_and_grad
joint_pd_torque = _math.joint_pd_torque
orientation_error_world = _math.orientation_error_world
osc_builtin_limits = _math.osc_builtin_limits
osc_torque = _math.osc_torque
quat_wxyz_to_rot = _math.quat_wxyz_to_rot


def _sandbox_types() -> tuple[Any, Any, Any]:
    """Lazily import host sandbox handles so flat ``robot_sdk/`` imports need no sandbox."""
    try:
        from .sandbox import CustomAction, CustomControllerError, SandboxedTorquePolicy

        return CustomAction, CustomControllerError, SandboxedTorquePolicy
    except ImportError:  # pragma: no cover — host sandbox omitted from staged robot_sdk/
        return Any, RuntimeError, Any


def __getattr__(name: str) -> Any:
    if name in ("CustomAction", "CustomControllerError", "SandboxedTorquePolicy"):
        ca, cce, stp = _sandbox_types()
        return {"CustomAction": ca, "CustomControllerError": cce, "SandboxedTorquePolicy": stp}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CONTROLLER_MODES = ("osc", "ik_pd", "joint_pd", "custom_torque", "custom")
CUSTOM_CONTROLLER_MODES = ("custom_torque", "custom")
_FORBIDDEN_POLICY_OBS_KEYS = frozenset(("task_success", "wiped_mask", "checker_error"))


def select_nearest_antipodal_downward_presets(
    ref_quat_wxyz: list[float] | np.ndarray,
) -> dict[str, list[float]]:
    """Choose world-frame downward Panda ``grip_site`` antipodal presets nearest to ``ref_quat_wxyz``.

    Avoids 180-degree wrist wraps on rotated bases (e.g. RoboCasa PandaOmron at yaw=90/180 deg)
    by picking whichever antipode in each identical-jaw-axis pair has larger ``|dot(q_ref, q)|``.
    """
    q_ref = np.asarray(ref_quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q_ref))
    if n < 1e-12:
        q_ref = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    else:
        q_ref = q_ref / n

    def _pick(q_a: list[float], q_b: list[float]) -> list[float]:
        va = np.asarray(q_a, dtype=np.float64)
        vb = np.asarray(q_b, dtype=np.float64)
        va = va / float(np.linalg.norm(va))
        vb = vb / float(np.linalg.norm(vb))
        # Tie-break toward q_a so identity base_yaw=0 keeps [0,1,0,0] and [0,0.707107,0.707107,0].
        if abs(float(np.dot(q_ref, vb))) > abs(float(np.dot(q_ref, va))) + 1e-9:
            return list(q_b)
        return list(q_a)

    jaws_x = _pick([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    jaws_y = _pick([0.0, 0.707107, 0.707107, 0.0], [0.0, 0.707107, -0.707107, 0.0])
    return {
        "jaws_world_x": jaws_x,
        "jaws_world_y": jaws_y,
    }


def panda_gripper_spec(
    ref_quat_wxyz: list[float] | np.ndarray | None, hand_to_grip_site: Sequence[float],
    width_range_m: tuple[float, float] = (0.0, 0.08), *, include_pad_geometry: bool = True,
    base_to_world: list[list[float]] | np.ndarray | None = None,
    include_ref_quat: bool = False,
) -> dict[str, Any]:
    """Build the Panda gripper fields for robot_spec.json from the live wrist orientation."""
    presets = (
        select_nearest_antipodal_downward_presets(ref_quat_wxyz)
        if ref_quat_wxyz is not None
        else downward_presets_from_base_to_world(np.eye(4) if base_to_world is None else base_to_world)
    )
    downward_presets: dict[str, Any] = {
        **presets,
        "approach_local_axis": [0.0, 0.0, 1.0],
        "jaw_closing_local_axis": [1.0, 0.0, 0.0],
    }
    if include_ref_quat and ref_quat_wxyz is not None:
        downward_presets["selected_nearest_to_home_ee_quat_wxyz"] = np.round(ref_quat_wxyz, 5).tolist()
    return {
        "downward_quat_presets": downward_presets,
        "gripper_geometry": {
            "grip_site": "midpoint between finger pads when closing",
            "width_range_m": list(width_range_m),
            "closing_axis_in_grip_site": [1.0, 0.0, 0.0],
            **({
                "finger_pad_center_in_grip_site_at_open_m": [[-0.0435, 0.0, -0.0036], [0.0435, 0.0, -0.0036]],
                "finger_pad_half_extents_in_grip_site_m": [0.004, 0.008, 0.008],
                "finger_tip_overhang_past_grip_site_z_m": 0.00925,
                "palm_box_in_grip_site_m": {"center": [0.002, 0.0, -0.077], "half_extents": [0.102, 0.032, 0.046]},
            } if include_pad_geometry else {}),
            "default_downward_quat_wxyz": presets["jaws_world_x"],
            **({"default_downward_closing_world_axis": "+/-X (tool +z -> world -z, fingers close along world X)"}
               if include_pad_geometry else {}),
            "yaw90_downward_quat_wxyz": presets["jaws_world_y"],
            **({"yaw90_downward_closing_world_axis": "+/-Y (tool +z -> world -z, fingers close along world Y)"}
               if include_pad_geometry else {}),
            "panda_hand_to_grip_site_transform": list(hand_to_grip_site),
        },
    }


def downward_presets_from_base_to_world(
    base_to_world: list[list[float]] | np.ndarray,
) -> dict[str, list[float]]:
    """Estimate Panda ``grip_site`` home EE orientation from ``base_to_world`` and pick nearest antipodal presets."""
    T_bw = np.asarray(base_to_world, dtype=np.float64).reshape(4, 4)
    # Standard Panda q_home (joint7 ~ +0.71..0.785 rad) at identity base has grip_site quat ~ [0, 0.707107, 0.707107, 0].
    R_home_base = quat_wxyz_to_rot(np.array([0.0, 0.707107, 0.707107, 0.0], dtype=np.float64))
    R_home_world = T_bw[:3, :3] @ R_home_base
    q_xyzw = Rotation.from_matrix(R_home_world).as_quat()
    q_ref = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    return select_nearest_antipodal_downward_presets(q_ref)


def build_custom_policy_obs(
    env: Any,
    *,
    supports_direct_torque: bool = True,
    control_dt_s: float = 0.01,
) -> dict[str, Any]:
    """Build strictly public non-privileged ``obs`` for custom closed-loop policies.

    Forwards full-precision robot kinematics/dynamics (``q``, ``dq``, ``ee_pos_m``,
    ``ee_R``, ``ee_quat_wxyz``, ``ee_jacobian``, ``mass_matrix``, ``qfrc_bias_nm``,
    ``torque_limits_nm``, filtered ``wrench_world_n_nm``, and unfiltered
    ``wrench_raw_world_n_nm``) while explicitly excluding any verifier/GT fields.
    """
    raw_state = env.read_state()
    obs = {k: v for k, v in raw_state.items() if k not in _FORBIDDEN_POLICY_OBS_KEYS}
    obs["control_dt_s"] = float(control_dt_s)

    if supports_direct_torque:
        data = getattr(env, "data", None)
        qpos_idx = getattr(env, "joint_qpos_idx", None)
        qvel_idx = getattr(env, "joint_qvel_idx", None)
        if data is not None and qpos_idx is not None and hasattr(data, "qpos"):
            q = np.asarray(data.qpos[qpos_idx], dtype=np.float64)
            obs["q"] = q.tolist()
        if data is not None and qvel_idx is not None and hasattr(data, "qvel"):
            dq = np.asarray(data.qvel[qvel_idx], dtype=np.float64)
            obs["dq"] = dq.tolist()
        else:
            dq = np.asarray(obs.get("dq", ()), dtype=np.float64)

        if callable(getattr(env, "ee_pose", None)):
            ee_pos, ee_R, ee_quat = env.ee_pose()
            obs["ee_pos_m"] = np.asarray(ee_pos, dtype=np.float64).reshape(3).tolist()
            obs["ee_R"] = np.asarray(ee_R, dtype=np.float64).reshape(3, 3).tolist()
            obs["ee_quat_wxyz"] = np.asarray(ee_quat, dtype=np.float64).reshape(4).tolist()
        if callable(getattr(env, "ee_jacobian", None)):
            J = np.asarray(env.ee_jacobian(), dtype=np.float64)
            obs["ee_jacobian"] = J.tolist()
            if dq.size == J.shape[1]:
                obs["ee_vel_m_rad_s"] = (J @ dq).tolist()
        if callable(getattr(env, "mass_matrix", None)):
            obs["mass_matrix"] = np.asarray(env.mass_matrix(), dtype=np.float64).tolist()
        if callable(getattr(env, "gravity_coriolis", None)):
            obs["qfrc_bias_nm"] = np.asarray(env.gravity_coriolis(), dtype=np.float64).tolist()
        raw_limits = getattr(
            env,
            "torque_limits_nm",
            getattr(env, "_torque_limits_nm", getattr(env, "torque_limits", PANDA_TORQUE_LIMITS)),
        )
        obs["torque_limits_nm"] = np.asarray(raw_limits, dtype=np.float64).reshape(-1).tolist()
        if callable(getattr(env, "measured_wrench_world", None)):
            f_w, t_w = env.measured_wrench_world()
            obs["wrench_world_n_nm"] = np.concatenate(
                [np.asarray(f_w, dtype=np.float64).reshape(3), np.asarray(t_w, dtype=np.float64).reshape(3)]
            ).tolist()
            obs["force_norm_n"] = float(np.linalg.norm(f_w))
        if callable(getattr(env, "raw_wrench_world", None)):
            f_r, t_r = env.raw_wrench_world()
            obs["wrench_raw_world_n_nm"] = np.concatenate(
                [np.asarray(f_r, dtype=np.float64).reshape(3), np.asarray(t_r, dtype=np.float64).reshape(3)]
            ).tolist()
        elif "wrench_world_n_nm" in obs:
            obs["wrench_raw_world_n_nm"] = list(obs["wrench_world_n_nm"])

        # Per-finger raw proprioception + joint limits & home posture for compliant 100 Hz control.
        snap = getattr(env, "_snap", None)
        snap_dict = snap if isinstance(snap, dict) else {}
        g_qpos_idx = getattr(env, "gripper_qpos_idx", None)
        g_qvel_idx = getattr(env, "gripper_qvel_idx", None)
        finger_qpos: Any = None
        finger_qvel: Any = None
        if data is not None and g_qpos_idx is not None and len(g_qpos_idx) > 0 and hasattr(data, "qpos"):
            finger_qpos = np.asarray(data.qpos[g_qpos_idx], dtype=np.float64).reshape(-1).tolist()
        elif snap_dict.get("finger_qpos") is not None:
            finger_qpos = np.asarray(snap_dict["finger_qpos"], dtype=np.float64).reshape(-1).tolist()
        if data is not None and g_qvel_idx is not None and len(g_qvel_idx) > 0 and hasattr(data, "qvel"):
            finger_qvel = np.asarray(data.qvel[g_qvel_idx], dtype=np.float64).reshape(-1).tolist()
        elif snap_dict.get("finger_qvel") is not None:
            finger_qvel = np.asarray(snap_dict["finger_qvel"], dtype=np.float64).reshape(-1).tolist()
        if finger_qpos is not None:
            obs["finger_qpos"] = finger_qpos
        if finger_qvel is not None:
            obs["finger_qvel"] = finger_qvel
        if "gripper_target_width_m" not in obs and getattr(env, "has_gripper", False):
            gtw = snap_dict.get("gripper_target_width_m", getattr(env, "_gripper_target_width_m", None))
            if gtw is not None:
                obs["gripper_target_width_m"] = float(gtw)
        raw_jlim = getattr(
            env,
            "_joint_limits_rad",
            getattr(env, "joint_limits_rad", getattr(env, "joint_limits", None)),
        )
        if raw_jlim is None:
            model = getattr(env, "model", None)
            jids = getattr(env, "joint_ids", qpos_idx)
            if model is not None and hasattr(model, "jnt_range") and jids is not None:
                try:
                    raw_jlim = model.jnt_range[jids]
                except Exception:
                    raw_jlim = None
        if raw_jlim is not None:
            obs["joint_limits_rad"] = np.asarray(raw_jlim, dtype=np.float64).tolist()
        q_home_raw = getattr(env, "q_home", None)
        if q_home_raw is not None:
            obs["q_home_rad"] = np.asarray(q_home_raw, dtype=np.float64).reshape(-1).tolist()
    else:
        arms = obs.get("arms")
        if isinstance(arms, dict):
            arms_copy: dict[str, Any] = {}
            q_parts: list[list[float]] = []
            jac_fn = getattr(env, "ee_jacobian", None)
            b2w_fn = getattr(env, "base_to_world", None)
            arms_meta = getattr(env, "_arms_meta", None)
            snap_arms = getattr(env, "_snap", None)
            snap_arms = snap_arms.get("arms") if isinstance(snap_arms, dict) and isinstance(snap_arms.get("arms"), dict) else {}
            last_ik = getattr(env, "_last_ik_status", None)
            arm_force_world = obs.get("arm_force_world_n") if isinstance(obs.get("arm_force_world_n"), dict) else {}
            for side, arm_val in arms.items():
                arm_dict = dict(arm_val) if isinstance(arm_val, dict) else arm_val
                if isinstance(arm_dict, dict):
                    if callable(jac_fn):
                        try:
                            arm_dict["ee_jacobian"] = np.asarray(jac_fn(side), dtype=np.float64).tolist()
                        except Exception:
                            pass
                    snap_side = snap_arms.get(side) if isinstance(snap_arms, dict) else None
                    if "q_cmd" not in arm_dict and isinstance(snap_side, dict) and snap_side.get("q_cmd") is not None:
                        arm_dict["q_cmd"] = [float(v) for v in snap_side["q_cmd"]]
                    if isinstance(last_ik, dict) and isinstance(last_ik.get(side), dict):
                        arm_dict["last_ik"] = dict(last_ik[side])
                    if "force_world_n" not in arm_dict and side in arm_force_world:
                        arm_dict["force_world_n"] = [float(v) for v in arm_force_world[side]]
                    side_meta = arms_meta.get(side) if isinstance(arms_meta, dict) else None
                    if "base_to_world" not in arm_dict:
                        if callable(b2w_fn):
                            try:
                                arm_dict["base_to_world"] = np.asarray(b2w_fn(side), dtype=np.float64).reshape(4, 4).tolist()
                            except Exception:
                                pass
                        if "base_to_world" not in arm_dict and isinstance(side_meta, dict) and side_meta.get("base_to_world") is not None:
                            arm_dict["base_to_world"] = np.asarray(side_meta["base_to_world"], dtype=np.float64).reshape(4, 4).tolist()
                    if "joint_limits_rad" not in arm_dict and isinstance(side_meta, dict) and side_meta.get("joint_limits_rad") is not None:
                        arm_dict["joint_limits_rad"] = np.asarray(side_meta["joint_limits_rad"], dtype=np.float64).tolist()
                    if "q" in arm_dict and side in ("left", "right"):
                        q_parts.append([float(v) for v in arm_dict["q"]])
                arms_copy[side] = arm_dict
            obs["arms"] = arms_copy
            if "q" not in obs and len(q_parts) == 2:
                obs["q"] = q_parts[0] + q_parts[1]
    return obs


def solve_nullspace_ik(
    model: Any,
    ee_site_id: int,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    q_init: np.ndarray,
    *,
    q_null: np.ndarray | None = None,
    k_null: float = 0.0,
    null_weights: np.ndarray | None = None,
    iters: int = 80,
) -> np.ndarray:
    """Damped-least-squares IK with optional weighted null-space posture projection."""
    return _solve_ik_with_status(
        model, ee_site_id, target_pos, target_R, q_init,
        q_null=q_null, k_null=k_null, null_weights=null_weights, iters=iters,
    )[0]


def _solve_ik_with_status(
    model, ee_site_id, target_pos, target_R, q_init, *, q_null, k_null, null_weights, iters,
    rotation_error=orientation_error_world,
) -> tuple[np.ndarray, dict[str, Any]]:
    import mujoco

    q = np.asarray(q_init, dtype=np.float64).copy()
    n_arm = q.size
    d_tmp = mujoco.MjData(model)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    j_low, j_high = _math.safe_ik_joint_bounds(model, n_arm, margin=0.05, q_init=q)
    eff_q_null = q_null
    if q_null is not None:
        periodic = _math.unlimited_hinge_mask(model, n_arm)
        if bool(np.any(periodic)):
            q_null_1d = np.asarray(q_null, dtype=np.float64).reshape(-1)
            if q_null_1d.size == q.size:
                eff_q_null = _math.lift_periodic_nearest(q_null_1d, q, periodic)

    best_error = float("inf")
    for step in range(iters + 1):
        d_tmp.qpos[:n_arm] = q
        mujoco.mj_forward(model, d_tmp)
        p = d_tmp.site_xpos[ee_site_id]
        R = d_tmp.site_xmat[ee_site_id].reshape(3, 3)
        ep = target_pos - p
        er = rotation_error(R, target_R)
        pos_err, ori_err = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        # Rank candidates by the largest residual relative to its convergence tolerance.
        error = max(pos_err / 5e-4, ori_err / 3e-3)
        converged = error < 1.0
        if error < best_error:
            best_error, best = error, (q, pos_err, ori_err, converged)
        if step == iters or (converged and k_null == 0.0):
            break
        mujoco.mj_jacSite(model, d_tmp, jacp, jacr, ee_site_id)
        J = np.vstack([jacp[:, :n_arm], jacr[:, :n_arm]])
        q = _math.nullspace_ik_step(
            q, p, R, target_pos, target_R, J, q_null=eff_q_null, k_null=k_null,
            null_weights=null_weights, j_low=j_low, j_high=j_high, orientation_error=er,
        )
    if not converged:
        q, pos_err, ori_err, converged = best
    return q, {"converged": converged, "pos_err_m": round(pos_err, 6), "ori_err_rad": round(ori_err, 6)}


@dataclass
class ControllerParams:
    mode: str = "osc"
    # OSC task-space gains
    kp_pos: tuple[float, float, float] = (360.0, 360.0, 360.0)
    kp_ori: tuple[float, float, float] = (140.0, 140.0, 140.0)
    damping_ratio: float = 1.0
    # Joint-space PD gains (for ik_pd / joint_pd)
    kp_joint: tuple[float, ...] = (180.0, 180.0, 160.0, 160.0, 100.0, 80.0, 60.0)
    kd_joint: tuple[float, ...] = (24.0, 24.0, 22.0, 22.0, 14.0, 12.0, 8.0)
    # Null-space posture control (for osc / ik_pd)
    q_null: tuple[float, ...] | None = None
    k_null: float = 14.0
    kd_null: float = 4.0
    null_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # Hybrid contact force control along world Z (pressing down = negative world Z force applied by robot)
    force_target_z_n: float | None = None  # desired normal contact force magnitude > 0 (N)
    k_force_z: float = 0.8  # proportional force feedback gain
    compliance_z: bool = False  # if True, replace stiff Z position servo with compliant force loop
    # Custom torque mode
    code: str | None = None
    code_sha256: str | None = None
    gravity_compensation: bool = True

    def summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "kp_pos": list(self.kp_pos),
            "kp_ori": list(self.kp_ori),
            "damping_ratio": self.damping_ratio,
            "kp_joint": list(self.kp_joint),
            "kd_joint": list(self.kd_joint),
            "q_null": None if self.q_null is None else list(self.q_null),
            "k_null": self.k_null,
            "kd_null": self.kd_null,
            "null_weights": list(self.null_weights),
            "force_target_z_n": self.force_target_z_n,
            "k_force_z": self.k_force_z,
            "compliance_z": self.compliance_z,
            "code_sha256": self.code_sha256,
            "gravity_compensation": self.gravity_compensation,
        }
        return out


def build_public_control_spec(
    *,
    supports_direct_torque: bool,
    has_ft_sensor: bool,
    control_dt_s: float,
    force_guard_n: float | None = None,
    dual_arm: bool = False,
    variant_family: str | None = None,
    variant: str | None = None,
    q_home: Sequence[float] | np.ndarray | None = None,
    control_substeps: int | None = None,
) -> dict[str, Any]:
    """Host-only builder for SSOT runtime control defaults, force-filter, execution-dynamics, and safety-guard spec.

    Episode workspaces receive the materialized result in ``robot/robot_spec.json``; this helper is not
    intended to be called directly from the staged ``robot_sdk`` desk.
    """
    from . import _backend_motion as _bm
    from . import _robotwin_control as _rtc

    spec: dict[str, Any] = {}
    if supports_direct_torque:
        spec["controller_defaults"] = ControllerParams(
            q_null=tuple(round(float(v), 5) for v in q_home) if q_home is not None else None,
        ).summary_dict()
        spec["osc_builtin_limits"] = {
            k: v for k, v in osc_builtin_limits().items()
            if k != "f_pos_max_n" and not k.endswith("_clip_n")
        }
    else:
        spec["controller_defaults"] = {"mode": "default", "supports_direct_torque": False}

    is_robotwin = variant_family == "aloha_agilex_robotwin_v1"
    is_robocasa = bool(variant and str(variant).startswith("robocasa:"))
    if has_ft_sensor:
        spec["force_sensor"] = {
            "has_ft_sensor": True, "filter": "causal_1st_order_ema_over_substep_mean",
            "ema_alpha": MUJOCO_FT_EMA_ALPHA, "frame": "world",
        }
    elif is_robotwin:
        spec["force_sensor"] = {
            "has_ft_sensor": False, "filter": "substep_averaged_contact_vector_asymmetric_ema",
            "ema_alpha_rising": _rtc.ALPHA_FT_EMA, "ema_alpha_release": _rtc.ALPHA_FT_RELEASE_EMA, "frame": "world",
        }
    else:
        spec["force_sensor"] = {"has_ft_sensor": False}

    exec_dyn: dict[str, Any] = {
        "control_dt_s": round(float(control_dt_s), 6),
        "waypoint_ramp_fraction": _bm.WAYPOINT_RAMP_FRACTION,
        "joint_target_ramp_fraction": _bm.JOINT_TARGET_RAMP_FRACTION,
        "probe_speed_cap_mps": _bm.PROBE_MAX_VEL_MPS,
        "probe_speed_cap_trigger": f"stop_conditions.max_force_n <= {_bm.PROBE_FORCE_GUARD_FRACTION:g} * runner_force_guard_n",
        "min_force_contact_arm_rule": (
            f"force_norm_n >= max({_bm.MIN_FORCE_CONTACT_BASE_N:g}, min_force_n + {_bm.MIN_FORCE_CONTACT_MARGIN_N:g}) for 2 steps"
        ),
    }
    if supports_direct_torque:
        exec_dyn["control_substeps"] = int(control_substeps) if control_substeps is not None else MUJOCO_CONTROL_SUBSTEPS
    if is_robocasa:
        exec_dyn.update(
            base_hold_kp=ROBOCASA_BASE_HOLD_KP,
            torso_hold_kp=ROBOCASA_TORSO_HOLD_KP,
            torso_hold_kd=ROBOCASA_TORSO_HOLD_KD,
            base_torso_hold_policy="robot_sdk/control_math.py:robocasa_base_torso_hold_ctrl",
        )
    if is_robotwin:
        exec_dyn.update(
            physics_substeps=_rtc.PHYSICS_SUBSTEPS,
            max_arm_joint_slew_rad_s=_rtc.MAX_ARM_JOINT_SLEW_RAD_S,
            max_arm_joint_vel_clamp_rad_s=_rtc.MAX_ARM_JOINT_VEL_RAD_S,
            gripper_slew_step_per_tick=_rtc.GRIPPER_SLEW_STEP,
            ik_pos_tol_m=_rtc.IK_POS_TOL_M,
            ik_ori_tol_rad=_rtc.IK_ORI_TOL_RAD,
            ik_max_iterations=_rtc.IK_MAX_ITERATIONS,
            ik_converged_pos_tol_m=_rtc.IK_CONVERGED_POS_TOL_M,
            ik_converged_ori_tol_rad=_rtc.IK_CONVERGED_ORI_TOL_RAD,
            ik_early_accept_max_dq_rad=_rtc.IK_EARLY_ACCEPT_MAX_DQ_RAD,
            max_step_dq_rad=_rtc.MAX_STEP_DQ_RAD,
            max_continuous_ik_dq_rad=_rtc.MAX_CONTINUOUS_IK_DQ_RAD,
            continuous_ik_min_dq_envelope_rad=_rtc.CONTINUOUS_IK_MIN_DQ_ENVELOPE_RAD,
            continuous_ik_dls_damping=_rtc.CONTINUOUS_IK_DLS_DAMPING,
            continuous_ik_dls_max_dq_rad=_rtc.CONTINUOUS_IK_DLS_MAX_DQ_RAD,
            elbow_clearance_m=_rtc.ALOHA_ELBOW_CLEARANCE_M,
            ik_failure_hold_policy="robot_sdk/_robotwin_control.py:apply_dual_arm_ik_policy",
            custom_policy_entry="robot_sdk/_robotwin_control.py:compute_robotwin_action",
        )
    spec["execution_dynamics"] = exec_dyn
    spec["safety_guards"] = {
        "runner_force_guard_n": None if force_guard_n is None else float(force_guard_n),
        "force_guard_retreat_grace_fraction": _bm.FORCE_GUARD_RETREAT_GRACE_FRACTION,
        "force_guard_retreat_grace_steps": _bm.FORCE_GUARD_RETREAT_GRACE_STEPS,
        "max_force_retreat_grace_steps": _bm.MAX_FORCE_RETREAT_GRACE_STEPS,
        "direct_torque_brake_steps": _bm.DIRECT_TORQUE_BRAKE_STEPS if supports_direct_torque else 0,
        "gripper_force_guard_spike_multiplier": _bm.GRIPPER_FORCE_GUARD_SPIKE_MULT,
        "gripper_force_guard_streak_steps": _bm.GRIPPER_FORCE_GUARD_STREAK,
        "ik_failure_guard_mode": "diagnostic_non_aborting",
        "ik_failure_guard_streak_steps": _bm.IK_FAILURE_GUARD_STREAK,
        **({"dual_arm_per_arm_guard": True} if dual_arm else {}),
    }
    return spec


class ActiveController:
    """Executes the active controller specification at control rate on Track A environments."""

    def __init__(
        self,
        params: ControllerParams,
        *,
        q_default: np.ndarray,
        robot_mjcf: str | None = None,
        robot_spec: str | None = None,
        robot_urdf: str | None = None,
        validate_obs: dict[str, Any] | None = None,
        uid: int | None = None,
        action_space: str = "torque",
        dof: int | None = None,
        dual_arm: bool = False,
        side_dof: int | None = None,
        workspace_dir: Path | str | None = None,
        extra_pythonpath: Sequence[Path | str] = (),
    ) -> None:
        if params.mode not in CONTROLLER_MODES:
            raise ValueError(f"Unknown controller mode {params.mode!r}")
        self.params = params
        self.q_default = np.asarray(q_default, dtype=np.float64).copy()
        self.uid = uid
        self.action_space = str(action_space)
        self.dof = int(dof) if dof is not None else int(self.q_default.size)
        self.dual_arm = bool(dual_arm)
        self.side_dof = int(side_dof) if side_dof is not None else (self.dof // 2 if self.dual_arm else None)
        self._custom_worker: SandboxedTorquePolicy | None = None
        self._ik_cache_target: tuple[tuple[float, ...], tuple[float, ...]] | None = None
        self._ik_cache_q: np.ndarray | None = None
        self._last_ik_status: dict[str, Any] | None = None
        self._force_int_z: float = 0.0
        self._held_R: np.ndarray | None = None

        if params.mode in CUSTOM_CONTROLLER_MODES:
            _, _CustomControllerError, _SandboxedTorquePolicy = _sandbox_types()
            if not params.code:
                raise _CustomControllerError(f"{params.mode} mode requires non-empty Python code", kind="model")

            def _spawn_worker() -> SandboxedTorquePolicy:
                return _SandboxedTorquePolicy(
                    params.code,  # type: ignore[arg-type]
                    robot_mjcf=robot_mjcf,
                    robot_spec=robot_spec,
                    robot_urdf=robot_urdf,
                    uid=uid,
                    action_space=self.action_space,
                    dof=self.dof,
                    dual_arm=self.dual_arm,
                    side_dof=self.side_dof,
                    workspace_dir=workspace_dir,
                    extra_pythonpath=extra_pythonpath,
                )

            if validate_obs is not None:
                dry_goal: dict[str, Any] = {
                    "dry_run": True,
                    "segment_step": 0,
                    "segment_steps_total": 1,
                    "segment_time_s": 0.0,
                    "q_target": validate_obs.get("q", self.q_default.tolist()),
                }
                if "ee_pos_m" in validate_obs:
                    dry_goal["pos"] = validate_obs["ee_pos_m"]
                if "ee_quat_wxyz" in validate_obs:
                    dry_goal["quat_wxyz"] = validate_obs["ee_quat_wxyz"]
                val_worker = _spawn_worker()
                try:
                    val_worker.evaluate_action(validate_obs, dry_goal)
                finally:
                    val_worker.close()
            # Spawn a completely fresh OS process for live stepping so zero process-level state
            # (globals, helper modules, np.seterr, RNG) leaks from dry_run validation.
            self._custom_worker = _spawn_worker()

    @property
    def is_custom(self) -> bool:
        return self.params.mode in CUSTOM_CONTROLLER_MODES and self._custom_worker is not None

    def reset_segment_state(self) -> None:
        self._ik_cache_target = None
        self._ik_cache_q = None
        self._last_ik_status = None
        self._force_int_z = 0.0
        self._held_R = None

    def close(self) -> None:
        if self._custom_worker is not None:
            self._custom_worker.close()
            self._custom_worker = None

    def compute_torque(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> np.ndarray:
        mode = self.params.mode
        if mode == "osc":
            return self._compute_osc(env, goal)
        if mode == "ik_pd":
            return self._compute_ik_pd(env, goal)
        if mode == "joint_pd":
            return self._compute_joint_pd(env, goal)
        if mode in CUSTOM_CONTROLLER_MODES:
            return self._compute_custom(env, goal)
        raise ValueError(f"Unsupported mode {mode!r}")

    def compute_custom_action(
        self,
        env: Any,
        goal: dict[str, Any],
        *,
        supports_direct_torque: bool = True,
        control_dt_s: float = 0.01,
    ) -> CustomAction:
        assert self._custom_worker is not None
        obs = build_custom_policy_obs(
            env,
            supports_direct_torque=supports_direct_torque,
            control_dt_s=control_dt_s,
        )
        action = self._custom_worker.evaluate_action(obs, goal)
        if (
            supports_direct_torque
            and not action.stop
            and action.torque is not None
            and self.params.gravity_compensation
        ):
            action = replace(action, torque=action.torque + env.gravity_coriolis())
        return action

    def _resolve_ee_target(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        ee_pos, R_cur, _ = env.ee_pose()
        target_pos = np.asarray(goal.get("pos", ee_pos), dtype=np.float64).reshape(3)
        if "quat_wxyz" in goal and goal["quat_wxyz"] is not None:
            target_R = quat_wxyz_to_rot(np.asarray(goal["quat_wxyz"], dtype=np.float64))
        elif "euler_xyz" in goal and goal["euler_xyz"] is not None:
            target_R = Rotation.from_euler("xyz", goal["euler_xyz"]).as_matrix()
        else:
            # Omitting orientation holds the current EE orientation (latched once per segment)
            # instead of forcing [0,1,0,0] and risking 90/180-deg wrist snaps.
            if self._held_R is None:
                self._held_R = R_cur.copy()
            target_R = self._held_R
        return target_pos, target_R

    def _compute_osc(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> np.ndarray:
        p = self.params
        q = env.data.qpos[env.joint_qpos_idx]
        dq = env.data.qvel[env.joint_qvel_idx]
        ee_pos, R_cur, _ = env.ee_pose()
        target_pos, target_R = self._resolve_ee_target(env, goal)

        f_meas_z = 0.0
        if (p.force_target_z_n is not None or p.compliance_z) and hasattr(env, "measured_wrench_world"):
            f_w, _ = env.measured_wrench_world()
            f_meas_z = float(f_w[2])

        raw_limits = getattr(env, "torque_limits_nm", getattr(env, "torque_limits", PANDA_TORQUE_LIMITS))
        tau_cmd, self._force_int_z = osc_torque(
            q,
            dq,
            ee_pos,
            R_cur,
            target_pos,
            target_R,
            env.ee_jacobian(),
            env.mass_matrix(),
            env.gravity_coriolis(),
            kp_pos=p.kp_pos,
            kp_ori=p.kp_ori,
            damping_ratio=p.damping_ratio,
            q_null=self.q_default if p.q_null is None else p.q_null,
            k_null=p.k_null,
            kd_null=p.kd_null,
            null_weights=p.null_weights,
            force_target_z_n=p.force_target_z_n,
            k_force_z=p.k_force_z,
            compliance_z=p.compliance_z,
            f_meas_z=f_meas_z,
            force_int_z=self._force_int_z,
            probe_max_vel_mps=goal.get("_probe_max_vel_mps"),
            torque_limits=raw_limits,
            f_pos_max=None, f_xy_clip=None, f_z_clip=None, f_z_contact_clip=None,
        )
        return tau_cmd

    def _compute_ik_pd(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> np.ndarray:
        p = self.params
        q = env.data.qpos[env.joint_qpos_idx]
        dq = env.data.qvel[env.joint_qvel_idx]
        if "hold_q" in goal and p.force_target_z_n is None:
            q_hold = np.asarray(goal["hold_q"], dtype=np.float64).reshape(-1)[: q.size]
            return joint_pd_torque(
                q, dq, q_hold, kp_joint=p.kp_joint, kd_joint=p.kd_joint, qfrc_bias=env.gravity_coriolis()
            )
        target_pos, target_R = self._resolve_ee_target(env, goal)

        # Optional Z force compliance shifts target_pos[2] slightly based on measured reaction force.
        adj_pos = target_pos.copy()
        if p.force_target_z_n is not None:
            f_w, _ = env.measured_wrench_world()
            f_err = float(p.force_target_z_n) - float(f_w[2])
            self._force_int_z = float(np.clip(self._force_int_z + f_err * 0.0005, -0.025, 0.025))
            adj_pos[2] -= float(np.clip(0.0008 * p.k_force_z * f_err + self._force_int_z, -0.03, 0.03))
        if "_probe_max_vel_mps" in goal and goal["_probe_max_vel_mps"] is not None:
            max_lookahead_m = max(0.0, float(goal["_probe_max_vel_mps"]) * 0.12)
            ee_pos, _, _ = env.ee_pose()
            delta = adj_pos - ee_pos
            dist = float(np.linalg.norm(delta))
            if dist > max_lookahead_m and dist > 1e-12:
                adj_pos = ee_pos + delta * (max_lookahead_m / dist)

        cache_key = (tuple(np.round(adj_pos, 4)), tuple(np.round(target_R.reshape(-1), 4)))
        if self._ik_cache_target != cache_key or self._ik_cache_q is None:
            q_null = self.q_default if p.q_null is None else np.asarray(p.q_null, dtype=np.float64)
            w = np.asarray(p.null_weights, dtype=np.float64)
            k_null_eff = float(min(p.k_null * 0.04, 1.5))
            if callable(getattr(env, "solve_ik", None)):
                self._ik_cache_q = env.solve_ik(
                    adj_pos,
                    target_R,
                    q,
                    q_null=q_null,
                    k_null=k_null_eff,
                    null_weights=w,
                    iters=45,
                )
                env_ik_st = getattr(env, "_last_ik_status", None)
                self._last_ik_status = dict(env_ik_st) if isinstance(env_ik_st, dict) else None
            else:
                self._ik_cache_q, self._last_ik_status = _solve_ik_with_status(
                    env.model,
                    env.ee_site_id,
                    adj_pos,
                    target_R,
                    q,
                    q_null=q_null,
                    k_null=k_null_eff,
                    null_weights=w,
                    iters=45,
                )
            raw_limits = getattr(env, "torque_limits_nm", getattr(env, "torque_limits", PANDA_TORQUE_LIMITS))
            if self._ik_cache_q is not None and _is_panda_torque_limits(raw_limits, len(self._ik_cache_q)):
                self._ik_cache_q = np.asarray(self._ik_cache_q, dtype=np.float64).copy()
                self._ik_cache_q[5] = max(float(self._ik_cache_q[5]), _panda_q6_floor_and_grad(float(self._ik_cache_q[6]))[0])
            self._ik_cache_target = cache_key

        return joint_pd_torque(
            q, dq, self._ik_cache_q, kp_joint=p.kp_joint, kd_joint=p.kd_joint, qfrc_bias=env.gravity_coriolis()
        )

    def _compute_joint_pd(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> np.ndarray:
        p = self.params
        q = env.data.qpos[env.joint_qpos_idx]
        dq = env.data.qvel[env.joint_qvel_idx]
        q_target = np.asarray(goal.get("q_target", q), dtype=np.float64).reshape(7)
        return joint_pd_torque(
            q, dq, q_target, kp_joint=p.kp_joint, kd_joint=p.kd_joint, qfrc_bias=env.gravity_coriolis()
        )

    def _compute_custom(self, env: ObstacleWipeEnv, goal: dict[str, Any]) -> np.ndarray:
        action = self.compute_custom_action(env, goal, supports_direct_torque=True)
        if action.torque is None:
            _, _CustomControllerError, _ = _sandbox_types()
            raise _CustomControllerError("controller did not return torque vector", kind="model")
        return action.torque
