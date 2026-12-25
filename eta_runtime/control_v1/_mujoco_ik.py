"""Shared helpers for the isolated MuJoCo workers."""

from __future__ import annotations

import inspect
import math
import sys
from typing import Any, Iterable, List, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ._mujoco_support import arm_site_jacobian, panda_site_fk
    from .control_math import (
        MUJOCO_CONTROL_SUBSTEPS,
        MUJOCO_FT_EMA_ALPHA,
        lift_periodic_nearest as _lift_periodic_nearest,
        nullspace_ik_step,
        safe_ik_joint_bounds as _safe_ik_joint_bounds,
        unlimited_hinge_mask as _unlimited_hinge_mask,
    )
    from ._subprocess_env import _validate_render_resolution
else:
    from _mujoco_support import arm_site_jacobian, panda_site_fk
    from control_math import (
        MUJOCO_CONTROL_SUBSTEPS,
        MUJOCO_FT_EMA_ALPHA,
        lift_periodic_nearest as _lift_periodic_nearest,
        nullspace_ik_step,
        safe_ik_joint_bounds as _safe_ik_joint_bounds,
        unlimited_hinge_mask as _unlimited_hinge_mask,
    )
    from _subprocess_env import _validate_render_resolution


def _ensure_renderer(self, size: tuple[int, int]) -> mujoco.Renderer:
    if self._renderer is not None and getattr(self, "_renderer_size", (self.image_width, self.image_height)) != size:
        self._renderer.close()
        self._renderer = None
        self._renderer_size = None
    if self._renderer is None:
        w, h = size
        framebuffer = self.model.vis.global_
        if w > framebuffer.offwidth:
            framebuffer.offwidth = w
        if h > framebuffer.offheight:
            framebuffer.offheight = h
        self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._renderer_size = size
    return self._renderer


def _normalize_render_depth(model: mujoco.MjModel | None, depth: np.ndarray) -> None:
    invalid = ~np.isfinite(depth) | (depth <= 0)
    if model is not None:
        far = model.vis.map.zfar * model.stat.extent
        invalid |= depth >= far * (1.0 - 1e-5)
    depth[invalid] = np.nan


def _render_rgbd(
    self, renderer: mujoco.Renderer, camera: str | int,
    rgb_option: mujoco.MjvOption | None = None, depth_option: mujoco.MjvOption | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    renderer.disable_depth_rendering()
    renderer.update_scene(self.data, camera=camera, scene_option=rgb_option)
    rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
    renderer.enable_depth_rendering()
    renderer.update_scene(self.data, camera=camera, scene_option=depth_option)
    depth_m = np.array(renderer.render(), dtype=np.float32, copy=True)
    renderer.disable_depth_rendering()
    _normalize_render_depth(self.model, depth_m)
    return rgb, depth_m


def _render_intrinsic(fovy: float, w: int, h: int) -> list[list[float]]:
    focal = 0.5 * h / math.tan(math.radians(fovy) * 0.5)
    return [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]]


_MUJOCO_DIVERGENCE_WARNINGS: tuple[tuple[str, int], ...] = (
    ("BADQPOS", int(mujoco.mjtWarning.mjWARN_BADQPOS)),
    ("BADQVEL", int(mujoco.mjtWarning.mjWARN_BADQVEL)),
    ("BADQACC", int(mujoco.mjtWarning.mjWARN_BADQACC)),
)


def _ensure_not_diverged(self: Any) -> None:
    """Module-level guard so borrowed render_cameras (e.g. Meta-World) works without inheritance."""
    err = getattr(self, "_physics_diverged_error", None)
    if err:
        raise RuntimeError(err)


def _solve_nullspace_ik(
    self,
    *,
    target_pos: List[float],
    target_R: List[List[float]],
    q_init: List[float],
    q_null: Optional[List[float]] = None,
    k_null: float = 0.0,
    null_weights: Optional[List[float]] = None,
    iters: int = 45,
) -> List[float]:
    """Solve IK using the worker session's lazily initialized model and site."""
    self._ensure_ik_model()
    assert self._ik_model is not None
    m = self._ik_model
    sid = self._ik_ee_site_id
    t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
    t_R = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
    q = np.asarray(q_init, dtype=np.float64).copy()
    n_arm = len(q)
    d_tmp = mujoco.MjData(m)
    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    j_low, j_high = _safe_ik_joint_bounds(m, n_arm, margin=0.05, q_init=q)
    eff_q_null: Any = q_null
    if q_null is not None:
        periodic = _unlimited_hinge_mask(m, n_arm)
        if bool(np.any(periodic)):
            q_null_1d = np.asarray(q_null, dtype=np.float64).reshape(-1)
            if q_null_1d.size == n_arm:
                eff_q_null = _lift_periodic_nearest(q_null_1d, q, periodic)
    for _ in range(int(iters)):
        d_tmp.qpos[:n_arm] = q
        mujoco.mj_forward(m, d_tmp)
        p = d_tmp.site_xpos[sid]
        R = d_tmp.site_xmat[sid].reshape(3, 3)
        ep = t_pos - p
        er = Rotation.from_matrix(t_R @ R.T).as_rotvec()
        last_pos_err = float(np.linalg.norm(ep))
        last_ori_err = float(np.linalg.norm(er))
        if last_pos_err < 5e-4 and last_ori_err < 3e-3 and float(k_null) == 0.0:
            break
        mujoco.mj_jacSite(m, d_tmp, jacp, jacr, sid)
        J = np.vstack([jacp[:, :n_arm], jacr[:, :n_arm]])
        q = nullspace_ik_step(
            q, p, R, t_pos, t_R, J, q_null=eff_q_null, k_null=float(k_null),
            null_weights=null_weights, j_low=j_low, j_high=j_high, orientation_error=er,
        )
    else:
        d_tmp.qpos[:n_arm] = q
        mujoco.mj_forward(m, d_tmp)
        p = d_tmp.site_xpos[sid]
        R = d_tmp.site_xmat[sid].reshape(3, 3)
        last_pos_err = float(np.linalg.norm(t_pos - p))
        last_ori_err = float(np.linalg.norm(Rotation.from_matrix(t_R @ R.T).as_rotvec()))
    converged = bool(last_pos_err < 5e-4 and last_ori_err < 3e-3)
    self._last_ik_status = {
        "converged": converged,
        "pos_err_m": round(last_pos_err, 6),
        "ori_err_rad": round(last_ori_err, 6),
    }
    return q.tolist()


def _read_arm_torque_limits(
    model: mujoco.MjModel, actuator_idx: np.ndarray, default_limits: np.ndarray
) -> np.ndarray:
    """Read actual per-joint arm torque limits from MuJoCo actuator_forcerange/ctrlrange."""
    limits = np.asarray(default_limits, dtype=np.float64).copy()
    for i, aid in enumerate(actuator_idx):
        aid_i = int(aid)
        if aid_i < 0 or aid_i >= model.nu:
            continue
        for enabled, rng in (
            (bool(model.actuator_forcelimited[aid_i]), model.actuator_forcerange[aid_i]),
            (bool(model.actuator_ctrllimited[aid_i]), model.actuator_ctrlrange[aid_i]),
            (True, model.actuator_forcerange[aid_i]),
            (True, model.actuator_ctrlrange[aid_i]),
        ):
            if not enabled:
                continue
            lo, hi = float(rng[0]), float(rng[1])
            mag = min(abs(lo), abs(hi)) if (lo < 0.0 < hi) else max(abs(lo), abs(hi))
            if math.isfinite(mag) and 0.0 < mag < 1000.0:
                limits[i] = mag
                break
    return limits


def _camera_geometry(
    self, camera_name: str, resolution: tuple[int, int] | None, *, include_mount: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    fovy = float(self.model.cam_fovy[cid])
    w, h = resolution or (self.image_width, self.image_height)
    T_mj = np.eye(4, dtype=np.float64)
    T_mj[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3)
    T_mj[:3, 3] = self.data.cam_xpos[cid]
    T_c2w = T_mj @ np.diag([1.0, -1.0, -1.0, 1.0])
    T_b2w = self.base_to_world()
    T_c2b = np.linalg.inv(T_b2w) @ T_c2w
    mount = {}
    if include_mount:
        mount["mounted_on"] = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.cam_bodyid[cid])
        ) or "world"
    extent = float(self.model.stat.extent)
    return T_c2w, {
        "width": w,
        "height": h,
        "fovy_deg": round(fovy, 4),
        "near_m": round(float(self.model.vis.map.znear * extent), 6),
        "far_m": round(float(self.model.vis.map.zfar * extent), 6),
        **mount,
        "intrinsic": _render_intrinsic(fovy, w, h),
        "camera_to_world": np.round(T_c2w, 6).tolist(),
        "camera_to_base": np.round(T_c2b, 6).tolist(),
        "base_to_world": T_b2w.tolist(),
        "optical_convention": "OpenCV: +x right, +y down, +z forward; depth[row, col] in metres",
    }


def _basic_camera_calibration(
    self, camera_name: str, *, resolution: tuple[int, int] | None = None,
) -> dict[str, Any]:
    return _camera_geometry(self, camera_name, resolution)[1]


def _add_wrist_calibration(self, T_c2w: np.ndarray, cal: dict[str, Any], *, annotate: bool = True) -> None:
    T_gs2w = np.eye(4, dtype=np.float64)
    T_gs2w[:3, :3] = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
    T_gs2w[:3, 3] = self.data.site_xpos[self.ee_site_id]
    cal["camera_to_grip_site"] = np.round(np.linalg.inv(T_gs2w) @ T_c2w, 6).tolist()
    if annotate:
        cal["dynamic_pose_note"] = (
            "Wrist-mounted camera moves with the EE; observe(point_queries=...) always uses live "
            "camera pose, or compute live T_world_from_cam = T_world_from_ee @ camera_to_grip_site."
        )


def _wrist_camera_calibration(
    self, camera_name: str, *, resolution: tuple[int, int] | None = None, annotate: bool = True,
) -> dict[str, Any]:
    T_c2w, cal = _camera_geometry(self, camera_name, resolution, include_mount=True)
    if cal["mounted_on"] != "world":
        _add_wrist_calibration(self, T_c2w, cal, annotate=annotate)
    return cal


def _arm_table_contacts(
    model: mujoco.MjModel, data: mujoco.MjData, upper_arm_geom_ids: Iterable[int], table_geom_ids: Iterable[int]
) -> dict[str, Any]:
    """Report upper-arm contacts against the session's selected support geoms."""
    upper_set = set(upper_arm_geom_ids)
    table_set = set(table_geom_ids)
    arm_table_contacts: list[str] = []
    for ci in range(data.ncon):
        con = data.contact[ci]
        if con.dist > 1e-4:
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 in table_set and g2 in upper_set) or (g2 in table_set and g1 in upper_set):
            rgid = g2 if g1 in table_set else g1
            rname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, rgid) or str(rgid)
            arm_table_contacts.append(rname)
    return {
        "min_link_clearance_m": None,
        "closest_link": None,
        "closest_obstacle": None,
        "obstacle_contacts": [],
        "arm_table_contacts": sorted(set(arm_table_contacts)),
        "wiper_table_contact": False,
    }


CONTROL_SUBSTEPS = MUJOCO_CONTROL_SUBSTEPS
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.08


class _MujocoTorqueSession:
    """Simulation operations shared by isolated MuJoCo workers (RoboMME, MolmoSpaces, VLABench)."""

    _checker_benchmark_name: str = "mujoco"

    def _resolve_checker(self) -> None:
        bench = self._checker_benchmark_name
        self._checker_target = None
        _missing = object()
        for attr in ("check_success", "_check_success", "is_success", "success"):
            for obj in (getattr(self, "_base_env", None), getattr(self, "_env", None)):
                if obj is None or inspect.getattr_static(obj, attr, _missing) is _missing:
                    continue
                try:
                    val = getattr(obj, attr)
                except Exception as exc:
                    self._last_checker_error = f"{bench}_checker_resolve_error:{attr}:{type(exc).__name__}: {exc}"
                    print(f"[{bench}_worker] {self._last_checker_error}", file=sys.stderr, flush=True)
                    return
                if callable(val):
                    self._checker_target = (obj, attr, True)
                    return
                if isinstance(val, (bool, np.bool_)):
                    self._checker_target = (obj, attr, False)
                    return
        self._last_checker_error = f"{bench}_missing_task_checker: no valid success predicate found"
        print(f"[{bench}_worker] {self._last_checker_error}", file=sys.stderr, flush=True)

    def _evaluate_task_success(self) -> tuple[bool, str | None]:
        bench = self._checker_benchmark_name
        if getattr(self, "_last_checker_error", None):
            return False, self._last_checker_error
        if not hasattr(self, "_checker_target"):
            self._resolve_checker()
            if getattr(self, "_last_checker_error", None):
                return False, self._last_checker_error
        target = getattr(self, "_checker_target", None)
        if target is None:
            err = f"{bench}_missing_task_checker: no valid success predicate found"
            self._last_checker_error = err
            return False, err
        obj, attr, is_callable = target
        try:
            raw = getattr(obj, attr)() if is_callable else getattr(obj, attr)
        except Exception as exc:
            err = f"{bench}_checker_exception:{attr}:{type(exc).__name__}: {exc}"
            self._last_checker_error = err
            print(f"[{bench}_worker] {err}", file=sys.stderr, flush=True)
            return False, err
        if not isinstance(raw, (bool, np.bool_)):
            err = f"{bench}_malformed_checker_result:{attr}: expected bool, got {type(raw).__name__}"
            self._last_checker_error = err
            print(f"[{bench}_worker] {err}", file=sys.stderr, flush=True)
            return False, err
        return bool(raw), None

    def _apply_gripper_ctrl(self) -> None:
        if self.gripper_actuator_idx.size >= 2:
            half = 0.5 * self._gripper_target_width_m
            self.data.ctrl[self.gripper_actuator_idx[0]] = +half
            self.data.ctrl[self.gripper_actuator_idx[1]] = -half
        elif self.gripper_actuator_idx.size == 1:
            self.data.ctrl[self.gripper_actuator_idx[0]] = self._gripper_target_width_m

    def set_gripper_width(self, width_m: float) -> float:
        w = float(np.clip(width_m, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M))
        self._gripper_target_width_m = w
        self._apply_gripper_ctrl()
        return w

    def gripper_width_m(self) -> float:
        if self.gripper_qpos_idx.size >= 2:
            q_g = self.data.qpos[self.gripper_qpos_idx]
            return float(abs(q_g[0]) + abs(q_g[1]))
        if self.gripper_qpos_idx.size == 1:
            return float(max(0.0, self.data.qpos[self.gripper_qpos_idx[0]]))
        return self._gripper_target_width_m

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.ee_site_id].copy()
        R = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        q_xyzw = Rotation.from_matrix(R).as_quat()
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        return pos, R, q_wxyz

    ee_jacobian = arm_site_jacobian

    def mass_matrix(self) -> np.ndarray:
        M_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        if hasattr(self.data, "qM"):
            mujoco.mj_fullM(self.model, M_full, self.data.qM)
        else:
            mujoco.mj_fullM(self.model, self.data, M_full)
        return M_full[np.ix_(self.joint_qvel_idx, self.joint_qvel_idx)].copy()

    def gravity_coriolis(self) -> np.ndarray:
        return self.data.qfrc_bias[self.joint_qvel_idx].copy()

    def measured_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        if self._force_adr >= 0 and self._torque_adr >= 0:
            f_local = self.data.sensordata[self._force_adr : self._force_adr + 3].copy()
            t_local = self.data.sensordata[self._torque_adr : self._torque_adr + 3].copy()
            R_ft = self.data.site_xmat[self.ft_site_id].reshape(3, 3)
            return -(R_ft @ f_local), -(R_ft @ t_local)
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    def _task_success(self) -> bool:
        ok, _ = self._evaluate_task_success()
        return ok

    def dynamics_snapshot(self) -> dict[str, Any]:
        ee_pos, ee_R, ee_quat = self.ee_pose()
        f_w, t_w = (
            (self._filtered_force.copy(), self._filtered_torque.copy())
            if self.control_step > 0
            else self.measured_wrench_world()
        )
        ok, checker_err = self._evaluate_task_success()
        return {
            "control_step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": self.data.qpos[self.joint_qpos_idx].copy(),
            "dq": self.data.qvel[self.joint_qvel_idx].copy(),
            "ee_pos": ee_pos,
            "ee_R": ee_R,
            "ee_quat_wxyz": ee_quat,
            "J": self.ee_jacobian(),
            "M": self.mass_matrix(),
            "bias": self.gravity_coriolis(),
            "wrench_f": f_w,
            "wrench_t": t_w,
            "gripper_width_m": self.gripper_width_m(),
            "gripper_target_width_m": self._gripper_target_width_m,
            **(
                {"finger_qpos": self.data.qpos[self.gripper_qpos_idx].copy()}
                if hasattr(self, "gripper_qpos_idx") and len(self.gripper_qpos_idx) > 0
                else {}
            ),
            **(
                {"finger_qvel": self.data.qvel[self.gripper_qvel_idx].copy()}
                if hasattr(self, "gripper_qvel_idx") and len(self.gripper_qvel_idx) > 0
                else {}
            ),
            "actuator_force": self.data.actuator_force[self.actuator_idx].copy(),
            "task_success": ok,
            "checker_error": checker_err,
        }

    def _ensure_not_diverged(self) -> None:
        _ensure_not_diverged(self)

    def _step_mujoco_checked(self) -> None:
        """Advance MuJoCo one substep and fail closed on BADQPOS/BADQVEL/BADQACC or non-advancing clock."""
        prev_time = float(self.data.time)
        mujoco.mj_step(self.model, self.data)
        cur_time = float(self.data.time)
        reasons: list[str] = []
        if not math.isfinite(cur_time) or cur_time <= prev_time:
            reasons.append(f"time_rollback({prev_time:.4f}->{cur_time:.4f})")
        for wname, wid in _MUJOCO_DIVERGENCE_WARNINGS:
            if int(self.data.warning[wid].number) > 0:
                last_dof = int(self.data.warning[wid].lastinfo)
                reasons.append(f"{wname}(dof={last_dof})")
        if reasons:
            msg = (
                f"mujoco_physics_diverged: {','.join(reasons)} "
                f"(step={getattr(self, 'control_step', -1)}, prev_time_s={prev_time:.4f}, cur_time_s={cur_time:.4f})"
            )
            self._physics_diverged_error = msg
            if not getattr(self, "_last_checker_error", None):
                self._last_checker_error = msg
            print(f"[{self._checker_benchmark_name}_worker] {msg}", file=sys.stderr, flush=True)
            raise RuntimeError(msg)

    def step_torque(self, cmd_torque: np.ndarray) -> dict[str, Any]:
        self._ensure_not_diverged()
        cmd = np.asarray(cmd_torque, dtype=np.float64).reshape(7)
        clipped = np.clip(cmd, -self.torque_limits, self.torque_limits)
        sat_ratio = float(np.max(np.abs(clipped) / self.torque_limits))

        wrench_f_sum = np.zeros(3)
        wrench_t_sum = np.zeros(3)
        for _ in range(CONTROL_SUBSTEPS):
            self.data.ctrl[self.actuator_idx] = clipped
            self._apply_gripper_ctrl()
            self._step_mujoco_checked()
            f_w, t_w = self.measured_wrench_world()
            wrench_f_sum += f_w
            wrench_t_sum += t_w

        alpha_ft = MUJOCO_FT_EMA_ALPHA
        self._filtered_force = (1.0 - alpha_ft) * self._filtered_force + alpha_ft * (wrench_f_sum / CONTROL_SUBSTEPS)
        self._filtered_torque = (1.0 - alpha_ft) * self._filtered_torque + alpha_ft * (wrench_t_sum / CONTROL_SUBSTEPS)
        wrench_f = self._filtered_force.copy()
        wrench_t = self._filtered_torque.copy()

        self.control_step += 1
        self.sim_time_s = float(self.data.time) - self._t0
        contacts = self._compute_contacts()
        snap = self.dynamics_snapshot()
        return {
            "step_out": {
                "step": self.control_step,
                "sim_time_s": self.sim_time_s,
                "q": snap["q"],
                "dq": snap["dq"],
                "ee_pos": snap["ee_pos"],
                "ee_quat_wxyz": snap["ee_quat_wxyz"],
                "ee_vel": snap["J"] @ snap["dq"],
                "cmd_torque": cmd,
                "applied_torque": clipped,
                "qfrc_actuator": self.data.qfrc_actuator[self.joint_qvel_idx].copy(),
                "actuator_force": snap["actuator_force"],
                "wrench_world": np.concatenate([wrench_f, wrench_t]),
                "force_norm_n": float(np.linalg.norm(wrench_f)),
                "torque_sat_ratio": sat_ratio,
                "contacts": contacts,
                "newly_wiped": 0,
                "wiped_count": 0,
                "total_markers": 0,
                "gripper_width_m": snap["gripper_width_m"],
                "task_success": snap["task_success"],
            },
            "snap": snap,
        }

    def base_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.data.xmat[self.base_body_id].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.base_body_id]
        return T

    def camera_calibration(self, camera_name: str, *, resolution: tuple[int, int] | None = None) -> dict[str, Any]:
        return _wrist_camera_calibration(self, camera_name, resolution=resolution, annotate=False)

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, dict[str, Any]]]:
        _ensure_not_diverged(self)
        resolution = _validate_render_resolution(resolution)
        names = self.camera_names if camera_names is None else camera_names
        cal_kwargs = {"resolution": resolution} if resolution is not None else {}
        if not self.render_offscreen:
            return {}, {c: self.camera_calibration(c, **cal_kwargs) for c in names}
        renderer = _ensure_renderer(self, resolution or (self.image_width, self.image_height))
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cals: dict[str, dict[str, Any]] = {}
        for name in names:
            out[name] = _render_rgbd(self, renderer, name)
            cals[name] = self.camera_calibration(name, **cal_kwargs)
        return out, cals

    def _ensure_ik_model(self) -> None:
        if self._ik_model is None:
            m = mujoco.MjModel.from_xml_string(self._robot_only_xml)
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.ee_site_name)
            if sid < 0:
                for cand in ("gripper0_grip_site", "gripper0_right_grip_site", "grip_site", "ee_site"):
                    cand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, cand)
                    if cand_id >= 0:
                        sid = cand_id
                        break
            self._ik_model = m
            self._ik_ee_site_id = int(sid)

    solve_ik = _solve_nullspace_ik

    compute_fk = panda_site_fk

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._renderer_size = None
        try:
            self._env.close()
        except Exception:
            pass
