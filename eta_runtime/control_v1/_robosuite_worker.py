"""Isolate Robosuite Panda and ObstacleWipe physics from the parent control_v1 process.

RPC uses uint32 big-endian length-prefixed pickle frames. Reserve fd 1 for replies
before loading sibling or scientific modules, so import warnings go to stderr.
"""

from __future__ import annotations

import math
import os
import random
import sys
import traceback
import xml.etree.ElementTree as ET
from typing import Any, Callable

if __name__ == "__main__":
    # Reserve binary stdout for the worker protocol before importing dependencies.
    _PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    if __package__:
        from ._owner_pid_watchdog import install_owner_pid_watchdog
    else:
        from _owner_pid_watchdog import install_owner_pid_watchdog

    install_owner_pid_watchdog()

if __package__:
    from .control_math import MUJOCO_CONTROL_SUBSTEPS, MUJOCO_FT_EMA_ALPHA
    from ._mujoco_support import arm_site_jacobian, panda_site_fk
    from ._mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _basic_camera_calibration, _ensure_renderer, _render_rgbd, _validate_render_resolution, _wrist_camera_calibration,
    )
    from ._worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from ._robosuite_wipe_scene import _ObstacleWipe, _WorkerSceneConfig
else:
    from control_math import MUJOCO_CONTROL_SUBSTEPS, MUJOCO_FT_EMA_ALPHA
    from _mujoco_support import arm_site_jacobian, panda_site_fk
    from _mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _basic_camera_calibration, _ensure_renderer, _render_rgbd, _validate_render_resolution, _wrist_camera_calibration,
    )
    from _worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from _robosuite_wipe_scene import _ObstacleWipe, _WorkerSceneConfig

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import robosuite as suite
from robosuite.controllers.parts.controller_factory import load_part_controller_config

PHYSICS_DT = 0.002
CONTROL_SUBSTEPS = MUJOCO_CONTROL_SUBSTEPS
CONTROL_DT = PHYSICS_DT * CONTROL_SUBSTEPS  # 0.01 s (100 Hz)
PANDA_TORQUE_LIMITS = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.08


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


class _BaseRobosuiteSession:
    """Shared IK/FK/camera/rendering helpers for robosuite worker sessions."""

    def base_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.data.xmat[self.base_body_id].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.base_body_id]
        return T

    def _ensure_ik_model(self) -> None:
        if self._ik_model is None:
            m = mujoco.MjModel.from_xml_string(self._robot_only_xml)
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
            if sid < 0:
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
            self._ik_model = m
            self._ik_ee_site_id = int(sid)

    solve_ik = _solve_nullspace_ik

    compute_fk = panda_site_fk

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        resolution = _validate_render_resolution(resolution)
        names = self.camera_names if camera_names is None else camera_names
        if not self.render_offscreen:
            return {}, {}
        renderer = _ensure_renderer(self, resolution or (self.image_width, self.image_height))
        vopt_rgb = mujoco.MjvOption()
        vopt_rgb.geomgroup[0] = 0
        vopt_depth = mujoco.MjvOption()
        vopt_depth.geomgroup[0] = 0
        vopt_depth.sitegroup[:] = 0
        out: dict[str, dict[str, Any]] = {}
        cals: dict[str, dict[str, Any]] = {}
        for name in names:
            rgb, depth_m = _render_rgbd(self, renderer, name, vopt_rgb, vopt_depth)
            out[name] = {
                "rgb_shape": list(rgb.shape),
                "rgb_bytes": rgb.tobytes(),
                "depth_shape": list(depth_m.shape),
                "depth_bytes": depth_m.tobytes(),
            }
            cals[name] = self.camera_calibration(name, resolution=resolution)
        return out, cals

    def _init_ft_sensors(
        self,
        force_sensor_name: str = "gripper0_right_force_ee",
        torque_sensor_name: str = "gripper0_right_torque_ee",
    ) -> None:
        self._force_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor_name
        )
        self._torque_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor_name
        )
        self._force_adr = (
            int(self.model.sensor_adr[self._force_sensor_id]) if self._force_sensor_id >= 0 else -1
        )
        self._torque_adr = (
            int(self.model.sensor_adr[self._torque_sensor_id]) if self._torque_sensor_id >= 0 else -1
        )
        self._ee_force_bias_world = np.zeros(3, dtype=np.float64)

    def _calibrate_ft_tare(self) -> None:
        """Record world-frame static gravity-only FT force bias (contacts disabled)."""
        try:
            from _mujoco_support import calibrate_ft_tare_world
        except ImportError:
            from eta_runtime.control_v1._mujoco_support import calibrate_ft_tare_world
        self._ee_force_bias_world, _ = calibrate_ft_tare_world(
            self.model, self.data, force_adr=self._force_adr, torque_adr=self._torque_adr,
            ft_site_id=self.ft_site_id, joint_qvel_idx=self.joint_qvel_idx,
            actuator_idx=getattr(self, "actuator_idx", None),
        )

    def measured_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        if self._force_adr < 0 or self._torque_adr < 0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        f_local = self.data.sensordata[self._force_adr : self._force_adr + 3].copy()
        t_local = self.data.sensordata[self._torque_adr : self._torque_adr + 3].copy()
        R_ft = self.data.site_xmat[self.ft_site_id].reshape(3, 3)
        body_id = self.model.site_bodyid[self.ft_site_id]
        lever_arm = self.data.subtree_com[body_id] - self.data.site_xpos[self.ft_site_id]
        gravity_force = self.model.body_subtreemass[body_id] * self.model.opt.gravity
        # Negating the sensor reading yields the child-on-parent wrench, which includes gravity.
        gravity_moment = np.cross(lever_arm, gravity_force)
        return -(R_ft @ f_local) - self._ee_force_bias_world, -(R_ft @ t_local) - gravity_moment

    def _extract_static_support_cuboids_world(self) -> list[dict[str, Any]]:
        try:
            from _mujoco_support import extract_static_support_cuboids_world
        except ImportError:
            from eta_runtime.control_v1._mujoco_support import extract_static_support_cuboids_world

        return extract_static_support_cuboids_world(self.model, self.data, base_body_id=int(self.base_body_id))

    def _bind_robot(self, *, copy_joint_indexes: bool = False) -> None:
        self.model = self._env.sim.model._model
        self.data = self._env.sim.data._data
        self.robot = self._env.robots[0]

        as_index = np.array if copy_joint_indexes else np.asarray
        self.joint_qpos_idx = as_index(self.robot._ref_joint_pos_indexes, dtype=int)
        self.joint_qvel_idx = as_index(self.robot._ref_joint_vel_indexes, dtype=int)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
        self.ft_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_ft_frame")
        self.base_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot.robot_model.root_body
        )

    def _initialize_arm(self, limits: np.ndarray) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[self.actuator_idx] = np.clip(self.data.qfrc_bias[self.joint_qvel_idx], -limits, limits)
        mujoco.mj_forward(self.model, self.data)
        self._calibrate_ft_tare()
        self.q_home = self.data.qpos[self.joint_qpos_idx].copy()

    def _init_control_state(self) -> None:
        self.control_step = 0
        self.sim_time_s = 0.0
        self._filtered_force = np.zeros(3, dtype=np.float64)
        self._filtered_torque = np.zeros(3, dtype=np.float64)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None
        self._ik_model: mujoco.MjModel | None = None
        self._ik_ee_site_id = -1

    def _reset_control_state(self) -> None:
        self.control_step = 0
        self.sim_time_s = 0.0
        self._filtered_force[:] = 0.0
        self._filtered_torque[:] = 0.0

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

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.ee_site_id].copy()
        R = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        q_xyzw = Rotation.from_matrix(R).as_quat()
        return pos, R, _quat_xyzw_to_wxyz(q_xyzw)

    ee_jacobian = arm_site_jacobian

    def mass_matrix(self) -> np.ndarray:
        full_M = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, full_M, self.data.qM)
        idx = self.joint_qvel_idx
        return full_M[np.ix_(idx, idx)]

    def gravity_coriolis(self) -> np.ndarray:
        return self.data.qfrc_bias[self.joint_qvel_idx].copy()

    def _dynamics_snapshot(
        self, check_task: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], bool | None]:
        ee_pos, ee_R, ee_quat = self.ee_pose()
        f_raw, t_raw = self.measured_wrench_world()
        f_filt, t_filt = (
            (self._filtered_force.copy(), self._filtered_torque.copy())
            if self.control_step > 0
            else (f_raw.copy(), t_raw.copy())
        )
        task_ok = check_task() if check_task is not None else None
        return {
            "control_step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": self.data.qpos[self.joint_qpos_idx].tolist(),
            "dq": self.data.qvel[self.joint_qvel_idx].tolist(),
            "ee_pos": ee_pos.tolist(),
            "ee_R": ee_R.tolist(),
            "ee_quat_wxyz": ee_quat.tolist(),
            "J": self.ee_jacobian().tolist(),
            "M": self.mass_matrix().tolist(),
            "bias": self.gravity_coriolis().tolist(),
            "wrench_f": f_raw.tolist(),
            "wrench_t": t_raw.tolist(),
            "filtered_wrench_f": f_filt.tolist(),
            "filtered_wrench_t": t_filt.tolist(),
        }, task_ok

    def _advance_torque(
        self, cmd_torque: list[float] | np.ndarray, limits: np.ndarray,
        apply_gripper: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        cmd = np.asarray(cmd_torque, dtype=np.float64).reshape(7)
        clipped = np.clip(cmd, -limits, limits)
        sat_ratio = float(np.max(np.abs(clipped) / limits))

        wrench_f_sum = np.zeros(3)
        wrench_t_sum = np.zeros(3)
        for _ in range(CONTROL_SUBSTEPS):
            self.data.ctrl[self.actuator_idx] = clipped
            if apply_gripper is not None:
                apply_gripper()
            mujoco.mj_step(self.model, self.data)
            f_w, t_w = self.measured_wrench_world()
            wrench_f_sum += f_w
            wrench_t_sum += t_w

        raw_f = wrench_f_sum / CONTROL_SUBSTEPS
        raw_t = wrench_t_sum / CONTROL_SUBSTEPS
        alpha_ft = MUJOCO_FT_EMA_ALPHA
        self._filtered_force = (1.0 - alpha_ft) * self._filtered_force + alpha_ft * raw_f
        self._filtered_torque = (1.0 - alpha_ft) * self._filtered_torque + alpha_ft * raw_t
        wrench_f = self._filtered_force.copy()
        wrench_t = self._filtered_torque.copy()
        force_norm = float(np.linalg.norm(wrench_f))

        self.control_step += 1
        self.sim_time_s = float(self.data.time)
        return cmd, clipped, wrench_f, wrench_t, force_norm, sat_ratio

    def _step_result(
        self, cmd: np.ndarray, clipped: np.ndarray, wrench_f: np.ndarray, wrench_t: np.ndarray,
        force_norm: float, sat_ratio: float, contacts: dict[str, Any],
    ) -> dict[str, Any]:
        snap = self.dynamics_snapshot()
        J = np.asarray(snap["J"], dtype=np.float64)
        dq = np.asarray(snap["dq"], dtype=np.float64)
        ee_vel = (J @ dq).tolist()
        qfrc_act = self.data.qfrc_actuator[self.joint_qvel_idx].tolist()

        step_out = {
            "step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": snap["q"],
            "dq": snap["dq"],
            "ee_pos": snap["ee_pos"],
            "ee_quat_wxyz": snap["ee_quat_wxyz"],
            "ee_vel": ee_vel,
            "cmd_torque": cmd.tolist(),
            "applied_torque": clipped.tolist(),
            "qfrc_actuator": qfrc_act,
            "actuator_force": snap["actuator_force"],
            "wrench_world": np.concatenate([wrench_f, wrench_t]).tolist(),
            "force_norm_n": force_norm,
            "torque_sat_ratio": sat_ratio,
            "contacts": contacts,
        }
        return {"snap": snap, "step_out": step_out}

    def _prune_robot_worldbody(self) -> tuple[ET.Element, ET.Element | None]:
        full_xml_str = self._env.sim.model.get_xml()
        root = ET.fromstring(full_xml_str)
        wb = root.find("worldbody")
        if wb is not None:
            for child in list(wb):
                cname = child.get("name", "")
                if child.tag == "body" and (cname.startswith("robot0") or cname.startswith("gripper0")):
                    continue
                if child.tag in ("light", "camera") and cname in self.camera_names:
                    continue
                wb.remove(child)
        return root, wb

    def _init_metadata(self, task_name: str, limits: np.ndarray, **task_fields: Any) -> dict[str, Any]:
        return {
            "task_name": task_name,
            "task_language": "",
            "camera_names": self.camera_names,
            "q_home": self.q_home.tolist(),
            "base_body": self.robot.robot_model.root_body,
            "base_to_world": self.base_to_world().tolist(),
            "joint_names": [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(j))
                for j in self.joint_qpos_idx
            ],
            "joint_limits_rad": self.model.jnt_range[self.joint_qpos_idx].tolist(),
            "torque_limits_nm": limits.tolist(),
            "ee_site_name": "gripper0_right_grip_site",
            "ft_site_name": "gripper0_right_ft_frame",
            "has_ft_sensor": True,
            "cameras": {c: self.camera_calibration(c) for c in self.camera_names},
            "robot_only_xml": self._robot_only_xml,
            "static_support_cuboids_world": self._extract_static_support_cuboids_world(),
            **task_fields,
            "snap": self.dynamics_snapshot(),
        }


class _WipeSimSession(_BaseRobosuiteSession):
    """Persistent direct-torque MuJoCo simulation over robosuite's Panda Wipe scene."""

    def __init__(
        self,
        *,
        scene_config: _WorkerSceneConfig,
        camera_names: tuple[str, ...],
        image_width: int,
        image_height: int,
        render_offscreen: bool,
    ) -> None:
        self.scene = scene_config
        self.camera_names = tuple(camera_names)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.render_offscreen = bool(render_offscreen)

        cfg = suite.load_composite_controller_config(robot="Panda")
        torq = load_part_controller_config(default_controller="JOINT_TORQUE")
        torq["gripper"] = {"type": "GRIP"}
        cfg["body_parts"]["right"] = torq

        self._env = _ObstacleWipe(
            scene_config=self.scene,
            robots="Panda",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=False,
            reward_shaping=False,
            control_freq=20,
            horizon=100000,
            hard_reset=False,
            initialization_noise=None,
            seed=self.scene.seed,
        )

        self._bind_robot()
        self.actuator_idx = np.arange(7, dtype=int)
        self.torque_limits_nm = _read_arm_torque_limits(
            self.model, self.actuator_idx, PANDA_TORQUE_LIMITS
        )
        self.force_sensor_name = "gripper0_right_force_ee"
        self.torque_sensor_name = "gripper0_right_torque_ee"

        self._arm_geom_ids: list[int] = []
        self._wiper_geom_ids: list[int] = []
        self._obstacle_geom_ids: list[int] = []
        self._table_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            is_coll = (self.model.geom_contype[gid] != 0) or (self.model.geom_conaffinity[gid] != 0)
            if not is_coll:
                continue
            if name in self._env._obstacle_geom_names:
                self._obstacle_geom_ids.append(gid)
            elif name == "table_collision":
                self._table_geom_ids.append(gid)
            elif name.startswith("gripper0_"):
                self._wiper_geom_ids.append(gid)
            elif name.startswith("robot0_") and "link0" not in name and "base" not in name:
                self._arm_geom_ids.append(gid)
        self._all_robot_geom_ids = self._arm_geom_ids + self._wiper_geom_ids

        for gid in self._table_geom_ids + self._wiper_geom_ids:
            self.model.geom_solref[gid] = np.array([0.06, 1.5], dtype=np.float64)
            self.model.geom_solimp[gid] = np.array([0.70, 0.92, 0.012, 0.5, 2.0], dtype=np.float64)

        self.marker_positions = np.array(
            list(self.scene.region1_centers) + list(self.scene.region2_centers), dtype=np.float64
        )
        self.marker_region = np.array(
            [1] * len(self.scene.region1_centers) + [2] * len(self.scene.region2_centers), dtype=np.int32
        )
        self.wiped_mask = np.zeros(len(self.marker_positions), dtype=bool)
        self._marker_vis_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, mk.visual_geoms[0])
            for mk in self._env.model.mujoco_arena.markers
        ]

        self._init_control_state()
        self.q_home = np.zeros(7, dtype=np.float64)
        self._init_ft_sensors(self.force_sensor_name, self.torque_sensor_name)
        self._robot_only_xml = ""

        self.reset()
        self._robot_only_xml = self.export_robot_only_xml()

    def reset(self) -> dict[str, Any]:
        self._env.reset()
        q_init = np.array([0.0, -0.35, 0.0, -2.25, 0.0, 1.90, 0.785], dtype=np.float64)
        self.data.qpos[self.joint_qpos_idx] = q_init
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.time = 0.0
        self._initialize_arm(self.torque_limits_nm)

        self.wiped_mask[:] = False
        n_r1 = len(self.scene.region1_centers)
        for idx, gid in enumerate(self._marker_vis_geom_ids):
            self.model.geom_rgba[gid] = (
                np.array([0.12, 0.42, 0.85, 0.95], dtype=np.float32)
                if idx < n_r1
                else np.array([0.10, 0.62, 0.55, 0.95], dtype=np.float32)
            )
        self._reset_control_state()
        return self.dynamics_snapshot()

    def _compute_clearance_and_contacts(self) -> dict[str, Any]:
        min_clearance = float("inf")
        closest_link = None
        closest_obstacle = None
        fromto = np.zeros(6, dtype=np.float64)
        active_contact_pairs: set[tuple[int, int]] = set()
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            if con.dist <= 1e-4:
                g1, g2 = int(con.geom1), int(con.geom2)
                active_contact_pairs.add((g1, g2))
                active_contact_pairs.add((g2, g1))

        for ogid in self._obstacle_geom_ids:
            oname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, ogid) or str(ogid)
            opos = self.data.geom_xpos[ogid]
            orad = float(self.model.geom_rbound[ogid])
            for rgid in self._all_robot_geom_ids:
                fromto[:] = 0.0
                dist = float(mujoco.mj_geomDistance(self.model, self.data, rgid, ogid, 1.5, fromto))
                if abs(dist) < 1e-9 and (rgid, ogid) not in active_contact_pairs:
                    ft_d = float(np.linalg.norm(fromto[:3] - fromto[3:]))
                    if ft_d > 1e-4:
                        dist = ft_d
                    else:
                        c_dist = float(np.linalg.norm(self.data.geom_xpos[rgid] - opos))
                        rrad = float(self.model.geom_rbound[rgid])
                        dist = max(0.0, c_dist - (orad + rrad))
                if dist < min_clearance:
                    min_clearance = dist
                    closest_link = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, rgid)
                    closest_obstacle = oname

        obstacle_contacts: list[str] = []
        arm_table_contacts: list[str] = []
        wiper_table_contact = False
        obs_set = set(self._obstacle_geom_ids)
        arm_set = set(self._arm_geom_ids)
        wiper_set = set(self._wiper_geom_ids)
        table_set = set(self._table_geom_ids)
        robot_set = set(self._all_robot_geom_ids)

        # Require >0.5 mm penetration before counting an obstacle collision so sub-millimeter
        # numerical grazing (e.g. -20 um) does not veto an otherwise clean episode.
        obs_penetration_deadband_m = 5e-4
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if con.dist > 1e-4:
                continue
            if (g1 in obs_set and g2 in robot_set) or (g2 in obs_set and g1 in robot_set):
                if con.dist >= -obs_penetration_deadband_m:
                    continue
                rgid = g2 if g1 in obs_set else g1
                ogid = g1 if g1 in obs_set else g2
                rname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, rgid) or str(rgid)
                oname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, ogid) or str(ogid)
                obstacle_contacts.append(f"{rname}<->{oname}")
            elif (g1 in table_set and g2 in arm_set) or (g2 in table_set and g1 in arm_set):
                rgid = g2 if g1 in table_set else g1
                rname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, rgid) or str(rgid)
                arm_table_contacts.append(rname)
            elif (g1 in table_set and g2 in wiper_set) or (g2 in table_set and g1 in wiper_set):
                wiper_table_contact = True

        return {
            "min_link_clearance_m": None if not math.isfinite(min_clearance) else round(min_clearance, 5),
            "closest_link": closest_link,
            "closest_obstacle": closest_obstacle,
            "obstacle_contacts": sorted(set(obstacle_contacts)),
            "arm_table_contacts": sorted(set(arm_table_contacts)),
            "wiper_table_contact": wiper_table_contact,
        }

    def _update_wiped_markers(self, force_norm_n: float, contacts: dict[str, Any]) -> int:
        if contacts["obstacle_contacts"] or contacts["arm_table_contacts"]:
            return 0
        if not contacts["wiper_table_contact"]:
            return 0
        if not (self.scene.force_min_n <= force_norm_n <= self.scene.force_max_n):
            return 0

        ee_pos, R_ee, _ = self.ee_pose()
        if float(R_ee[2, 2]) > -0.80:
            return 0

        pad_radius = 0.045
        newly_wiped = 0
        for idx in range(len(self.marker_positions)):
            if self.wiped_mask[idx]:
                continue
            dxy = float(np.linalg.norm(self.marker_positions[idx, :2] - ee_pos[:2]))
            dz = abs(float(ee_pos[2] - self.scene.table_z))
            if dxy <= pad_radius and dz <= 0.035:
                self.wiped_mask[idx] = True
                self.model.geom_rgba[self._marker_vis_geom_ids[idx], 3] = 0.0
                newly_wiped += 1
        return newly_wiped

    def dynamics_snapshot(self) -> dict[str, Any]:
        snap, _ = self._dynamics_snapshot()
        snap["actuator_force"] = self.data.actuator_force[self.actuator_idx].tolist()
        snap["wiped_mask"] = self.wiped_mask.tolist()
        return snap

    def step_torque(self, cmd_torque: list[float] | np.ndarray) -> dict[str, Any]:
        cmd, clipped, force, moment, force_norm, sat_ratio = self._advance_torque(cmd_torque, self.torque_limits_nm)
        contacts = self._compute_clearance_and_contacts()
        newly_wiped = self._update_wiped_markers(force_norm, contacts)
        result = self._step_result(cmd, clipped, force, moment, force_norm, sat_ratio, contacts)
        result["step_out"].update(
            newly_wiped=newly_wiped,
            wiped_count=int(np.sum(self.wiped_mask)),
            total_markers=int(len(self.wiped_mask)),
        )
        return result

    camera_calibration = _basic_camera_calibration

    def export_robot_only_xml(self) -> str:
        root, _ = self._prune_robot_worldbody()
        for section_name in ("equality", "tendon", "contact"):
            sec = root.find(section_name)
            if sec is not None:
                for child in list(sec):
                    txt = ET.tostring(child, encoding="unicode")
                    if any(tok in txt for tok in ("obstacle", "table", "marker", "dirt")):
                        sec.remove(child)
        xml_str = ET.tostring(root, encoding="unicode")
        assert "obstacle" not in xml_str, "Privileged obstacle leaked into robot MJCF!"
        assert "marker" not in xml_str, "Privileged marker leaked into robot MJCF!"
        _test_m = mujoco.MjModel.from_xml_string(xml_str)
        assert _test_m.nq == 7 and _test_m.nu == 7
        return xml_str

    def init_metadata(self) -> dict[str, Any]:
        return self._init_metadata(
            f"wipe_{self.scene.variant}", self.torque_limits_nm, marker_region=self.marker_region.tolist()
        )


class _RobosuitePandaSimSession(_BaseRobosuiteSession):
    """Direct 100 Hz torque + gripper wrapper over official robosuite 1.5.2 Panda tasks."""

    def __init__(
        self,
        *,
        task_name: str,
        seed: int,
        render_offscreen: bool,
        camera_names: tuple[str, ...] | None,
        image_width: int,
        image_height: int,
    ) -> None:
        self.task_name = str(task_name)
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)

        random.seed(self.seed)
        np.random.seed(self.seed)
        arm_cfg = load_part_controller_config(default_controller="JOINT_TORQUE")
        right_cfg = {**arm_cfg, "gripper": {"type": "GRIP"}}
        controller_configs = {"type": "BASIC", "body_parts": {"right": right_cfg}}
        make_kwargs: dict[str, Any] = {
            "env_name": self.task_name,
            "robots": "Panda",
            "controller_configs": controller_configs,
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "use_object_obs": True,
            "control_freq": 20,
            "horizon": 10000,
            "ignore_done": True,
            "seed": self.seed,
        }
        try:
            self._env = suite.make(**make_kwargs)
        except TypeError:
            make_kwargs.pop("seed", None)
            self._env = suite.make(**make_kwargs)
        self._env.reset()

        self._bind_robot(copy_joint_indexes=True)

        avail_cams = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(self.model.ncam)
        ]
        if camera_names is not None:
            self.camera_names = tuple(c for c in camera_names if c in avail_cams)
        else:
            preferred = ["frontview", "sideview" if "sideview" in avail_cams else "agentview"]
            if "robot0_eye_in_hand" in avail_cams:
                preferred.append("robot0_eye_in_hand")
            self.camera_names = tuple(c for c in preferred if c in avail_cams)

        self.actuator_idx = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot0_torq_j{i}")
            for i in range(1, 8)
        ], dtype=int)
        self.torque_limits_nm = _read_arm_torque_limits(
            self.model, self.actuator_idx, PANDA_TORQUE_LIMITS
        )
        self.gripper_qpos_idx = np.array(self.robot._ref_gripper_joint_pos_indexes["right"], dtype=int)
        self.gripper_qvel_idx = np.array(self.robot._ref_gripper_joint_vel_indexes["right"], dtype=int)
        self.gripper_actuator_idx = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"gripper0_right_gripper_finger_joint{i}")
            for i in (1, 2)
        ], dtype=int)

        self._init_ft_sensors()

        self._upper_arm_geom_ids: list[int] = []
        self._table_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])
            ) or ""
            is_coll = int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0
            if not is_coll:
                continue
            if any(bname == f"robot0_link{k}" for k in (1, 2, 3, 4, 5)):
                self._upper_arm_geom_ids.append(gid)
            elif "table" in gname or "table" in bname:
                self._table_geom_ids.append(gid)

        self._gripper_target_width_m: float = GRIPPER_MAX_WIDTH_M
        self._apply_gripper_ctrl()
        if self.task_name in ("NutAssemblySquare", "NutAssemblyRound"):
            # Upstream robosuite spawns the active nut ~6 cm in mid-air; settle it onto the table
            # while pinning arm & gripper qpos so Turn-0 point queries see the true resting height.
            q_arm0 = self.data.qpos[self.joint_qpos_idx].copy()
            q_grp0 = self.data.qpos[self.gripper_qpos_idx].copy()
            grp_qvel_idx = np.array(self.robot._ref_gripper_joint_vel_indexes["right"], dtype=int)
            n_settle = max(1, int(round(0.6 / float(self.model.opt.timestep))))
            for _ in range(n_settle):
                self.data.qpos[self.joint_qpos_idx] = q_arm0
                self.data.qvel[self.joint_qvel_idx] = 0.0
                self.data.qpos[self.gripper_qpos_idx] = q_grp0
                self.data.qvel[grp_qvel_idx] = 0.0
                self.data.ctrl[:] = 0.0
                mujoco.mj_step(self.model, self.data)
            self.data.qpos[self.joint_qpos_idx] = q_arm0
            self.data.qvel[self.joint_qvel_idx] = 0.0
            self.data.qpos[self.gripper_qpos_idx] = q_grp0
            self.data.qvel[grp_qvel_idx] = 0.0
            self.data.time = 0.0
            self._apply_gripper_ctrl()
        self._initialize_arm(self.torque_limits_nm)
        self._init_control_state()
        self._lift_hold_streak = 0
        self._robot_only_xml = self.export_robot_only_xml()

    def _apply_gripper_ctrl(self) -> None:
        half = 0.5 * self._gripper_target_width_m
        self.data.ctrl[self.gripper_actuator_idx[0]] = +half
        self.data.ctrl[self.gripper_actuator_idx[1]] = -half

    def set_gripper_width(self, width_m: float) -> float:
        w = float(np.clip(width_m, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M))
        self._gripper_target_width_m = w
        self._apply_gripper_ctrl()
        return w

    def gripper_width_m(self) -> float:
        q_g = self.data.qpos[self.gripper_qpos_idx]
        return float(max(0.0, q_g[0] - q_g[1]))

    def _compute_contacts(self) -> dict[str, Any]:
        return _arm_table_contacts(self.model, self.data, self._upper_arm_geom_ids, self._table_geom_ids)

    LIFT_HOLD_STEPS = 10

    def _is_lift_lifted_and_grasped(self) -> bool:
        if not bool(self._env._check_success()):
            return False
        return bool(
            self._env._check_grasp(
                gripper=self._env.robots[0].gripper,
                object_geoms=self._env.cube,
            )
        )

    def _task_success(self) -> bool:
        if getattr(self, "_last_checker_error", None):
            return False
        if self.task_name == "Lift":
            try:
                ok = self._is_lift_lifted_and_grasped()
            except Exception as exc:
                self._last_checker_error = f"robosuite_lift_checker_exception:{type(exc).__name__}: {exc}"
                self._lift_hold_streak = 0
                return False
            if not ok:
                self._lift_hold_streak = 0
                return False
            return int(getattr(self, "_lift_hold_streak", 0)) >= self.LIFT_HOLD_STEPS
        try:
            ok = bool(self._env._check_success())
            if ok and self.task_name in ("NutAssemblySquare", "NutAssemblyRound", "NutAssembly"):
                ok = self._nut_assembly_seated_and_released()
            return ok
        except Exception as exc:
            self._last_checker_error = f"robosuite_checker_exception:{type(exc).__name__}: {exc}"
            return False

    def _nut_assembly_seated_and_released(self) -> bool:
        """Reject upright/tilted nuts beside the peg (|R[2,2]| < 0.85) or nuts still grasped."""
        nuts = list(getattr(self._env, "nuts", ()) or ())
        if not nuts:
            return True
        if self.task_name == "NutAssemblySquare":
            active = [n for n in nuts if "square" in str(getattr(n, "name", "")).lower()] or nuts[:1]
        elif self.task_name == "NutAssemblyRound":
            active = [n for n in nuts if "round" in str(getattr(n, "name", "")).lower()] or nuts[-1:]
        else:
            active = nuts
        gripper = self._env.robots[0].gripper if getattr(self._env, "robots", None) else None
        for nut in active:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(nut.root_body))
            if bid < 0:
                return False
            r_mat = np.asarray(self.data.xmat[bid], dtype=np.float64).reshape(3, 3)
            if abs(float(r_mat[2, 2])) < 0.85:
                return False
            if gripper is not None and bool(self._env._check_grasp(gripper=gripper, object_geoms=nut)):
                return False
        return True

    def dynamics_snapshot(self) -> dict[str, Any]:
        snap, task_ok = self._dynamics_snapshot(self._task_success)
        snap.update(
            gripper_width_m=self.gripper_width_m(),
            gripper_pad_offset_m=(
                float(-0.5 * float(np.sum(self.data.qpos[self.gripper_qpos_idx])))
                if hasattr(self, "gripper_qpos_idx")
                else 0.0
            ),
            gripper_target_width_m=self._gripper_target_width_m,
            finger_qpos=(
                self.data.qpos[self.gripper_qpos_idx].tolist()
                if hasattr(self, "gripper_qpos_idx")
                else []
            ),
            finger_qvel=(
                self.data.qvel[self.gripper_qvel_idx].tolist()
                if hasattr(self, "gripper_qvel_idx")
                else []
            ),
            actuator_force=self.data.actuator_force[self.actuator_idx].tolist(),
            task_success=task_ok,
            checker_error=getattr(self, "_last_checker_error", None),
        )
        return snap

    def step_torque(self, cmd_torque: list[float] | np.ndarray) -> dict[str, Any]:
        torque = self._advance_torque(cmd_torque, self.torque_limits_nm, self._apply_gripper_ctrl)
        if self.task_name == "Lift":
            try:
                lifted_grasped = self._is_lift_lifted_and_grasped()
            except Exception as exc:
                self._last_checker_error = f"robosuite_lift_checker_exception:{type(exc).__name__}: {exc}"
                self._lift_hold_streak = 0
            else:
                if lifted_grasped:
                    self._lift_hold_streak = int(getattr(self, "_lift_hold_streak", 0)) + 1
                else:
                    self._lift_hold_streak = 0
        result = self._step_result(*torque, self._compute_contacts())
        snap = result["snap"]
        result["step_out"].update(
            newly_wiped=0, wiped_count=0, total_markers=0,
            gripper_width_m=snap["gripper_width_m"], task_success=snap["task_success"],
        )
        return result

    camera_calibration = _wrist_camera_calibration

    def export_robot_only_xml(self) -> str:
        root, wb = self._prune_robot_worldbody()
        for section_name in ("actuator", "sensor", "equality", "tendon", "contact"):
            sec = root.find(section_name)
            if sec is not None:
                for child in list(sec):
                    txt = ET.tostring(child, encoding="unicode")
                    if "robot0" not in txt and "gripper0" not in txt:
                        sec.remove(child)
        asset = root.find("asset")
        if asset is not None and wb is not None:
            used_meshes = {el.get("mesh") for el in wb.iter() if el.get("mesh")}
            used_mats = {el.get("material") for el in wb.iter() if el.get("material")}
            used_texs: set[str] = set()
            for child in list(asset):
                if child.tag == "material" and child.get("name") in used_mats:
                    if child.get("texture"):
                        used_texs.add(child.get("texture") or "")
            for child in list(asset):
                cname = child.get("name", "")
                if child.tag == "mesh" and cname not in used_meshes:
                    asset.remove(child)
                elif child.tag == "material" and cname not in used_mats:
                    asset.remove(child)
                elif child.tag == "texture" and cname not in used_texs:
                    asset.remove(child)

        xml_str = ET.tostring(root, encoding="unicode")
        _test_m = mujoco.MjModel.from_xml_string(xml_str)
        assert _test_m.nq == 9 and _test_m.nu == 9, (
            f"Exported robot-only MJCF leaked non-robot DoFs: nq={_test_m.nq}, nu={_test_m.nu}"
        )
        return xml_str

    def init_metadata(self) -> dict[str, Any]:
        extras: tuple[Any, ...] = (self._is_lift_lifted_and_grasped,) if self.task_name == "Lift" else ()
        return self._init_metadata(
            self.task_name,
            self.torque_limits_nm,
            task_checker_source=extract_task_checker_source(
                getattr(self._env, "_check_success", None), obj=self._env, extra_callables=extras
            ),
        )


def main() -> None:
    stdin = sys.stdin.buffer
    session: _WipeSimSession | _RobosuitePandaSimSession | None = None
    try:
        while True:
            req = recv_msg(stdin)
            if req is None:
                break
            op = req.get("op")
            try:
                if op == "init":
                    mode = str(req["mode"])
                    if mode == "wipe":
                        scene_cfg = _WorkerSceneConfig.from_dict(req["scene_config"])
                        session = _WipeSimSession(
                            scene_config=scene_cfg,
                            camera_names=tuple(req["camera_names"]),
                            image_width=int(req.get("image_width", 320)),
                            image_height=int(req.get("image_height", 240)),
                            render_offscreen=bool(req.get("render_offscreen", True)),
                        )
                    elif mode == "robosuite":
                        session = _RobosuitePandaSimSession(
                            task_name=str(req["task_name"]),
                            seed=int(req["seed"]),
                            render_offscreen=bool(req.get("render_offscreen", True)),
                            camera_names=req.get("camera_names"),
                            image_width=int(req.get("image_width", 320)),
                            image_height=int(req.get("image_height", 240)),
                        )
                    else:
                        raise ValueError(f"Unknown robosuite worker mode: {mode!r}")
                    result = session.init_metadata()
                elif op == "reset":
                    if not isinstance(session, _WipeSimSession):
                        raise ValueError("reset op is only supported for wipe sessions")
                    result = {"snap": session.reset()}
                elif op == "set_gripper_width":
                    if not isinstance(session, _RobosuitePandaSimSession):
                        raise ValueError("set_gripper_width op is only supported for robosuite sessions")
                    w = session.set_gripper_width(float(req["width_m"]))
                    result = {"width_m": w, "snap": session.dynamics_snapshot()}
                elif op == "step_torque":
                    assert session is not None
                    if req.get("gripper_width_m") is not None and hasattr(session, "set_gripper_width"):
                        session.set_gripper_width(float(req["gripper_width_m"]))
                    result = session.step_torque(req["cmd_torque"])
                elif op == "render_cameras":
                    assert session is not None
                    frames, cals = session.render_cameras(req["names"], resolution=req.get("resolution"))
                    result = {"frames": frames, "cals": cals}
                elif op == "solve_ik":
                    assert session is not None
                    q_out = session.solve_ik(
                        target_pos=req["target_pos"],
                        target_R=req["target_R"],
                        q_init=req["q_init"],
                        q_null=req.get("q_null"),
                        k_null=float(req.get("k_null", 0.0)),
                        null_weights=req.get("null_weights"),
                        iters=int(req.get("iters", 45)),
                    )
                    result = {"q": q_out}
                    ik_st = getattr(session, "_last_ik_status", None)
                    if isinstance(ik_st, dict):
                        result["ik_status"] = dict(ik_st)
                elif op == "compute_fk":
                    assert session is not None
                    pos, quat = session.compute_fk(req["q"])
                    result = {"pos": pos, "quat_wxyz": quat}
                elif op == "close":
                    if session is not None:
                        session.close()
                        session = None
                    result = None
                else:
                    raise ValueError(f"Unknown RPC op: {op!r}")
                send_msg(_PROTO_OUT, {"ok": True, "result": result})
                if op == "close":
                    break
            except Exception as exc:
                send_msg(_PROTO_OUT, {
                    "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    main()
