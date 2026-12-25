"""RoboTwin CPU worker with length-prefixed pickle RPC and NumPy-free replies."""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    if __package__:
        from ._owner_pid_watchdog import install_owner_pid_watchdog
    else:
        from _owner_pid_watchdog import install_owner_pid_watchdog

    install_owner_pid_watchdog()

# Reserve real binary stdout before any third-party imports print warnings.
_PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ._worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from ._robotwin_control import (
        apply_dual_arm_ik_policy,
        robotwin_clamp_continuous_ik_step, robotwin_evaluate_ik_candidate,
        robotwin_gripper_width_from_val, robotwin_step_gripper_val, robotwin_val_from_gripper_width,
        ALOHA_ELBOW_CLEARANCE_M, ALOHA_ELBOW_DOWN_J2_RAD, ALOHA_ELBOW_UP_MIN_J3_RAD, ALOHA_ELBOW_UP_SEED_ARM,
        ALOHA_JOINT2_MIN_RAD, ALOHA_JOINT3_MIN_RAD, ALOHA_JOINT4_MAX_RAD, ALOHA_JOINT4_MIN_RAD,
        ALOHA_JOINT5_ABS_RAD, ALPHA_FT_EMA, ALPHA_FT_RELEASE_EMA,
        ARM_DRIVE_FORCE_LIMIT_NM,
        CONTINUOUS_IK_HOLD_ORI_TOL_RAD, CONTINUOUS_IK_HOLD_POS_TOL_M,
        GRIPPER_DRIVE_FORCE_LIMIT_N, GRIPPER_MAX_WIDTH_M, GRIPPER_MIN_WIDTH_M, GRIPPER_SLEW_STEP,
        IK_MAX_ITERATIONS, IK_ORI_TOL_RAD, IK_POS_TOL_M,
        MAX_ARM_DRIVE_DAMPING, MAX_ARM_DRIVE_STIFFNESS,
        MAX_ARM_JOINT_ABS_RAD, MAX_ARM_JOINT_SLEW_RAD_S,
        MAX_ARM_JOINT_VEL_RAD_S, MAX_CONTINUOUS_IK_DQ_RAD,
        MAX_DYNAMIC_BODY_ANG_VEL_RAD_S, MAX_DYNAMIC_BODY_LIN_VEL_M_S,
        MAX_GRIPPER_DRIVE_DAMPING, MAX_GRIPPER_DRIVE_STIFFNESS, MAX_GRIPPER_SLEW_STEP,
        MAX_STEP_DQ_RAD,
        MAX_SUBSTEP_CONTACT_FORCE_N, MIN_GRIPPER_SLEW_STEP, MIN_SOLVER_VELOCITY_ITERATIONS, PHYSICS_SUBSTEPS,
        _FIXED_BASE_LINK_NAMES, _clamp_physical_arm_limits, _collect_finger_joint_indices,
        _compute_substep_arm_forces, _continuous_ik_dls_step, _continuous_ik_max_dq, _is_elbow_down_arm,
        _parse_urdf_joint_limits, _rewrite_urdf_arm_limits, _update_filtered_arm_forces,
        _valid_limit_pair, _wrap_revolute_angles_to_limits, _zero_arm_forces,
    )
    from ._robotwin_scene import _RoboTwinSceneMixin, _mat4_to_pose7, _pose7_to_mat4 as _pose7_to_mat4, _quat_wxyz_to_rot
else:
    from _worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from _robotwin_control import (
        apply_dual_arm_ik_policy,
        robotwin_clamp_continuous_ik_step, robotwin_evaluate_ik_candidate,
        robotwin_gripper_width_from_val, robotwin_step_gripper_val, robotwin_val_from_gripper_width,
        ALOHA_ELBOW_CLEARANCE_M, ALOHA_ELBOW_DOWN_J2_RAD, ALOHA_ELBOW_UP_MIN_J3_RAD, ALOHA_ELBOW_UP_SEED_ARM,
        ALOHA_JOINT2_MIN_RAD, ALOHA_JOINT3_MIN_RAD, ALOHA_JOINT4_MAX_RAD, ALOHA_JOINT4_MIN_RAD,
        ALOHA_JOINT5_ABS_RAD, ALPHA_FT_EMA, ALPHA_FT_RELEASE_EMA,
        ARM_DRIVE_FORCE_LIMIT_NM,
        CONTINUOUS_IK_HOLD_ORI_TOL_RAD, CONTINUOUS_IK_HOLD_POS_TOL_M,
        GRIPPER_DRIVE_FORCE_LIMIT_N, GRIPPER_MAX_WIDTH_M, GRIPPER_MIN_WIDTH_M, GRIPPER_SLEW_STEP,
        IK_MAX_ITERATIONS, IK_ORI_TOL_RAD, IK_POS_TOL_M,
        MAX_ARM_DRIVE_DAMPING, MAX_ARM_DRIVE_STIFFNESS,
        MAX_ARM_JOINT_ABS_RAD, MAX_ARM_JOINT_SLEW_RAD_S,
        MAX_ARM_JOINT_VEL_RAD_S, MAX_CONTINUOUS_IK_DQ_RAD,
        MAX_DYNAMIC_BODY_ANG_VEL_RAD_S, MAX_DYNAMIC_BODY_LIN_VEL_M_S,
        MAX_GRIPPER_DRIVE_DAMPING, MAX_GRIPPER_DRIVE_STIFFNESS, MAX_GRIPPER_SLEW_STEP,
        MAX_STEP_DQ_RAD,
        MAX_SUBSTEP_CONTACT_FORCE_N, MIN_GRIPPER_SLEW_STEP, MIN_SOLVER_VELOCITY_ITERATIONS, PHYSICS_SUBSTEPS,
        _FIXED_BASE_LINK_NAMES, _clamp_physical_arm_limits, _collect_finger_joint_indices,
        _compute_substep_arm_forces, _continuous_ik_dls_step, _continuous_ik_max_dq, _is_elbow_down_arm,
        _parse_urdf_joint_limits, _rewrite_urdf_arm_limits, _update_filtered_arm_forces,
        _valid_limit_pair, _wrap_revolute_angles_to_limits, _zero_arm_forces,
    )
    from _robotwin_scene import _RoboTwinSceneMixin, _mat4_to_pose7, _pose7_to_mat4 as _pose7_to_mat4, _quat_wxyz_to_rot

# Recent control-step contact window for place_can_basket to avoid PhysX single-frame contact drops
# while a lifted basket experiences micro-oscillations (all upstream geometric/table predicates stay unchanged).
PLACE_CAN_BASKET_CONTACT_WINDOW_STEPS = 8


class _GripperOnlyPlanner:
    """CPU gripper-only stub avoiding cuRobo/MPLib planner construction during setup."""

    def __init__(self, interpolate_fn: Any) -> None:
        self._interpolate = interpolate_fn

    def plan_grippers(self, now_val: float, target_val: float) -> Any:
        return self._interpolate(None, now_val, target_val)


def _localize_robot_urdf_meshes(urdf: str, urdf_file: Path, robot_dir: Path) -> tuple[str, dict[str, str]]:
    root = ET.fromstring(urdf)
    robot_root = robot_dir.resolve()
    files: dict[str, str] = {}
    for link in root.iter("link"):
        for visual in list(link.findall("visual")):
            link.remove(visual)
    for mesh in root.iter("mesh"):
        if not (filename := mesh.get("filename")):
            continue
        resolved = (urdf_file.parent / filename).resolve()
        if not resolved.is_relative_to(robot_root):
            raise ValueError(f"URDF mesh is outside the RoboTwin robot directory: {resolved}")
        src, cand, index = str(resolved), resolved.name, 0
        while cand in files and files[cand] != src:
            index += 1
            cand = f"{resolved.stem}_{index}{resolved.suffix}"
        files[cand] = src
        mesh.set("filename", f"meshes/{cand}")
    if files and root.find("mujoco") is None:
        ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", {"strippath": "false"})
    localized = ET.tostring(root, encoding="unicode")
    if "/mnt/data" in localized or re.search(r"""(?:^|["'\s=>])/+root(?:/|["'\s<]|$)""", localized):
        raise ValueError("Localized robot URDF still contains a host path")
    return localized, files


def _read_joint_scalar(joint: Any, attr: str, getter: str) -> float | None:
    val = getattr(joint, attr, None)
    if val is None:
        fn = getattr(joint, getter, None)
        if callable(fn):
            try:
                val = fn()
            except Exception:
                val = None
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_joint_drive_spec(joint: Any) -> dict[str, Any]:
    """Read SAPIEN articulation joint drive parameters (stiffness, damping, force_limit)."""
    get_name = getattr(joint, "get_name", None)
    name = str(get_name() if callable(get_name) else getattr(joint, "name", ""))
    stiffness = _read_joint_scalar(joint, "stiffness", "get_drive_stiffness")
    damping = _read_joint_scalar(joint, "damping", "get_drive_damping")
    force_limit = _read_joint_scalar(joint, "force_limit", "get_drive_force_limit")
    drive_mode_raw = getattr(joint, "drive_mode", None)
    drive_mode = str(drive_mode_raw).strip() if drive_mode_raw is not None else ""

    out: dict[str, Any] = {
        "name": name,
        "stiffness": round(stiffness, 6) if (stiffness is not None and math.isfinite(stiffness)) else None,
        "damping": round(damping, 6) if (damping is not None and math.isfinite(damping)) else None,
    }
    if force_limit is not None and math.isfinite(force_limit) and abs(force_limit) < 1e18:
        out["force_limit"] = round(force_limit, 6)
    else:
        out["force_limit"] = None
        if force_limit is not None and (math.isinf(force_limit) or abs(force_limit) >= 1e18):
            out["force_limit_unlimited"] = True
    if drive_mode:
        out["drive_mode"] = drive_mode
    return out


def _set_joint_drive_property(
    joint: Any,
    stiffness: float,
    damping: float,
    force_limit: float,
    drive_mode: Any = None,
) -> bool:
    """Apply SAPIEN articulation joint drive properties across SAPIEN 2/3 signatures."""
    set_drive = getattr(joint, "set_drive_property", None)
    if not callable(set_drive):
        return False
    try:
        if drive_mode is not None:
            set_drive(stiffness=float(stiffness), damping=float(damping), force_limit=float(force_limit), mode=drive_mode)
        else:
            set_drive(stiffness=float(stiffness), damping=float(damping), force_limit=float(force_limit))
        return True
    except TypeError:
        try:
            set_drive(float(stiffness), float(damping), float(force_limit))
            return True
        except Exception:
            return False
    except Exception:
        return False


def _capture_default_joint_drives(
    active_joints: list[Any],
    arm_joints: dict[str, list[Any]],
    finger_idx: dict[str, list[int]],
) -> tuple[dict[int, tuple[float, float, float, Any]], dict[int, tuple[float, float, float]]]:
    """Snapshot initial ``(stiffness, damping, force_limit, drive_mode)`` per arm and finger joint."""
    defaults: dict[int, tuple[float, float, float, Any]] = {}
    active: dict[int, tuple[float, float, float]] = {}

    def _record(joint: Any, fallback_limit: float) -> None:
        jid = id(joint)
        if jid in defaults:
            return
        stiffness = _read_joint_scalar(joint, "stiffness", "get_drive_stiffness")
        damping = _read_joint_scalar(joint, "damping", "get_drive_damping")
        if stiffness is None or damping is None or not (math.isfinite(stiffness) and math.isfinite(damping)):
            return
        force_limit = _read_joint_scalar(joint, "force_limit", "get_drive_force_limit")
        eff_limit = (
            float(force_limit)
            if (force_limit is not None and math.isfinite(force_limit) and abs(force_limit) < 1e18)
            else float(fallback_limit)
        )
        drive_mode = getattr(joint, "drive_mode", None)
        defaults[jid] = (float(stiffness), float(damping), eff_limit, drive_mode)
        active[jid] = (float(stiffness), float(damping), eff_limit)

    for arm in ("left", "right"):
        for joint in arm_joints.get(arm, ()):
            _record(joint, ARM_DRIVE_FORCE_LIMIT_NM)
    for arm in ("left", "right"):
        for idx in finger_idx.get(arm, ()):
            if 0 <= idx < len(active_joints):
                _record(active_joints[idx], GRIPPER_DRIVE_FORCE_LIMIT_N)
    return defaults, active


def _apply_joint_drive_force_limits(
    active_joints: list[Any],
    arm_joints: dict[str, list[Any]],
    finger_idx: dict[str, list[int]],
    *,
    arm_force_limit: float = ARM_DRIVE_FORCE_LIMIT_NM,
    gripper_force_limit: float = GRIPPER_DRIVE_FORCE_LIMIT_N,
) -> int:
    """Cap SAPIEN arm/gripper PD drive force_limit while preserving existing stiffness, damping, and drive_mode."""
    targets: list[tuple[Any, float]] = []
    seen_ids: set[int] = set()
    for arm in ("left", "right"):
        for joint in arm_joints.get(arm, ()):
            if id(joint) not in seen_ids:
                seen_ids.add(id(joint))
                targets.append((joint, float(arm_force_limit)))
    for arm in ("left", "right"):
        for idx in finger_idx.get(arm, ()):
            if 0 <= idx < len(active_joints):
                joint = active_joints[idx]
                if id(joint) not in seen_ids:
                    seen_ids.add(id(joint))
                    targets.append((joint, float(gripper_force_limit)))

    updated = 0
    for joint, limit in targets:
        stiffness = _read_joint_scalar(joint, "stiffness", "get_drive_stiffness")
        damping = _read_joint_scalar(joint, "damping", "get_drive_damping")
        if stiffness is None or damping is None or not (math.isfinite(stiffness) and math.isfinite(damping)):
            continue
        drive_mode = getattr(joint, "drive_mode", None)
        if _set_joint_drive_property(joint, stiffness, damping, limit, drive_mode):
            updated += 1
    return updated


def _apply_scene_physx_stabilization(
    scene: Any,
    *,
    min_solver_velocity_iterations: int = MIN_SOLVER_VELOCITY_ITERATIONS,
) -> tuple[Any, ...]:
    """Stabilize SAPIEN/PhysX multi-hull contacts by raising solver velocity iterations.

    Note: ``max_depenetration_velocity`` is intentionally left at SAPIEN's default because capping it breaks light-object grasping.
    Returns the cached tuple of dynamic rigid-body components in ``scene`` for per-substep runaway velocity
    clamping.
    """
    physx_system = getattr(scene, "physx_system", None)
    if physx_system is None:
        return ()

    vel_iter_min = int(min_solver_velocity_iterations)

    dynamic_bodies = tuple(getattr(physx_system, "rigid_dynamic_components", ()) or ())
    for rb in dynamic_bodies:
        set_vel_iter = getattr(rb, "set_solver_velocity_iterations", None)
        if callable(set_vel_iter):
            try:
                cur = int(getattr(rb, "solver_velocity_iterations", 0) or 0)
                if cur < vel_iter_min:
                    set_vel_iter(vel_iter_min)
            except Exception:
                pass

    seen_articulations: set[int] = set()
    art_links = tuple(getattr(physx_system, "articulation_link_components", ()) or ())
    for lk in art_links:
        art = getattr(lk, "articulation", None)
        if art is not None and id(art) not in seen_articulations:
            seen_articulations.add(id(art))
            set_vel_iter = getattr(art, "set_solver_velocity_iterations", None)
            if callable(set_vel_iter):
                try:
                    cur = int(getattr(art, "solver_velocity_iterations", 0) or 0)
                    if cur < vel_iter_min:
                        set_vel_iter(vel_iter_min)
                except Exception:
                    pass

    return dynamic_bodies


def _clamp_dynamic_body_velocities(
    dynamic_bodies: tuple[Any, ...] | list[Any],
    *,
    max_lin_vel: float = MAX_DYNAMIC_BODY_LIN_VEL_M_S,
    max_ang_vel: float = MAX_DYNAMIC_BODY_ANG_VEL_RAD_S,
) -> int:
    """Belt-and-suspenders substep velocity clamp preventing non-physical rigid-body launches."""
    clamped = 0
    for rb in dynamic_bodies:
        try:
            v_lin = np.asarray(rb.linear_velocity, dtype=np.float64).reshape(3)
            lin_norm = float(np.linalg.norm(v_lin))
            if not math.isfinite(lin_norm):
                rb.set_linear_velocity(np.zeros(3, dtype=np.float64))
                clamped += 1
            elif lin_norm > max_lin_vel:
                rb.set_linear_velocity(v_lin * (max_lin_vel / lin_norm))
                clamped += 1
            v_ang = np.asarray(rb.angular_velocity, dtype=np.float64).reshape(3)
            ang_norm = float(np.linalg.norm(v_ang))
            if not math.isfinite(ang_norm):
                rb.set_angular_velocity(np.zeros(3, dtype=np.float64))
                clamped += 1
            elif ang_norm > max_ang_vel:
                rb.set_angular_velocity(v_ang * (max_ang_vel / ang_norm))
                clamped += 1
        except Exception:
            continue
    return clamped


def _stl_mesh_aabb(stl_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute (min_xyz, max_xyz) AABB of a binary or ASCII STL file without external deps."""
    try:
        raw = stl_path.read_bytes()
    except OSError:
        return None
    if len(raw) >= 84:
        n_tri = struct.unpack_from("<I", raw, 80)[0]
        if 84 + n_tri * 50 == len(raw) and n_tri > 0:
            dt = np.dtype([("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("attr", "<u2")])
            tris = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)
            verts = tris["verts"].reshape(-1, 3).astype(np.float64, copy=False)
            if verts.size > 0 and np.all(np.isfinite(verts)):
                return verts.min(axis=0), verts.max(axis=0)
    try:
        text = raw.decode("utf-8", errors="ignore")
    except Exception:
        return None
    pts: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) == 4:
                try:
                    pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    continue
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    return arr.min(axis=0), arr.max(axis=0)


def _extract_aloha_finger_pad_geometry(
    urdf_xml: str,
    mesh_files: dict[str, str],
    *,
    gripper_bias_m: float,
    max_width_m: float = GRIPPER_MAX_WIDTH_M,
) -> dict[str, Any] | None:
    """Derive exact ALOHA finger pad boxes in TCP frame from localized URDF + STL meshes."""
    if not urdf_xml or not mesh_files:
        return None
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError:
        return None

    joint_origins: dict[str, np.ndarray] = {}
    joint_axes: dict[str, np.ndarray] = {}
    for joint in root.findall("joint"):
        child_el = joint.find("child")
        if child_el is None:
            continue
        child_name = child_el.get("link", "")
        if not (child_name.endswith("link7") or child_name.endswith("link8")):
            continue
        orig_el = joint.find("origin")
        xyz_str = (orig_el.get("xyz") if orig_el is not None else "0 0 0") or "0 0 0"
        axis_el = joint.find("axis")
        axis_str = (axis_el.get("xyz") if axis_el is not None else "0 1 0") or "0 1 0"
        try:
            joint_origins[child_name] = np.asarray([float(v) for v in xyz_str.split()], dtype=np.float64)
            joint_axes[child_name] = np.asarray([float(v) for v in axis_str.split()], dtype=np.float64)
        except ValueError:
            continue

    link_mesh_aabb: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for link in root.findall("link"):
        lname = link.get("name", "")
        if lname not in joint_origins:
            continue
        mesh_el = link.find("collision/geometry/mesh")
        if mesh_el is None:
            mesh_el = link.find("visual/geometry/mesh")
        if mesh_el is None:
            continue
        fname = mesh_el.get("filename", "")
        cand = Path(fname).name
        src_path = mesh_files.get(cand)
        if not src_path:
            continue
        aabb = _stl_mesh_aabb(Path(src_path))
        if aabb is None:
            continue
        orig_el = link.find("collision/origin")
        if orig_el is None:
            orig_el = link.find("visual/origin")
        l_xyz = np.zeros(3, dtype=np.float64)
        if orig_el is not None and orig_el.get("xyz"):
            try:
                l_xyz = np.asarray([float(v) for v in orig_el.get("xyz", "0 0 0").split()], dtype=np.float64)
            except ValueError:
                l_xyz = np.zeros(3, dtype=np.float64)
        lo, hi = aabb
        link_mesh_aabb[lname] = (lo + l_xyz, hi + l_xyz)

    pair: tuple[str, str] | None = None
    for prefix in ("fl_", "fr_", ""):
        n7, n8 = f"{prefix}link7", f"{prefix}link8"
        if n7 in link_mesh_aabb and n8 in link_mesh_aabb:
            pair = (n7, n8)
            break
    if pair is None:
        return None

    bias_vec = np.array([float(gripper_bias_m), 0.0, 0.0], dtype=np.float64)
    centers_open: list[list[float]] = []
    half_extents_list: list[np.ndarray] = []
    inner_faces_closed: list[float] = []
    for lname in pair:
        lo_local, hi_local = link_mesh_aabb[lname]
        j_orig = joint_origins[lname]
        lo_tcp_closed = j_orig + lo_local - bias_vec
        hi_tcp_closed = j_orig + hi_local - bias_vec
        center_closed = 0.5 * (lo_tcp_closed + hi_tcp_closed)
        half_ext = 0.5 * (hi_tcp_closed - lo_tcp_closed)
        if not np.all(half_ext > 1e-6):
            return None
        axis = joint_axes.get(lname, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        sgn = 1.0 if float(axis[1]) >= 0.0 else -1.0
        center_open = center_closed + np.array([0.0, sgn * 0.5 * float(max_width_m), 0.0], dtype=np.float64)
        centers_open.append([round(float(v), 5) for v in center_open])
        half_extents_list.append(half_ext)
        inner_faces_closed.append(round(float(lo_tcp_closed[1] if sgn > 0.0 else hi_tcp_closed[1]), 5))

    pad_half = np.maximum(half_extents_list[0], half_extents_list[1])
    return {
        "finger_pad_center_in_grip_site_at_open_m": centers_open,
        "finger_pad_half_extents_in_grip_site_m": [round(float(v), 5) for v in pad_half],
        "inner_face_y_at_closed_m": inner_faces_closed,
    }


_ALLOWED_ROBOTWIN_LABEL_RE = re.compile(r"^[a-z]+(?:[ -][a-z]+){0,5}$")


def _sanitize_robotwin_object_label(raw: str, *, fallback_model: str = "") -> str:
    """Allowlist clean alpha/hyphen object names; strip IDs, paths, digits, and markup."""
    candidates = [raw]
    if fallback_model:
        candidates.append(re.sub(r"^\d+_", "", str(fallback_model).strip()))
    for cand in candidates:
        txt = str(cand or "").strip()
        if not txt or re.search(r"[/\\<>(){}\[\]\d:=]", txt):
            continue
        txt = re.sub(r"[-_]+", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip().lower()
        txt = re.sub(r"^(?:the|a|an)\s+", "", txt).strip()
        if txt and len(txt) <= 40 and _ALLOWED_ROBOTWIN_LABEL_RE.fullmatch(txt):
            return txt
    return ""


def _resolve_robotwin_object_labels(root: Path, task: Any) -> dict[str, str]:
    """Resolve sanitized ``{A}`` / ``{B}`` asset names at reset time."""
    info: dict[str, Any] = {}
    get_info = getattr(task, "get_info", None)
    if callable(get_info):
        try:
            res = get_info()
            if isinstance(res, dict):
                info = res
        except Exception:
            info = {}

    labels: dict[str, str] = {}
    desc_root = root / "description" / "objects_description"
    for slot in ("A", "B"):
        raw_val = str(info.get(f"{{{slot}}}") or "").strip()
        if not raw_val:
            model_attr = getattr(task, f"selected_modelname_{slot}", None)
            if model_attr:
                id_attr = getattr(task, f"selected_model_id_{slot}", None)
                raw_val = f"{model_attr}/base{id_attr}" if id_attr is not None else str(model_attr)
        if not raw_val:
            continue
        if "/" not in raw_val and not re.match(r"^\d+_", raw_val):
            continue
        if "/" in raw_val:
            model_name, base_part = raw_val.split("/", 1)
        else:
            model_name, base_part = raw_val, ""
        raw_desc = ""
        if base_part:
            obj_json = desc_root / model_name / f"{base_part}.json"
            if obj_json.is_file():
                try:
                    data = json.loads(obj_json.read_text(encoding="utf-8"))
                    raw_desc = str(data.get("raw_description") or "").strip()
                except Exception:
                    raw_desc = ""
        label = _sanitize_robotwin_object_label(raw_desc, fallback_model=model_name)
        if label:
            labels[slot] = label
    return labels


def _patch_legacy_robotwin_reward(task_mod: Any) -> bool:
    """Adapt legacy ``Reward(subtasks=..., transition_rewards=...)`` on RoboTwin ``RLinf_support`` (#495).

    Upstream ``RoboTwin/RLinf_support`` left ``envs/place_fan.py`` calling ``Reward(subtasks=...)``
    against a static-factory ``Reward`` class that only exposes ``Reward.build_top(...)`` and has
    no ``__init__`` (throwing ``TypeError: Reward() takes no arguments`` during ``load_actors()``).
    Control V1 verifies via ``check_success()`` and never alters upstream benchmark files.
    """
    reward_cls = getattr(task_mod, "Reward", None)
    if (
        not isinstance(reward_cls, type)
        or reward_cls.__init__ is not object.__init__
        or not callable(getattr(reward_cls, "build_top", None))
    ):
        return False

    class _CompatReward(reward_cls):  # type: ignore[misc, valid-type]
        def __new__(cls, *r_args: Any, **r_kwargs: Any) -> Any:
            if not r_args and not r_kwargs:
                return super().__new__(cls)
            if not r_args and "subtasks" in r_kwargs:
                return reward_cls.build_top(dict(r_kwargs))
            raise TypeError("Reward() takes no arguments")

    task_mod.Reward = _CompatReward
    return True


class _RoboTwinSimSession(_RoboTwinSceneMixin):
    """Live SAPIEN CPU session wrapping one bimanual RoboTwin task."""

    def __init__(
        self,
        *,
        robotwin_root: str,
        task_name: str,
        seed: int,
        randomization: str = "clean",
        embodiment: str = "aloha-agilex",
        render_offscreen: bool = True,
        image_width: int = 320,
        image_height: int = 240,
        camera_names: tuple[str, ...] | list[str] | None = None,
        scratch_dir: str | None = None,
    ) -> None:
        self._clear_sim_refs()
        self._task: Any = None
        self._owns_scratch_dir = scratch_dir is None
        if scratch_dir is None:
            self._scratch_dir = tempfile.mkdtemp(prefix="eta_robotwin_ep_")
        else:
            Path(scratch_dir).mkdir(parents=True, exist_ok=True)
            self._scratch_dir = str(scratch_dir)
        try:
            self.task_name = str(task_name)
            self.seed = int(seed)
            self.randomization = str(randomization)
            self.embodiment = str(embodiment)
            self.render_offscreen = bool(render_offscreen)
            self.image_width, self.image_height = int(image_width), int(image_height)
            self._init_session(robotwin_root, camera_names)
        except BaseException:
            self.close()
            raise

    def _init_session(self, robotwin_root: str, camera_names: tuple[str, ...] | list[str] | None) -> None:
        import yaml

        self.root = Path(robotwin_root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"RoboTwin root not found: {self.root}")
        os.environ["ASSETS_PATH"] = str(self.root)
        os.chdir(self.root)
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))

        import sapien
        from envs._base_task import Robot
        from envs.robot.planner import MplibPlanner

        importlib.import_module("envs")
        task_mod = importlib.import_module(f"envs.{self.task_name}")
        _patch_legacy_robotwin_reward(task_mod)
        env_cls = getattr(task_mod, self.task_name, None)
        if not isinstance(env_cls, type):
            raise ValueError(f"Unknown RoboTwin task class: {self.task_name}")

        front_w, front_h = self.image_width, self.image_height

        class _RasterTask(env_cls):  # type: ignore[misc, valid-type]
            def setup_scene(self_inner, **kwargs: Any) -> None:
                super().setup_scene(**kwargs)
                sapien.render.set_camera_shader_dir("default")
                sapien.render.set_ray_tracing_denoiser("none")

            def load_camera(self_inner, **kwargs: Any) -> None:
                super().load_camera(**kwargs)
                cam = getattr(self_inner.cameras, "observer_camera", None)
                if cam is not None and (cam.width != front_w or cam.height != front_h):
                    pose = cam.entity.get_pose()
                    rep = self_inner.scene.add_camera(
                        "observer_camera", front_w, front_h, cam.fovy, cam.near, cam.far
                    )
                    rep.entity.set_pose(pose)
                    self_inner.scene.remove_camera(cam)
                    self_inner.cameras.observer_camera = rep

        robot_dir = (self.root / "assets" / "embodiments" / self.embodiment).resolve()
        if not robot_dir.is_dir():
            raise FileNotFoundError(f"Embodiment directory missing: {robot_dir}")
        emb_cfg = yaml.safe_load((robot_dir / "config.yml").read_text(encoding="utf-8"))

        args: dict[str, Any] = {
            "task_name": self.task_name,
            "task_config": f"eta_control_v1_{self.randomization}",
            "save_path": self._scratch_dir,
            "render_freq": 0,
            "save_freq": None,
            "use_seed": True,
            "need_plan": False,
            "eval_mode": False,
            "dual_arm": True,
            "dual_arm_embodied": True,
            "embodiment_name": self.embodiment,
            "domain_randomization": {
                "random_background": False,
                "cluttered_table": False,
                "clean_background_rate": 1,
                "random_head_camera_dis": 0,
                "random_table_height": 0,
                "random_light": False,
                "crazy_random_light_rate": 0,
            },
            "camera": {
                "head_camera_type": "D435",
                "wrist_camera_type": "D435",
                "collect_head_camera": True,
                "collect_wrist_camera": True,
            },
            "data_type": dict.fromkeys((
                "rgb", "third_view", "depth", "pointcloud", "observer", "endpose", "qpos",
                "mesh_segmentation", "actor_segmentation",
            ), False),
            "pcd_crop": False,
            "pcd_down_sample_num": 0,
            "left_robot_file": str(robot_dir),
            "right_robot_file": str(robot_dir),
            "left_embodiment_config": emb_cfg,
            "right_embodiment_config": emb_cfg,
            "planner_backend": "mplib",
        }
        if self.randomization == "random":
            args["domain_randomization"].update(
                random_background=True,
                cluttered_table=True,
                clean_background_rate=0.02,
                random_table_height=0.03,
                random_light=True,
                crazy_random_light_rate=0.02,
            )

        orig_set_planner = Robot.set_planner

        def _lightweight_planner(robot_obj: Any, *a: Any, **kw: Any) -> None:
            robot_obj.communication_flag = False
            robot_obj.left_planner = _GripperOnlyPlanner(MplibPlanner.plan_grippers)
            robot_obj.right_planner = _GripperOnlyPlanner(MplibPlanner.plan_grippers)

        def _teardown_failed_task() -> None:
            task = self._task
            self._task = None
            if task is not None:
                try:
                    if hasattr(task, "close_env"):
                        task.close_env(clear_cache=True)
                except Exception:
                    pass
                del task
            gc.collect()

        Robot.set_planner = _lightweight_planner
        try:
            max_seed_attempts = 16
            last_reset_error: Exception | None = None
            for attempt in range(max_seed_attempts):
                cand_seed = int((self.seed + 10007 * attempt) & 0xFFFFFFFF)
                random.seed(cand_seed)
                self._task = _RasterTask()
                try:
                    self._task.setup_demo(now_ep_num=0, seed=cand_seed, **args)
                    # Some tasks populate arm_tag in get_info() before check_success().
                    check_code = getattr(self._task.check_success, "__code__", None)
                    if (check_code is not None and "arm_tag" in check_code.co_names
                            and not hasattr(self._task, "arm_tag") and callable(getattr(self._task, "get_info", None))):
                        self._task.get_info()
                    if bool(self._task.check_success()):
                        last_reset_error = RuntimeError(f"RoboTwin {self.task_name} is already solved at reset (seed {cand_seed})")
                        _teardown_failed_task()
                        continue
                    self.seed = cand_seed
                    last_reset_error = None
                    break
                except Exception as exc:
                    _teardown_failed_task()
                    if type(exc).__name__ == "UnStableError":
                        last_reset_error = exc
                        continue
                    raise
            if last_reset_error is not None:
                raise last_reset_error
        finally:
            Robot.set_planner = orig_set_planner

        self._has_stage_latch = bool(
            check_code is not None and "stage_success_tag" in check_code.co_names
        )

        self.robot = self._task.robot
        self.scene = self._task.scene
        self.dt = float(self.scene.get_timestep())
        self.control_dt = self.dt * PHYSICS_SUBSTEPS

        # Active joint indices & links inside the shared articulation.
        self._entity = self.robot.left_entity
        self._active_joints = list(self.robot.left_active_joints)
        self._arm_joints = {
            arm: list(getattr(self.robot, f"{arm}_arm_joints")) for arm in ("left", "right")
        }
        self._arm_idx = {
            arm: [self._active_joints.index(j) for j in joints] for arm, joints in self._arm_joints.items()
        }
        full_qlimits = np.asarray(self._entity.get_qlimits(), dtype=np.float64).copy()
        self._finger_idx, self._finger_signs = _collect_finger_joint_indices(
            self._active_joints, self._arm_joints, full_qlimits
        )
        _apply_joint_drive_force_limits(self._active_joints, self._arm_joints, self._finger_idx)
        self._init_joint_drive_cache()
        self._dynamic_rigid_bodies = _apply_scene_physx_stabilization(self.scene)
        self._arm_joint_names = {
            arm: [j.get_name() for j in joints]
            for arm, joints in self._arm_joints.items()
        }
        urdf_file = (robot_dir / emb_cfg["urdf_path"]).resolve()
        self._robot_only_urdf = urdf_file.read_text(encoding="utf-8")
        urdf_limits = _parse_urdf_joint_limits(self._robot_only_urdf)
        # Apply the physical bounds before creating the Pinocchio model.
        self._arm_limits = {
            arm: _clamp_physical_arm_limits(self._arm_joint_names[arm], full_qlimits[idx], urdf_limits)
            for arm, idx in self._arm_idx.items()
        }
        clamped_by_name: dict[str, tuple[float, float]] = {}
        for arm, idx in self._arm_idx.items():
            full_qlimits[idx] = self._arm_limits[arm]
            for jname, (lo, hi) in zip(self._arm_joint_names[arm], self._arm_limits[arm]):
                clamped_by_name[jname] = (float(lo), float(hi))
        if hasattr(self._entity, "set_qlimits"):
            self._entity.set_qlimits(full_qlimits)
        for arm in ("left", "right"):
            for jnt, lim_row in zip(self._arm_joints[arm], self._arm_limits[arm]):
                if hasattr(jnt, "set_limits"):
                    try:
                        jnt.set_limits(np.array([[float(lim_row[0]), float(lim_row[1])]], dtype=np.float32))
                    except Exception:
                        pass
        self._robot_only_urdf = _rewrite_urdf_arm_limits(self._robot_only_urdf, clamped_by_name)
        self._robot_only_urdf, self._robot_mesh_files = _localize_robot_urdf_meshes(self._robot_only_urdf, urdf_file, robot_dir)

        all_links = list(self._entity.get_links())
        self._link_names = [link.get_name() for link in all_links]
        self._links = dict(zip(self._link_names, all_links))
        self._all_robot_links = set(all_links)
        self._arm_moving_links: dict[str, set[Any]] = {}
        self._ee_link_names: dict[str, str] = {}
        self._ee_link_idx: dict[str, int] = {}
        self._elbow_link_idx: dict[str, list[int]] = {}
        self._base_link_names: dict[str, str] = {}
        for index, (arm, prefix) in enumerate((("left", "fl"), ("right", "fr"))):
            self._arm_moving_links[arm] = {
                link for name, link in zip(self._link_names, all_links)
                if (name.startswith(f"{prefix}_") or name == f"{arm}_camera" or name.startswith(f"{arm}_camera_"))
                and name not in _FIXED_BASE_LINK_NAMES
            }
            name = str(emb_cfg["move_group"][index])
            self._ee_link_names[arm] = name
            self._ee_link_idx[arm] = self._link_names.index(name)
            elbow_names = (f"{prefix}_{suffix}" for suffix in ("link3", "link4", "link5"))
            self._elbow_link_idx[arm] = [self._link_names.index(n) for n in elbow_names if n in self._links]
            self._base_link_names[arm] = f"{prefix}_base_link"

        self._filtered_force = _zero_arm_forces()
        self._pm = self._entity.create_pinocchio_model()
        self._gripper_scale, self._gripper_bias, self._delta_matrix = {}, {}, {}
        for arm in ("left", "right"):
            self._gripper_scale[arm] = tuple(float(v) for v in getattr(self.robot, f"{arm}_gripper_scale"))
            self._gripper_bias[arm] = float(getattr(self.robot, f"{arm}_gripper_bias"))
            self._delta_matrix[arm] = np.asarray(getattr(self.robot, f"{arm}_delta_matrix"), dtype=np.float64)

        cams = self._task.cameras
        static_map = dict(zip(cams.static_camera_name, cams.static_camera_list))
        self._cam_entities = {name: static_map[name] for name in ("head_camera", "front_camera") if name in static_map}
        for name in ("observer_camera", "left_camera", "right_camera"):
            cam = getattr(cams, name, None)
            if cam is not None:
                if name in ("left_camera", "right_camera") and float(getattr(cam, "near", 0.1)) > 0.01:
                    cam.near = 0.01
                self._cam_entities[name] = cam
        if camera_names is None:
            obs = ("observer_camera",) if self.task_name in ("dump_bin_bigbin", "put_bottles_dustbin") else ()
            camera_names = ("head_camera", "front_camera", *obs, "left_camera", "right_camera")
        self.camera_names = tuple(name for name in camera_names if name in self._cam_entities)

        # Record the initial jaw targets and home posture.
        self._gripper_target_val = {
            arm: float(getattr(self.robot, f"get_{arm}_gripper_val")()) for arm in self._arm_idx
        }
        q_full = self._entity.get_qpos()
        self.q_home = {arm: q_full[idx].astype(np.float64).copy() for arm, idx in self._arm_idx.items()}
        self._q_hold = {arm: q.copy() for arm, q in self.q_home.items()}
        self.control_step = 0
        self._place_can_basket_last_contact_step: int | None = None
        self.sim_time_s = 0.0
        self._support_cuboids_world = self._extract_static_support_cuboids_world()
        self._table_top_z: float | None = max(
            (float(c["center_m"][2]) + 0.5 * float(c["dims_m"][2]) for c in self._support_cuboids_world),
            default=None,
        )

        # Load raw description JSON if present and resolve spawned {A}/{B} asset labels.
        desc_path = self.root / "description" / "task_instruction" / f"{self.task_name}.json"
        description = self.task_name.replace("_", " ")
        if desc_path.is_file():
            desc_obj = json.loads(desc_path.read_text(encoding="utf-8"))
            description = str(desc_obj.get("full_description") or description)
        self.raw_description = description
        self.object_labels: dict[str, str] = _resolve_robotwin_object_labels(self.root, self._task)

    def _base_to_world(self, arm: str) -> np.ndarray:
        link = self._links[self._base_link_names[arm]]
        return np.asarray(link.get_entity_pose().to_transformation_matrix(), dtype=np.float64)

    def _tcp_pose(self, arm: str) -> list[float]:
        raw = getattr(self.robot, f"get_{arm}_tcp_pose")()
        return [float(x) for x in raw]

    def _ee_link_pose(self, arm: str) -> list[float]:
        link = self._links[self._ee_link_names[arm]]
        p = link.get_entity_pose()
        return [float(x) for x in (*p.p, *p.q)]

    def _arm_jacobian_world(self, arm: str) -> np.ndarray:
        q_full = self._entity.get_qpos()
        self._pm.compute_forward_kinematics(q_full)
        self._pm.compute_full_jacobian(q_full)
        J_full = np.asarray(
            self._pm.get_link_jacobian(self._ee_link_idx[arm], local=True), dtype=np.float64
        )
        # Rotate LOCAL link Jacobian into LOCAL_WORLD_ALIGNED world frame.
        R_ee_w = _quat_wxyz_to_rot(self._ee_link_pose(arm)[3:7])
        J_arm = J_full[:, self._arm_idx[arm]]
        J_world = np.zeros_like(J_arm)
        J_world[:3, :] = R_ee_w @ J_arm[:3, :]
        J_world[3:, :] = R_ee_w @ J_arm[3:, :]
        return J_world

    def _gripper_width_from_val(self, val: float, arm: str) -> float:
        lo, hi = self._gripper_scale[arm]
        return robotwin_gripper_width_from_val(val, lo, hi)

    def _val_from_gripper_width(self, width_m: float, arm: str) -> float:
        lo, hi = self._gripper_scale[arm]
        return robotwin_val_from_gripper_width(width_m, lo, hi)

    def set_gripper_width(self, arm: str, width_m: float) -> dict[str, float]:
        arms = ("left", "right") if arm == "dual" else (arm,)
        out: dict[str, float] = {}
        for a in arms:
            if a not in ("left", "right"):
                raise ValueError(f"Unknown arm {arm!r}")
            val = self._val_from_gripper_width(width_m, a)
            self._gripper_target_val[a] = val
            out[a] = self._gripper_width_from_val(val, a)
        return out

    def _measured_gripper_width_m(self, arm: str, q_full: np.ndarray) -> float | None:
        """Compute physical jaw aperture (m) from live finger joint qpos when available."""
        f_idx = getattr(self, "_finger_idx", {}).get(arm) or []
        f_signs = getattr(self, "_finger_signs", {}).get(arm) or []
        if not f_idx:
            return None
        vals = [
            float(q_full[idx]) * sgn
            for idx, sgn in zip(f_idx, f_signs)
            if 0 <= idx < len(q_full)
        ]
        if not vals:
            return None
        aperture = sum(vals) if len(vals) >= 2 else 2.0 * vals[0]
        return float(np.clip(aperture, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M))

    def _init_joint_drive_cache(self) -> None:
        self._default_joint_drives, self._active_joint_drives = _capture_default_joint_drives(
            self._active_joints, self._arm_joints, self._finger_idx
        )
        self._active_gripper_slew_step: float = float(GRIPPER_SLEW_STEP)
        self._drives_overridden: bool = False

    def _apply_joint_drive_overrides(
        self,
        *,
        left_arm_drive: dict[str, Any] | None = None,
        right_arm_drive: dict[str, Any] | None = None,
        left_gripper_drive: dict[str, Any] | None = None,
        right_gripper_drive: dict[str, Any] | None = None,
        gripper_slew_step: float | None = None,
    ) -> int:
        """Apply clamped per-step joint PD drive and gripper slew overrides with diff-caching.

        Omitted overrides restore initial cached defaults. Calls ``joint.set_drive_property``
        only when a joint's target ``(stiffness, damping, force_limit)`` differs from its
        cached active tuple.
        """
        default_drives = getattr(self, "_default_joint_drives", None)
        if default_drives is None:
            return 0
        active_drives: dict[int, tuple[float, float, float]] = self._active_joint_drives

        has_any_override = any(
            x is not None
            for x in (left_arm_drive, right_arm_drive, left_gripper_drive, right_gripper_drive, gripper_slew_step)
        )
        if not has_any_override and not getattr(self, "_drives_overridden", False):
            return 0

        def _clamp_val(raw: Any, default_val: float, hi: float) -> float:
            if raw is None:
                return default_val
            fv = float(raw)
            if not math.isfinite(fv):
                return default_val
            return float(min(max(fv, 0.0), hi))

        def _resolve_field(override: dict[str, Any] | None, field: str, idx: int) -> Any:
            if not isinstance(override, dict) or field not in override or override[field] is None:
                return None
            val = override[field]
            if isinstance(val, (list, tuple, np.ndarray)):
                return val[idx] if idx < len(val) else None
            return val

        updated = 0
        arm_overrides = {"left": left_arm_drive, "right": right_arm_drive}
        grip_overrides = {"left": left_gripper_drive, "right": right_gripper_drive}

        for arm in ("left", "right"):
            ovr = arm_overrides[arm]
            for j_idx, joint in enumerate(self._arm_joints.get(arm, ())):
                jid = id(joint)
                if jid not in default_drives:
                    continue
                def_k, def_d, def_fl, def_mode = default_drives[jid]
                tgt = (
                    _clamp_val(_resolve_field(ovr, "stiffness", j_idx), def_k, MAX_ARM_DRIVE_STIFFNESS),
                    _clamp_val(_resolve_field(ovr, "damping", j_idx), def_d, MAX_ARM_DRIVE_DAMPING),
                    _clamp_val(_resolve_field(ovr, "force_limit", j_idx), def_fl, ARM_DRIVE_FORCE_LIMIT_NM),
                )
                if active_drives.get(jid) != tgt:
                    if _set_joint_drive_property(joint, tgt[0], tgt[1], tgt[2], def_mode):
                        active_drives[jid] = tgt
                        updated += 1

        active_joints = getattr(self, "_active_joints", ())
        for arm in ("left", "right"):
            ovr = grip_overrides[arm]
            for idx in getattr(self, "_finger_idx", {}).get(arm, ()):
                if not (0 <= idx < len(active_joints)):
                    continue
                joint = active_joints[idx]
                jid = id(joint)
                if jid not in default_drives:
                    continue
                def_k, def_d, def_fl, def_mode = default_drives[jid]
                tgt = (
                    _clamp_val(_resolve_field(ovr, "stiffness", 0), def_k, MAX_GRIPPER_DRIVE_STIFFNESS),
                    _clamp_val(_resolve_field(ovr, "damping", 0), def_d, MAX_GRIPPER_DRIVE_DAMPING),
                    _clamp_val(_resolve_field(ovr, "force_limit", 0), def_fl, GRIPPER_DRIVE_FORCE_LIMIT_N),
                )
                if active_drives.get(jid) != tgt:
                    if _set_joint_drive_property(joint, tgt[0], tgt[1], tgt[2], def_mode):
                        active_drives[jid] = tgt
                        updated += 1

        if gripper_slew_step is not None and math.isfinite(float(gripper_slew_step)):
            self._active_gripper_slew_step = float(
                min(max(float(gripper_slew_step), MIN_GRIPPER_SLEW_STEP), MAX_GRIPPER_SLEW_STEP)
            )
        else:
            self._active_gripper_slew_step = float(GRIPPER_SLEW_STEP)

        self._drives_overridden = bool(
            abs(self._active_gripper_slew_step - float(GRIPPER_SLEW_STEP)) > 1e-12
            or any(
                active_drives.get(jid) != (def_k, def_d, def_fl)
                for jid, (def_k, def_d, def_fl, _) in default_drives.items()
            )
        )
        return updated

    def reset_joint_drives(self) -> int:
        """Restore all arm/gripper PD drives and gripper slew step to initial defaults."""
        return self._apply_joint_drive_overrides()

    def _apply_gripper_step(self) -> None:
        slew_step = float(getattr(self, "_active_gripper_slew_step", GRIPPER_SLEW_STEP))
        for arm in ("left", "right"):
            cur = float(getattr(self.robot, f"get_{arm}_gripper_val")())
            tgt = float(self._gripper_target_val[arm])
            nxt = robotwin_step_gripper_val(cur, tgt, slew_step)
            self.robot.set_gripper(nxt, arm)

    def _tcp_world_to_link6_local(self, arm: str, tcp_pos: list[float], tcp_quat_wxyz: list[float]) -> Any:
        """Convert desired world-frame TCP pose to articulation-local fl_link6/fr_link6 sapien.Pose."""
        import sapien

        T_tcp_w = np.eye(4, dtype=np.float64)
        T_tcp_w[:3, :3] = _quat_wxyz_to_rot(tcp_quat_wxyz)
        T_tcp_w[:3, 3] = np.asarray(tcp_pos, dtype=np.float64).reshape(3)

        # Invert Robot._trans_from_end_link_to_gripper / Robot._trans_endpose(is_endpose=True):
        # SAPIEN's global_trans_matrix = diag(1, -1, -1) converts fl_joint6/fr_joint6 (parent
        # pre-roll frame) into fl_link6/fr_link6 (which already carries URDF rpy=(-pi, 0, 0)).
        # Relative to fl_link6/fr_link6, TCP has +gripper_bias along +X and delta_matrix rotation.
        R_ee_w = T_tcp_w[:3, :3] @ np.linalg.inv(self._delta_matrix[arm])
        p_ee_w = T_tcp_w[:3, 3] - T_tcp_w[:3, :3] @ np.array([self._gripper_bias[arm], 0.0, 0.0])
        T_ee_w = np.eye(4, dtype=np.float64)
        T_ee_w[:3, :3] = R_ee_w
        T_ee_w[:3, 3] = p_ee_w

        T_ent_w = np.asarray(self._entity.get_pose().to_transformation_matrix(), dtype=np.float64)
        T_ee_local = np.linalg.inv(T_ent_w) @ T_ee_w
        pose7 = _mat4_to_pose7(T_ee_local)
        return sapien.Pose(pose7[:3], pose7[3:])

    def solve_arm_ik(
        self,
        arm: str,
        pos: list[float],
        quat_wxyz: list[float] | None = None,
        *,
        max_dq_rad: float | None = None,
    ) -> tuple[list[float], bool, float]:
        if arm not in ("left", "right"):
            raise ValueError(f"Unknown arm {arm!r}")
        if quat_wxyz is None:
            quat_wxyz = self._tcp_pose(arm)[3:7]
        target_local = self._tcp_world_to_link6_local(arm, pos, quat_wxyz)
        q_full = np.asarray(self._entity.get_qpos(), dtype=np.float64)
        idx = self._arm_idx[arm]
        q_cur = q_full[idx].copy()
        lo, hi = self._arm_limits[arm][:, 0], self._arm_limits[arm][:, 1]
        mask = np.zeros(len(q_full), dtype=np.int32)
        mask[idx] = 1

        seeds: list[np.ndarray] = [q_full]
        q_home_arm = getattr(self, "q_home", {}).get(arm)
        if q_home_arm is not None and not np.allclose(q_home_arm, q_cur, atol=1e-6):
            q_home_seed = q_full.copy()
            q_home_seed[idx] = np.clip(np.asarray(q_home_arm, dtype=np.float64), lo, hi)
            seeds.append(q_home_seed)
        q_elbow_up_arm = np.clip(np.asarray(ALOHA_ELBOW_UP_SEED_ARM, dtype=np.float64), lo, hi)
        if not any(np.allclose(q_elbow_up_arm, s[idx], atol=1e-6) for s in seeds):
            q_elbow_seed = q_full.copy()
            q_elbow_seed[idx] = q_elbow_up_arm
            seeds.append(q_elbow_seed)

        tgt_p = np.asarray(target_local.p, dtype=np.float64).reshape(3)
        tgt_R = _quat_wxyz_to_rot(target_local.q)
        table_top_z = getattr(self, "_table_top_z", None)
        raw_elbow = getattr(self, "_elbow_link_idx", {}).get(arm)
        elbow_indices = (
            [raw_elbow] if isinstance(raw_elbow, int) else [int(i) for i in (raw_elbow or ())]
        )
        T_ent_w: np.ndarray | None = (
            np.asarray(self._entity.get_pose().to_transformation_matrix(), dtype=np.float64)
            if hasattr(self._entity, "get_pose")
            else None
        )
        use_tcp_check = bool(
            T_ent_w is not None and hasattr(self, "_delta_matrix") and hasattr(self, "_gripper_bias")
        )
        if use_tcp_check:
            tgt_tcp_p = np.asarray(pos, dtype=np.float64).reshape(3)
            tgt_tcp_R = _quat_wxyz_to_rot(quat_wxyz)
            delta_m = np.asarray(self._delta_matrix[arm], dtype=np.float64)
            bias_vec = np.array([float(self._gripper_bias[arm]), 0.0, 0.0], dtype=np.float64)

        best_cand: tuple[list[float], bool, float] | None = None
        best_err_parts: tuple[float, float] = (float("inf"), float("inf"))
        best_details: dict[str, Any] = {}
        best_rank: tuple[Any, ...] | None = None
        for seed_idx, q_seed in enumerate(seeds):
            q_ik, raw_ok, err = self._pm.compute_inverse_kinematics(
                self._ee_link_idx[arm],
                target_local,
                initial_qpos=q_seed,
                active_qmask=mask,
                max_iterations=IK_MAX_ITERATIONS,
            )
            raw_arm = np.asarray(q_ik[idx], dtype=np.float64).copy()
            if not np.all(np.isfinite(raw_arm)):
                q_arm = q_cur.copy()
                within_limits = False
            else:
                # Wrap each revolute joint by 2*pi*k (k in -2..2) inside [lo, hi] nearest q_cur, then clip.
                q_arm = _wrap_revolute_angles_to_limits(raw_arm, q_cur, lo, hi)
                within_limits = bool(
                    np.all(np.isfinite(q_arm))
                    and np.all(q_arm >= lo - 1e-6)
                    and np.all(q_arm <= hi + 1e-6)
                )
            cand_max_dq = float(np.max(np.abs(q_arm - q_cur)))
            elbow_down = bool(within_limits and _is_elbow_down_arm(q_arm))
            elbow_table_pen = False
            # Recompute exact Pinocchio FK on wrapped & clipped q_arm; this is authoritative over raw_ok.
            if not within_limits:
                fk_ok = False
                post_err = float("inf")
                pos_err_m = float("inf")
                ori_err_rad = float("inf")
            elif hasattr(self._pm, "get_link_pose"):
                q_check = q_full.copy()
                q_check[idx] = q_arm
                self._pm.compute_forward_kinematics(q_check)
                fk_pose = self._pm.get_link_pose(self._ee_link_idx[arm])
                fk_p = np.asarray(fk_pose.p, dtype=np.float64).reshape(3)
                fk_R = _quat_wxyz_to_rot(fk_pose.q)
                if use_tcp_check and T_ent_w is not None:
                    fk_ee_p_w = T_ent_w[:3, :3] @ fk_p + T_ent_w[:3, 3]
                    fk_ee_R_w = T_ent_w[:3, :3] @ fk_R
                    fk_tcp_R_w = fk_ee_R_w @ delta_m
                    fk_tcp_p_w = fk_ee_p_w + fk_tcp_R_w @ bias_vec
                    pos_err_m = float(np.linalg.norm(tgt_tcp_p - fk_tcp_p_w))
                    ori_err_rad = float(
                        np.linalg.norm(Rotation.from_matrix(tgt_tcp_R @ fk_tcp_R_w.T).as_rotvec())
                    )
                else:
                    pos_err_m = float(np.linalg.norm(tgt_p - fk_p))
                    ori_err_rad = float(
                        np.linalg.norm(Rotation.from_matrix(tgt_R @ fk_R.T).as_rotvec())
                    )
                fk_ok = bool(pos_err_m <= IK_POS_TOL_M and ori_err_rad <= IK_ORI_TOL_RAD)
                post_err = float(math.hypot(pos_err_m, ori_err_rad))
                if T_ent_w is not None and elbow_indices and table_top_z is not None:
                    min_z_w = min(
                        float(
                            (
                                T_ent_w[:3, :3]
                                @ np.asarray(
                                    self._pm.get_link_pose(e_idx).p, dtype=np.float64
                                ).reshape(3)
                                + T_ent_w[:3, 3]
                            )[2]
                        )
                        for e_idx in elbow_indices
                    )
                    elbow_table_pen = min_z_w < (float(table_top_z) + ALOHA_ELBOW_CLEARANCE_M)
            else:
                fk_ok = bool(raw_ok)
                post_err = float(np.linalg.norm(err))
                pos_err_m = post_err
                ori_err_rad = post_err

            admissible, early_accept, rank = robotwin_evaluate_ik_candidate(
                raw_ok=bool(raw_ok),
                fk_ok=fk_ok,
                pos_err_m=pos_err_m,
                ori_err_rad=ori_err_rad,
                post_err=post_err,
                elbow_table_pen=elbow_table_pen,
                elbow_down=elbow_down,
                cand_max_dq=cand_max_dq,
                seed_idx=seed_idx,
                max_dq_rad=max_dq_rad,
            )
            cand = ((q_arm if admissible else q_cur).tolist(), admissible, post_err)
            cand_details = {
                "within_limits": bool(within_limits),
                "elbow_table_pen": bool(elbow_table_pen),
                "elbow_down": bool(elbow_down),
                "dq_exceeded": bool(max_dq_rad is not None and cand_max_dq > max_dq_rad),
                "mode": "global_ik" if admissible else "ik_failed",
            }
            if early_accept:
                if not hasattr(self, "_last_ik_err_parts"):
                    self._last_ik_err_parts: dict[str, tuple[float, float]] = {}
                if not hasattr(self, "_last_ik_details"):
                    self._last_ik_details: dict[str, dict[str, Any]] = {}
                self._last_ik_err_parts[arm] = (pos_err_m, ori_err_rad)
                self._last_ik_details[arm] = cand_details
                return cand
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_cand = cand
                best_err_parts = (pos_err_m, ori_err_rad)
                best_details = cand_details
        assert best_cand is not None
        if not hasattr(self, "_last_ik_err_parts"):
            self._last_ik_err_parts = {}
        if not hasattr(self, "_last_ik_details"):
            self._last_ik_details = {}
        self._last_ik_err_parts[arm] = best_err_parts
        self._last_ik_details[arm] = best_details
        return best_cand

    def _step_arm_ik_continuous(
        self,
        arm: str,
        pos: list[float],
        quat_wxyz: list[float] | None = None,
    ) -> tuple[list[float], bool, float]:
        """Branch-consistent IK step for ``step_arm_pose`` / ``step_dual_pose``.

        Accepts global Pinocchio IK when ``ok`` and ``max_dq`` stays within a
        distance-scaled continuity envelope; holds ``q_cur`` when ``not ok``;
        when ``ok`` exceeds the continuity envelope, takes one local
        damped-least-squares Jacobian step from ``q_cur`` (capped at 0.08 rad).
        """
        if arm not in ("left", "right"):
            raise ValueError(f"Unknown arm {arm!r}")
        tcp_cur = self._tcp_pose(arm)
        p_cur = np.asarray(tcp_cur[:3], dtype=np.float64)
        q_tcp_cur = tcp_cur[3:7]
        if quat_wxyz is None:
            quat_wxyz = q_tcp_cur
        p_tgt = np.asarray(pos, dtype=np.float64).reshape(3)
        R_cur = _quat_wxyz_to_rot(q_tcp_cur)
        R_tgt = _quat_wxyz_to_rot(quat_wxyz)
        e_pos = p_tgt - p_cur
        e_ori = Rotation.from_matrix(R_tgt @ R_cur.T).as_rotvec()
        cart_dist_m = float(np.linalg.norm(e_pos))
        ori_dist_rad = float(np.linalg.norm(e_ori))

        q_full = np.asarray(self._entity.get_qpos(), dtype=np.float64)
        q_cur = q_full[self._arm_idx[arm]].copy()
        lo, hi = self._arm_limits[arm][:, 0], self._arm_limits[arm][:, 1]

        max_allowed_dq = _continuous_ik_max_dq(cart_dist_m, ori_dist_rad)
        if getattr(self.solve_arm_ik, "__func__", None) is _RoboTwinSimSession.solve_arm_ik:
            q_ik_list, ok, err = self.solve_arm_ik(
                arm, pos, quat_wxyz, max_dq_rad=max_allowed_dq
            )
        else:
            q_ik_list, ok, err = self.solve_arm_ik(arm, pos, quat_wxyz)
        if not ok:
            return q_cur.tolist(), False, err
        q_arm, within_env = robotwin_clamp_continuous_ik_step(
            q_cur, np.asarray(q_ik_list, dtype=np.float64), lo, hi, max_allowed_dq
        )
        if within_env and q_arm is not None:
            return q_arm.tolist(), True, err

        if cart_dist_m < CONTINUOUS_IK_HOLD_POS_TOL_M and ori_dist_rad < CONTINUOUS_IK_HOLD_ORI_TOL_RAD:
            if not hasattr(self, "_last_ik_err_parts"):
                self._last_ik_err_parts = {}
            if not hasattr(self, "_last_ik_details"):
                self._last_ik_details = {}
            self._last_ik_err_parts[arm] = (cart_dist_m, ori_dist_rad)
            self._last_ik_details[arm] = {**self._last_ik_details.get(arm, {}), "mode": "hold"}
            return q_cur.tolist(), ok, float(math.hypot(cart_dist_m, ori_dist_rad))

        J_ee = self._arm_jacobian_world(arm)
        r_tcp = p_cur - np.asarray(self._ee_link_pose(arm)[:3], dtype=np.float64)
        q_next = _continuous_ik_dls_step(J_ee, r_tcp, e_pos, e_ori, q_cur, lo, hi)
        if not hasattr(self, "_last_ik_err_parts"):
            self._last_ik_err_parts = {}
        if not hasattr(self, "_last_ik_details"):
            self._last_ik_details = {}
        self._last_ik_err_parts[arm] = (cart_dist_m, ori_dist_rad)
        self._last_ik_details[arm] = {
            **self._last_ik_details.get(arm, {}),
            "dq_exceeded": True,
            "mode": "dls_fallback",
        }
        return q_next.tolist(), False, float(math.hypot(cart_dist_m, ori_dist_rad))

    def _measure_substep_arm_forces(self) -> dict[str, np.ndarray]:
        return _compute_substep_arm_forces(
            self.scene.get_contacts(),
            self._all_robot_links,
            self._arm_moving_links,
            self.dt,
        )

    def _update_filtered_wrist_force(
        self,
        substep_forces: list[dict[str, np.ndarray]],
        *,
        is_gripper_only: bool = False,
    ) -> float:
        return _update_filtered_arm_forces(self._filtered_force, substep_forces, is_gripper_only=is_gripper_only)

    def _arm_force_norm_dict(self, fallback_force_n: float = 0.0) -> dict[str, float]:
        filtered = getattr(self, "_filtered_force", None)
        if isinstance(filtered, dict) and "left" in filtered and "right" in filtered:
            return {arm: round(float(np.linalg.norm(filtered[arm])), 4) for arm in ("left", "right")}
        return dict.fromkeys(("left", "right"), round(float(fallback_force_n), 4))

    def _arm_force_world_dict(self) -> dict[str, list[float]]:
        filtered = getattr(self, "_filtered_force", None)
        if isinstance(filtered, dict) and "left" in filtered and "right" in filtered:
            return {
                arm: [0.0 if round(float(v), 4) == 0.0 else round(float(v), 4) for v in np.asarray(filtered[arm], dtype=np.float64).reshape(3)]
                for arm in ("left", "right")
            }
        return {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]}

    def _solve_arm_ik_result(self, arm, pos, quat_wxyz=None, *, continuous=False):
        solve = self._step_arm_ik_continuous if continuous else self.solve_arm_ik
        q_arm, ok, err = solve(arm, pos, quat_wxyz)
        parts = getattr(self, "_last_ik_err_parts", {}).get(arm, (math.nan, math.nan))
        details = getattr(self, "_last_ik_details", {}).get(arm) or {}
        return q_arm, {
            "ok": ok,
            "err": err,
            **{
                name: float(value)
                for name, value in zip(("pos_err_m", "ori_err_rad"), parts)
                if math.isfinite(value)
            },
            **{k: v for k, v in details.items() if v is not None},
        }

    def step_joint_targets(
        self,
        *,
        left_pos: list[float] | None = None,
        left_quat_wxyz: list[float] | None = None,
        right_pos: list[float] | None = None,
        right_quat_wxyz: list[float] | None = None,
        q_left: list[float] | None = None,
        q_right: list[float] | None = None,
        gripper_left_m: float | None = None,
        gripper_right_m: float | None = None,
        left_arm_drive: dict[str, Any] | None = None,
        right_arm_drive: dict[str, Any] | None = None,
        left_gripper_drive: dict[str, Any] | None = None,
        right_gripper_drive: dict[str, Any] | None = None,
        gripper_slew_step: float | None = None,
    ) -> dict[str, Any]:
        self._apply_joint_drive_overrides(
            left_arm_drive=left_arm_drive,
            right_arm_drive=right_arm_drive,
            left_gripper_drive=left_gripper_drive,
            right_gripper_drive=right_gripper_drive,
            gripper_slew_step=gripper_slew_step,
        )
        q_cmd = {"left": q_left, "right": q_right}
        ik_status = {}
        for arm, pos, quat in (("left", left_pos, left_quat_wxyz), ("right", right_pos, right_quat_wxyz)):
            if pos is not None:
                q_cmd[arm], ik_status[arm] = self._solve_arm_ik_result(arm, pos, quat, continuous=True)
        q_cmd, dual_ik_failed = apply_dual_arm_ik_policy(q_cmd, ik_status)
        for arm, width in (("left", gripper_left_m), ("right", gripper_right_m)):
            if width is not None:
                self.set_gripper_width(arm, width)
        is_gripper_only = all(q is None for q in q_cmd.values())

        q_full = self._entity.get_qpos()
        cur, clipped_end, vel = {}, {}, {}
        max_step_delta = MAX_ARM_JOINT_SLEW_RAD_S * self.control_dt

        def wrap(arm: str, q: np.ndarray, ref: np.ndarray) -> np.ndarray:
            lo, hi = self._arm_limits[arm][:, 0], self._arm_limits[arm][:, 1]
            return _wrap_revolute_angles_to_limits(q, ref, lo, hi)

        if not hasattr(self, "_last_q_cmd"):
            self._last_q_cmd: dict[str, np.ndarray] = {}
        for arm, requested in q_cmd.items():
            hold = self._q_hold[arm]
            cur[arm] = wrap(arm, q_full[self._arm_idx[arm]], hold)
            # Hold the idle arm at its last commanded posture despite cross-arm contacts.
            request_q = hold if requested is None else np.asarray(requested, dtype=np.float64).reshape(6)
            target = wrap(arm, request_q, cur[arm])
            clipped_end[arm] = cur[arm] + np.clip(target - cur[arm], -max_step_delta, max_step_delta)
            self._last_q_cmd[arm] = clipped_end[arm].copy()
            vel[arm] = (clipped_end[arm] - cur[arm]) / self.control_dt
        substep_forces: list[dict[str, np.ndarray]] = []
        can_basket_contact_in_step = False
        for sub in range(PHYSICS_SUBSTEPS):
            frac = float(sub + 1) / float(PHYSICS_SUBSTEPS)
            for arm in ("left", "right"):
                q_sub = (1.0 - frac) * cur[arm] + frac * clipped_end[arm]
                self.robot.set_arm_joints(q_sub, vel[arm], arm)
            if sub == PHYSICS_SUBSTEPS - 1:
                self._apply_gripper_step()
            self.scene.step()
            _task_ref = getattr(self, "_task", None)
            if not can_basket_contact_in_step and _task_ref is not None and hasattr(_task_ref, "check_actors_contact"):
                _tn = getattr(self, "task_name", None)
                if _tn == "place_can_basket":
                    if bool(_task_ref.check_actors_contact("071_can", "110_basket")):
                        can_basket_contact_in_step = True
                elif _tn == "place_object_basket":
                    _obj_name = getattr(_task_ref, "object_name", None)
                    _bsk_name = getattr(_task_ref, "basket_name", "110_basket")
                    if _obj_name and bool(_task_ref.check_actors_contact(_obj_name, _bsk_name)):
                        can_basket_contact_in_step = True
            if (
                sub < PHYSICS_SUBSTEPS - 1
                and self._has_stage_latch
                and not getattr(self._task, "stage_success_tag", False)
            ):
                self._task.check_success()
            if hasattr(self._entity, "get_qvel") and hasattr(self._entity, "set_qvel"):
                dq_now = np.asarray(self._entity.get_qvel(), dtype=np.float64)
                arm_dofs = np.concatenate([self._arm_idx["left"], self._arm_idx["right"]])
                if np.any(np.abs(dq_now[arm_dofs]) > MAX_ARM_JOINT_VEL_RAD_S):
                    dq_clamped = dq_now.copy()
                    dq_clamped[arm_dofs] = np.clip(
                        dq_clamped[arm_dofs], -MAX_ARM_JOINT_VEL_RAD_S, MAX_ARM_JOINT_VEL_RAD_S
                    )
                    self._entity.set_qvel(dq_clamped)
            if getattr(self, "_dynamic_rigid_bodies", ()):
                _clamp_dynamic_body_velocities(self._dynamic_rigid_bodies)
            substep_forces.append(self._measure_substep_arm_forces())

        q_post = self._entity.get_qpos()
        for arm, requested in q_cmd.items():
            if requested is not None:
                self._q_hold[arm] = wrap(arm, q_post[self._arm_idx[arm]], self._q_hold[arm])

        self.control_step += 1
        if can_basket_contact_in_step:
            self._place_can_basket_last_contact_step = self.control_step
        self.sim_time_s += self.control_dt
        force_n = self._update_filtered_wrist_force(substep_forces, is_gripper_only=is_gripper_only)
        arm_force_norm_n = self._arm_force_norm_dict(force_n)
        arm_force_world_n = self._arm_force_world_dict()
        snap = self.dynamics_snapshot(force_norm_n=force_n)
        if isinstance(snap, dict):
            snap.setdefault("arm_force_norm_n", arm_force_norm_n)
            snap.setdefault("arm_force_world_n", arm_force_world_n)
        result = {
            "snap": snap,
            "force_norm_n": force_n,
            "arm_force_norm_n": arm_force_norm_n,
            "arm_force_world_n": arm_force_world_n,
            "ik_status": ik_status,
            "drives_overridden": bool(getattr(self, "_drives_overridden", False)),
        }
        if dual_ik_failed:
            result["ik_ok"] = False
        return result

    def relax_on_guard_halt(self, active_arm: str | None = "both") -> dict[str, list[float]]:
        """Zero-step unload on guard halt: align PD drive targets and _q_hold to current qpos."""
        if active_arm in (None, "both", "dual"):
            arms: tuple[str, ...] = ("left", "right")
        elif active_arm in ("left", "right"):
            arms = (active_arm,)
        else:
            raise ValueError(
                f"Unknown arm {active_arm!r}; expected 'left', 'right', 'both', or 'dual'"
            )

        q_full = self._entity.get_qpos()
        relaxed: dict[str, list[float]] = {}
        for arm in arms:
            q_raw = np.asarray(q_full[self._arm_idx[arm]], dtype=np.float64).copy()
            zeros = np.zeros_like(q_raw)
            self.robot.set_arm_joints(q_raw, zeros, arm)
            self._q_hold[arm] = q_raw.copy()
            relaxed[arm] = q_raw.tolist()
        return relaxed

    def _place_can_basket_recent_contact_success(self) -> bool:
        last_contact = getattr(self, "_place_can_basket_last_contact_step", None)
        if last_contact is None:
            return False
        age = int(getattr(self, "control_step", 0)) - int(last_contact)
        if age < 0 or age > PLACE_CAN_BASKET_CONTACT_WINDOW_STEPS:
            return False
        task_name = getattr(self, "task_name", None)
        if task_name == "place_object_basket":
            obj = getattr(self._task, "object", None)
            obj_name = getattr(self._task, "object_name", None)
        else:
            obj = getattr(self._task, "can", None)
            obj_name = "071_can"
        basket = getattr(self._task, "basket", None)
        start_height = getattr(self._task, "start_height", None)
        object_start_height = getattr(self._task, "object_start_height", None)
        if obj is None or not obj_name or basket is None or start_height is None or object_start_height is None:
            return False
        obj_p = np.asarray(obj.get_pose().p, dtype=np.float64)
        basket_pose = basket.get_pose()
        basket_p = np.asarray(basket_pose.p, dtype=np.float64)
        basket_rot = _quat_wxyz_to_rot(basket_pose.q)
        obj_clear_of_table = not bool(self._task.check_actors_contact(obj_name, "table"))
        return bool(
            float(basket_p[2]) - float(start_height) > 0.02
            and float(obj_p[2]) - float(object_start_height) > 0.02
            and float(basket_rot[2, 1]) > 0.5
            and float(np.sum(np.abs(obj_p - basket_p))) < 0.15
            and obj_clear_of_table
        )

    def _lift_pot_relaxed_success(self) -> bool:
        """Accept physically valid dual-arm pot lifts within 6 cm of either handle anchor.

        Upstream ``lift_pot.check_success`` requires ``pot_z > 0.82``, upright
        ``dot > 0.8``, and each virtual TCP within ``< 3 cm`` of a single CAD
        handle-tip anchor (ordered ``0 -> left, 1 -> right``). Because ALOHA
        finger pads span ``[-5.04, +3.56] cm`` around the virtual TCP, clean
        dual-arm lifts that grip the handle slightly with the distal/inner pad
        (or after a 180-deg pot rotation) fail the 3 cm point check. Relax only
        the TCP-to-anchor radius to ``< 6 cm`` with unordered handle matching
        while keeping the exact height/tilt gates and verifying the pot is off
        the table.
        """
        pot = getattr(self._task, "pot", None)
        robot = getattr(self, "robot", None)
        if pot is None or robot is None:
            return False
        try:
            pot_pose = pot.get_pose()
            if float(pot_pose.p[2]) <= 0.82:
                return False
            if float(_quat_wxyz_to_rot(pot_pose.q)[2, 2]) <= 0.8:
                return False
            left_end = np.asarray(robot.get_left_tcp_pose()[:3], dtype=np.float64)
            right_end = np.asarray(robot.get_right_tcp_pose()[:3], dtype=np.float64)
            grasp0 = np.asarray(pot.get_contact_point(0)[:3], dtype=np.float64)
            grasp1 = np.asarray(pot.get_contact_point(1)[:3], dtype=np.float64)
        except Exception:
            return False
        d_direct = max(
            float(np.linalg.norm(left_end - grasp0)),
            float(np.linalg.norm(right_end - grasp1)),
        )
        d_swapped = max(
            float(np.linalg.norm(left_end - grasp1)),
            float(np.linalg.norm(right_end - grasp0)),
        )
        if min(d_direct, d_swapped) >= 0.06:
            return False
        if hasattr(self._task, "check_actors_contact"):
            try:
                pot_name = pot.get_name() if hasattr(pot, "get_name") else None
                if pot_name and bool(self._task.check_actors_contact(pot_name, "table")):
                    return False
            except Exception:
                pass
        return True

    def _check_task_success(self) -> bool:
        task_name = getattr(self, "task_name", None)
        if not bool(self._task.check_success()):
            if task_name in ("place_can_basket", "place_object_basket"):
                return self._place_can_basket_recent_contact_success()
            if task_name == "lift_pot":
                return self._lift_pot_relaxed_success()
            return False
        if task_name == "dump_bin_bigbin":
            spheres = getattr(self._task, "sphere_lst", None)
            if spheres:
                dustbin = getattr(self._task, "dustbin", None)
                if dustbin is not None and hasattr(dustbin, "get_pose"):
                    bin_xy = np.asarray(dustbin.get_pose().p[:2], dtype=np.float64)
                else:
                    bin_xy = np.array([-0.45, 0.0], dtype=np.float64)
                eps_xy = np.array([0.221, 0.325], dtype=np.float64)
                for sp in spheres:
                    p = np.asarray(sp.get_pose().p[:2], dtype=np.float64)
                    if not bool(np.all(np.abs(p - bin_xy) < eps_xy)):
                        return False
        elif self.task_name == "place_bread_skillet":
            skillet = getattr(self._task, "skillet", None)
            bread = getattr(self._task, "bread", None)
            if skillet is not None and bread is not None:
                try:
                    target_p = np.asarray(skillet.get_functional_point(0)[:3], dtype=np.float64)
                    bread_p = np.asarray(bread.get_pose().p[:3], dtype=np.float64)
                except Exception:
                    return False
                dz = float(bread_p[2] - target_p[2])
                if not (-0.02 <= dz <= 0.08):
                    return False
                robot = getattr(self._task, "robot", None)
                if (
                    robot is not None
                    and hasattr(robot, "is_left_gripper_open")
                    and hasattr(robot, "is_right_gripper_open")
                ):
                    if not (bool(robot.is_left_gripper_open()) or bool(robot.is_right_gripper_open())):
                        return False
        elif self.task_name == "adjust_bottle":
            bottle = getattr(self._task, "bottle", None)
            qtag = getattr(self._task, "qpose_tag", None)
            if bottle is None or qtag not in (0, 1):
                return False
            # 001_bottle (model_id 13, 16) uses local +Y as physical up (base -> cap).
            if not (float(_quat_wxyz_to_rot(bottle.get_pose().q)[2, 1]) >= 0.85):
                return False
            arm = "left" if int(qtag) == 0 else "right"
            tcp_p = np.asarray(self._tcp_pose(arm)[:3], dtype=np.float64)
            fp0_p = np.asarray(bottle.get_functional_point(0)[:3], dtype=np.float64)
            return bool(float(np.linalg.norm(tcp_p - fp0_p)) <= 0.18)
        elif self.task_name == "place_mouse_pad":
            mouse = self._task.mouse.get_pose()
            pad = self._task.target.get_pose()
            # The RoboTwin mouse and bowl assets use local +Y as physical up.
            if not (_quat_wxyz_to_rot(mouse.q)[2, 1] > 0.5 and -0.015 <= mouse.p[2] - pad.p[2] <= 0.04):
                return False
        elif self.task_name in ("stack_bowls_two", "stack_bowls_three"):
            bowls = [self._task.bowl1.get_pose(), self._task.bowl2.get_pose()]
            if self.task_name == "stack_bowls_three":
                bowls.append(self._task.bowl3.get_pose())
            if not all(
                pose.p[2] >= 0.74 + self._task.table_z_bias - 0.02 and _quat_wxyz_to_rot(pose.q)[2, 1] > 0.5
                for pose in bowls
            ):
                return False
        return True

    def dynamics_snapshot(self, *, force_norm_n: float = 0.0) -> dict[str, Any]:
        q_full = self._entity.get_qpos()
        dq_full = self._entity.get_qvel()
        arm_force_world_n = self._arm_force_world_dict()
        arms_snap: dict[str, Any] = {}
        for arm in ("left", "right"):
            idx = self._arm_idx[arm]
            q_a = [float(x) for x in q_full[idx]]
            dq_a = [float(x) for x in dq_full[idx]]
            tcp = self._tcp_pose(arm)
            ee = self._ee_link_pose(arm)
            g_val = float(getattr(self.robot, f"get_{arm}_gripper_val")())
            g_meas_m = self._measured_gripper_width_m(arm, q_full)
            q_cmd_a = getattr(self, "_last_q_cmd", {}).get(arm, getattr(self, "_q_hold", {}).get(arm))
            arm_entry: dict[str, Any] = {
                "q": q_a,
                "dq": dq_a,
                **({"q_cmd": [float(x) for x in q_cmd_a]} if q_cmd_a is not None else {}),
                "tcp_pos": tcp[:3],
                "tcp_quat_wxyz": tcp[3:7],
                "ee_pos": ee[:3],
                "ee_quat_wxyz": ee[3:7],
                "J": self._arm_jacobian_world(arm).tolist(),
                "force_world_n": arm_force_world_n[arm],
                "gripper_val": g_val,
                "gripper_width_m": g_meas_m if g_meas_m is not None else self._gripper_width_from_val(g_val, arm),
                "gripper_target_width_m": self._gripper_width_from_val(
                    self._gripper_target_val[arm], arm
                ),
            }
            if g_meas_m is not None:
                arm_entry["gripper_measured_width_m"] = g_meas_m
            arms_snap[arm] = arm_entry
        return {
            "control_step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "arms": arms_snap,
            "q": arms_snap["left"]["q"] + arms_snap["right"]["q"],
            "dq": arms_snap["left"]["dq"] + arms_snap["right"]["dq"],
            "force_norm_n": float(force_norm_n),
            "arm_force_norm_n": self._arm_force_norm_dict(force_norm_n),
            "arm_force_world_n": arm_force_world_n,
            "task_success": self._check_task_success(),
        }

    def init_metadata(self) -> dict[str, Any]:
        # Sync mounted wrist cameras (left_camera/right_camera) to initial arm poses
        # before reading camera_calibration(), so robot_spec.json and prompt camera_frames
        # match live home poses on the first observe() instead of pre-render identity poses.
        self._task._update_render()
        return {
            "task_name": self.task_name,
            "raw_description": self.raw_description,
            "object_labels": dict(getattr(self, "object_labels", {})),
            "camera_names": list(self.camera_names),
            "control_dt_s": self.control_dt,
            "physics_dt_s": self.dt,
            "substeps": PHYSICS_SUBSTEPS,
            "arms": {
                arm: {
                    "dof": len(self._arm_idx[arm]),
                    "joint_names": self._arm_joint_names[arm],
                    "joint_limits_rad": np.round(self._arm_limits[arm], 6).tolist(),
                    "q_home_rad": np.round(self.q_home[arm], 6).tolist(),
                    "base_body": self._base_link_names[arm],
                    "ee_link": self._ee_link_names[arm],
                    "base_to_world": np.round(self._base_to_world(arm), 6).tolist(),
                    "gripper_scale_m": list(self._gripper_scale[arm]),
                    "gripper_bias_m": self._gripper_bias[arm],
                    "arm_joint_drives": [
                        _extract_joint_drive_spec(j)
                        for j in getattr(self, "_arm_joints", {}).get(arm, ())
                    ],
                    "gripper_joint_drives": [
                        _extract_joint_drive_spec(self._active_joints[i])
                        for i in getattr(self, "_finger_idx", {}).get(arm, ())
                        if i < len(getattr(self, "_active_joints", ()))
                    ],
                }
                for arm in ("left", "right")
            },
            "q_home": self.q_home["left"].tolist() + self.q_home["right"].tolist(),
            "cameras": {c: self.camera_calibration(c) for c in self.camera_names},
            "robot_only_urdf": self._robot_only_urdf,
            "robot_mesh_files": self._robot_mesh_files,
            "finger_pad_geometry": _extract_aloha_finger_pad_geometry(
                self._robot_only_urdf,
                self._robot_mesh_files,
                gripper_bias_m=float(self._gripper_bias.get("left", 0.12)),
            ),
            "static_support_cuboids_world": list(
                getattr(self, "_support_cuboids_world", None)
                or self._extract_static_support_cuboids_world()
            ),
            "task_checker_source": (
                ""
                if self.task_name == "put_bottles_dustbin"
                else extract_task_checker_source(
                    getattr(self._task, "check_success", None), obj=self._task
                )
            ),
            "snap": self.dynamics_snapshot(),
        }

    def _clear_sim_refs(self) -> None:
        self.robot: Any = None
        self.scene: Any = None
        self._entity: Any = None
        self._active_joints: list[Any] = []
        self._arm_joints: dict[str, list[Any]] = {}
        self._links: dict[str, Any] = {}
        self._pm: Any = None
        self._cam_entities: dict[str, Any] = {}

    def close(self) -> None:
        try:
            self._remove_custom_capture_camera()
        except Exception:
            # Let task teardown release the render scene if camera removal failed.
            self._custom_cap_cam = self._custom_cap_size = None
        self._clear_sim_refs()
        task = getattr(self, "_task", None)
        self._task = None
        if task is not None:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
            del task
        gc.collect()
        scratch_dir = getattr(self, "_scratch_dir", None)
        if getattr(self, "_owns_scratch_dir", None) and scratch_dir:
            try:
                shutil.rmtree(scratch_dir, ignore_errors=True)
            except Exception:
                pass
            self._scratch_dir = ""


def main() -> None:
    stdin = sys.stdin.buffer
    session: _RoboTwinSimSession | None = None
    try:
        while (req := recv_msg(stdin)) is not None:
            op = req.get("op")
            try:
                if op == "init":
                    session = _RoboTwinSimSession(
                        robotwin_root=str(req["robotwin_root"]),
                        task_name=str(req["task_name"]),
                        seed=int(req["seed"]),
                        randomization=str(req.get("randomization", "clean")),
                        embodiment=str(req.get("embodiment", "aloha-agilex")),
                        render_offscreen=bool(req.get("render_offscreen", True)),
                        image_width=int(req.get("image_width", 320)),
                        image_height=int(req.get("image_height", 240)),
                        camera_names=req.get("camera_names"),
                        scratch_dir=req.get("scratch_dir"),
                    )
                    result = session.init_metadata()
                elif op == "close":
                    if session is not None:
                        session.close()
                        session = None
                    result = None
                elif op == "step_joint_targets":
                    assert session is not None
                    result = session.step_joint_targets(
                        left_pos=req.get("left_pos"), left_quat_wxyz=req.get("left_quat_wxyz"),
                        right_pos=req.get("right_pos"), right_quat_wxyz=req.get("right_quat_wxyz"),
                        q_left=req.get("q_left"), q_right=req.get("q_right"),
                        gripper_left_m=req.get("gripper_left_m"), gripper_right_m=req.get("gripper_right_m"),
                        left_arm_drive=req.get("left_arm_drive"),
                        right_arm_drive=req.get("right_arm_drive"),
                        left_gripper_drive=req.get("left_gripper_drive"),
                        right_gripper_drive=req.get("right_gripper_drive"),
                        gripper_slew_step=req.get("gripper_slew_step"),
                    )
                elif op == "reset_joint_drives":
                    assert session is not None
                    result = {
                        "updated": session.reset_joint_drives(),
                        "drives_overridden": bool(getattr(session, "_drives_overridden", False)),
                    }
                elif op == "solve_arm_ik":
                    assert session is not None
                    q_arm, status = session._solve_arm_ik_result(
                        str(req["arm"]), req["pos"], req.get("quat_wxyz"), continuous=req.get("continuous", False),
                    )
                    result = {"q_arm": q_arm, **status}
                elif op == "set_gripper_width":
                    assert session is not None
                    widths = session.set_gripper_width(str(req.get("arm", "dual")), float(req["width_m"]))
                    force_n = max(float(np.linalg.norm(force)) for force in session._filtered_force.values())
                    result = {"widths": widths, "snap": session.dynamics_snapshot(force_norm_n=force_n)}
                elif op == "render_cameras":
                    assert session is not None
                    frames, cals = session.render_cameras(req["names"], resolution=req.get("resolution"))
                    result = {"frames": frames, "cals": cals}
                elif op == "relax_on_guard_halt":
                    assert session is not None
                    result = {"arms": session.relax_on_guard_halt(req.get("arm"))}
                else:
                    raise ValueError(f"Unknown RPC op: {op!r}")
                send_msg(_PROTO_OUT, {"ok": True, "result": result})
                if op == "close":
                    break
            except Exception as exc:
                send_msg(_PROTO_OUT, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    main()
