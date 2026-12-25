"""Embodiment models, configuration export, geometry, and alignment for cuRobo."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import logging
import math
import os
import threading
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

logger = logging.getLogger("eta_runtime.control_v1.curobo_bridge")


# Exact verified hand -> tool_frame fixed transforms [x, y, z, qw, qx, qy, qz]
PANDA_HAND_TO_GRIP_SITE_TRANSFORM: tuple[float, ...] = (
    0.0,
    0.0,
    0.0965,
    0.707107,
    0.0,
    0.0,
    -0.707107,
)
# Verified against ObstacleWipeEnv gripper0_right_grip_site (<0.1 mm, <0.05 deg)
PANDA_HAND_TO_WIPER_TIP_TRANSFORM: tuple[float, ...] = (
    0.0,
    0.0,
    0.0295,
    0.707107,
    0.0,
    0.0,
    -0.707107,
)
# Standard Franka Panda flange/TCP offset along +Z (unverified against live CALVIN LongerFinger until tested)
PANDA_HAND_TO_CALVIN_TCP_APPROX: tuple[float, ...] = (
    0.0,
    0.0,
    0.1034,
    1.0,
    0.0,
    0.0,
    0.0,
)
# Verified against live VLABench MuJoCo franka/hand -> franka/end_effector (<0.001 mm, <0.001 deg)
PANDA_HAND_TO_VLABENCH_EE_TRANSFORM: tuple[float, ...] = (
    0.0,
    0.0,
    0.093,
    1.0,
    0.0,
    0.0,
    0.0,
)
PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM: tuple[float, ...] = (
    0.0,
    0.0,
    0.1034,
    1.0,
    0.0,
    0.0,
    0.0,
)
# Verified against RoboTwin ALOHA-AgileX Robot._trans_endpose(is_endpose=True) and
# Robot._trans_from_end_link_to_gripper: SAPIEN's global_trans_matrix = diag(1, -1, -1)
# maps fl_joint6/fr_joint6 (parent fl_link5 pre-roll frame) onto fl_link6/fr_link6, whose
# URDF joint origin already applies rpy=(-pi, 0, 0). Relative to fl_link6/fr_link6, the TCP
# frame is +0.12 m along +X with identity orientation (delta_matrix = I_3, quat_wxyz = [1, 0, 0, 0]).
ALOHA_AGILEX_LINK6_TO_TCP_TRANSFORM: tuple[float, ...] = (
    0.12,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
)

DEFAULT_URDF_CACHE_DIR = Path("/tmp/eta_curobo_urdfs")
DEFAULT_PANDA_JOINT_NAMES: tuple[str, ...] = tuple(f"panda_joint{i}" for i in range(1, 8))
DEFAULT_PANDA_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)
DEFAULT_PANDA_Q_HOME: tuple[float, ...] = (0.0, -0.35, 0.0, -2.25, 0.0, 1.9, 0.785)

MAX_CUROBO_WAYPOINTS = 64
MAX_CUROBO_WAYPOINTS_LEAN = 256
MAX_CUROBO_OBSTACLES = 256
# Reserve headroom above MAX_CUROBO_OBSTACLES for auto-appended static support cuboids + dummy sentinel.
CUROBO_WORLD_CUBOID_CACHE_CAPACITY = MAX_CUROBO_OBSTACLES + 64
DEFAULT_COLLISION_MARGIN_M = 0.005

_ERROR_COUNTERS_LOCK = threading.Lock()
_ERROR_COUNTERS: dict[str, int] = {}


def _record_curobo_error(
    category: str,
    msg: str,
    exc: BaseException | None = None,
    *,
    level: int = logging.WARNING,
) -> None:
    with _ERROR_COUNTERS_LOCK:
        _ERROR_COUNTERS[category] = _ERROR_COUNTERS.get(category, 0) + 1
    if exc is not None:
        logger.log(level, "%s (%s: %s)", msg, type(exc).__name__, exc)
    else:
        logger.log(level, "%s", msg)


def get_curobo_error_counters() -> dict[str, int]:
    """Return a snapshot of structured infra/RPC error counters recorded by ``curobo_bridge``."""
    with _ERROR_COUNTERS_LOCK:
        return dict(_ERROR_COUNTERS)


# SE(3) World <-> Base & Cuboid Geometry Utilities
# ---------------------------------------------------------------------------


def normalize_quat_wxyz(quat_wxyz: list[float] | np.ndarray | tuple[float, ...]) -> np.ndarray:
    """Normalize a [w, x, y, z] quaternion with zero-norm protection."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError(f"Invalid quaternion norm for {quat_wxyz!r}")
    return q / n


def quat_wxyz_to_matrix(quat_wxyz: list[float] | np.ndarray | tuple[float, ...]) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = normalize_quat_wxyz(quat_wxyz)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical unit quaternion [w, x, y, z] (w >= 0)."""
    q_xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64).reshape(3, 3)).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q_wxyz[0] < 0.0:
        q_wxyz = -q_wxyz
    return q_wxyz


def mat4_from_pos_quat_wxyz(
    pos: list[float] | np.ndarray | tuple[float, ...],
    quat_wxyz: list[float] | np.ndarray | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Build a 4x4 SE(3) matrix from position [x,y,z] and quaternion [w,x,y,z]."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    if quat_wxyz is not None:
        T[:3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    return T


def pos_quat_wxyz_from_mat4(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (pos[3], quat_wxyz[4]) from a 4x4 SE(3) matrix."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return T_arr[:3, 3].copy(), matrix_to_quat_wxyz(T_arr[:3, :3])


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Compute exact closed-form SE(3) inverse."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R_t = T_arr[:3, :3].T
    t = T_arr[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R_t
    T_inv[:3, 3] = -R_t @ t
    return T_inv


def orientation_error_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic SO(3) angle (radians) between two 3x3 rotation matrices."""
    R_err = np.asarray(R_b, dtype=np.float64) @ np.asarray(R_a, dtype=np.float64).T
    return float(np.linalg.norm(Rotation.from_matrix(R_err).as_rotvec()))


def pose_world_to_base(
    pos_w: list[float] | np.ndarray,
    quat_wxyz_w: list[float] | np.ndarray | None,
    base_to_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform world-frame SE(3) pose to robot-base frame using full 4x4 base_to_world."""
    q_in = quat_wxyz_w if quat_wxyz_w is not None else [1.0, 0.0, 0.0, 0.0]
    T_w_tool = mat4_from_pos_quat_wxyz(pos_w, q_in)
    T_b_w = invert_se3(base_to_world)
    return pos_quat_wxyz_from_mat4(T_b_w @ T_w_tool)


def pose_base_to_world(
    pos_b: list[float] | np.ndarray,
    quat_wxyz_b: list[float] | np.ndarray | None,
    base_to_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform robot-base SE(3) pose to world frame using full 4x4 base_to_world."""
    q_in = quat_wxyz_b if quat_wxyz_b is not None else [1.0, 0.0, 0.0, 0.0]
    T_b_tool = mat4_from_pos_quat_wxyz(pos_b, q_in)
    T_w_b = np.asarray(base_to_world, dtype=np.float64).reshape(4, 4)
    return pos_quat_wxyz_from_mat4(T_w_b @ T_b_tool)


def cuboid_world_to_base(
    center_w: list[float] | np.ndarray,
    dims_m: list[float] | np.ndarray,
    quat_wxyz_w: list[float] | np.ndarray | None,
    base_to_world: np.ndarray,
    *,
    margin_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform a world-frame cuboid (OBB) into robot-base frame with optional margin inflation.

    Returns ``(center_base[3], inflated_dims[3], quat_wxyz_base[4])`` representing the exact
    oriented bounding box in robot-base coordinates.
    """
    dims = np.asarray(dims_m, dtype=np.float64).reshape(3)
    if np.any(dims <= 0.0) or not np.all(np.isfinite(dims)):
        raise ValueError(f"Cuboid dims_m must be strictly positive, got {dims_m!r}")
    if margin_m < 0.0 or not np.isfinite(margin_m):
        raise ValueError(f"margin_m must be >= 0, got {margin_m!r}")
    center_b, quat_b = pose_world_to_base(center_w, quat_wxyz_w, base_to_world)
    inflated_dims = dims + 2.0 * float(margin_m)
    return center_b, inflated_dims, quat_b


def aabb_world_to_base(
    center_w: list[float] | np.ndarray,
    dims_m: list[float] | np.ndarray,
    base_to_world: np.ndarray,
    *,
    margin_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a conservative axis-aligned bounding box in robot-base frame from a world AABB."""
    dims = np.asarray(dims_m, dtype=np.float64).reshape(3) + 2.0 * float(margin_m)
    T_b_w = invert_se3(base_to_world)
    center_b = (T_b_w @ np.append(np.asarray(center_w, dtype=np.float64).reshape(3), 1.0))[:3]
    aabb_dims_b = np.abs(T_b_w[:3, :3]) @ dims
    return center_b, aabb_dims_b


def point_to_cuboid_signed_distance(
    point_w: list[float] | np.ndarray,
    center_w: list[float] | np.ndarray,
    dims_m: list[float] | np.ndarray,
    quat_wxyz_w: list[float] | np.ndarray | None = None,
) -> float:
    """Exact signed Euclidean distance from a 3D point to an oriented cuboid (>0 outside, <0 inside)."""
    distance = _points_to_cuboid_signed_distance(
        point_w, center=center_w, dims_m=dims_m, quat_wxyz=quat_wxyz_w, single_point=True,
    )
    return float(distance)


def _points_to_cuboid_signed_distance(
    pts: list[float] | np.ndarray,
    *,
    center: list[float] | np.ndarray,
    dims_m: list[float] | np.ndarray,
    quat_wxyz: list[float] | np.ndarray | None = None,
    single_point: bool = False,
) -> np.ndarray | np.float64:
    """Exact signed distance with the original NumPy reduction for each input rank."""
    p = np.asarray(pts, dtype=np.float64).reshape((3,) if single_point else (-1, 3))
    c = np.asarray(center, dtype=np.float64).reshape(3)
    half = 0.5 * np.asarray(dims_m, dtype=np.float64).reshape(3)
    delta = p - c
    if quat_wxyz is not None or single_point:
        R = quat_wxyz_to_matrix(quat_wxyz) if quat_wxyz is not None else np.eye(3, dtype=np.float64)
        delta = R.T @ delta if single_point else delta @ R
    q = np.abs(delta) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=None if single_point else -1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


# ---------------------------------------------------------------------------
# Unified Embodiment Registry across all 10+ Control v1 Benchmarks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbodimentCuroboSpec:
    """Static kinematic & cuRobo configuration specification for one embodiment."""

    embodiment_id: str
    benchmark: str
    tier: Literal["A", "B"]
    arm_dof: int
    joint_names: tuple[str, ...]
    base_link: str
    tool_frame: str
    default_q_home: tuple[float, ...]
    joint_limits_rad: tuple[tuple[float, float], ...] | None = None
    parent_link_for_tool: str | None = None
    tool_fixed_transform: tuple[float, ...] | None = None
    finger_collision_mode: Literal["gripper", "wiper", "stick", "urdf_derived"] = "gripper"
    fk_verified: bool = False
    curobo_supported: bool = True
    urdf_hint: str | None = None
    arm_name: str | None = None
    notes: str = ""


_PANDA_SPEC = EmbodimentCuroboSpec(
    embodiment_id="franka_panda_gripper",
    benchmark="robosuite",
    tier="A",
    arm_dof=7,
    joint_names=DEFAULT_PANDA_JOINT_NAMES,
    base_link="panda_link0",
    tool_frame="grip_site",
    default_q_home=DEFAULT_PANDA_Q_HOME,
    joint_limits_rad=DEFAULT_PANDA_LIMITS_RAD,
    parent_link_for_tool="panda_hand",
    tool_fixed_transform=PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
    fk_verified=True,
    notes="robosuite 1.5.2 Panda + PandaGripper.",
)


def _aloha_arm_spec(side: Literal["left", "right"], prefix: str) -> EmbodimentCuroboSpec:
    return EmbodimentCuroboSpec(
        embodiment_id=f"aloha_agilex_{side}",
        benchmark="robotwin",
        tier="B",
        arm_dof=6,
        joint_names=tuple(f"{prefix}_joint{i}" for i in range(1, 7)),
        base_link=f"{prefix}_base_link",
        tool_frame=f"{prefix}_tcp",
        default_q_home=(0.0, 0.2, 0.1, 0.0, 0.0, 0.0),
        joint_limits_rad=(
                (-math.pi, math.pi),
                (-0.25, math.pi),
                (-0.05, math.pi),
                (-1.82, 1.75),
                (-0.5 * math.pi, 0.5 * math.pi),
                (-math.pi, math.pi),
            ),
        parent_link_for_tool=f"{prefix}_link6",
        tool_fixed_transform=ALOHA_AGILEX_LINK6_TO_TCP_TRANSFORM,
        finger_collision_mode="urdf_derived",
        fk_verified=True,
        urdf_hint="robot/aloha_agilex.urdf",
        arm_name=side,
        notes=(
            f"RoboTwin ALOHA-AgileX {side} 6-DoF ARX5 arm with {prefix}_link6->{prefix}_tcp fixed transform "
            "(+0.12m X, identity quat); j2 clamped to [-0.25, pi], j3 clamped to [-0.05, pi], "
            "j4 clamped to [-1.82, 1.75], and j5 clamped to [-pi/2, pi/2] "
            "to match SAPIEN PhysX mechanical stops and avoid self-collision stalls."
        ),
    )


EMBODIMENT_REGISTRY: dict[str, EmbodimentCuroboSpec] = {
    # --- Tier-A: Franka Panda / FR3 / PandaOmron family ---
    "obstacle_wipe": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_wiper",
        benchmark="obstacle_wipe",
        tool_frame="wiper_tip",
        tool_fixed_transform=PANDA_HAND_TO_WIPER_TIP_TRANSFORM,
        finger_collision_mode="wiper",
        notes="ObstacleWipe 7-DoF Panda + flat foam WipingGripper.",
    ),
    "robosuite": _PANDA_SPEC,
    "libero": replace(
        _PANDA_SPEC,
        benchmark="libero",
        notes="LIBERO / LIBERO-Pro Panda + PandaGripper.",
    ),
    "robocasa": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_omron",
        benchmark="robocasa",
        notes="RoboCasa365 stationary PandaOmron arm; requires full 4x4 base_to_world with non-zero yaw.",
    ),
    "calvin": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_calvin",
        benchmark="calvin",
        tool_frame="calvin_tcp",
        default_q_home=(-1.21779206, 1.03987646, 2.11978261, -2.34205014, -0.87015947, 1.64119353, 0.55344866),
        tool_fixed_transform=PANDA_HAND_TO_CALVIN_TCP_APPROX,
        fk_verified=False,
        notes="CALVIN panda_longer_finger; mark fk_verified=False until verified against live PyBullet worker or panda_longer_finger.urdf.",
    ),
    "robomme": replace(
        _PANDA_SPEC,
        benchmark="robomme",
        notes="RoboMME 7-DoF Panda + Parallel Gripper.",
    ),
    "molmospaces": replace(
        _PANDA_SPEC,
        benchmark="molmospaces",
        notes="MolmoSpaces-Bench Franka Panda / FR3 + Parallel Gripper.",
    ),
    "vlabench": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_vlabench",
        benchmark="vlabench",
        tool_frame="end_effector",
        tool_fixed_transform=PANDA_HAND_TO_VLABENCH_EE_TRANSFORM,
        notes="VLABench 7-DoF Panda + Parallel Gripper (franka/end_effector = hand + [0,0,0.093], identity rot).",
    ),
    "maniskill3_panda": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_maniskill",
        benchmark="maniskill3",
        tool_frame="panda_hand_tcp",
        tool_fixed_transform=PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM,
        notes="ManiSkill3 panda / panda_wristcam.",
    ),
    "maniskill3_panda_stick": replace(
        _PANDA_SPEC,
        embodiment_id="franka_panda_stick",
        benchmark="maniskill3",
        tool_frame="panda_hand_tcp",
        tool_fixed_transform=PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM,
        finger_collision_mode="stick",
        notes="ManiSkill3 panda_stick non-prehensile tool.",
    ),
    # --- Tier-B: Multi-Embodiment URDF-derived configs ---
    "robotwin_left": _aloha_arm_spec("left", "fl"),
    "robotwin_right": _aloha_arm_spec("right", "fr"),
    "metaworld": EmbodimentCuroboSpec(
        embodiment_id="sawyer_7dof",
        benchmark="metaworld",
        tier="B",
        arm_dof=7,
        joint_names=tuple(f"right_j{i}" for i in range(7)),
        base_link="right_arm_base_link",
        tool_frame="right_l6",
        default_q_home=(0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.3161),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        urdf_hint="sawyer_arm.urdf",
        notes="Meta-World MT50 Sawyer 7-DoF (URDF-derived from sawyer_arm.urdf; TCP weld unverified against mocap).",
    ),
    "simpler_google_robot": EmbodimentCuroboSpec(
        embodiment_id="google_robot_7dof",
        benchmark="simpler",
        tier="B",
        arm_dof=7,
        joint_names=(
            "joint_torso",
            "joint_shoulder",
            "joint_bicep",
            "joint_elbow",
            "joint_forearm",
            "joint_wrist",
            "joint_gripper",
        ),
        base_link="base_link",
        tool_frame="link_gripper_tcp",
        default_q_home=(-0.26394572, 0.08319134, 0.50176115, 1.15685903, 0.02858367, 1.59259820, -1.08065296),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="SimplerEnv Google Robot 7-DoF (requires worker URDF export).",
    ),
    "simpler_widowx": EmbodimentCuroboSpec(
        embodiment_id="widowx250_6dof",
        benchmark="simpler",
        tier="B",
        arm_dof=6,
        joint_names=("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"),
        base_link="wx250s/base_link",
        tool_frame="ee_gripper_link",
        default_q_home=(-0.01840777, 0.0398835, 0.22242722, -0.00460194, 1.36524296, 0.00153398),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="SimplerEnv WidowX-250 6-DoF (requires worker URDF export).",
    ),
    "maniskill3_xarm6": EmbodimentCuroboSpec(
        embodiment_id="xarm6_robotiq",
        benchmark="maniskill3",
        tier="B",
        arm_dof=6,
        joint_names=tuple(f"joint{i}" for i in range(1, 7)),
        base_link="link_base",
        tool_frame="eef",
        default_q_home=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="ManiSkill3 xArm6 + Robotiq 2F-85 (requires URDF export).",
    ),
    "maniskill3_so100": EmbodimentCuroboSpec(
        embodiment_id="so100_5dof",
        benchmark="maniskill3",
        tier="B",
        arm_dof=5,
        joint_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
        base_link="Base",
        tool_frame="Fixed_Jaw_tip",
        default_q_home=(0.0, 0.0, 0.0, 0.0, 0.0),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="ManiSkill3 SO-100 5-DoF arm (requires URDF export).",
    ),
    "maniskill3_widowxai": EmbodimentCuroboSpec(
        embodiment_id="widowxai_6dof",
        benchmark="maniskill3",
        tier="B",
        arm_dof=6,
        joint_names=tuple(f"joint_{i}" for i in range(6)),
        base_link="base_link",
        tool_frame="ee_gripper_link",
        default_q_home=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="ManiSkill3 WidowX-AI 6-DoF arm (requires URDF export).",
    ),
    "maniskill3_fetch": EmbodimentCuroboSpec(
        embodiment_id="fetch_7dof",
        benchmark="maniskill3",
        tier="B",
        arm_dof=7,
        joint_names=(
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "upperarm_roll_joint",
            "elbow_flex_joint",
            "forearm_roll_joint",
            "wrist_flex_joint",
            "wrist_roll_joint",
        ),
        base_link="base_link",
        tool_frame="gripper_link",
        default_q_home=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        finger_collision_mode="urdf_derived",
        fk_verified=False,
        notes="ManiSkill3 Fetch 7-DoF arm (requires URDF export).",
    ),
    "maniskill3_dual_panda_left": replace(
        _PANDA_SPEC,
        embodiment_id="dual_panda_left",
        benchmark="maniskill3",
        joint_names=tuple(f"left_panda_joint{i}" for i in range(1, 8)),
        tool_frame="panda_hand_tcp",
        tool_fixed_transform=PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM,
        fk_verified=False,
        arm_name="left",
        notes="ManiSkill3 DualPanda left arm (joint remap to panda_joint1..7).",
    ),
    "maniskill3_dual_panda_right": replace(
        _PANDA_SPEC,
        embodiment_id="dual_panda_right",
        benchmark="maniskill3",
        joint_names=tuple(f"right_panda_joint{i}" for i in range(1, 8)),
        tool_frame="panda_hand_tcp",
        tool_fixed_transform=PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM,
        fk_verified=False,
        arm_name="right",
        notes="ManiSkill3 DualPanda right arm (joint remap to panda_joint1..7).",
    ),
}


# Upstream Asset Discovery & YAML Config Generators (Tier-A & Tier-B)
# ---------------------------------------------------------------------------


def find_upstream_franka_yml() -> Path | None:
    """Locate upstream ``franka.yml`` from env, installed ``curobo``, or known caches."""
    candidates: list[Path] = []
    if os.environ.get("ETA_CUROBO_FRANKA_YML"):
        candidates.append(Path(os.environ["ETA_CUROBO_FRANKA_YML"]))
    try:
        spec = importlib.util.find_spec("curobo")
        if spec is not None:
            locs = list(spec.submodule_search_locations or ())
            if not locs and spec.origin:
                locs = [str(Path(spec.origin).resolve().parent)]
            for loc in locs:
                candidates.append(Path(loc) / "content" / "configs" / "robot" / "franka.yml")
    except Exception as exc:
        _record_curobo_error("asset_discovery_error", "Failed to inspect curobo spec for franka.yml", exc)
    candidates.append(
        Path.home() / ".cache" / "eta_curobo" / "curobo" / "curobo" / "content" / "configs" / "robot" / "franka.yml"
    )
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def find_sawyer_urdf() -> Path | None:
    """Locate ``sawyer_arm.urdf`` from installed ``robosuite`` or env override."""
    if os.environ.get("ETA_SAWYER_URDF"):
        p = Path(os.environ["ETA_SAWYER_URDF"])
        if p.is_file():
            return p
    try:
        spec = importlib.util.find_spec("robosuite")
        if spec is not None:
            locs = list(spec.submodule_search_locations or ())
            if not locs and spec.origin:
                locs = [str(Path(spec.origin).resolve().parent)]
            for loc in locs:
                p = (
                    Path(loc).resolve()
                    / "models"
                    / "assets"
                    / "bullet_data"
                    / "sawyer_description"
                    / "urdf"
                    / "sawyer_arm.urdf"
                )
                if p.is_file():
                    return p
    except Exception as exc:
        _record_curobo_error("asset_discovery_error", "Failed to inspect robosuite spec for sawyer_arm.urdf", exc)
    return None


def _strip_attached_object_from_kinematics(kin: dict[str, Any]) -> None:
    """Remove vestigial upstream ``attached_object`` placeholder entries from Franka YAML."""
    for list_key in ("collision_link_names", "grasp_contact_link_names"):
        val = kin.get(list_key)
        if isinstance(val, list):
            kin[list_key] = [x for x in val if x != "attached_object"]
    for dict_key in ("extra_links", "extra_collision_spheres", "self_collision_buffer"):
        val = kin.get(dict_key)
        if isinstance(val, dict):
            val.pop("attached_object", None)
    sci = kin.get("self_collision_ignore")
    if isinstance(sci, dict):
        sci.pop("attached_object", None)
        for k, v in list(sci.items()):
            if isinstance(v, list):
                sci[k] = [x for x in v if x != "attached_object"]


def _apply_finger_half_width_to_yml_dict(rcfg: dict[str, Any], finger_half_width_m: float) -> dict[str, Any]:
    """Set locked Franka finger joint positions consistently in ``lock_joints`` and ``cspace``."""
    hw = round(float(np.clip(finger_half_width_m, 0.0, 0.045)), 4)
    kin = rcfg.setdefault("robot_cfg", {}).setdefault("kinematics", {})
    lj = kin.get("lock_joints")
    if isinstance(lj, dict) and lj:
        for k in list(lj.keys()):
            if "finger" in str(k):
                lj[k] = hw
    else:
        kin["lock_joints"] = {"panda_finger_joint1": hw, "panda_finger_joint2": hw}
    cspace = kin.get("cspace")
    if isinstance(cspace, dict):
        jnames = list(cspace.get("joint_names") or ())
        dq = list(cspace.get("default_joint_position") or [])
        for idx, jn in enumerate(jnames):
            if "finger" in str(jn) and idx < len(dq):
                dq[idx] = hw
        if dq:
            cspace["default_joint_position"] = dq
    return rcfg


_FINGER_HALF_WIDTH_BUCKETS_M: tuple[float, ...] = (0.005, 0.015, 0.025, 0.040)
_MAX_FINGER_VARIANTS = 4


def _quantize_finger_half_width(half_width_m: float) -> float:
    """Quantize finger half-width onto the nearest of the 4 buckets ``(0.005, 0.015, 0.025, 0.040)`` m."""
    val = float(half_width_m)
    if not math.isfinite(val):
        return _FINGER_HALF_WIDTH_BUCKETS_M[0]
    clamped = min(max(val, _FINGER_HALF_WIDTH_BUCKETS_M[0]), _FINGER_HALF_WIDTH_BUCKETS_M[-1])
    return min(_FINGER_HALF_WIDTH_BUCKETS_M, key=lambda b: abs(b - clamped))


def _live_finger_half_width(env: Any, spec: EmbodimentCuroboSpec, arm: str | None = None) -> float | None:
    """Return 4-bucket quantized Panda finger half-width ``(0.005, 0.015, 0.025, 0.040)`` m when applicable."""
    if spec.tier != "A" or spec.finger_collision_mode not in ("gripper", "panda"):
        return None
    try:
        state = env.read_state()
    except Exception as exc:
        _record_curobo_error("live_finger_state_error", "Failed to read env state for gripper half-width", exc)
        return None
    width_m: float | None = None
    if arm and isinstance(state.get("arms"), dict) and arm in state["arms"]:
        arm_st = state["arms"][arm]
        if arm_st.get("gripper_width_m") is not None:
            width_m = float(arm_st["gripper_width_m"])
    if width_m is None and state.get("gripper_width_m") is not None:
        width_m = float(state["gripper_width_m"])
    if width_m is None and state.get("q_gripper") is not None:
        qg = np.asarray(state["q_gripper"], dtype=np.float64).reshape(-1)
        if len(qg) >= 2:
            width_m = float(max(0.0, qg[0] - qg[1]))
    if width_m is None:
        return None
    return _quantize_finger_half_width(0.5 * width_m)


def _maybe_clamp_franka_urdf_limits(
    kin: dict[str, Any],
    *,
    franka_yml_path: Path,
    joint_limits_rad: Sequence[Sequence[float]] | np.ndarray,
    output_urdf_dir: Path,
    embodiment_id: str,
) -> None:
    """Write a robot-only clamped Panda URDF when live arm limits differ from upstream."""
    raw_urdf = str(kin.get("urdf_path") or "")
    if not raw_urdf:
        return
    src_urdf = Path(raw_urdf)
    if not src_urdf.is_file():
        src_urdf = franka_yml_path.parents[2] / "assets" / raw_urdf
    if not src_urdf.is_file():
        return
    lims = np.asarray(joint_limits_rad, dtype=np.float64)
    if lims.shape[0] < 7 or lims.shape[1] < 2:
        return
    root = ET.fromstring(src_urdf.read_text(encoding="utf-8"))
    mutated = False
    for idx in range(7):
        jname = f"panda_joint{idx + 1}"
        lo, hi = float(lims[idx, 0]), float(lims[idx, 1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            continue
        for j_el in root.findall("joint"):
            if j_el.get("name") != jname:
                continue
            lim_el = j_el.find("limit")
            if lim_el is None:
                lim_el = ET.SubElement(j_el, "limit", {"effort": "87", "velocity": "2.175"})
            cur_lo = lim_el.get("lower")
            cur_hi = lim_el.get("upper")
            if (
                cur_lo is None
                or cur_hi is None
                or abs(float(cur_lo) - lo) > 1e-4
                or abs(float(cur_hi) - hi) > 1e-4
            ):
                lim_el.set("lower", f"{lo:.6f}")
                lim_el.set("upper", f"{hi:.6f}")
                mutated = True
    if mutated:
        output_urdf_dir.mkdir(parents=True, exist_ok=True)
        dst = (output_urdf_dir / f"{embodiment_id}_curobo_clamped.urdf").resolve()
        dst.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
        kin["urdf_path"] = str(dst)


def generate_tier_a_franka_curobo_yml(
    spec: EmbodimentCuroboSpec,
    *,
    franka_yml_path: Path | None = None,
    q_home: Sequence[float] | np.ndarray | None = None,
    joint_limits_rad: Sequence[Sequence[float]] | np.ndarray | None = None,
    finger_half_width_m: float | None = None,
    output_urdf_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a clean robot-only cuRobo YAML dict for any Tier-A Franka embodiment."""
    src = franka_yml_path or find_upstream_franka_yml()
    if src is None or not src.is_file():
        raise FileNotFoundError(
            "Upstream cuRobo franka.yml not found; set ETA_CUROBO_FRANKA_YML or install curobo."
        )
    rcfg = copy.deepcopy(yaml.safe_load(src.read_text(encoding="utf-8")))
    kin = rcfg["robot_cfg"]["kinematics"]
    _strip_attached_object_from_kinematics(kin)
    if isinstance(kin.get("collision_spheres"), str):
        sp_rel = Path(kin["collision_spheres"])
        sp_data: Any = None
        for cand in (src.parent / sp_rel, src.parent.parent / sp_rel):
            if cand.is_file():
                sp_data = yaml.safe_load(cand.read_text(encoding="utf-8"))
                break
        if isinstance(sp_data, dict):
            kin["collision_spheres"] = dict(sp_data.get("collision_spheres", sp_data))
        else:
            kin["collision_spheres"] = {}
    elif not isinstance(kin.get("collision_spheres"), dict):
        kin["collision_spheres"] = {}

    if spec.finger_collision_mode == "wiper":
        kin["collision_spheres"]["panda_leftfinger"] = []
        kin["collision_spheres"]["panda_rightfinger"] = []
        kin["collision_spheres"]["panda_hand"] = [
            {"center": [0.0, y, 0.008], "radius": 0.015} for y in (-0.045, -0.015, 0.015, 0.045)
        ]
        # Targeted padding over upstream franka.yml spheres for MuJoCo mesh coverage.
        for _lnk, _pad in (
            ("panda_link3", 0.008),
            ("panda_link4", 0.010),
        ):
            for _sp in kin["collision_spheres"].get(_lnk, ()):
                _sp["radius"] = round(float(_sp["radius"]) + _pad, 4)
        # Enclose robot0_link5_collision in link5 coordinates (±X lower-collar split + trimmed +Y ridge).
        kin["collision_spheres"]["panda_link5"] = [
            {"center": [x, y, z], "radius": r}
            for x, y, z, r in (
                ( 0.041, -0.023, -0.225, 0.051), (-0.041, -0.023, -0.225, 0.051),
                ( 0.021,  0.026, -0.228, 0.048), (-0.021,  0.026, -0.228, 0.048),
                ( 0.000, -0.040, -0.251, 0.040),
                ( 0.000,  0.049, -0.179, 0.064), ( 0.000,  0.006, -0.171, 0.069),
                ( 0.000,  0.056, -0.110, 0.062), ( 0.000,  0.018, -0.103, 0.068),
                ( 0.000,  0.071, -0.043, 0.059), ( 0.000,  0.030, -0.034, 0.068),
                ( 0.000,  0.086,  0.000, 0.055), ( 0.000, -0.009,  0.000, 0.056),
            )
        ]
        _link6_spheres = kin["collision_spheres"].get("panda_link6")
        if isinstance(_link6_spheres, list):
            for _sp in _link6_spheres:
                _sp["radius"] = round(float(_sp["radius"]) + 0.009, 4)
            _link6_spheres.append({"center": [0.025, 0.0, 0.012], "radius": 0.058})
        for _sp in kin["collision_spheres"].get("panda_link7", ()):
            _pad = 0.013 if float(_sp["radius"]) >= 0.04 else 0.006
            _sp["radius"] = round(float(_sp["radius"]) + _pad, 4)
    elif spec.finger_collision_mode == "stick":
        kin["collision_spheres"]["panda_leftfinger"] = []
        kin["collision_spheres"]["panda_rightfinger"] = []
        kin["collision_spheres"]["panda_hand"] = [
            {"center": [0.0, 0.0, z], "radius": 0.022} for z in (0.015, 0.055, 0.095)
        ]
    elif spec.finger_collision_mode == "gripper":
        kin["collision_spheres"]["panda_leftfinger"] = [
            {"center": [0.0, 0.01, 0.036], "radius": 0.009},
            {"center": [0.0, 0.02, 0.015], "radius": 0.011},
        ]
        kin["collision_spheres"]["panda_rightfinger"] = [
            {"center": [0.0, -0.01, 0.036], "radius": 0.009},
            {"center": [0.0, -0.02, 0.015], "radius": 0.011},
        ]

    if spec.tool_fixed_transform is not None:
        kin.setdefault("extra_links", {})[spec.tool_frame] = {
            "parent_link_name": spec.parent_link_for_tool or "panda_hand",
            "link_name": spec.tool_frame,
            "fixed_transform": [float(v) for v in spec.tool_fixed_transform],
            "joint_name": f"{spec.tool_frame}_joint",
            "joint_type": "FIXED",
        }
    kin["tool_frames"] = [spec.tool_frame]
    # Keep default_joint_position aligned with live env q_home & finger width
    cspace = kin.get("cspace", {})
    jnames = list(cspace.get("joint_names", []))
    eff_q_home = (
        [float(v) for v in np.asarray(q_home, dtype=np.float64).reshape(-1)[:7]]
        if q_home is not None and len(q_home) >= 7
        else list(spec.default_q_home)
    )
    if len(eff_q_home) == 7 and len(jnames) >= 7:
        dq = list(cspace.get("default_joint_position", [0.0] * len(jnames)))
        dq[:7] = eff_q_home
        cspace["default_joint_position"] = dq
    if spec.finger_collision_mode in ("wiper", "stick"):
        kin["lock_joints"] = {"panda_finger_joint1": 0.0, "panda_finger_joint2": 0.0}
        arm_indices = [i for i, jn in enumerate(jnames) if "finger" not in str(jn)]
        if arm_indices and len(arm_indices) < len(jnames):
            cspace["joint_names"] = [jnames[i] for i in arm_indices]
            for ck in ("default_joint_position", "retract_config", "cspace_distance_weight", "null_space_weight"):
                arr = cspace.get(ck)
                if isinstance(arr, list) and len(arr) == len(jnames):
                    cspace[ck] = [arr[i] for i in arm_indices]
    if finger_half_width_m is not None and spec.finger_collision_mode in ("gripper", "panda"):
        _apply_finger_half_width_to_yml_dict(rcfg, float(finger_half_width_m))
    if joint_limits_rad is not None and output_urdf_dir is not None:
        _maybe_clamp_franka_urdf_limits(
            kin,
            franka_yml_path=src,
            joint_limits_rad=joint_limits_rad,
            output_urdf_dir=output_urdf_dir,
            embodiment_id=spec.embodiment_id,
        )
    return rcfg


def _parse_xyz(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros(3, dtype=np.float64)
    vals = [float(x) for x in text.strip().split()]
    return np.asarray(vals[:3], dtype=np.float64)


_ALOHA_AGILEX_LINK_SPHERES: dict[str, list[dict[str, Any]]] = {
    "base_link": [{"center": [0.0, 0.0, 0.025], "radius": 0.032}],
    "link1": [{"center": [0.0, 0.0, 0.015], "radius": 0.032}],
    "link2": [
        {"center": [-0.04, 0.0, 0.0], "radius": 0.032},
        {"center": [-0.12, 0.0, 0.0], "radius": 0.030},
        {"center": [-0.20, 0.0, 0.0], "radius": 0.030},
        {"center": [-0.25, 0.0, 0.0], "radius": 0.028},
    ],
    "link3": [
        {"center": [0.03, 0.0, -0.01], "radius": 0.030},
        {"center": [0.11, 0.0, -0.03], "radius": 0.028},
        {"center": [0.19, 0.0, -0.05], "radius": 0.026},
        {"center": [0.24, 0.0, -0.055], "radius": 0.025},
    ],
    "link4": [
        {"center": [0.02, 0.0, -0.02], "radius": 0.026},
        {"center": [0.055, 0.0, -0.06], "radius": 0.025},
    ],
    "link5": [
        {"center": [0.015, 0.0, 0.03], "radius": 0.025},
        {"center": [0.028, 0.0, 0.075], "radius": 0.025},
    ],
    "link6": [
        {"center": [0.025, 0.0, 0.0], "radius": 0.028},
        {"center": [0.060, 0.0, 0.0], "radius": 0.028},
    ],
    # Distal +X fitted to ALOHA-AgileX URDF link7/8.STL (0.08457 + 0.07100 - 0.12000 = +0.03557 m from TCP)
    # without statically bloating lateral +/-Y width (kept at +/-0.024 m).
    "tcp": [
        {"center": [-0.025, 0.024, 0.0], "radius": 0.014},
        {"center": [-0.025, -0.024, 0.0], "radius": 0.014},
        {"center": [0.002, 0.024, 0.0], "radius": 0.012},
        {"center": [0.002, -0.024, 0.0], "radius": 0.012},
        {"center": [0.024, 0.024, 0.0], "radius": 0.012},
        {"center": [0.024, -0.024, 0.0], "radius": 0.012},
    ],
}


def _aloha_fitted_spheres_for_link(link_name: str) -> list[dict[str, Any]] | None:
    """Return fitted ALOHA-AgileX ARX5 collision spheres for ``fl_*``/``fr_*`` links."""
    if not (link_name.startswith("fl_") or link_name.startswith("fr_")):
        return None
    suffix = link_name[3:]
    template = _ALOHA_AGILEX_LINK_SPHERES.get(suffix)
    if template is None:
        return None
    return [{"center": list(s["center"]), "radius": float(s["radius"])} for s in template]


def _urdf_collision_spheres_for_link(link_el: ET.Element, default_radius_m: float = 0.05) -> list[dict[str, Any]]:
    """Derive link-local collision spheres from URDF <collision> primitives (with fitted ALOHA fallback)."""
    link_name = link_el.get("name", "")
    spheres: list[dict[str, Any]] = []
    has_mesh_or_unknown = False
    for col in link_el.findall("collision"):
        orig = col.find("origin")
        xyz = _parse_xyz(orig.get("xyz") if orig is not None else None)
        geom = col.find("geometry")
        if geom is None:
            continue
        sph = geom.find("sphere")
        cyl = geom.find("cylinder")
        box = geom.find("box")
        if sph is not None:
            r = float(sph.get("radius", default_radius_m))
            spheres.append({"center": np.round(xyz, 5).tolist(), "radius": round(max(0.01, r), 5)})
        elif cyl is not None:
            r = float(cyl.get("radius", default_radius_m))
            length = float(cyl.get("length", 0.1))
            for dz in (-0.33 * length, 0.0, 0.33 * length) if length > 2.0 * r else (0.0,):
                c = xyz + np.array([0.0, 0.0, dz], dtype=np.float64)
                spheres.append({"center": np.round(c, 5).tolist(), "radius": round(max(0.01, r), 5)})
        elif box is not None:
            sz = _parse_xyz(box.get("size"))
            r = float(max(0.015, 0.5 * float(np.min(sz))))
            spheres.append({"center": np.round(xyz, 5).tolist(), "radius": round(r, 5)})
        else:
            has_mesh_or_unknown = True
            aloha_sp = _aloha_fitted_spheres_for_link(link_name)
            if aloha_sp is None:
                spheres.append({"center": np.round(xyz, 5).tolist(), "radius": round(default_radius_m, 5)})
    if not spheres:
        aloha_sp = _aloha_fitted_spheres_for_link(link_name)
        if aloha_sp is not None:
            return aloha_sp
        if not has_mesh_or_unknown:
            spheres.append({"center": [0.0, 0.0, 0.0], "radius": round(default_radius_m, 5)})
    return spheres or [{"center": [0.0, 0.0, 0.0], "radius": round(default_radius_m, 5)}]


def _clamped_urdf_path(urdf_p: Path, xml: str, *, digest_chars: int) -> Path:
    digest = hashlib.sha256(xml.encode("utf-8")).hexdigest()[:digest_chars]
    return urdf_p.with_name(f"{urdf_p.stem}_{digest}_curobo_clamped.urdf")


def _cached_clamped_urdf_path(urdf_p: Path, xml: str) -> Path:
    cache_dir = Path(os.environ.get("ETA_CUROBO_URDF_CACHE_DIR", str(DEFAULT_URDF_CACHE_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return _clamped_urdf_path(cache_dir / urdf_p.name, xml, digest_chars=12)


def _write_clamped_urdf(path: Path, xml: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(xml, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def resolve_relative_urdf_in_yml_dict(rcfg: dict[str, Any], base_dir: Path | str) -> bool:
    """Resolve a desk-relative ``kinematics.urdf_path`` against ``base_dir`` when that file exists."""
    kin = (rcfg.get("robot_cfg") or {}).get("kinematics") if isinstance(rcfg, dict) else None
    if not isinstance(kin, dict):
        return False
    raw_urdf = kin.get("urdf_path")
    if not isinstance(raw_urdf, str) or not raw_urdf:
        return False
    urdf_p = Path(raw_urdf)
    if urdf_p.is_absolute():
        return False
    cand = (Path(base_dir) / urdf_p).resolve()
    if cand.is_file():
        kin["urdf_path"] = str(cand)
        return True
    return False


def resolve_relative_urdf_in_yml_text(yml_text: str, base_dir: Path | str) -> str:
    """Resolve a desk-relative ``kinematics.urdf_path`` in YAML text against ``base_dir``."""
    try:
        parsed = yaml.load(yml_text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception:
        return yml_text
    if isinstance(parsed, dict) and resolve_relative_urdf_in_yml_dict(parsed, base_dir):
        return yaml.safe_dump(parsed, sort_keys=False)
    return yml_text


def build_curobo_config_from_urdf(
    urdf_path: Path | str,
    *,
    base_link: str | None = None,
    tool_frame: str | None = None,
    joint_names: list[str] | tuple[str, ...] | None = None,
    default_q_home: list[float] | tuple[float, ...] | None = None,
    joint_limits_rad: Sequence[tuple[float, float]] | None = None,
    parent_link_for_tool: str | None = None,
    tool_fixed_transform: list[float] | tuple[float, ...] | None = None,
    sphere_radius_m: float = 0.05,
    output_urdf_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build a deterministic robot-only cuRobo v2 YAML config directly from a URDF file."""
    urdf_p = Path(urdf_path).resolve()
    if not urdf_p.is_file():
        raise FileNotFoundError(f"URDF not found: {urdf_p}")
    root = ET.fromstring(urdf_p.read_text(encoding="utf-8"))

    links_by_name = {el.get("name", ""): el for el in root.findall("link") if el.get("name")}
    parent_to_children: dict[str, list[str]] = {}
    child_to_parent: dict[str, str] = {}
    joints_info: dict[str, dict[str, Any]] = {}
    joint_els_by_name: dict[str, ET.Element] = {}

    for j in root.findall("joint"):
        jname = j.get("name", "")
        jtype = (j.get("type") or "fixed").lower()
        p_el = j.find("parent")
        c_el = j.find("child")
        if not jname or p_el is None or c_el is None:
            continue
        pname = p_el.get("link", "") or p_el.get("name", "")
        cname = c_el.get("link", "") or c_el.get("name", "")
        parent_to_children.setdefault(pname, []).append(cname)
        child_to_parent[cname] = pname
        lim_el = j.find("limit")
        lower = float(lim_el.get("lower", -math.pi)) if lim_el is not None else -math.pi
        upper = float(lim_el.get("upper", math.pi)) if lim_el is not None else math.pi
        joints_info[jname] = {
            "type": jtype,
            "parent": pname,
            "child": cname,
            "lower": lower,
            "upper": upper,
        }
        joint_els_by_name[jname] = j

    if base_link is None:
        roots = [ln for ln in links_by_name if ln not in child_to_parent]
        base_link = roots[0] if roots else next(iter(links_by_name))

    if tool_frame is None:
        leaves = [ln for ln in links_by_name if ln not in parent_to_children]
        tool_frame = leaves[-1] if leaves else base_link

    chain_end_link = (
        parent_link_for_tool
        if (
            parent_link_for_tool is not None
            and (tool_fixed_transform is not None or tool_frame not in links_by_name)
        )
        else tool_frame
    )

    # Collect chain links from base_link up to chain_end_link (or all reachable if branched)
    chain_links: list[str] = []
    cur = chain_end_link
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        chain_links.append(cur)
        if cur == base_link:
            break
        cur = child_to_parent.get(cur, "")
    chain_links.reverse()
    if not chain_links or chain_links[0] != base_link:
        # Fallback: BFS from base_link
        queue = [base_link]
        chain_links = []
        visited: set[str] = set()
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            chain_links.append(node)
            queue.extend(parent_to_children.get(node, []))

    actuated_types = {"revolute", "continuous", "prismatic"}
    chain_set = set(chain_links)
    chain_actuated = [
        jn
        for jn, info in joints_info.items()
        if info["type"] in actuated_types and info["parent"] in chain_set and info["child"] in chain_set
    ]
    if joint_names is not None:
        active_joints = [str(j) for j in joint_names]
    else:
        active_joints = list(chain_actuated)

    # Clamp revolute/continuous joint limits to physical [-pi, pi] (intersected with
    # explicit joint_limits_rad for active joints). cuRobo's UrdfRobotParser reads <limit>
    # directly from urdf_path on disk, so emit <stem>_curobo_clamped.urdf whenever any
    # joint's XML limit or type="continuous" differs from the clamped bounds.
    spec_limits_map: dict[str, tuple[float, float]] = {}
    if joint_limits_rad is not None and len(joint_limits_rad) == len(active_joints):
        for jn, (s_lo, s_hi) in zip(active_joints, joint_limits_rad):
            spec_limits_map[jn] = (float(s_lo), float(s_hi))

    urdf_mutated = False
    for jn, info in joints_info.items():
        orig_type = info["type"]
        if orig_type not in ("revolute", "continuous"):
            continue
        if orig_type == "continuous":
            lo, hi = -math.pi, math.pi
        else:
            raw_lo, raw_hi = float(info["lower"]), float(info["upper"])
            lo = raw_lo if math.isfinite(raw_lo) else -math.pi
            hi = raw_hi if math.isfinite(raw_hi) else math.pi
        if jn in spec_limits_map:
            s_lo, s_hi = spec_limits_map[jn]
            lo = max(lo, s_lo)
            hi = min(hi, s_hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            lo, hi = spec_limits_map.get(jn, (-math.pi, math.pi))
        info["lower"] = lo
        info["upper"] = hi

        j_el = joint_els_by_name[jn]
        lim_el = j_el.find("limit")
        xml_lo = (
            float(lim_el.get("lower"))
            if (lim_el is not None and lim_el.get("lower") is not None)
            else None
        )
        xml_hi = (
            float(lim_el.get("upper"))
            if (lim_el is not None and lim_el.get("upper") is not None)
            else None
        )
        needs_update = (
            orig_type == "continuous"
            or xml_lo is None
            or xml_hi is None
            or abs(xml_lo - lo) > 1e-5
            or abs(xml_hi - hi) > 1e-5
        )
        if needs_update:
            j_el.set("type", "revolute")
            if lim_el is None:
                lim_el = ET.SubElement(j_el, "limit", {"effort": "100", "velocity": "3.14"})
            lim_el.set("lower", f"{lo:.6f}")
            lim_el.set("upper", f"{hi:.6f}")
            urdf_mutated = True

    effective_urdf_p = urdf_p
    if urdf_mutated:
        clamped_xml = ET.tostring(root, encoding="unicode")
        if output_urdf_dir is not None:
            out_dir = Path(output_urdf_dir).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            clamped_p = _clamped_urdf_path(out_dir / urdf_p.name, clamped_xml, digest_chars=8)
            _write_clamped_urdf(clamped_p, clamped_xml)
        else:
            in_site_packages = "site-packages" in urdf_p.parts or "dist-packages" in urdf_p.parts
            clamped_p = (
                _cached_clamped_urdf_path(urdf_p, clamped_xml)
                if in_site_packages
                else _clamped_urdf_path(urdf_p, clamped_xml, digest_chars=8)
            )
            try:
                _write_clamped_urdf(clamped_p, clamped_xml)
            except OSError:
                clamped_p = _cached_clamped_urdf_path(urdf_p, clamped_xml)
                _write_clamped_urdf(clamped_p, clamped_xml)
        effective_urdf_p = clamped_p

    # Only lock non-active actuated joints that belong to chain_links; cuRobo prunes
    # sibling-arm and finger joints outside the base_link->tool_frame tree.
    lock_joints: dict[str, float] = {}
    active_set = set(active_joints)
    for jn in chain_actuated:
        if jn not in active_set:
            info = joints_info[jn]
            mid = 0.5 * (info["lower"] + info["upper"])
            lock_joints[jn] = round(
                float(np.clip(0.0, info["lower"], info["upper"])) if info["lower"] <= 0.0 <= info["upper"] else mid,
                5,
            )

    collision_spheres: dict[str, list[dict[str, Any]]] = {}
    for ln in chain_links:
        el = links_by_name.get(ln)
        if el is not None:
            collision_spheres[ln] = _urdf_collision_spheres_for_link(el, default_radius_m=sphere_radius_m)

    # Ignore self-collisions between 1-hop and 2-hop kinematic neighbors in the chain
    self_collision_ignore: dict[str, list[str]] = {}
    for idx, ln in enumerate(chain_links):
        neighbors = [chain_links[j] for j in range(idx + 1, min(len(chain_links), idx + 3))]
        if neighbors:
            self_collision_ignore[ln] = neighbors

    n_dof = len(active_joints)
    if default_q_home is not None and len(default_q_home) == n_dof:
        q_def = []
        for jn, v in zip(active_joints, default_q_home):
            info = joints_info.get(jn)
            fv = float(v)
            if info is not None:
                fv = float(np.clip(fv, info["lower"], info["upper"]))
            q_def.append(fv)
    else:
        q_def = []
        for jn in active_joints:
            info = joints_info.get(jn, {"lower": -1.0, "upper": 1.0})
            q_def.append(0.0 if info["lower"] <= 0.0 <= info["upper"] else 0.5 * (info["lower"] + info["upper"]))

    kin_dict: dict[str, Any] = {
        "format_version": "2.0",
        "urdf_path": str(effective_urdf_p),
        "load_meshes": False,
        "base_link": base_link,
        "tool_frames": [tool_frame],
        "collision_link_names": list(collision_spheres.keys()),
        "collision_spheres": collision_spheres,
        "collision_sphere_buffer": 0.0,
        "self_collision_buffer": {ln: 0.0 for ln in collision_spheres},
        "self_collision_ignore": self_collision_ignore,
        "use_global_cumul": True,
        "cspace": {
            "joint_names": active_joints,
            "default_joint_position": q_def,
            "cspace_distance_weight": [1.0] * n_dof,
            "null_space_weight": [1.0] * n_dof,
            "max_acceleration": 15.0,
            "max_jerk": 500.0,
        },
    }
    if tool_fixed_transform is not None:
        parent_lk = parent_link_for_tool or chain_end_link
        kin_dict["extra_links"] = {
            tool_frame: {
                "parent_link_name": parent_lk,
                "link_name": tool_frame,
                "fixed_transform": [float(v) for v in tool_fixed_transform],
                "joint_name": f"{tool_frame}_joint",
                "joint_type": "FIXED",
            }
        }
        if tool_frame in ("fl_tcp", "fr_tcp"):
            tcp_spheres = _aloha_fitted_spheres_for_link(tool_frame)
            if tcp_spheres:
                kin_dict["collision_spheres"][tool_frame] = tcp_spheres
                kin_dict["collision_link_names"].append(tool_frame)
                kin_dict["self_collision_buffer"][tool_frame] = 0.0
                # Ignore 1-hop (link6) and 2-hop (link5) neighbors of the extra TCP link
                ign_neighbors = [parent_lk]
                grandparent_lk = child_to_parent.get(parent_lk, "")
                if grandparent_lk:
                    ign_neighbors.append(grandparent_lk)
                for nb in ign_neighbors:
                    kin_dict["self_collision_ignore"].setdefault(nb, []).append(tool_frame)
    if lock_joints:
        kin_dict["lock_joints"] = lock_joints
    return {"robot_cfg": {"kinematics": kin_dict}, "load_dynamics": False}


def _env_base_to_world(env: Any, arm: str | None = None) -> np.ndarray:
    if arm and hasattr(env, "arm_base_to_world"):
        return np.asarray(env.arm_base_to_world(arm), dtype=np.float64).reshape(4, 4)
    if arm and hasattr(env, "_arms_meta") and arm in env._arms_meta:
        meta = env._arms_meta[arm]
        if "base_to_world" in meta:
            return np.asarray(meta["base_to_world"], dtype=np.float64).reshape(4, 4)
    if hasattr(env, "base_to_world"):
        return np.asarray(env.base_to_world(), dtype=np.float64).reshape(4, 4)
    return np.eye(4, dtype=np.float64)


@runtime_checkable
class CuroboPlannerProtocol(Protocol):
    """Minimal solver contract consumed by MCP tools and ``verify_curobo_embodiment_alignment``."""

    backend_name: str
    tool_frame: str

    def compute_fk(
        self,
        q: list[float] | np.ndarray,
        *,
        arm: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def check_self_collision(
        self,
        q: list[float] | np.ndarray,
        *,
        arm: str | None = None,
    ) -> tuple[bool, float]: ...

    def solve_ik(
        self,
        *,
        target_pos_base: np.ndarray,
        target_quat_wxyz_base: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        seed_q: np.ndarray | None = None,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
    ) -> dict[str, Any]: ...

    def plan_motion(
        self,
        *,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        start_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        max_waypoints: int = 48,
        max_attempts: int = 6,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Mandatory 3-Part Mathematical Verification Gate
# ---------------------------------------------------------------------------


@dataclass
class AlignmentVerificationResult:
    """Structured report from ``verify_curobo_embodiment_alignment``."""

    passed: bool
    n_fk_samples: int
    max_fk_pos_err_m: float
    max_fk_ori_err_deg: float
    q_home_self_collision_free: bool
    obstacle_plan_passed: bool
    min_obstacle_clearance_m: float | None = None
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_fk_samples": self.n_fk_samples,
            "max_fk_pos_err_m": round(self.max_fk_pos_err_m, 7),
            "max_fk_ori_err_deg": round(self.max_fk_ori_err_deg, 5),
            "q_home_self_collision_free": self.q_home_self_collision_free,
            "obstacle_plan_passed": self.obstacle_plan_passed,
            "min_obstacle_clearance_m": (
                round(self.min_obstacle_clearance_m, 6)
                if self.min_obstacle_clearance_m is not None
                else None
            ),
            "failures": list(self.failures),
        }


def _env_sim_fk(env: Any, q: np.ndarray, *, arm: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate world-frame ``(pos[3], R[3,3])`` of ``env`` at joint configuration ``q`` without mutating sim."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if hasattr(env, "compute_fk"):
        pos, quat = env.compute_fk(q_arr, arm=arm) if arm else env.compute_fk(q_arr)
        return np.asarray(pos, dtype=np.float64).reshape(3), quat_wxyz_to_matrix(quat)
    if hasattr(env, "fk"):
        out = env.fk(q_arr)
        pos = np.asarray(out[0], dtype=np.float64).reshape(3)
        ori = np.asarray(out[1], dtype=np.float64)
        R = ori if ori.shape == (3, 3) else quat_wxyz_to_matrix(ori)
        return pos, R
    if hasattr(env, "model") and hasattr(env, "joint_qpos_idx") and hasattr(env, "ee_site_id"):
        import mujoco  # type: ignore[import-untyped]

        d_tmp = mujoco.MjData(env.model)
        if hasattr(env, "data"):
            d_tmp.qpos[:] = env.data.qpos[:]
        d_tmp.qpos[env.joint_qpos_idx[: len(q_arr)]] = q_arr
        mujoco.mj_kinematics(env.model, d_tmp)
        pos = d_tmp.site_xpos[env.ee_site_id].copy()
        R = d_tmp.site_xmat[env.ee_site_id].reshape(3, 3).copy()
        return pos, R
    raise TypeError(f"Env {type(env).__name__} does not expose compute_fk/fk or MuJoCo model+ee_site_id")


def _env_joint_limits(env: Any, dof: int, q_home: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(env, "joint_limits_rad"):
        lims = np.asarray(env.joint_limits_rad, dtype=np.float64).reshape(dof, 2)
        return lims[:, 0], lims[:, 1]
    if hasattr(env, "_joint_limits_rad"):
        lims = np.asarray(env._joint_limits_rad, dtype=np.float64).reshape(dof, 2)
        return lims[:, 0], lims[:, 1]
    if hasattr(env, "model") and hasattr(env, "joint_qpos_idx"):
        qpos_idx = np.asarray(env.joint_qpos_idx[:dof], dtype=int)
        qpos_adr = getattr(env.model, "jnt_qposadr", None)
        if qpos_adr is not None:
            adr_list = np.asarray(qpos_adr, dtype=int).tolist()
            jnt_ids = [adr_list.index(int(q)) if int(q) in adr_list else int(q) for q in qpos_idx]
        else:
            jnt_ids = qpos_idx.tolist()
        lims = np.asarray(env.model.jnt_range[jnt_ids], dtype=np.float64).reshape(dof, 2)
        return lims[:, 0], lims[:, 1]
    return q_home - 0.6, q_home + 0.6


def verify_curobo_embodiment_alignment(
    env: Any,
    curobo_planner: CuroboPlannerProtocol,
    *,
    n_samples: int = 20,
    fk_pos_tol_m: float = 1e-3,
    fk_ori_tol_deg: float = 0.5,
    target_pos_tol_m: float = 0.015,
    target_ori_tol_rad: float = 0.15,
    seed: int = 42,
    arm: str | None = None,
    synthetic_target_q: np.ndarray | None = None,
    synthetic_obstacle_world: dict[str, Any] | None = None,
    raise_on_fail: bool = False,
) -> AlignmentVerificationResult:
    """Mandatory 3-part mathematical verification gate for any ``(env, curobo_planner)`` pair.

    1. **FK residual gate**: across ``n_samples`` valid joint configs (including ``q_home``),
       ``||p_curobo_world(q) - p_sim_world(q)||_2 < fk_pos_tol_m`` (1 mm) and
       ``ori_err < fk_ori_tol_deg`` (0.5 deg), accounting for full 4x4 ``base_to_world``.
    2. **Self-collision gate**: ``q_home`` is strictly self-collision-free.
    3. **Obstacle-avoidance planning gate**: plans around a synthetic cuboid between
       ``q_home`` and a reachable target; checks joint limits, start-at-home, goal
       arrival tolerance, and strictly positive clearance from the cuboid.
    """
    q_home = np.asarray(
        env.q_home[arm] if isinstance(getattr(env, "q_home", None), dict) else env.q_home,
        dtype=np.float64,
    ).reshape(-1)
    dof = len(q_home)
    T_b2w = _env_base_to_world(env, arm=arm)
    q_low, q_high = _env_joint_limits(env, dof, q_home)
    margin = np.minimum(0.15, 0.1 * (q_high - q_low))
    samp_low = q_low + margin
    samp_high = q_high - margin

    rng = np.random.default_rng(seed)
    samples = [q_home.copy()]
    for _ in range(max(0, n_samples - 1)):
        # Sample moderate perturbations around q_home clipped safely inside limits
        q_rand = np.clip(q_home + rng.uniform(-0.45, 0.45, size=dof), samp_low, samp_high)
        samples.append(q_rand)

    failures: list[str] = []
    max_pos_err = 0.0
    max_ori_err_deg = 0.0

    # --- Gate 1: FK Residual ---
    for idx, q in enumerate(samples):
        p_sim, R_sim = _env_sim_fk(env, q, arm=arm)
        p_cb_b, q_cb_b = curobo_planner.compute_fk(q, arm=arm)
        p_cb_w, q_cb_w = pose_base_to_world(p_cb_b, q_cb_b, T_b2w)
        R_cb_w = quat_wxyz_to_matrix(q_cb_w)
        p_err = float(np.linalg.norm(p_cb_w - p_sim))
        o_err_deg = float(np.rad2deg(orientation_error_rad(R_cb_w, R_sim)))
        max_pos_err = max(max_pos_err, p_err)
        max_ori_err_deg = max(max_ori_err_deg, o_err_deg)
        if p_err >= fk_pos_tol_m:
            failures.append(f"FK pos residual exceeded at sample {idx}: {p_err:.6f} m >= {fk_pos_tol_m:.6f} m")
        if o_err_deg >= fk_ori_tol_deg:
            failures.append(f"FK ori residual exceeded at sample {idx}: {o_err_deg:.4f} deg >= {fk_ori_tol_deg:.4f} deg")

    # --- Gate 2: Self-Collision at q_home ---
    self_ok, self_cost = curobo_planner.check_self_collision(q_home, arm=arm)
    if not self_ok:
        failures.append(f"Self-collision check failed at q_home (cost={self_cost:.6f})")

    # --- Gate 3: Obstacle-Avoidance Planning ---
    p_home, _ = _env_sim_fk(env, q_home, arm=arm)
    if synthetic_target_q is not None:
        q_tgt = np.asarray(synthetic_target_q, dtype=np.float64).reshape(dof)
    else:
        delta = np.zeros(dof, dtype=np.float64)
        delta[0] = 0.90 if (q_home[0] + 0.90) <= samp_high[0] else -0.90
        if dof >= 4:
            delta[3] = -0.20 if (q_home[3] - 0.20) >= samp_low[3] else 0.20
        q_tgt = np.clip(q_home + delta, samp_low, samp_high)

    p_tgt_w, R_tgt_w = _env_sim_fk(env, q_tgt, arm=arm)
    quat_tgt_w = matrix_to_quat_wxyz(R_tgt_w)

    if synthetic_obstacle_world is not None:
        obs_w = dict(synthetic_obstacle_world)
    else:
        mid_w = 0.5 * (p_home + p_tgt_w)
        obs_w = {
            "name": "verify_gate_cuboid",
            "center_m": mid_w.tolist(),
            "dims_m": [0.06, 0.06, 0.14],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        }

    c_b, d_b, q_b = cuboid_world_to_base(
        obs_w["center_m"],
        obs_w["dims_m"],
        obs_w.get("quat_wxyz"),
        T_b2w,
        margin_m=0.0,
    )
    obs_base = [
        {
            "name": obs_w.get("name", "verify_gate_cuboid"),
            "center_base": c_b.tolist(),
            "dims_m": d_b.tolist(),
            "quat_wxyz_base": q_b.tolist(),
        }
    ]
    tgt_pose_base = pose_world_to_base(p_tgt_w, quat_tgt_w, T_b2w)

    plan_res = curobo_planner.plan_motion(
        target_poses_base=[tgt_pose_base],
        start_q=q_home,
        obstacles_base=obs_base,
        max_waypoints=48,
        max_attempts=5,
        arm=arm,
    )

    obstacle_plan_passed = True
    min_clearance: float | None = None
    wps = np.asarray(plan_res.get("q_waypoints") or [], dtype=np.float64)
    if not bool(plan_res.get("success", False)) or wps.ndim != 2 or len(wps) < 2 or wps.shape[1] != dof:
        obstacle_plan_passed = False
        failures.append(f"Obstacle-avoidance plan failed: {plan_res.get('error') or 'no trajectory'}")
    else:
        if np.any(wps < (q_low - 1e-3)) or np.any(wps > (q_high + 1e-3)):
            obstacle_plan_passed = False
            failures.append("Planned waypoints violated joint limits")
        start_err = float(np.max(np.abs(wps[0] - q_home)))
        if start_err > 0.05:
            obstacle_plan_passed = False
            failures.append(f"Trajectory does not start at q_home (max diff={start_err:.4f} rad)")

        p_end, R_end = _env_sim_fk(env, wps[-1], arm=arm)
        end_pos_err = float(np.linalg.norm(p_end - p_tgt_w))
        end_ori_err = orientation_error_rad(R_end, R_tgt_w)
        if end_pos_err > target_pos_tol_m:
            obstacle_plan_passed = False
            failures.append(f"Final waypoint pos error {end_pos_err:.5f} m > {target_pos_tol_m:.5f} m")
        if end_ori_err > target_ori_tol_rad:
            obstacle_plan_passed = False
            failures.append(f"Final waypoint ori error {end_ori_err:.5f} rad > {target_ori_tol_rad:.5f} rad")

        # Dense EE clearance check against the synthetic obstacle cuboid
        dense_qs: list[np.ndarray] = []
        for i in range(len(wps) - 1):
            for alpha in np.linspace(0.0, 1.0, 5, endpoint=(i == len(wps) - 2)):
                dense_qs.append((1.0 - alpha) * wps[i] + alpha * wps[i + 1])

        min_clr = float("inf")
        for q_step in dense_qs:
            p_step, _ = _env_sim_fk(env, q_step, arm=arm)
            d = point_to_cuboid_signed_distance(
                p_step,
                obs_w["center_m"],
                obs_w["dims_m"],
                obs_w.get("quat_wxyz"),
            )
            min_clr = min(min_clr, d)
        min_clearance = min_clr
        if min_clr <= 0.0:
            obstacle_plan_passed = False
            failures.append(f"Planned path penetrated synthetic obstacle cuboid (min clearance={min_clr:.5f} m)")

        if hasattr(curobo_planner, "check_scene_collision"):
            scene_ok, pen_cost = curobo_planner.check_scene_collision(wps, obstacles_base=obs_base)
            if not scene_ok:
                obstacle_plan_passed = False
                failures.append(f"Planner scene collision check failed along trajectory (pen={pen_cost:.5f})")

    passed = len(failures) == 0
    result = AlignmentVerificationResult(
        passed=passed,
        n_fk_samples=len(samples),
        max_fk_pos_err_m=max_pos_err,
        max_fk_ori_err_deg=max_ori_err_deg,
        q_home_self_collision_free=self_ok,
        obstacle_plan_passed=obstacle_plan_passed,
        min_obstacle_clearance_m=min_clearance,
        failures=failures,
    )
    if raise_on_fail and not passed:
        raise RuntimeError("cuRobo embodiment alignment gate failed: " + "; ".join(failures))
    return result
