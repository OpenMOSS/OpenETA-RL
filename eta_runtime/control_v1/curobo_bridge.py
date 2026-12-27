"""Public cuRobo façade, workspace export, RPC client, and read-only MCP tools."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import http.client
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess  # noqa: F401
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

try:
    from pydantic import AliasChoices, BeforeValidator, Field, model_validator

    from .schemas import CUROBO_MCP_COLLISION_SCOPE, _StrictModel, _coerce_json_list, validate_unit_quat_wxyz
except ImportError:  # pragma: no cover — minimal cuRobo RPC client environments need no Pydantic
    AliasChoices = lambda *a, **kw: None  # type: ignore[misc, assignment]
    BeforeValidator = lambda *a, **kw: None  # type: ignore[misc, assignment]
    Field = lambda *a, **kw: None  # type: ignore[misc, assignment]
    model_validator = lambda *a, **kw: (lambda fn: fn)  # type: ignore[misc, assignment]
    _StrictModel = object  # type: ignore[misc, assignment]
    _coerce_json_list = lambda v: v  # type: ignore[misc, assignment]
    validate_unit_quat_wxyz = lambda v: None  # type: ignore[misc, assignment]
    CUROBO_MCP_COLLISION_SCOPE = ""

_JsonList = BeforeValidator(_coerce_json_list)

try:
    from mcp.types import CallToolResult, ToolAnnotations  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover — RPC server venvs need no mcp
    CallToolResult = Any  # type: ignore[misc, assignment]
    ToolAnnotations = Any  # type: ignore[misc, assignment]

from . import SCHEMA_VERSION

from ._curobo_local import (
    LocalCuroboV09Backend as LocalCuroboV09Backend,
    _CUDA_PLANNER_LOCK as _CUDA_PLANNER_LOCK,
    _LIB_MAX_GOALSET,
    _LIB_MAX_POSES,
    _LIB_MAX_WAYPOINTS,
    _LIB_ROUND_PRIMITIVE_CAPACITY,
    _MAX_ATTACHED_SPHERES,
    _LocalCuroboBackend as _LocalCuroboBackend,
    _disable_curobo_runtime_cuda_graphs as _disable_curobo_runtime_cuda_graphs,
    _filter_exempt_obstacles_base as _filter_exempt_obstacles_base,
    _format_curobo_failure_error as _format_curobo_failure_error,
    _guard_and_sanitize_planner_result as _guard_and_sanitize_planner_result,
    _has_non_finite_numbers as _has_non_finite_numbers,
    _is_cuboid_cache_full_error as _is_cuboid_cache_full_error,
    _is_cuda_graph_or_stream_error as _is_cuda_graph_or_stream_error,
    _is_protected_support_obstacle as _is_protected_support_obstacle,
    _non_finite_planner_failure as _non_finite_planner_failure,
    _plan_target_pose_errors as _plan_target_pose_errors,
    _points_to_cuboid_signed_distance as _points_to_cuboid_signed_distance,
    _quantize_plan_traj_4dp as _quantize_plan_traj_4dp,
    _reset_cuda_stream_state as _reset_cuda_stream_state,
    _sanitize_json_numbers as _sanitize_json_numbers,
    _start_drift_planner_failure as _start_drift_planner_failure,
    _subsample_segmented_trajectory as _subsample_segmented_trajectory,
    _subsample_trajectory as _subsample_trajectory,
    _waypoint_budget_planner_failure as _waypoint_budget_planner_failure,
)
from ._curobo_model import (
    ALOHA_AGILEX_LINK6_TO_TCP_TRANSFORM as ALOHA_AGILEX_LINK6_TO_TCP_TRANSFORM,
    AlignmentVerificationResult as AlignmentVerificationResult,
    CUROBO_WORLD_CUBOID_CACHE_CAPACITY as CUROBO_WORLD_CUBOID_CACHE_CAPACITY,
    CuroboPlannerProtocol as CuroboPlannerProtocol,
    DEFAULT_COLLISION_MARGIN_M as DEFAULT_COLLISION_MARGIN_M,
    DEFAULT_PANDA_JOINT_NAMES as DEFAULT_PANDA_JOINT_NAMES,
    DEFAULT_PANDA_LIMITS_RAD as DEFAULT_PANDA_LIMITS_RAD,
    DEFAULT_PANDA_Q_HOME as DEFAULT_PANDA_Q_HOME,
    DEFAULT_URDF_CACHE_DIR as DEFAULT_URDF_CACHE_DIR,
    EMBODIMENT_REGISTRY as EMBODIMENT_REGISTRY,
    EmbodimentCuroboSpec as EmbodimentCuroboSpec,
    MAX_CUROBO_OBSTACLES as MAX_CUROBO_OBSTACLES,
    MAX_CUROBO_WAYPOINTS as MAX_CUROBO_WAYPOINTS,
    MAX_CUROBO_WAYPOINTS_LEAN as MAX_CUROBO_WAYPOINTS_LEAN,
    PANDA_HAND_TO_CALVIN_TCP_APPROX as PANDA_HAND_TO_CALVIN_TCP_APPROX,
    PANDA_HAND_TO_GRIP_SITE_TRANSFORM as PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
    PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM as PANDA_HAND_TO_MANISKILL_TCP_TRANSFORM,
    PANDA_HAND_TO_WIPER_TIP_TRANSFORM as PANDA_HAND_TO_WIPER_TIP_TRANSFORM,
    _ALOHA_AGILEX_LINK_SPHERES as _ALOHA_AGILEX_LINK_SPHERES,
    _ERROR_COUNTERS as _ERROR_COUNTERS,
    _ERROR_COUNTERS_LOCK as _ERROR_COUNTERS_LOCK,
    _FINGER_HALF_WIDTH_BUCKETS_M as _FINGER_HALF_WIDTH_BUCKETS_M,
    _MAX_FINGER_VARIANTS as _MAX_FINGER_VARIANTS,
    _aloha_fitted_spheres_for_link as _aloha_fitted_spheres_for_link,
    _apply_finger_half_width_to_yml_dict as _apply_finger_half_width_to_yml_dict,
    _env_base_to_world as _env_base_to_world,
    _env_joint_limits as _env_joint_limits,
    _env_sim_fk as _env_sim_fk,
    _live_finger_half_width as _live_finger_half_width,
    _maybe_clamp_franka_urdf_limits as _maybe_clamp_franka_urdf_limits,
    _parse_xyz as _parse_xyz,
    _quantize_finger_half_width as _quantize_finger_half_width,
    _record_curobo_error as _record_curobo_error,
    _strip_attached_object_from_kinematics as _strip_attached_object_from_kinematics,
    _urdf_collision_spheres_for_link as _urdf_collision_spheres_for_link,
    aabb_world_to_base as aabb_world_to_base,
    build_curobo_config_from_urdf as build_curobo_config_from_urdf,
    cuboid_world_to_base as cuboid_world_to_base,
    find_sawyer_urdf as find_sawyer_urdf,
    find_upstream_franka_yml as find_upstream_franka_yml,
    generate_tier_a_franka_curobo_yml as generate_tier_a_franka_curobo_yml,
    get_curobo_error_counters as get_curobo_error_counters,
    invert_se3 as invert_se3,
    mat4_from_pos_quat_wxyz as mat4_from_pos_quat_wxyz,
    matrix_to_quat_wxyz as matrix_to_quat_wxyz,
    normalize_quat_wxyz as normalize_quat_wxyz,
    orientation_error_rad as orientation_error_rad,
    point_to_cuboid_signed_distance as point_to_cuboid_signed_distance,
    pos_quat_wxyz_from_mat4 as pos_quat_wxyz_from_mat4,
    pose_base_to_world as pose_base_to_world,
    pose_world_to_base as pose_world_to_base,
    quat_wxyz_to_matrix as quat_wxyz_to_matrix,
    resolve_relative_urdf_in_yml_text as resolve_relative_urdf_in_yml_text,
    verify_curobo_embodiment_alignment as verify_curobo_embodiment_alignment,
)

logger = logging.getLogger(__name__)

_SERVER_EXPORTS = frozenset(
    (
        "DEFAULT_CUROBO_RPC_SOCKET", "DEFAULT_CUROBO_RPC_LOCK", "DEFAULT_RPC_POOL_MAX_ENTRIES",
        "_CuroboRpcDispatcher", "_UnixThreadingServer", "_bind_private_rpc_socket", "_rpc_handler",
        "EpisodeCuroboProxyServer", "CuroboRpcServer", "_resolve_curobo_rpc_python",
        "_curobo_pid_path", "_read_daemon_pid", "_write_daemon_pid", "_is_daemon_pid_alive",
        "_kill_and_reap_proc", "_daemon_log_tail", "ensure_local_curobo_rpc_server", "_main",
    )
)


def _load_curobo_server() -> Any:
    from . import _curobo_server

    return _curobo_server


def _ensure_local_rpc_server(*args: Any, **kwargs: Any) -> str:
    fn = globals().get("ensure_local_curobo_rpc_server") or _load_curobo_server().ensure_local_curobo_rpc_server
    return fn(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name in _SERVER_EXPORTS:
        return getattr(_load_curobo_server(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_LIB_BODY_LIMIT = 2 * 1024 * 1024
_LIB_ROBOT_FIELDS = {"robot_yml_path", "robot_yml_content", "yml_sha256", "tool_frame"}
_LIB_OPS = {
    "/lib/fk": ("lib_compute_kinematics", {"q_batch"}, {"tool_frames", "scene_dict", "compute_spheres", "compute_jacobian"}),
    "/lib/metadata": ("lib_metadata", set(), set()),
    "/lib/check_collision": ("lib_check_collision", {"q_batch"}, {"op", "attached_spheres"}),
    "/lib/solve_ik": (
        "lib_solve_ik",
        {"goal_poses_by_frame"},
        {
            "current_q", "seed_q", "return_seeds", "run_optimizer", "max_batch_size", "max_goalset", "planner_ik",
            "num_seeds", "num_ik_seeds", "num_trajopt_seeds", "position_tolerance",
            "orientation_tolerance", "interpolation_dt", "optimizer_collision_activation_distance",
            "random_seed", "attached_spheres",
        },
    ),
    "/lib/plan_motion": (
        "lib_plan_motion",
        {"mode", "current_q"},
        {
            "max_attempts", "max_goalset", "always_run_trajopt", "run_trajopt_on_graph_seed", "enable_trajopt",
            "num_ik_seeds", "num_trajopt_seeds", "position_tolerance", "orientation_tolerance",
            "interpolation_dt", "optimizer_collision_activation_distance", "random_seed", "attached_spheres",
        },
    ),
}
_LIB_PLAN_OPTIONS = {
    "pose": (
        "goal_poses_by_frame", {"use_implicit_goal", "enable_graph_attempt", "finetune_attempts", "outer_iterations"},
    ),
    "cspace": ("goal_q", {"enable_graph_attempt", "finetune_attempts"}),
    "waypoints": (
        "goal_poses_by_frame", {"path_tolerance", "final_tolerance", "finetune_attempts",
                                "outer_iterations", "track_orientation"},
    ),
}


def stage_curobo_client_pkg(dst_dir: Path) -> Path:
    """Stage the import root in the episode's short directory before launching the child."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    dst_dir.chmod(0o755)
    target = dst_dir / "curobo"
    here = Path(__file__).resolve().parent
    src_pkg = here / "curobo_client_pkg" / "curobo"
    if not src_pkg.is_dir():
        src_pkg = here.parent / "curobo_client_pkg" / "curobo"
    shutil.copytree(src_pkg, target,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in (target, *target.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    return dst_dir


def _lib_numeric(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if (not array.size or array.dtype.kind not in "iuf" or not np.isfinite(array).all()
            or (np.abs(array.astype(np.float64)) > np.finfo(np.float32).max).any()):
        raise ValueError("expected a nonempty finite numeric array")
    return array.astype(np.float32, copy=False)


def _lib_name(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 256 and "\x00" not in value


def _validate_lib_scene(scene: Any) -> None:
    fields = {
        "cuboid": {"dims"},
        "sphere": {"radius"},
        "capsule": {"radius", "base", "tip"},
        "cylinder": {"radius", "height"},
    }
    if not isinstance(scene, dict) or scene.keys() - fields.keys():
        raise ValueError("scene_dict must contain only cuboids, spheres, capsules and cylinders")
    names = set()
    count = 0
    for kind, items in scene.items():
        limit = 128 if kind == "cuboid" else _LIB_ROUND_PRIMITIVE_CAPACITY
        if not isinstance(items, list) or len(items) > limit:
            raise ValueError(f"scene supports at most {limit} {kind} obstacles")
        count += len(items)
        for obj in items:
            if not isinstance(obj, dict) or obj.keys() != fields[kind] | {"pose", "name"}:
                raise ValueError(f"invalid {kind} obstacle")
            name = obj["name"]
            if not _lib_name(name) or name in names:
                raise ValueError("obstacle names must be unique nonempty strings")
            names.add(name)
            pose = _lib_numeric(obj["pose"])
            if pose.shape != (7,) or not pose[3:].any():
                raise ValueError("obstacle pose must be xyz + a nonzero wxyz quaternion")
            for dim in fields[kind]:
                size = _lib_numeric(obj[dim])
                if dim in ("base", "tip"):
                    if size.shape != (3,):
                        raise ValueError(f"invalid obstacle {dim}")
                elif size.shape != ((3,) if dim == "dims" else ()) or (size <= 0).any():
                    raise ValueError(f"invalid obstacle {dim}")
    if len(scene.get("capsule", [])) + len(scene.get("sphere", [])) > _LIB_ROUND_PRIMITIVE_CAPACITY:
        raise ValueError(f"scene supports at most {_LIB_ROUND_PRIMITIVE_CAPACITY} sphere + capsule obstacles")
    if count > 128:
        raise ValueError("scene supports at most 128 primitives")


_LIB_MAX_Q_BATCH = 2048


def _validate_lib_joints(value: Any, *, allow_horizon: bool = False, max_configs: int = 64) -> tuple[int, ...]:
    state = value if isinstance(value, dict) else {"position": value}
    if "position" not in state or state.keys() - {"position", "joint_names", "velocity", "acceleration", "jerk", "dt"}:
        raise ValueError("invalid joint state fields")
    q = _lib_numeric(state["position"])
    if not 1 <= q.ndim <= (3 if allow_horizon else 2) or q.shape[-1] > 64 or q.size > max_configs * q.shape[-1]:
        raise ValueError(f"expected at most {max_configs} joint configurations of at most 64 joints")
    names = state.get("joint_names")
    if names is not None and (
        not isinstance(names, list) or len(names) != q.shape[-1] or not all(map(_lib_name, names))
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid joint names")
    for field in ("velocity", "acceleration", "jerk", "dt"):
        if field in state:
            shape = _lib_numeric(state[field]).shape
            if (field != "dt" and shape != q.shape) or (field == "dt" and shape not in ((), q.shape[:1], (1,))):
                raise ValueError(f"invalid joint {field} shape")
    return q.shape


def _validate_attached_spheres(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) > _MAX_ATTACHED_SPHERES:
        raise ValueError(f"attached_spheres must be a list of at most {_MAX_ATTACHED_SPHERES} [x, y, z, radius_m] entries")
    out: list[list[float]] = []
    for item in value:
        _lib_numeric(item)
        arr = np.asarray(item, dtype=np.float64)
        if arr.shape != (4,):
            raise ValueError("each attached_spheres entry must be [x, y, z, radius_m]")
        x, y, z, r = (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
        if max(abs(x), abs(y), abs(z)) > 1.0:
            raise ValueError("attached_spheres center coordinates in tool_frame must lie within [-1.0, 1.0] m")
        if not (0.0 < r <= 0.5):
            raise ValueError("attached_spheres radius_m must be in (0.0, 0.5]")
        out.append([x, y, z, r])
    return out


def _validate_lib_call(endpoint: str, body: Any, *, robot_fields: set[str]) -> dict[str, Any]:
    if endpoint not in _LIB_OPS or not isinstance(body, dict):
        raise ValueError("expected a /lib operation and a JSON object")
    _, required, optional = _LIB_OPS[endpoint]
    if endpoint == "/lib/plan_motion":
        mode = body.get("mode")
        if not isinstance(mode, str) or mode not in _LIB_PLAN_OPTIONS:
            raise ValueError("invalid motion planning mode")
        target, options = _LIB_PLAN_OPTIONS[mode]
        required = required | {target}
        optional = optional | options
        if mode == "waypoints":
            required = required | {"path_tolerance", "final_tolerance"}
    if endpoint not in ("/lib/fk", "/lib/metadata"):
        required = required | {"scene_dict"}
    if required - body.keys() or body.keys() - (required | optional | robot_fields):
        raise ValueError("unexpected or missing cuRobo request fields")
    args = {key: value for key, value in body.items() if key not in robot_fields}
    if "scene_dict" in args:
        _validate_lib_scene(args["scene_dict"])
    batch = 1
    num_goalset = 1
    if "goal_poses_by_frame" in args:
        goals = args["goal_poses_by_frame"]
        if not isinstance(goals, dict) or not 1 <= len(goals) <= 16 or not all(map(_lib_name, goals)):
            raise ValueError("expected poses for 1 to 16 tool frames")
        shape = None
        is_waypoints = args.get("mode") == "waypoints"
        max_poses = _LIB_MAX_WAYPOINTS if is_waypoints else _LIB_MAX_POSES
        for value in goals.values():
            poses = _lib_numeric(value)
            if poses.ndim in (1, 2):
                poses = np.atleast_2d(poses)[:, None, None, :]
            if (
                poses.ndim != 4
                or poses.shape[-1] != 7
                or not (1 <= poses.shape[-2] <= _LIB_MAX_GOALSET)
                or not poses[..., 3:].any(axis=-1).all()
            ):
                raise ValueError(
                    f"expected base-frame poses shaped [batch, horizon, num_goalset <= {_LIB_MAX_GOALSET}, 7]"
                )
            batch, horizon, num_goalset = poses.shape[:3]
            if is_waypoints and num_goalset != 1:
                raise ValueError("waypoints mode requires num_goalset == 1")
            if endpoint == "/lib/plan_motion" and batch != 1:
                raise ValueError(
                    f"plan_motion requires batch=1 (got shape {list(poses.shape)}); "
                    "for waypoints, pass GoalToolPose shaped [1, H, L, G, 3/4] "
                    "(or ToolPose shaped [1, H, L, 3/4].as_goal()) (horizon H on axis 1, not batch axis 0)"
                )
            if (
                (not is_waypoints and horizon != 1)
                or batch * horizon > max_poses
                or shape not in (None, poses.shape)
            ):
                raise ValueError(f"inconsistent pose shapes or more than {max_poses} poses per frame")
            shape = poses.shape
    for field in ("q_batch", "current_q", "goal_q"):
        if field in args and (args[field] is not None or field != "current_q" or endpoint != "/lib/solve_ik"):
            max_cfg = _LIB_MAX_Q_BATCH if field == "q_batch" else 64
            shape = _validate_lib_joints(args[field], allow_horizon=field == "q_batch", max_configs=max_cfg)
            if field != "q_batch" and (shape[0] if len(shape) == 2 else 1) != batch:
                raise ValueError(f"{field} batch does not match the request")
    if args.get("seed_q") is not None:
        seed = _lib_numeric(args["seed_q"])
        if seed.ndim != 3 or seed.shape[0] != batch or seed.shape[1] > 128 or seed.shape[2] > 64:
            raise ValueError("seed_q must have shape [batch, seeds <= 128, joints <= 64]")
    frames = args.get("tool_frames")
    if frames is not None and (not isinstance(frames, list) or not 1 <= len(frames) <= 16
                               or not all(map(_lib_name, frames)) or len(set(frames)) != len(frames)):
        raise ValueError("invalid tool_frames")
    if "op" in args and (not isinstance(args["op"], str) or args["op"] not in ("both", "validate", "distances")):
        raise ValueError("op must be one of 'both', 'validate', or 'distances'")
    for nullable in ("max_batch_size", "max_goalset", "num_ik_seeds", "num_trajopt_seeds", "attached_spheres"):
        if nullable in args and args[nullable] is None:
            args.pop(nullable)
    if "attached_spheres" in args:
        args["attached_spheres"] = _validate_attached_spheres(args["attached_spheres"])
    for field, low, high in (
        ("return_seeds", 1, 128), ("max_batch_size", 1, _LIB_MAX_POSES),
        ("max_goalset", 1, _LIB_MAX_GOALSET),
        ("max_attempts", 1, 50), ("outer_iterations", 1, 20),
        ("enable_graph_attempt", -1, 20), ("finetune_attempts", 0, 20),
        ("num_seeds", 1, 128), ("num_ik_seeds", 1, 128), ("num_trajopt_seeds", 1, 32),
        ("random_seed", 0, 2**31 - 1),
    ):
        if field in args and (type(args[field]) is not int or not low <= args[field] <= high):
            raise ValueError(f"{field} must be an integer in [{low}, {high}]")
    for field, low_f, high_f in (
        ("position_tolerance", 1e-5, 0.2),
        ("orientation_tolerance", 1e-4, 1.5),
        ("interpolation_dt", 0.005, 0.2),
        ("optimizer_collision_activation_distance", 0.0, 0.2),
    ):
        if field in args:
            fv = args[field]
            if type(fv) not in (int, float) or not math.isfinite(float(fv)) or not (low_f <= float(fv) <= high_f):
                raise ValueError(f"{field} must be a finite number in [{low_f}, {high_f}]")
            args[field] = float(fv)
    for field in ("path_tolerance", "final_tolerance"):
        if field in args:
            tolerance = _lib_numeric(args[field])
            if tolerance.shape != (2,) or (tolerance <= 0).any():
                raise ValueError(f"{field} must contain positive position and rotation tolerances")
    for field in (
        "track_orientation", "run_optimizer", "use_implicit_goal",
        "compute_spheres", "compute_jacobian", "planner_ik",
        "always_run_trajopt", "run_trajopt_on_graph_seed", "enable_trajopt",
    ):
        if field in args and type(args[field]) is not bool:
            raise ValueError(f"{field} must be a boolean")
    if endpoint == "/lib/solve_ik":
        if "max_batch_size" in args and batch > args["max_batch_size"]:
            raise ValueError(f"goal batch_size={batch} exceeds max_batch_size={args['max_batch_size']}")
        if "max_goalset" in args and num_goalset > args["max_goalset"]:
            raise ValueError(f"goal num_goalset={num_goalset} exceeds max_goalset={args['max_goalset']}")
    elif endpoint == "/lib/plan_motion":
        if "max_goalset" in args and num_goalset > args["max_goalset"]:
            raise ValueError(f"goal num_goalset={num_goalset} exceeds max_goalset={args['max_goalset']}")
    return args


def resolve_embodiment_spec(env_or_key: Any, *, arm: str | None = None) -> EmbodimentCuroboSpec:
    """Resolve an active ``control_v1`` env instance or registry key to its ``EmbodimentCuroboSpec``."""
    if isinstance(env_or_key, str):
        key = env_or_key.strip().lower()
        if key in EMBODIMENT_REGISTRY:
            return EMBODIMENT_REGISTRY[key]
        if key == "robotwin":
            return EMBODIMENT_REGISTRY[f"robotwin_{arm or 'right'}"]
        if key == "maniskill3_dual_panda":
            return EMBODIMENT_REGISTRY[f"maniskill3_dual_panda_{arm or 'left'}"]
        raise KeyError(f"Unknown embodiment key {env_or_key!r}; known: {sorted(EMBODIMENT_REGISTRY)}")

    cls_name = type(env_or_key).__name__
    mapping = {
        "ObstacleWipeEnv": "obstacle_wipe",
        "RobosuitePandaEnv": "robosuite",
        "LiberoPandaEnv": "libero",
        "RoboCasaPandaEnv": "robocasa",
        "CalvinControlV1Env": "calvin",
        "RobommePandaEnv": "robomme",
        "MolmoSpacesEnv": "molmospaces",
        "VLABenchEnv": "vlabench",
        "MetaWorldSawyerEnv": "metaworld",
    }
    if cls_name in mapping:
        return EMBODIMENT_REGISTRY[mapping[cls_name]]
    if cls_name == "RoboTwinEnv":
        sel = arm or getattr(env_or_key, "_active_arm", None) or "right"
        if sel not in ("left", "right"):
            sel = "right"
        return EMBODIMENT_REGISTRY[f"robotwin_{sel}"]
    if cls_name == "SimplerControlV1Env":
        if getattr(env_or_key, "is_google_robot", True):
            return EMBODIMENT_REGISTRY["simpler_google_robot"]
        return EMBODIMENT_REGISTRY["simpler_widowx"]
    if cls_name == "ManiSkill3Env":
        uid = str(getattr(env_or_key, "robot_uid", "panda")).lower()
        if uid in ("panda", "panda_wristcam"):
            return EMBODIMENT_REGISTRY["maniskill3_panda"]
        if uid == "panda_stick":
            return EMBODIMENT_REGISTRY["maniskill3_panda_stick"]
        if uid in ("xarm6", "xarm6_robotiq"):
            return EMBODIMENT_REGISTRY["maniskill3_xarm6"]
        if uid == "so100":
            return EMBODIMENT_REGISTRY["maniskill3_so100"]
        if uid == "widowxai":
            return EMBODIMENT_REGISTRY["maniskill3_widowxai"]
        if uid == "fetch":
            return EMBODIMENT_REGISTRY["maniskill3_fetch"]
        if uid == "dual_panda":
            sel = arm or "left"
            return EMBODIMENT_REGISTRY[f"maniskill3_dual_panda_{sel}"]
    raise ValueError(f"Cannot resolve cuRobo embodiment spec for {cls_name!r}")


def _config_from_spec(
    urdf_path: Path, spec: EmbodimentCuroboSpec, *, output_urdf_dir: Path | None = None
) -> dict[str, Any]:
    return build_curobo_config_from_urdf(
        urdf_path, base_link=spec.base_link, tool_frame=spec.tool_frame, joint_names=spec.joint_names,
        default_q_home=spec.default_q_home, joint_limits_rad=spec.joint_limits_rad,
        parent_link_for_tool=spec.parent_link_for_tool, tool_fixed_transform=spec.tool_fixed_transform,
        output_urdf_dir=output_urdf_dir,
    )


def _write_workspace_yml(robot_dir: Path, spec: EmbodimentCuroboSpec, config: dict[str, Any]) -> Path:
    cfg = copy.deepcopy(config)
    kin = (cfg.get("robot_cfg") or {}).get("kinematics") if isinstance(cfg, dict) else None
    if isinstance(kin, dict) and isinstance(kin.get("urdf_path"), str) and kin["urdf_path"]:
        urdf_p = Path(kin["urdf_path"])
        if urdf_p.is_absolute():
            robot_root = robot_dir.resolve()
            resolved_urdf = urdf_p.resolve()
            if resolved_urdf.is_relative_to(robot_root):
                kin["urdf_path"] = resolved_urdf.relative_to(robot_root).as_posix()
            elif resolved_urdf.is_file():
                dst = robot_root / resolved_urdf.name
                if not dst.is_file():
                    shutil.copy2(resolved_urdf, dst)
                kin["urdf_path"] = dst.name
    path = robot_dir / f"{spec.embodiment_id}_curobo.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def export_curobo_workspace(
    env: Any,
    workspace_dir: Path | str,
    *,
    curobo_mode: bool,
    curobo_available: bool | None = None,
) -> dict[str, Any]:
    """Export robot-only cuRobo YAML(s) into ``workspace_dir/robot`` when ``curobo_mode=True``.

    When ``curobo_mode=False``, exports ZERO cuRobo files and returns
    ``curobo_available=False, curobo_robot_yml=None``.
    """
    base_to_w = _env_base_to_world(env)
    exported: dict[str, str] = {}

    def export_metadata(
        spec: EmbodimentCuroboSpec | None, base_to_world: np.ndarray, **arm_fields: Any,
    ) -> dict[str, Any]:
        return {
            "curobo_available": spec is not None and (curobo_available is None or bool(curobo_available)),
            "curobo_robot_yml": f"robot/{spec.embodiment_id}_curobo.yml" if spec else None,
            "curobo_tool_frame": spec.tool_frame if spec else None,
            **arm_fields,
            "base_to_world": np.round(base_to_world, 6).tolist(),
            "fk_verified": spec.fk_verified if spec else False,
            "exported_files": exported,
        }

    if not curobo_mode:
        return export_metadata(None, base_to_w)

    ws = Path(workspace_dir)
    robot_dir = ws / "robot"
    robot_dir.mkdir(parents=True, exist_ok=True)
    spec = resolve_embodiment_spec(env)
    env_q_home = getattr(env, "q_home", None)
    env_limits = getattr(env, "_joint_limits_rad", getattr(env, "joint_limits_rad", None))
    env_periodic = getattr(env, "periodic_joints", None)
    if env_periodic is None:
        init_meta = getattr(env, "_init_meta", None)
        if isinstance(init_meta, Mapping):
            env_periodic = init_meta.get("periodic_joints")

    def _attach_periodic_metadata(yml_cfg: dict[str, Any], target_spec: EmbodimentCuroboSpec) -> dict[str, Any]:
        if (
            isinstance(env_periodic, (list, tuple, np.ndarray))
            and len(env_periodic) == target_spec.arm_dof
            and any(bool(v) for v in env_periodic)
        ):
            yml_cfg["eta_periodic_joints"] = [bool(v) for v in env_periodic]
        return yml_cfg

    if spec.tier == "A" and spec.embodiment_id not in ("dual_panda_left", "dual_panda_right"):
        yml_dict = generate_tier_a_franka_curobo_yml(
            spec, q_home=env_q_home, joint_limits_rad=env_limits,
            finger_half_width_m=_live_finger_half_width(env, spec), output_urdf_dir=robot_dir,
        )
        _attach_periodic_metadata(yml_dict, spec)
        exported["curobo_yml_path"] = str(_write_workspace_yml(robot_dir, spec, yml_dict))
        clamped_urdf = robot_dir / f"{spec.embodiment_id}_curobo_clamped.urdf"
        if clamped_urdf.is_file():
            exported["curobo_clamped_urdf_path"] = str(clamped_urdf)
        return export_metadata(spec, base_to_w)

    # Tier-B / dual-arm URDF-derived export
    if spec.benchmark == "robotwin":
        urdf_path = robot_dir / "aloha_agilex.urdf"
        if not urdf_path.is_file():
            raise RuntimeError("RoboTwin curobo_mode=True requires robot/aloha_agilex.urdf in workspace.")
        arm_tool_frames: dict[str, str] = {}
        for arm_side in ("left", "right"):
            arm_spec = resolve_embodiment_spec(env, arm=arm_side)
            p = _write_workspace_yml(
                robot_dir, arm_spec, _config_from_spec(urdf_path, arm_spec, output_urdf_dir=robot_dir)
            )
            arm_tool_frames[arm_side] = arm_spec.tool_frame
            exported[f"curobo_{arm_side}_yml_path"] = str(p)
        active_arm = getattr(env, "_active_arm", "right")
        if active_arm not in ("left", "right"):
            active_arm = "right"
        primary_spec = resolve_embodiment_spec(env, arm=active_arm)
        exported["curobo_yml_path"] = exported[f"curobo_{active_arm}_yml_path"]
        return export_metadata(
            primary_spec, _env_base_to_world(env, arm=active_arm),
            curobo_left_tool_frame=arm_tool_frames["left"], curobo_right_tool_frame=arm_tool_frames["right"],
            curobo_default_arm=active_arm,
        )

    urdf_candidate: Path | None = None
    if spec.urdf_hint:
        cand = ws / spec.urdf_hint
        if cand.is_file():
            urdf_candidate = cand
    if urdf_candidate is None and spec.benchmark == "metaworld":
        urdf_candidate = find_sawyer_urdf()
    if urdf_candidate is None:
        raise RuntimeError(
            f"Embodiment {spec.embodiment_id!r} requires a robot URDF for curobo_mode=True, "
            "but none was exported or found."
        )
    yml_path = _write_workspace_yml(
        robot_dir, spec, _config_from_spec(urdf_candidate, spec, output_urdf_dir=robot_dir)
    )
    exported["curobo_yml_path"] = str(yml_path)
    return export_metadata(spec, base_to_w)


def patch_robot_spec_curobo_fields(spec_dict: dict[str, Any], curobo_meta: dict[str, Any]) -> dict[str, Any]:
    """Merge standard cuRobo fields into a ``robot_spec.json`` dictionary."""
    out = dict(spec_dict)
    out["curobo_available"] = bool(curobo_meta.get("curobo_available", False))
    out["curobo_robot_yml"] = curobo_meta.get("curobo_robot_yml")
    if curobo_meta.get("curobo_tool_frame") is not None or "curobo_tool_frame" not in out:
        out["curobo_tool_frame"] = curobo_meta.get("curobo_tool_frame")
    if "base_to_world" in curobo_meta:
        out["base_to_world"] = curobo_meta["base_to_world"]
    out["curobo_fk_verified"] = bool(curobo_meta.get("fk_verified", False))
    return out


_UNSUPPORTED_CUROBO_V07 = "cuRobo v0.7 is no longer supported; install cuRobo >= 0.9"


def detect_curobo_version() -> str | None:
    """Detect the CUDA-ready v2 API or recognize an obsolete MotionGen installation."""
    cuda_available = False
    try:
        import torch  # type: ignore[import-untyped]

        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass
    except Exception as exc:
        _record_curobo_error("curobo_probe_error", "Failed checking torch.cuda availability", exc)
    if cuda_available:
        try:
            from curobo.motion_planner import MotionPlanner  # type: ignore[import-untyped]  # noqa: F401

            return "0.9"
        except ImportError:
            pass
        except Exception as exc:
            _record_curobo_error("curobo_probe_error", "Failed probing cuRobo v0.9 MotionPlanner", exc)
    try:
        if find_spec("curobo.wrap.reacher.motion_gen") is not None:
            return "0.7"
    except ImportError:
        pass
    except Exception as exc:
        _record_curobo_error("curobo_probe_error", "Failed probing cuRobo v0.7 MotionGen", exc)
    return None


def _call_with_optional_ignore_obstacles(
    fn: Any,
    kwargs: dict[str, Any],
    ignore_obstacles: list[str] | None,
) -> dict[str, Any]:
    """Pass ``ignore_obstacles`` to native cuRobo backends; callers already pre-filter ``obstacles_base``."""
    if ignore_obstacles:
        owner = getattr(fn, "__self__", None)
        if isinstance(
            owner,
            (
                RemoteCuroboRpcBackend,
                LocalCuroboV09Backend,
                DualArmCuroboProxy,
            ),
        ):
            kwargs = {**kwargs, "ignore_obstacles": list(ignore_obstacles)}
    return fn(**kwargs)


# Shared Host/Node cuRobo RPC Client & Server (HTTP + Unix Domain Socket)
class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 client over AF_UNIX socket."""

    def __init__(self, socket_path: str, timeout: float = 60.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path
        self.peer_pid: int | None = None

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        if hasattr(socket, "SO_PEERCRED"):
            try:
                import struct

                creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                pid_val = int(struct.unpack("3i", creds)[0])
                if pid_val > 0:
                    self.peer_pid = pid_val
            except OSError:
                pass
        self.sock = sock


_TRANSIENT_RPC_EXC_TYPES: tuple[type[BaseException], ...] = (
    ConnectionRefusedError,
    FileNotFoundError,
    ConnectionResetError,
    BrokenPipeError,
    http.client.RemoteDisconnected,
)

_RESPAWN_RPC_EXC_TYPES = _TRANSIENT_RPC_EXC_TYPES


def _is_transient_rpc_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return False
    if isinstance(exc, _TRANSIENT_RPC_EXC_TYPES):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, _TRANSIENT_RPC_EXC_TYPES):
        return True
    return False


_HOST_PATH_RE = re.compile(r"(?:^|[\s'\"(=])/[A-Za-z0-9._-]+/")


class _RpcClientError(ValueError):
    """HTTP 400 client-input error returned by the host cuRobo RPC server."""


def _parse_rpc_error_message(raw: str) -> str:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), str) and parsed["error"].strip():
            return parsed["error"].strip()
    except Exception:
        pass
    return "invalid cuRobo request"


def _rpc_request(
    rpc_url: str,
    method: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    timeout_s: float = 45.0,
    max_retries: int = 1,
    retry_backoff_s: float = 0.2,
    out_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None

    if not rpc_url.startswith("unix://"):
        parsed = urllib.parse.urlparse(rpc_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported ETA_CUROBO_RPC_URL scheme: {rpc_url!r}")

    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        try:
            if rpc_url.startswith("unix://"):
                sock_path = rpc_url[len("unix://") :]
                conn = _UnixHTTPConnection(sock_path, timeout=timeout_s)
                try:
                    conn.request(method, endpoint, body=body, headers=headers)
                    if out_meta is not None and conn.peer_pid is not None:
                        out_meta["peer_pid"] = conn.peer_pid
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8")
                    if resp.status == 400:
                        raise _RpcClientError(_parse_rpc_error_message(raw))
                    if resp.status >= 400:
                        raise RuntimeError(f"cuRobo RPC {endpoint} HTTP {resp.status}: {raw}")
                    return json.loads(raw)
                finally:
                    conn.close()

            full_url = rpc_url.rstrip("/") + endpoint
            req = urllib.request.Request(full_url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    raw = exc.read().decode("utf-8", errors="replace")
                    raise _RpcClientError(_parse_rpc_error_message(raw)) from exc
                raise
        except BaseException as exc:
            if attempt + 1 < attempts and _is_transient_rpc_error(exc):
                delay = float(retry_backoff_s) * (2.0**attempt)
                time.sleep(min(delay, 2.0))
                continue
            raise


def canonicalize_urdf_path(
    urdf_path: Path | str,
    *,
    cache_dir: Path | str | None = None,
) -> Path:
    """Copy a URDF file into a content-addressed cache ``<cache_dir>/<sha256[:16]>.urdf`` atomically."""
    src = Path(urdf_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"URDF not found: {src}")
    raw = src.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    target_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("ETA_CUROBO_URDF_CACHE_DIR", str(DEFAULT_URDF_CACHE_DIR)))
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / f"{digest}.urdf"
    if not dst.is_file():
        tmp_path = target_dir / f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_path.write_bytes(raw)
            try:
                os.chmod(tmp_path, 0o644)
            except OSError:
                pass
            os.replace(tmp_path, dst)
        finally:
            tmp_path.unlink(missing_ok=True)
    return dst


def _canonicalize_robot_yml_content(
    yml_text: str,
    *,
    cache_dir: Path | str | None = None,
) -> tuple[str, str | None]:
    """Canonicalize ephemeral per-episode ``urdf_path`` inside robot YAML before hashing.

    Returns ``(canonical_yml_text, canonical_sha256)`` when a valid on-disk ``urdf_path`` was
    canonicalized, or ``(yml_text, None)`` when no URDF path rewrite applied.
    """
    try:
        parsed = yaml.load(yml_text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception as exc:
        _record_curobo_error("yml_canonicalize_error", "Failed parsing robot YAML during canonicalization", exc)
        return yml_text, None
    if not isinstance(parsed, dict):
        return yml_text, None
    rcfg = parsed.get("robot_cfg")
    if not isinstance(rcfg, dict):
        return yml_text, None
    kin = rcfg.get("kinematics")
    if not isinstance(kin, dict):
        return yml_text, None
    raw_urdf = kin.get("urdf_path")
    if not raw_urdf or not isinstance(raw_urdf, str):
        return yml_text, None
    urdf_p = Path(raw_urdf)
    if not urdf_p.is_file():
        return yml_text, None
    canon_urdf = canonicalize_urdf_path(urdf_p, cache_dir=cache_dir)
    kin["urdf_path"] = str(canon_urdf)
    canon_text = yaml.safe_dump(parsed, sort_keys=True)
    canon_sha = hashlib.sha256(canon_text.encode("utf-8")).hexdigest()
    return canon_text, canon_sha


class RemoteCuroboRpcBackend:
    """Client proxy talking to a shared node-level cuRobo RPC server (``ETA_CUROBO_RPC_URL``)."""

    backend_name = "curobo_rpc"

    def __init__(
        self,
        rpc_url: str,
        robot_yml_path: Path | str,
        *,
        tool_frame: str | None = None,
        token: str | None = None,
        timeout_s: float = 180.0,
        autostart_rpc: bool | None = None,
        rpc_python: str | None = None,
    ) -> None:
        self.rpc_url = rpc_url
        self.robot_yml_path = Path(robot_yml_path).resolve()
        raw_yml = resolve_relative_urdf_in_yml_text(
            self.robot_yml_path.read_text(encoding="utf-8"), self.robot_yml_path.parent
        )
        canon_yml, canon_sha = _canonicalize_robot_yml_content(raw_yml)
        self.yml_content = canon_yml
        self.yml_sha256 = canon_sha or hashlib.sha256(self.yml_content.encode("utf-8")).hexdigest()
        self._yml_variants: dict[float, tuple[str, str]] = {}
        try:
            raw_parsed = yaml.safe_load(self.yml_content)
            lj = ((raw_parsed or {}).get("robot_cfg") or {}).get("kinematics", {}).get("lock_joints")
            if isinstance(lj, dict):
                for k, v in lj.items():
                    if "finger" in str(k):
                        self._yml_variants[round(float(v), 4)] = (self.yml_content, self.yml_sha256)
                        break
        except Exception as exc:
            _record_curobo_error("rpc_yml_parse_error", "Failed extracting initial finger lock_joints from RPC YAML", exc)
        self.tool_frame = tool_frame or "grip_site"
        self.token = token if token is not None else os.environ.get("ETA_CUROBO_RPC_TOKEN")
        self.timeout_s = float(timeout_s)
        if autostart_rpc is None:
            env_autostart = os.environ.get("ETA_CUROBO_AUTOSTART_RPC") == "1" or (
                os.environ.get("ETA_CUROBO_RPC_URL") == "auto"
            )
            self.autostart_rpc = bool(self.rpc_url.startswith("unix://") and env_autostart)
        else:
            self.autostart_rpc = bool(self.rpc_url.startswith("unix://") and autostart_rpc)
        self.rpc_python = rpc_python if rpc_python is not None else os.environ.get("ETA_CUROBO_RPC_PYTHON")

        health = self._call_rpc("GET", "/healthz", timeout_s=min(10.0, self.timeout_s))
        if health.get("status") != "ok":
            raise RuntimeError(f"cuRobo RPC server unhealthy at {self.rpc_url!r}: {health!r}")
        self.remote_backend = str(health.get("backend", "unknown"))

    def _call_rpc(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        for attempt in range(2):
            try:
                return _rpc_request(self.rpc_url, method, endpoint, payload, token=self.token, timeout_s=eff_timeout)
            except _RESPAWN_RPC_EXC_TYPES as exc:
                if attempt or not (self.autostart_rpc and self.rpc_url.startswith("unix://")):
                    raise
                sock_path = self.rpc_url[len("unix://") :]
                logger.warning(
                    "cuRobo RPC %s failed (%s: %s); respawning local cuRobo RPC daemon at %s",
                    endpoint,
                    type(exc).__name__,
                    exc,
                    sock_path,
                )
                _ensure_local_rpc_server(
                    sock_path,
                    python_executable=self.rpc_python,
                    token=self.token,
                )

    def _base_payload(self, arm: str | None = None) -> dict[str, Any]:
        return {
            "yml_sha256": self.yml_sha256,
            "robot_yml_content": self.yml_content,
            "robot_yml_path": str(self.robot_yml_path),
            "tool_frame": self.tool_frame,
            "arm": arm,
        }

    def compute_fk(self, q: list[float] | np.ndarray, *, arm: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        payload = self._base_payload(arm)
        payload["q"] = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1)]
        res = self._call_rpc("POST", "/fk", payload)
        return np.asarray(res["pos_base"], dtype=np.float64), normalize_quat_wxyz(res["quat_wxyz_base"])

    def check_self_collision(self, q: list[float] | np.ndarray, *, arm: str | None = None) -> tuple[bool, float]:
        payload = self._base_payload(arm)
        payload["q"] = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1)]
        res = self._call_rpc("POST", "/check_self_collision", payload)
        return bool(res["self_collision_free"]), float(res.get("self_collision_cost", 0.0))

    def solve_ik(
        self,
        *,
        target_pos_base: np.ndarray,
        target_quat_wxyz_base: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        seed_q: np.ndarray | None = None,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
    ) -> dict[str, Any]:
        payload = self._base_payload(arm)
        payload["target_pos_base"] = [float(v) for v in np.asarray(target_pos_base, dtype=np.float64).reshape(3)]
        payload["target_quat_wxyz_base"] = [float(v) for v in normalize_quat_wxyz(target_quat_wxyz_base)]
        payload["obstacles_base"] = obstacles_base or []
        payload["seed_q"] = [float(v) for v in np.asarray(seed_q, dtype=np.float64).reshape(-1)] if seed_q is not None else None
        if ignore_obstacles is not None:
            payload["ignore_obstacles"] = [str(n) for n in ignore_obstacles]
        return self._call_rpc("POST", "/solve_ik", payload)

    def sync_gripper_half_width(
        self, finger_half_width_m: float, *, arm: str | None = None
    ) -> "RemoteCuroboRpcBackend":
        """Update cached RPC YAML/hash to match quantized ``finger_half_width_m``."""
        del arm
        hw = _quantize_finger_half_width(finger_half_width_m)
        pair = self._yml_variants.get(hw)
        if pair is None:
            parsed = yaml.safe_load(self.yml_content)
            if isinstance(parsed, dict) and isinstance(parsed.get("robot_cfg"), dict):
                _apply_finger_half_width_to_yml_dict(parsed, hw)
                canon_text = yaml.safe_dump(parsed, sort_keys=True)
                canon_sha = hashlib.sha256(canon_text.encode("utf-8")).hexdigest()
                pair = (canon_text, canon_sha)
            else:
                pair = (self.yml_content, self.yml_sha256)
            while len(self._yml_variants) >= _MAX_FINGER_VARIANTS:
                self._yml_variants.pop(next(iter(self._yml_variants)))
            self._yml_variants[hw] = pair
        else:
            self._yml_variants[hw] = self._yml_variants.pop(hw)
        self.yml_content, self.yml_sha256 = pair
        return self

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
        attached_spheres: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        payload = self._base_payload(arm)
        payload["target_poses_base"] = [
            {
                "pos_base": [float(v) for v in np.asarray(p, dtype=np.float64).reshape(3)],
                "quat_wxyz_base": [float(v) for v in normalize_quat_wxyz(q)],
            }
            for p, q in target_poses_base
        ]
        payload["start_q"] = [float(v) for v in np.asarray(start_q, dtype=np.float64).reshape(-1)]
        payload["obstacles_base"] = obstacles_base or []
        payload["max_waypoints"] = int(max_waypoints)
        payload["max_attempts"] = int(max_attempts)
        if ignore_obstacles is not None:
            payload["ignore_obstacles"] = [str(n) for n in ignore_obstacles]
        if attached_spheres:
            payload["attached_spheres"] = [[float(v) for v in s] for s in attached_spheres]
        return self._call_rpc("POST", "/plan_motion", payload)

    def destroy(self) -> None:
        pass


def _segment_cuboid_world(
    name: str,
    p0_w: np.ndarray,
    p1_w: np.ndarray,
    *,
    cross_section_m: float = 0.072,
    pad_length_m: float = 0.03,
) -> dict[str, Any] | None:
    """Build a world-frame oriented cuboid enclosing link segment ``p0_w -> p1_w``."""
    diff = np.asarray(p1_w, dtype=np.float64).reshape(3) - np.asarray(p0_w, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(diff))
    if not math.isfinite(length) or length < 1e-4:
        return None
    x_ax = diff / length
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(x_ax[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_ax = np.cross(ref, x_ax)
    y_ax /= max(1e-12, float(np.linalg.norm(y_ax)))
    z_ax = np.cross(x_ax, y_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return {
        "name": name,
        "center_m": (0.5 * (np.asarray(p0_w, dtype=np.float64) + np.asarray(p1_w, dtype=np.float64))).tolist(),
        "dims_m": [length + float(pad_length_m), float(cross_section_m), float(cross_section_m)],
        "quat_wxyz": matrix_to_quat_wxyz(R).tolist(),
    }


def _arx5_elbow_wrist_world(T_base_w: np.ndarray, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-frame ``(p_shoulder, p_elbow, p_wrist)`` for 6-DoF ARX5 using URDF chain."""
    def _t_mat(xyz: tuple[float, float, float], rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        T[:3, 3] = xyz
        return T

    def _rot(axis: tuple[float, float, float], ang: float) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * float(ang)).as_matrix()
        return T

    T1 = T_base_w @ _t_mat((0.0, 0.0, 0.058)) @ _rot((0.0, 0.0, 1.0), float(q6[0]))
    T2 = T1 @ _t_mat((0.025013, 0.00060169, 0.042)) @ _rot((0.0, 1.0, 0.0), float(q6[1]))
    T3 = T2 @ _t_mat((-0.26396, 0.0044548, 0.0), (-math.pi, 0.0, -0.015928)) @ _rot((0.0, 1.0, 0.0), float(q6[2]))
    T4 = T3 @ _t_mat((0.246, -0.00025, -0.06)) @ _rot((0.0, 1.0, 0.0), float(q6[3]))
    return T2[:3, 3].copy(), T3[:3, 3].copy(), T4[:3, 3].copy()


def _passive_sibling_arm_cuboids_world(
    env: Any,
    *,
    active_arm: str,
    proxy: "DualArmCuroboProxy | None" = None,
) -> list[dict[str, Any]]:
    """Build up to 3 world-frame bounding cuboids for the passive sibling arm from live state."""
    if env is None or active_arm not in ("left", "right"):
        return []
    sibling = "right" if active_arm == "left" else "left"
    try:
        state = env.read_state()
    except Exception:
        return []
    arms_map = state.get("arms") if isinstance(state, dict) else None
    sib_st = arms_map.get(sibling) if isinstance(arms_map, dict) else None

    q_sib: np.ndarray | None = None
    if isinstance(sib_st, dict) and sib_st.get("q") is not None:
        q_sib = np.asarray(sib_st["q"], dtype=np.float64).reshape(-1)
    elif isinstance(state, dict) and state.get("q") is not None:
        q_all = np.asarray(state["q"], dtype=np.float64).reshape(-1)
        if len(q_all) >= 12:
            half = len(q_all) // 2
            q_sib = q_all[:half] if sibling == "left" else q_all[half : 2 * half]

    T_sib_b2w = _env_base_to_world(env, arm=sibling)
    p_tcp_w: np.ndarray | None = None
    q_tcp_w: np.ndarray | None = None
    p_flange_w: np.ndarray | None = None
    if isinstance(sib_st, dict):
        if sib_st.get("tcp_pos_m") is not None:
            p_tcp_w = np.asarray(sib_st["tcp_pos_m"], dtype=np.float64).reshape(3)
        if sib_st.get("tcp_quat_wxyz") is not None:
            q_tcp_w = normalize_quat_wxyz(sib_st["tcp_quat_wxyz"])
        if sib_st.get("flange_pos_m") is not None:
            p_flange_w = np.asarray(sib_st["flange_pos_m"], dtype=np.float64).reshape(3)
    if p_tcp_w is None and hasattr(env, "ee_pose"):
        try:
            pos_e, _, quat_e = env.ee_pose(sibling)
            p_tcp_w = np.asarray(pos_e, dtype=np.float64).reshape(3)
            q_tcp_w = normalize_quat_wxyz(quat_e)
        except Exception:
            pass
    if p_tcp_w is None and q_sib is not None and proxy is not None and sibling in proxy.arms:
        try:
            p_b, q_b = proxy.arms[sibling].compute_fk(q_sib, arm=sibling)
            p_tcp_w, q_tcp_w = pose_base_to_world(p_b, q_b, T_sib_b2w)
        except Exception:
            pass

    cuboids: list[dict[str, Any]] = []
    if q_sib is not None and len(q_sib) == 6:
        p_sh_w, p_el_w, p_wr_w = _arx5_elbow_wrist_world(T_sib_b2w, q_sib)
        wrist_segs: list[tuple[str, np.ndarray, np.ndarray, float]] = [
            (f"sibling_{sibling}_upper_arm", p_sh_w, p_el_w, 0.075),
            (f"sibling_{sibling}_forearm", p_el_w, p_wr_w, 0.070),
        ]
        if p_flange_w is not None:
            wrist_segs.append((f"sibling_{sibling}_wrist", p_wr_w, p_flange_w, 0.068))
        for seg_name, p_a, p_b, thick in wrist_segs:
            cub = _segment_cuboid_world(seg_name, p_a, p_b, cross_section_m=thick)
            if cub is not None:
                cuboids.append(cub)
    elif p_tcp_w is not None:
        p_base_w = T_sib_b2w[:3, 3]
        p_end_w = p_flange_w if p_flange_w is not None else p_tcp_w
        p_mid_w = 0.5 * (p_base_w + p_end_w)
        for seg_name, p_a, p_b, thick in (
            (f"sibling_{sibling}_upper_arm", p_base_w, p_mid_w, 0.085),
            (f"sibling_{sibling}_forearm", p_mid_w, p_end_w, 0.075),
        ):
            cub = _segment_cuboid_world(seg_name, p_a, p_b, cross_section_m=thick)
            if cub is not None:
                cuboids.append(cub)

    if p_tcp_w is not None:
        R_tcp = quat_wxyz_to_matrix(q_tcp_w) if q_tcp_w is not None else np.eye(3, dtype=np.float64)
        grip_center = (
            0.5 * (p_flange_w + p_tcp_w) + 0.015 * R_tcp[:, 0]
            if p_flange_w is not None
            else p_tcp_w - 0.03 * R_tcp[:, 0]
        )
        palm_y = getattr(env, "palm_y_half_extent_m", None)
        if isinstance(palm_y, (int, float)) and not isinstance(palm_y, bool) and math.isfinite(float(palm_y)):
            grip_dims_m = [0.165, max(0.095, 2.0 * float(palm_y) + 0.010), 0.085]
        else:
            grip_dims_m = [0.15, 0.095, 0.070]
        cuboids.append(
            {
                "name": f"sibling_{sibling}_gripper",
                "center_m": grip_center.tolist(),
                "dims_m": grip_dims_m,
                "quat_wxyz": (q_tcp_w.tolist() if q_tcp_w is not None else [1.0, 0.0, 0.0, 0.0]),
            }
        )
    return cuboids


class DualArmCuroboProxy:
    """Routes ``arm='left'|'right'`` calls to the matching single-arm cuRobo backend."""

    def __init__(
        self,
        left_backend: Any,
        right_backend: Any,
        *,
        default_arm: str = "right",
        env: Any = None,
    ) -> None:
        if default_arm not in ("left", "right"):
            raise ValueError(f"Unknown default_arm {default_arm!r}; expected 'left' or 'right'")
        self.arms = {"left": left_backend, "right": right_backend}
        self.default_arm = default_arm
        self._env = env
        primary = self.arms[default_arm]
        self.backend_name = primary.backend_name
        self.tool_frame = primary.tool_frame

    def _pick(self, arm: str | None) -> Any:
        key = arm or self.default_arm
        if key not in self.arms:
            raise ValueError(f"Unknown arm {key!r}; expected 'left' or 'right'")
        return self.arms[key]

    def _append_sibling_arm_obstacles(
        self,
        arm: str | None,
        obstacles_base: list[dict[str, Any]] | None,
        obstacles_world: list[dict[str, Any]] | None = None,
        ignore_obstacles: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]] | None, list[str]]:
        eff_arm = arm or self.default_arm
        base_obs = list(obstacles_base or ())
        exempt = {str(n).strip() for n in (ignore_obstacles or ()) if str(n).strip()}
        ignored_sib: list[str] = []
        extra_world = list(obstacles_world or ())
        if self._env is not None:
            extra_world.extend(_passive_sibling_arm_cuboids_world(self._env, active_arm=eff_arm, proxy=self))
        if not extra_world:
            return (base_obs if obstacles_base is not None else None), ignored_sib
        T_b2w = _env_base_to_world(self._env, arm=eff_arm) if self._env is not None else np.eye(4, dtype=np.float64)
        existing_names = {str(o.get("name") or "") for o in base_obs}
        for idx, cub in enumerate(extra_world):
            cname = str(cub.get("name") or f"sibling_obs_{idx}")
            if cname in exempt:
                ignored_sib.append(cname)
                continue
            if cname in existing_names:
                continue
            c_b, d_b, q_b = cuboid_world_to_base(
                cub["center_m"],
                cub["dims_m"],
                cub.get("quat_wxyz"),
                T_b2w,
                margin_m=0.0,
            )
            base_obs.append(
                {
                    "name": cname,
                    "center_base": c_b.tolist(),
                    "dims_m": d_b.tolist(),
                    "quat_wxyz_base": q_b.tolist(),
                }
            )
            existing_names.add(cname)
        return base_obs, ignored_sib

    def compute_fk(self, q: list[float] | np.ndarray, *, arm: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        return self._pick(arm).compute_fk(q, arm=arm)

    def check_self_collision(self, q: list[float] | np.ndarray, *, arm: str | None = None) -> tuple[bool, float]:
        return self._pick(arm).check_self_collision(q, arm=arm)

    def _call_arm(
        self, op: Literal["solve_ik", "plan_motion"], arm: str | None,
        obstacles_base: list[dict[str, Any]] | None, obstacles_world: list[dict[str, Any]] | None,
        ignore_obstacles: list[str] | None, target_kwargs: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any]:
        eff_obs, ignored_sib = self._append_sibling_arm_obstacles(
            arm, obstacles_base, obstacles_world=obstacles_world, ignore_obstacles=ignore_obstacles,
        )
        res = _call_with_optional_ignore_obstacles(
            getattr(self._pick(arm), op),
            {**target_kwargs, "obstacles_base": eff_obs, **kwargs, "arm": arm}, ignore_obstacles,
        )
        if ignored_sib:
            res["ignored_obstacles"] = sorted(set(res.get("ignored_obstacles") or ()) | set(ignored_sib))
        return res

    def solve_ik(
        self,
        *,
        target_pos_base: np.ndarray,
        target_quat_wxyz_base: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        obstacles_world: list[dict[str, Any]] | None = None,
        seed_q: np.ndarray | None = None,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._call_arm(
            "solve_ik", arm, obstacles_base, obstacles_world, ignore_obstacles,
            {"target_pos_base": target_pos_base, "target_quat_wxyz_base": target_quat_wxyz_base}, seed_q=seed_q,
        )

    def sync_gripper_half_width(
        self, finger_half_width_m: float, *, arm: str | None = None
    ) -> Any:
        key = arm or self.default_arm
        target = self._pick(key)
        if hasattr(target, "sync_gripper_half_width"):
            self.arms[key] = target.sync_gripper_half_width(finger_half_width_m, arm=key)
        return self

    def plan_motion(
        self,
        *,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        start_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        obstacles_world: list[dict[str, Any]] | None = None,
        max_waypoints: int = 48,
        max_attempts: int = 6,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
        attached_spheres: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        extra = {"attached_spheres": attached_spheres} if attached_spheres else {}
        return self._call_arm(
            "plan_motion", arm, obstacles_base, obstacles_world, ignore_obstacles,
            {"target_poses_base": target_poses_base, "start_q": start_q},
            max_waypoints=max_waypoints, max_attempts=max_attempts, **extra,
        )

    def destroy(self) -> None:
        for b in self.arms.values():
            if hasattr(b, "destroy"):
                b.destroy()


def resolve_curobo_rpc_url(rpc_url: str | None = None) -> tuple[str | None, bool]:
    """Resolve ``ETA_CUROBO_RPC_URL`` (including ``auto`` and ``unix://`` autostart) to a live URL."""
    raw_rpc = rpc_url if rpc_url is not None else os.environ.get("ETA_CUROBO_RPC_URL")
    if isinstance(raw_rpc, str):
        raw_rpc = raw_rpc.strip() or None
    if raw_rpc == "auto":
        default_sock = globals().get("DEFAULT_CUROBO_RPC_SOCKET") or _load_curobo_server().DEFAULT_CUROBO_RPC_SOCKET
        return _ensure_local_rpc_server(default_sock), True
    if (
        raw_rpc
        and raw_rpc.startswith("unix://")
        and os.environ.get("ETA_CUROBO_AUTOSTART_RPC") == "1"
    ):
        return _ensure_local_rpc_server(raw_rpc[len("unix://") :]), True
    return raw_rpc, False


def create_curobo_backend(
    robot_yml_path: Path | str | None = None,
    *,
    tool_frame: str | None = None,
    rpc_url: str | None = None,
    left_yml_path: Path | str | None = None,
    left_tool_frame: str | None = None,
    right_yml_path: Path | str | None = None,
    right_tool_frame: str | None = None,
    default_arm: str = "right",
) -> Any:
    """Fail-closed factory returning an active cuRobo RPC or in-process CUDA backend.

    Never falls back to a mock planner; raises ``RuntimeError`` if neither a healthy
    ``ETA_CUROBO_RPC_URL`` nor local ``curobo`` + CUDA is available.
    """
    primary_yml = left_yml_path if left_yml_path is not None else robot_yml_path
    if primary_yml is None:
        raise ValueError("create_curobo_backend requires robot_yml_path or left_yml_path.")
    primary_tool_frame = left_tool_frame if left_tool_frame is not None else tool_frame

    resolved_rpc, autostart_rpc = resolve_curobo_rpc_url(rpc_url)

    def _build_one(yml_p: Path | str, tf: str | None) -> Any:
        if resolved_rpc:
            return RemoteCuroboRpcBackend(resolved_rpc, yml_p, tool_frame=tf, autostart_rpc=autostart_rpc)
        ver = detect_curobo_version()
        if ver == "0.9":
            return LocalCuroboV09Backend(yml_p, tool_frame=tf)
        if ver == "0.7":
            raise RuntimeError(_UNSUPPORTED_CUROBO_V07)
        raise RuntimeError(
            "curobo_mode=True requested, but neither ETA_CUROBO_RPC_URL is configured nor "
            "local curobo + CUDA is available in this Python interpreter."
        )

    left = _build_one(primary_yml, primary_tool_frame)
    if right_yml_path is not None:
        right = _build_one(right_yml_path, right_tool_frame or primary_tool_frame)
        return DualArmCuroboProxy(left, right, default_arm=default_arm)
    return left


class ObstacleCuboidWorld(_StrictModel):
    """World-frame obstacle cuboid measured by the agent via ``observe(point_queries=...)``."""

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        validation_alias=AliasChoices("name", "label"),
        description="Optional descriptive obstacle identifier (defaults to 'obs_<i>').",
    )
    center_m: Annotated[list[float], _JsonList] = Field(
        min_length=3, max_length=3, description="World-frame cuboid center [x, y, z] in metres."
    )
    dims_m: Annotated[list[float], _JsonList] = Field(
        min_length=3, max_length=3, description="Full side lengths [dx, dy, dz] in metres (> 0)."
    )
    quat_wxyz: Annotated[list[float], Field(min_length=4, max_length=4), _JsonList] | None = Field(
        default=None,
        description="Optional world-frame orientation [w, x, y, z]; defaults to axis-aligned [1, 0, 0, 0].",
    )

    @model_validator(mode="after")
    def _validate_dims(self) -> "ObstacleCuboidWorld":
        if any(v <= 0.0 for v in self.dims_m):
            raise ValueError(f"dims_m entries must be > 0, got {self.dims_m}")
        return self


class CuroboPoseTarget(_StrictModel):
    """World-frame SE(3) target pose for cuRobo planning / IK."""

    pos: Annotated[list[float], _JsonList] = Field(min_length=3, max_length=3, description="World-frame [x, y, z] (m).")
    quat_wxyz: Annotated[list[float], Field(min_length=4, max_length=4), _JsonList] | None = Field(
        default=None,
        description=(
            "Optional world-frame unit quaternion [w, x, y, z]. When both quat_wxyz and euler_xyz "
            "are omitted, resolves to the current end-effector orientation of the target arm."
        ),
    )
    euler_xyz: Annotated[list[float], Field(min_length=3, max_length=3), _JsonList] | None = Field(
        default=None,
        description="Optional world-frame XYZ Euler angles (rad); mutually exclusive with quat_wxyz.",
    )
    duration_s: float | None = Field(
        default=None,
        ge=0.0,
        le=300.0,
        description="Optional compatibility duration field accepted and ignored by the planner.",
    )

    @model_validator(mode="after")
    def _check_ori(self) -> "CuroboPoseTarget":
        if self.quat_wxyz is not None and self.euler_xyz is not None:
            raise ValueError("Specify at most one of 'quat_wxyz' or 'euler_xyz'")
        validate_unit_quat_wxyz(self.quat_wxyz)
        return self

    def resolved_quat_wxyz(
        self,
        default_quat_wxyz: list[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        if self.quat_wxyz is not None:
            return normalize_quat_wxyz(self.quat_wxyz)
        if self.euler_xyz is not None:
            R = Rotation.from_euler("xyz", self.euler_xyz).as_matrix()
            return matrix_to_quat_wxyz(R)
        if default_quat_wxyz is not None:
            return normalize_quat_wxyz(default_quat_wxyz)
        raise ValueError(
            "CuroboPoseTarget omitted both quat_wxyz and euler_xyz and no current arm orientation was provided"
        )


class _CuroboResult(_StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    episode_id: str
    success: bool
    ok: bool | None = None
    reason: str | None = None
    fk_pos_err_m: float | None = None
    fk_ori_err_rad: float | None = None
    self_collision_free: bool | None = None
    start_colliding_obstacles: list[str] = Field(default_factory=list)
    start_colliding_links: dict[str, list[str]] | None = None
    goal_colliding_links: dict[str, list[str]] | None = None
    ignored_obstacles: list[str] = Field(default_factory=list)
    solver_backend: str
    solve_time_s: float | None = Field(default=None, ge=0.0)
    arm: str | None = None
    tool_frame: str
    goal_gripper_world_bounds: dict[str, Any] | None = None
    error: str | None = None


class CuroboPlanMotionResult(_CuroboResult):
    q_waypoints: list[list[float]] = Field(default_factory=list)
    num_waypoints: int = Field(ge=0)
    q_waypoints_path: str | None = None
    goal_colliding_obstacles: list[str] | None = Field(default_factory=list)


class CuroboSolveIKResult(_CuroboResult):
    q_solution: list[float] | None = None
    max_abs_delta_from_seed_rad: float | None = None
    goal_colliding_obstacles: list[str] = Field(default_factory=list)


def _current_arm_q(backend: Any, arm: str | None) -> np.ndarray:
    env = backend.env
    state = env.read_state()
    spec = resolve_embodiment_spec(env, arm=arm)
    eff_arm = arm or spec.arm_name
    if eff_arm and isinstance(state.get("arms"), dict) and eff_arm in state["arms"]:
        return np.asarray(state["arms"][eff_arm]["q"], dtype=np.float64)
    q_all = np.asarray(state["q"], dtype=np.float64)
    if len(q_all) > spec.arm_dof and eff_arm == "right":
        return q_all[spec.arm_dof : 2 * spec.arm_dof]
    return q_all[: spec.arm_dof]


def _current_arm_ee_quat_wxyz(backend: Any, arm: str | None) -> np.ndarray:
    """Read current world-frame TCP quaternion [w, x, y, z] for ``arm`` (or primary EE)."""
    env = backend.env
    if arm and hasattr(env, "ee_pose"):
        try:
            _, _, q_wxyz = env.ee_pose(arm)
            return normalize_quat_wxyz(q_wxyz)
        except TypeError:
            pass
    state = env.read_state()
    if arm and isinstance(state.get("arms"), dict) and arm in state["arms"]:
        arm_st = state["arms"][arm]
        q_raw = arm_st.get("tcp_quat_wxyz") or arm_st.get("ee_quat_wxyz")
        if q_raw is not None:
            return normalize_quat_wxyz(q_raw)
    if hasattr(env, "ee_pose"):
        _, _, q_wxyz = env.ee_pose()
        return normalize_quat_wxyz(q_wxyz)
    if state.get("ee_quat_wxyz") is not None:
        return normalize_quat_wxyz(state["ee_quat_wxyz"])
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _filter_exempt_user_obstacles(
    parsed_obstacles: list[ObstacleCuboidWorld] | None,
    ignore_obstacles: Sequence[str] | None,
    *,
    protected_names: frozenset[str] = frozenset({"table_collision"}),
) -> tuple[list[ObstacleCuboidWorld], list[str]]:
    """Assign names by input index and keep all obstacles that are not explicitly exempted."""
    if not parsed_obstacles:
        return [], []
    exempt_set = {str(n).strip() for n in (ignore_obstacles or ()) if str(n).strip()}
    kept: list[ObstacleCuboidWorld] = []
    ignored: list[str] = []
    for idx, obs in enumerate(parsed_obstacles):
        name = obs.name or f"obs_{idx}"
        if name in exempt_set and name not in protected_names and not name.startswith("support_"):
            ignored.append(name)
        else:
            kept.append(obs if obs.name else obs.model_copy(update={"name": name}))
    return kept, ignored


def _prepare_obstacles_base(
    obstacles_world: list[ObstacleCuboidWorld] | None,
    base_to_world: np.ndarray,
    collision_margin_m: float,
    *,
    static_support_cuboids_world: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    support_list = list(static_support_cuboids_world or ())
    reserved_names = {str(raw.get("name") or f"support_{idx}") for idx, raw in enumerate(support_list)}
    used_names: set[str] = set(reserved_names)
    out: list[dict[str, Any]] = []
    for idx, obs in enumerate(obstacles_world or ()):
        raw_dims = np.asarray(obs.dims_m, dtype=np.float64).reshape(3)
        c_b, d_b, q_b = cuboid_world_to_base(
            obs.center_m,
            obs.dims_m,
            obs.quat_wxyz,
            base_to_world,
            margin_m=collision_margin_m,
        )
        base_name = obs.name or f"obs_{idx}"
        cand = f"user_{base_name}" if base_name in reserved_names else base_name
        if cand in used_names:
            suffix = 2
            while f"{cand}_{suffix}" in used_names:
                suffix += 1
            cand = f"{cand}_{suffix}"
        used_names.add(cand)
        out.append(
            {
                "name": cand,
                "center_base": c_b.tolist(),
                "dims_m": d_b.tolist(),
                "raw_dims_m": raw_dims.tolist(),
                "quat_wxyz_base": q_b.tolist(),
            }
        )
    emitted_support: set[str] = set()
    for idx, raw in enumerate(support_list):
        c_b, d_b, q_b = cuboid_world_to_base(
            raw["center_m"],
            raw["dims_m"],
            raw.get("quat_wxyz"),
            base_to_world,
            margin_m=0.0,
        )
        sname = str(raw.get("name") or f"support_{idx}")
        if sname in emitted_support:
            suffix = 2
            while f"{sname}_{suffix}" in emitted_support or f"{sname}_{suffix}" in used_names:
                suffix += 1
            sname = f"{sname}_{suffix}"
        emitted_support.add(sname)
        used_names.add(sname)
        out.append(
            {
                "name": sname,
                "center_base": c_b.tolist(),
                "dims_m": d_b.tolist(),
                "raw_dims_m": d_b.tolist(),
                "quat_wxyz_base": q_b.tolist(),
                "is_static_support": True,
            }
        )
    return out


_ObstaclesWorld = Annotated[
    Annotated[list[ObstacleCuboidWorld], Field(max_length=MAX_CUROBO_OBSTACLES), _JsonList] | None,
    Field(
        validation_alias=AliasChoices("obstacles_world", "obstacles"),
        description="Caller-supplied world-frame cuboids representing additional scene geometry.",
    ),
]
_IgnoreObstacles = Annotated[
    Annotated[list[str], Field(max_length=MAX_CUROBO_OBSTACLES), _JsonList] | None,
    Field(
        description=(
            "Optional non-support obstacle names from obstacles_world (or dual-arm 'sibling_*' "
            "links) to exempt from collision checking (e.g. for intentional grasp/contact). "
            "Auto-injected static support surfaces ('table_collision', 'table_0', 'support_*') "
            "cannot be exempted."
        ),
    ),
]


_CUROBO_PLANS_DIR = ".eta-plans"


def _save_curobo_waypoints_npy(
    workspace_dir: Path,
    q_waypoints: Sequence[Sequence[float]],
    seq: int,
    reg_id: str = "",
) -> str | None:
    """Persist ``q_waypoints`` to ``<workspace_dir>/.eta-plans/curobo_plan_*.npy`` symlink-safely."""
    try:
        arr = np.asarray(q_waypoints, dtype=np.float64)
        if (
            arr.ndim != 2
            or not (1 <= arr.shape[0] <= max(MAX_CUROBO_WAYPOINTS, MAX_CUROBO_WAYPOINTS_LEAN))
            or not (1 <= arr.shape[1] <= 32)
            or not np.isfinite(arr).all()
        ):
            return None
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        ws_fd = os.open(workspace_dir.resolve(), dir_flags)
        try:
            try:
                os.mkdir(_CUROBO_PLANS_DIR, 0o755, dir_fd=ws_fd)
            except FileExistsError:
                pass
            plan_fd = os.open(_CUROBO_PLANS_DIR, dir_flags, dir_fd=ws_fd)
        finally:
            os.close(ws_fd)
        try:
            os.fchmod(plan_fd, 0o755)
            suffix = f"_{reg_id}" if reg_id else ""
            name = f"curobo_plan_{seq:03d}{suffix}.npy"
            tmp_name = f".tmp_{seq:03d}_{os.getpid()}_{time.monotonic_ns()}.npy"
            file_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
            file_fd = os.open(tmp_name, file_flags, 0o644, dir_fd=plan_fd)
            try:
                with os.fdopen(file_fd, "wb") as fh:
                    os.fchmod(fh.fileno(), 0o644)
                    np.save(fh, arr, allow_pickle=False)
                os.replace(tmp_name, name, src_dir_fd=plan_fd, dst_dir_fd=plan_fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=plan_fd)
                raise
        finally:
            os.close(plan_fd)
        return f"{_CUROBO_PLANS_DIR}/{name}"
    except (OSError, ValueError):
        return None


def register_curobo_mcp_tools(
    mcp: Any,
    backend: Any,
    *,
    omit_structured_content: bool = False,
    omit_output_schema: bool | None = None,
    slim_wire: bool = False,
) -> bool:
    """Conditionally register read-only ``curobo_plan_motion`` and ``curobo_solve_ik`` on ``mcp``.

    Registers ZERO tools and returns ``False`` when ``backend.curobo_mode`` is ``False``.
    Raises ``RuntimeError`` (fail-closed) if ``curobo_mode=True`` without a ready planner.
    """
    if not bool(getattr(backend, "curobo_mode", False)):
        return False
    if str(getattr(backend, "curobo_interface", "mcp")) == "lib":
        return False

    planner = getattr(backend, "curobo_planner", None)
    if planner is None:
        raise RuntimeError(
            "backend.curobo_mode=True, but backend.curobo_planner is None (fail-closed)."
        )

    from eta_runtime.mcp.result import error_result

    from .mcp_server import _bind_v3_episode, _compact_v3_schema, _v1_tool_result

    lean = getattr(backend, "tool_contract", "v1") == "clean"

    readonly_ann = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    )
    plan_seq = [0]
    plan_reg_id = os.urandom(3).hex()

    async def _run_tool(
        op: Literal["plan_motion", "solve_ik"],
        targets: list[CuroboPoseTarget],
        episode_id: str | None,
        obstacles_world: list[ObstacleCuboidWorld] | None,
        ignore_obstacles: list[str] | None,
        seed: list[float] | None,
        arm: str | None,
        collision_margin_m: float,
        max_waypoints: int = 48,
        max_attempts: int = 6,
        attached_spheres: list[list[float]] | None = None,
    ) -> CallToolResult:
        eff_ep = episode_id if episode_id is not None else backend.episode_id
        if eff_ep != backend.episode_id:
            return error_result(
                f"Unknown episode_id {episode_id!r}. Active episode is {backend.episode_id!r}."
            )
        is_plan = op == "plan_motion"
        seed_field = "start_q" if is_plan else "seed_q"
        tool_name = f"curobo_{op}"
        if is_plan:
            eff_max_attempts = min(int(max_attempts), 20)
        try:
            def _solve_sync() -> tuple[EmbodimentCuroboSpec, str | None, Any, dict[str, Any], list[str], np.ndarray]:
                if arm is not None and not getattr(backend.env, "dual_arm", False):
                    raise ValueError(
                        f"arm={arm!r} is only supported on dual-arm robots; omit arm on this single-arm robot"
                    )
                spec = resolve_embodiment_spec(backend.env, arm=arm)
                eff_arm = arm or spec.arm_name
                T_b2w = _env_base_to_world(backend.env, arm=eff_arm)
                q0 = (
                    np.asarray(seed, dtype=np.float64).reshape(-1)
                    if seed is not None
                    else _current_arm_q(backend, eff_arm)
                )
                if len(q0) != spec.arm_dof:
                    raise ValueError(f"{seed_field} length {len(q0)} != arm DoF {spec.arm_dof}")
                default_quat = (
                    _current_arm_ee_quat_wxyz(backend, eff_arm)
                    if any(tp.quat_wxyz is None and tp.euler_xyz is None for tp in targets)
                    else None
                )
                if is_plan:
                    eff_targets = [
                        (tp.pos, tp.resolved_quat_wxyz(default_quat_wxyz=default_quat)) for tp in targets
                    ]
                else:
                    target_pose = targets[0]
                    target_quat_w = target_pose.resolved_quat_wxyz(default_quat_wxyz=default_quat)
                kept_user_obs, ignored_names = _filter_exempt_user_obstacles(
                    obstacles_world, ignore_obstacles
                )
                static_support = getattr(backend, "_static_support_cuboids_world", None)
                obs_base = _prepare_obstacles_base(
                    kept_user_obs,
                    T_b2w,
                    float(collision_margin_m),
                    static_support_cuboids_world=static_support,
                )
                if is_plan:
                    poses_base = [pose_world_to_base(pos_w, quat_w, T_b2w) for pos_w, quat_w in eff_targets]
                else:
                    p_b, q_b = pose_world_to_base(target_pose.pos, target_quat_w, T_b2w)
                active_planner = planner
                if isinstance(active_planner, DualArmCuroboProxy) and active_planner._env is None:
                    active_planner._env = backend.env
                live_hw = _live_finger_half_width(backend.env, spec, arm=eff_arm)
                if live_hw is not None and hasattr(active_planner, "sync_gripper_half_width"):
                    active_planner = active_planner.sync_gripper_half_width(live_hw, arm=eff_arm)
                proxy_ignore = (
                    [n for n in (ignore_obstacles or ()) if str(n).strip().startswith("sibling_")] or None
                    if isinstance(active_planner, DualArmCuroboProxy)
                    else None
                )
                clean_attached = _validate_attached_spheres(attached_spheres) if attached_spheres is not None else None
                if is_plan:
                    solve = active_planner.plan_motion
                    kwargs = {
                        "target_poses_base": poses_base, "start_q": q0, "obstacles_base": obs_base,
                        "max_waypoints": int(max_waypoints), "max_attempts": eff_max_attempts,
                    }
                    if clean_attached:
                        kwargs["attached_spheres"] = clean_attached
                else:
                    solve = active_planner.solve_ik
                    kwargs = {"target_pos_base": p_b, "target_quat_wxyz_base": q_b, "obstacles_base": obs_base, "seed_q": q0}
                kwargs["arm"] = eff_arm
                raw = _call_with_optional_ignore_obstacles(solve, kwargs, proxy_ignore)
                if lean:
                    return spec, eff_arm, active_planner, raw, ignored_names, q0, None
                goal_bounds: dict[str, Any] | None = None
                try:
                    robot_spec = getattr(backend, "_robot_spec", None)
                    gripper_geo = robot_spec.get("gripper_geometry") if isinstance(robot_spec, dict) else None
                    if isinstance(gripper_geo, dict):
                        from .control_math import gripper_world_bounds

                        goal_pos_w, goal_quat_w = (
                            eff_targets[-1] if is_plan else (target_pose.pos, target_quat_w)
                        )
                        st_now = backend.env.read_state() if hasattr(backend, "env") and backend.env is not None else {}
                        width_m: float | None = None
                        pad_off_m = 0.0
                        if isinstance(st_now, dict):
                            arms_st = st_now.get("arms")
                            if eff_arm and isinstance(arms_st, dict) and isinstance(arms_st.get(eff_arm), dict):
                                w_raw = arms_st[eff_arm].get("gripper_width_m")
                                if isinstance(w_raw, (int, float)):
                                    width_m = float(w_raw)
                            elif isinstance(st_now.get("gripper_width_m"), (int, float)):
                                width_m = float(st_now["gripper_width_m"])
                                po_raw = st_now.get("gripper_pad_offset_m", 0.0)
                                if isinstance(po_raw, (int, float)):
                                    pad_off_m = float(po_raw)
                        if width_m is None:
                            w_rng = gripper_geo.get("width_range_m")
                            if isinstance(w_rng, (list, tuple)) and len(w_rng) == 2:
                                width_m = float(w_rng[1])
                        if width_m is not None:
                            goal_bounds = gripper_world_bounds(
                                goal_pos_w,
                                goal_quat_w,
                                width_m,
                                gripper_geo,
                                pad_offset_m=pad_off_m,
                            )
                except Exception:
                    goal_bounds = None
                return spec, eff_arm, active_planner, raw, ignored_names, q0, goal_bounds

            if hasattr(backend, "_run_locked"):
                spec, eff_arm, active_planner, raw, ignored_names, q0, goal_bounds = await backend._run_locked(_solve_sync)
            else:
                lock_ctx = backend._get_lock() if hasattr(backend, "_get_lock") else contextlib.nullcontext()
                async with lock_ctx:
                    spec, eff_arm, active_planner, raw, ignored_names, q0, goal_bounds = await asyncio.to_thread(_solve_sync)
            raw = _guard_and_sanitize_planner_result(
                raw,
                op=op,
                default_backend_name=getattr(active_planner, "backend_name", "curobo"),
                default_tool_frame=spec.tool_frame,
            )
            eff_ignored = sorted(set(ignored_names) | set(raw.get("ignored_obstacles") or ()))
            raw_solve_t = raw.get("solve_time_s")
            raw_self_ok = raw.get("self_collision_free")

            def _clean_links(val: Any) -> dict[str, list[str]] | None:
                if not isinstance(val, Mapping):
                    return None
                cleaned: dict[str, list[str]] = {}
                for obs_k, link_vals in val.items():
                    if not isinstance(obs_k, str) or not obs_k or not isinstance(link_vals, (list, tuple)):
                        continue
                    links = sorted({str(item) for item in link_vals if isinstance(item, str) and item})
                    if links:
                        cleaned[obs_k] = links
                return cleaned or None

            fields = dict(
                episode_id=backend.episode_id,
                success=bool(raw["success"]),
                ok=raw.get("ok"),
                reason=raw.get("reason"),
                fk_pos_err_m=raw.get("fk_pos_err_m"),
                fk_ori_err_rad=raw.get("fk_ori_err_rad"),
                self_collision_free=(bool(raw_self_ok) if raw_self_ok is not None else None),
                start_colliding_obstacles=list(raw.get("start_colliding_obstacles") or ()),
                start_colliding_links=_clean_links(raw.get("start_colliding_links")),
                goal_colliding_obstacles=(
                    None if is_plan and raw.get("goal_colliding_obstacles", []) is None
                    else list(raw.get("goal_colliding_obstacles") or ())
                ),
                goal_colliding_links=_clean_links(raw.get("goal_colliding_links")),
                ignored_obstacles=eff_ignored,
                solver_backend=str(raw.get("solver_backend", getattr(active_planner, "backend_name", "curobo"))),
                solve_time_s=float(raw_solve_t) if isinstance(raw_solve_t, (int, float)) and raw_solve_t >= 0.0 else None,
                arm=eff_arm,
                tool_frame=str(raw.get("tool_frame", spec.tool_frame)),
                goal_gripper_world_bounds=goal_bounds,
                error=raw.get("error"),
            )
            if is_plan:
                q_waypoints = raw.get("q_waypoints") or []
                q_waypoints_path: str | None = None
                ws_dir = getattr(backend, "workspace_dir", None)
                if fields["success"] and q_waypoints and ws_dir is not None:
                    plan_seq[0] += 1
                    q_waypoints_path = _save_curobo_waypoints_npy(
                        Path(ws_dir), q_waypoints, plan_seq[0], plan_reg_id
                    )
                if lean and fields["success"] and q_waypoints_path is None:
                    fields["success"] = False
                    fields["error"] = "could not save planned waypoints"
                    if fields.get("ok") is not None:
                        fields["ok"] = False
                res = CuroboPlanMotionResult(
                    **fields,
                    q_waypoints=q_waypoints,
                    num_waypoints=int(raw.get("num_waypoints", len(q_waypoints))),
                    q_waypoints_path=q_waypoints_path,
                )
            else:
                q_sol = raw.get("q_solution")
                max_delta = (
                    round(float(np.max(np.abs(np.asarray(q_sol, dtype=np.float64) - q0))), 6)
                    if fields["success"] and q_sol is not None and len(q_sol) == len(q0)
                    else None
                )
                res = CuroboSolveIKResult(
                    **fields,
                    q_solution=q_sol,
                    max_abs_delta_from_seed_rad=max_delta,
                )
            if hasattr(backend, "_log_event"):
                backend._log_event({
                    "type": "tool_call", "tool": tool_name,
                    **{name: getattr(res, name) for name in (
                        "success", "arm", "solver_backend", "ignored_obstacles", "start_colliding_obstacles",
                        "goal_colliding_obstacles", "fk_pos_err_m", "solve_time_s", "error",
                    )},
                    **({"num_waypoints": res.num_waypoints} if is_plan else {}),
                })
            payload: dict = _sanitize_json_numbers(res.model_dump(mode="json", exclude_none=True))
            if res.goal_colliding_obstacles is None or (lean and raw.get("goal_colliding_obstacles", []) is None):
                payload["goal_colliding_obstacles"] = None
            if lean:
                for key in (
                    "episode_id", "schema_version", "solver_backend", "tool_frame",
                    "goal_gripper_world_bounds", "solve_time_s", "q_waypoints",
                ):
                    payload.pop(key, None)
                if not dual_arm:
                    payload.pop("arm", None)
                for key in ("start_colliding_obstacles", "goal_colliding_obstacles", "ignored_obstacles"):
                    if payload.get(key) == []:
                        del payload[key]
            elif slim_wire and is_plan and q_waypoints_path is not None:
                sanitized_q = payload.pop("q_waypoints", None)
                if isinstance(sanitized_q, list) and sanitized_q:
                    payload["final_q"] = sanitized_q[-1]
            return _v1_tool_result(payload, omit_structured_content=lean or omit_structured_content)
        except Exception as exc:
            _record_curobo_error("mcp_tool_error", f"{tool_name} failed", exc)
            return error_result(f"{tool_name} failed: {type(exc).__name__}: {exc}")

    import inspect

    dual_arm = True if getattr(backend, "env", None) is None else bool(getattr(backend.env, "dual_arm", False))
    if lean:
        arm_dof = len(getattr(getattr(backend, "env", None), "q_home", ()))
        per_arm_dof = arm_dof // 2 if dual_arm else arm_dof
    eff_omit_output_schema = lean or (
        bool(slim_wire or omit_structured_content)
        if omit_output_schema is None
        else bool(omit_output_schema or slim_wire)
    )
    arm_desc = " Pass arm='left'|'right' explicitly on dual-arm robots." if dual_arm else ""
    dual_wp_desc = " (pair with dual_arm={'arm':'left'|'right'} matching planned arm)" if dual_arm else ""
    _mcp_common_desc = (
        f"{CUROBO_MCP_COLLISION_SCOPE} "
        "obstacles_world cuboids inflate by collision_margin_m; any held/contacted object in "
        "obstacles_world may trigger a start-configuration collision if geometrically overlapping "
        "unless omitted or in ignore_obstacles, while auto-injected static support surfaces "
        "('table_collision', 'table_0', 'support_*') cannot be exempted. Omitting quat_wxyz/euler_xyz "
        "preserves current end-effector orientation (6-DoF arms have no redundant 7th DoF)."
    )

    async def curobo_plan_motion(
        target_poses: Annotated[list[CuroboPoseTarget], Field(min_length=1, max_length=8), _JsonList],
        episode_id: Annotated[str | None, Field(min_length=1, max_length=128)] = None,
        obstacles_world: _ObstaclesWorld = None,
        ignore_obstacles: _IgnoreObstacles = None,
        attached_spheres: Annotated[
            Annotated[list[list[float]], Field(max_length=_MAX_ATTACHED_SPHERES), _JsonList] | None,
            Field(
                description=(
                    "Optional <=8 caller-estimated held-object collision spheres [[x,y,z,radius_m], ...] "
                    "in tool_frame for post-grasp collision checking."
                ),
            ),
        ] = None,
        start_q: Annotated[
            Annotated[list[float], Field(min_length=1, max_length=32), _JsonList] | None,
            Field(
                validation_alias=AliasChoices("start_q", "seed_q"),
                description="Start joints for the selected arm only. Defaults to its measured joints.",
            ),
        ] = None,
        arm: Annotated[Literal["left", "right"] | None, Field(description="Arm selector ('left' or 'right'); specify explicitly on dual-arm robots.")] = None,
        max_waypoints: Annotated[
            int,
            Field(ge=2, le=MAX_CUROBO_WAYPOINTS, description=f"Maximum returned waypoints (2..{MAX_CUROBO_WAYPOINTS}, default 48)."),
        ] = 48,
        collision_margin_m: Annotated[float, Field(ge=0.0, le=0.25)] = DEFAULT_COLLISION_MARGIN_M,
        max_attempts: Annotated[int, Field(ge=1, le=20)] = 6,
    ) -> Annotated[CallToolResult, CuroboPlanMotionResult]:
        return await _run_tool(
            "plan_motion", target_poses, episode_id, obstacles_world, ignore_obstacles, start_q,
            arm, collision_margin_m, max_waypoints, max_attempts, attached_spheres=attached_spheres,
        )

    async def curobo_solve_ik(
        target_pose: CuroboPoseTarget,
        episode_id: Annotated[str | None, Field(min_length=1, max_length=128)] = None,
        obstacles_world: _ObstaclesWorld = None,
        ignore_obstacles: _IgnoreObstacles = None,
        seed_q: Annotated[
            list[float],
            Field(min_length=1, max_length=32, description="Seed joints for the selected arm only."),
            _JsonList,
        ] | None = None,
        arm: Annotated[Literal["left", "right"] | None, Field(description="Arm selector ('left' or 'right'); specify explicitly on dual-arm robots.")] = None,
        collision_margin_m: Annotated[float, Field(ge=0.0, le=0.25)] = DEFAULT_COLLISION_MARGIN_M,
    ) -> Annotated[CallToolResult, CuroboSolveIKResult]:
        return await _run_tool(
            "solve_ik", [target_pose], episode_id, obstacles_world, ignore_obstacles, seed_q, arm, collision_margin_m,
        )

    if lean:
        curobo_plan_motion.__annotations__["max_waypoints"] = Annotated[
            int,
            Field(
                ge=2,
                le=MAX_CUROBO_WAYPOINTS_LEAN,
                description=f"Maximum returned waypoints (2..{MAX_CUROBO_WAYPOINTS_LEAN}, default 48).",
            ),
        ]
    if not dual_arm:
        for _fn in (curobo_plan_motion, curobo_solve_ik):
            _sig = inspect.signature(_fn, eval_str=True)
            _fn.__signature__ = _sig.replace(
                parameters=[p for p in _sig.parameters.values() if p.name != "arm"]
            )

    plan_return_desc = (
        f"Returns q_waypoints_path (.npy), final_q, and goal_gripper_world_bounds (pad/palm world AABBs at final target_pose, even on collision failure) "
        f"for execute(q_waypoints_path=..., duration_s=...){dual_wp_desc} "
        f"(np.load(q_waypoints_path) for intermediate rows; inline q_waypoints only when file save is unavailable)."
        if slim_wire
        else (
            f"Returns inline q_waypoints, (when writable) saved .npy q_waypoints_path, and goal_gripper_world_bounds "
            f"(pad/palm world AABBs at final target_pose, even on collision failure) "
            f"for execute(q_waypoints_path=..., duration_s=...){dual_wp_desc}."
        )
    )
    ik_return_desc = (
        "Returns q_solution, max_abs_delta_from_seed_rad, and goal_gripper_world_bounds "
        "(pad/palm world AABBs at target_pose, even on collision failure; seed_q defaults "
        "to measured joints; q_solution may lie on another joint branch)."
    )
    plan_desc = (
        f"Plan q_waypoints toward 1-8 world-frame target_poses (read-only; handles 4x4 world<->base). "
        f"{_mcp_common_desc} {plan_return_desc}{arm_desc}"
    )
    ik_desc = (
        f"Solve IK for one world-frame target_pose (read-only; handles 4x4 world<->base). "
        f"{_mcp_common_desc} {ik_return_desc}{arm_desc}"
    )
    if lean:
        geometry = (
            " Omit orientation to hold current EE orientation."
            + (" A 6-DoF arm has no redundant joint." if per_arm_dof == 6 else "")
            + " Cuboid dims_m are full lengths [lx, ly, lz]. Obstacles inflate by collision_margin_m."
            " Checks self-collision, modeled supports/passive arm and supplied obstacles; supports cannot be ignored."
        )
        diagnostics = " Returns success and available FK errors and collision diagnostics."
        is_torque = bool(getattr(backend, "_supports_direct_torque", False))
        supports_joint_exec = bool(
            (backend.can_set_controller if is_torque else True)
            and (backend.can_set_controller or getattr(backend, "_supports_joint_targets", lambda: True)())
        )
        if not supports_joint_exec:
            plan_out = (
                " On success, returns q_waypoints_path (.npy) and num_waypoints "
                + (
                    "(feasibility/inspection only; fixed OSC executes ee_poses or Cartesian .npz)."
                    if is_torque
                    else "(feasibility/inspection only; execute takes ee_poses)."
                )
            )
            handoff = ""
        else:
            plan_out = f" On success, returns q_waypoints_path (.npy) and num_waypoints for joint execution{dual_wp_desc}."
            handoff = (
                " Call set_controller(mode='joint_pd') before executing planned paths."
                if backend.can_set_controller and is_torque else ""
            )
        plan_desc = (
            "Plan joint motion through 1-8 world-frame target_poses." + arm_desc + geometry
            + " attached_spheres are [x, y, z, radius_m] in tool frame."
            + diagnostics
            + plan_out
            + handoff
        )
        ik_desc = (
            "Solve IK for one world-frame target_pose." + arm_desc + geometry + diagnostics
            + " On success, returns q_solution and max_abs_delta_from_seed_rad. seed_q defaults to measured joints."
        )
    mcp.tool(
        name="curobo_plan_motion",
        title=None if lean else "Plan a joint trajectory via cuRobo (read-only)",
        description=plan_desc,
        annotations=readonly_ann,
        structured_output=False if eff_omit_output_schema else None,
    )(_bind_v3_episode(curobo_plan_motion, backend.episode_id) if lean else curobo_plan_motion)

    mcp.tool(
        name="curobo_solve_ik",
        title=None if lean else "Solve collision-aware IK via cuRobo (read-only)",
        description=ik_desc,
        annotations=readonly_ann,
        structured_output=False if eff_omit_output_schema else None,
    )(_bind_v3_episode(curobo_solve_ik, backend.episode_id) if lean else curobo_solve_ik)

    if not dual_arm or lean:
        _tm = getattr(mcp, "_tool_manager", None)
        for _t in (_tm.list_tools() if _tm is not None else ()):
            if _t.name in ("curobo_plan_motion", "curobo_solve_ik"):
                _fm = getattr(_t, "fn_metadata", None)
                _am = getattr(_fm, "arg_model", None) if _fm is not None else None
                if _am is not None:
                    _am.model_config["extra"] = "forbid"
                    _am.model_rebuild(force=True, _types_namespace=_t.fn.__globals__)
                    _t.parameters = _am.model_json_schema(by_alias=True)
                    if lean:
                        _t.parameters = _compact_v3_schema(_t.parameters)
                        props = _t.parameters["properties"]
                        if _t.name == "curobo_plan_motion":
                            pose = props["target_poses"]["items"]
                            seed = props["start_q"]
                            props["target_poses"]["description"] = "World goal poses [{pos, quat_wxyz|euler_xyz?}] (no duration_s)."
                            props["attached_spheres"]["items"].update(minItems=4, maxItems=4)
                            props["attached_spheres"]["description"] = "Tool-frame held spheres [[x,y,z,radius_m], ...]."
                        else:
                            pose = props["target_pose"]
                            seed = props["seed_q"]
                            props["target_pose"]["description"] = "World goal pose {pos, quat_wxyz|euler_xyz?} (no duration_s)."
                        if "arm" in props:
                            props["arm"]["description"] = "Target arm ('left' or 'right')."
                        if "obstacles_world" in props:
                            props["obstacles_world"]["description"] = "World cuboids [{name, center_m, dims_m, quat_wxyz?}]."
                        seed["description"] = "Joint seed in rad (defaults to current joints)."
                        # Timing is ignored by cuRobo. Keep the shared parser accepting it.
                        pose["properties"].pop("duration_s", None)
                        if per_arm_dof > 0:
                            seed.update(minItems=per_arm_dof, maxItems=per_arm_dof)

    return True


if __name__ == "__main__":
    _load_curobo_server()._main()
