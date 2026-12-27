"""Wire format shared by the public client solvers."""

import http.client
import inspect
import json
import os
import socket
from dataclasses import dataclass, fields

import numpy as np

from .scene import Capsule, Cuboid, Cylinder, Scene, Sphere, _coerce_obstacle_pose
from .types import JointState, ToolPose, _array


_RESIDENT_CACHE_CAPACITY = {
    "cuboid": 320,
    "capsule": 16,
    "sphere": 16,
    "cylinder": 16,
    "mesh": 2,
    "voxel": 0,
}


def _valid_collision_cache(cache):
    if cache is None:
        return True
    if not isinstance(cache, dict) or cache.keys() - _RESIDENT_CACHE_CAPACITY.keys():
        return False
    return all(type(v) is int and 0 <= v <= _RESIDENT_CACHE_CAPACITY[k] for k, v in cache.items())


class _Connection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(os.environ["ETA_CUROBO_EPISODE_SOCK"])


@dataclass
class _Config:
    robot: str
    scene_model: Scene | None = None
    tool_frames: list[str] | None = None


def _factory_config(cls, factory, options, robot, scene, *, accepted=(), validators=None, **extra):
    if scene is not None and not isinstance(scene, Scene):
        raise TypeError("scene_model must be an explicit curobo.scene.Scene")
    checks = {
        "use_cuda_graph": lambda v: isinstance(v, bool),
        "collision_cache": _valid_collision_cache,
        **(validators or {}),
    }
    for name, param in inspect.signature(factory).parameters.items():
        if name in checks:
            if not checks[name](options[name]):
                raise ValueError(f"invalid value for {name}={options[name]!r} on the episode cuRobo server")
            continue
        if name not in accepted and options[name] != param.default:
            raise ValueError(f"{name} cannot be overridden on the episode cuRobo server")
    return cls(os.fspath(robot), scene, **extra)


def _scene(scene):
    if not isinstance(scene, Scene):
        raise TypeError("expected curobo.scene.Scene")
    if scene.mesh or scene.voxel:
        raise ValueError("mesh and voxel scenes are not supported")
    result = {"cuboid": [], "sphere": [], "capsule": [], "cylinder": []}
    for item in (*scene.cuboid, *scene.sphere, *scene.capsule, *scene.cylinder):
        pose = (
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            if isinstance(item, Capsule) and item.pose is None
            else _coerce_obstacle_pose(item.pose)
        )
        values = {"name": item.name, "pose": pose}
        if isinstance(item, Cuboid):
            result["cuboid"].append(dict(values, dims=_array(item.dims).tolist()))
        elif isinstance(item, Sphere):
            result["sphere"].append(dict(values, radius=float(item.radius)))
        elif isinstance(item, Capsule):
            result["capsule"].append(
                dict(values, radius=float(item.radius), base=_array(item.base).tolist(), tip=_array(item.tip).tolist())
            )
        elif isinstance(item, Cylinder):
            result["cylinder"].append(dict(values, radius=float(item.radius), height=float(item.height)))
        else:
            raise ValueError(f"unsupported obstacle type: {type(item).__name__}")
    return result


def _joints(state):
    if state is None:
        return None
    if not isinstance(state, JointState):
        return {"joint_names": None, "position": _array(state).tolist()}
    data = {"joint_names": state.joint_names}
    for name in ("position", "velocity", "acceleration", "jerk", "dt"):
        value = getattr(state, name)
        if value is not None:
            data[name] = value.tolist()
    return data


def _fk_joints(state):
    if not isinstance(state, JointState):
        return {"position": _array(state).tolist()}
    return {
        "position": state.position.tolist(),
        **({"joint_names": state.joint_names} if state.joint_names is not None else {}),
    }


def _goal(goal):
    poses = np.concatenate((goal.position, goal.quaternion), axis=-1)
    return {frame: poses[:, :, i].tolist() for i, frame in enumerate(goal.tool_frames)}


def _validate_ik_goal(config, goal, relative_target):
    if relative_target is not None:
        raise ValueError("relative tool targets are unavailable in episode IK")
    if goal.batch_size > config.max_batch_size:
        raise ValueError(f"goal batch_size {goal.batch_size} exceeds max_batch_size {config.max_batch_size}")
    max_goalset = getattr(config, "max_goalset", 1)
    if goal.num_goalset > max_goalset:
        raise ValueError(f"goal num_goalset {goal.num_goalset} exceeds max_goalset {max_goalset}")
    return max_goalset


def _result(result_type, data):
    values = {}
    # Array payloads stay as JSON lists for raw callers. The sidecar restores dtype and shape.
    arrays = data.get("_arrays", {})
    for field in fields(result_type):
        if field.name not in data:
            continue
        value = data[field.name]
        if field.name in arrays:
            dtype, shape = arrays[field.name]
            value = np.asarray(value, dtype=dtype).reshape(shape)
        elif isinstance(value, dict) and "position" in value and field.type == (JointState | None):
            value = _result(JointState, value)
        elif value is not None and field.type in (np.ndarray, np.ndarray | None):
            value = _array(value)
        values[field.name] = value
    result = result_type(**values)
    if hasattr(result, "status"):
        result.status = data.get("status")
    return result


class _Solver:
    def __init__(self, config):
        self.config = config
        self._meta_cache = None

    def _call(self, operation, *, include_scene=True, **data):
        payload = dict(data, robot=self.config.robot)
        if include_scene:
            payload["scene_dict"] = self._scene
        body = json.dumps(payload, allow_nan=False)
        conn = _Connection("localhost", timeout=190)
        try:
            conn.request("POST", "/lib/" + operation, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = json.load(response)
            if response.status != 200:
                raise (ValueError if response.status == 400 else RuntimeError)(result["error"])
            return result
        finally:
            conn.close()

    def _metadata(self):
        if self._meta_cache is None:
            self._meta_cache = self._call("metadata", include_scene=False)
        return self._meta_cache

    def _fk(self, state, *, compute_spheres=True, compute_jacobian=False):
        extra = {"compute_jacobian": True} if compute_jacobian else {}
        result = self._call(
            "fk",
            include_scene=False,
            q_batch=_fk_joints(state),
            tool_frames=self.config.tool_frames,
            compute_spheres=compute_spheres,
            **extra,
        )
        poses = ToolPose(result["tool_frames"], result["position"], result["quaternion"])
        spheres = _array(result["robot_spheres"]) if result.get("robot_spheres") is not None else None
        jacobians = _array(result["tool_jacobians"]) if result.get("tool_jacobians") is not None else None
        return poses, spheres, jacobians, result.get("sphere_links", ())


class _RobotMetaMixin:
    @property
    def joint_names(self):
        return list(self._metadata()["joint_names"])

    @property
    def action_dim(self):
        return int(self._metadata()["dof"])

    @property
    def tool_frames(self):
        if self.config.tool_frames is not None:
            return list(self.config.tool_frames)
        return list(self._metadata()["tool_frames"])

    @property
    def default_joint_state(self):
        return _result(JointState, self._metadata()["default_joint_state"])

    @property
    def kinematics(self):
        kin = getattr(self, "_kinematics", None)
        if kin is None:
            from .kinematics import Kinematics

            kin = Kinematics(self.config)
            kin._metadata = self._metadata
            self._kinematics = kin
        return kin


def _attached_spheres_payload(spheres):
    if spheres is None:
        return None
    arr = _array(spheres, np.float64)
    if arr.size == 0:
        return []
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] > 8:
        raise ValueError("attached_spheres must have shape [<= 8, 4] ([x, y, z, radius_m] in tool_frame)")
    if not np.isfinite(arr).all() or (arr[:, 3] <= 0.0).any() or (arr[:, 3] > 0.5).any():
        raise ValueError("attached_spheres entries must be finite with radius_m in (0, 0.5] m")
    return arr.tolist()


class _WorldSolver(_Solver):
    def __init__(self, config):
        super().__init__(config)
        self._scene = _scene(config.scene_model if config.scene_model is not None else Scene())
        self._attached_spheres = None

    def update_world(self, scene_cfg):
        self._scene = _scene(scene_cfg)

    def set_attached_spheres(self, spheres):
        cleaned = _attached_spheres_payload(spheres)
        self._attached_spheres = cleaned if cleaned else None

    def clear_attached_spheres(self):
        self._attached_spheres = None

    def reset_seed(self):
        return None
