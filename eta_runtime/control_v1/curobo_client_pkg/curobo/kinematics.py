"""Robot-base forward kinematics."""

import os
from dataclasses import dataclass
from types import SimpleNamespace

from ._rpc import _Config, _RobotMetaMixin, _Solver
from .types import DeviceCfg, JointLimits, ToolPose


class KinematicsCfg(_Config):
    @classmethod
    def from_robot_yaml_file(cls, file_path, tool_frames=None, device_cfg=DeviceCfg(),
                            urdf_path=None, **kwargs):
        if kwargs:
            bad = ", ".join(sorted(kwargs))
            raise TypeError(
                f"KinematicsCfg.from_robot_yaml_file() got unexpected keyword argument(s): {bad}; "
                "only (file_path, tool_frames=None, device_cfg=...) are accepted"
            )
        if urdf_path is not None:
            raise ValueError("robot YAML overrides are unavailable in an episode")
        return cls(os.fspath(file_path), tool_frames=tool_frames)

    @classmethod
    def create(cls, robot, tool_frames=None, device_cfg=DeviceCfg(), urdf_path=None, **kwargs):
        return cls.from_robot_yaml_file(
            robot, tool_frames=tool_frames, device_cfg=device_cfg, urdf_path=urdf_path, **kwargs
        )


@dataclass
class KinematicsState:
    tool_poses: ToolPose | None = None
    tool_jacobians: object = None
    robot_spheres: object = None
    robot_com: object = None
    robot_collision_geometry: object = None
    _sphere_links = ()

    @property
    def tool_frames(self):
        return self.tool_poses.tool_frames if self.tool_poses is not None else []

    def get_link_spheres(self, link_name: str | None = None):
        if link_name is None or self.robot_spheres is None:
            return self.robot_spheres
        indices = [i for i, name in enumerate(self._sphere_links) if name == link_name]
        return self.robot_spheres[..., indices, :]


class Kinematics(_RobotMetaMixin, _Solver):
    def __init__(self, config, compute_jacobian=False, compute_spheres=True, compute_com=False):
        if compute_com:
            raise ValueError("robot center-of-mass is unavailable in episode forward kinematics")
        super().__init__(config)
        self._compute_jacobian = bool(compute_jacobian)
        self._compute_spheres = bool(compute_spheres)

    def compute_kinematics(self, joint_state, idxs_env=None):
        if idxs_env is not None:
            raise ValueError("only one collision environment is available")
        poses, spheres, jacobians, links = self._fk(
            joint_state,
            compute_spheres=self._compute_spheres,
            compute_jacobian=self._compute_jacobian,
        )
        state = KinematicsState(tool_poses=poses, tool_jacobians=jacobians, robot_spheres=spheres)
        state._sphere_links = links
        return state

    @property
    def dof(self):
        return int(self._metadata()["dof"])

    def get_joint_limits(self):
        jl = self._metadata().get("joint_limits")
        return JointLimits(**jl) if isinstance(jl, dict) else None

    @property
    def kinematics_config(self):
        return SimpleNamespace(
            joint_limits=self.get_joint_limits(),
            joint_names=self.joint_names,
            tool_frames=self.tool_frames,
        )
