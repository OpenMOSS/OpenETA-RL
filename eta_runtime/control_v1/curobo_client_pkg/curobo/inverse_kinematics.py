"""Episode RPC implementation of curobo.inverse_kinematics."""

from dataclasses import dataclass, field

import numpy as np

from ._rpc import (
    _Config,
    _RobotMetaMixin,
    _WorldSolver,
    _factory_config,
    _goal,
    _joints,
    _result,
    _validate_ik_goal,
)
from .types import DeviceCfg, JointState, _array


def _is_real_in(val, low, high):
    return type(val) in (int, float) and np.isfinite(val) and low <= float(val) <= high


@dataclass
class InverseKinematicsCfg(_Config):
    max_batch_size: int = 1
    max_goalset: int = 1
    num_seeds: int = 32
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.01
    random_seed: int = 123

    @classmethod
    def create(
        cls,
        robot,
        optimizer_configs=['ik/particle_ik.yml', 'ik/lbfgs_ik.yml'],
        metrics_rollout='metrics_base.yml',
        transition_model='ik/transition_ik.yml',
        scene_model=None,
        collision_cache=None,
        self_collision_check=True,
        device_cfg=DeviceCfg(),
        num_seeds=32,
        position_tolerance=0.005,
        orientation_tolerance=0.05,
        use_cuda_graph=True,
        random_seed=123,
        optimizer_collision_activation_distance=0.01,
        store_debug=False,
        override_optimizer_num_iters={'particle': None, 'lbfgs': None},
        transition_model_config_instance_type=None,
        cost_manager_config_instance_type=None,
        override_iters_for_multi_link_ik=None,
        optimization_dt=None,
        load_collision_spheres=True,
        velocity_regularization_weight=None,
        acceleration_regularization_weight=None,
        success_requires_convergence=True,
        seed_position_weight=1.0,
        seed_orientation_weight=1.0,
        seed_velocity_weight=0.0,
        seed_acceleration_weight=0.0,
        seed_solver_num_seeds=32,
        max_batch_size=1,
        multi_env=False,
        max_goalset=1,
        position_rank_weight=None,
        orientation_rank_weight=None,
        cspace_rank_weight=1.0,
    ):
        if type(max_batch_size) is not int or not 1 <= max_batch_size <= 64:
            raise ValueError("episode IK supports batches of 1 to 64 goals")
        if type(max_goalset) is not int or not 1 <= max_goalset <= 32:
            raise ValueError("episode IK supports max_goalset of 1 to 32")
        return _factory_config(
            cls,
            cls.create,
            locals(),
            robot,
            scene_model,
            accepted=('robot', 'scene_model', 'device_cfg', 'max_batch_size', 'max_goalset'),
            validators={
                'num_seeds': lambda v: type(v) is int and 1 <= v <= 128,
                'position_tolerance': lambda v: _is_real_in(v, 1e-5, 0.2),
                'orientation_tolerance': lambda v: _is_real_in(v, 1e-4, 1.5),
                'optimizer_collision_activation_distance': lambda v: _is_real_in(v, 0.0, 0.2),
                'random_seed': lambda v: type(v) is int and 0 <= v <= 2**31 - 1,
            },
            max_batch_size=max_batch_size,
            max_goalset=max_goalset,
            num_seeds=int(num_seeds),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            random_seed=int(random_seed),
        )


@dataclass
class InverseKinematicsResult:
    success: np.ndarray
    solution: np.ndarray | None = None
    js_solution: JointState | None = None
    position_error: np.ndarray | None = None
    rotation_error: np.ndarray | None = None
    cspace_error: np.ndarray | None = None
    goalset_index: np.ndarray | None = None
    solve_time: float = 0.0
    total_time: float = 0.0
    debug_info: dict = field(default_factory=dict)
    optimized_seeds: np.ndarray | None = None
    metrics: object = None
    position_tolerance: float = 0.0
    orientation_tolerance: float = 0.0
    seed_rank: np.ndarray | None = None
    seed_cost: np.ndarray | None = None
    batch_size: int = 0
    num_seeds: int = 0
    total_cost_reshaped: np.ndarray | None = None
    solution_state: JointState | None = None
    feasible: np.ndarray | None = None
    status = None


class InverseKinematics(_RobotMetaMixin, _WorldSolver):
    def __init__(self, config, scene_collision_checker=None):
        if scene_collision_checker is not None:
            raise ValueError("the episode server owns the collision checker")
        super().__init__(config)

    def solve_pose(self, goal_tool_poses, current_state=None, seed_config=None, return_seeds=1,
                   run_optimizer=True, tool_relative_transform_target=None):
        max_gs = _validate_ik_goal(self.config, goal_tool_poses, tool_relative_transform_target)
        seed_q = None if seed_config is None else _array(seed_config).tolist()
        extra = {"planner_ik": True} if getattr(self, "_planner_ik", False) else {}
        if max_gs > 1:
            extra["max_goalset"] = max_gs
        eff_spheres = getattr(self, "_attached_spheres", None)
        if eff_spheres:
            extra["attached_spheres"] = eff_spheres
        for key, default in (
            ("num_seeds", 32),
            ("position_tolerance", 0.005),
            ("orientation_tolerance", 0.05),
            ("optimizer_collision_activation_distance", 0.01),
            ("random_seed", 123),
        ):
            val = getattr(self.config, key, default)
            if val != default:
                extra[key] = val
        data = self._call("solve_ik", goal_poses_by_frame=_goal(goal_tool_poses), seed_q=seed_q,
                          current_q=_joints(current_state), return_seeds=return_seeds,
                          run_optimizer=run_optimizer, max_batch_size=self.config.max_batch_size, **extra)
        return _result(InverseKinematicsResult, data)
