"""Episode RPC implementation of curobo.motion_planner."""

from dataclasses import dataclass

import numpy as np

from ._rpc import (
    _Config,
    _RobotMetaMixin,
    _WorldSolver,
    _array,
    _factory_config,
    _goal,
    _joints,
    _result,
    _validate_ik_goal,
)
from .inverse_kinematics import InverseKinematics, InverseKinematicsCfg, InverseKinematicsResult, _is_real_in
from .types import DeviceCfg, JointState, _JOINT_TRAJECTORY_FIELDS


@dataclass
class MotionPlannerCfg(_Config):
    always_run_trajopt: bool = True
    run_trajopt_on_graph_seed: bool = True
    enable_trajopt: bool = True
    max_batch_size: int = 1
    max_goalset: int = 1
    num_ik_seeds: int | None = None
    num_trajopt_seeds: int | None = None
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    interpolation_dt: float = 0.025
    optimizer_collision_activation_distance: float = 0.01
    random_seed: int = 123

    @classmethod
    def create(
        cls,
        robot,
        ik_optimizer_configs=['ik/lbfgs_ik.yml'],
        ik_transition_model='ik/transition_ik.yml',
        metrics_rollout='metrics_base.yml',
        trajopt_optimizer_configs=['trajopt/lbfgs_bspline_trajopt.yml'],
        trajopt_transition_model='trajopt/transition_bspline_trajopt.yml',
        graph_planner_config='graph_planner/exact_graph_planner.yml',
        graph_planner_resources_config='graph_planner/resources.yml',
        graph_planner_rollout='metrics_base.yml',
        graph_planner_transition_model='graph_planner/transition_graph_planner.yml',
        scene_model=None,
        collision_cache=None,
        self_collision_check=True,
        device_cfg=DeviceCfg(),
        num_ik_seeds=None,
        num_trajopt_seeds=None,
        position_tolerance=0.005,
        orientation_tolerance=0.05,
        use_cuda_graph=True,
        random_seed=123,
        optimizer_collision_activation_distance=0.01,
        store_debug=False,
        transition_model_config_instance_type=None,
        cost_manager_config_instance_type=None,
        max_batch_size=1,
        multi_env=False,
        max_goalset=1,
        interpolation_dt=0.025,
        interpolation_buffer_size=None,
        ik_position_rank_weight=None,
        ik_orientation_rank_weight=None,
        ik_cspace_rank_weight=5.0,
        graph_planner_algorithm='prm',
        rrt_planner_config=None,
        fit_graph_seed_to_bspline=True,
        always_run_trajopt=True,
        run_trajopt_on_graph_seed=True,
        enable_trajopt=True,
        ik_metrics_rollout=None,
        trajopt_metrics_rollout=None,
        enable_timeopt=True,
        num_knots=None,
    ):
        return _factory_config(
            cls,
            cls.create,
            locals(),
            robot,
            scene_model,
            accepted=('robot', 'scene_model', 'device_cfg'),
            validators={
                'max_batch_size': lambda v: type(v) is int and 1 <= v <= 64,
                'max_goalset': lambda v: type(v) is int and 1 <= v <= 32,
                'num_ik_seeds': lambda v: v is None or (type(v) is int and 1 <= v <= 128),
                'num_trajopt_seeds': lambda v: v is None or (type(v) is int and 1 <= v <= 32),
                'position_tolerance': lambda v: _is_real_in(v, 1e-5, 0.2),
                'orientation_tolerance': lambda v: _is_real_in(v, 1e-4, 1.5),
                'interpolation_dt': lambda v: _is_real_in(v, 0.005, 0.2),
                'optimizer_collision_activation_distance': lambda v: _is_real_in(v, 0.0, 0.2),
                'random_seed': lambda v: type(v) is int and 0 <= v <= 2**31 - 1,
                'always_run_trajopt': lambda v: type(v) is bool,
                'run_trajopt_on_graph_seed': lambda v: type(v) is bool,
                'enable_trajopt': lambda v: type(v) is bool,
            },
            always_run_trajopt=always_run_trajopt,
            run_trajopt_on_graph_seed=run_trajopt_on_graph_seed,
            enable_trajopt=enable_trajopt,
            max_batch_size=int(max_batch_size),
            max_goalset=int(max_goalset),
            num_ik_seeds=num_ik_seeds,
            num_trajopt_seeds=num_trajopt_seeds,
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            interpolation_dt=float(interpolation_dt),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            random_seed=int(random_seed),
        )


@dataclass
class TrajOptSolverResult(InverseKinematicsResult):
    interpolated_trajectory: JointState | None = None
    interpolated_last_tstep: np.ndarray | None = None
    interpolated_metrics: object = None
    maximum_trajectory_dt: np.ndarray | None = None
    minimum_trajectory_dt: np.ndarray | None = None
    trajectory_source: str | None = None
    timeopt_duration: np.ndarray | None = None
    timeopt_time: float = 0.0
    path_position_error: np.ndarray | None = None
    path_rotation_error: np.ndarray | None = None
    waypoint_indices: np.ndarray | None = None

    def get_interpolated_plan(self):
        trajectory, steps = self.interpolated_trajectory, self.interpolated_last_tstep
        if trajectory is None or steps is None:
            return trajectory
        flat = np.asarray(steps).reshape(-1)
        if flat.size == 0:
            return trajectory
        if flat.size > 1:
            raise ValueError("only single result is supported")
        if trajectory.position.ndim < 2:
            raise ValueError("JointState does not have horizon")
        end = int(flat[0]) or trajectory.position.shape[-2]
        return JointState(
            **{name: value[..., :end, :].copy()
               for name in _JOINT_TRAJECTORY_FIELDS
               if (value := getattr(trajectory, name)) is not None},
            joint_names=trajectory.joint_names, dt=trajectory.dt,
            device_cfg=trajectory.device_cfg, control_space=trajectory.control_space,
        )


class _PlannerInverseKinematics(InverseKinematics):
    def __init__(self, planner):
        self._planner = planner
        cfg = planner.config
        self.config = InverseKinematicsCfg(
            cfg.robot,
            cfg.scene_model,
            max_batch_size=getattr(cfg, "max_batch_size", 1),
            max_goalset=getattr(cfg, "max_goalset", 1),
            num_seeds=32 if cfg.num_ik_seeds is None else cfg.num_ik_seeds,
            position_tolerance=cfg.position_tolerance,
            orientation_tolerance=cfg.orientation_tolerance,
            optimizer_collision_activation_distance=cfg.optimizer_collision_activation_distance,
            random_seed=cfg.random_seed,
        )
        self._planner_ik = True

    @property
    def _scene(self):
        return self._planner._scene

    def update_world(self, scene_cfg):
        self._planner.update_world(scene_cfg)

    def _metadata(self):
        return self._planner._metadata()

    def solve_pose(self, goal_tool_poses, current_state=None, seed_config=None, return_seeds=1,
                   run_optimizer=True, tool_relative_transform_target=None):
        max_gs = _validate_ik_goal(self.config, goal_tool_poses, tool_relative_transform_target)
        seed_q = None if seed_config is None else _array(seed_config).tolist()
        extra = dict(self._planner._cfg_payload())
        if max_gs > 1:
            extra["max_goalset"] = max_gs
        eff_spheres = getattr(self._planner, "_attached_spheres", None)
        if eff_spheres:
            extra["attached_spheres"] = eff_spheres
        data = self._call(
            "solve_ik",
            goal_poses_by_frame=_goal(goal_tool_poses),
            seed_q=seed_q,
            current_q=_joints(current_state),
            return_seeds=return_seeds,
            run_optimizer=run_optimizer,
            max_batch_size=self.config.max_batch_size,
            planner_ik=True,
            **extra,
        )
        return _result(InverseKinematicsResult, data)


class MotionPlanner(_RobotMetaMixin, _WorldSolver):
    def __init__(self, config):
        super().__init__(config)
        self.ik_solver = _PlannerInverseKinematics(self)

    def compute_kinematics(self, state):
        return self.kinematics.compute_kinematics(state)

    def _cfg_payload(self):
        out = {}
        for key, default in (
            ("max_goalset", 1),
            ("num_ik_seeds", None),
            ("num_trajopt_seeds", None),
            ("position_tolerance", 0.005),
            ("orientation_tolerance", 0.05),
            ("interpolation_dt", 0.025),
            ("optimizer_collision_activation_distance", 0.01),
            ("random_seed", 123),
        ):
            val = getattr(self.config, key, default)
            if val is not None and val != default:
                if key == "num_ik_seeds" and val == 32:
                    continue
                if key == "num_trajopt_seeds" and val == 4:
                    continue
                out[key] = val
        return out

    def _plan(self, mode, current_state, max_attempts, **data):
        for flag in ("always_run_trajopt", "run_trajopt_on_graph_seed", "enable_trajopt"):
            data[flag] = getattr(self.config, flag, True)
        data.update(self._cfg_payload())
        eff_spheres = getattr(self, "_attached_spheres", None)
        if eff_spheres:
            data["attached_spheres"] = eff_spheres
        result = self._call("plan_motion", mode=mode, current_q=_joints(current_state),
                            max_attempts=max_attempts, **data)
        if "success" in result:
            return _result(TrajOptSolverResult, result)
        failed = TrajOptSolverResult(success=np.array([False], dtype=bool), batch_size=1)
        failed.status = result.get("status") or "no_solution"
        return failed

    def plan_pose(self, goal_tool_poses, current_state, use_implicit_goal=True, max_attempts=20,
                  enable_graph_attempt=1, tool_relative_transform_target=None, finetune_attempts=1,
                  outer_iterations=1):
        if tool_relative_transform_target is not None:
            raise ValueError("relative tool targets are unavailable in episode planning")
        max_gs = getattr(self.config, "max_goalset", 1)
        if goal_tool_poses.num_goalset > max_gs:
            raise ValueError(
                f"goal num_goalset {goal_tool_poses.num_goalset} exceeds max_goalset {max_gs}"
            )
        return self._plan("pose", current_state, max_attempts,
                          goal_poses_by_frame=_goal(goal_tool_poses), use_implicit_goal=use_implicit_goal,
                          enable_graph_attempt=enable_graph_attempt, finetune_attempts=finetune_attempts,
                          outer_iterations=outer_iterations)

    def plan_cspace(self, goal_state, current_state, max_attempts=20, enable_graph_attempt=1,
                    finetune_attempts=1):
        return self._plan("cspace", current_state, max_attempts, goal_q=_joints(goal_state),
                          enable_graph_attempt=enable_graph_attempt, finetune_attempts=finetune_attempts)

    def plan_pose_waypoints(self, waypoints, current_state, *, path_tolerance, final_tolerance,
                            max_attempts=20, finetune_attempts=1, track_orientation=True,
                            outer_iterations=4):
        return self._plan("waypoints", current_state, max_attempts, goal_poses_by_frame=_goal(waypoints),
                          path_tolerance=list(path_tolerance), final_tolerance=list(final_tolerance),
                          finetune_attempts=finetune_attempts, track_orientation=track_orientation,
                          outer_iterations=outer_iterations)
