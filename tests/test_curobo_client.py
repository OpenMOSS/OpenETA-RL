"""CPU regressions for client and solver result handling."""

import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from eta_runtime.control_v1 import curobo_bridge as bridge
from eta_runtime.control_v1._curobo_local import LocalCuroboV09Backend

POSE = [0.123456789, 0, 0, 1, 0, 0, 0]


def test_strict_ik_keeps_one_feasible_row_before_diagnostic_retry():
    raw = SimpleNamespace(
        success=np.zeros((1, 5), bool),
        feasible=np.array([[False, True, True, True, True]]),
        solution=np.array([[[0, 0], [np.nan, 1], [2, 3], [4, 5], [6, 7]]]),
        position_error=np.array([[0, 0.001, 0.01, 0.02, np.nan]]),
        rotation_error=np.array([[0, 0.001, 0.5, 0.03, 0.001]]),
    )
    backend = object.__new__(LocalCuroboV09Backend)
    backend.dof, backend.tool_frame = 2, "tip"
    backend._update_world = Mock()
    backend._goal_tool_pose = Mock(return_value=(object(), POSE[:3], POSE[3:]))
    backend._solve_pose_ik_locked = Mock(return_value=raw)
    backend._colliding_obstacle_names = Mock(side_effect=[[], ["box"]])

    def retry(*args):
        raw.solution.fill(99)
        raw.position_error.fill(0)
        return np.array([99.0, 99.0])

    backend._solve_unconstrained_ik_q_locked = retry
    result = backend._solve_ik_once_locked(
        target_pos_base=POSE[:3], target_quat_wxyz_base=POSE[3:], seed_q=None, obstacles_base=[], t0=time.monotonic()
    )
    assert result["success"] is False and result["q_solution"] is None
    assert "pos_err=0.0200m, rot_err=0.0300, feasible_q=[4.0, 5.0]" in result["error"]
    assert result["goal_colliding_obstacles"] == ["box"] and "99.0" not in result["error"]

    # Periodic joint candidate lifts onto orig_seed's branch instead of reporting a 2*pi jump.
    raw_per = SimpleNamespace(
        success=np.zeros((1, 1), bool),
        feasible=np.array([[True]]),
        solution=np.array([[[-3.13, 0.5]]]),
        position_error=np.array([[0.02]]),
        rotation_error=np.array([[0.03]]),
    )
    backend._periodic_mask = np.array([True, False])
    backend._solve_pose_ik_locked = Mock(return_value=raw_per)
    backend._solve_unconstrained_ik_q_locked = Mock(return_value=None)
    backend._colliding_obstacle_names = Mock(return_value=[])
    res_per = backend._solve_ik_once_locked(
        target_pos_base=POSE[:3],
        target_quat_wxyz_base=POSE[3:],
        seed_q=np.array([3.13, 0.5]),
        obstacles_base=[],
        t0=time.monotonic(),
    )
    assert res_per["success"] is False and res_per["q_solution"] is None
    assert f"feasible_q=[{-3.13 + 2 * np.pi}" in res_per["error"]


def test_ik_diagnostics_require_aligned_feasible_joints():
    from eta_runtime.control_v1._curobo_local import _native_plan_failure_detail

    raw = SimpleNamespace(
        feasible=[[True, False]],
        js_solution=SimpleNamespace(position=[[[1, 2], [3, 4]]]),
        position_error=[[0.04, 0]],
        rotation_error=[[0.01, 0]],
    )

    def detail():
        return _native_plan_failure_detail(raw, explain_feasibility=True, ik_dof=2)

    assert "feasible_q=[1.0, 2.0]" in detail()
    for key, value in (
        ("feasible", [[False, False]]),
        ("rotation_error", [[0], [0.01]]),
        ("position_error", None),
        ("solution", np.zeros((1, 2, 3))),
        ("solution", [[[np.inf, 1], [0, 0]]]),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(raw, key, value, raising=False)
            out = detail()
            assert "feasible_q" not in out
            if key == "solution":
                assert "pos_err=0.0400m, rot_err=0.0100" in out


@pytest.mark.parametrize("planner", [False, True])
def test_ik_seed_capacity_through_client_and_bridge(monkeypatch, planner):
    from eta_runtime.control_v1.curobo_client_pkg.curobo import inverse_kinematics as ik
    from eta_runtime.control_v1.curobo_client_pkg.curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from eta_runtime.control_v1.curobo_client_pkg.curobo.types import GoalToolPose, Pose

    monkeypatch.setitem(sys.modules, "curobo.inverse_kinematics", ik)
    client = (
        MotionPlanner(MotionPlannerCfg.create("robot.yml")).ik_solver
        if planner
        else ik.InverseKinematics(ik.InverseKinematicsCfg.create("robot.yml"))
    )
    goal = GoalToolPose.from_poses({"tip": Pose.from_list(POSE)})
    backend = object.__new__(LocalCuroboV09Backend)
    backend.dof = 2
    backend._lib_goal = Mock(return_value=goal)
    backend._lib_update_world = Mock()
    backend._lib_tensor = np.asarray
    capacities = []

    def solver(count):
        capacities.append(count)

        def solve(goal, *, seed_config, return_seeds, **kwargs):
            assert return_seeds <= count
            samples = np.arange(count * 2).reshape(1, count, 2) if seed_config is None else seed_config
            assert samples.shape == (1, count, 2)
            return SimpleNamespace(success=np.ones((1, return_seeds), bool), solution=samples[:, :return_seeds])

        return SimpleNamespace(solve_pose=solve, reset_seed=Mock())

    backend._create_lib_ik_locked = lambda *a, num_seeds, **kw: solver(num_seeds)
    backend._get_or_create_lib_planner_locked = lambda **kw: SimpleNamespace(ik_solver=solver(kw["num_ik_seeds"]))

    def call(op, **data):
        args = bridge._validate_lib_call("/lib/" + op, dict(data, scene_dict={}), robot_fields=set())
        return backend.lib_solve_ik(**args)

    client._call = call
    for count in (64, 128):
        result = client.solve_pose(goal, return_seeds=count)
        assert result.success.shape == (1, count)
        np.testing.assert_array_equal(result.solution, np.arange(count * 2).reshape(1, count, 2))
        seeds = np.arange(count * 2).reshape(1, count, 2) / 256
        np.testing.assert_array_equal(client.solve_pose(goal, seed_config=seeds).solution, seeds[:, :1])
    assert capacities == ([64, 64, 128, 128] if planner else [64, 128])
    for bad in ({"return_seeds": 129}, {"return_seeds": True}, {"seed_config": np.zeros((1, 129, 2))}):
        with pytest.raises(ValueError):
            client.solve_pose(goal, **bad)


def test_fk_link_spheres_preserve_batch_horizon_and_order():
    from eta_runtime.control_v1.curobo_client_pkg.curobo.kinematics import Kinematics, KinematicsCfg

    spheres = np.arange(96).reshape(2, 3, 4, 4)
    poses = SimpleNamespace(tool_frames=["tip"], position=np.zeros((2, 3, 1, 3)), quaternion=np.ones((2, 3, 1, 4)))
    links = {"arm": [0, 2], "tip": [1, 3]}
    cfg = SimpleNamespace(link_name_to_idx_map={"arm": 0, "tip": 1}, get_sphere_index_from_link_name=links.get)
    backend = object.__new__(LocalCuroboV09Backend)
    backend._lib_joints = lambda q: q
    backend._kin = SimpleNamespace(
        kinematics_config=cfg, compute_kinematics=lambda q: SimpleNamespace(tool_poses=poses, robot_spheres=spheres)
    )
    kin = Kinematics(KinematicsCfg.create("robot.yml"))
    kin._call = lambda op, include_scene, **kw: backend.lib_compute_kinematics(**kw)
    state = kin.compute_kinematics(np.zeros((2, 3, 2)))
    assert state.get_link_spheres() is state.robot_spheres
    np.testing.assert_array_equal(state.get_link_spheres("tip"), spheres[..., [1, 3], :])
    assert state.get_link_spheres("missing").shape == (2, 3, 0, 4)
    kin._compute_spheres = False
    assert kin.compute_kinematics([[0, 0]]).get_link_spheres("arm") is None


def test_only_sphere_accepts_xyz_pose():
    from eta_runtime.control_v1.curobo_client_pkg.curobo.scene import Capsule, Cuboid, Cylinder, Sphere

    xyz = [0.1, -0.2, 0.3]
    assert Sphere("ball", pose=xyz) == Sphere("ball", position=xyz)
    assert Sphere("ball", pose=np.array(xyz)).pose == [*xyz, 1, 0, 0, 0]
    assert Sphere("ball", pose=[*xyz, 0, 1, 0, 0]).pose == [*xyz, 0, 1, 0, 0]
    with pytest.raises(ValueError):
        Sphere("bad", pose=[0, np.nan, 0])
    for obstacle in (Cuboid, Cylinder, Capsule):
        with pytest.raises(ValueError):
            obstacle("bad", pose=xyz)
