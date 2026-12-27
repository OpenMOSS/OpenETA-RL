from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eta_runtime.control_v1._libero_worker import (
    _geom_in_site,
    _has_robot_support,
    _LiberoSimSession,
    _loaded_contacts,
)


class _SiteStub:
    def __init__(self, size: list[float], parent_name: str | None = None) -> None:
        self.size = np.asarray(size, dtype=np.float64)
        self.parent_name = parent_name


def test_robot_support_requires_upward_load_or_a_strong_grasp() -> None:
    pad = (1, np.zeros(3), np.array([-0.98, 0, 0.2]))
    assert not _has_robot_support([(*pad, 0.3, -0.2)], {1})
    assert not _has_robot_support([(*pad, 0.3, 0.003)], {1})
    assert _has_robot_support([(*pad, 0.3, 0.06)], {1})
    assert _has_robot_support([(*pad, 0.6, -0.2)], {1})


def test_in_site_leaning_caddy_shelf_bays_and_fp_rejection() -> None:
    """In(A, site): 25-deg leaning caddy book & shelf bays pass; rim bridge, wrong bay, exterior drawer & robot hold fail."""
    xml = """
    <mujoco>
      <worldbody>
        <geom name="table_top" type="box" pos="0 0 0.89" size="1.0 1.0 0.01"/>
        <body name="desk_caddy_1_main" pos="0 0 0.90">
          <geom name="desk_caddy_1_floor" type="box" pos="0 0 0.005" size="0.08 0.07 0.005"/>
          <geom name="desk_caddy_1_front_wall" type="box" pos="0 -0.068 0.04" size="0.08 0.003 0.04"/>
          <geom name="desk_caddy_1_div" type="box" pos="0 -0.004 0.075" size="0.08 0.003 0.075"/>
          <site name="desk_caddy_1_front_contain_region" type="box" pos="0 -0.036 0.045" size="0.062 0.028 0.036"/>
          <site name="desk_caddy_1_back_contain_region" type="box" pos="0 0.034 0.070" size="0.062 0.028 0.060"/>
        </body>
        <body name="wooden_two_layer_shelf_1_main" pos="0.5 0 0.90">
          <geom name="shelf_mid" type="box" pos="0 0 0.070" size="0.15 0.09 0.002"/>
          <geom name="shelf_roof" type="box" pos="0 0 0.208" size="0.17 0.095 0.002"/>
          <site name="wooden_two_layer_shelf_1_top_region" type="box" pos="0 0 0.138" size="0.15 0.085 0.068"/>
          <site name="wooden_two_layer_shelf_1_bottom_region" type="box" pos="0 0 0.034" size="0.15 0.085 0.034"/>
        </body>
        <body name="black_book_1_main" pos="0 -0.036 0.98">
          <freejoint/>
          <geom name="black_book_1_g0" type="box" pos="0 0 0.069" size="0.045 0.012 0.067"/>
        </body>
        <body name="gripper0_finger" pos="0 0 2.0">
          <freejoint/>
          <geom name="gripper0_pad" type="box" size="0.01 0.01 0.01"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    sites = {
        "desk_caddy_1_front_contain_region": _SiteStub([0.062, 0.028, 0.036], "desk_caddy_1"),
        "desk_caddy_1_back_contain_region": _SiteStub([0.062, 0.028, 0.060], "desk_caddy_1"),
        "wooden_two_layer_shelf_1_top_region": _SiteStub([0.15, 0.085, 0.068], "wooden_two_layer_shelf_1"),
        "wooden_two_layer_shelf_1_bottom_region": _SiteStub([0.15, 0.085, 0.034], "wooden_two_layer_shelf_1"),
    }
    env = SimpleNamespace(
        object_sites_dict=sites,
        parsed_problem={"goal_state": [["in", "black_book_1", "desk_caddy_1_front_contain_region"]]},
        _eval_predicate=lambda _a: False,
    )
    sess = object.__new__(_LiberoSimSession)
    sess.model = model
    sess.data = data
    sess._env = env
    sess._wrapper = SimpleNamespace(check_success=lambda: False)

    def _set_book(pos_xyz: list[float], euler_deg: list[float]) -> None:
        q_xyzw = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()
        data.qvel[:] = 0.0
        data.qpos[0:3] = pos_xyz
        data.qpos[3:7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        data.qpos[7:10] = [0.0, 0.0, 2.0]
        data.qpos[10:14] = [1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        # Settle onto floor so mj_contactForce > 0
        for _ in range(45):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    # 1. Leaning 25 deg inside 5.6 cm front pocket (floor-seated, midpoint leans out toward -Y) -> PASS
    _set_book([0.0, -0.028, 0.913], [25.0, 0.0, 0.0])
    assert _geom_in_site(model, data, env, "black_book_1", "desk_caddy_1_front_contain_region") is True
    assert sess._check_task_success() is True
    # Wrong compartment (back) MUST FAIL
    assert _geom_in_site(model, data, env, "black_book_1", "desk_caddy_1_back_contain_region") is False

    # 2. Rim-bridged across front wall & divider high above floor -> MUST FAIL
    _set_book([0.0, -0.036, 0.985], [90.0, 0.0, 0.0])
    assert _geom_in_site(model, data, env, "black_book_1", "desk_caddy_1_front_contain_region") is False

    # 3. Book resting on shelf roof for upper-bay goal -> MUST FAIL
    _set_book([0.5, 0.0, 1.112], [0.0, 0.0, 0.0])
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_top_region") is False

    def check_upstream_paths(expected: bool) -> None:
        target = "wooden_two_layer_shelf_1_top_region"
        inside = ["in", "black_book_1", target]
        on = ["on", "black_book_1", target]
        for goal in ([inside], [on], [["on", "desk_caddy_1", "table_top"], inside]):
            env.parsed_problem["goal_state"] = goal
            for wrapper_ok in (True, False):
                sess._wrapper.check_success = lambda ok=wrapper_ok: ok
                env._eval_predicate = lambda _a, ok=wrapper_ok: not ok
                assert sess._check_task_success() is expected, (goal, wrapper_ok)

    # 4. Book lying flat on its 1.2 cm thin face inside upper bay (on shelf_mid z=0.972) -> PASS top_region, FAIL bottom_region
    _set_book([0.5, 0.069, 0.985], [90.0, 0.0, 0.0])
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_top_region") is True
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_bottom_region") is False
    check_upstream_paths(True)

    # A light lateral touch on the resting book is not support.
    book = data.geom("black_book_1_g0")
    pad_id = model.geom("gripper0_pad").id
    data.qpos[7:10] = book.xpos + [0.05499, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    assert any(g == pad_id and n[2] <= 0.1 and f < 0.5 for g, _, n, f, _ in _loaded_contacts(model, data, {book.id}))
    check_upstream_paths(True)

    # A tilted pad grazing the overhanging edge has an upward normal but pushes down.
    _set_book([0.615, 0.069, 0.985], [90.0, 0.0, 0.0])
    tilt = Rotation.from_euler("y", 12, degrees=True)
    data.qpos[7:10] = book.xpos + [0.045, 0, -0.012] + tilt.apply([0.00999, 0, 0])
    data.qpos[10:14] = np.roll(tilt.as_quat(), 1)
    data.qvel[:] = 0
    data.qvel[8] = 0.06
    mujoco.mj_forward(model, data)
    assert any(
        g == pad_id and n[2] > 0.1 and 0 < fn < 0.005 and fz < 0
        for g, _, n, fn, fz in _loaded_contacts(model, data, {book.id})
    )
    check_upstream_paths(True)
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_top_region")

    # 5. Book lying flat inside lower bay (on tabletop z=0.90 under middle shelf) -> PASS bottom_region, FAIL top_region
    _set_book([0.5, 0.069, 0.913], [90.0, 0.0, 0.0])
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_bottom_region") is True
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_top_region") is False

    # 6. Held/supported by robot gripper while inside site -> MUST FAIL
    data.qpos[0:3] = [0.5, 0.069, 1.005]
    data.qpos[3:7] = [0.7071, 0.7071, 0.0, 0.0]
    data.qpos[7:10] = [0.5, 0.0, 0.985]  # gripper pad underneath book supporting it
    data.qpos[10:14] = [1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    assert any(g == pad_id and n[2] > 0.1 for g, _, n, _, _ in _loaded_contacts(model, data, {book.id}))
    assert _geom_in_site(model, data, env, "black_book_1", "wooden_two_layer_shelf_1_top_region") is False
    check_upstream_paths(False)

    for goal in ([["open", "black_book_1"]], [["in", "black_book_1"]], []):
        env.parsed_problem["goal_state"] = goal
        sess._wrapper.check_success = lambda: True
        assert sess._check_task_success() is True
        sess._wrapper.check_success = lambda: False
        assert sess._check_task_success() is False
    env.parsed_problem["goal_state"] = [["on", "black_book_1", None]]
    env._eval_predicate = lambda _a: True
    assert sess._check_task_success() is True


@pytest.fixture
def parity_mujoco_arm():
    axes = ("1 0 0", "0 1 0", "0 0 1", "1 0 0", "0 1 0", "0 0 1", "1 0 0")
    bodies = "".join(
        f'<body pos="0.1 0.05 0.02"><joint axis="{axis}" range="-1 1"/><geom size="0.015" mass="1"/>' for axis in axes
    )
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><worldbody>{bodies}'
        f'<site pos="0.12 0.02 0.08"/>{"</body>" * len(axes)}</worldbody></mujoco>'
    )


@pytest.mark.parametrize("worker", [False, True], ids=["controller", "worker"])
@pytest.mark.parametrize("k_null", [0.0, 2.5])
def test_nullspace_ik_returns_best_original_iterate_bit_for_bit(parity_mujoco_arm, worker, k_null) -> None:
    from scipy.spatial.transform import Rotation

    from eta_runtime.control_v1._mujoco_ik import _solve_nullspace_ik
    from eta_runtime.control_v1.control_math import orientation_error_world
    from eta_runtime.control_v1.controllers import solve_nullspace_ik

    model = parity_mujoco_arm
    data = mujoco.MjData(model)
    q_init = np.linspace(-0.83, 0.9, 7)
    q_null = np.linspace(0.65, -0.15, 7)
    weights = np.array([0.1, 0.8, 1.2, 0.0, 0.5, 1.0, 2.0])
    target_pos = np.array([0.39, 0.25, -0.23])
    target_R = Rotation.from_rotvec([2.0, -1.3, 0.1]).as_matrix()
    j_low = model.jnt_range[:, 0] + 0.05
    j_high = model.jnt_range[:, 1] - 0.05
    jacp, jacr = np.zeros((2, 3, model.nv))
    q = q_init.copy()
    iters = 45
    candidates = []
    for step in range(iters + 1):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        R = data.site_xmat[0].reshape(3, 3)
        ep = target_pos - data.site_xpos[0]
        er = Rotation.from_matrix(target_R @ R.T).as_rotvec() if worker else orientation_error_world(R, target_R)
        candidates.append((max(np.linalg.norm(ep) / 5e-4, np.linalg.norm(er) / 3e-3), q))
        if step == iters:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, 0)
        J = np.vstack([jacp, jacr])
        pinv = J.T @ np.linalg.inv(J @ J.T + 2e-3 * np.eye(6))
        dq = pinv @ np.concatenate([ep, 0.7 * er])
        if k_null > 0:
            dq += (np.eye(7) - pinv @ J) @ (k_null * weights * (q_null - q))
        q = np.clip(q + 0.5 * dq, j_low, j_high)

    best, q = min(candidates, key=lambda item: item[0])
    assert best < candidates[-1][0]
    if worker:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        R_final = data.site_xmat[0].reshape(3, 3)
        ep_final = target_pos - data.site_xpos[0]
        er_final = Rotation.from_matrix(target_R @ R_final.T).as_rotvec()
        session = SimpleNamespace(_ik_model=model, _ik_ee_site_id=0, _ensure_ik_model=lambda: None)
        actual = _solve_nullspace_ik(
            session,
            target_pos=target_pos.tolist(),
            target_R=target_R.tolist(),
            q_init=q_init.tolist(),
            q_null=q_null.tolist(),
            null_weights=weights.tolist(),
            k_null=k_null,
            iters=iters,
        )
        assert session._last_ik_status == {
            "converged": False,
            "pos_err_m": round(float(np.linalg.norm(ep_final)), 6),
            "ori_err_rad": round(float(np.linalg.norm(er_final)), 6),
        }
    else:
        actual = solve_nullspace_ik(
            model,
            0,
            target_pos,
            target_R,
            q_init,
            q_null=q_null,
            null_weights=weights,
            k_null=k_null,
            iters=iters,
        )
    np.testing.assert_array_equal(actual, q)


def test_ik_pd_keeps_initial_q_when_every_step_diverges(parity_mujoco_arm, monkeypatch):
    from eta_runtime.control_v1 import control_math
    from eta_runtime.control_v1.controllers import ActiveController, ControllerParams

    data = mujoco.MjData(parity_mujoco_arm)
    mujoco.mj_forward(parity_mujoco_arm, data)
    pos, R = data.site_xpos[0], data.site_xmat[0].reshape(3, 3)
    env = SimpleNamespace(
        model=parity_mujoco_arm,
        data=data,
        ee_site_id=0,
        ee_pose=lambda: (pos, R, None),
        joint_qpos_idx=np.arange(7),
        joint_qvel_idx=np.arange(7),
        gravity_coriolis=lambda: np.zeros(7),
        torque_limits_nm=np.full(7, 100.0),
    )
    monkeypatch.setattr(control_math, "nullspace_ik_step", lambda *a, **kw: np.full(7, 0.8))
    ctrl = ActiveController(ControllerParams(mode="ik_pd"), q_default=data.qpos)
    tau = ctrl.compute_torque(env, {"pos": pos + [0.001, 0, 0]})
    np.testing.assert_array_equal(tau, np.zeros(7))
    assert ctrl._last_ik_status == {"converged": False, "pos_err_m": 0.001, "ori_err_rad": 0.0}


def test_simulator_worker_imports_outside_package(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from eta_runtime.control_v1 import _subprocess_env as env

    assert env.ManipulationSceneConfig("robosuite:Lift", "Lift", 0).public_spec()["task_name"] == "Lift"
    assert env.ProxyMjData(np.zeros(7), np.zeros(7)).qpos.shape == (7,)
    # Workers run as scripts in an interpreter that may lack the parent package.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """import sys
sys.path.insert(0, sys.argv[1])
import _libero_worker, _robocasa_worker, _robotwin_worker, _torque_worker
""",
            str(Path(env.__file__).parent),
        ],
        cwd=tmp_path,
        check=True,
    )


def test_sim_osc_uses_joint_torque_limits_without_cartesian_force_cap():
    from eta_runtime.control_v1.controllers import ActiveController, ControllerParams, build_public_control_spec

    spec = build_public_control_spec(supports_direct_torque=True, has_ft_sensor=True, control_dt_s=0.01)
    limits = spec["osc_builtin_limits"]
    assert "f_pos_max_n" not in limits and not any(key.endswith("_clip_n") for key in limits)
    env = SimpleNamespace(
        data=SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7)),
        joint_qpos_idx=np.arange(7),
        joint_qvel_idx=np.arange(7),
        ee_pose=lambda: (np.zeros(3), np.eye(3), None),
        ee_jacobian=lambda: np.eye(6, 7),
        mass_matrix=lambda: 10 * np.eye(7),
        gravity_coriolis=lambda: np.zeros(7),
        torque_limits_nm=np.full(7, 70.0),
    )
    controller = ActiveController(ControllerParams(mode="osc"), q_default=np.zeros(7))
    tau = controller.compute_torque(env, {"pos": [0.5, 0, 0]})
    assert tau[0] == pytest.approx(0.98 * 70.0)


def test_wipe_deadband_matches_success_criteria():
    from eta_runtime.control_v1._backend_observations import _BackendObservations
    from eta_runtime.control_v1.success_criteria import build_success_criteria
    from eta_runtime.control_v1.wipe_env import build_scene_config

    env = SimpleNamespace(scene=build_scene_config("case_b"))
    description = _BackendObservations._task_description(SimpleNamespace(env=env))
    criteria = build_success_criteria(env, full_scene_dict={"task_family": "wipe"})
    note = criteria["safety_vetoes"]["collision_note"]
    assert ">0.5 mm" in note and note in description


def test_stove_front_note_requires_positive_on_goal():
    from eta_runtime.control_v1.libero_env import build_audited_libero_instruction

    def instruction(goal):
        return build_audited_libero_instruction(
            suite_name="libero_goal_object", task_id=5, raw_language="move the plate to the stove front",
            bddl_text=f"(:goal (And {goal}))",
        )

    on = "(On plate_1 main_table_stove_front_region)"
    assert "8 x 8 cm" in instruction(on)
    assert "8 x 8 cm" not in instruction(f"(Not {on})")
    assert "8 x 8 cm" not in instruction("(In plate_1 main_table_stove_front_region)")


def test_vlabench_origin_criteria():
    from eta_runtime.control_v1.success_criteria import build_success_criteria

    for task in ("select_chemistry_tube", "select_book", "select_drink", "insert_flower", "add_condiment"):
        criteria = build_success_criteria(None, full_scene_dict={"task_family": "vlabench_manipulation", "task_name": task})
        rule = criteria["task_predicate"]["rule"]
        assert criteria["exact_criteria_available"] and "body origin" in rule
        if task == "add_condiment":
            assert "top_site strictly below bottom_site" in rule
