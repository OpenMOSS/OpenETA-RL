"""Stationary-base spawn reachability and damped-least-squares IK."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from itertools import product
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ._robocasa_fixtures import (
        ADJUST_WATER_TEMP_HOT_REAR_OFFSET_M, KETTLE_ROBOT_COLLISION_TOL_M, KETTLE_TARGET_TASKS,
        _check_adjust_water_temp_hot_rear_clear, _check_close_blender_lid_graspable,
        _check_pickplace_drawer_to_counter_clear, _check_pickplace_stand_mixer_obj_gate,
        _aabb_top_center, _collect_body_subtree_ids, _collect_fixture_target_positions, _collision_geoms,
        _fixture_hinge_probe, _fixture_names, _geom_bounds, _geom_names, _geoms_penetrate, _has_blender_overhead_clearance,
        _is_stove_knob_gate_task, _kettle_ik_collision_free, _problematic_blender_lid_styles,
        _read_handle_pos, _resolve_door_arc_refs, _resolve_joint_id,
        _resolve_sink_rear_refs, _resolve_stove_knob_anchor_and_axis, _scene_ik_collision_free,
        _has_overhead_clearance, _hinge_scene_geoms, _should_gate_fixture_spawn,
    )
else:
    from _robocasa_fixtures import (
        ADJUST_WATER_TEMP_HOT_REAR_OFFSET_M, KETTLE_ROBOT_COLLISION_TOL_M, KETTLE_TARGET_TASKS,
        _check_adjust_water_temp_hot_rear_clear, _check_close_blender_lid_graspable,
        _check_pickplace_drawer_to_counter_clear, _check_pickplace_stand_mixer_obj_gate,
        _aabb_top_center, _collect_body_subtree_ids, _collect_fixture_target_positions, _collision_geoms,
        _fixture_hinge_probe, _fixture_names, _geom_bounds, _geom_names, _geoms_penetrate, _has_blender_overhead_clearance,
        _is_stove_knob_gate_task, _kettle_ik_collision_free, _problematic_blender_lid_styles,
        _read_handle_pos, _resolve_door_arc_refs, _resolve_joint_id,
        _resolve_sink_rear_refs, _resolve_stove_knob_anchor_and_axis, _scene_ik_collision_free,
        _has_overhead_clearance, _hinge_scene_geoms, _should_gate_fixture_spawn,
    )

__all__ = (
    "PICKPLACE_SHOULDER_MAX_DIST_M", "PICKPLACE_IK_PREGRASP_OFFSET_Z_M", "PICKPLACE_IK_POS_TOL_M",
    "PICKPLACE_SPAWN_RESAMPLE_PRIME", "PICKPLACE_SPAWN_MAX_RESAMPLES",
    "OPEN_MICROWAVE_SPAWN_MAX_RESAMPLES", "OPEN_MICROWAVE_ARC_STEPS",
    "OPEN_MICROWAVE_ARC_MAX_FRAC", "OPEN_MICROWAVE_DOOR_COLLISION_TOL_M",
    "_load_curated_robocasa_tasks",
    "ROBOCASA_STATIONARY_SPAWN_GATE_TASKS",
    "_should_gate_pickplace_spawn",
    "_solve_dls_ik",
    "_collect_task_object_positions",
)

PICKPLACE_SHOULDER_MAX_DIST_M = 0.78
PICKPLACE_IK_PREGRASP_OFFSET_Z_M = 0.04
PICKPLACE_IK_POS_TOL_M = 0.01
PICKPLACE_SPAWN_RESAMPLE_PRIME = 10007
PICKPLACE_SPAWN_MAX_RESAMPLES = 64
OPEN_MICROWAVE_SPAWN_MAX_RESAMPLES = 16
OPEN_MICROWAVE_ARC_STEPS = 8
OPEN_MICROWAVE_ARC_MAX_FRAC = 0.92
OPEN_MICROWAVE_DOOR_COLLISION_TOL_M = -0.002
_SINK_HANDLE_GATE_TASKS = ("turnonsinkfaucet", "turnoffsinkfaucet", "adjustwatertemperature")


def _load_curated_robocasa_tasks() -> tuple[str, ...]:
    """Read the task roster by AST so standalone workers can use the sibling source."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().with_name("robocasa_env.py")
    for node in ast.parse(src.read_text(encoding="utf-8")).body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        )
        if isinstance(target, ast.Name) and target.id == "ROBOCASA_CURATED_TASKS" and node.value is not None:
            return tuple(str(t) for t in ast.literal_eval(node.value))
    raise RuntimeError(f"ROBOCASA_CURATED_TASKS not found in {src}")


ROBOCASA_STATIONARY_SPAWN_GATE_TASKS: tuple[str, ...] = tuple(t.lower() for t in _load_curated_robocasa_tasks())


def _should_gate_pickplace_spawn(task_name: str) -> bool:
    low = str(task_name).strip().lower()
    return (
        low in ROBOCASA_STATIONARY_SPAWN_GATE_TASKS or low == "fryingpanadjustment"
        or "pickplace" in low or _should_gate_fixture_spawn(low)
    )


def _solve_dls_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    ee_site_id: int,
    joint_ids: np.ndarray,
    joint_qpos_idx: np.ndarray,
    joint_qvel_idx: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    q_init: np.ndarray,
    iters: int = 60,
    damping: float = 0.05,
) -> tuple[float, np.ndarray]:
    """Run bounded 6-DoF damped-least-squares IK in ``MjData`` copy; return ``(pos_err, q_sol)``."""
    d_tmp = mujoco.MjData(model)
    d_tmp.qpos[:] = data.qpos[:]
    q = np.asarray(q_init, dtype=np.float64).copy()
    j_low = model.jnt_range[joint_ids, 0] + 0.02
    j_high = model.jnt_range[joint_ids, 1] - 0.02
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    for _ in range(int(iters)):
        d_tmp.qpos[joint_qpos_idx] = q
        mujoco.mj_kinematics(model, d_tmp)
        mujoco.mj_comPos(model, d_tmp)
        p = d_tmp.site_xpos[ee_site_id]
        R = d_tmp.site_xmat[ee_site_id].reshape(3, 3)
        ep = target_pos - p
        eo = Rotation.from_matrix(target_R @ R.T).as_rotvec()
        if float(np.linalg.norm(ep)) < 0.001 and float(np.linalg.norm(eo)) < 0.02:
            break
        err = np.concatenate([ep, eo])
        mujoco.mj_jacSite(model, d_tmp, jacp, jacr, ee_site_id)
        J = np.vstack([jacp[:, joint_qvel_idx], jacr[:, joint_qvel_idx]])
        dq = J.T @ np.linalg.solve(J @ J.T + (damping * damping) * eye6, err)
        q = np.clip(q + 0.5 * dq, j_low, j_high)
    d_tmp.qpos[joint_qpos_idx] = q
    mujoco.mj_kinematics(model, d_tmp)
    pos_err = float(np.linalg.norm(target_pos - d_tmp.site_xpos[ee_site_id]))
    ori_err = float(
        np.linalg.norm(
            Rotation.from_matrix(target_R @ d_tmp.site_xmat[ee_site_id].reshape(3, 3).T).as_rotvec()
        )
    )
    if ori_err > 0.25:
        return max(pos_err, 1.0), q
    return pos_err, q


def _collect_task_object_positions(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, ep_meta: dict[str, Any],
    *, task_name: str = "",
) -> list[np.ndarray]:
    """Collect world XYZ positions for ALL non-distractor task objects & containers."""
    skip_tokens = ("distractor", "sink", "stove", "cabinet", "microwave", "counter", "fixture")
    is_fixture_only = _should_gate_fixture_spawn(task_name) or (
        str(task_name).strip().lower() in {"turnonmicrowave", "turnoffmicrowave"}
    )
    ordered_keys: list[str] = []
    seen_keys: set[str] = set()

    def _add_key(raw_key: str) -> None:
        k = str(raw_key or "").strip()
        kl = k.lower()
        if not k or kl in seen_keys:
            return
        if kl.startswith("distr_") or kl == "distr" or any(tok in kl for tok in skip_tokens):
            return
        if is_fixture_only and kl == "door_obj":
            return
        seen_keys.add(kl)
        ordered_keys.append(k)

    placements = getattr(env, "object_placements", None)
    if isinstance(placements, dict):
        for k in placements:
            _add_key(str(k))
    for cfg in ep_meta.get("object_cfgs") or ():
        if isinstance(cfg, dict) and cfg.get("name"):
            _add_key(str(cfg["name"]))

    def body_position(key: str) -> np.ndarray | None:
        for name in (f"{key}_main", key):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                return np.asarray(data.xpos[bid], dtype=np.float64).copy()
        return None

    positions: list[np.ndarray] = []
    for key in ordered_keys:
        pos = body_position(key)
        if pos is None and isinstance(placements, dict) and key in placements:
            val = placements[key]
            if isinstance(val, (tuple, list)) and len(val) >= 1 and len(val[0]) == 3:
                pos = np.asarray(val[0], dtype=np.float64).copy()
        if pos is not None:
            positions.append(pos)
    if not ordered_keys and (pos := body_position("obj")) is not None:
        positions.append(pos)
    return positions


def _sweep_door_arc(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, *,
    solve: Callable[..., tuple[float, np.ndarray]], joint_qpos_idx: np.ndarray, q_init: np.ndarray,
    closing: bool = False,
) -> tuple[bool, float]:
    """Sweep a vertical-hinge microwave door, checking seeded IK and door clearance."""
    if (refs := _resolve_door_arc_refs(env, model, toaster_oven=False)) is None:
        return False, float("inf")
    hinge_jid, handle_kind, handle_id, door_root_bid, door_gids, robot_gids = refs
    j_qadr = int(model.jnt_qposadr[hinge_jid])
    d_probe, q_closed, q_span = _fixture_hinge_probe(model, data, hinge_jid)
    tolerance = OPEN_MICROWAVE_DOOR_COLLISION_TOL_M
    external_scene_gids: list[int] = []
    if not closing:
        fx = getattr(env, "fxtr", None) or getattr(env, "microwave", None)
        external_scene_gids, _ = _hinge_scene_geoms(
            model, d_probe, fx, _collect_body_subtree_ids(model, door_root_bid),
            door_gids, tolerance, spare_static_only=True,
        )
    v_open = np.cross(np.sign(q_span) * d_probe.xaxis[hinge_jid], _read_handle_pos(d_probe, handle_kind, handle_id) - d_probe.xanchor[hinge_jid])
    v_open[2] = 0.0
    if (v_norm := float(np.linalg.norm(v_open))) < 1e-6 or not np.all(np.isfinite(v_open)):
        return False, float("inf")
    v_open_unit = v_open / v_norm
    R_door0 = np.asarray(d_probe.xmat[door_root_bid], dtype=np.float64).reshape(3, 3)
    n_local = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    n_w0 = R_door0 @ n_local
    n_w0[2] = 0.0
    alignment = float(np.dot(n_w0, v_open_unit)) / n_w0_norm if (n_w0_norm := float(np.linalg.norm(n_w0))) > 1e-6 else 0.0
    n_local = np.sign(alignment) * n_local if abs(alignment) > 0.8 else R_door0.T @ v_open_unit
    x_ee = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    start, stop = ((data.qpos[j_qadr] - q_closed) / q_span, 0.0) if closing else (0.0, OPEN_MICROWAVE_ARC_MAX_FRAC)
    q_prev, worst_err = np.asarray(q_init, dtype=np.float64).copy(), 0.0
    for frac in np.linspace(start, stop, OPEN_MICROWAVE_ARC_STEPS):
        d_probe.qpos[:] = data.qpos[:]
        d_probe.qpos[j_qadr] = q_closed + q_span * frac
        mujoco.mj_kinematics(model, d_probe)
        n_out = np.asarray(d_probe.xmat[door_root_bid], dtype=np.float64).reshape(3, 3) @ n_local
        n_out[2] = 0.0
        if (n_norm := float(np.linalg.norm(n_out))) < 1e-6 or not np.all(np.isfinite(n_out)):
            return False, float("inf")
        z_ee = -(n_out / n_norm)
        target_R = np.column_stack([x_ee, np.cross(z_ee, x_ee), z_ee])
        err, q_sol = solve(d_probe, target_pos=_read_handle_pos(d_probe, handle_kind, handle_id), target_R=target_R, q_init=q_prev)
        worst_err = max(worst_err, err)
        if err >= PICKPLACE_IK_POS_TOL_M:
            return False, worst_err
        q_prev = q_sol
        d_probe.qpos[joint_qpos_idx] = q_sol
        mujoco.mj_kinematics(model, d_probe)
        mujoco.mj_comPos(model, d_probe)
        if _geoms_penetrate(model, d_probe, door_gids, robot_gids, tolerance) or _geoms_penetrate(
            model, d_probe, door_gids + robot_gids, external_scene_gids, tolerance,
        ):
            return False, worst_err
    return True, worst_err


_sweep_open_microwave_arc = _sweep_door_arc


def _check_turnonblender_button_accessible(
    env: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    p_btn: np.ndarray,
    sh_pos: np.ndarray,
    solve: Callable[..., tuple[float, np.ndarray]],
    joint_qpos_idx: np.ndarray,
    q_init: np.ndarray,
    R_cur: np.ndarray,
) -> tuple[bool, float]:
    """Verify collision-free swept approach and actual gripper-to-button MuJoCo contact."""
    bl = getattr(env, "blender", None) or getattr(env, "fxtr", None)
    fx_name, pfx = _fixture_names(bl)
    btn_name = f"{fx_name}_power_button_main" if fx_name else ""
    btn_gids = [
        g for g in _collision_geoms(model)
        if btn_name and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == btn_name
    ]
    if not btn_gids:
        return False, float("inf")

    d_reset = mujoco.MjData(model)
    d_reset.qpos[:] = data.qpos[:]
    mujoco.mj_kinematics(model, d_reset)
    mujoco.mj_comPos(model, d_reset)

    bl_bid = -1
    for bname in (f"{fx_name}_main" if fx_name else "", f"{pfx}main" if pfx else ""):
        if bname:
            bl_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))
            if bl_bid >= 0:
                break
    u_rad = sh_pos - p_btn
    u_rad[2] = 0.0
    u_out = -d_reset.xmat[bl_bid].reshape(3, 3)[:, 1].copy() if bl_bid >= 0 else u_rad.copy()
    u_out[2] = 0.0
    if float(np.linalg.norm(u_out)) < 1e-6 or float(np.dot(u_rad, u_out)) <= 0.1 * float(np.linalg.norm(u_rad)):
        u_out = u_rad.copy()
    u_norm = float(np.linalg.norm(u_out))
    if u_norm < 1e-6:
        return False, float("inf")
    u_out /= u_norm

    btn_set = set(btn_gids)
    # Resolve exact right-gripper contact geoms when available; never fall back to arm/base links.
    explicit_grip_names: set[str] = set()
    robots = getattr(env, "robots", None)
    if robots:
        grippers = getattr(robots[0], "gripper", None)
        right_grip = grippers.get("right") if isinstance(grippers, Mapping) else None
        for gname in getattr(right_grip, "contact_geoms", None) or ():
            if isinstance(gname, str) and gname:
                explicit_grip_names.add(gname)

    robot_all: list[int] = []
    grip_gids: list[int] = []
    scene_gids: list[int] = []
    for g in _collision_geoms(model):
        raw_gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        gl, bll = _geom_names(model, g, int(model.geom_bodyid[g]))
        if any(tok in gl or tok in bll for tok in ("mobilebase0", "robot0", "gripper0")):
            robot_all.append(g)
            if explicit_grip_names:
                if raw_gname in explicit_grip_names:
                    grip_gids.append(g)
            elif "gripper0" in gl or "gripper0" in bll:
                if "left" not in gl and "left" not in bll:
                    grip_gids.append(g)
        elif g not in btn_set:
            scene_gids.append(g)
    if not grip_gids:
        return False, float("inf")
    grip_set = set(grip_gids)
    robot_set = set(robot_all)

    # Probe both reset jaw width and closed jaw width (each kept fixed through its swept approach).
    finger_qidx = [
        int(model.jnt_qposadr[j])
        for j in range(model.njnt)
        if "finger_joint" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "")
    ]
    jaw_bases: list[mujoco.MjData] = [d_reset]
    if finger_qidx and any(abs(float(d_reset.qpos[fi])) > 1e-6 for fi in finger_qidx):
        d_closed = mujoco.MjData(model)
        d_closed.qpos[:] = data.qpos[:]
        for fi in finger_qidx:
            d_closed.qpos[fi] = 0.0
        mujoco.mj_kinematics(model, d_closed)
        mujoco.mj_comPos(model, d_closed)
        jaw_bases.append(d_closed)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_h = np.cross(up, -u_out)
    x_h_norm = float(np.linalg.norm(x_h))
    cands: list[tuple[np.ndarray, tuple[np.ndarray, ...]]] = [
        (R_cur, (p_btn + 0.04 * u_out + np.array([0.0, 0.0, 0.01]), p_btn + 0.04 * u_out)),
    ]
    if x_h_norm > 1e-6:
        x_h /= x_h_norm
        for deg in (55.0, 35.0, 70.0, 20.0):
            th = math.radians(deg)
            z_ee = math.cos(th) * (-u_out) + math.sin(th) * (-up)
            z_ee /= max(float(np.linalg.norm(z_ee)), 1e-9)
            y_ee = np.cross(z_ee, x_h)
            y_ee /= max(float(np.linalg.norm(y_ee)), 1e-9)
            pre = (p_btn + 0.04 * u_out + np.array([0.0, 0.0, 0.01]),)
            cands.append((np.column_stack([x_h, y_ee, z_ee]), pre))
            cands.append((np.column_stack([y_ee, -x_h, z_ee]), pre))

    d_chk = mujoco.MjData(model)
    tol = -0.002

    def _eval_pose(d_base: mujoco.MjData, q_sol: np.ndarray) -> tuple[bool, bool, bool]:
        """Return ``(non_button_clear, any_button_contact, gripper_button_contact)``."""
        d_chk.qpos[:] = d_base.qpos[:]
        d_chk.qpos[joint_qpos_idx] = q_sol
        mujoco.mj_kinematics(model, d_chk)
        mujoco.mj_comPos(model, d_chk)
        if scene_gids and _geoms_penetrate(model, d_chk, robot_all, scene_gids, tol):
            return False, False, False
        mujoco.mj_collision(model, d_chk)
        any_btn = False
        grip_btn = False
        for i in range(int(d_chk.ncon)):
            con = d_chk.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if con.dist < tol and g1 in robot_set and g2 in robot_set:
                return False, False, False
            if (g1 in robot_set and g2 in btn_set) or (g2 in robot_set and g1 in btn_set):
                any_btn = True
            if con.dist <= 0.0 and ((g1 in grip_set and g2 in btn_set) or (g2 in grip_set and g1 in btn_set)):
                grip_btn = True
        return True, any_btn, grip_btn

    best_err = float("inf")
    for d_base in jaw_bases:
        for target_R, pre_pts in cands:
            q_pre = None
            for p_pre in pre_pts:
                err_pre, q_cand = solve(d_base, target_pos=p_pre, target_R=target_R, q_init=q_init)
                best_err = min(best_err, err_pre)
                if err_pre < PICKPLACE_IK_POS_TOL_M:
                    clear, any_btn, _ = _eval_pose(d_base, q_cand)
                    if clear and not any_btn:
                        q_pre = q_cand
                        break
            if q_pre is None:
                continue
            for off in (0.024, 0.015, 0.008, 0.003, 0.0, -0.002):
                p_t = p_btn + off * u_out
                err_t, q_t = solve(d_base, target_pos=p_t, target_R=target_R, q_init=q_pre)
                best_err = min(best_err, err_t)
                if err_t >= PICKPLACE_IK_POS_TOL_M:
                    continue
                # Sweep joint path from q_pre -> q_t; stop on first collision-free gripper-button contact.
                for frac in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
                    q_step = q_pre + frac * (q_t - q_pre)
                    clear, _any_btn, grip_btn = _eval_pose(d_base, q_step)
                    if not clear:
                        break
                    if grip_btn:
                        return True, err_t
    return False, best_err


def _evaluate_pickplace_spawn(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, ep_meta: dict[str, Any],
    solve_ik: Callable[..., tuple[float, np.ndarray]],
) -> tuple[bool, float, float]:
    """Verify shoulder reach <= 0.78 m and 6-DoF DLS IK < 1.0 cm across task objects & fixtures."""
    sh_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link2"))
    if sh_bid < 0:
        sh_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link0"))
    if sh_bid < 0:
        return False, float("inf"), float("inf")
    sh_pos = np.asarray(data.xpos[sh_bid], dtype=np.float64)

    task_hint = str(getattr(env, "task_name", "") or ep_meta.get("task_name") or type(env).__name__)
    task_low = task_hint.strip().lower()
    is_coffee_start = task_low == "startcoffeemachine"
    if task_low in ("openblenderlid", "closeblenderlid"):
        raw_style = getattr(env, "style_id", None)
        if raw_style is None:
            raw_style = ep_meta.get("style_id", -1)
        try:
            style_id = int(raw_style)
        except Exception:
            style_id = -1
        if style_id in _problematic_blender_lid_styles():
            return False, float("inf"), float("inf")
        if not _has_blender_overhead_clearance(env, model, data, task_hint):
            return False, float("inf"), float("inf")
        if task_low == "closeblenderlid" and not _check_close_blender_lid_graspable(
            env, model, data, style_id
        ):
            return False, float("inf"), float("inf")
    elif task_low in ("pickplacecountertoblender", "addicecubes") and not _has_blender_overhead_clearance(
        env, model, data, task_hint
    ):
        return False, float("inf"), float("inf")
    if task_low == "pickplacecountertostandmixer" and not _check_pickplace_stand_mixer_obj_gate(model, data):
        return False, float("inf"), float("inf")
    if task_low == "turnontoasteroven":
        fx = getattr(env, "fxtr", None) or getattr(env, "toaster_oven", None)
        joint_names = getattr(fx, "_joint_names", None) if fx is not None else None
        time_jn = joint_names.get("time") if isinstance(joint_names, dict) else None
        jid = _resolve_joint_id(model, time_jn)
        if jid < 0 or float(model.jnt_range[jid, 0]) < -1e-6:
            return False, float("inf"), float("inf")
        if hasattr(fx, "update_state"):
            try:
                fx.update_state(env)
            except Exception:
                return False, float("inf"), float("inf")
        if hasattr(env, "_check_success"):
            try:
                if bool(env._check_success()):
                    return False, float("inf"), float("inf")
            except Exception:
                return False, float("inf"), float("inf")
    if task_low == "pickplacedrawertocounter" and not _check_pickplace_drawer_to_counter_clear(env, model, data):
        return False, float("inf"), float("inf")
    is_awt_hot = (
        task_low == "adjustwatertemperature"
        and str(getattr(env, "target_temp_state", "") or "").lower() == "hot"
    )
    if is_awt_hot and not _check_adjust_water_temp_hot_rear_clear(env, model, data):
        return False, float("inf"), float("inf")
    is_stove_knob = _is_stove_knob_gate_task(task_hint)
    anchors: list[tuple[np.ndarray, bool, mujoco.MjData | None]] = []
    knob_targets: list[tuple[np.ndarray, np.ndarray, set[int]]] = []
    handle_bodies: set[int] = set()
    if is_stove_knob:
        mujoco.mj_kinematics(model, data)
        knob_info = _resolve_stove_knob_anchor_and_axis(env, model, data)
        if knob_info is None:
            return False, float("inf"), float("inf")
        knob_targets.append(knob_info)
    elif task_low == "fryingpanadjustment":
        mujoco.mj_kinematics(model, data)
        if (pan_id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_main")) < 0:
            return False, float("inf"), float("inf")
        anchors.append((data.xpos[pan_id], False, None))
        stove = getattr(env, "stove", None)
        burner_sites = getattr(stove, "burner_sites", None)
        if not isinstance(burner_sites, Mapping):
            return False, float("inf"), float("inf")
        start_loc = getattr(env, "start_loc", None)
        if not start_loc or start_loc not in burner_sites or burner_sites.get(start_loc) is None:
            return False, float("inf"), float("inf")
        for key, site in burner_sites.items():
            if site is None or key == start_loc:
                continue
            sname = site.get("name") if hasattr(site, "get") else str(site)
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname) if sname else -1
            knob_info = _resolve_stove_knob_anchor_and_axis(env, model, data, knob_key=key)
            if site_id >= 0 and knob_info is not None:
                knob_targets.append(knob_info)
        if not knob_targets:
            return False, float("inf"), float("inf")
    elif task_low in _SINK_HANDLE_GATE_TASKS:
        sink = getattr(env, "sink", None)
        temp_jid = -1
        if task_low == "adjustwatertemperature":
            if (temp_jid := _resolve_joint_id(model, getattr(sink, "temp_joint", None))) < 0:
                temp_jid = _resolve_joint_id(model, f"{_fixture_names(sink)[1]}handle_temp_joint")
        flow_jid = _resolve_joint_id(model, getattr(sink, "handle_joint", None))
        jid = temp_jid if temp_jid >= 0 else flow_jid
        if jid < 0:
            return False, float("inf"), float("inf")
        flow_open = 0.45
        q_target = 0.0 if task_low == "turnoffsinkfaucet" else flow_open
        if temp_jid >= 0:
            lo, hi = model.jnt_range[temp_jid]
            q_target = lo + (0.65 if is_awt_hot else 0.35) * (hi - lo)
        adr = model.jnt_qposadr[jid]
        d_target = mujoco.MjData(model)
        d_target.qpos[:] = data.qpos
        d_target.qpos[adr] = q_target
        d_mid = mujoco.MjData(model)
        d_mid.qpos[:] = data.qpos
        d_mid.qpos[adr] = 0.5 * (data.qpos[adr] + q_target)
        moving_bodies = _collect_body_subtree_ids(model, int(model.jnt_bodyid[jid]))
        moving = [gid for gid in _collision_geoms(model) if model.geom_bodyid[gid] in moving_bodies]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        # Include the stationary sink geometry and spare contacts already present at reset.
        tolerance = -0.002
        scene, _ = _hinge_scene_geoms(model, data, None, moving_bodies, moving, tolerance)
        for probe in (data, d_target, d_mid):
            if probe is not data:
                mujoco.mj_kinematics(model, probe)
                mujoco.mj_comPos(model, probe)
                if _geoms_penetrate(model, probe, moving, scene, tolerance):
                    return False, float("inf"), float("inf")
            if (refs := _resolve_sink_rear_refs(env, model, probe)) is None:
                return False, float("inf"), float("inf")
            sink_bid, _, _, handle_gids, handle_pos = refs
            if temp_jid >= 0 and (bid := int(model.jnt_bodyid[temp_jid])) not in model.geom_bodyid[handle_gids]:
                bodies = _collect_body_subtree_ids(model, bid)
                handle_gids = [gid for gid in range(model.ngeom) if model.geom_bodyid[gid] in bodies]
                handle_pos = 0.5 * sum(_geom_bounds(model, probe, handle_gids)) if handle_gids else probe.xpos[bid]
            anchors.append((handle_pos, True, probe))
        handle_bodies = {int(model.geom_bodyid[gid]) for gid in handle_gids} - {0, sink_bid}
        if is_awt_hot:
            u_rear = data.xmat[sink_bid].reshape(3, 3)[:, 1]
            anchors.append((anchors[0][0] + ADJUST_WATER_TEMP_HOT_REAR_OFFSET_M * u_rear, True, None))
    elif task_low in ("opentoasterovendoor", "closetoasterovendoor"):
        refs = _resolve_door_arc_refs(env, model, toaster_oven=True)
        if refs is None:
            return False, float("inf"), float("inf")
        hinge_jid, handle_kind, handle_id, door_root_bid = refs[:4]
        handle_bodies = _collect_body_subtree_ids(model, door_root_bid)
        _, q_closed, q_span = _fixture_hinge_probe(model, data, hinge_jid)
        for frac in (0.0, 0.45, OPEN_MICROWAVE_ARC_MAX_FRAC):
            d_probe = mujoco.MjData(model)
            d_probe.qpos[:] = data.qpos[:]
            d_probe.qpos[model.jnt_qposadr[hinge_jid]] = q_closed + q_span * frac
            mujoco.mj_kinematics(model, d_probe)
            mujoco.mj_comPos(model, d_probe)
            anchors.append((_read_handle_pos(d_probe, handle_kind, handle_id), True, d_probe))
    else:
        fx_positions, missing_fx = _collect_fixture_target_positions(env, model, data, task_hint)
        if missing_fx:
            return False, float("inf"), float("inf")
        if is_coffee_start or _should_gate_fixture_spawn(task_hint):
            obj_positions: list[np.ndarray] = []
        else:
            obj_positions = _collect_task_object_positions(env, model, data, ep_meta, task_name=task_hint)
        anchors = [(p, False, None) for p in obj_positions] + [(p, True, None) for p in fx_positions]
    if is_coffee_start:
        anchors = [a for a in anchors if np.linalg.norm(a[0] - sh_pos) <= PICKPLACE_SHOULDER_MAX_DIST_M]
    if not anchors and not knob_targets:
        return False, float("inf"), float("inf")

    max_d_sh = 0.0
    for p_anchor, _, _ in anchors:
        d_sh = float(np.linalg.norm(p_anchor - sh_pos))
        max_d_sh = max(max_d_sh, d_sh)
        if d_sh > PICKPLACE_SHOULDER_MAX_DIST_M:
            return False, d_sh, float("inf")

    ee_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site"))
    robots = getattr(env, "robots", None)
    if ee_site_id < 0 or not robots:
        return False, float("inf"), float("inf")

    arm_joints = getattr(getattr(robots[0], "robot_model", None), "arm_joints", None)
    if arm_joints is None or len(arm_joints) == 0:
        return False, float("inf"), float("inf")
    joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joints], dtype=int)
    if np.any(joint_ids < 0):
        return False, float("inf"), float("inf")
    joint_qpos_idx = model.jnt_qposadr[joint_ids].astype(int)
    joint_qvel_idx = model.jnt_dofadr[joint_ids].astype(int)
    q_init = np.asarray(data.qpos[joint_qpos_idx], dtype=np.float64).copy()
    solve = partial(
        solve_ik, model, ee_site_id=ee_site_id, joint_ids=joint_ids,
        joint_qpos_idx=joint_qpos_idx, joint_qvel_idx=joint_qvel_idx,
    )
    if task_low in ("openmicrowave", "closemicrowave"):
        arc_ok, arc_err = _sweep_door_arc(
            env, model, data, solve=solve, joint_qpos_idx=joint_qpos_idx, q_init=q_init,
            closing=task_low.startswith("close"),
        )
        return arc_ok, max_d_sh, arc_err
    solve_here = partial(solve, data, q_init=q_init)
    R_cur = np.asarray(data.site_xmat[ee_site_id], dtype=np.float64).reshape(3, 3).copy()
    kettle_lid = task_low in ("openelectrickettlelid", "closeelectrickettlelid")
    mixer_head = task_low in ("closestandmixerhead", "openstandmixerhead")
    if kettle_lid or mixer_head:
        fx = getattr(env, "electric_kettle" if kettle_lid else "stand_mixer", None) or (
            getattr(env, "kettle", None) if kettle_lid else None
        ) or getattr(env, "fxtr", None)
        jid = _resolve_joint_id(model, (getattr(fx, "_joint_names", None) or {}).get("lid" if kettle_lid else "head"))
        if jid < 0:
            return False, max_d_sh, float("inf")
        tolerance = KETTLE_ROBOT_COLLISION_TOL_M if kettle_lid else -0.002
        probe, closed, span = _fixture_hinge_probe(model, data, jid)
        bodies = _collect_body_subtree_ids(model, int(model.jnt_bodyid[jid]))
        moving = [gid for gid in _collision_geoms(model) if model.geom_bodyid[gid] in bodies]
        if not moving:
            return False, max_d_sh, float("inf")
        scene, exclusions = _hinge_scene_geoms(model, probe, fx, bodies, moving, tolerance, static_only=kettle_lid)
        fracs = (
            ((0.35, 0.65, 0.95) if task_low == "openelectrickettlelid" else (0.95, 0.65, 0.35))
            if kettle_lid
            else ((1.0, 0.67, 0.33, 0.0) if task_low == "closestandmixerhead" else (0.0, 0.33, 0.67, 0.90, 1.0))
        )
        q_prev, worst_err = q_init, 0.0
        for frac in fracs:
            probe.qpos[model.jnt_qposadr[jid]] = closed + span * frac
            mujoco.mj_kinematics(model, probe)
            mujoco.mj_comPos(model, probe)
            if _geoms_penetrate(model, probe, moving, scene, tolerance):
                return False, max_d_sh, float("inf")
            if mixer_head:
                target = _aabb_top_center((moving, *_geom_bounds(model, probe, moving)))
                err, q_prev = solve(probe, target_pos=target, target_R=R_cur, q_init=q_prev)
                worst_err = max(err, worst_err)
                if err >= PICKPLACE_IK_POS_TOL_M or not _scene_ik_collision_free(
                    model, probe, joint_qpos_idx=joint_qpos_idx, q_sol=q_prev, tolerance=tolerance, **exclusions,
                ):
                    return False, max_d_sh, worst_err
        if mixer_head:
            return True, max_d_sh, worst_err

    if task_low in (
        "pickplacetoastertocounter",
        "pickplacemicrowavetocounter",
        "pickplacetoasteroventocounter",
    ):
        body_id = partial(mujoco.mj_name2id, model, mujoco.mjtObj.mjOBJ_BODY)
        if (obj_bid := body_id("obj_main")) < 0:
            return False, max_d_sh, float("inf")
        p_obj = data.xpos[obj_bid]
        waypoints: tuple[np.ndarray, ...] = (p_obj, p_obj + np.array([0.0, 0.0, 0.12]))
        if task_low in ("pickplacemicrowavetocounter", "pickplacetoasteroventocounter"):
            fx = (
                getattr(env, "microwave", None)
                if task_low == "pickplacemicrowavetocounter"
                else getattr(env, "toaster_oven", None)
            ) or getattr(env, "fxtr", None)
            _, prefix = _fixture_names(fx)
            if min(fx_bid := body_id(f"{prefix}main"), body_id("container_main")) < 0:
                return False, max_d_sh, float("inf")
            u_front_out = -data.xmat[fx_bid].reshape(3, 3)[:, 1]
            p_lift = p_obj + np.array([0.0, 0.0, 0.05])
            waypoints = (p_obj, p_lift, p_lift + 0.18 * u_front_out)
        excluded = _collect_body_subtree_ids(model, obj_bid)
        yaw = math.atan2(p_obj[1] - sh_pos[1], p_obj[0] - sh_pos[0])
        R_top = Rotation.from_euler("z", yaw).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        for target_R in (R_top, R_cur):
            q_prev = q_init
            for p in waypoints:
                err, q_prev = solve(data, target_pos=p, target_R=target_R, q_init=q_prev)
                if err >= PICKPLACE_IK_POS_TOL_M or not _scene_ik_collision_free(model, data, joint_qpos_idx=joint_qpos_idx, q_sol=q_prev, excluded_bodies=excluded):
                    break
            else:
                break
        else:
            return False, max_d_sh, err

    worst_err = 0.0
    best_button_err = float("inf")
    for p_anchor, is_fixture, probe in anchors:
        yaw = math.atan2(float(p_anchor[1] - sh_pos[1]), float(p_anchor[0] - sh_pos[0]))
        R_z = Rotation.from_euler("z", yaw).as_matrix()
        R_top_radial = R_z @ np.diag([1.0, -1.0, -1.0])
        R_fwd_radial = R_z @ np.array(
            [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
        )
        best_err = float("inf")
        reached = False
        pose_data = data if probe is None else probe
        p_pre = p_anchor + np.array(
            [0.0, 0.0, PICKPLACE_IK_PREGRASP_OFFSET_Z_M], dtype=np.float64
        )
        is_kettle_gate = task_low in KETTLE_TARGET_TASKS
        exact_target = is_kettle_gate or (is_fixture and task_low == "turnonblender") or task_low in (
            "turnontoasteroven", "opentoasterovendoor", "closetoasterovendoor", *_SINK_HANDLE_GATE_TASKS,
        )
        cand_pos = (p_anchor,) if exact_target else ((p_anchor, p_pre) if is_fixture else (p_pre, p_anchor))
        if is_fixture and task_low == "turnonblender":
            reached, best_err = _check_turnonblender_button_accessible(
                env, model, pose_data, p_btn=p_anchor, sh_pos=sh_pos,
                solve=solve, joint_qpos_idx=joint_qpos_idx, q_init=q_init, R_cur=R_cur,
            )
            if not reached:
                return False, max_d_sh, best_err
            worst_err = max(worst_err, best_err)
            continue
        for target_pos in ((p_anchor,) if is_coffee_start else cand_pos):
            for target_R in (R_cur, R_top_radial, R_fwd_radial):
                err, q_sol = solve(pose_data, target_pos=target_pos, target_R=target_R, q_init=q_init)
                best_err = min(best_err, err)
                if err < PICKPLACE_IK_POS_TOL_M:
                    if is_kettle_gate and not _kettle_ik_collision_free(
                        env, model, data, joint_qpos_idx=joint_qpos_idx, q_sol=q_sol,
                    ):
                        continue
                    if probe is not None and not _scene_ik_collision_free(
                        model, pose_data, joint_qpos_idx=joint_qpos_idx, q_sol=q_sol,
                        excluded_bodies=handle_bodies,
                    ):
                        continue
                    reached = True
                    break
            if reached:
                break
        if is_coffee_start:
            if reached:
                return True, float(np.linalg.norm(p_anchor - sh_pos)), best_err
            best_button_err = min(best_button_err, best_err)
            continue
        if not reached:
            return False, max_d_sh, best_err
        worst_err = max(worst_err, best_err)
    if is_coffee_start:
        return False, max_d_sh, best_button_err
    if knob_targets:
        best_knob_err = float("inf")
        nearest_knob_dist = float("inf")
        for p_anchor, w_axis_out, knob_bodies in knob_targets:
            d_sh = max(max_d_sh, float(np.linalg.norm(p_anchor - sh_pos)))
            nearest_knob_dist = min(nearest_knob_dist, d_sh)
            if d_sh > PICKPLACE_SHOULDER_MAX_DIST_M:
                continue
            yaw = math.atan2(p_anchor[1] - sh_pos[1], p_anchor[0] - sh_pos[0])
            R_top_radial = Rotation.from_euler("z", yaw).as_matrix() @ np.diag([1.0, -1.0, -1.0])
            best_err = float("inf")
            p_pre = p_anchor + PICKPLACE_IK_PREGRASP_OFFSET_Z_M * w_axis_out
            if abs(float(w_axis_out[2])) > 0.7:
                R_top_yaw90 = (
                    Rotation.from_euler("z", yaw + 0.5 * math.pi).as_matrix()
                    @ np.diag([1.0, -1.0, -1.0])
                )
                cand_Rs: tuple[np.ndarray, ...] = (R_top_radial, R_top_yaw90)
            else:
                z_col = -w_axis_out / max(float(np.linalg.norm(w_axis_out)), 1e-12)
                x_horiz = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), z_col)
                x_horiz /= max(float(np.linalg.norm(x_horiz)), 1e-12)
                y_horiz = np.cross(z_col, x_horiz)
                R_axial_0 = np.column_stack([x_horiz, y_horiz, z_col])
                R_axial_90 = np.column_stack([y_horiz, -x_horiz, z_col])
                cand_Rs = (R_axial_0, R_axial_90)
            for target_R in cand_Rs:
                err_pre, q_pre = solve_here(target_pos=p_pre, target_R=target_R)
                err_contact, q_sol = solve_here(target_pos=p_anchor, target_R=target_R)
                pair_err = max(err_pre, err_contact)
                best_err = min(best_err, pair_err)
                if (
                    pair_err < PICKPLACE_IK_POS_TOL_M
                    and _scene_ik_collision_free(
                        model, data, joint_qpos_idx=joint_qpos_idx, q_sol=q_pre, excluded_bodies=knob_bodies,
                    )
                    and _scene_ik_collision_free(
                        model, data, joint_qpos_idx=joint_qpos_idx, q_sol=q_sol, excluded_bodies=knob_bodies,
                    )
                ):
                    return True, d_sh, max(worst_err, best_err)
            best_knob_err = min(best_knob_err, best_err)
        return False, nearest_knob_dist, best_knob_err
    if task_low == "pickplacedrawertocounter":
        counter = getattr(env, "counter", None)
        prefix = getattr(counter, "naming_prefix", None) or f"{getattr(counter, 'name', '')}_"
        for gid in np.flatnonzero(model.geom_contype | model.geom_conaffinity):
            if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX or not model.geom(int(gid)).name.startswith(f"{prefix}top"):
                continue
            frame = data.geom_xmat[gid].reshape(3, 3)
            sx, sy, sz = model.geom_size[gid]
            for x, y in product((0.0, -0.65, 0.65), repeat=2):
                p = data.geom_xpos[gid] + frame @ [x * sx, y * sy, sz + 0.03]
                top = p[2] - 0.03
                d_sh = float(np.linalg.norm(p - sh_pos))
                if d_sh > PICKPLACE_SHOULDER_MAX_DIST_M or not _has_overhead_clearance(
                    model, data, xy_lo=p[:2], xy_hi=p[:2], ref_top=top, xy_margin=0.03,
                    min_clearance_m=0.35, min_lo_z=-np.inf, min_hi_z=top + 1e-6, exclude_gids={int(gid)},
                ):
                    continue
                err, _ = solve_here(target_pos=p, target_R=frame @ np.diag([1., -1., -1.]))
                if err < PICKPLACE_IK_POS_TOL_M:
                    return True, max(max_d_sh, d_sh), max(worst_err, err)
        return False, max_d_sh, float("inf")
    return True, max_d_sh, worst_err
