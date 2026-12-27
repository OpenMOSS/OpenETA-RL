"""Isolated LIBERO / LIBERO-Pro2 MuJoCo worker subprocess for control_v1.

Runs inside a LIBERO-compatible Python interpreter (robosuite 1.4.x + mujoco 3.2.x)
so the parent RL / MCP process can stay on robosuite 1.5.2 + mujoco 3.3.2 while
executing all 130 official LIBERO tasks and LIBERO-Pro/Pro2 OOD suites behind the
exact same 100 Hz direct-torque + calibrated RGB-D + zero-leak robot-only interface.

Protocol: length-prefixed (uint32 big-endian) pickle frames on stdin/stdout.
All stdout noise from robosuite/gym/libero imports is redirected to stderr before
entering the RPC loop so the binary channel on fd 1 stays 100% clean.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    if __package__:
        from ._owner_pid_watchdog import install_owner_pid_watchdog
    else:
        from _owner_pid_watchdog import install_owner_pid_watchdog

    install_owner_pid_watchdog()

    # Reserve binary stdout for the worker protocol before importing dependencies.
    _PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

if __package__:
    from .control_math import MUJOCO_CONTROL_SUBSTEPS, MUJOCO_FT_EMA_ALPHA
    from ._mujoco_support import arm_site_jacobian, panda_site_fk
    from ._mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _ensure_renderer, _render_rgbd, _validate_render_resolution, _wrist_camera_calibration,
    )
    from ._torque_worker import run_torque_worker
else:
    from control_math import MUJOCO_CONTROL_SUBSTEPS, MUJOCO_FT_EMA_ALPHA
    from _mujoco_support import arm_site_jacobian, panda_site_fk
    from _mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _ensure_renderer, _render_rgbd, _validate_render_resolution, _wrist_camera_calibration,
    )
    from _torque_worker import run_torque_worker

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_SUBSTEPS = MUJOCO_CONTROL_SUBSTEPS
PANDA_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.08


def _set_site_axis_bounds(
    model: mujoco.MjModel,
    envs: tuple[Any, ...],
    sid: int,
    sname: str,
    axis: int,
    pos_val: float,
    size_val: float,
    *,
    size_axis: int | None = None,
    require_site_obj: bool = False,
) -> bool:
    s_ax = axis if size_axis is None else size_axis
    site_objs = [
        sites[sname]
        for env in envs
        if isinstance(sites := getattr(env, "object_sites_dict", None), dict) and sname in sites and sites[sname] is not None
    ]
    if require_site_obj and not site_objs:
        return False
    model.site_pos[sid, axis], model.site_size[sid, s_ax] = pos_val, size_val
    for site_obj in site_objs:
        if getattr(site_obj, "site_pos", None) is not None:
            site_obj.site_pos[axis] = pos_val
        if getattr(site_obj, "size", None) is not None:
            site_obj.size[s_ax] = size_val
    return True


_BOX_LOCAL_PTS = np.array(
    [
        *([sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)),
        *([0.0, sy, sz] for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)),
        *([sx, 0.0, sz] for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)),
        *([sx, sy, 0.0] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)),
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_RING16 = np.column_stack([np.cos(np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)),
                           np.sin(np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False))])
_SPHERE_LOCAL_PTS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    + [[sx / np.sqrt(3.0), sy / np.sqrt(3.0), sz / np.sqrt(3.0)]
       for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
    dtype=np.float64,
)


def _body_subtree_gids(model: mujoco.MjModel, env: Any, obj_name: str | None) -> set[int]:
    if not obj_name:
        return set()
    bid = -1
    obj_bids = getattr(env, "obj_body_id", None)
    if isinstance(obj_bids, dict) and obj_name in obj_bids:
        bid = int(obj_bids[obj_name])
    if bid < 0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{obj_name}_main")
    if bid < 0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
    if bid <= 0:
        return set()
    bodies = {bid}
    for b in range(1, int(model.nbody)):
        cur = b
        while cur > 0:
            if cur in bodies:
                bodies.add(b)
                break
            cur = int(model.body_parentid[cur])
    return {
        gid for gid in range(int(model.ngeom))
        if int(model.geom_bodyid[gid]) in bodies
        and (int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)
    }


def _collect_role_gids(model: mujoco.MjModel) -> tuple[set[int], set[int]]:
    table_gids: set[int] = set()
    robot_gids: set[int] = set()
    for gid in range(int(model.ngeom)):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or "").lower()
        if bname.startswith(("robot0", "gripper0")):
            robot_gids.add(gid)
        elif "table" in gname or "table" in bname:
            table_gids.add(gid)
    return table_gids, robot_gids


def _collision_points_world(
    model: mujoco.MjModel, data: mujoco.MjData, gids: set[int]
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray] | None:
    chunks: list[np.ndarray] = []
    box_corners: list[np.ndarray] = []
    for gid in gids:
        gtype = int(model.geom_type[gid])
        gpos = data.geom_xpos[gid]
        gmat = data.geom_xmat[gid].reshape(3, 3)
        gsz = model.geom_size[gid]
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            pts = (_BOX_LOCAL_PTS * gsz) @ gmat.T + gpos
            chunks.append(pts)
            box_corners.append(pts[:8])
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            r, h = float(gsz[0]), float(gsz[1])
            cap = h + (r if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            local = np.vstack([
                np.column_stack([_RING16 * r, np.full(16, -h)]),
                np.column_stack([_RING16 * r, np.full(16, +h)]),
                np.array([[0.0, 0.0, -cap], [0.0, 0.0, +cap]]),
            ])
            chunks.append(local @ gmat.T + gpos)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            chunks.append((_SPHERE_LOCAL_PTS * float(gsz[0])) @ gmat.T + gpos)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            if 0 <= mid < int(model.nmesh):
                adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                if num > 0:
                    chunks.append(model.mesh_vert[adr : adr + num] @ gmat.T + gpos)
    if not chunks:
        return None
    verts = np.vstack(chunks)
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    z_cut = z_min + 0.012
    cuts: list[np.ndarray] = []
    for corners in box_corners:
        for i0, i1 in _BOX_EDGES:
            a, b = corners[i0], corners[i1]
            da, db = float(a[2] - z_cut), float(b[2] - z_cut)
            if (da < 0.0 < db) or (db < 0.0 < da):
                cuts.append(a + (-da / (db - da)) * (b - a))
    if cuts:
        verts = np.vstack([verts, np.asarray(cuts, dtype=np.float64)])
    c_mid = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    slab = verts[verts[:, 2] <= z_cut]
    p_foot = slab.mean(axis=0) if len(slab) > 0 else c_mid
    return verts, z_min, z_max, c_mid, p_foot


_LoadedContact = tuple[int, np.ndarray, np.ndarray, float, float]


def _loaded_contacts(
    model: mujoco.MjModel, data: mujoco.MjData, a_gids: set[int]
) -> list[_LoadedContact]:
    out: list[_LoadedContact] = []
    w = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        in1, in2 = (g1 in a_gids), (g2 in a_gids)
        if in1 == in2 or float(c.dist) > 1e-5:
            continue
        mujoco.mj_contactForce(model, data, ci, w)
        fn = float(w[0])
        if fn <= 1e-4:
            continue
        other = g2 if in1 else g1
        # MuJoCo contact frame[:3] points from geom1 -> geom2; orient normal from support -> A.
        sign = -1.0 if in1 else 1.0
        n_to_a = c.frame[:3] * sign
        # Include friction: an upward normal can still produce a downward force.
        fz = sign * float(w[:3] @ c.frame[2::3])
        out.append((other, c.pos.copy(), n_to_a, fn, fz))
    return out


def _has_robot_support(contacts: list[_LoadedContact], robot_gids: set[int]) -> bool:
    return any(
        other in robot_gids and (fn > 0.5 or (n_to_a[2] > 0.1 and fz > 0.01))
        for other, _, n_to_a, fn, fz in contacts
    )


def _site_parent_gids(model: mujoco.MjModel, env: Any, site_obj: Any, region_name: str) -> tuple[str | None, set[int]]:
    parent_name = getattr(site_obj, "parent_name", None)
    if parent_name:
        return str(parent_name), _body_subtree_gids(model, env, str(parent_name))
    # Fallback for minimal unit-test site stubs lacking parent_name.
    parts = region_name.split("_")
    for k in range(len(parts) - 1, 0, -1):
        cand = "_".join(parts[:k])
        gids = _body_subtree_gids(model, env, cand)
        if gids:
            return cand, gids
    return None, set()


def _geom_in_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    env: Any,
    obj_name: str,
    region_name: str,
    *,
    table_gids: set[int] | None = None,
    robot_gids: set[int] | None = None,
    _visited: frozenset[str] = frozenset(),
) -> bool:
    """Zero-FP collision-solid + loaded-contact containment check in exact rotated site frame (R_s.T)."""
    sites = getattr(env, "object_sites_dict", None)
    site_obj = sites.get(region_name) if isinstance(sites, dict) else None
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, region_name)
    if site_obj is None or sid < 0:
        return False
    a_gids = _body_subtree_gids(model, env, obj_name)
    solid = _collision_points_world(model, data, a_gids)
    if solid is None:
        return False
    verts, z_min, _, _, p_foot = solid
    if table_gids is None or robot_gids is None:
        t_auto, r_auto = _collect_role_gids(model)
        table_gids = t_auto if table_gids is None else table_gids
        robot_gids = r_auto if robot_gids is None else robot_gids
    contacts = _loaded_contacts(model, data, a_gids)
    if _has_robot_support(contacts, robot_gids):
        return False

    s_pos = data.site_xpos[sid]
    s_mat = data.site_xmat[sid].reshape(3, 3)
    s_size = np.asarray(site_obj.size, dtype=np.float64).reshape(3)
    u_all = (verts - s_pos) @ s_mat
    u_mid = 0.5 * (u_all.min(axis=0) + u_all.max(axis=0))
    q_foot = s_mat.T @ (p_foot - s_pos)
    z_half = float(np.abs(s_mat[2]) @ s_size)
    site_z_min = float(s_pos[2]) - z_half
    site_z_max = float(s_pos[2]) + z_half

    parent_name, parent_gids = _site_parent_gids(model, env, site_obj, region_name)
    upward = [
        (other, cpos, fn)
        for other, cpos, n_to_a, fn, _ in contacts
        if float(n_to_a[2]) >= 0.7 and float(cpos[2]) <= z_min + 0.020
    ]
    parent_up = [(other, cpos, fn) for other, cpos, fn in upward if other in parent_gids]

    # Force-weighted center of pressure (CoP) + bottom footprint centroid in exact rotated site frame
    # (handles protruding handles where full-AABB u_mid shifts outside the bay, while staying invariant
    # to MuJoCo discrete rim-contact placement and rejecting half-out / roof / wrong-bay placements).
    support_in_site = False
    total_fn = sum(fn for _, _, fn in upward)
    if total_fn > 0.0:
        z_slack = 0.015 * np.abs(s_mat[2])
        u_sup = sum(fn * (s_mat.T @ (cpos - s_pos)) for _, cpos, fn in upward) / total_fn
        sup_z = float((s_pos + s_mat @ u_sup)[2])
        support_in_site = (
            (site_z_min - 0.015 <= sup_z <= site_z_max - 0.005)
            and bool(np.all(np.abs(u_sup) <= s_size + z_slack))
            and bool(np.all(np.abs(q_foot) <= s_size + z_slack))
        )

    # (1a) Enclosed / full-center OBB or >=80% loaded support footprint (shelves, drawers, microwave, baskets).
    if (bool(np.all(np.abs(u_mid) <= s_size)) or support_in_site) and z_min >= site_z_min - 0.015:
        if parent_up:
            return True
        # Tabletop-floor lower bay (e.g. wooden_two_layer_shelf_1_bottom_region has no bottom board).
        if region_name.endswith("_bottom_region") and any(other in table_gids for other, _, _ in upward):
            return True
        # Stacked multi-item support (e.g. object resting on another object already In the same basket).
        next_vis = _visited | {obj_name}
        obj_bids = getattr(env, "obj_body_id", None)
        if isinstance(obj_bids, dict):
            for other, _, _ in upward:
                for oname in obj_bids:
                    if oname not in next_vis and other in _body_subtree_gids(model, env, oname):
                        if _geom_in_site(model, data, env, oname, region_name, table_gids=table_gids, robot_gids=robot_gids, _visited=next_vis):
                            return True

    # (1b) Open-top pocket floor-seated tall object (desk_caddy / basket *_contain_region).
    is_open_pocket = region_name.endswith("_contain_region") and not any(
        tok in str(parent_name or region_name).lower() for tok in ("cabinet", "drawer", "microwave")
    )
    if (
        is_open_pocket
        and (site_z_min - 0.015 <= z_min <= site_z_min + 0.020)
        and any(float(cpos[2]) <= z_min + 0.015 for _, cpos, _ in parent_up)
        and bool(np.all(np.abs(q_foot) <= s_size + 0.010 * np.abs(s_mat[2])))
    ):
        return True
    return False


def _geom_on_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    env: Any,
    obj_name: str,
    region_name: str,
    *,
    table_gids: set[int] | None = None,
    robot_gids: set[int] | None = None,
) -> bool:
    """Zero-FP On(A, site) check fixing upstream SiteObject.under() R_s.T transpose & raw body_xpos bugs."""
    sites = getattr(env, "object_sites_dict", None)
    site_obj = sites.get(region_name) if isinstance(sites, dict) else None
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, region_name)
    if site_obj is None or sid < 0:
        return False
    a_gids = _body_subtree_gids(model, env, obj_name)
    solid = _collision_points_world(model, data, a_gids)
    if solid is None:
        return False
    verts, _, _, _, p_foot = solid
    if table_gids is None or robot_gids is None:
        t_auto, r_auto = _collect_role_gids(model)
        table_gids = t_auto if table_gids is None else table_gids
        robot_gids = r_auto if robot_gids is None else robot_gids
    contacts = _loaded_contacts(model, data, a_gids)
    if _has_robot_support(contacts, robot_gids):
        return False

    s_pos = data.site_xpos[sid]
    s_mat = data.site_xmat[sid].reshape(3, 3)
    s_size = np.asarray(site_obj.size, dtype=np.float64).reshape(3)
    u_all = (verts - s_pos) @ s_mat
    u_mid = 0.5 * (u_all.min(axis=0) + u_all.max(axis=0))
    u_min_z = float(u_all[:, 2].min())
    q_foot = s_mat.T @ (p_foot - s_pos)

    parent_name, parent_gids = _site_parent_gids(model, env, site_obj, region_name)
    is_table_site = (parent_name is None) or ("table" in str(parent_name).lower())
    if is_table_site:
        if not any(other in table_gids and float(n_to_a[2]) >= 0.7 for other, _, n_to_a, _, _ in contacts):
            return False
        return (
            abs(float(u_mid[0])) <= float(s_size[0])
            and abs(float(u_mid[1])) <= float(s_size[1])
            and float(s_size[2]) - 0.015 <= u_min_z <= float(s_size[2]) + 0.025
        )

    # Elevated parented fixture site: zero table support allowed.
    if any(other in table_gids for other, *_ in contacts):
        return False
    sup_pts = [cpos for other, cpos, n_to_a, _, _ in contacts if other in parent_gids and float(n_to_a[2]) >= 0.35]
    if not sup_pts:
        return False
    u_sup = s_mat.T @ (np.mean(sup_pts, axis=0) - s_pos)
    # Sloped shelf sites: local +Z points up-slope while -local Y is the upward surface normal.
    if 0.1 < float(s_mat[2, 2]) < 0.85 and float(s_mat[2, 1]) < -0.5:
        ramp_max_z = max(float(s_size[2]) + 0.045, 0.175)
        span_x = float(s_size[0])
        norm_y_lo = -float(s_size[1]) - 0.045
        norm_y_hi = float(s_size[1]) + 0.015
        if not (
            abs(float(u_sup[0])) <= span_x
            and abs(float(u_sup[1])) <= norm_y_hi
            and -float(s_size[2]) - 0.015 <= float(u_sup[2]) <= ramp_max_z
        ):
            return False
        in_ramp = (
            (abs(float(u_mid[0])) <= span_x and norm_y_lo <= float(u_mid[1]) <= norm_y_hi)
            or (abs(float(q_foot[0])) <= span_x and norm_y_lo <= float(q_foot[1]) <= norm_y_hi)
        )
        return in_ramp and (-float(s_size[2]) - 0.015 <= float(u_mid[2]) <= ramp_max_z)
    if not (
        abs(float(u_sup[0])) <= float(s_size[0])
        and abs(float(u_sup[1])) <= float(s_size[1])
        and -float(s_size[2]) - 0.015 <= float(u_sup[2]) <= float(s_size[2]) + 0.045
    ):
        return False
    in_xy = (
        (abs(float(u_mid[0])) <= float(s_size[0]) and abs(float(u_mid[1])) <= float(s_size[1]))
        or (abs(float(q_foot[0])) <= float(s_size[0]) and abs(float(q_foot[1])) <= float(s_size[1]))
    )
    return in_xy and (float(s_size[2]) - 0.015 <= float(u_mid[2]) <= float(s_size[2]) + 0.12)


def _geom_on_object(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    env: Any,
    obj_a: str,
    obj_b: str,
    *,
    table_gids: set[int] | None = None,
    robot_gids: set[int] | None = None,
) -> bool:
    """Zero-FP On(objA, objB) using loaded upward support, zero table support, and elliptical interior."""
    a_gids = _body_subtree_gids(model, env, obj_a)
    b_gids = _body_subtree_gids(model, env, obj_b)
    solid_a = _collision_points_world(model, data, a_gids)
    solid_b = _collision_points_world(model, data, b_gids)
    if solid_a is None or solid_b is None:
        return False
    _, z_min_a, _, c_a, _ = solid_a
    verts_b, z_min_b, _, c_b, _ = solid_b
    if table_gids is None or robot_gids is None:
        t_auto, r_auto = _collect_role_gids(model)
        table_gids = t_auto if table_gids is None else table_gids
        robot_gids = r_auto if robot_gids is None else robot_gids
    contacts = _loaded_contacts(model, data, a_gids)
    if _has_robot_support(contacts, robot_gids) or any(other in table_gids for other, *_ in contacts):
        return False
    if not any(other in b_gids and float(n_to_a[2]) >= 0.5 for other, _, n_to_a, _, _ in contacts):
        return False
    if z_min_a < z_min_b + 0.001 or float(c_a[2]) <= float(c_b[2]):
        return False
    r_bx = max(0.030, 0.70 * 0.5 * float(verts_b[:, 0].max() - verts_b[:, 0].min()))
    r_by = max(0.030, 0.70 * 0.5 * float(verts_b[:, 1].max() - verts_b[:, 1].min()))
    return ((float(c_a[0]) - float(c_b[0])) / r_bx) ** 2 + ((float(c_a[1]) - float(c_b[1])) / r_by) ** 2 <= 1.0


_black_book_in_caddy_pocket_geom = _geom_in_site


def _build_libero_task_checker_source(env: Any) -> str:
    """Export static, zero-GT LIBERO goal predicates, articulation thresholds, and geometric fallback source."""
    parsed = getattr(env, "parsed_problem", None)
    goal_state = parsed.get("goal_state") if isinstance(parsed, dict) else None
    if not goal_state:
        return ""
    atoms = [tuple(str(tok).lower() for tok in atom) for atom in goal_state if isinstance(atom, (list, tuple)) and atom]
    if not atoms:
        return ""
    lines: list[str] = [
        '"""Read-only static reference of the active LIBERO task predicates & geometric fallback (zero live state/GT)."""',
        "",
        f"GOAL_ATOMS = {atoms!r}",
        "",
        "# Reject robot-supported in/on placements before upstream check_success() or per-atom evaluation.",
        "# Each atom must pass upstream or via the collision-geometry fallback.",
        "# Articulation reductions: open/turnon use any(joint); close/turnoff use all(joint).",
        "",
    ]
    preds = {a[0] for a in atoms}
    seen_cls: set[str] = set()
    get_obj = getattr(env, "get_object", None)
    sites = getattr(env, "object_sites_dict", None) or {}
    art_methods = {"open": "is_open", "close": "is_close", "turnon": "turn_on", "turnoff": "turn_off"}
    for atom in atoms:
        mname = art_methods.get(atom[0])
        if not mname or len(atom) < 2 or not callable(get_obj):
            continue
        target = atom[1]
        if target in sites and getattr(sites[target], "parent_name", None):
            target = str(sites[target].parent_name)
        obj = None
        try:
            obj = get_obj(target)
        except Exception:
            obj = None
        if obj is None:
            continue
        cls = type(obj)
        mod = str(getattr(cls, "__module__", "") or "")
        if not mod.startswith("libero."):
            continue
        ckey = f"{cls.__name__}.{mname}"
        if ckey in seen_cls:
            continue
        seen_cls.add(ckey)
        props = getattr(obj, "object_properties", None)
        art = props.get("articulation") if isinstance(props, dict) else None
        if isinstance(art, dict):
            ranges = {
                k: [float(x) for x in v]
                for k, v in sorted(art.items())
                if k.endswith("_ranges") and isinstance(v, (list, tuple))
            }
            if ranges:
                lines.append(f"{cls.__name__.upper()}_ARTICULATION_RANGES = {ranges!r}")
        fn = getattr(cls, mname, None)
        if fn is not None:
            try:
                src = textwrap.dedent(inspect.getsource(fn)).rstrip()
                lines.append(f"# {cls.__name__}.{mname} (from {mod})")
                lines.append(src)
                lines.append("")
            except Exception:
                pass
    for helper_pred, helper_fn in (("in", _geom_in_site), ("on", _geom_on_site), ("on", _geom_on_object)):
        if helper_pred in preds:
            try:
                lines.append(textwrap.dedent(inspect.getsource(helper_fn)).rstrip())
                lines.append("")
            except Exception:
                pass
    out = "\n".join(lines).strip()
    if len(out) > 12288 or any(bad in out for bad in ("/root/", "/home/")):
        return ""
    try:
        ast.parse(out)
    except SyntaxError:
        return ""
    return out


def _patch_desk_caddy_back_region(model: mujoco.MjModel, data: mujoco.MjData, wrapper: Any) -> None:
    envs = (getattr(wrapper, "env", None), wrapper)
    patched = False
    for sid in range(model.nsite):
        sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
        if not (
            "desk_caddy" in sname and sname.endswith("_back_contain_region")
            and abs(float(model.site_pos[sid, 2]) - 0.08558) < 1e-4
            and abs(float(model.site_size[sid, 2]) - 0.06046) < 1e-4
        ):
            continue
        _set_site_axis_bounds(model, envs, sid, sname, 2, 0.07558, 0.07046)
        patched = True
    if patched:
        mujoco.mj_forward(model, data)


def _resolve_libero_pro2_case_bddl(
    bddl_root: Path, base_suite: str, case_id: str, task_bddl_file: str
) -> Path:
    """Resolve an official LIBERO-Pro2.0 perturbed BDDL (e.g. ``S14__*.bddl``) deterministically."""
    env_override = os.environ.get("ETA_LIBERO_PRO2_BDDL_ROOT", "").strip()
    if env_override:
        cand_roots = [Path(env_override)]
    else:
        cand_roots = [
            p / "service-source" / "assets" / "bddl" / "libero-pro2.0-1680-v1"
            for p in bddl_root.parents
            if (p / "service-source" / "assets" / "bddl" / "libero-pro2.0-1680-v1").is_dir()
        ]
    sub = "00_base" if case_id == "BASE" else ("02_dynamic" if case_id.startswith("D") else "01_static")
    fname = f"{case_id}__{task_bddl_file}"
    for root in cand_roots:
        p = root / base_suite / sub / fname
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"LIBERO-Pro2.0 case BDDL missing for {base_suite}__{case_id}/{task_bddl_file} "
        f"(searched {[str(r / base_suite / sub / fname) for r in cand_roots]})"
    )


class _LiberoSimSession:
    def __init__(
        self,
        *,
        suite_name: str,
        task_id: int,
        seed: int,
        render_offscreen: bool,
        image_width: int,
        image_height: int,
        camera_names: tuple[str, ...] | None,
        use_init_states: bool = True,
    ) -> None:
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        base_suite, case_id = suite_name.split("__", 1) if "__" in suite_name else (suite_name, "")
        base_suite = base_suite.strip()
        case_id = case_id.strip().upper()
        bdict = benchmark.get_benchmark_dict()
        if base_suite not in bdict:
            raise ValueError(f"Unknown LIBERO suite {suite_name!r}; sample={sorted(bdict)[:12]}")
        bench = bdict[base_suite]()
        if not (0 <= task_id < bench.n_tasks):
            raise ValueError(f"task_id={task_id} out of range [0, {bench.n_tasks}) for {suite_name}")
        task = bench.get_task(task_id)
        if not getattr(task, "name", None):
            raise RuntimeError(f"LIBERO task {suite_name}[{task_id}] has empty task name")
        bddl_root = Path(benchmark.get_libero_path("bddl_files"))
        if case_id:
            bddl_file = str(_resolve_libero_pro2_case_bddl(bddl_root, base_suite, case_id, task.bddl_file))
        else:
            bddl_file = os.path.join(str(bddl_root), task.problem_folder, task.bddl_file)
        if not os.path.isfile(bddl_file):
            raise FileNotFoundError(f"LIBERO BDDL file missing for {suite_name}[{task_id}]: {bddl_file}")
        self.bddl_text = Path(bddl_file).read_text(encoding="utf-8")
        self.task_language = str(task.language)
        self.task_name = str(task.name)
        self.suite_name = suite_name
        self.task_id = int(task_id)
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.use_init_states = bool(use_init_states)
        self.init_state_index: int | None = None

        np.random.seed(self.seed)
        self._wrapper = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self.image_height,
            camera_widths=self.image_width,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            horizon=10000,
            ignore_done=True,
        )
        self._wrapper.seed(self.seed)
        self._wrapper.reset()
        self._env = self._wrapper.env
        if case_id and case_id != "BASE":
            plan = getattr(self._env, "perturbation_plan", None) or getattr(self._wrapper, "perturbation_plan", None)
            obs_case = str(getattr(plan, "case_id", "") or "").strip().upper()
            if obs_case != case_id:
                raise RuntimeError(
                    f"LIBERO-Pro2.0 perturbation {case_id!r} failed to activate for {suite_name}[{task_id}] "
                    f"(observed perturbation_plan={plan!r})"
                )
        self.model: mujoco.MjModel = self._env.sim.model._model
        self.data: mujoco.MjData = self._env.sim.data._data
        _patch_desk_caddy_back_region(self.model, self.data, self._wrapper)

        # Strictly apply official LIBERO initial states indexed by seed when requested.
        if self.use_init_states:
            init_states = bench.get_task_init_states(task_id)
            if init_states is None or len(init_states) == 0:
                raise RuntimeError(
                    f"LIBERO official init_states unavailable/empty for {suite_name}[{task_id}] ({self.task_name}); "
                    "pass use_init_states=False explicitly for random reset."
                )
            init_state_index = int(self.seed % len(init_states))
            target_state = np.asarray(init_states[init_state_index], dtype=np.float64)
            if target_state.ndim != 1 or target_state.size == 0 or not np.all(np.isfinite(target_state)):
                raise RuntimeError(
                    f"LIBERO init_state[{init_state_index}] malformed for {suite_name}[{task_id}]"
                )
            sim_obj = self._env.sim
            expected_state = np.asarray(sim_obj.get_state().flatten(), dtype=np.float64)
            if target_state.size != expected_state.size:
                raise RuntimeError(
                    f"LIBERO init_state[{init_state_index}] size mismatch for {suite_name}[{task_id}] "
                    f"({self.task_name}): expected {expected_state.size}, got {target_state.size}"
                )
            self._wrapper.set_init_state(target_state)
            actual_state = np.asarray(sim_obj.get_state().flatten(), dtype=np.float64)
            if actual_state.size != target_state.size or not np.all(np.isfinite(actual_state)):
                raise RuntimeError(
                    f"LIBERO set_init_state[{init_state_index}] produced invalid state for {suite_name}[{task_id}]"
                )
            nq = int(sim_obj.model._model.nq)
            if nq > 0 and target_state.size >= 1 + nq:
                qpos_diff = float(np.max(np.abs(actual_state[1 : 1 + nq] - target_state[1 : 1 + nq])))
                if qpos_diff > 0.05:
                    raise RuntimeError(
                        f"LIBERO set_init_state[{init_state_index}] failed to apply target qpos "
                        f"for {suite_name}[{task_id}] (max_diff={qpos_diff:.4f})"
                    )
            self.init_state_index = init_state_index

        self.robot = self._env.robots[0]

        avail_cams = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(self.model.ncam)
        ]
        if camera_names is not None:
            self.camera_names = tuple(c for c in camera_names if c in avail_cams)
        else:
            preferred = ["agentview", "sideview" if "sideview" in avail_cams else "frontview"]
            if "robot0_eye_in_hand" in avail_cams:
                preferred.append("robot0_eye_in_hand")
            self.camera_names = tuple(c for c in preferred if c in avail_cams)

        self.joint_qpos_idx = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.robot.robot_model.joints],
            dtype=int,
        )
        self.joint_qvel_idx = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.robot.robot_model.joints],
            dtype=int,
        )
        self.joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.robot.robot_model.joints],
            dtype=int,
        )
        self.actuator_idx = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot0_torq_j{i}")
                for i in range(1, 8)
            ],
            dtype=int,
        )
        self.torque_limits = _read_arm_torque_limits(
            self.model, self.actuator_idx, PANDA_TORQUE_LIMITS
        )
        grip_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.robot.gripper.joints]
        self.gripper_qpos_idx = np.array([self.model.jnt_qposadr[j] for j in grip_jids], dtype=int)
        self.gripper_qvel_idx = np.array([self.model.jnt_dofadr[j] for j in grip_jids], dtype=int)
        self.gripper_actuator_idx = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper0_gripper_finger_joint1"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper0_gripper_finger_joint2"),
            ],
            dtype=int,
        )

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.ft_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_ft_frame")
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot.robot_model.root_body)

        self._force_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper0_force_ee")
        self._torque_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper0_torque_ee")
        self._force_adr = int(self.model.sensor_adr[self._force_sensor_id]) if self._force_sensor_id >= 0 else -1
        self._torque_adr = int(self.model.sensor_adr[self._torque_sensor_id]) if self._torque_sensor_id >= 0 else -1

        self._upper_arm_geom_ids: list[int] = []
        self._table_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or ""
            is_coll = int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0
            if not is_coll:
                continue
            if any(bname == f"robot0_link{k}" for k in (1, 2, 3, 4, 5)):
                self._upper_arm_geom_ids.append(gid)
            elif "table" in gname or "table" in bname:
                self._table_geom_ids.append(gid)

        self._gripper_target_width_m = GRIPPER_MAX_WIDTH_M
        self._apply_gripper_ctrl()
        mujoco.mj_forward(self.model, self.data)
        try:
            from _mujoco_support import tag_tabletop_depth_slabs
        except ImportError:
            from eta_runtime.control_v1._mujoco_support import tag_tabletop_depth_slabs
        tag_tabletop_depth_slabs(self.model, self.data, self._table_geom_ids)

        # Let scene settle gently for 30 control steps (0.30 s) holding home posture so free
        # tabletop objects (e.g. LIVING_ROOM_SCENE6 plate) finish settling before step 0 (<0.001 mm).
        self.q_home = self.data.qpos[self.joint_qpos_idx].copy()
        for _ in range(30):
            q_cur = self.data.qpos[self.joint_qpos_idx]
            dq_cur = self.data.qvel[self.joint_qvel_idx]
            tau_hold = 120.0 * (self.q_home - q_cur) - 20.0 * dq_cur + self.data.qfrc_bias[self.joint_qvel_idx]
            clipped = np.clip(tau_hold, -self.torque_limits, self.torque_limits)
            for _ in range(CONTROL_SUBSTEPS):
                self.data.ctrl[self.actuator_idx] = clipped
                self._apply_gripper_ctrl()
                mujoco.mj_step(self.model, self.data)
        if hasattr(self._env, "_post_process"):
            self._env._post_process()
        self.q_home = self.data.qpos[self.joint_qpos_idx].copy()
        self._fix_wooden_shelf_top_region()
        self._calibrate_ft_tare()
        self._t0 = float(self.data.time)
        self.control_step = 0
        self.sim_time_s = 0.0
        self._filtered_force = np.zeros(3, dtype=np.float64)
        self._filtered_torque = np.zeros(3, dtype=np.float64)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None

    def _fix_wooden_shelf_top_region(self) -> None:
        """Align wooden_two_layer_shelf_1_top_region rear Y limit and lower Z bound to physical geometry.

        1) Upstream XML places top_region at local y=0.01687 +/- 0.08564 (rear y=0.10251 m),
           leaving a 4.56 mm dead zone short of the inner back wall (~0.10707 m). Shifting
           local y center and half-size by +0.0023 m extends the rear limit to 0.10711 m
           while keeping the front bound (-0.06877 m) unchanged.
        2) Upstream top_region (quat=[0.70711, 0, -0.70711, 0] rotates local X onto shelf Z)
           places bottom Z at 0.13672 - 0.06739 = 0.06933 m, while the middle shelf top is
           0.07119 m and upright yellow_book/black_book collision boxes start +1.97/+2.17 mm
           above their body origins (putting an upright book's body origin at ~0.0674-0.0692 m,
           strictly below 0.06933 m). Lowering only top_region's bottom Z by 5 mm
           (pos_z -= 0.0025, size_0 += 0.0025 -> bottom 0.06433 m, top unchanged at 0.20411 m)
           eliminates this false negative while staying well above lower-compartment objects.
        """
        delta_y = 0.0023
        delta_z_half = 0.0025
        envs = (self._env, getattr(self, "_wrapper", None))
        patched = False
        for site_name in ("wooden_two_layer_shelf_1_top_region", "wooden_two_layer_shelf_1_bottom_region"):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if sid < 0:
                continue
            if abs(float(self.model.site_size[sid, 1]) - 0.08564) <= 1e-4:
                if _set_site_axis_bounds(
                    self.model,
                    envs,
                    sid,
                    site_name,
                    1,
                    float(self.model.site_pos[sid, 1]) + delta_y,
                    float(self.model.site_size[sid, 1]) + delta_y,
                    require_site_obj=True,
                ):
                    patched = True
            if (
                site_name == "wooden_two_layer_shelf_1_top_region"
                and abs(float(self.model.site_size[sid, 0]) - 0.06739) <= 1e-4
                and abs(float(self.model.site_pos[sid, 2]) - 0.13672) <= 1e-4
            ):
                if _set_site_axis_bounds(
                    self.model,
                    envs,
                    sid,
                    site_name,
                    2,
                    float(self.model.site_pos[sid, 2]) - delta_z_half,
                    float(self.model.site_size[sid, 0]) + delta_z_half,
                    size_axis=0,
                    require_site_obj=True,
                ):
                    patched = True
        if patched:
            mujoco.mj_forward(self.model, self.data)

    def _apply_gripper_ctrl(self) -> None:
        half = 0.5 * self._gripper_target_width_m
        self.data.ctrl[self.gripper_actuator_idx[0]] = +half
        self.data.ctrl[self.gripper_actuator_idx[1]] = -half

    def set_gripper_width(self, width_m: float) -> float:
        w = float(np.clip(width_m, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M))
        self._gripper_target_width_m = w
        self._apply_gripper_ctrl()
        return w

    def gripper_width_m(self) -> float:
        q_g = self.data.qpos[self.gripper_qpos_idx]
        return float(max(0.0, q_g[0] - q_g[1]))

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.ee_site_id].copy()
        R = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        quat_xyzw = Rotation.from_matrix(R).as_quat()
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
        return pos, R, quat_wxyz

    ee_jacobian = arm_site_jacobian

    def mass_matrix(self) -> np.ndarray:
        M_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        return M_full[np.ix_(self.joint_qvel_idx, self.joint_qvel_idx)].copy()

    def gravity_coriolis(self) -> np.ndarray:
        return self.data.qfrc_bias[self.joint_qvel_idx].copy()

    def _calibrate_ft_tare(self) -> None:
        """Record world-frame static gravity-only FT bias (contacts disabled)."""
        try:
            from _mujoco_support import calibrate_ft_tare_world
        except ImportError:
            from eta_runtime.control_v1._mujoco_support import calibrate_ft_tare_world
        self._ee_force_bias_world, self._ee_torque_bias_world = calibrate_ft_tare_world(
            self.model, self.data, force_adr=self._force_adr, torque_adr=self._torque_adr,
            ft_site_id=self.ft_site_id, joint_qvel_idx=self.joint_qvel_idx,
            actuator_idx=getattr(self, "actuator_idx", None),
        )

    def measured_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        if self._force_adr < 0 or self._torque_adr < 0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        f_local = self.data.sensordata[self._force_adr : self._force_adr + 3].copy()
        t_local = self.data.sensordata[self._torque_adr : self._torque_adr + 3].copy()
        R_ft = self.data.site_xmat[self.ft_site_id].reshape(3, 3)
        f_bias = getattr(self, "_ee_force_bias_world", np.zeros(3, dtype=np.float64))
        t_bias = getattr(self, "_ee_torque_bias_world", np.zeros(3, dtype=np.float64))
        return -(R_ft @ f_local) - f_bias, -(R_ft @ t_local) - t_bias

    def _compute_contacts(self) -> dict[str, Any]:
        return _arm_table_contacts(self.model, self.data, self._upper_arm_geom_ids, self._table_geom_ids)

    def _check_task_success(self) -> bool:
        parsed = getattr(self._env, "parsed_problem", None)
        goal_state = parsed.get("goal_state") if isinstance(parsed, dict) else None
        placements = [
            atom for atom in goal_state or ()
            if isinstance(atom, (list, tuple)) and len(atom) == 3 and str(atom[0]).lower() in ("in", "on")
        ]
        if not placements:
            return bool(self._wrapper.check_success())
        t_auto, robot_gids = _collect_role_gids(self.model)
        for _, obj, target in placements:
            if not all(isinstance(name, str) and name for name in (obj, target)):
                continue
            gids = _body_subtree_gids(self.model, self._env, obj)
            if gids and _has_robot_support(_loaded_contacts(self.model, self.data, gids), robot_gids):
                return False
        if bool(self._wrapper.check_success()):
            return True
        if not hasattr(self._env, "_eval_predicate"):
            return False
        table_gids_raw = getattr(self, "_table_geom_ids", None)
        table_gids = set(table_gids_raw) if table_gids_raw is not None else t_auto
        sites = getattr(self._env, "object_sites_dict", None) or {}
        for atom in goal_state:
            if not isinstance(atom, (list, tuple)) or not atom:
                return False
            pred = str(atom[0]).lower()
            if bool(self._env._eval_predicate(atom)):
                continue
            if pred not in ("in", "on") or len(atom) != 3:
                return False
            target = str(atom[2])
            check_fn = _geom_in_site if pred == "in" else (_geom_on_site if target in sites else _geom_on_object)
            if not check_fn(
                self.model, self.data, self._env, str(atom[1]), target,
                table_gids=table_gids, robot_gids=robot_gids,
            ):
                return False
        return True

    def dynamics_snapshot(self) -> dict[str, Any]:
        ee_pos, ee_R, ee_quat = self.ee_pose()
        f_raw, t_raw = self.measured_wrench_world()
        f_filt, t_filt = (
            (self._filtered_force.copy(), self._filtered_torque.copy())
            if self.control_step > 0
            else (f_raw.copy(), t_raw.copy())
        )
        return {
            "control_step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": self.data.qpos[self.joint_qpos_idx].copy(),
            "dq": self.data.qvel[self.joint_qvel_idx].copy(),
            "ee_pos": ee_pos,
            "ee_R": ee_R,
            "ee_quat_wxyz": ee_quat,
            "J": self.ee_jacobian(),
            "M": self.mass_matrix(),
            "bias": self.gravity_coriolis(),
            "wrench_f": f_raw,
            "wrench_t": t_raw,
            "filtered_wrench_f": f_filt,
            "filtered_wrench_t": t_filt,
            "gripper_width_m": self.gripper_width_m(),
            "gripper_pad_offset_m": (
                float(-0.5 * float(np.sum(self.data.qpos[self.gripper_qpos_idx])))
                if hasattr(self, "gripper_qpos_idx")
                else 0.0
            ),
            "gripper_target_width_m": self._gripper_target_width_m,
            "finger_qpos": (
                self.data.qpos[self.gripper_qpos_idx].copy()
                if hasattr(self, "gripper_qpos_idx")
                else np.zeros(0, dtype=np.float64)
            ),
            "finger_qvel": (
                self.data.qvel[self.gripper_qvel_idx].copy()
                if hasattr(self, "gripper_qvel_idx")
                else np.zeros(0, dtype=np.float64)
            ),
            "actuator_force": self.data.actuator_force[self.actuator_idx].copy(),
            "task_success": self._check_task_success(),
        }

    def step_torque(self, cmd_torque: np.ndarray) -> dict[str, Any]:
        cmd = np.asarray(cmd_torque, dtype=np.float64).reshape(7)
        clipped = np.clip(cmd, -self.torque_limits, self.torque_limits)
        sat_ratio = float(np.max(np.abs(clipped) / self.torque_limits))

        wrench_f_sum = np.zeros(3)
        wrench_t_sum = np.zeros(3)
        for _ in range(CONTROL_SUBSTEPS):
            self.data.ctrl[self.actuator_idx] = clipped
            self._apply_gripper_ctrl()
            mujoco.mj_step(self.model, self.data)
            f_w, t_w = self.measured_wrench_world()
            wrench_f_sum += f_w
            wrench_t_sum += t_w

        # Sync LIBERO object states / visual sites matching BDDLBaseDomain._post_action().
        if hasattr(self._env, "_post_process"):
            self._env._post_process()

        raw_f = wrench_f_sum / CONTROL_SUBSTEPS
        raw_t = wrench_t_sum / CONTROL_SUBSTEPS
        alpha_ft = MUJOCO_FT_EMA_ALPHA
        self._filtered_force = (1.0 - alpha_ft) * self._filtered_force + alpha_ft * raw_f
        self._filtered_torque = (1.0 - alpha_ft) * self._filtered_torque + alpha_ft * raw_t
        wrench_f = self._filtered_force.copy()
        wrench_t = self._filtered_torque.copy()
        force_norm = float(np.linalg.norm(wrench_f))

        self.control_step += 1
        self.sim_time_s = float(self.data.time) - self._t0
        contacts = self._compute_contacts()
        snap = self.dynamics_snapshot()
        ee_vel = snap["J"] @ snap["dq"]
        qfrc_act = self.data.qfrc_actuator[self.joint_qvel_idx].copy()

        step_out = {
            "step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": snap["q"],
            "dq": snap["dq"],
            "ee_pos": snap["ee_pos"],
            "ee_quat_wxyz": snap["ee_quat_wxyz"],
            "ee_vel": ee_vel,
            "cmd_torque": cmd,
            "applied_torque": clipped,
            "qfrc_actuator": qfrc_act,
            "actuator_force": snap["actuator_force"],
            "wrench_world": np.concatenate([wrench_f, wrench_t]),
            "force_norm_n": force_norm,
            "torque_sat_ratio": sat_ratio,
            "contacts": contacts,
            "newly_wiped": 0,
            "wiped_count": 0,
            "total_markers": 0,
            "gripper_width_m": snap["gripper_width_m"],
            "task_success": snap["task_success"],
        }
        return {"step_out": step_out, "snap": snap}

    def base_to_world(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.data.xmat[self.base_body_id].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.base_body_id]
        return T

    camera_calibration = _wrist_camera_calibration

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, dict[str, Any]]]:
        resolution = _validate_render_resolution(resolution)
        names = self.camera_names if camera_names is None else camera_names
        cal_kwargs = {"resolution": resolution} if resolution is not None else {}
        if not self.render_offscreen:
            return {}, {c: self.camera_calibration(c, **cal_kwargs) for c in names}
        renderer = _ensure_renderer(self, resolution or (self.image_width, self.image_height))
        vopt_rgb = mujoco.MjvOption()
        vopt_rgb.geomgroup[0] = 0
        vopt_rgb.geomgroup[5] = 0
        vopt_depth = mujoco.MjvOption()
        vopt_depth.geomgroup[0] = 0
        vopt_depth.geomgroup[5] = 1
        vopt_depth.sitegroup[:] = 0
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cals: dict[str, dict[str, Any]] = {}
        for name in names:
            out[name] = _render_rgbd(self, renderer, name, vopt_rgb, vopt_depth)
            cals[name] = self.camera_calibration(name, **cal_kwargs)
        return out, cals

    def export_robot_only_xml(self) -> str:
        """Strip ALL scene bodies/objects/fixtures/meshes; keep ONLY robot0 + gripper0 + cameras."""
        full_xml_str = self._env.sim.model.get_xml()
        root = ET.fromstring(full_xml_str)
        wb = root.find("worldbody")
        if wb is not None:
            for child in list(wb):
                cname = child.get("name", "")
                if child.tag == "body" and (cname.startswith("robot0") or cname.startswith("gripper0")):
                    continue
                if child.tag in ("light", "camera") and cname in self.camera_names:
                    continue
                wb.remove(child)
        for section_name in ("actuator", "sensor", "equality", "tendon", "contact"):
            sec = root.find(section_name)
            if sec is not None:
                for child in list(sec):
                    txt = ET.tostring(child, encoding="unicode")
                    if "robot0" not in txt and "gripper0" not in txt:
                        sec.remove(child)
        asset = root.find("asset")
        if asset is not None and wb is not None:
            used_meshes = {el.get("mesh") for el in wb.iter() if el.get("mesh")}
            used_mats = {el.get("material") for el in wb.iter() if el.get("material")}
            used_texs: set[str] = set()
            for child in list(asset):
                if child.tag == "material" and child.get("name") in used_mats and child.get("texture"):
                    used_texs.add(child.get("texture") or "")
            for child in list(asset):
                cname = child.get("name", "")
                if child.tag == "mesh" and cname not in used_meshes:
                    asset.remove(child)
                elif child.tag == "material" and cname not in used_mats:
                    asset.remove(child)
                elif child.tag == "texture" and cname not in used_texs:
                    asset.remove(child)
        xml_str = ET.tostring(root, encoding="unicode")
        # Loud verification: robot-only MJCF must contain zero scene DoFs.
        _m = mujoco.MjModel.from_xml_string(xml_str)
        assert _m.nq == 9 and _m.nu == 9, f"Robot-only MJCF leaked non-robot DoFs: nq={_m.nq}, nu={_m.nu}"
        return xml_str

    def init_metadata(self) -> dict[str, Any]:
        try:
            from _mujoco_support import extract_static_support_cuboids_world
        except ImportError:
            from eta_runtime.control_v1._mujoco_support import extract_static_support_cuboids_world

        self._robot_only_xml = self.export_robot_only_xml()
        self._ik_model: mujoco.MjModel | None = None
        self._ik_ee_site_id: int = -1
        return {
            "task_name": self.task_name,
            "task_language": self.task_language,
            "bddl_text": self.bddl_text,
            "task_checker_source": _build_libero_task_checker_source(self._env),
            "use_init_states": bool(getattr(self, "use_init_states", True)),
            "init_state_index": getattr(self, "init_state_index", None),
            "camera_names": self.camera_names,
            "q_home": self.q_home,
            "base_body": self.robot.robot_model.root_body,
            "base_to_world": self.base_to_world(),
            "joint_names": list(self.robot.robot_model.joints),
            "joint_limits_rad": self.model.jnt_range[self.joint_ids].copy(),
            "torque_limits_nm": self.torque_limits.tolist(),
            "cameras": {c: self.camera_calibration(c) for c in self.camera_names},
            "robot_only_xml": self._robot_only_xml,
            "has_table": bool(self._table_geom_ids),
            "static_support_cuboids_world": extract_static_support_cuboids_world(
                self.model,
                self.data,
                base_body_id=int(self.base_body_id),
            ),
            "snap": self.dynamics_snapshot(),
        }

    def _ensure_ik_model(self) -> None:
        if self._ik_model is None:
            self._ik_model = mujoco.MjModel.from_xml_string(self._robot_only_xml)
            self._ik_ee_site_id = int(
                mujoco.mj_name2id(self._ik_model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
            )

    solve_ik = _solve_nullspace_ik

    compute_fk = panda_site_fk

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._renderer_size = None
        try:
            self._wrapper.close()
        except Exception:
            pass


def main() -> None:
    def make_session(req: dict[str, Any]) -> _LiberoSimSession:
        return _LiberoSimSession(
            suite_name=str(req["suite_name"]),
            task_id=int(req["task_id"]),
            seed=int(req["seed"]),
            render_offscreen=bool(req.get("render_offscreen", True)),
            image_width=int(req.get("image_width", 320)),
            image_height=int(req.get("image_height", 240)),
            camera_names=req.get("camera_names"),
            use_init_states=bool(req.get("use_init_states", True)),
        )

    run_torque_worker(sys.stdin.buffer, _PROTO_OUT, make_session)


if __name__ == "__main__":
    main()
