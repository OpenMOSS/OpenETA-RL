"""Physical fixture targets, clearance checks, and appliance state updates."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Collection, Iterable
from itertools import product
from typing import Any

import mujoco
import numpy as np

__all__ = (
    "BLENDER_OVERHEAD_XY_MARGIN_M", "BLENDER_OVERHEAD_MIN_CLEARANCE_M",
    "BLENDER_OVERHEAD_UNDERSIDE_BELOW_TOL_M", "STAND_MIXER_OBJ_MAX_WIDTH_M",
    "STAND_MIXER_OBJ_OVERHEAD_XY_MARGIN_M", "STAND_MIXER_OBJ_MIN_CLEARANCE_M", "KETTLE_TARGET_TASKS",
    "KETTLE_ROBOT_COLLISION_TOL_M", "DEFAULT_PROBLEMATIC_BLENDER_LID_STYLES",
    "CLOSE_BLENDER_LID_SLOPED_STYLES", "CLOSE_BLENDER_LID_HANDLE_MAX_WIDTH_M",
    "CLOSE_BLENDER_LID_HANDLE_MIN_PROTRUSION_M", "ADJUST_WATER_TEMP_HOT_MIN_REAR_GAP_M",
    "ADJUST_WATER_TEMP_HOT_REAR_OFFSET_M", "STATIONARY_FIXTURE_SPAWN_GATE_TASKS", "STOVE_KNOB_GATE_TASKS",
    "_is_stove_knob_gate_task", "_humanize_stove_dial_label", "_resolve_stove_fixture", "_resolve_joint_id",
    "_resolve_stove_knob_anchor_and_axis", "_extract_stove_dial_layout", "_should_gate_fixture_spawn",
    "_resolve_mujoco_target_pos", "_resolve_joint_anchor_pos", "_resolve_toaster_slide_front",
    "_find_fixture_target_pos", "_resolve_generic_fixture_pos", "_task_referenced_fixture_attrs",
    "_collect_fixture_target_positions", "_problematic_blender_lid_styles", "_geom_world_aabb",
    "_is_free_joint_body", "_collect_body_subtree_ids", "_collect_body_subtree_aabb",
    "_min_projected_width_m", "_has_overhead_clearance", "_has_blender_overhead_clearance",
    "_check_close_blender_lid_graspable", "_resolve_door_arc_refs", "_read_handle_pos",
    "_geom_proj_interval", "_check_pickplace_stand_mixer_obj_gate", "_kettle_ik_collision_free",
    "_scene_ik_collision_free", "_resolve_sink_rear_refs", "_check_adjust_water_temp_hot_rear_clear",
    "_check_pickplace_drawer_to_counter_clear", "_fix_toaster_oven_state", "_fix_microwave_state",
    "_patch_blender001_lid_xml_root", "_install_blender001_lid_xml_fix", "_refresh_blender_lid_interlock",
    "_install_appliance_update_fixes", "_install_robocasa_mjcf_tempdir_fix",
)

BLENDER_OVERHEAD_XY_MARGIN_M = 0.08
BLENDER_OVERHEAD_MIN_CLEARANCE_M = 0.10
BLENDER_LID_OVERHEAD_XY_MARGIN_M = 0.12
BLENDER_LID_OVERHEAD_MIN_CLEARANCE_M = 0.20
BLENDER_OVERHEAD_UNDERSIDE_BELOW_TOL_M = 0.10
STAND_MIXER_OBJ_MAX_WIDTH_M = 0.076
STAND_MIXER_OBJ_OVERHEAD_XY_MARGIN_M = 0.01
STAND_MIXER_OBJ_MIN_CLEARANCE_M = 0.14
KETTLE_TARGET_TASKS: tuple[str, ...] = (
    "openelectrickettlelid", "closeelectrickettlelid", "turnonelectrickettle",
)
KETTLE_ROBOT_COLLISION_TOL_M = -0.002
DEFAULT_PROBLEMATIC_BLENDER_LID_STYLES: tuple[int, ...] = (13, 29, 31)
CLOSE_BLENDER_LID_SLOPED_STYLES: frozenset[int] = frozenset({30, 33, 34})
CLOSE_BLENDER_LID_HANDLE_MAX_WIDTH_M = 0.068
CLOSE_BLENDER_LID_HANDLE_MIN_PROTRUSION_M = 0.010
ADJUST_WATER_TEMP_HOT_MIN_REAR_GAP_M = 0.050
ADJUST_WATER_TEMP_HOT_REAR_OFFSET_M = 0.030


DOOR_ARC_TASKS = frozenset({"openmicrowave", "closemicrowave", "opentoasterovendoor", "closetoasterovendoor"})
STATIONARY_FIXTURE_SPAWN_GATE_TASKS = ("turnonsinkfaucet", "turnoffsinkfaucet", *sorted(DOOR_ARC_TASKS))


STOVE_KNOB_GATE_TASKS: tuple[str, ...] = (
    "turnonstove", "turnoffstove", "lowerheat",
)

def _is_stove_knob_gate_task(task_name: str) -> bool:
    return str(task_name).strip().lower() in STOVE_KNOB_GATE_TASKS


def _humanize_stove_dial_label(raw_label: str) -> str:
    txt = str(raw_label or "").strip().lower().replace("_", " ").replace("-", " ")
    tokens = [tok for tok in txt.split() if tok not in ("knob", "dial", "joint")]
    joined = " ".join(tokens)
    if "timer" in tokens or "time" in tokens:
        return "oven timer"
    if "temp" in tokens or "temperature" in tokens:
        return "oven temp"
    return joined


def _resolve_stove_fixture(env: Any) -> Any | None:
    if env is None:
        return None
    for attr in ("stove", "fxtr"):
        fx = getattr(env, attr, None)
        if fx is not None and isinstance(getattr(fx, "knob_joints", None), dict):
            return fx
    return getattr(env, "stove", None) or getattr(env, "fxtr", None)


def _resolve_joint_id(model: mujoco.MjModel, joint_ref: Any) -> int:
    if joint_ref is None:
        return -1
    jname = str(joint_ref.get("name") if hasattr(joint_ref, "get") else joint_ref).strip()
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)) if jname else -1


def _resolve_stove_knob_anchor_and_axis(
    env: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    knob_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray, set[int]] | None:
    """Resolve a knob's grasp center, outward axis, and body subtree."""
    if knob_key is None:
        knob_key = getattr(env, "knob", None)
    if not isinstance(knob_key, str) or not knob_key.strip():
        return None
    knob_key = knob_key.strip()
    seen_ids: set[int] = set()
    for attr in ("stove", "fxtr"):
        fx = getattr(env, attr, None)
        if fx is None or id(fx) in seen_ids:
            continue
        seen_ids.add(id(fx))
        knob_joints = getattr(fx, "knob_joints", None)
        if not isinstance(knob_joints, dict) or knob_key not in knob_joints:
            continue
        jid = _resolve_joint_id(model, knob_joints[knob_key])
        if jid < 0:
            continue
        p_knob = np.asarray(data.xanchor[jid], dtype=np.float64).copy()
        axis_raw = np.asarray(data.xaxis[jid], dtype=np.float64).copy()
        norm = float(np.linalg.norm(axis_raw))
        if norm < 1e-8 or not (np.all(np.isfinite(p_knob)) and np.all(np.isfinite(axis_raw))):
            continue
        axis_out = axis_raw / norm
        bodies = _collect_body_subtree_ids(model, int(model.jnt_bodyid[jid]))
        gids = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        centers = (data.geom_xpos[gid] for gid in gids if int(model.geom_bodyid[gid]) in bodies)
        return max(centers, key=lambda p: p @ axis_out, default=p_knob).copy(), axis_out, bodies
    return None


def _extract_stove_dial_layout(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, task_name: str,
) -> list[str]:
    """Return left-to-right physical dial labels facing the stove (incl. oven timer/temp)."""
    if not (_is_stove_knob_gate_task(task_name) or str(task_name).strip().lower() == "fryingpanadjustment"):
        return []
    if (fx := _resolve_stove_fixture(env)) is None:
        return []

    mujoco.mj_kinematics(model, data)
    dials: list[tuple[int, str]] = []
    seen_jids: set[int] = set()

    def register(jid: int, raw_label: str) -> None:
        if label := _humanize_stove_dial_label(raw_label):
            seen_jids.add(jid)
            dials.append((jid, label))

    knob_joints = getattr(fx, "knob_joints", None)
    if isinstance(knob_joints, dict):
        for knob_key, joint_ref in knob_joints.items():
            jid = _resolve_joint_id(model, joint_ref)
            if jid >= 0 and jid not in seen_jids:
                register(jid, str(knob_key))

    fx_name = str(getattr(fx, "name", "") or "").strip()
    naming_prefix = str(getattr(fx, "naming_prefix", "") or "").strip()
    prefixes = tuple(p for p in (naming_prefix, f"{fx_name}_" if fx_name else "") if p)
    fx_joints_set = {
        str(j.get("name") if hasattr(j, "get") else j).strip()
        for j in (getattr(fx, "joints", None) or ())
        if j is not None
    }
    skip_tokens = ("door", "rack", "drawer", "lid", "tray", "hinge")
    dial_tokens = ("knob", "dial", "timer", "time", "temp")

    for jid in range(int(model.njnt)):
        if jid in seen_jids or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        prefix = next((p for p in prefixes if jname.startswith(p)), "")
        if not jname or (jname not in fx_joints_set and not prefix):
            continue
        suffix = jname[len(prefix):]
        low = suffix.lower()
        if not any(tok in low for tok in skip_tokens) and any(tok in low for tok in dial_tokens):
            register(jid, suffix)

    if not dials:
        return []

    right_world: np.ndarray | None = None
    if fx_name:
        for body_name in (f"{fx_name}_main", fx_name):
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
            if bid >= 0:
                cand = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)[:, 0].copy()
                cand[2] = 0.0
                if (nrm := float(np.linalg.norm(cand))) > 1e-6:
                    right_world = cand / nrm
                break
    if right_world is None:
        rot_attr = getattr(fx, "rot", None)
        if isinstance(rot_attr, (int, float)) and math.isfinite(float(rot_attr)):
            right_world = np.array(
                [math.cos(float(rot_attr)), math.sin(float(rot_attr)), 0.0], dtype=np.float64
            )
    if right_world is None:
        for jid, _ in dials:
            ax = np.asarray(data.xaxis[jid], dtype=np.float64)
            if abs(float(ax[2])) <= 0.7:
                view_dir = np.array([-float(ax[0]), -float(ax[1]), 0.0], dtype=np.float64)
                if (nrm := float(np.linalg.norm(view_dir))) > 1e-6:
                    view_dir /= nrm
                    right_cand = np.cross(view_dir, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                    if (rn := float(np.linalg.norm(right_cand))) > 1e-6:
                        right_world = right_cand / rn
                        break
    if right_world is None:
        right_world = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    fwd_world = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), right_world)
    dials.sort(
        key=lambda item: (
            round(float(np.dot(data.xanchor[item[0]], right_world)), 5),
            -round(float(data.xanchor[item[0]][2]), 5),
            round(float(np.dot(data.xanchor[item[0]], fwd_world)), 5),
            item[1],
        )
    )
    return [label for _, label in dials]


def _should_gate_fixture_spawn(task_name: str) -> bool:
    return str(task_name).strip().lower() in STATIONARY_FIXTURE_SPAWN_GATE_TASKS


def _target_ref(model: mujoco.MjModel, name: str) -> tuple[str, int] | None:
    if name:
        for kind, obj in (("geom", mujoco.mjtObj.mjOBJ_GEOM), ("body", mujoco.mjtObj.mjOBJ_BODY),
                          ("site", mujoco.mjtObj.mjOBJ_SITE)):
            if (idx := mujoco.mj_name2id(model, obj, name)) >= 0:
                return kind, int(idx)
    return None


def _resolve_mujoco_target_pos(
    model: mujoco.MjModel, data: mujoco.MjData, name: str,
) -> np.ndarray | None:
    """Resolve an exact MuJoCo geom, body, or site world XYZ by name."""
    ref = _target_ref(model, name)
    return _read_handle_pos(data, *ref) if ref is not None else None


def _first_target_pos(model: mujoco.MjModel, data: mujoco.MjData, names: Iterable[str]) -> np.ndarray | None:
    for name in names:
        if (pos := _resolve_mujoco_target_pos(model, data, name)) is not None:
            return pos
    return None


def _fixture_position(fx: Any) -> np.ndarray | None:
    if (pos := getattr(fx, "pos", None)) is not None:
        arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        if arr.size == 3 and np.all(np.isfinite(arr)):
            return arr.copy()
    return None


def _resolve_joint_anchor_pos(
    model: mujoco.MjModel, data: mujoco.MjData, joint_ref: Any,
) -> np.ndarray | None:
    jid = _resolve_joint_id(model, joint_ref)
    if jid >= 0:
        return np.asarray(data.xanchor[jid], dtype=np.float64).copy()
    return None


def _resolve_toaster_slide_front(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str,
) -> np.ndarray | None:
    jid = _resolve_joint_id(model, joint_name)
    if jid < 0:
        return None
    bid = int(model.jnt_bodyid[jid])
    axis = data.xaxis[jid] * (-1.0 if model.jnt_range[jid, 0] < 0 else 1.0)
    front = float("-inf")
    target = data.xpos[bid].copy()
    geom_start = int(model.body_geomadr[bid])
    for gid in range(geom_start, geom_start + int(model.body_geomnum[bid])):
        if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
            continue
        _, edge = _geom_proj_interval(model, data, gid, axis)
        if edge > front:
            center = data.geom_xpos[gid]
            target = center + (edge - float(center @ axis)) * axis
            front = edge
    return target


def _find_fixture_target_pos(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, task_name: str,
) -> np.ndarray | None:
    """Locate the exact handle/lever actuation point for stationary fixture gating."""
    low = str(task_name).strip().lower()
    if low in DOOR_ARC_TASKS:
        refs = _resolve_door_arc_refs(env, model, toaster_oven="toasteroven" in low)
        if refs is None:
            return None
        mujoco.mj_kinematics(model, data)
        return _read_handle_pos(data, refs[1], refs[2])
    sink_fx = getattr(env, "sink", None)
    main_fx = getattr(env, "fxtr", None)
    is_sink = "sink" in low or (sink_fx is not None and main_fx is None)
    fx = sink_fx if is_sink else main_fx
    if fx is None:
        return None

    mujoco.mj_kinematics(model, data)

    if is_sink:
        # Exact sink flow-lever joint anchor via declared fx.handle_joint only (fail closed if absent).
        return _resolve_joint_anchor_pos(model, data, getattr(fx, "handle_joint", None))

    # Exact microwave/fixture handle via declared fx.handle_name only (geom/body/site).
    handle_name = getattr(fx, "handle_name", None)
    if isinstance(handle_name, str):
        return _resolve_mujoco_target_pos(model, data, handle_name.strip())
    return None


_TASK_TARGET_SUFFIXES = {
    "turnonmicrowave": "start_button",
    "turnoffmicrowave": "stop_button",
    "openelectrickettlelid": "button_lid_main",
    "closeelectrickettlelid": "lid_main",
    "turnonelectrickettle": "switch_main",
    "turnonblender": "power_button_main",
}


def _fixture_names(fx: Any) -> tuple[str, str]:
    name = str(getattr(fx, "name", "") or "").strip()
    prefix = str(getattr(fx, "naming_prefix", "") or "").strip()
    return name, prefix or (f"{name}_" if name else "")


def _resolve_generic_fixture_pos(
    model: mujoco.MjModel, data: mujoco.MjData, fx: Any, *, env: Any = None, is_sink: bool = False,
    task_name: str = "",
) -> np.ndarray | None:
    """Resolve world XYZ anchor for a task-referenced RoboCasa fixture/receptacle."""
    low = str(task_name).strip().lower()
    fx_name, naming_prefix = _fixture_names(fx)

    suffix = _TASK_TARGET_SUFFIXES.get(low)
    if suffix is not None:
        pos = _first_target_pos(model, data, (f"{naming_prefix}{suffix}", f"{fx_name}_{suffix}"))
        if pos is not None or low in ("turnonblender", "openelectrickettlelid"):
            return pos
    elif low in ("closestandmixerhead", "openstandmixerhead"):
        head_jid = _resolve_joint_id(model, (getattr(fx, "_joint_names", None) or {}).get("head"))
        if head_jid < 0:
            return None
        return _aabb_top_center(_collect_body_subtree_aabb(model, data, int(model.jnt_bodyid[head_jid])))
    elif low == "slidetoasterovenrack":
        receptacle = getattr(env, "chosen_toaster_receptacle", None)
        if receptacle in ("rack0", "rack1", "tray0", "tray1"):
            for prefix in (naming_prefix, f"{fx_name}_"):
                pos = _resolve_toaster_slide_front(model, data, f"{prefix}{receptacle}_joint")
                if pos is not None:
                    return pos
        return None
    elif low == "adjusttoasteroventemperature":
        joint_names = getattr(fx, "_joint_names", None)
        if isinstance(joint_names, dict):
            return _resolve_joint_anchor_pos(model, data, joint_names.get("temperature"))
        return None
    elif low == "turnontoasteroven":
        joint_names = getattr(fx, "_joint_names", None)
        time_jn = joint_names.get("time") if isinstance(joint_names, dict) else None
        pos = _resolve_joint_anchor_pos(model, data, time_jn)
        if pos is not None:
            return pos
    elif low == "turnontoaster":
        if not hasattr(fx, "_slot_pairs"):
            return None
        pinned = getattr(env, "_eta_toaster_target_pair", None)
        slot = pinned if pinned in fx._slot_pairs else next((sp for sp in fx._slot_pairs if fx.check_slot_contact(env, "obj", sp)), 0)
        jn = fx._joint_names.get(f"lever_{slot}")
        if (jid := _resolve_joint_id(model, jn)) < 0:
            return None
        bounds = _collect_body_subtree_aabb(model, data, int(model.jnt_bodyid[jid]))
        return 0.5 * (bounds[1] + bounds[2]) if bounds else _resolve_joint_anchor_pos(model, data, jn)
    elif low == "pickplacecountertotoasteroven":
        level = getattr(env, "rack_level", 0)
        chosen = getattr(env, "chosen_toaster_receptacle", None)
        for shelf in (chosen, f"rack{level}", "rack0", f"tray{level}", "tray0"):
            if shelf and (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{naming_prefix}{shelf}")) >= 0:
                return _aabb_top_center(_collect_body_subtree_aabb(model, data, bid))
        return None
    elif low == "pickplacecountertoblender":
        lid = getattr(env, "blender_lid", None) or getattr(fx, "blender_lid", None)
        return _aabb_top_center(_blender_bounds(model, data, fx, lid_name=_fixture_names(lid)[0], placement=True))

    if is_sink:
        if "spout" in low:
            jid = _resolve_joint_id(model, getattr(fx, "spout_joint", None))
            if jid < 0:
                jid = _resolve_joint_id(model, f"{naming_prefix}spout_joint")
            return data.xpos[model.jnt_bodyid[jid]].copy() if jid >= 0 else None
        if "faucet" in low or "water" in low:
            for j_attr in ("handle_joint", "spout_joint", "temp_joint"):
                pos = _resolve_joint_anchor_pos(model, data, getattr(fx, j_attr, None))
                if pos is not None:
                    return pos
        else:
            # PickPlace*Sink*: resolve sink basin before faucet handle_joint.
            if fx_name and (pos := _first_target_pos(model, data, (f"{fx_name}_main", fx_name))) is not None:
                return pos
            if (pos := _fixture_position(fx)) is not None:
                return pos

    if ("stove" in low or "heat" in low) and any(tok in low for tok in ("turnon", "turnoff", "lower")):
        knob_key = getattr(env, "knob", None) if env is not None else None
        knob_joints = getattr(fx, "knob_joints", None)
        if isinstance(knob_key, str) and isinstance(knob_joints, dict) and knob_key in knob_joints:
            pos = _resolve_joint_anchor_pos(model, data, knob_joints[knob_key])
            if pos is not None:
                return pos

    attr_order = ("button_name", "knob_name", "lever_name", "switch_name", "dial_name")
    if any(tok in low for tok in ("turnon", "turnoff", "start", "adjust", "lower")):
        attr_order += ("handle_name",)
    else:
        attr_order = ("handle_name",) + attr_order
    names = (val.strip() for attr in attr_order if isinstance(val := getattr(fx, attr, None), str))
    if (pos := _first_target_pos(model, data, names)) is not None:
        return pos
    if is_sink and (pos := _resolve_joint_anchor_pos(model, data, getattr(fx, "handle_joint", None))) is not None:
        return pos
    if naming_prefix and (pos := _resolve_mujoco_target_pos(model, data, f"{naming_prefix}door_handle_main")) is not None:
        return pos
    if fx_name and (pos := _first_target_pos(model, data, (f"{fx_name}_main", fx_name))) is not None:
        return pos
    return _fixture_position(fx)


def _task_referenced_fixture_attrs(task_name: str) -> tuple[str, ...]:
    """Return ONLY the fixture attributes on ``env`` actually referenced by ``task_name``."""
    low = str(task_name).strip().lower()
    attrs = ["fxtr"]
    if any(tok in low for tok in ("sink", "faucet", "spout", "water")):
        attrs.append("sink")
    if "stove" in low or "heat" in low:
        attrs.append("stove")
    if "microwave" in low:
        attrs.append("microwave")
    if "coffee" in low and "icedcoffee" not in low:
        attrs.append("coffee_machine")
    if "toaster" in low:
        attrs.append("toaster_oven" if "toasteroven" in low else "toaster")
    for token, names in (
        ("blender", ("blender",)), ("standmixer", ("stand_mixer",)),
        ("kettle", ("kettle", "electric_kettle")), ("cabinet", ("cab", "cabinet")), ("drawer", ("drawer",)),
    ):
        if token in low:
            attrs.extend(names)
    return tuple(attrs)


def _collect_fixture_target_positions(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, task_name: str,
) -> tuple[list[np.ndarray], bool]:
    """Collect world XYZ positions for task-referenced fixtures; returns ``(positions, missing_required)``."""
    if _should_gate_fixture_spawn(task_name):
        fx_pos = _find_fixture_target_pos(env, model, data, task_name)
        return ([], True) if fx_pos is None else ([fx_pos], False)

    mujoco.mj_kinematics(model, data)
    low = str(task_name).strip().lower()
    if low == "closeblenderlid":
        bl = getattr(env, "blender", None) or getattr(env, "fxtr", None)
        lid = getattr(env, "blender_lid", None) or getattr(bl, "blender_lid", None)
        if lid is None or not callable(closed_pos := getattr(bl, "get_lid_closed_pos", None)):
            return [], True
        prefix = getattr(lid, "naming_prefix", None) or f"{lid.name}_"
        handle = _resolve_mujoco_target_pos(model, data, f"{prefix}handle_main")
        if handle is None:
            return [], True
        return [handle, np.asarray(closed_pos(env), dtype=np.float64)], False

    if low == "startcoffeemachine":
        fx = getattr(env, "coffee_machine", None) or getattr(env, "fxtr", None)
        positions = [
            pos
            for button in getattr(fx, "_start_button_names", ())
            if (pos := _resolve_mujoco_target_pos(model, data, f"{fx.naming_prefix}{button}")) is not None
        ]
        return positions, not positions

    positions: list[np.ndarray] = []
    seen_ids: set[int] = set()
    sink_obj = getattr(env, "sink", None)
    for attr in _task_referenced_fixture_attrs(low):
        fx = getattr(env, attr, None)
        if fx is None or id(fx) in seen_ids:
            continue
        seen_ids.add(id(fx))
        fx_name = str(getattr(fx, "name", "") or "").lower()
        if "counter" in fx_name:
            continue
        pos = _resolve_generic_fixture_pos(
            model, data, fx, env=env, is_sink=(attr == "sink" or fx is sink_obj), task_name=task_name,
        )
        if pos is None:
            return [], True
        positions.append(pos)

    if low == "openblenderlid":
        bl_lid = getattr(env, "blender_lid", None) or getattr(getattr(env, "blender", None), "blender_lid", None)
        if bl_lid is not None and id(bl_lid) not in seen_ids:
            pos = _resolve_generic_fixture_pos(model, data, bl_lid, env=env, task_name=task_name)
            if pos is None:
                return [], True
            positions.append(pos)
    return positions, not positions and low in {
        "adjusttoasteroventemperature", "slidetoasterovenrack", "turnsinkspout", "turnonblender",
        "turnontoaster", "pickplacecountertotoasteroven", "pickplacecountertoblender",
        "openelectrickettlelid", "closestandmixerhead", "openstandmixerhead",
    }


def _problematic_blender_lid_styles() -> frozenset[int]:
    """Return upstream ``Kitchen.PROBLEMATIC_BLENDER_LID_STYLES`` (fallback ``(13, 29, 31)``)."""
    try:
        from robocasa.environments.kitchen.kitchen import Kitchen

        raw = getattr(Kitchen, "PROBLEMATIC_BLENDER_LID_STYLES", DEFAULT_PROBLEMATIC_BLENDER_LID_STYLES)
    except Exception:
        raw = DEFAULT_PROBLEMATIC_BLENDER_LID_STYLES
    return frozenset(int(s) for s in raw)


def _mesh_vertices(model: mujoco.MjModel, gid: int) -> np.ndarray | None:
    mid = int(model.geom_dataid[gid])
    if mid >= 0:
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        if vnum > 0:
            return np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
    return None


def _collision_geoms(model: mujoco.MjModel) -> list[int]:
    return np.flatnonzero(model.geom_contype | model.geom_conaffinity).tolist()


def _geom_names(model: mujoco.MjModel, gid: int, bid: int) -> tuple[str, str]:
    geom = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
    return geom.lower(), body.lower()


def _geom_bounds(model: mujoco.MjModel, data: mujoco.MjData, gids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    lows, highs = zip(*(_geom_world_aabb(model, data, gid) for gid in gids))
    return np.min(lows, axis=0), np.max(highs, axis=0)


def _geom_world_aabb(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame axis-aligned bounding box ``(lo, hi)`` for MuJoCo geom ``gid``."""
    gtype = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(model.geom_size[gid], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        ext = np.abs(mat) @ size
    elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        ext = float(size[0])
    elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
        r, h = float(size[0]), float(size[1])
        axis = mat[:, 2]
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            ext = np.abs(axis) * h + r
        else:
            ext = np.abs(axis) * h + r * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        ext = np.sqrt(np.sum((mat * size[None, :]) ** 2, axis=1))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH) and (verts := _mesh_vertices(model, gid)) is not None:
        wverts = verts @ mat.T + pos
        return wverts.min(axis=0), wverts.max(axis=0)
    else:
        ext = float(model.geom_rbound[gid])
    return pos - ext, pos + ext


def _is_free_joint_body(model: mujoco.MjModel, bid: int) -> bool:
    if bid <= 0 or (jnum := int(model.body_jntnum[bid])) <= 0:
        return False
    jadr = int(model.body_jntadr[bid])
    return any(int(t) == int(mujoco.mjtJoint.mjJNT_FREE) for t in model.jnt_type[jadr : jadr + jnum])


def _collect_body_subtree_ids(model: mujoco.MjModel, root_bid: int) -> set[int]:
    """Return ``root_bid`` and all descendant body IDs in ``model``."""
    body_ids: set[int] = {root_bid}
    for bid in range(1, int(model.nbody)):
        if int(model.body_parentid[bid]) in body_ids:
            body_ids.add(bid)
    return body_ids


def _collect_body_subtree_aabb(
    model: mujoco.MjModel, data: mujoco.MjData, root_bid: int
) -> tuple[list[int], np.ndarray, np.ndarray] | None:
    """Return ``(coll_gids, lo, hi)`` for collision geoms under ``root_bid`` subtree."""
    body_ids = _collect_body_subtree_ids(model, root_bid)
    gids = [gid for gid in _collision_geoms(model) if int(model.geom_bodyid[gid]) in body_ids]
    if not gids:
        return None
    lo_acc, hi_acc = _geom_bounds(model, data, gids)
    if np.all(np.isfinite(lo_acc)) and np.all(np.isfinite(hi_acc)):
        return gids, lo_acc, hi_acc
    return None


def _min_projected_width_m(
    model: mujoco.MjModel, data: mujoco.MjData, gids: list[int],
    extra_axes: list[np.ndarray] | tuple[np.ndarray, ...] = (),
) -> float:
    """Return minimum world XY projected width across 8 uniform directions plus ``extra_axes``."""
    axes = [
        np.array([math.cos(k * (math.pi / 8.0)), math.sin(k * (math.pi / 8.0)), 0.0], dtype=np.float64)
        for k in range(8)
    ]
    axes.extend(extra_axes)
    min_width = float("inf")
    for axis_u in axes:
        projs = [_geom_proj_interval(model, data, gid, axis_u) for gid in gids]
        min_width = min(min_width, max(p[1] for p in projs) - min(p[0] for p in projs))
    return min_width


def _has_overhead_clearance(
    model: mujoco.MjModel, data: mujoco.MjData, *, xy_lo: np.ndarray, xy_hi: np.ndarray, ref_top: float,
    xy_margin: float, min_clearance_m: float, min_lo_z: float, min_hi_z: float,
    exclude_gids: set[int] | frozenset[int] = frozenset(),
    skip_tokens: tuple[str, ...] = ("robot0", "gripper0", "mobilebase0"), ignore_free_joint: bool = False,
) -> bool:
    """Return True iff no static collision geom intrudes within ``min_clearance_m`` above ``ref_top``."""
    for gid in _collision_geoms(model):
        if gid in exclude_gids:
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        bid = int(model.geom_bodyid[gid])
        if ignore_free_joint and _is_free_joint_body(model, bid):
            continue
        gname_l, bname_l = _geom_names(model, gid, bid)
        if any(tok in gname_l or tok in bname_l for tok in skip_tokens):
            continue
        lo, hi = _geom_world_aabb(model, data, gid)
        if (
            lo[0] > xy_hi[0] + xy_margin or hi[0] < xy_lo[0] - xy_margin
            or lo[1] > xy_hi[1] + xy_margin or hi[1] < xy_lo[1] - xy_margin
            or hi[2] <= min_hi_z or lo[2] < min_lo_z
        ):
            continue
        if float(lo[2] - ref_top) < min_clearance_m:
            return False
    return True


def _aabb_top_center(bounds: tuple[list[int], np.ndarray, np.ndarray] | None) -> np.ndarray | None:
    if bounds is None:
        return None
    _, lo, hi = bounds
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2]])


def _blender_bounds(model: mujoco.MjModel, data: mujoco.MjData, fx: Any, *,
                    lid_name: str, placement: bool) -> tuple[list[int], np.ndarray, np.ndarray] | None:
    name, prefix = (part.lower() for part in _fixture_names(fx))
    excluded = (lid_name.lower(), "lid", "button") if placement else (lid_name,)
    for candidates in (_collision_geoms(model),) if placement else (_collision_geoms(model), range(model.ngeom)):
        gids, jar_gids = [], []
        for gid in candidates:
            gn, bn = _geom_names(model, gid, int(model.geom_bodyid[gid]))
            if any(token and (token in gn or token in bn) for token in excluded):
                continue
            if (name and (name in gn or name in bn)) or (prefix and (gn.startswith(prefix) or bn.startswith(prefix))):
                gids.append(gid)
                if placement and ("jar" in gn or "jar" in bn):
                    jar_gids.append(gid)
        if gids := jar_gids or gids:
            return gids, *_geom_bounds(model, data, gids)
    return None


def _has_blender_overhead_clearance(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, task_name: str
) -> bool:
    """Check vertical clearance above the lid or jar, including room for the placed object."""
    low = str(task_name).strip().lower()
    placement = low == "pickplacecountertoblender"
    ice_drop = low == "addicecubes"
    jar_drop = placement or ice_drop
    if not jar_drop and low not in ("openblenderlid", "closeblenderlid"):
        return True
    blender = getattr(env, "blender", None) or (getattr(env, "fxtr", None) if jar_drop else None)
    blender_lid = getattr(env, "blender_lid", None) or getattr(blender, "blender_lid", None)
    bl_name, lid_name = _fixture_names(blender)[0].lower(), _fixture_names(blender_lid)[0].lower()
    ref_fx = (blender_lid or blender) if low == "openblenderlid" else (blender or blender_lid)
    mujoco.mj_kinematics(model, data)
    exclude_lid = lid_name if jar_drop or (low == "closeblenderlid" and ref_fx is blender) else ""
    bounds = _blender_bounds(model, data, ref_fx, lid_name=exclude_lid, placement=jar_drop)
    if bounds is None:
        return not jar_drop
    _, ref_min, ref_max = bounds
    min_clearance_m = (
        BLENDER_OVERHEAD_MIN_CLEARANCE_M if jar_drop else BLENDER_LID_OVERHEAD_MIN_CLEARANCE_M
    )
    xy_margin_m = (
        BLENDER_OVERHEAD_XY_MARGIN_M if jar_drop else BLENDER_LID_OVERHEAD_XY_MARGIN_M
    )
    if placement:
        obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_main")
        if obj_bid < 0 or (obj_bounds := _collect_body_subtree_aabb(model, data, obj_bid)) is None:
            return False
        _, obj_lo, obj_hi = obj_bounds
        min_clearance_m = max(min_clearance_m, float(obj_hi[2] - obj_lo[2]) + 0.04)
    ref_top = float(ref_max[2])
    skip_tokens = ("robot0", "gripper0", "mobilebase0", "blender", "floor", "table", "counter") + tuple(
        tok for tok in (bl_name, lid_name) if tok
    )
    return _has_overhead_clearance(
        model, data, xy_lo=ref_min[:2], xy_hi=ref_max[:2], ref_top=ref_top,
        xy_margin=xy_margin_m, min_clearance_m=min_clearance_m,
        min_lo_z=ref_top - BLENDER_OVERHEAD_UNDERSIDE_BELOW_TOL_M, min_hi_z=ref_top - 0.02,
        skip_tokens=skip_tokens, ignore_free_joint=True,
    )


def _check_close_blender_lid_graspable(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, style_id: int,
) -> bool:
    """Require non-sloped style and a protruding (<= 6.8 cm, >= 1.0 cm) lid handle_main."""
    if style_id in CLOSE_BLENDER_LID_SLOPED_STYLES:
        return False
    bl_lid = getattr(env, "blender_lid", None) or getattr(getattr(env, "blender", None), "blender_lid", None)
    if bl_lid is None:
        return False
    lid_prefix = str(getattr(bl_lid, "naming_prefix", "") or "").strip().lower()
    lid_name = str(getattr(bl_lid, "name", "") or "").strip().lower()
    mujoco.mj_kinematics(model, data)
    h_gids: list[int] = []
    ring_gids: list[int] = []
    for gid in _collision_geoms(model):
        gn, bn = _geom_names(model, gid, int(model.geom_bodyid[gid]))
        if not (
            (lid_prefix and (gn.startswith(lid_prefix) or bn.startswith(lid_prefix)))
            or (lid_name and (lid_name in gn or lid_name in bn))
        ):
            continue
        if gn.endswith("handle_main") or bn.endswith("handle_main"):
            h_gids.append(gid)
        else:
            ring_gids.append(gid)
    if not h_gids or not ring_gids:
        return False
    protrusion = (
        max(_geom_world_aabb(model, data, g)[1][2] for g in h_gids)
        - max(_geom_world_aabb(model, data, g)[1][2] for g in ring_gids)
    )
    if protrusion < CLOSE_BLENDER_LID_HANDLE_MIN_PROTRUSION_M:
        return False
    extra_axes: list[np.ndarray] = []
    for gid in h_gids:
        mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        for col in (0, 1):
            norm = math.hypot(float(mat[0, col]), float(mat[1, col]))
            if norm > 1e-6:
                extra_axes.append(
                    np.array([float(mat[0, col]) / norm, float(mat[1, col]) / norm, 0.0], dtype=np.float64)
                )
    return _min_projected_width_m(model, data, h_gids, extra_axes) <= CLOSE_BLENDER_LID_HANDLE_MAX_WIDTH_M


def _resolve_door_arc_refs(
    env: Any, model: mujoco.MjModel, *, toaster_oven: bool = False,
) -> tuple[int, str, int, int, list[int], list[int]] | None:
    """Resolve the hinge, handle, door body and door/robot collision geom IDs."""
    fxtr = getattr(env, "fxtr", None)
    fx = (getattr(env, "toaster_oven", None) or fxtr) if toaster_oven else (fxtr or getattr(env, "microwave", None))
    if fx is None:
        return None
    fx_name, naming_prefix = _fixture_names(fx)

    joint_cands: list[Any] = []
    if toaster_oven:
        joint_names = getattr(fx, "_joint_names", None)
        if isinstance(joint_names, dict):
            joint_cands.append(joint_names.get("door"))
    else:
        door_jnames = getattr(fx, "door_joint_names", None)
        if isinstance(door_jnames, (list, tuple)):
            joint_cands.extend(door_jnames)
        elif isinstance(door_jnames, str) and door_jnames.strip():
            joint_cands.append(door_jnames.strip())
        fx_joints = getattr(fx, "joints", None)
        if isinstance(fx_joints, (list, tuple)):
            for jref in fx_joints:
                jn = str(jref.get("name") if hasattr(jref, "get") else jref).strip()
                if jn and any(tok in jn.lower() for tok in ("microjoint", "door", "hinge")):
                    joint_cands.append(jn)
    joint_suffix = "door_joint" if toaster_oven else "microjoint"
    if naming_prefix:
        joint_cands.append(f"{naming_prefix}{joint_suffix}")
    if fx_name:
        joint_cands.append(f"{fx_name}_{joint_suffix}")

    for cand in joint_cands:
        hinge_jid = _resolve_joint_id(model, cand)
        if hinge_jid >= 0 and model.jnt_type[hinge_jid] == mujoco.mjtJoint.mjJNT_HINGE:
            lo, hi = model.jnt_range[hinge_jid]
            if float(hi) > float(lo) + 1e-6:
                break
    else:
        return None

    door_root_bid = int(model.jnt_bodyid[hinge_jid])
    door_body_ids = _collect_body_subtree_ids(model, door_root_bid)
    handle_cands: list[str] = []
    hname_attr = getattr(fx, "handle_name", None)
    if isinstance(hname_attr, str) and hname_attr.strip():
        handle_cands.append(hname_attr.strip())
    if naming_prefix:
        handle_cands.append(f"{naming_prefix}door_handle_main")
    if fx_name:
        handle_cands.append(f"{fx_name}_door_handle_main")

    for name in handle_cands:
        if (ref := _target_ref(model, name)) is not None:
            handle_kind, handle_id = ref
            handle_bid = int(model.geom_bodyid[handle_id] if handle_kind == "geom" else
                             model.site_bodyid[handle_id] if handle_kind == "site" else handle_id)
            if handle_bid in door_body_ids and (handle_kind != "body" or handle_bid != door_root_bid):
                break
    else:
        return None

    door_gids: list[int] = []
    robot_gids: list[int] = []
    for gid in _collision_geoms(model):
        bid = int(model.geom_bodyid[gid])
        gname_l, bname_l = _geom_names(model, gid, bid)
        if bid in door_body_ids:
            is_handle = handle_kind == "geom" and gid == handle_id or handle_kind == "body" and bid == handle_id
            if not is_handle and "handle" not in gname_l:
                door_gids.append(gid)
        elif any(tok in gname_l or tok in bname_l for tok in ("mobilebase0", "robot0", "gripper0")):
            if "finger" not in gname_l and "finger" not in bname_l:
                robot_gids.append(gid)

    return hinge_jid, handle_kind, handle_id, door_root_bid, door_gids, robot_gids


def _read_handle_pos(data: mujoco.MjData, handle_kind: str, handle_id: int) -> np.ndarray:
    if handle_kind == "geom":
        return np.asarray(data.geom_xpos[handle_id], dtype=np.float64).copy()
    if handle_kind == "body":
        return np.asarray(data.xpos[handle_id], dtype=np.float64).copy()
    return np.asarray(data.site_xpos[handle_id], dtype=np.float64).copy()


def _geom_proj_interval(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int, axis_u: np.ndarray,
) -> tuple[float, float]:
    """Return world-frame ``(min_proj, max_proj)`` of geom ``gid`` along unit vector ``axis_u``."""
    gtype = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(model.geom_size[gid], dtype=np.float64)
    center = float(np.dot(pos, axis_u))
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        r = float(np.sum(np.abs(axis_u @ mat) * size))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r = float(size[0]) + float(size[1]) * abs(float(np.dot(axis_u, mat[:, 2])))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        ca = float(np.dot(axis_u, mat[:, 2]))
        r = float(size[1]) * abs(ca) + float(size[0]) * math.sqrt(max(0.0, 1.0 - ca * ca))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        r = float(np.linalg.norm((axis_u @ mat) * size))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH) and (verts := _mesh_vertices(model, gid)) is not None:
        proj = (verts @ mat.T + pos) @ axis_u
        return float(proj.min()), float(proj.max())
    else:
        r = float(model.geom_rbound[gid])
    return center - r, center + r


def _check_pickplace_stand_mixer_obj_gate(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Enforce yaw-invariant <= 7.6 cm graspable width and >= 14 cm overhead clearance on ``obj_main``."""
    mujoco.mj_kinematics(model, data)
    obj_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_main"))
    subtree = _collect_body_subtree_aabb(model, data, obj_bid) if obj_bid >= 0 else None
    if subtree is None:
        return True
    obj_gids, obj_lo, obj_hi = subtree
    if _min_projected_width_m(model, data, obj_gids) > STAND_MIXER_OBJ_MAX_WIDTH_M:
        return False
    return _has_overhead_clearance(
        model, data, xy_lo=obj_lo[:2], xy_hi=obj_hi[:2], ref_top=float(obj_hi[2]),
        xy_margin=STAND_MIXER_OBJ_OVERHEAD_XY_MARGIN_M, min_clearance_m=STAND_MIXER_OBJ_MIN_CLEARANCE_M,
        min_lo_z=float(obj_lo[2]) - 0.005, min_hi_z=float(obj_hi[2]), exclude_gids=set(obj_gids),
    )


def _kettle_ik_collision_free(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, *, joint_qpos_idx: np.ndarray, q_sol: np.ndarray,
) -> bool:
    """Verify in an isolated ``MjData`` copy that ``q_sol`` has no robot vs non-kettle collision."""
    names = [_fixture_names(getattr(env, attr, None)) for attr in ("electric_kettle", "kettle", "fxtr")]
    return _scene_ik_collision_free(
        model, data, joint_qpos_idx=joint_qpos_idx, q_sol=q_sol, tolerance=KETTLE_ROBOT_COLLISION_TOL_M,
        excluded_tokens={"kettle", *(name.lower() for name, _ in names if name)},
        excluded_prefixes=tuple(prefix.lower() for _, prefix in names if prefix),
    )


def _scene_geom_groups(
    model: mujoco.MjModel, *, excluded_bodies: Collection[int] = (),
    excluded_tokens: Collection[str] = (), excluded_prefixes: Collection[str] = (), excluded_names: Collection[str] = (),
) -> tuple[list[int], list[int]]:
    robot_gids: list[int] = []
    scene_gids: list[int] = []
    for gid in _collision_geoms(model):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        bid = int(model.geom_bodyid[gid])
        gname_l, bname_l = _geom_names(model, gid, bid)
        if any(tok in gname_l or tok in bname_l for tok in ("mobilebase0", "robot0", "gripper0")):
            if "finger" not in gname_l and "finger" not in bname_l:
                robot_gids.append(gid)
        elif not (
            bid in excluded_bodies or gname_l in excluded_names or bname_l in excluded_names
            or any(tok in gname_l or tok in bname_l for tok in excluded_tokens)
            or any(gname_l.startswith(pfx) or bname_l.startswith(pfx) for pfx in excluded_prefixes)
        ):
            scene_gids.append(gid)
    return robot_gids, scene_gids


def _geoms_penetrate(
    model: mujoco.MjModel, data: mujoco.MjData, moving_gids: Iterable[int], scene_gids: Iterable[int], tolerance: float,
) -> bool:
    return any(
        mujoco.mj_geomDistance(model, data, a, b, 0.05, None) < tolerance
        for a, b in product(moving_gids, scene_gids)
        if (model.geom_contype[a] & model.geom_conaffinity[b])
        or (model.geom_contype[b] & model.geom_conaffinity[a])
    )


def _hinge_scene_geoms(
    model: mujoco.MjModel, data: mujoco.MjData, fx: Any, body_ids: set[int], moving: list[int],
    tolerance: float, *, static_only: bool = False, spare_static_only: bool = False,
) -> tuple[list[int], dict[str, Collection]]:
    name, prefix = (part.lower() for part in _fixture_names(fx))
    exclusions: dict[str, Collection] = {
        "excluded_bodies": body_ids, "excluded_names": (name,) if name else (),
        "excluded_prefixes": tuple(p for p in (prefix, f"{name}_" if name else "") if p),
    }
    _, scene = _scene_geom_groups(model, **exclusions)
    static = model.body_weldid[model.geom_bodyid] == 0
    if static_only:
        return [gid for gid in scene if static[gid]], exclusions
    # This probe is at the closed endpoint. Spare contacts that are already present here.
    return [gid for gid in scene if (spare_static_only and not static[gid])
            or not _geoms_penetrate(model, data, moving, (gid,), tolerance)], exclusions


def _fixture_hinge_probe(model: mujoco.MjModel, data: mujoco.MjData, jid: int) -> tuple[mujoco.MjData, float, float]:
    j_lo, j_hi = map(float, model.jnt_range[jid])
    closed, opened = (j_lo, j_hi) if j_lo >= 0 else (j_hi, j_lo)
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qpos[model.jnt_qposadr[jid]] = closed
    mujoco.mj_kinematics(model, probe)
    mujoco.mj_comPos(model, probe)
    return probe, closed, opened - closed


def _scene_ik_collision_free(
    model: mujoco.MjModel, data: mujoco.MjData, *, joint_qpos_idx: np.ndarray, q_sol: np.ndarray,
    tolerance: float = 0.0, **exclusions: Collection,
) -> bool:
    robot_gids, scene_gids = _scene_geom_groups(model, **exclusions)

    if not robot_gids:
        return True

    d_chk = mujoco.MjData(model)
    d_chk.qpos[:] = data.qpos[:]
    d_chk.qpos[joint_qpos_idx] = q_sol
    mujoco.mj_kinematics(model, d_chk)
    mujoco.mj_comPos(model, d_chk)
    if scene_gids and _geoms_penetrate(model, d_chk, robot_gids, scene_gids, tolerance):
        return False
    mujoco.mj_collision(model, d_chk)
    robot_set = set(robot_gids)
    return not any(
        d_chk.contact[i].dist < tolerance
        and int(d_chk.contact[i].geom1) in robot_set
        and int(d_chk.contact[i].geom2) in robot_set
        for i in range(int(d_chk.ncon))
    )


def _resolve_sink_rear_refs(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData,
) -> tuple[int, str, str, list[int], np.ndarray] | None:
    """Resolve ``(sink_bid, pfx_l, fx_name_l, handle_gids, handle_center)`` for sink rear gate."""
    sink = getattr(env, "sink", None)
    if sink is None:
        return None
    fx_name, pfx = _fixture_names(sink)
    if not pfx or (sink_bid := int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}main"))) < 0:
        return None
    handle_name = f"{pfx}handle_main"
    h_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, handle_name))
    h_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, handle_name))
    handle_gids: list[int] = []
    if h_bid >= 0:
        handle_gids = [gid for gid in _collision_geoms(model) if int(model.geom_bodyid[gid]) == h_bid]
        if not handle_gids:
            handle_gids = np.flatnonzero(model.geom_bodyid == h_bid).tolist()
    if h_gid >= 0 and h_gid not in handle_gids:
        handle_gids.append(h_gid)
    if not handle_gids:
        return None
    if h_gid >= 0 or len(handle_gids) == 1:
        center_gid = h_gid if h_gid >= 0 else handle_gids[0]
        handle_center = np.asarray(data.geom_xpos[center_gid], dtype=np.float64).copy()
    else:
        lo_h, hi_h = _geom_bounds(model, data, handle_gids)
        handle_center = 0.5 * (lo_h + hi_h)
    return sink_bid, pfx.lower(), fx_name.lower(), handle_gids, handle_center


def _check_adjust_water_temp_hot_rear_clear(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData,
) -> bool:
    """For ``AdjustWaterTemperature`` ``target='hot'``, require >= 5.0 cm behind ``handle_main``."""
    if str(getattr(env, "target_temp_state", "") or "").lower() != "hot":
        return True
    mujoco.mj_kinematics(model, data)
    refs = _resolve_sink_rear_refs(env, model, data)
    if refs is None:
        return True
    sink_bid, pfx_l, fx_name_l, handle_gids, _ = refs

    R_sink = np.asarray(data.xmat[sink_bid], dtype=np.float64).reshape(3, 3)
    u_right = R_sink[:, 0]
    u_rear = R_sink[:, 1]
    n_right = float(np.linalg.norm(u_right))
    n_rear = float(np.linalg.norm(u_rear))
    if n_right < 1e-6 or n_rear < 1e-6:
        return True
    u_right = u_right / n_right
    u_rear = u_rear / n_rear

    h_r0, h_r1 = float("inf"), float("-inf")
    h_x0, h_x1 = float("inf"), float("-inf")
    h_z0, h_z1 = float("inf"), float("-inf")
    for gid in handle_gids:
        r0, r1 = _geom_proj_interval(model, data, gid, u_rear)
        x0, x1 = _geom_proj_interval(model, data, gid, u_right)
        lo_h, hi_h = _geom_world_aabb(model, data, gid)
        h_r0, h_r1 = min(h_r0, r0), max(h_r1, r1)
        h_x0, h_x1 = min(h_x0, x0), max(h_x1, x1)
        h_z0, h_z1 = min(h_z0, float(lo_h[2])), max(h_z1, float(hi_h[2]))

    handle_gid_set = set(handle_gids)
    skip_tokens = ("robot0", "gripper0", "mobilebase0", "sink", "counter")
    for gid in _collision_geoms(model):
        if gid in handle_gid_set:
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        gname_l, bname_l = _geom_names(model, gid, int(model.geom_bodyid[gid]))
        if any(tok in gname_l or tok in bname_l for tok in skip_tokens):
            continue
        if pfx_l and (gname_l.startswith(pfx_l) or bname_l.startswith(pfx_l)):
            continue
        if fx_name_l and (fx_name_l in gname_l or fx_name_l in bname_l):
            continue

        g_x0, g_x1 = _geom_proj_interval(model, data, gid, u_right)
        if g_x1 < h_x0 - 0.04 or g_x0 > h_x1 + 0.04:
            continue
        lo_g, hi_g = _geom_world_aabb(model, data, gid)
        if float(hi_g[2]) < h_z0 or float(lo_g[2]) > h_z1 + 0.04:
            continue
        g_r0, _ = _geom_proj_interval(model, data, gid, u_rear)
        if g_r0 >= h_r0 and (g_r0 - h_r1) < ADJUST_WATER_TEMP_HOT_MIN_REAR_GAP_M - 1e-9:
            return False
    return True


def _check_pickplace_drawer_to_counter_clear(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData
) -> bool:
    """Reject ``PickPlaceDrawerToCounter`` spawns where ``obj`` center sits beneath an overhead slab."""
    mujoco.mj_kinematics(model, data)
    obj_map = getattr(env, "obj_body_id", None)
    raw_obj_bid = obj_map.get("obj") if isinstance(obj_map, dict) else None
    try:
        obj_bid = int(raw_obj_bid) if raw_obj_bid is not None else -1
    except (TypeError, ValueError):
        obj_bid = -1
    if obj_bid <= 0 or obj_bid >= int(model.nbody):
        obj_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_main"))
    subtree = _collect_body_subtree_aabb(model, data, obj_bid) if obj_bid > 0 else None
    if subtree is None:
        return False
    obj_gids, obj_lo, obj_hi = subtree
    oc_xy, obj_top = 0.5 * (obj_lo[:2] + obj_hi[:2]), float(obj_hi[2])
    return _has_overhead_clearance(
        model, data, xy_lo=oc_xy, xy_hi=oc_xy, ref_top=obj_top,
        xy_margin=0.0, min_clearance_m=0.35, min_lo_z=obj_top - 0.005,
        min_hi_z=obj_top + 0.005, exclude_gids=set(obj_gids),
    )


def _fix_toaster_oven_state(env: Any, oven: Any) -> None:
    orig_update = oven.update_state
    model = env.sim.model
    time_jn = oven._joint_names.get("time")
    has_timer = time_jn in model.joint_names
    door_jn = oven._joint_names.get("door")
    has_door = door_jn in model.joint_names
    prev_door_norm = 0.0
    if has_door:
        jid = model.joint_name2id(door_jn)
        qpos_addr, qvel_addr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
        open_sign = -1.0 if model.jnt_range[jid, 0] < 0 else 1.0
        prev_door_norm = oven.get_joint_state(env, [door_jn])[door_jn]

    def update_state(env: Any) -> None:
        nonlocal prev_door_norm
        data = env.sim.data
        keep_door = False
        if has_door:
            door_before = oven.get_joint_state(env, [door_jn])[door_jn]
            qpos_before = data.qpos[qpos_addr]
            keep_door = 0.0 < door_before < 0.01 and (
                door_before > prev_door_norm + 1e-6 or open_sign * data.qvel[qvel_addr] > 1e-4
            )
        before = oven.get_joint_state(env, [time_jn])[time_jn] if has_timer else 0.0
        last = oven._last_time_update
        orig_update(env)
        if has_door:
            if keep_door:
                data.qpos[qpos_addr] = qpos_before
                oven._door = door_before
            prev_door_norm = oven._door
        if before > 0:
            now = data.time
            oven._time = oven.get_joint_state(env, [time_jn])[time_jn]
            # Upstream can clear the clock while processing another joint.
            if last is not None and now > last and oven._time == before:
                oven.set_time(env, min(1.0, max(0.0, before - (now - last) / 3000.0)))
            oven._last_time_update = now

    oven.update_state = update_state


def _fix_microwave_state(mw: Any, start_button: str, stop_button: str) -> None:
    orig_update = mw.update_state

    def update_state(env: Any) -> None:
        if mw.is_open(env):
            mw._turned_on = False
            return
        gripper = env.robots[0].gripper["right"]
        if env.check_contact(gripper, start_button) and env.check_contact(gripper, stop_button):
            return
        orig_update(env)

    mw.update_state = update_state


def _bread_in_toaster_bounds(env: Any, toaster: Any, *, target_pair: int | None = None) -> bool:
    """Return True if TurnOnToaster bread ``obj`` body origin lies tightly inside the target slot side."""
    sim = getattr(env, "sim", None)
    if sim is None or not hasattr(sim, "model") or not hasattr(sim, "data"):
        return False
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
        return False
    obj_bid = -1
    obj_body_ids = getattr(env, "obj_body_id", None)
    if isinstance(obj_body_ids, dict) and "obj" in obj_body_ids:
        obj_bid = int(obj_body_ids["obj"])
    else:
        for bname in ("obj_main", "obj"):
            if (cand := int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))) >= 0:
                obj_bid = cand
                break
    if obj_bid < 0:
        return False
    fx_name, naming_prefix = _fixture_names(toaster)
    t_bid = -1
    for bname in (f"{naming_prefix}main", f"{fx_name}_main", fx_name):
        if bname and (cand := int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))) >= 0:
            t_bid = cand
            break
    if t_bid < 0:
        return False
    bounds = _collect_body_subtree_aabb(model, data, t_bid)
    if bounds is None:
        return False
    _, lo, hi = bounds
    pos = np.asarray(data.xpos[obj_bid], dtype=np.float64)
    if not (
        lo[0] - 0.005 <= pos[0] <= hi[0] + 0.005
        and lo[1] - 0.005 <= pos[1] <= hi[1] + 0.005
        and lo[2] - 0.01 <= pos[2] <= hi[2] + 0.015
    ):
        return False
    slot_pairs = list(getattr(toaster, "_slot_pairs", ()) or ())
    if target_pair is not None and len(slot_pairs) >= 2:
        joint_names = getattr(toaster, "_joint_names", None) or {}
        anchors: dict[int, np.ndarray] = {}
        for sp in slot_pairs:
            anc = _resolve_joint_anchor_pos(model, data, joint_names.get(f"lever_{sp}"))
            if anc is not None:
                anchors[sp] = anc
        if target_pair in anchors and len(anchors) >= 2:
            d_target = float(np.linalg.norm(pos[:2] - anchors[target_pair][:2]))
            if any(
                float(np.linalg.norm(pos[:2] - anc[:2])) <= d_target
                for sp, anc in anchors.items()
                if sp != target_pair
            ):
                return False
    return True


def _fix_turn_on_toaster_success(env: Any, toaster: Any) -> None:
    """Pin TurnOnToaster's reset bread slot pair so transient contact dropout never falls back to pair 0."""
    if type(env).__name__ != "TurnOnToaster" and getattr(env, "task_name", "") != "TurnOnToaster":
        return
    slot_pairs = list(getattr(toaster, "_slot_pairs", ()) or ())
    if not slot_pairs:
        return
    target_pair = next((sp for sp in slot_pairs if toaster.check_slot_contact(env, "obj", sp)), None)
    if target_pair is None:
        # Resolve by nearest lever joint anchor to bread body when reset contact is momentarily open.
        sim = getattr(env, "sim", None)
        model = getattr(getattr(sim, "model", None), "_model", getattr(sim, "model", None))
        data = getattr(getattr(sim, "data", None), "_data", getattr(sim, "data", None))
        obj_bid = (getattr(env, "obj_body_id", None) or {}).get("obj", -1)
        if isinstance(model, mujoco.MjModel) and isinstance(data, mujoco.MjData) and int(obj_bid) >= 0:
            bread_pos = np.asarray(data.xpos[int(obj_bid)], dtype=np.float64)
            best_d, best_sp = float("inf"), None
            for sp in slot_pairs:
                jn = (getattr(toaster, "_joint_names", None) or {}).get(f"lever_{sp}")
                anc = _resolve_joint_anchor_pos(model, data, jn)
                if anc is not None:
                    d = float(np.linalg.norm(bread_pos - anc))
                    if d < best_d:
                        best_d, best_sp = d, sp
            target_pair = best_sp
    if target_pair is None:
        return
    env._eta_toaster_target_pair = target_pair

    def _pinned_check_success() -> bool:
        st = toaster.get_state(env, slot_pair=target_pair)
        if not bool(isinstance(st, dict) and st.get("turned_on")):
            return False
        if any(toaster.check_slot_contact(env, "obj", sp) for sp in slot_pairs if sp != target_pair):
            return False
        if toaster.check_slot_contact(env, "obj", target_pair):
            return True
        return _bread_in_toaster_bounds(env, toaster, target_pair=target_pair)

    env._check_success = _pinned_check_success


def _fix_stand_mixer_bowl_check(mixer: Any) -> None:
    """Fix upstream RoboCasa StandMixer.check_item_in_bowl passing MuJoCo wxyz quat to xyzw get_bbox_points."""
    orig = getattr(mixer, "check_item_in_bowl", None)
    if not callable(orig) or getattr(orig, "_eta_quat_fixed", False):
        return

    def _fixed_check_item_in_bowl(env: Any, obj_name: str, partial_check: bool = False) -> bool:
        obj = env.objects[obj_name]
        sites = mixer.get_int_sites(relative=False)
        bid = env.obj_body_id[obj.name]
        if partial_check:
            pts = [env.sim.data.body_xpos[bid].copy()]
            tol = 0.0
        else:
            pos = env.sim.data.body_xpos[bid]
            quat_xyzw = np.asarray(env.sim.data.body_xquat[bid], dtype=np.float64)[[1, 2, 3, 0]]
            pts = obj.get_bbox_points(trans=pos, rot=quat_xyzw)
            tol = 1e-2

        for _, (p0, px, py, pz) in sites.items():
            u, v, w = px - p0, py - p0, pz - p0
            mid = p0 + 0.5 * (pz - p0)
            if all(
                (np.dot(u, p0) - tol <= np.dot(u, q) <= np.dot(u, px) + tol)
                and (np.dot(v, p0) - tol <= np.dot(v, q) <= np.dot(v, py) + tol)
                and (np.dot(w, p0) - tol <= np.dot(w, q) <= np.dot(w, mid) + tol)
                for q in pts
            ):
                return True
        return False

    _fixed_check_item_in_bowl._eta_quat_fixed = True  # type: ignore[attr-defined]
    mixer.check_item_in_bowl = _fixed_check_item_in_bowl


def _is_blender001_asset_path(path_str: str) -> bool:
    """Return True iff canonical asset path refers directly to Blender001 or Blender001_Lid."""
    norm = os.path.normpath(path_str).replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    tail = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""
    if tail in ("Blender001", "Blender001_Lid"):
        return True
    return tail.endswith(".xml") and parent in ("Blender001", "Blender001_Lid")


def _patch_blender001_lid_xml_root(root: Any, xml_path: str) -> bool:
    """Patch Blender001_Lid collision geoms in its MJCF XML before MuJoCo compilation.

    Upstream Blender001_Lid has three coupled collision defects that cause 100% of CloseBlenderLid
    drops (even from +5 mm at optimal yaw) to tilt 12.9-42.1 deg and fail ``th=7``:
      1. Top flange ``g2`` radius barely exceeds the jar inner wall (+0.5 mm), slipping inside.
      2. Inner plug ``g3`` radius has <4 mm radial clearance and snags on the jar rim on descent.
      3. Side spout tab ``g4``/``g5`` bottom hangs 2.65 mm below ``g2`` bottom, propping the lid tilted.

    Applying scale-invariant edits to the pre-compile XML ensures MuJoCo natively builds exact
    ``geom_rbound``, ``geom_aabb``, per-body ``bvh_aabb``, and mass/inertia properties.
    """
    if root is None or not isinstance(xml_path, str) or not _is_blender001_asset_path(xml_path):
        return False
    geoms = [el for el in root.iter("geom")]
    by_suffix: dict[str, Any] = {}
    unnamed_colls: list[Any] = []
    for g in geoms:
        gname = str(g.get("name") or "")
        for sfx in ("g2", "g3", "g4", "g5"):
            if gname == sfx or gname.endswith(f"_{sfx}"):
                by_suffix[sfx] = g
        if (g.get("class") == "collision" or g.get("group") == "0") and "handle" not in gname:
            unnamed_colls.append(g)
    # Support both robosuite-renamed geoms (<name>_g2..g5) and raw Blender001_Lid/model.xml order.
    if "g2" not in by_suffix and len(unnamed_colls) >= 4:
        for sfx, g in zip(("g2", "g3", "g4", "g5"), unnamed_colls[:4]):
            by_suffix.setdefault(sfx, g)
    g2, g3 = by_suffix.get("g2"), by_suffix.get("g3")
    if g2 is None or g3 is None:
        return False
    if g2.get("type") != "cylinder" or g3.get("type") != "cylinder":
        return False
    g2_sz = np.fromstring(g2.get("size") or "", sep=" ")
    g3_sz = np.fromstring(g3.get("size") or "", sep=" ")
    g2_pos = np.fromstring(g2.get("pos") or "0 0 0", sep=" ")
    if g2_sz.size < 2 or g3_sz.size < 2 or g2_pos.size < 3:
        return False
    # Scale-invariant adjustments (~+8 mm on g2 radius, ~-12 mm on g3 radius, +4 mm tab clearance).
    g2_sz[0] *= 1.14
    g3_sz[0] *= 0.77
    g2.set("size", " ".join(f"{float(v):.8g}" for v in g2_sz))
    g3.set("size", " ".join(f"{float(v):.8g}" for v in g3_sz))
    g2_bot = float(g2_pos[2] - g2_sz[1])
    target_bot = g2_bot + 0.26 * float(g2_sz[1])
    for sfx in ("g4", "g5"):
        gx = by_suffix.get(sfx)
        if gx is None or gx.get("type") != "box":
            continue
        gx_sz = np.fromstring(gx.get("size") or "", sep=" ")
        gx_pos = np.fromstring(gx.get("pos") or "0 0 0", sep=" ")
        if gx_sz.size < 3 or gx_pos.size < 3:
            continue
        cur_bot = float(gx_pos[2] - gx_sz[2])
        if cur_bot < target_bot:
            trim = target_bot - cur_bot
            if trim < 2.0 * float(gx_sz[2]) - 0.004:
                gx_pos[2] += 0.5 * trim
                gx_sz[2] -= 0.5 * trim
                gx.set("pos", " ".join(f"{float(v):.8g}" for v in gx_pos))
                gx.set("size", " ".join(f"{float(v):.8g}" for v in gx_sz))
    return True


def _install_blender001_lid_xml_fix(lid_cls: type[Any] | None = None) -> bool:
    """Idempotently patch ``BlenderLid.__init__`` to fix Blender001_Lid XML prior to compilation."""
    if lid_cls is None:
        try:
            from robocasa.models.fixtures.blender import BlenderLid as lid_cls  # type: ignore[import-not-found]
        except Exception:
            return False
    orig_init = getattr(lid_cls, "__init__", None)
    if not callable(orig_init):
        return False
    if getattr(orig_init, "_eta_blender001_xml_fixed", False):
        return True

    def _wrapped_lid_init(self: Any, xml: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, xml, *args, **kwargs)
        xml_str = os.fspath(xml) if isinstance(xml, (str, os.PathLike)) else str(xml or "")
        root = getattr(self, "worldbody", None)
        if root is None:
            root = getattr(self, "root", None)
        if _patch_blender001_lid_xml_root(root, xml_str):
            self._eta_blender001_lid_patched = True

    _wrapped_lid_init._eta_blender001_xml_fixed = True  # type: ignore[attr-defined]
    lid_cls.__init__ = _wrapped_lid_init
    return True


def _refresh_blender_lid_interlock(env: Any, bl: Any) -> None:
    """Re-evaluate the lid-on-blender safety interlock without mutating button edge state."""
    if bl is None or not bool(getattr(bl, "_turned_on", False)):
        return
    get_curr = getattr(bl, "get_curr_lid_pos", None)
    get_closed = getattr(bl, "get_lid_closed_pos", None)
    lid = getattr(bl, "blender_lid", None)
    if callable(get_curr) and callable(get_closed) and lid is not None:
        curr_lid_pos = get_curr(env)
        if curr_lid_pos is None:
            bl._lid_on_blender = False
        else:
            closed_lid_pos = get_closed(env)
            thresh = float(getattr(bl, "_BLENDER_LID_POS_THRESH", 0.04))
            lid_ok = (
                float(np.linalg.norm(np.asarray(curr_lid_pos) - np.asarray(closed_lid_pos)))
                < thresh
            )
            if lid_ok:
                try:
                    from robocasa.utils.object_utils import check_fxtr_upright  # type: ignore[import-not-found]
                    lid_ok = bool(check_fxtr_upright(env, f"{lid.name}_main", th=7))
                except Exception:
                    pass
            bl._lid_on_blender = lid_ok
    if not bool(getattr(bl, "_lid_on_blender", True)):
        bl._turned_on = False


def _install_appliance_update_fixes(env: Any) -> tuple[list[Any], list[Any]]:
    fixtures = (
        getattr(env, "toaster_oven", None), getattr(env, "microwave", None),
        getattr(env, "toaster", None), getattr(env, "stand_mixer", None),
        getattr(env, "fxtr", None), *getattr(env, "fixtures", {}).values(),
    )
    ovens, toasters = [], []
    for fx in {id(fx): fx for fx in fixtures}.values():
        _fix_stand_mixer_bowl_check(fx)
        if not callable(getattr(fx, "update_state", None)):
            continue
        if hasattr(fx, "_last_time_update") and hasattr(fx, "_joint_names"):
            _fix_toaster_oven_state(env, fx)
            ovens.append(fx)
        elif hasattr(fx, "_slot_pairs"):
            _fix_turn_on_toaster_success(env, fx)
            toasters.append(fx)
        elif hasattr(fx, "_turned_on") and callable(getattr(fx, "is_open", None)):
            start_button, stop_button = f"{fx.name}_start_button", f"{fx.name}_stop_button"
            model = env.sim.model._model
            if all(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, button) >= 0
                for button in (start_button, stop_button)
            ):
                _fix_microwave_state(fx, start_button, stop_button)
    return ovens, toasters


def _install_robocasa_mjcf_tempdir_fix(mjcf_cls: type[Any] | None = None) -> bool:
    """Stage MJCFObject XML via local TMPDIR symlink so upstream never writes beside shared read-only assets."""
    if mjcf_cls is None:
        try:
            from robocasa.models.objects.objects import MJCFObject as mjcf_cls
        except Exception:
            return False
    orig_init = getattr(mjcf_cls, "__init__", None)
    orig_resolve = getattr(mjcf_cls, "resolve_asset_dependency", None)
    if not callable(orig_init) or not callable(orig_resolve):
        return False
    if getattr(orig_init, "_eta_tempdir_fixed", False):
        return True

    def _wrapped_resolve_asset_dependency(self: Any) -> Any:
        if (orig := getattr(self, "_eta_orig_mjcf_path", None)) is not None:
            self.mjcf_path = orig
            self.file = orig
            self.folder = os.path.dirname(orig)
        return orig_resolve(self)

    def _wrapped_mjcf_init(self: Any, name: Any, mjcf_path: Any, *args: Any, **kwargs: Any) -> None:
        orig_path = os.fspath(mjcf_path)
        prev_orig = getattr(self, "_eta_orig_mjcf_path", None)
        self._eta_orig_mjcf_path = orig_path
        try:
            with tempfile.TemporaryDirectory(prefix="eta_rc_mjcf_") as tmp_dir:
                staged = os.path.join(tmp_dir, os.path.basename(orig_path) or "model.xml")
                os.symlink(os.path.abspath(orig_path), staged)
                orig_init(self, name, staged, *args, **kwargs)
            self.mjcf_path = orig_path
            self.file = orig_path
            self.folder = os.path.dirname(orig_path)
        finally:
            if prev_orig is None:
                self.__dict__.pop("_eta_orig_mjcf_path", None)
            else:
                self._eta_orig_mjcf_path = prev_orig

    _wrapped_mjcf_init._eta_tempdir_fixed = True  # type: ignore[attr-defined]
    mjcf_cls.resolve_asset_dependency = _wrapped_resolve_asset_dependency
    mjcf_cls.__init__ = _wrapped_mjcf_init
    return True
