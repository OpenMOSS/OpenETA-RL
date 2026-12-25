"""Shared MuJoCo kinematics and scene helpers for control_v1 workers.

Kept strictly free of parent-runtime imports so isolated simulator worker
environments (robosuite 1.4/1.5, LIBERO, RoboCasa) can reuse one implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    import mujoco


def panda_site_fk(self: Any, q: list[float]) -> tuple[list[float], list[float]]:
    import mujoco

    d_tmp = mujoco.MjData(self.model)
    d_tmp.qpos[:] = self.data.qpos[:]
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    d_tmp.qpos[self.joint_qpos_idx[: len(q_arr)]] = q_arr
    mujoco.mj_kinematics(self.model, d_tmp)
    xyzw = Rotation.from_matrix(d_tmp.site_xmat[self.ee_site_id].reshape(3, 3)).as_quat()
    return d_tmp.site_xpos[self.ee_site_id].tolist(), xyzw[[3, 0, 1, 2]].tolist()


def arm_site_jacobian(self: Any) -> np.ndarray:
    import mujoco

    jacp = np.zeros((3, self.model.nv), dtype=np.float64)
    jacr = np.zeros((3, self.model.nv), dtype=np.float64)
    mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
    return np.vstack([jacp[:, self.joint_qvel_idx], jacr[:, self.joint_qvel_idx]])


_EXCLUDE_SUBSTRS = (
    "robot0",
    "robot1",
    "gripper",
    "mobilebase",
    "left_arm",
    "right_arm",
    "eef",
    "wipe",
    "obstacle",
    "beam",
    "barrier",
    "door",
    "drawer",
    "handle",
    "knob",
    "hinge",
    "button",
    "lever",
    "latch",
    "switch",
    "stove",
    "microwave",
    "fridge",
    "dishwasher",
    "coffee",
    "toaster",
    "faucet",
    "spout",
    "bin",
    "peg",
    "nut",
    "can",
    "cube",
    "pot",
    "bowl",
    "mug",
    "caddy",
    "object",
    "receptacle",
    "bottle",
    "plate",
    "cup",
    "sauce",
    "ketchup",
    "basket",
    "tray",
    "water",
    "visual",
    "paper_towel", "knife_block", "dish_rack", "plant", "utensil",
    "blender", "kettle", "stand_mixer", "stool",
)

_SUPPORT_SUBSTRS = (
    "table",
    "counter",
    "island",
    "pedestal",
    "controller_box",
    "mount",
)

_MOUNT_SUBSTRS = ("pedestal", "controller_box", "mount")


def _body_is_static(model: mujoco.MjModel, body_id: int) -> bool:
    bid = int(body_id)
    while bid > 0:
        if int(model.body_jntnum[bid]) > 0:
            return False
        bid = int(model.body_parentid[bid])
    return True


def _mat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def extract_static_support_cuboids_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    base_body_id: int,
    margin_below_base_m: float = 0.025,
    max_xy_dist_m: float = 3.0,
) -> list[dict[str, Any]]:
    """Extract fixed structural support slabs (table, counter, pedestal/mount) in world frame.

    Never extracts manipulands, articulated doors/drawers, target receptacles/bins/pegs,
    or undisclosed task obstacles. Clamps mounts with a world-Z-aligned local axis below
    ``base_z - margin_below_base_m`` and preserves tilted mounts as oriented boxes.
    """
    import mujoco

    base_pos = (
        np.asarray(data.xpos[int(base_body_id)], dtype=np.float64)
        if int(base_body_id) >= 0
        else np.zeros(3, dtype=np.float64)
    )
    base_z = float(base_pos[2])

    cuboids: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for gid in range(int(model.ngeom)):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        gtype = int(model.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        bid = int(model.geom_bodyid[gid])
        if not _body_is_static(model, bid):
            continue

        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        combined = f"{bname} {gname}".lower()
        if any(tok in combined for tok in _EXCLUDE_SUBSTRS):
            continue
        if not any(tok in combined for tok in _SUPPORT_SUBSTRS):
            continue

        center_local = np.zeros(3, dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = np.asarray(model.geom_size[gid], dtype=np.float64).copy()
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(model.geom_size[gid, 0])
            hz = float(model.geom_size[gid, 1])
            half = np.array([r, r, hz], dtype=np.float64)
        else:
            aabb = np.asarray(model.geom_aabb[gid], dtype=np.float64)
            center_local = aabb[:3].copy()
            half = np.abs(aabb[3:6]).copy()

        if np.any(~np.isfinite(half)) or np.any(half < 0.01) or np.any(half > 5.0):
            continue

        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        center_w = np.asarray(data.geom_xpos[gid], dtype=np.float64) + R @ center_local
        if math.hypot(float(center_w[0] - base_pos[0]), float(center_w[1] - base_pos[1])) > max_xy_dist_m:
            continue

        dims = 2.0 * half
        is_mount = any(tok in combined for tok in _MOUNT_SUBSTRS) and (
            "table" not in combined and "counter" not in combined
        )
        if is_mount and int(base_body_id) >= 0:
            z_alignment = np.abs(R[2, :])
            z_axis = int(np.argmax(z_alignment))
            if z_alignment[z_axis] > 0.999:
                # Clamp the mount top below the robot's base and shoulder spheres.
                z_half_proj = float(z_alignment @ half)
                z_min = float(center_w[2]) - z_half_proj
                z_cap = base_z - float(margin_below_base_m)
                if z_cap <= z_min + 0.01:
                    continue
                if float(center_w[2]) + z_half_proj > z_cap:
                    center_w[2] = 0.5 * (z_min + z_cap)
                    dims[z_axis] = z_cap - z_min

        raw_name = (gname or bname or f"support_{gid}").strip()[:56]
        name = raw_name
        suffix = 1
        while name in seen_names:
            name = f"{raw_name[:48]}_{suffix}"
            suffix += 1
        seen_names.add(name)

        cuboids.append(
            {
                "name": name,
                "center_m": [float(center_w[0]), float(center_w[1]), float(center_w[2])],
                "dims_m": [float(dims[0]), float(dims[1]), float(dims[2])],
                "quat_wxyz": _mat_to_quat_wxyz(R),
            }
        )
    return cuboids


_LEAKED_ABS_PATH_RE = re.compile(r'(?:^|["\'\s=])/+(?:mnt/[\w.-]+|root)(?:/|["\'\s]|$)')


def write_localized_robot_mjcf(xml_str: str, mjcf_path: Path) -> Path:
    """Write robot-only MJCF with referenced ``<mesh>``/``<texture>`` assets copied into ``meshes/``.

    Rewrites host-absolute asset paths to relative ``meshes/<unique_name>`` and strips
    ``<compiler meshdir=... texturedir=.../>`` so agents inspecting ``workspace/robot/*.xml``
    never see host paths and ``mujoco.MjModel.from_xml_path`` loads cleanly from the sandboxed workspace.
    """
    mjcf_path = Path(mjcf_path)
    mjcf_path.parent.mkdir(parents=True, exist_ok=True)
    meshes_dir = mjcf_path.parent / "meshes"

    root = ET.fromstring(xml_str)
    meshdir = ""
    texturedir = ""
    assetdir = ""
    for comp in root.iter("compiler"):
        if "assetdir" in comp.attrib:
            assetdir = str(comp.attrib.pop("assetdir") or "") or assetdir
        if "meshdir" in comp.attrib:
            meshdir = str(comp.attrib.pop("meshdir") or "") or meshdir
        if "texturedir" in comp.attrib:
            texturedir = str(comp.attrib.pop("texturedir") or "") or texturedir
    if assetdir:
        if not meshdir:
            meshdir = assetdir
        if not texturedir:
            texturedir = assetdir

    copied_by_src: dict[Path, str] = {}
    used_names: set[str] = set()
    for elem in root.iter():
        if elem.tag not in ("mesh", "texture", "hfield"):
            continue
        file_attr = elem.get("file")
        if not file_attr:
            continue
        raw_path = Path(file_attr)
        if raw_path.is_absolute():
            src = raw_path
        elif elem.tag == "mesh" and meshdir:
            src = Path(meshdir) / raw_path
        elif elem.tag == "texture" and texturedir:
            src = Path(texturedir) / raw_path
        elif elem.tag == "hfield" and assetdir:
            src = Path(assetdir) / raw_path
        else:
            src = mjcf_path.parent / raw_path

        if src.is_file():
            resolved = src.resolve()
            rel_name = copied_by_src.get(resolved)
            if rel_name is None:
                cand = src.name
                if cand in used_names:
                    h8 = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
                    cand = f"{src.stem}_{h8}{src.suffix}"
                used_names.add(cand)
                copied_by_src[resolved] = cand
                meshes_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved, meshes_dir / cand)
                rel_name = cand
            elem.set("file", f"meshes/{rel_name}")
        elif _LEAKED_ABS_PATH_RE.search(f'"{file_attr}"'):
            cand = raw_path.name
            if cand in used_names:
                h8 = hashlib.sha256(file_attr.encode("utf-8")).hexdigest()[:8]
                cand = f"{raw_path.stem}_{h8}{raw_path.suffix}"
            used_names.add(cand)
            elem.set("file", f"meshes/{cand}")

    localized_xml = ET.tostring(root, encoding="unicode")
    if _LEAKED_ABS_PATH_RE.search(localized_xml):
        raise ValueError(f"Localized robot MJCF at {mjcf_path} still contains leaked host path")
    mjcf_path.write_text(localized_xml, encoding="utf-8")
    return mjcf_path


def export_mujoco_panda_workspace(
    env: Any,
    workspace_dir: Path,
    *,
    mjcf_filename: str,
    robot: str,
    ee_site: str,
    ft_site: str,
    has_ft_sensor: bool = True,
    curobo_tool_frame: str | None = "grip_site",
    extra_spec: Mapping[str, Any] | None = None,
    include_benchmark_fields: bool = False,
) -> dict[str, str]:
    """Export localized robot-only MJCF and static ``robot_spec.json`` for MuJoCo Panda envs."""
    robot_dir = Path(workspace_dir) / "robot"
    robot_dir.mkdir(parents=True, exist_ok=True)
    mjcf_path = robot_dir / mjcf_filename
    write_localized_robot_mjcf(env._robot_only_xml, mjcf_path)

    spec: dict[str, Any] = {
        **env.scene.public_spec(),
        "torque_limits_nm": np.round(env._torque_limits_nm, 4).tolist(),
    }
    if include_benchmark_fields:
        spec["benchmark"] = env.benchmark_label
        spec["embodiment"] = env.embodiment
        spec["control_modes"] = list(env.supported_control_modes)
    spec.update(
        {
            "robot": robot,
            "mjcf_path": f"robot/{mjcf_filename}",
            "curobo_robot_yml": None,
            **({"curobo_tool_frame": curobo_tool_frame} if curobo_tool_frame is not None else {}),
            "ee_site": ee_site,
            "ft_site": ft_site,
            "has_ft_sensor": bool(has_ft_sensor),
            "base_body": env._base_body,
            "base_to_world": np.round(env._base_to_world, 6).tolist(),
            **(dict(extra_spec) if extra_spec else {}),
            "joint_names": env._joint_names,
            "joint_limits_rad": np.round(env._joint_limits_rad, 5).tolist(),
            "q_home_rad": np.round(env.q_home, 5).tolist(),
            "cameras": {name: env.camera_calibration(name) for name in env.camera_names},
        }
    )
    spec_path = robot_dir / "robot_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return {"mjcf_path": str(mjcf_path), "spec_path": str(spec_path)}


def tag_tabletop_depth_slabs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    table_geom_ids: Sequence[int],
    *,
    depth_group: int = 5,
) -> list[int]:
    """Move static horizontal tabletop collision boxes into ``depth_group`` for depth rendering.

    Sets ``geom_rgba[gid, 3] = 1.0`` when transparent so MuJoCo's depth renderer rasterizes
    the slab, while RGB rendering disables ``depth_group`` to stay bit-identical.
    """
    import mujoco

    tagged: list[int] = []
    box_type = int(mujoco.mjtGeom.mjGEOM_BOX)
    candidates: dict[int, tuple[int, float, np.ndarray]] = {}
    primary_z_top: dict[int, float] = {}
    for raw_gid in table_geom_ids:
        gid = int(raw_gid)
        if int(model.geom_group[gid]) != 0 or int(model.geom_type[gid]) != box_type:
            continue
        bid = int(model.geom_bodyid[gid])
        if not _body_is_static(model, bid):
            continue
        half = np.asarray(model.geom_size[gid], dtype=np.float64)
        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        w_half = np.abs(R) @ half
        if float(np.max(np.abs(R[2, :]))) > 0.99 and float(w_half[2]) <= 0.06:
            z_top = float(data.geom_xpos[gid, 2]) + float(w_half[2])
            candidates[gid] = (bid, z_top, w_half)
            if min(w_half[:2]) >= 0.15:
                primary_z_top[bid] = max(primary_z_top.get(bid, -float("inf")), z_top)
    for gid, (bid, z_top, w_half) in candidates.items():
        if (
            bid in primary_z_top
            and abs(z_top - primary_z_top[bid]) <= 0.005
            and max(w_half[:2]) >= 0.15
            and min(w_half[:2]) >= 0.05
        ):
            model.geom_group[gid] = int(depth_group)
            if float(model.geom_rgba[gid, 3]) < 1.0:
                model.geom_rgba[gid, 3] = 1.0
            tagged.append(gid)
    return tagged


def calibrate_ft_tare_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    force_adr: int,
    torque_adr: int,
    ft_site_id: int,
    joint_qvel_idx: Sequence[int] | np.ndarray,
    actuator_idx: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame static gravity-only FT bias (contacts disabled so spawn-in-contact never biases tare)."""
    zero = np.zeros(3, dtype=np.float64)
    if force_adr < 0 or torque_adr < 0:
        return zero.copy(), zero.copy()
    import mujoco

    qvel_saved = data.qvel.copy()
    qacc_saved = data.qacc.copy()
    ctrl_saved = data.ctrl.copy()
    flags_saved = int(model.opt.disableflags)
    try:
        model.opt.disableflags = flags_saved | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        mujoco.mj_forward(model, data)
        if actuator_idx is not None and len(actuator_idx) == len(joint_qvel_idx):
            data.ctrl[actuator_idx] = data.qfrc_bias[joint_qvel_idx]
            mujoco.mj_forward(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        f_local = data.sensordata[force_adr : force_adr + 3].copy()
        t_local = data.sensordata[torque_adr : torque_adr + 3].copy()
        R_ft = data.site_xmat[ft_site_id].reshape(3, 3)
        return -(R_ft @ f_local), -(R_ft @ t_local)
    finally:
        model.opt.disableflags = flags_saved
        data.ctrl[:] = ctrl_saved
        data.qvel[:] = qvel_saved
        data.qacc[:] = qacc_saved
        mujoco.mj_forward(model, data)
