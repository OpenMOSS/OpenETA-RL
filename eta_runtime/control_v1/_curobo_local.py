"""In-process cuRobo CUDA backends and their shared solver primitives."""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from ._curobo_model import (
    CUROBO_WORLD_CUBOID_CACHE_CAPACITY,
    _MAX_FINGER_VARIANTS,
    _apply_finger_half_width_to_yml_dict,
    _points_to_cuboid_signed_distance,
    _quantize_finger_half_width,
    _record_curobo_error,
    logger,
    normalize_quat_wxyz,
    orientation_error_rad,
    quat_wxyz_to_matrix,
    resolve_relative_urdf_in_yml_dict,
    resolve_relative_urdf_in_yml_text,
)

from .control_math import lift_periodic_nearest, periodic_planning_offset
from .curobo_client_pkg.curobo.inverse_kinematics import InverseKinematicsResult
from .curobo_client_pkg.curobo.motion_planner import TrajOptSolverResult
from .curobo_client_pkg.curobo.types import JointState, _array

_CUDA_PLANNER_LOCK = threading.RLock()
_LIB_MAX_POSES = 64
_LIB_MAX_GOALSET = 32
_LIB_MAX_WAYPOINTS = 72
_LIB_ROUND_PRIMITIVE_CAPACITY = 16
_MAX_ATTACHED_SPHERES = 8
_ATTACHED_LINK_NAME = "eta_attached_object"
_ETA_PERIODIC_JOINTS_KEY = "eta_periodic_joints"
_LIB_BATCH_BUCKETS: tuple[int, ...] = (1, 4, 16, 64)
_LIB_GOALSET_BUCKETS: tuple[int, ...] = (1, 8, 32)


def _bucket_capacity(requested: int, buckets: tuple[int, ...]) -> int:
    """Round a requested batch/goalset capacity up to a small fixed bucket to bound GPU cache cardinality."""
    req = max(1, int(requested))
    for cap in buckets:
        if req <= cap:
            return cap
    return buckets[-1]


def _sanitize_json_numbers(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` and normalize ``-0.0`` -> ``0.0``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return 0.0 if fval == 0.0 else fval
    if isinstance(value, np.ndarray):
        return _sanitize_json_numbers(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_numbers(item) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_json_numbers(v) for k, v in value.items()}
    return value


def _inject_attached_sphere_slots_in_yml_text(yml_text: str, tool_frame: str | None = None) -> str:
    """Inject 8 disabled attached-object sphere slots on host-side cuRobo v0.9 YAML (never touches desk YAML)."""
    try:
        parsed = yaml.safe_load(yml_text)
    except Exception:
        return yml_text
    if not isinstance(parsed, dict):
        return yml_text
    kin = (parsed.get("robot_cfg") or {}).get("kinematics")
    if not isinstance(kin, dict):
        return yml_text
    ecs = kin.get("extra_collision_spheres")
    if isinstance(ecs, dict) and _ATTACHED_LINK_NAME in ecs:
        return yml_text
    tfs = kin.get("tool_frames")
    yaml_tfs = [str(x) for x in tfs] if isinstance(tfs, list) and tfs else []
    yaml_ee = str(kin["ee_link"]) if kin.get("ee_link") else None
    extra_links_raw = kin.get("extra_links")
    cln_raw = kin.get("collision_link_names")
    known_links: set[str] = set(yaml_tfs)
    if yaml_ee:
        known_links.add(yaml_ee)
    if isinstance(extra_links_raw, dict):
        known_links.update(str(k) for k in extra_links_raw)
    if isinstance(cln_raw, list):
        known_links.update(str(x) for x in cln_raw)
    tf = tool_frame if (tool_frame and (not known_links or tool_frame in known_links)) else None
    if not tf:
        tf = yaml_tfs[0] if yaml_tfs else yaml_ee
    if not tf:
        return yml_text
    extra_links = kin.get("extra_links")
    if not isinstance(extra_links, dict):
        extra_links = {}
        kin["extra_links"] = extra_links
    parent_link = tf
    fixed_transform: list[float] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    if tf in extra_links and isinstance(extra_links[tf], dict):
        tf_meta = extra_links[tf]
        if tf_meta.get("parent_link_name"):
            parent_link = str(tf_meta["parent_link_name"])
        if isinstance(tf_meta.get("fixed_transform"), list) and len(tf_meta["fixed_transform"]) == 7:
            fixed_transform = [float(v) for v in tf_meta["fixed_transform"]]
    extra_links[_ATTACHED_LINK_NAME] = {
        "parent_link_name": parent_link,
        "link_name": _ATTACHED_LINK_NAME,
        "fixed_transform": fixed_transform,
        "joint_type": "FIXED",
        "joint_name": "eta_attach_joint",
    }
    if not isinstance(ecs, dict):
        ecs = {}
        kin["extra_collision_spheres"] = ecs
    ecs[_ATTACHED_LINK_NAME] = _MAX_ATTACHED_SPHERES
    cln = kin.get("collision_link_names")
    if isinstance(cln, list) and _ATTACHED_LINK_NAME not in cln:
        cln.append(_ATTACHED_LINK_NAME)
    sci = kin.get("self_collision_ignore")
    if isinstance(sci, dict):
        ignored_neighbors: set[str] = {parent_link, tf}
        for k, v in list(sci.items()):
            if isinstance(v, list) and (parent_link in v or tf in v or k in (parent_link, tf)):
                ignored_neighbors.add(str(k))
                ignored_neighbors.update(str(item) for item in v)
        for nbr in list(ignored_neighbors):
            if nbr in sci and isinstance(sci[nbr], list) and _ATTACHED_LINK_NAME not in sci[nbr]:
                sci[nbr].append(_ATTACHED_LINK_NAME)
        sci[_ATTACHED_LINK_NAME] = sorted(ignored_neighbors)
    return yaml.safe_dump(parsed, sort_keys=False)


def _strip_eta_metadata_from_yml_text(yml_text: str) -> str:
    """Remove ETA-only top-level metadata keys before handing robot YAML to native cuRobo."""
    if _ETA_PERIODIC_JOINTS_KEY not in yml_text:
        return yml_text
    try:
        parsed = yaml.safe_load(yml_text)
    except Exception:
        return yml_text
    if isinstance(parsed, dict) and _ETA_PERIODIC_JOINTS_KEY in parsed:
        parsed.pop(_ETA_PERIODIC_JOINTS_KEY, None)
        return yaml.safe_dump(parsed, sort_keys=False)
    return yml_text


def _materialize_resolved_robot_yml(
    yml_path: Path,
    cleanup_list: list[Path],
    *,
    tool_frame: str | None = None,
    attach_slots: bool = False,
) -> Path:
    """Resolve desk-relative ``kinematics.urdf_path`` against ``yml_path.parent`` when present."""
    try:
        raw_txt = yml_path.read_text(encoding="utf-8")
    except OSError:
        return yml_path
    resolved_txt = resolve_relative_urdf_in_yml_text(raw_txt, yml_path.parent)
    resolved_txt = _strip_eta_metadata_from_yml_text(resolved_txt)
    if attach_slots:
        resolved_txt = _inject_attached_sphere_slots_in_yml_text(resolved_txt, tool_frame=tool_frame)
    if resolved_txt == raw_txt:
        return yml_path
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix="eta_curobo_rel_", suffix=".yml")
    os.close(fd)
    tmp_p = Path(tmp_name)
    tmp_p.write_text(resolved_txt, encoding="utf-8")
    cleanup_list.append(tmp_p)
    return tmp_p


def _lib_array(value: Any) -> Any:
    return value.detach().cpu().tolist() if hasattr(value, "detach") else value


def _lib_diagnostic(value: Any) -> Any:
    """Convert native diagnostics, including nested RolloutMetrics, for the JSON bridge."""
    if isinstance(value, Enum):
        return _lib_diagnostic(value.value)
    if is_dataclass(value):
        return {field.name: _lib_diagnostic(getattr(value, field.name)) for field in fields(value)}
    value = _lib_array(value)
    if isinstance(value, Mapping):
        return {str(key): _lib_diagnostic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_lib_diagnostic(item) for item in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    return value if value is None or isinstance(value, (str, bool, int, float)) else str(value)


def _lib_solver_result(result: Any, model: type = InverseKinematicsResult) -> dict[str, Any]:
    if result is None:
        return {}
    data, arrays = {}, {}
    for field in fields(model):
        value = getattr(result, field.name, MISSING)
        if value is MISSING or field.name == "device_cfg":
            continue
        if field.type == (JointState | None) and value is not None and hasattr(value, "position"):
            value = _lib_solver_result(value, JointState)
        elif field.type in (np.ndarray, np.ndarray | None) and (
            isinstance(value, (np.ndarray, np.generic)) or hasattr(value, "detach")
        ):
            array = _array(value)
            arrays[field.name] = (array.dtype.name, array.shape)
            value = array.tolist()
        else:
            value = _lib_diagnostic(value)
        data[field.name] = value
    if arrays:
        data["_arrays"] = arrays
    if (status := getattr(result, "status", None)) is not None:
        data["status"] = _lib_diagnostic(status)
    return data


def _has_non_finite_numbers(value: Any) -> bool:
    """Return True if ``value`` contains any ``NaN`` or ``Inf`` numeric entries."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.complexfloating):
            return not bool(np.all(np.isfinite(value)))
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite_numbers(item) for item in value)
    if isinstance(value, dict):
        return any(_has_non_finite_numbers(v) for v in value.values())
    return False


def _is_cuboid_cache_full_error(exc: BaseException) -> bool:
    """Detect cuRobo cuboid cache saturation errors."""
    msg = str(exc).lower()
    if "cannot add cuboid" in msg:
        return True
    if "cache is full" in msg and "cuboid" in msg:
        return True
    if "cannot load" in msg and "cuboid" in msg:
        return True
    return False


def _is_cuda_graph_or_stream_error(exc: BaseException) -> bool:
    """Detect CUDA graph capture / stream-capture invalidation errors."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "capture_end",
            "cudaerrorstreamcaptureinvalidated",
            "stream capture",
            "cuda graph",
            "cudagraph",
        )
    )


def _disable_curobo_runtime_cuda_graphs() -> None:
    """Disable cuRobo global ``cuda_graphs`` flag so hardcoded RRT executors run eagerly."""
    for mod_name in ("curobo._src.runtime", "curobo.runtime"):
        try:
            mod = __import__(mod_name, fromlist=["cuda_graphs"])
            if hasattr(mod, "cuda_graphs"):
                setattr(mod, "cuda_graphs", False)
        except ImportError:
            continue
        except Exception as exc:
            _record_curobo_error(
                "cuda_graph_disable_error",
                f"Failed to disable CUDA graphs on {mod_name}",
                exc,
            )


def _reset_cuda_stream_state(torch_mod: Any = None) -> None:
    """Best-effort synchronization and cache cleanup after a CUDA stream/graph failure."""
    gc.collect()
    tmod = torch_mod
    if tmod is None:
        try:
            import torch as _torch  # type: ignore[import-untyped]

            tmod = _torch
        except ImportError:
            tmod = None
        except Exception as exc:
            _record_curobo_error("cuda_torch_import_error", "Unexpected error importing torch for CUDA reset", exc)
            tmod = None
    if tmod is None:
        return
    try:
        if tmod.cuda.is_available():
            try:
                tmod.cuda.synchronize()
            except Exception as exc:
                _record_curobo_error("cuda_stream_reset_error", "torch.cuda.synchronize failed during reset", exc)
            try:
                tmod.cuda.empty_cache()
            except Exception as exc:
                _record_curobo_error("cuda_stream_reset_error", "torch.cuda.empty_cache failed during reset", exc)
    except Exception as exc:
        _record_curobo_error("cuda_stream_reset_error", "torch.cuda.is_available failed during reset", exc)


def _non_finite_planner_failure(
    *,
    op: Literal["plan_motion", "solve_ik"],
    backend_name: str,
    tool_frame: str,
    solve_time_s: Any = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """Build a fail-closed structured response when planner outputs contain ``NaN``/``Inf``."""
    clean_time = _sanitize_json_numbers(solve_time_s)
    err = detail or f"non_finite_planner_output: cuRobo {op} produced NaN/Inf joint output"
    base: dict[str, Any] = {
        "ok": False,
        "success": False,
        "reason": "non_finite_planner_output",
        "fk_pos_err_m": None,
        "fk_ori_err_rad": None,
        "self_collision_free": None,
        "start_colliding_obstacles": [],
        "goal_colliding_obstacles": [],
        "solver_backend": backend_name,
        "solve_time_s": clean_time,
        "tool_frame": tool_frame,
        "error": err,
    }
    if op == "plan_motion":
        base["q_waypoints"] = []
        base["num_waypoints"] = 0
    else:
        base["q_solution"] = None
    return _sanitize_json_numbers(base)


def _start_drift_planner_failure(
    *,
    backend_name: str,
    tool_frame: str,
    solve_time_s: Any,
    drift_rad: float,
    seg_idx: int | None = None,
    start_coll: list[str] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed structured response when trajectory start drifts from ``start_q``."""
    seg_part = f" (segment {seg_idx})" if seg_idx is not None else ""
    return _sanitize_json_numbers(
        {
            "ok": False,
            "success": False,
            "reason": "start_q_drift",
            "q_waypoints": [],
            "num_waypoints": 0,
            "fk_pos_err_m": None,
            "fk_ori_err_rad": None,
            "self_collision_free": None,
            "start_colliding_obstacles": list(start_coll or []),
            "goal_colliding_obstacles": [],
            "solver_backend": backend_name,
            "solve_time_s": solve_time_s,
            "tool_frame": tool_frame,
            "error": (
                f"cuRobo trajectory start drifted from start_q{seg_part}: "
                f"max_abs_diff={drift_rad:.4f} rad > 0.05 rad"
            ),
        }
    )


def _quantize_plan_traj_4dp(
    traj: np.ndarray,
    q_lo: np.ndarray | None,
    q_hi: np.ndarray | None,
) -> np.ndarray:
    """Round ``plan_motion`` waypoints to 4 decimals in ``float64`` within inward joint limits."""
    arr = np.round(np.asarray(traj, dtype=np.float64), 4)
    if q_lo is not None and q_hi is not None and arr.ndim == 2 and arr.shape[1] > 0:
        dof = arr.shape[1]
        lo_raw = np.asarray(q_lo, dtype=np.float64).reshape(-1)[:dof]
        hi_raw = np.asarray(q_hi, dtype=np.float64).reshape(-1)[:dof]
        lo_in = np.ceil(lo_raw * 1e4) / 1e4
        hi_in = np.floor(hi_raw * 1e4) / 1e4
        valid = lo_in <= hi_in
        eff_lo = np.where(valid, lo_in, lo_raw)
        eff_hi = np.where(valid, hi_in, hi_raw)
        arr = np.clip(arr, eff_lo, eff_hi)
    arr[arr == 0.0] = 0.0
    return arr


def _guard_and_sanitize_planner_result(
    raw: dict[str, Any],
    *,
    op: Literal["plan_motion", "solve_ik"],
    default_backend_name: str = "curobo",
    default_tool_frame: str = "grip_site",
) -> dict[str, Any]:
    """Fail closed on non-finite trajectory/joint outputs and sanitize all scalars for JSON."""
    backend_name = str(raw.get("solver_backend") or default_backend_name)
    tool_frame = str(raw.get("tool_frame") or default_tool_frame)
    solve_time_s = raw.get("solve_time_s")
    if op == "plan_motion":
        wps = raw.get("q_waypoints")
        if _has_non_finite_numbers(wps) or (bool(raw.get("success")) and not wps):
            return _non_finite_planner_failure(
                op=op,
                backend_name=backend_name,
                tool_frame=tool_frame,
                solve_time_s=solve_time_s,
            )
        if isinstance(wps, (list, tuple, np.ndarray)):
            raw = dict(raw)
            raw["q_waypoints"] = [
                [0.0 if round(float(v), 4) == 0.0 else round(float(v), 4) for v in wp]
                for wp in wps
            ]
    else:
        q_sol = raw.get("q_solution")
        if _has_non_finite_numbers(q_sol) or (bool(raw.get("success")) and q_sol is None):
            return _non_finite_planner_failure(
                op=op,
                backend_name=backend_name,
                tool_frame=tool_frame,
                solve_time_s=solve_time_s,
            )
    return _sanitize_json_numbers(raw)


def _filter_exempt_obstacles_base(
    obstacles_base: list[dict[str, Any]] | None,
    ignore_obstacles: Sequence[str] | None,
    *,
    protected_names: frozenset[str] = frozenset({"table_collision"}),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Assign names by input index and remove explicitly exempted non-support obstacles."""
    exempt_set = {str(n).strip() for n in (ignore_obstacles or ()) if str(n).strip()}
    kept: list[dict[str, Any]] = []
    ignored: list[str] = []
    for idx, obs in enumerate(obstacles_base or ()):
        name = str(obs.get("name") or f"obs_{idx}")
        is_support = bool(obs.get("is_static_support")) or name in protected_names or name.startswith("support_")
        if name in exempt_set and not is_support:
            ignored.append(name)
        else:
            kept.append(obs if obs.get("name") else {**obs, "name": name})
    return kept, ignored


# ---------------------------------------------------------------------------


def _subsample_trajectory(traj: np.ndarray, max_waypoints: int) -> np.ndarray:
    if len(traj) <= max_waypoints:
        return traj
    idx = np.unique(np.round(np.linspace(0, len(traj) - 1, max_waypoints)).astype(int))
    return traj[idx]


def _subsample_segmented_trajectory(
    traj: np.ndarray, segment_endpoints: list[int], max_waypoints: int
) -> tuple[np.ndarray, list[int]]:
    """Preserve the start and every segment endpoint within a validated waypoint budget."""
    if len(traj) <= max_waypoints:
        return traj, segment_endpoints
    anchors = np.array([0, *segment_endpoints])
    remaining = max_waypoints - len(anchors)
    optional = np.setdiff1d(np.arange(len(traj)), anchors, assume_unique=True)
    sampled = optional[np.round(np.linspace(0, len(optional) - 1, remaining)).astype(int)]
    indices = np.sort(np.concatenate((anchors, sampled)))
    return traj[indices], np.searchsorted(indices, segment_endpoints).tolist()


def _plan_result(
    backend_name: str,
    tool_frame: str,
    t0: float,
    *,
    traj: np.ndarray | None = None,
    fk_pos_err: float | None = None,
    fk_ori_err: float | None = None,
    self_ok: bool | None = None,
    contacts: tuple[list[str], list[str] | None] | None = None,
    contact_links: tuple[dict[str, list[str]] | None, dict[str, list[str]] | None] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    start_links = contact_links[0] if contact_links is not None and contact_links[0] else None
    goal_links = contact_links[1] if contact_links is not None and contact_links[1] else None
    return {
        "success": traj is not None,
        "q_waypoints": traj.tolist() if traj is not None else [],
        "num_waypoints": int(len(traj)) if traj is not None else 0,
        "fk_pos_err_m": round(fk_pos_err, 6) if fk_pos_err is not None and math.isfinite(fk_pos_err) else None,
        "fk_ori_err_rad": round(fk_ori_err, 6) if fk_ori_err is not None and math.isfinite(fk_ori_err) else None,
        "self_collision_free": self_ok,
        **({"start_colliding_obstacles": contacts[0], "goal_colliding_obstacles": contacts[1]} if contacts is not None else {}),
        **({"start_colliding_links": start_links} if start_links else {}),
        **({"goal_colliding_links": goal_links} if goal_links else {}),
        "solver_backend": backend_name,
        "solve_time_s": round(time.monotonic() - t0, 4),
        "tool_frame": tool_frame,
        **({"error": error} if error is not None else {}),
    }


def _waypoint_budget_planner_failure(
    min_waypoints: int, *, backend_name: str, tool_frame: str, t0: float, start_coll: Sequence[str] = ()
) -> dict[str, Any]:
    return _plan_result(
        backend_name, tool_frame, t0, contacts=(list(start_coll), []),
        error=f"max_waypoints must be at least {min_waypoints} for the requested target poses",
    )


def _plan_target_pose_errors(
    traj: np.ndarray,
    segment_endpoints: list[int],
    target_poses_base: list[tuple[np.ndarray, np.ndarray]],
    compute_fk: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    verify_pose: bool = True,
    pos_tol: float = 0.005,
    ori_tol: float = 0.05,
) -> tuple[float, float, str | None]:
    fk_pos_err = fk_ori_err = math.nan
    for idx, (wp_idx, (tgt_p, tgt_q)) in enumerate(zip(segment_endpoints, target_poses_base, strict=True)):
        fk_p, fk_q = compute_fk(traj[wp_idx])
        fk_pos_err = float(np.linalg.norm(np.asarray(tgt_p) - fk_p))
        fk_ori_err = orientation_error_rad(quat_wxyz_to_matrix(fk_q), quat_wxyz_to_matrix(tgt_q))
        if verify_pose and not (fk_pos_err < pos_tol and fk_ori_err < ori_tol):
            error = f"cuRobo trajectory waypoint for target {idx} is outside pose tolerances (0-indexed: target_poses[{idx}])"
            return fk_pos_err, fk_ori_err, error
    return fk_pos_err, fk_ori_err, None


def _fk_pose_arrays(pose: Any, position_attr: str, quaternion_attr: str) -> tuple[np.ndarray, np.ndarray]:
    pos = getattr(pose, position_attr).detach().cpu().numpy().reshape(3).astype(np.float64)
    quat = getattr(pose, quaternion_attr).detach().cpu().numpy().reshape(4).astype(np.float64)
    return pos, normalize_quat_wxyz(quat)


def _indexed_collision_obstacles(obstacles: list[dict[str, Any]] | None) -> list[tuple[int, dict[str, Any]]]:
    return [(idx, obs) for idx, obs in enumerate(obstacles or ()) if str(obs.get("name") or "") != "__eta_far_dummy__"]


def _valid_sphere_indices(config: Any, link_name: str, n_spheres: int) -> np.ndarray:
    indices = config.get_sphere_index_from_link_name(link_name)
    if hasattr(indices, "detach"):
        indices = indices.detach().cpu().numpy()
    arr = np.asarray(indices, dtype=int).reshape(-1)
    return arr[(arr >= 0) & (arr < n_spheres)]


def _cuboid_clearance(pts: np.ndarray, radii: np.ndarray, obs: dict[str, Any], *, dims: Any = None) -> np.ndarray:
    return _points_to_cuboid_signed_distance(
        pts, center=obs["center_base"], dims_m=obs["dims_m"] if dims is None else dims,
        quat_wxyz=obs.get("quat_wxyz_base"),
    ) - radii


def _append_plan_segment(
    all_wps: list[np.ndarray], segment_endpoints: list[int], q_seg: np.ndarray,
) -> np.ndarray:
    seg_end = q_seg[-1]
    if all_wps and len(q_seg) > 1:
        q_seg = q_seg[1:]
    elif not all_wps and len(q_seg) == 1:
        q_seg = np.repeat(q_seg, 2, axis=0)
    all_wps.append(q_seg)
    segment_endpoints.append((segment_endpoints[-1] if segment_endpoints else -1) + len(q_seg))
    return seg_end


def _native_plan_failure_detail(
    res: Any,
    *,
    explain_feasibility: bool = False,
    ik_dof: int | None = None,
    reference_q: np.ndarray | None = None,
    periodic_mask: np.ndarray | None = None,
) -> str:
    """Format native cuRobo planner status and TrajOpt metrics when present."""
    if res is None:
        return ""
    parts: list[str] = []
    status = getattr(res, "status", None)
    if status is not None:
        parts.append(f"status={getattr(status, 'value', status)}")
    feasible = getattr(res, "feasible", None)
    feasible_mask: np.ndarray | None = None
    q = None
    if feasible is not None:
        try:
            f_arr = _array(feasible)
            is_feasible = bool(f_arr.any())
            if is_feasible:
                feasible_mask = f_arr.astype(bool, copy=False)
            parts.append(f"feasible={is_feasible}")
            if explain_feasibility and is_feasible:
                parts.append("constraint-feasible candidate missed pose tolerance")
                # Only the ranked solution shares indices with feasible and the pose errors.
                if ik_dof and f_arr.dtype == bool:
                    solution = getattr(res, "solution", None)
                    if solution is None:
                        solution = getattr(getattr(res, "js_solution", None), "position", None)
                    joints = _array(solution)
                    if joints.shape == (*f_arr.shape, ik_dof) and joints.dtype.kind in "fiu":
                        q = joints[f_arr]
        except Exception:
            pass
    pos_arr: np.ndarray | None = None
    rot_arr: np.ndarray | None = None
    for attr in ("position_error", "rotation_error"):
        val = getattr(res, attr, None)
        if val is not None:
            try:
                arr = _array(val, np.float64)
                if feasible_mask is not None:
                    if arr.shape != feasible_mask.shape:
                        q = None
                    if arr.size == feasible_mask.size:
                        arr = arr.reshape(-1)[feasible_mask.reshape(-1)]
                arr = arr.reshape(-1)
                if attr == "position_error":
                    pos_arr = arr
                else:
                    rot_arr = arr
            except Exception:
                pass
    if pos_arr is not None and rot_arr is not None and pos_arr.size == rot_arr.size and pos_arr.size > 0:
        fin = np.isfinite(pos_arr) & np.isfinite(rot_arr)
        if q is not None:
            q_fin = fin & np.isfinite(q).all(axis=-1)
            if np.any(q_fin):
                fin = q_fin
            else:
                q = None
        if np.any(fin):
            p_fin = pos_arr[fin]
            r_fin = rot_arr[fin]
            if feasible_mask is None:
                nonzero = (p_fin != 0.0) | (r_fin != 0.0)
                if np.any(nonzero):
                    p_fin, r_fin = p_fin[nonzero], r_fin[nonzero]
                else:
                    parts.append("pose_err=unavailable")
                    p_fin = r_fin = None
            if p_fin is not None and r_fin is not None:
                best_idx = int(np.argmin(p_fin + 0.1 * r_fin))
                parts.append(f"pos_err={float(p_fin[best_idx]):.4f}m")
                parts.append(f"rot_err={float(r_fin[best_idx]):.4f}")
                if q is not None:
                    q_best = np.asarray(q[fin][best_idx], dtype=np.float64)
                    if periodic_mask is not None and reference_q is not None and q_best.size == len(periodic_mask):
                        ref = np.asarray(reference_q, dtype=np.float64).reshape(-1)[: q_best.size]
                        if ref.size == q_best.size:
                            q_best = lift_periodic_nearest(q_best, ref, periodic_mask)
                    parts.append(f"feasible_q={q_best.tolist()}")
    elif pos_arr is not None and rot_arr is None:
        fin = pos_arr[np.isfinite(pos_arr)]
        if fin.size:
            parts.append(f"pos_err={float(np.min(fin)):.4f}m")
    elif rot_arr is not None and pos_arr is None:
        fin = rot_arr[np.isfinite(rot_arr)]
        if fin.size:
            parts.append(f"rot_err={float(np.min(fin)):.4f}")
    return f" ({', '.join(parts)})" if parts else ""


class _LocalCuroboBackend:
    """Common solver entry points with version-specific planner recovery."""

    def _run_solver(
        self,
        op: Literal["solve_ik", "plan_motion"],
        ignore_obstacles: list[str] | None,
        retry_transient: bool,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs["obstacles_base"], ignored_names = _filter_exempt_obstacles_base(kwargs["obstacles_base"], ignore_obstacles)
        t0 = time.monotonic()
        with _CUDA_PLANNER_LOCK, self._lock:
            for attempt in range(2):
                try:
                    raw = getattr(self, f"_{op}_once_locked")(**kwargs, t0=t0)
                    if ignored_names and not raw.get("ignored_obstacles"):
                        raw["ignored_obstacles"] = ignored_names
                    if raw.get("ignored_obstacles"):
                        ign = raw["ignored_obstacles"]
                        raw["warning"] = (
                            f"ignore_obstacles={ign} disabled collision checking against {ign} "
                            "across start, entire path, and goal"
                        )
                    return _guard_and_sanitize_planner_result(
                        raw, op=op, default_backend_name=getattr(self, "backend_name", self._backend_label),
                        default_tool_frame=self.tool_frame,
                    )
                except Exception as exc:
                    if attempt or not retry_transient:
                        raise
                    is_graph_err = _is_cuda_graph_or_stream_error(exc)
                    is_cache_err = _is_cuboid_cache_full_error(exc)
                    if not (is_graph_err or is_cache_err) or not hasattr(self, self._retry_config_attr):
                        raise
                    logger.warning(
                        "cuRobo %s %s hit %s (%s); rebuilding %s and retrying once",
                        self._backend_label.removeprefix("curobo_"), op,
                        "CUDA graph error" if is_graph_err else "cuboid cache saturation",
                        exc, self._retry_component,
                    )
                    getattr(self, self._retry_method)(use_cuda_graph=False if is_graph_err else None)

    def _non_finite_failure(self, op: Literal["plan_motion", "solve_ik"], t0: float) -> dict[str, Any]:
        return _non_finite_planner_failure(
            op=op, backend_name=getattr(self, "backend_name", self._backend_label),
            tool_frame=self.tool_frame, solve_time_s=round(time.monotonic() - t0, 4),
        )

    def _load_joint_limits(self, kinematics: Callable[[], Any], version: str) -> None:
        self._q_lo: np.ndarray | None = None
        self._q_hi: np.ndarray | None = None
        try:
            jl = kinematics().get_joint_limits()
            pos_lim = getattr(jl, "position", None)
            if pos_lim is not None:
                arr = pos_lim.detach().cpu().numpy().reshape(2, -1)
                if arr.shape[1] >= self.dof:
                    self._q_lo = arr[0, : self.dof].astype(np.float32)
                    self._q_hi = arr[1, : self.dof].astype(np.float32)
        except Exception as exc:
            _record_curobo_error(
                f"{version.replace('.', '')}_init_metadata_error", f"Failed to query {version} joint limits", exc,
            )

    def _periodic_mask_or_none(self) -> np.ndarray | None:
        pm = getattr(self, "_periodic_mask", None)
        dof = getattr(self, "dof", None)
        if pm is not None and dof is not None and len(pm) == dof and bool(np.any(pm)):
            return pm
        return None

    def _wrap_periodic_q(self, q_arr: np.ndarray | list[float]) -> tuple[np.ndarray, np.ndarray | None]:
        arr = np.asarray(q_arr, dtype=np.float64).reshape(-1)
        pm = self._periodic_mask_or_none()
        if pm is None:
            return arr, None
        arr = arr[: self.dof]
        if arr.size != self.dof:
            return arr, None
        offset = periodic_planning_offset(arr, pm)
        return arr - offset, offset

    def _ik_solution_metrics(
        self,
        q_arr: np.ndarray,
        target_pos: Any,
        target_quat: Any,
        *,
        reference_q: np.ndarray | None = None,
    ) -> tuple[list[float], float, float, bool]:
        q_out = np.asarray(q_arr, dtype=np.float64).reshape(-1)[: self.dof]
        pm = self._periodic_mask_or_none()
        if pm is not None and reference_q is not None and q_out.size == self.dof:
            ref = np.asarray(reference_q, dtype=np.float64).reshape(-1)[: self.dof]
            if ref.size == self.dof:
                q_out = lift_periodic_nearest(q_out, ref, pm)
        q_sol = [round(float(v), 6) for v in q_out]
        q_eval: Any = self._wrap_periodic_q(q_sol)[0] if pm is not None else q_sol
        fk_p, fk_q = self.compute_fk(q_eval)
        fk_pos_err = float(np.linalg.norm(np.asarray(target_pos) - fk_p))
        fk_ori_err = orientation_error_rad(quat_wxyz_to_matrix(fk_q), quat_wxyz_to_matrix(target_quat))
        self_ok, _ = self.check_self_collision(q_eval)
        return q_sol, fk_pos_err, fk_ori_err, self_ok

    def _resolve_traj_self_collision(self, traj: np.ndarray, error: str | None) -> tuple[bool | None, str | None]:
        if error is not None:
            return None, error
        all_ok, tail_ok, bad_wp, max_cost = self._check_trajectory_self_collision(traj)
        if not tail_ok:
            return False, (
                f"Planned trajectory has robot self-collision near waypoint {bad_wp}/{len(traj) - 1} "
                f"(cost={max_cost:.4f})."
            )
        return all_ok, None

    def _clamp_q(self, q_arr: np.ndarray | list[float]) -> np.ndarray:
        arr = np.asarray(q_arr, dtype=np.float32).reshape(-1)[: self.dof].copy()
        if self._q_lo is not None and self._q_hi is not None:
            eps = np.float32(1e-4)
            mid = np.float32(0.5) * (self._q_lo + self._q_hi)
            lo = np.minimum(self._q_lo + eps, mid)
            hi = np.maximum(self._q_hi - eps, mid)
            arr = np.clip(arr, lo, hi)
        return arr

    def solve_ik(
        self,
        *,
        target_pos_base: np.ndarray,
        target_quat_wxyz_base: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        seed_q: np.ndarray | None = None,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
        retry_transient: bool = True,
    ) -> dict[str, Any]:
        del arm
        return self._run_solver(
            "solve_ik", ignore_obstacles, retry_transient,
            target_pos_base=target_pos_base, target_quat_wxyz_base=target_quat_wxyz_base,
            obstacles_base=obstacles_base, seed_q=seed_q,
        )

    def plan_motion(
        self,
        *,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        start_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
        max_waypoints: int = 48,
        max_attempts: int = 6,
        arm: str | None = None,
        ignore_obstacles: list[str] | None = None,
        attached_spheres: list[list[float]] | None = None,
        retry_transient: bool = True,
    ) -> dict[str, Any]:
        del arm
        extra = {"attached_spheres": attached_spheres} if attached_spheres else {}
        return self._run_solver(
            "plan_motion", ignore_obstacles, retry_transient, target_poses_base=target_poses_base, start_q=start_q,
            obstacles_base=obstacles_base, max_waypoints=max_waypoints, max_attempts=max_attempts, **extra,
        )

    def _dummy_cuboid(self) -> Any:
        return self._Cuboid(
            name="__eta_far_dummy__", dims=[0.01, 0.01, 0.01], pose=[50.0, 50.0, 50.0, 1.0, 0.0, 0.0, 0.0],
        )

    def _world_cuboids(self, obstacles_base: list[dict[str, Any]] | None) -> list[Any]:
        cuboids = []
        for idx, obs in enumerate(obstacles_base or ()):
            c = [float(v) for v in obs["center_base"]]
            d = [float(v) for v in obs["dims_m"]]
            q = [float(v) for v in obs.get("quat_wxyz_base", [1.0, 0.0, 0.0, 0.0])]
            cuboids.append(self._Cuboid(name=str(obs.get("name", f"obs_{idx}")), dims=d, pose=c + q))
        return cuboids or [self._dummy_cuboid()]


def _eval_trajectory_self_collision(
    traj: np.ndarray,
    dof: int,
    eval_points: Callable[[np.ndarray], np.ndarray],
) -> tuple[bool, bool, int, float]:
    """Check self-collision across all waypoints and segment midpoints of ``traj``."""
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or len(arr) == 0:
        return True, True, -1, 0.0
    pts = arr[:, :dof]
    if len(pts) >= 2:
        dense = np.empty((2 * len(pts) - 1, pts.shape[1]), dtype=np.float32)
        dense[0::2] = pts
        dense[1::2] = 0.5 * (pts[:-1] + pts[1:])
    else:
        dense = pts
    costs = np.asarray(eval_points(dense), dtype=np.float64).reshape(len(dense))
    max_all = float(np.max(costs))
    all_ok = max_all <= 1e-6
    if len(costs) <= 1:
        return all_ok, True, (0 if not all_ok else -1), max_all
    tail_costs = costs[1:]
    max_tail_rel = int(np.argmax(tail_costs))
    max_tail = float(tail_costs[max_tail_rel])
    tail_ok = max_tail <= 1e-6
    return all_ok, tail_ok, ((max_tail_rel + 2) // 2 if not tail_ok else -1), max_tail


class LocalCuroboV09Backend(_LocalCuroboBackend):
    """In-process cuRobo v0.9.0 (v2 API) planner with per-config CUDA caching."""

    _backend_label = backend_name = "curobo_v0.9"
    _retry_config_attr = "_MotionPlannerCfg"
    _retry_component = "planner"
    _retry_method = "_rebuild_planner_locked"

    def __init__(
        self,
        robot_yml_path: Path | str,
        *,
        tool_frame: str | None = None,
        use_cuda_graph: bool = False,
        lib_mode: bool = False,
    ) -> None:
        import torch  # type: ignore[import-untyped]
        from curobo.collision_checking import (  # type: ignore[import-untyped]
            RobotCollisionChecker,
            RobotCollisionCheckerCfg,
        )
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg  # type: ignore[import-untyped]
        from curobo.scene import Capsule, Cuboid, Cylinder, Scene, Sphere  # type: ignore[import-untyped]
        from curobo.types import GoalToolPose, JointState, Pose  # type: ignore[import-untyped]

        if not torch.cuda.is_available():
            raise RuntimeError("LocalCuroboV09Backend requires CUDA.")

        self._torch = torch
        self._Scene = Scene
        self._Cuboid = Cuboid
        self._Capsule = Capsule
        self._Sphere = Sphere
        self._Cylinder = Cylinder
        self._GoalToolPose = GoalToolPose
        self._JointState = JointState
        self._Pose = Pose
        self._MotionPlanner = MotionPlanner
        self._MotionPlannerCfg = MotionPlannerCfg
        self._RobotCollisionChecker = RobotCollisionChecker
        self._RobotCollisionCheckerCfg = RobotCollisionCheckerCfg
        self._lib_mode = lib_mode
        self._lib_ik_single = None
        self._lib_ik_batch = None
        self._lib_kin_jac = None
        self._active_attached_spheres: list[list[float]] | None = None
        self._lib_ik_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lib_planner_cache: OrderedDict[tuple[Any, ...], tuple[Any, str | None]] = OrderedDict()
        self._last_lib_scene_key: str | None = None
        self._use_cuda_graph = bool(use_cuda_graph)
        if not self._use_cuda_graph:
            _disable_curobo_runtime_cuda_graphs()
        self._lock = threading.RLock()

        self.robot_yml_path = Path(robot_yml_path).resolve()
        self._finger_variants: dict[float, LocalCuroboV09Backend] = {}
        self._variant_tmp_files: list[Path] = []
        self._effective_yml_path = _materialize_resolved_robot_yml(
            self.robot_yml_path, self._variant_tmp_files, tool_frame=tool_frame, attach_slots=True,
        )
        self._finger_half_width_m: float | None = None
        raw_periodic: Any = None
        try:
            raw_cfg = yaml.safe_load(self.robot_yml_path.read_text(encoding="utf-8"))
            raw_periodic = (raw_cfg or {}).get(_ETA_PERIODIC_JOINTS_KEY) if isinstance(raw_cfg, dict) else None
            lj = ((raw_cfg or {}).get("robot_cfg") or {}).get("kinematics", {}).get("lock_joints")
            if isinstance(lj, dict):
                for k, v in lj.items():
                    if "finger" in str(k):
                        self._finger_half_width_m = round(float(v), 4)
                        break
        except Exception as exc:
            _record_curobo_error("v09_init_metadata_error", "Failed to read finger lock_joints from v0.9 YAML", exc)

        with _CUDA_PLANNER_LOCK, self._lock:
            self._init_planner_and_checker_locked(use_cuda_graph=self._use_cuda_graph)
        kin_tfs = [str(x) for x in self._kin.tool_frames]
        self.tool_frame = (
            tool_frame if (tool_frame and (not kin_tfs or tool_frame in kin_tfs)) else kin_tfs[0]
        )
        self.joint_names = list(self._kin.joint_names)
        self.dof = len(self.joint_names)
        self._periodic_mask: np.ndarray | None = None
        if isinstance(raw_periodic, (list, tuple)) and len(raw_periodic) == self.dof:
            pm = np.asarray([bool(v) for v in raw_periodic], dtype=bool)
            if bool(np.any(pm)):
                self._periodic_mask = pm
        self._load_joint_limits(lambda: self._kin, "v0.9")

    def _init_planner_and_checker_locked(self, *, use_cuda_graph: bool) -> None:
        lib_mode = getattr(self, "_lib_mode", False)
        scene = self._Scene() if lib_mode else self._Scene(cuboid=[self._dummy_cuboid()])
        planner_options = {} if lib_mode else {
            "optimizer_collision_activation_distance": 0.005, "graph_planner_algorithm": "rrt",
        }
        mp_cfg = self._MotionPlannerCfg.create(
            robot=str(getattr(self, "_effective_yml_path", self.robot_yml_path)),
            scene_model=scene,
            collision_cache={"cuboid": CUROBO_WORLD_CUBOID_CACHE_CAPACITY, "mesh": 2,
                             "cylinder": _LIB_ROUND_PRIMITIVE_CAPACITY,
                             "capsule": _LIB_ROUND_PRIMITIVE_CAPACITY},
            use_cuda_graph=bool(use_cuda_graph),
            **planner_options,
        )
        self._planner = self._MotionPlanner(mp_cfg)
        self._kin = self._planner.kinematics
        self._lib_sphere_links = None
        self._last_lib_scene_key = None
        rcfg = self._planner.config.ik_solver_config.robot_config
        checker_options = (
            {"scene_collision_checker": self._planner.scene_collision_checker}
            if lib_mode else {"collision_activation_distance": 0.005}
        )
        rc_cfg = self._RobotCollisionCheckerCfg.load_from_config(
            robot_config=rcfg,
            scene_model=scene,
            n_cuboids=CUROBO_WORLD_CUBOID_CACHE_CAPACITY,
            **checker_options,
        )
        self._checker = self._RobotCollisionChecker(rc_cfg)

    def _destroy_lib_ik_locked(self) -> None:
        self._lib_kin_jac = None
        for attr in ("_lib_ik_single", "_lib_ik_batch"):
            ik = getattr(self, attr, None)
            if ik is not None:
                ik.destroy()
                setattr(self, attr, None)
        for cache_attr in ("_lib_ik_cache", "_lib_planner_cache"):
            cache = getattr(self, cache_attr, None)
            if isinstance(cache, dict):
                for entry in cache.values():
                    obj = entry[0] if isinstance(entry, tuple) else entry
                    if hasattr(obj, "destroy"):
                        try:
                            obj.destroy()
                        except Exception:
                            pass
                cache.clear()

    @contextlib.contextmanager
    def _with_attached_spheres_locked(
        self,
        attached_spheres: Sequence[Sequence[float]] | None,
        *,
        planner: Any = None,
        solver: Any = None,
    ):
        """Temporarily populate reserved ``eta_attached_object`` sphere slots on active kinematics configs."""
        spheres_list = [
            [float(s[0]), float(s[1]), float(s[2]), float(s[3])]
            for s in (attached_spheres or ())
        ][:_MAX_ATTACHED_SPHERES]
        if not spheres_list:
            yield
            return
        kparams_list: list[tuple[Any, Any]] = []
        seen_ids: set[int] = set()
        candidates: list[Any] = [
            getattr(self, "_kin", None),
            getattr(getattr(self, "_checker", None), "kinematics", None),
        ]
        for container in (planner, getattr(self, "_planner", None), solver):
            if container is None:
                continue
            candidates.append(getattr(container, "kinematics", None))
            for sub in ("ik_solver", "trajopt_solver", "graph_planner"):
                sub_obj = getattr(container, sub, None)
                if sub_obj is not None:
                    candidates.append(getattr(sub_obj, "kinematics", None))
        for kin in candidates:
            kp = getattr(kin, "kinematics_config", None) if kin is not None else None
            if kp is None or id(kp) in seen_ids:
                continue
            seen_ids.add(id(kp))
            lmap = getattr(kp, "link_name_to_idx_map", None)
            ls = getattr(kp, "link_spheres", None)
            if (
                isinstance(lmap, dict)
                and _ATTACHED_LINK_NAME in lmap
                and ls is not None
                and hasattr(kp, "get_sphere_index_from_link_name")
            ):
                try:
                    idx = kp.get_sphere_index_from_link_name(_ATTACHED_LINK_NAME)
                    if idx is not None and len(idx) > 0:
                        kparams_list.append((ls, idx))
                except Exception:
                    pass
        prev_active = getattr(self, "_active_attached_spheres", None)
        self._active_attached_spheres = spheres_list
        try:
            for ls, idx in kparams_list:
                n_slots = min(len(idx), _MAX_ATTACHED_SPHERES)
                for j in range(n_slots):
                    slot_i = idx[j]
                    vals = spheres_list[j] if j < len(spheres_list) else (0.0, 0.0, 0.0, -100.0)
                    if getattr(ls, "ndim", 0) == 3:
                        ls[:, slot_i, 0] = vals[0]
                        ls[:, slot_i, 1] = vals[1]
                        ls[:, slot_i, 2] = vals[2]
                        ls[:, slot_i, 3] = vals[3]
                    else:
                        ls[slot_i, 0] = vals[0]
                        ls[slot_i, 1] = vals[1]
                        ls[slot_i, 2] = vals[2]
                        ls[slot_i, 3] = vals[3]
            yield
        finally:
            self._active_attached_spheres = prev_active
            for ls, idx in kparams_list:
                n_slots = min(len(idx), _MAX_ATTACHED_SPHERES)
                for j in range(n_slots):
                    slot_i = idx[j]
                    if getattr(ls, "ndim", 0) == 3:
                        ls[:, slot_i, 0] = 0.0
                        ls[:, slot_i, 1] = 0.0
                        ls[:, slot_i, 2] = 0.0
                        ls[:, slot_i, 3] = -100.0
                    else:
                        ls[slot_i, 0] = 0.0
                        ls[slot_i, 1] = 0.0
                        ls[slot_i, 2] = 0.0
                        ls[slot_i, 3] = -100.0

    def _rebuild_planner_locked(self, *, use_cuda_graph: bool | None = None) -> None:
        if use_cuda_graph is not None:
            self._use_cuda_graph = bool(use_cuda_graph)
        if not getattr(self, "_use_cuda_graph", False):
            _disable_curobo_runtime_cuda_graphs()
        self._destroy_lib_ik_locked()
        self._last_lib_scene_key = None
        if getattr(self, "_planner", None) is not None and hasattr(self._planner, "destroy"):
            try:
                self._planner.destroy()
            except Exception:
                logger.warning("Failed to destroy cuRobo v0.9 planner before rebuild", exc_info=True)
        self._planner = self._checker = self._kin = None
        _reset_cuda_stream_state(getattr(self, "_torch", None))
        self._init_planner_and_checker_locked(use_cuda_graph=getattr(self, "_use_cuda_graph", False))

    def sync_gripper_half_width(
        self, finger_half_width_m: float, *, arm: str | None = None
    ) -> "LocalCuroboV09Backend":
        """Return a cached backend matching quantized ``finger_half_width_m``."""
        del arm
        hw = _quantize_finger_half_width(finger_half_width_m)
        if self._finger_half_width_m is None or abs(hw - self._finger_half_width_m) < 1e-4:
            return self
        with _CUDA_PLANNER_LOCK, self._lock:
            cached = self._finger_variants.get(hw)
            if cached is not None:
                self._finger_variants[hw] = self._finger_variants.pop(hw)
                return cached
            import tempfile

            rcfg = copy.deepcopy(yaml.safe_load(self.robot_yml_path.read_text(encoding="utf-8")))
            resolve_relative_urdf_in_yml_dict(rcfg, self.robot_yml_path.parent)
            _apply_finger_half_width_to_yml_dict(rcfg, hw)
            fd, tmp_name = tempfile.mkstemp(prefix=f"eta_curobo_fw_{hw:.3f}_", suffix=".yml")
            os.close(fd)
            tmp_p = Path(tmp_name)
            tmp_p.write_text(yaml.safe_dump(rcfg, sort_keys=False), encoding="utf-8")
            self._variant_tmp_files.append(tmp_p)
            variant = LocalCuroboV09Backend(
                tmp_p,
                tool_frame=self.tool_frame,
                use_cuda_graph=getattr(self, "_use_cuda_graph", False),
            )
            while len(self._finger_variants) >= _MAX_FINGER_VARIANTS:
                oldest_hw = next(iter(self._finger_variants))
                evicted = self._finger_variants.pop(oldest_hw)
                if evicted is not self and hasattr(evicted, "destroy"):
                    try:
                        evicted.destroy()
                    except Exception as exc:
                        _record_curobo_error(
                            "v09_destroy_error",
                            "Failed to destroy evicted finger variant backend",
                            exc,
                        )
            self._finger_variants[hw] = variant
            return variant

    def _robot_spheres(self, q_batch: np.ndarray, *, single: bool = False) -> np.ndarray:
        with self._lock:
            joint_values = q_batch.tolist()
            t_q = self._torch.tensor([joint_values] if single else joint_values, device="cuda", dtype=self._torch.float32)
            js = self._JointState.from_position(t_q, joint_names=self.joint_names)
            st = self._kin.compute_kinematics(js)
            return st.robot_spheres.detach().cpu().numpy()

    def _tip_sphere_mask(self, n_spheres: int) -> np.ndarray:
        """Boolean mask identifying distal finger/wiper tip spheres eligible for near-surface retreat."""
        mask = np.zeros(n_spheres, dtype=bool)
        kc = getattr(self._kin, "kinematics_config", None)
        lmap = getattr(kc, "link_name_to_idx_map", None) if kc is not None else None
        if kc is None or not isinstance(lmap, dict) or not hasattr(kc, "get_sphere_index_from_link_name"):
            return mask
        if self.tool_frame == "wiper_tip":
            tip_links: tuple[str, ...] = ("panda_hand",)
            distal_only: set[str] = set()
        else:
            has_aloha_tcp = ("fl_tcp" in lmap) or ("fr_tcp" in lmap)
            tip_links = (
                ("panda_leftfinger", "panda_rightfinger", "fl_tcp", "fr_tcp", "left_l6", "right_l6")
                if has_aloha_tcp
                else ("panda_leftfinger", "panda_rightfinger", "fl_link6", "fr_link6", "left_l6", "right_l6")
            )
            distal_only = {"panda_leftfinger", "panda_rightfinger"}
        matched_any = False
        for ln in tip_links:
            if ln not in lmap:
                continue
            valid_idx = _valid_sphere_indices(kc, ln, n_spheres)
            if len(valid_idx) > 0:
                if ln in distal_only and len(valid_idx) > 1:
                    valid_idx = valid_idx[:1]
                mask[valid_idx] = True
                matched_any = True
        if not matched_any and "panda_hand" in lmap:
            valid_idx = _valid_sphere_indices(kc, "panda_hand", n_spheres)
            mask[valid_idx] = True
        return mask

    def _sphere_link_names(self, n_spheres: int) -> list[str | None]:
        """Map each robot collision sphere index to its exact URDF link name (fail-closed to None)."""
        out: list[str | None] = [None] * n_spheres
        kc = getattr(self._kin, "kinematics_config", None)
        lmap = getattr(kc, "link_name_to_idx_map", None) if kc is not None else None
        if kc is None or not isinstance(lmap, dict) or not hasattr(kc, "get_sphere_index_from_link_name"):
            return out
        for ln in lmap:
            for s_idx in _valid_sphere_indices(kc, ln, n_spheres):
                out[int(s_idx)] = str(ln)
        return out

    def _pop_colliding_links(self, hit_names: Sequence[str] | None) -> dict[str, list[str]]:
        """Consume the exact per-obstacle colliding link map recorded by the last collision check."""
        raw = getattr(self, "_last_colliding_links", None)
        self._last_colliding_links = {}
        if not isinstance(raw, dict) or not hit_names:
            return {}
        allowed = set(hit_names)
        return {k: list(v) for k, v in raw.items() if k in allowed and v}

    @staticmethod
    def _recess_cuboid_face(
        obs_copy: dict[str, Any],
        pts_hit: np.ndarray,
        recess_m: float,
        *,
        min_dims: np.ndarray | None = None,
    ) -> None:
        c_b = np.asarray(obs_copy["center_base"], dtype=np.float64).reshape(3)
        dims_new = np.asarray(obs_copy["dims_m"], dtype=np.float64).reshape(3).copy()
        half = 0.5 * dims_new
        q_obs = obs_copy.get("quat_wxyz_base")
        R = quat_wxyz_to_matrix(q_obs) if q_obs is not None else np.eye(3, dtype=np.float64)
        local_mean = np.mean((pts_hit - c_b) @ R, axis=0)
        ax = int(np.argmax(np.abs(local_mean) - half))
        side = 1.0 if local_mean[ax] >= 0.0 else -1.0
        floor_dim = float(min_dims[ax]) if min_dims is not None else 0.002
        recess_eff = min(float(recess_m), max(0.0, float(dims_new[ax]) - floor_dim))
        dims_new[ax] = max(floor_dim, float(dims_new[ax]) - recess_eff)
        local_shift = np.zeros(3, dtype=np.float64)
        local_shift[ax] = -0.5 * side * recess_eff
        obs_copy["dims_m"] = dims_new.tolist()
        obs_copy["center_base"] = (c_b + R @ local_shift).tolist()

    def _colliding_obstacle_details(
        self,
        q_arm: np.ndarray | list[float] | None,
        obstacles_base: list[dict[str, Any]] | None,
        *,
        activation_dist_m: float = 0.005,
        near_surface_tol_m: float = 0.008,
        for_start: bool = False,
    ) -> tuple[list[str], bool, list[dict[str, Any]] | None]:
        """Return hit names, retreat eligibility, and the optional recessed world.

        The start gate counts penetrating contacts and contacts eligible for retreat.
        """
        self._last_colliding_links: dict[str, list[str]] = {}
        if q_arm is None or not obstacles_base:
            return [], False, None
        valid_obs = _indexed_collision_obstacles(obstacles_base)
        if not valid_obs:
            return [], False, None
        q_arr = self._clamp_q(q_arm)
        sp = self._robot_spheres(q_arr, single=True).reshape(-1, 4)
        active_mask = sp[:, 3] > 0.0
        valid_sp = sp[active_mask]
        if len(valid_sp) == 0:
            return [], False, None
        tip_mask = self._tip_sphere_mask(len(sp))[active_mask]
        sphere_links = self._sphere_link_names(len(sp))
        active_links = [sphere_links[int(i)] for i in np.flatnonzero(active_mask)]
        pts = valid_sp[:, :3].astype(np.float64)
        radii = valid_sp[:, 3].astype(np.float64)
        hits: list[str] = []
        links_by_obs: dict[str, list[str]] = {}
        retreat_ok = True
        recess_specs: dict[int, tuple[np.ndarray, float]] = {}
        margin_retreat_specs: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}
        for idx, obs in valid_obs:
            clearance = _cuboid_clearance(pts, radii, obs)
            is_support = bool(obs.get("is_static_support"))
            hit_mask = clearance < float(activation_dist_m)
            if for_start and is_support:
                hit_mask &= tip_mask | (clearance <= 0.0)
            if not bool(np.any(hit_mask)):
                continue
            tip_only = bool(np.all(tip_mask[hit_mask]))
            min_clearance = float(np.min(clearance[hit_mask]))
            max_pen_m = -min_clearance
            raw_dims_val = obs.get("raw_dims_m")
            if raw_dims_val is not None:
                raw_dims_arr = np.asarray(raw_dims_val, dtype=np.float64).reshape(3)
                raw_clearance = _cuboid_clearance(pts, radii, obs, dims=raw_dims_arr)
                min_clr_raw = float(np.min(raw_clearance))
            else:
                raw_dims_arr = None
                min_clr_raw = min_clearance
            if is_support and tip_only and max_pen_m < float(near_surface_tol_m):
                recess_specs[idx] = (pts[hit_mask], max_pen_m)
            elif (
                not is_support
                and raw_dims_arr is not None
                and min_clr_raw >= float(activation_dist_m)
            ):
                margin_retreat_specs[idx] = (pts[hit_mask], max_pen_m, raw_dims_arr)
            elif not for_start or min_clearance <= 0.0:
                retreat_ok = False
            else:
                continue
            obs_name = str(obs.get("name") or f"obs_{idx}")
            hits.append(obs_name)
            hit_links = sorted({active_links[int(j)] for j in np.flatnonzero(hit_mask) if active_links[int(j)]})
            if hit_links:
                links_by_obs[obs_name] = sorted(set(links_by_obs.get(obs_name, ())) | set(hit_links))
        self._last_colliding_links = links_by_obs
        if not hits:
            return [], False, None
        if not retreat_ok:
            return hits, False, None
        plan_obs = [dict(obs) for obs in obstacles_base]
        for idx, (pts_hit, max_pen_m) in recess_specs.items():
            recess_m = min(0.015, max(0.001, max_pen_m + float(activation_dist_m) + 0.0015))
            self._recess_cuboid_face(plan_obs[idx], pts_hit, recess_m)
        for idx, (pts_hit, max_pen_m, raw_dims_arr) in margin_retreat_specs.items():
            obs_copy = plan_obs[idx]
            orig_center = list(obs_copy["center_base"])
            recess_m = max(0.001, max_pen_m + float(activation_dist_m) + 0.0015)
            # Recess at most half of (dims_m - raw_dims_m) on the intruded face so the
            # opposite face stays fully inflated and the recessed face stays >= raw_dims_m.
            dims_arr = np.asarray(obs_copy["dims_m"], dtype=np.float64).reshape(3)
            min_face_dims = np.maximum(0.002, 0.5 * (dims_arr + raw_dims_arr))
            self._recess_cuboid_face(obs_copy, pts_hit, recess_m, min_dims=min_face_dims)
            check_clearance = _cuboid_clearance(pts, radii, obs_copy)
            if float(np.min(check_clearance)) < float(activation_dist_m):
                obs_copy["dims_m"] = raw_dims_arr.tolist()
                obs_copy["center_base"] = orig_center
        return hits, True, plan_obs

    def _colliding_obstacle_names(
        self,
        q_arm: np.ndarray | list[float] | None,
        obstacles_base: list[dict[str, Any]] | None,
        *,
        activation_dist_m: float = 0.005,
    ) -> list[str]:
        hits, _, _ = self._colliding_obstacle_details(
            q_arm, obstacles_base, activation_dist_m=activation_dist_m
        )
        return hits

    def _validate_retreat_trajectory_against_original_obstacles(
        self,
        traj: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None,
        *,
        activation_dist_m: float = 0.005,
        near_surface_tol_m: float = 0.008,
        max_step_rad: float = 0.05,
        allow_near_surface_tip_retreat: bool = True,
    ) -> list[str]:
        """Verify trajectory (including 0.05 rad interpolated steps) keeps links clear."""
        valid_obs = _indexed_collision_obstacles(obstacles_base)
        if not valid_obs or len(traj) == 0:
            return []
        traj_arr = np.asarray(traj, dtype=np.float64)
        dense_pts: list[np.ndarray] = [self._clamp_q(traj_arr[0])]
        step_lim = max(1e-3, float(max_step_rad))
        for idx_seg in range(len(traj_arr) - 1):
            q_a = self._clamp_q(traj_arr[idx_seg])
            q_b = self._clamp_q(traj_arr[idx_seg + 1])
            max_dq = float(np.max(np.abs(q_b - q_a))) if q_a.size else 0.0
            n_sub = max(1, int(math.ceil(max_dq / step_lim)))
            for s in range(1, n_sub + 1):
                frac = s / float(n_sub)
                dense_pts.append(self._clamp_q((1.0 - frac) * q_a + frac * q_b))
        q_batch = np.asarray(dense_pts, dtype=np.float32)
        sp_raw = self._robot_spheres(q_batch)
        n_wp = len(q_batch)
        if sp_raw.shape[0] == n_wp:
            sp_all = sp_raw.reshape(n_wp, -1, 4)
        else:
            sp_one = sp_raw.reshape(1, -1, 4)
            sp_all = np.broadcast_to(sp_one, (n_wp, sp_one.shape[1], 4))
        active_mask = sp_all[0, :, 3] > 0.0
        if not bool(np.any(active_mask)):
            return []
        tip_mask = self._tip_sphere_mask(sp_all.shape[1])[active_mask]
        withdraw_end = min(n_wp - 1, max(2, n_wp // 2))
        cleared_obs: dict[str, bool] = {}
        prev_buf_clr: dict[str, tuple[float, float]] = {}
        bad_obs: list[str] = []
        for wp_idx in range(n_wp):
            pts = sp_all[wp_idx, active_mask, :3].astype(np.float64)
            radii = sp_all[wp_idx, active_mask, 3].astype(np.float64)
            for idx, obs in valid_obs:
                name = str(obs.get("name") or f"obs_{idx}")
                clearance = _cuboid_clearance(pts, radii, obs)
                hit_mask = clearance < float(activation_dist_m)
                is_support = bool(obs.get("is_static_support"))
                if allow_near_surface_tip_retreat and is_support:
                    hit_mask &= tip_mask | (clearance <= 0.0)
                raw_dims_val = obs.get("raw_dims_m")
                if raw_dims_val is not None:
                    raw_clearance = _cuboid_clearance(pts, radii, obs, dims=raw_dims_val)
                    min_clr_raw = float(np.min(raw_clearance))
                else:
                    min_clr_raw = float(np.min(clearance))

                if not bool(np.any(hit_mask)):
                    if not is_support and raw_dims_val is not None and min_clr_raw < float(activation_dist_m):
                        bad_obs.append(name)
                    else:
                        cleared_obs[name] = True
                    continue

                if not allow_near_surface_tip_retreat:
                    bad_obs.append(name)
                    continue

                if is_support:
                    non_tip_hit = bool(np.any(hit_mask & (~tip_mask)))
                    max_pen = float(np.max(-clearance[hit_mask]))
                    if (
                        non_tip_hit
                        or cleared_obs.get(name, False)
                        or wp_idx >= withdraw_end
                        or max_pen >= float(near_surface_tol_m)
                    ):
                        bad_obs.append(name)
                    else:
                        cleared_obs[name] = False
                    continue

                if raw_dims_val is None or min_clr_raw < float(activation_dist_m):
                    bad_obs.append(name)
                    continue
                if cleared_obs.get(name, False) or wp_idx >= withdraw_end:
                    bad_obs.append(name)
                    continue
                min_clr_dims = float(np.min(clearance))
                prev = prev_buf_clr.get(name)
                if prev is not None and (
                    min_clr_dims < prev[0] - 1e-4 or min_clr_raw < prev[1] - 1e-4
                ):
                    bad_obs.append(name)
                    continue
                prev_buf_clr[name] = (
                    (max(prev[0], min_clr_dims), max(prev[1], min_clr_raw))
                    if prev is not None
                    else (min_clr_dims, min_clr_raw)
                )
                cleared_obs[name] = False
        return sorted(set(bad_obs))

    def _goal_tool_pose(self, p_b: np.ndarray, q_b: np.ndarray) -> tuple[Any, list[float], list[float]]:
        p_list = [float(v) for v in np.asarray(p_b, dtype=np.float64).reshape(3)]
        q_list = [float(v) for v in normalize_quat_wxyz(q_b)]
        goal = self._GoalToolPose.from_poses({self.tool_frame: self._Pose.from_list(p_list + q_list)})
        return goal, p_list, q_list

    def _solve_pose_ik_locked(self, goal: Any, seed_q: np.ndarray | None) -> Any:
        cur_js = None
        seed_config = None
        if seed_q is not None:
            s_arr = self._clamp_q(seed_q)
            t_seed = self._torch.tensor([s_arr.tolist()], device="cuda", dtype=self._torch.float32)
            cur_js = self._JointState.from_position(t_seed, joint_names=self.joint_names)
            seed_config = t_seed.unsqueeze(1)
        return self._planner.ik_solver.solve_pose(goal, current_state=cur_js, seed_config=seed_config)

    def _solve_unconstrained_ik_q_locked(
        self,
        pose_base: tuple[np.ndarray, np.ndarray],
        seed_q: np.ndarray | None,
    ) -> np.ndarray | None:
        self._update_world(None)
        p_b, q_b = pose_base
        goal, _, _ = self._goal_tool_pose(p_b, q_b)
        res = self._solve_pose_ik_locked(goal, seed_q)
        if res is None or not bool(res.success.any()):
            return None
        q_t = res.js_solution.position.reshape(-1, res.js_solution.position.shape[-1])[0, : self.dof]
        return q_t.detach().cpu().numpy().astype(np.float64)

    def _diagnose_plan_goal_collision_locked(
        self,
        pose_base: tuple[np.ndarray, np.ndarray],
        seed_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None,
        target_idx: int,
    ) -> list[str]:
        try:
            q_free = self._solve_unconstrained_ik_q_locked(pose_base, seed_q)
        finally:
            try:
                self._update_world(obstacles_base)
            except Exception as exc:
                raise RuntimeError(
                    f"cuRobo could not restore the original collision world after IK for target {target_idx}"
                ) from exc
        return self._colliding_obstacle_names(q_free, obstacles_base) if q_free is not None else []

    def _build_scene(self, obstacles_base: list[dict[str, Any]] | None) -> Any:
        return self._Scene(cuboid=self._world_cuboids(obstacles_base))

    @staticmethod
    def _lib_scene_key(scene_dict: dict[str, Any]) -> str:
        return json.dumps({k: v for k, v in (scene_dict or {}).items() if v}, sort_keys=True, separators=(",", ":"))

    def _build_lib_scene(self, scene_dict: dict[str, Any]) -> Any:
        spheres = [self._Sphere(**item) for item in scene_dict.get("sphere", [])]
        # 0.9.0 accepts Sphere in Scene, but its collision loader only loads
        # capsules, cuboids, cylinders, meshes and voxels. A zero-length capsule
        # uses the native analytic sphere distance, including in swept checks.
        capsules = [self._Capsule(**item) for item in scene_dict.get("capsule", [])] + [
            self._Capsule(name=s.name, pose=s.pose, radius=s.radius) for s in spheres
        ]
        return self._Scene(
            cuboid=[self._Cuboid(**item) for item in scene_dict.get("cuboid", [])],
            sphere=spheres,
            capsule=capsules,
            cylinder=[self._Cylinder(**item) for item in scene_dict.get("cylinder", [])],
        )

    def _lib_update_world(self, scene_dict: dict[str, Any]) -> None:
        key = self._lib_scene_key(scene_dict)
        if key == getattr(self, "_last_lib_scene_key", None):
            return
        scene = self._build_lib_scene(scene_dict)
        # Invalidate before update_world so a failed load never poisons the cache.
        # The lib IK and collision checker use the planner's same collision buffers.
        self._last_lib_scene_key = None
        self._planner.update_world(scene)
        self._last_lib_scene_key = key

    def _lib_tensor(self, values: Any) -> Any:
        return self._torch.as_tensor(values, device="cuda", dtype=self._torch.float32)

    def _lib_joints(self, q: Any, *, matrix: bool = False, clamp: bool = False) -> Any:
        values = q if isinstance(q, dict) else {"position": q}
        raw_position = values["position"]
        names = values.get("joint_names")
        reorder_idx: list[int] | None = None
        if names is not None and names != self.joint_names:
            if (
                isinstance(names, list)
                and len(set(names)) == len(names)
                and all(jn in names for jn in self.joint_names)
            ):
                reorder_idx = [names.index(jn) for jn in self.joint_names]
            else:
                raise ValueError("joint_names must match the robot joint order")
        if reorder_idx is not None:
            pos_arr = np.asarray(raw_position)
            if pos_arr.ndim == 0 or pos_arr.shape[-1] != len(names):
                raise ValueError(
                    f"position width ({pos_arr.shape[-1] if pos_arr.ndim else 0}) does not match joint_names ({len(names)})"
                )
            raw_position = np.take(pos_arr, reorder_idx, axis=-1)
        if clamp:
            raw_position = np.asarray(raw_position)
            if raw_position.size and raw_position.ndim and raw_position.shape[-1] == self.dof:
                rows = raw_position.reshape(-1, self.dof)
                raw_position = np.stack([self._clamp_q(row) for row in rows]).reshape(raw_position.shape)
        position = self._lib_tensor(raw_position)
        if position.ndim == 0 or position.shape[-1] != self.dof:
            raise ValueError(
                f"expected {self.dof} active robot joints ({self.joint_names}), "
                f"got {position.shape[-1] if position.ndim else 0} "
                f"(locked joints in lock_joints are excluded; pass joint_names or slice [..., :{self.dof}] "
                "if forwarding a full-robot JointState)"
            )
        if matrix and position.ndim == 1:
            position = position.unsqueeze(0)
        state = self._JointState.from_position(position, joint_names=self.joint_names)
        for name in ("velocity", "acceleration", "jerk", "dt"):
            if name in values:
                raw_val = values[name]
                if reorder_idx is not None and name != "dt":
                    val_arr = np.asarray(raw_val)
                    if val_arr.ndim >= 1 and val_arr.shape[-1] == len(names):
                        raw_val = np.take(val_arr, reorder_idx, axis=-1)
                tensor = self._lib_tensor(raw_val)
                if matrix and name != "dt" and tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
                setattr(state, name, tensor)
        return state

    def _lib_goal(self, poses_by_frame: dict[str, Any]) -> Any:
        frames = list(poses_by_frame)
        frame_poses = []
        for frame in frames:
            values = self._lib_tensor(poses_by_frame[frame])
            frame_poses.append(values.reshape(-1, 1, 1, 7) if values.ndim <= 2 else values)
        poses = self._torch.stack(frame_poses, dim=2)
        return self._GoalToolPose(frames, poses[..., :3].contiguous(), poses[..., 3:].contiguous())

    @staticmethod
    def _goal_num_goalset(goal: Any) -> int:
        ng = getattr(goal, "num_goalset", None)
        if isinstance(ng, int) and ng >= 1:
            return ng
        pos = getattr(goal, "position", None)
        if pos is not None and getattr(pos, "ndim", 0) >= 5:
            return max(1, int(pos.shape[3]))
        return 1

    def _create_lib_ik_locked(
        self,
        ik_cls: Any,
        ik_cfg_cls: Any,
        max_batch_size: int,
        *,
        max_goalset: int = 1,
        num_seeds: int = 32,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        optimizer_collision_activation_distance: float = 0.01,
        random_seed: int = 123,
        scene_collision_checker: Any = None,
    ) -> Any:
        try:
            rcfg = self._planner.config.ik_solver_config.robot_config
            cfg_kw: dict[str, Any] = {
                "robot": rcfg,
                "use_cuda_graph": False,
                "max_batch_size": int(max_batch_size),
                "num_seeds": int(num_seeds),
                "position_tolerance": float(position_tolerance),
                "orientation_tolerance": float(orientation_tolerance),
                "optimizer_collision_activation_distance": float(optimizer_collision_activation_distance),
                "random_seed": int(random_seed),
            }
            if int(max_goalset) > 1:
                cfg_kw["max_goalset"] = int(max_goalset)
            config = ik_cfg_cls.create(**cfg_kw)
            checker = scene_collision_checker if scene_collision_checker is not None else self._planner.scene_collision_checker
            return ik_cls(config, scene_collision_checker=checker)
        except ValueError as exc:
            raise RuntimeError(f"cuRobo IK solver setup failed: {exc}") from exc

    def _get_or_create_lib_planner_locked(
        self,
        *,
        scene_dict: dict[str, Any],
        max_goalset: int = 1,
        num_ik_seeds: int | None = None,
        num_trajopt_seeds: int | None = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        interpolation_dt: float = 0.025,
        optimizer_collision_activation_distance: float = 0.01,
        random_seed: int = 123,
    ) -> Any:
        eff_max_goalset = 1 if int(max_goalset) <= 1 else _bucket_capacity(int(max_goalset), _LIB_GOALSET_BUCKETS)
        eff_ik_seeds = None if num_ik_seeds in (None, 32) else int(num_ik_seeds)
        eff_to_seeds = None if num_trajopt_seeds in (None, 4) else int(num_trajopt_seeds)
        is_default = (
            eff_max_goalset == 1
            and eff_ik_seeds is None
            and eff_to_seeds is None
            and position_tolerance == 0.005
            and orientation_tolerance == 0.05
            and interpolation_dt == 0.025
            and optimizer_collision_activation_distance == 0.01
            and random_seed == 123
        )
        if is_default:
            self._lib_update_world(scene_dict)
            return self._planner

        cache = getattr(self, "_lib_planner_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._lib_planner_cache = cache
        cfg_key = (
            eff_max_goalset,
            eff_ik_seeds,
            eff_to_seeds,
            float(position_tolerance),
            float(orientation_tolerance),
            float(interpolation_dt),
            float(optimizer_collision_activation_distance),
            int(random_seed),
        )
        scene_key = self._lib_scene_key(scene_dict)
        if cfg_key in cache:
            planner, last_skey = cache[cfg_key]
            cache.move_to_end(cfg_key)
            if last_skey != scene_key:
                cache[cfg_key] = (planner, None)
                planner.update_world(self._build_lib_scene(scene_dict))
                cache[cfg_key] = (planner, scene_key)
            return planner

        while len(cache) >= 2:
            _, (old_planner, _) = cache.popitem(last=False)
            if hasattr(old_planner, "destroy"):
                try:
                    old_planner.destroy()
                except Exception:
                    pass
            old_planner = None
        scene = self._build_lib_scene(scene_dict)
        mp_kw: dict[str, Any] = {
            "robot": str(getattr(self, "_effective_yml_path", self.robot_yml_path)),
            "scene_model": scene,
            "collision_cache": {
                "cuboid": CUROBO_WORLD_CUBOID_CACHE_CAPACITY,
                "mesh": 2,
                "cylinder": _LIB_ROUND_PRIMITIVE_CAPACITY,
                "capsule": _LIB_ROUND_PRIMITIVE_CAPACITY,
            },
            "use_cuda_graph": False,
            "position_tolerance": float(position_tolerance),
            "orientation_tolerance": float(orientation_tolerance),
            "interpolation_dt": float(interpolation_dt),
            "optimizer_collision_activation_distance": float(optimizer_collision_activation_distance),
            "random_seed": int(random_seed),
        }
        if eff_max_goalset > 1:
            mp_kw["max_goalset"] = eff_max_goalset
        if eff_ik_seeds is not None:
            mp_kw["num_ik_seeds"] = eff_ik_seeds
        if eff_to_seeds is not None:
            mp_kw["num_trajopt_seeds"] = eff_to_seeds
        mp_cfg = self._MotionPlannerCfg.create(**mp_kw)
        planner = self._MotionPlanner(mp_cfg)
        cache[cfg_key] = (planner, scene_key)
        return planner

    # The dispatcher holds _CUDA_PLANNER_LOCK throughout these raw operations.
    def lib_metadata(self) -> dict[str, Any]:
        jl = self._kin.get_joint_limits()
        return {
            "joint_names": list(self.joint_names),
            "dof": int(self.dof),
            "tool_frames": list(self._kin.tool_frames),
            "default_joint_state": _lib_solver_result(self._kin.default_joint_state, JointState),
            "joint_limits": None if jl is None else {
                name: _lib_array(getattr(jl, name, None))
                for name in ("joint_names", "position", "velocity", "acceleration", "jerk", "effort")
            },
        }

    def lib_compute_kinematics(self, q_batch: Any, scene_dict: dict[str, Any] | None = None,
                               tool_frames: list[str] | None = None,
                               compute_spheres: bool = True,
                               compute_jacobian: bool = False) -> dict[str, Any]:
        del scene_dict
        kin = self._kin
        if compute_jacobian:
            kin_jac = getattr(self, "_lib_kin_jac", None)
            if kin_jac is None:
                kin_cfg = getattr(self._kin, "config", None)
                if kin_cfg is not None:
                    try:
                        from curobo.kinematics import Kinematics as NativeKinematics  # type: ignore[import-untyped]

                        kin_jac = NativeKinematics(kin_cfg, compute_jacobian=True)
                        self._lib_kin_jac = kin_jac
                    except Exception:
                        kin_jac = None
            if kin_jac is not None:
                kin = kin_jac
        state = kin.compute_kinematics(self._lib_joints(q_batch))
        poses = state.tool_poses
        orig_frames = list(getattr(poses, "tool_frames", ()) or ())
        if tool_frames is not None:
            poses = poses.reorder_links(tool_frames)
        out: dict[str, Any] = {
            "tool_frames": poses.tool_frames,
            "position": _lib_array(poses.position),
            "quaternion": _lib_array(poses.quaternion),
            "robot_spheres": _lib_array(state.robot_spheres) if compute_spheres else None,
        }
        if out["robot_spheres"] is not None:
            if getattr(self, "_lib_sphere_links", None) is None:
                self._lib_sphere_links = self._sphere_link_names(state.robot_spheres.shape[-2])
            out["sphere_links"] = self._lib_sphere_links
        if compute_jacobian:
            jac = getattr(state, "tool_jacobians", None)
            if jac is not None and tool_frames is not None and orig_frames and list(tool_frames) != orig_frames:
                jac_arr = _array(jac)
                if jac_arr is not None and jac_arr.ndim >= 3:
                    idx_map = {name: i for i, name in enumerate(orig_frames)}
                    order = [idx_map[name] for name in tool_frames if name in idx_map]
                    if len(order) == len(tool_frames):
                        jac = np.take(jac_arr, order, axis=-3)
            out["tool_jacobians"] = _lib_array(jac)
        return out

    def _lib_ordered_position_and_meta(
        self, q: Any
    ) -> tuple[np.ndarray, dict[str, Any], list[int] | None, list[str] | None]:
        values = q if isinstance(q, dict) else {"position": q}
        raw_position = values["position"]
        names = values.get("joint_names")
        reorder_idx: list[int] | None = None
        if names is not None and names != self.joint_names:
            if (
                isinstance(names, list)
                and len(set(names)) == len(names)
                and all(jn in names for jn in self.joint_names)
            ):
                reorder_idx = [names.index(jn) for jn in self.joint_names]
            else:
                raise ValueError("joint_names must match the robot joint order")
        pos_arr = np.asarray(raw_position, dtype=np.float64)
        if reorder_idx is not None:
            if pos_arr.ndim == 0 or pos_arr.shape[-1] != len(names):
                raise ValueError(
                    f"position width ({pos_arr.shape[-1] if pos_arr.ndim else 0}) does not match joint_names ({len(names)})"
                )
            pos_arr = np.take(pos_arr, reorder_idx, axis=-1)
        if pos_arr.ndim == 0 or pos_arr.shape[-1] != self.dof:
            raise ValueError(
                f"expected {self.dof} active robot joints ({self.joint_names}), "
                f"got {pos_arr.shape[-1] if pos_arr.ndim else 0} "
                f"(locked joints in lock_joints are excluded; pass joint_names or slice [..., :{self.dof}] "
                "if forwarding a full-robot JointState)"
            )
        return pos_arr, values, reorder_idx, names

    def _lib_replace_position(self, q: Any, new_position: np.ndarray) -> Any:
        _, values, reorder_idx, names = self._lib_ordered_position_and_meta(q)
        if not isinstance(q, dict):
            return new_position
        updated: dict[str, Any] = {"position": new_position, "joint_names": list(self.joint_names)}
        for name in ("velocity", "acceleration", "jerk", "dt"):
            if name in values:
                raw_val = values[name]
                if reorder_idx is not None and names is not None and name != "dt":
                    val_arr = np.asarray(raw_val)
                    if val_arr.ndim >= 1 and val_arr.shape[-1] == len(names):
                        raw_val = np.take(val_arr, reorder_idx, axis=-1)
                updated[name] = raw_val
        return updated

    @staticmethod
    def _broadcast_batch_dof(vec_2d: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray | None:
        dof = vec_2d.shape[-1]
        if len(target_shape) == 0 or target_shape[-1] != dof:
            return None
        if len(target_shape) == 1:
            return vec_2d[0]
        b = vec_2d.shape[0]
        if target_shape[0] == b:
            return vec_2d.reshape((b,) + (1,) * (len(target_shape) - 2) + (dof,))
        if b == 1:
            return vec_2d[0].reshape((1,) * (len(target_shape) - 1) + (dof,))
        return None

    def _lib_apply_periodic_output(
        self,
        out: dict[str, Any],
        *,
        add_offset: np.ndarray | None = None,
        lift_ref: np.ndarray | None = None,
        include_raw_arrays: bool = False,
    ) -> None:
        pm = self._periodic_mask_or_none()
        if pm is None or not isinstance(out, dict):
            return
        vec_2d = (
            np.asarray(add_offset, dtype=np.float64).reshape(-1, self.dof)
            if add_offset is not None
            else (
                np.asarray(lift_ref, dtype=np.float64).reshape(-1, self.dof)
                if lift_ref is not None
                else None
            )
        )
        if vec_2d is None:
            return

        def _transform_active(arr_active: np.ndarray) -> np.ndarray | None:
            bcast = self._broadcast_batch_dof(vec_2d, arr_active.shape)
            if bcast is None:
                return None
            if add_offset is not None:
                return arr_active + bcast
            return lift_periodic_nearest(arr_active, bcast, pm)

        def _transform_js_dict(js_dict: Any) -> None:
            if not isinstance(js_dict, dict):
                return
            if isinstance(js_dict.get("joint_state"), dict):
                _transform_js_dict(js_dict["joint_state"])
            if js_dict.get("position") is None:
                return
            pos = np.asarray(js_dict["position"], dtype=np.float64)
            if pos.ndim == 0:
                return
            jnames = js_dict.get("joint_names")
            if isinstance(jnames, list) and all(jn in jnames for jn in self.joint_names):
                col_idx = [jnames.index(jn) for jn in self.joint_names]
                active_slice = np.take(pos, col_idx, axis=-1)
                transformed = _transform_active(active_slice)
                if transformed is not None:
                    pos = pos.copy()
                    for k, col in enumerate(col_idx):
                        pos[..., col] = transformed[..., k]
                    js_dict["position"] = pos.tolist()
            elif pos.shape[-1] == self.dof:
                transformed = _transform_active(pos)
                if transformed is not None:
                    js_dict["position"] = transformed.tolist()

        for js_key in ("js_solution", "solution_state", "interpolated_trajectory"):
            _transform_js_dict(out.get(js_key))

        if include_raw_arrays:
            for arr_key in ("solution", "optimized_seeds"):
                raw_val = out.get(arr_key)
                if raw_val is None:
                    continue
                arr = np.asarray(raw_val, dtype=np.float64)
                if arr.ndim == 0 or arr.shape[-1] != self.dof:
                    continue
                transformed = _transform_active(arr)
                if transformed is not None:
                    out[arr_key] = transformed.tolist()

    def lib_solve_ik(
        self,
        goal_poses_by_frame: dict[str, Any],
        scene_dict: dict[str, Any],
        seed_q: Any = None,
        current_q: Any = None,
        return_seeds: int = 1,
        run_optimizer: bool = True,
        max_batch_size: int | None = None,
        max_goalset: int | None = None,
        planner_ik: bool = False,
        num_seeds: int = 32,
        num_ik_seeds: int | None = None,
        num_trajopt_seeds: int | None = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        interpolation_dt: float = 0.025,
        optimizer_collision_activation_distance: float = 0.01,
        random_seed: int = 123,
        attached_spheres: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        goal = self._lib_goal(goal_poses_by_frame)
        num_goalset = self._goal_num_goalset(goal)
        if max_batch_size is not None and goal.batch_size > max_batch_size:
            raise ValueError(f"goal batch_size={goal.batch_size} exceeds max_batch_size={max_batch_size}")
        if max_goalset is not None and num_goalset > max_goalset:
            raise ValueError(f"goal num_goalset={num_goalset} exceeds max_goalset={max_goalset}")
        bucket_goalset = _bucket_capacity(max(num_goalset, int(max_goalset or 1)), _LIB_GOALSET_BUCKETS)
        pm = self._periodic_mask_or_none()
        lift_ref: np.ndarray | None = None
        eff_current_q = current_q
        eff_seed_q = seed_q
        if pm is not None:
            if current_q is not None:
                orig_cur, _, _, _ = self._lib_ordered_position_and_meta(current_q)
                cur_off = periodic_planning_offset(orig_cur, pm)
                eff_current_q = self._lib_replace_position(current_q, orig_cur - cur_off)
                lift_ref = orig_cur.reshape(-1, self.dof)
            if seed_q is not None:
                orig_seed = np.asarray(_array(seed_q), dtype=np.float64)
                if orig_seed.ndim == 0 or orig_seed.shape[-1] != self.dof:
                    raise ValueError(
                        f"expected {self.dof} active robot joints in seed_q ({self.joint_names}), "
                        f"got {orig_seed.shape[-1] if orig_seed.ndim else 0}"
                    )
                seed_off = periodic_planning_offset(orig_seed, pm)
                eff_seed_q = orig_seed - seed_off
                if lift_ref is None and orig_seed.size > 0:
                    if orig_seed.ndim == 1:
                        seed_3d = orig_seed.reshape(1, 1, self.dof)
                    elif orig_seed.ndim == 2:
                        if orig_seed.shape[0] == goal.batch_size:
                            seed_3d = orig_seed.reshape(goal.batch_size, 1, self.dof)
                        else:
                            seed_3d = orig_seed.reshape(1, orig_seed.shape[0], self.dof)
                    else:
                        seed_3d = orig_seed.reshape(orig_seed.shape[0], -1, self.dof)
                    off_3d = periodic_planning_offset(seed_3d, pm)
                    same_branch = np.all(off_3d == off_3d[:, :1, :], axis=1)
                    # Lift shared-branch joints toward seed mean; canonicalize mixed-branch joints into [-pi, pi] (ref=0.0).
                    lift_ref = np.where(same_branch, np.mean(seed_3d, axis=1), 0.0)
        current = self._lib_joints(eff_current_q, matrix=True) if eff_current_q is not None else None
        seed = self._lib_tensor(eff_seed_q) if eff_seed_q is not None else None
        if seed is not None and seed.shape[-1] != self.dof:
            raise ValueError(
                f"expected {self.dof} active robot joints in seed_q ({self.joint_names}), "
                f"got {seed.shape[-1]}"
            )
        if planner_ik and num_ik_seeds is not None:
            num_seeds = num_ik_seeds
        num_seeds = max(num_seeds, return_seeds, seed.shape[1] if seed is not None else 1)
        planner_ref = None
        if planner_ik:
            planner_ref = self._get_or_create_lib_planner_locked(
                scene_dict=scene_dict,
                num_ik_seeds=num_seeds,
                num_trajopt_seeds=num_trajopt_seeds,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                interpolation_dt=interpolation_dt,
                optimizer_collision_activation_distance=optimizer_collision_activation_distance,
                random_seed=random_seed,
            )
            if goal.batch_size == 1 and max_batch_size in (None, 1) and bucket_goalset == 1:
                solver = planner_ref.ik_solver
            else:
                req_batch = max(goal.batch_size, int(max_batch_size or goal.batch_size))
                target_batch = _bucket_capacity(min(_LIB_MAX_POSES, req_batch), _LIB_BATCH_BUCKETS)
                ik_cache = getattr(self, "_lib_ik_cache", None)
                if ik_cache is None:
                    ik_cache = OrderedDict()
                    self._lib_ik_cache = ik_cache
                checker_ref = getattr(planner_ref, "scene_collision_checker", None)
                cfg_key = (
                    "planner_ik",
                    id(checker_ref),
                    target_batch,
                    bucket_goalset,
                    num_seeds,
                    float(position_tolerance),
                    float(orientation_tolerance),
                    float(optimizer_collision_activation_distance),
                    int(random_seed),
                )
                if cfg_key in ik_cache:
                    solver = ik_cache[cfg_key]
                    ik_cache.move_to_end(cfg_key)
                else:
                    while len(ik_cache) >= 4:
                        _, old_ik = ik_cache.popitem(last=False)
                        if hasattr(old_ik, "destroy"):
                            try:
                                old_ik.destroy()
                            except Exception:
                                pass
                        old_ik = None
                    solver = self._create_lib_ik_locked(
                        InverseKinematics,
                        InverseKinematicsCfg,
                        target_batch,
                        max_goalset=bucket_goalset,
                        num_seeds=num_seeds,
                        position_tolerance=float(position_tolerance),
                        orientation_tolerance=float(orientation_tolerance),
                        optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
                        random_seed=int(random_seed),
                        scene_collision_checker=checker_ref,
                    )
                    ik_cache[cfg_key] = solver
        else:
            self._lib_update_world(scene_dict)
            is_default_ik_cfg = (
                bucket_goalset == 1
                and num_seeds == 32
                and position_tolerance == 0.005
                and orientation_tolerance == 0.05
                and optimizer_collision_activation_distance == 0.01
                and random_seed == 123
            )
            if is_default_ik_cfg:
                if goal.batch_size == 1:
                    if self._lib_ik_single is None:
                        self._lib_ik_single = self._create_lib_ik_locked(InverseKinematics, InverseKinematicsCfg, 1)
                    solver = self._lib_ik_single
                else:
                    eff_max_batch = max_batch_size if max_batch_size is not None else goal.batch_size
                    target_batch = min(_LIB_MAX_POSES, max(2, eff_max_batch))
                    cur_cap = self._lib_ik_batch.config.max_batch_size if self._lib_ik_batch is not None else 0
                    if target_batch > cur_cap or (max_batch_size is not None and target_batch != cur_cap):
                        if self._lib_ik_batch is not None:
                            self._lib_ik_batch.destroy()
                            self._lib_ik_batch = None
                        self._lib_ik_batch = self._create_lib_ik_locked(
                            InverseKinematics, InverseKinematicsCfg, target_batch
                        )
                    solver = self._lib_ik_batch
            else:
                req_batch = (
                    1
                    if goal.batch_size == 1 and max_batch_size in (None, 1)
                    else min(_LIB_MAX_POSES, max(goal.batch_size, int(max_batch_size or goal.batch_size)))
                )
                target_batch = _bucket_capacity(req_batch, _LIB_BATCH_BUCKETS)
                ik_cache = getattr(self, "_lib_ik_cache", None)
                if ik_cache is None:
                    ik_cache = OrderedDict()
                    self._lib_ik_cache = ik_cache
                cfg_key = (
                    "ik",
                    target_batch,
                    bucket_goalset,
                    int(num_seeds),
                    float(position_tolerance),
                    float(orientation_tolerance),
                    float(optimizer_collision_activation_distance),
                    int(random_seed),
                )
                if cfg_key in ik_cache:
                    solver = ik_cache[cfg_key]
                    ik_cache.move_to_end(cfg_key)
                else:
                    while len(ik_cache) >= 4:
                        _, old_ik = ik_cache.popitem(last=False)
                        if hasattr(old_ik, "destroy"):
                            try:
                                old_ik.destroy()
                            except Exception:
                                pass
                        old_ik = None
                    solver = self._create_lib_ik_locked(
                        InverseKinematics,
                        InverseKinematicsCfg,
                        target_batch,
                        max_goalset=bucket_goalset,
                        num_seeds=int(num_seeds),
                        position_tolerance=float(position_tolerance),
                        orientation_tolerance=float(orientation_tolerance),
                        optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
                        random_seed=int(random_seed),
                    )
                    ik_cache[cfg_key] = solver
        solver.reset_seed()
        with self._with_attached_spheres_locked(attached_spheres, planner=planner_ref, solver=solver):
            out = _lib_solver_result(solver.solve_pose(
                goal, current_state=current, seed_config=seed, return_seeds=return_seeds, run_optimizer=run_optimizer,
            ))
        if lift_ref is not None:
            self._lib_apply_periodic_output(out, lift_ref=lift_ref, include_raw_arrays=True)
        return out

    def lib_plan_motion(
        self,
        mode: str,
        current_q: Any,
        scene_dict: dict[str, Any],
        max_attempts: int = 20,
        goal_poses_by_frame: dict[str, Any] | None = None,
        goal_q: Any = None,
        max_goalset: int | None = None,
        num_ik_seeds: int | None = None,
        num_trajopt_seeds: int | None = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        interpolation_dt: float = 0.025,
        optimizer_collision_activation_distance: float = 0.01,
        random_seed: int = 123,
        attached_spheres: list[list[float]] | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        goal = self._lib_goal(goal_poses_by_frame) if goal_poses_by_frame is not None and mode != "cspace" else None
        num_goalset = self._goal_num_goalset(goal) if goal is not None else 1
        if max_goalset is not None and num_goalset > max_goalset:
            raise ValueError(f"goal num_goalset={num_goalset} exceeds max_goalset={max_goalset}")
        req_goalset = max(num_goalset, int(max_goalset or 1))
        planner = self._get_or_create_lib_planner_locked(
            scene_dict=scene_dict,
            max_goalset=req_goalset,
            num_ik_seeds=num_ik_seeds,
            num_trajopt_seeds=num_trajopt_seeds,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            interpolation_dt=interpolation_dt,
            optimizer_collision_activation_distance=optimizer_collision_activation_distance,
            random_seed=random_seed,
        )
        planner.reset_seed()
        pm = self._periodic_mask_or_none()
        plan_offset_2d: np.ndarray | None = None
        eff_current_q = current_q
        eff_goal_q = goal_q
        if pm is not None:
            orig_cur, _, _, _ = self._lib_ordered_position_and_meta(current_q)
            cur_off = periodic_planning_offset(orig_cur, pm)
            plan_offset_2d = cur_off.reshape(-1, self.dof)
            eff_current_q = self._lib_replace_position(current_q, orig_cur - cur_off)
            if mode == "cspace" and goal_q is not None:
                orig_goal, _, _, _ = self._lib_ordered_position_and_meta(goal_q)
                off_bcast = self._broadcast_batch_dof(plan_offset_2d, orig_goal.shape)
                if off_bcast is None:
                    raise ValueError(
                        f"goal_q batch shape {orig_goal.shape} is incompatible with current_q batch shape {orig_cur.shape}"
                    )
                shifted_goal = orig_goal - off_bcast
                if self._q_lo is not None and self._q_hi is not None:
                    lo = np.asarray(self._q_lo, dtype=np.float64)
                    hi = np.asarray(self._q_hi, dtype=np.float64)
                    oob = pm & ((shifted_goal < lo - 1e-4) | (shifted_goal > hi + 1e-4))
                    if bool(np.any(oob)):
                        bad_idx = sorted({int(i) for i in np.where(oob)[-1].tolist()})
                        bad_names = [self.joint_names[i] for i in bad_idx]
                        raise ValueError(
                            f"cspace goal_q displacement on periodic joint(s) {bad_names} exceeds "
                            "cuRobo's +/-2*pi planning window around the wrapped start; split into smaller segments."
                        )
                eff_goal_q = self._lib_replace_position(goal_q, shifted_goal)
        current = self._lib_joints(eff_current_q, matrix=True, clamp=True)
        cfg = planner.config
        saved_policy: dict[str, Any] = {}
        for key in ("always_run_trajopt", "run_trajopt_on_graph_seed", "enable_trajopt"):
            if key in options:
                val = options.pop(key)
                if val is not None:
                    saved_policy[key] = getattr(cfg, key)
                    setattr(cfg, key, bool(val))
        try:
            with self._with_attached_spheres_locked(attached_spheres, planner=planner):
                if mode == "cspace":
                    result = planner.plan_cspace(
                        self._lib_joints(eff_goal_q, matrix=True), current, max_attempts=max_attempts, **options,
                    )
                else:
                    plan = planner.plan_pose if mode == "pose" else planner.plan_pose_waypoints
                    result = plan(goal, current, max_attempts=max_attempts, **options)
        finally:
            for key, orig in saved_policy.items():
                setattr(cfg, key, orig)
        out = _lib_solver_result(result, TrajOptSolverResult)
        if not out or "success" not in out:
            out = {"success": [False], "_arrays": {"success": ["bool", [1]]}, "batch_size": 1}
        if plan_offset_2d is not None:
            self._lib_apply_periodic_output(out, add_offset=plan_offset_2d, include_raw_arrays=False)
        if not bool(np.asarray(out["success"]).any()) and not out.get("status"):
            out["status"] = self._diagnose_lib_plan_failure_locked(current, scene_dict=scene_dict, mode=mode)
        return out

    def _diagnose_lib_plan_failure_locked(
        self, current: Any, *, scene_dict: dict[str, Any], mode: str
    ) -> str:
        """Return a concise diagnostic status when upstream cuRobo planning fails or returns None."""
        checker = getattr(self, "_checker", None)
        if checker is not None:
            self._lib_update_world(scene_dict)
            q_pos = getattr(current, "position", current)
            valid = checker.validate(q_pos.reshape(-1, 1, self.dof))
            if valid is not None and not bool(_array(valid).all()):
                return (
                    "start_state_in_collision: current_state collides with scene or self "
                    "(relax/omit colliding obstacle or retreat before planning)"
                )
        return (
            f"no_solution: cuRobo {mode} planner returned no collision-free trajectory within max_attempts "
            "(check goal reachability/orientation/obstacles or test planner.ik_solver.solve_pose)"
        )

    def lib_check_collision(
        self, q_batch: Any, scene_dict: dict[str, Any], op: Literal["both", "validate", "distances"] = "both",
        attached_spheres: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        if op not in ("both", "validate", "distances"):
            raise ValueError("op must be one of 'both', 'validate', or 'distances'")
        self._lib_update_world(scene_dict)
        eff_q_batch = q_batch
        pm = self._periodic_mask_or_none()
        if pm is not None:
            orig_pos, _, _, _ = self._lib_ordered_position_and_meta(q_batch)
            eff_q_batch = self._lib_replace_position(q_batch, orig_pos - periodic_planning_offset(orig_pos, pm))
        q = self._lib_joints(eff_q_batch).position
        if q.ndim < 3:
            q = q.reshape(-1, 1, self.dof)
        with self._with_attached_spheres_locked(attached_spheres):
            if op == "validate":
                return {"valid": _lib_array(self._checker.validate(q))}
            if op == "distances":
                d_scene, d_self = self._checker.get_scene_self_collision_distance_from_joints(q)
                return {"scene_distance": _lib_array(d_scene), "self_distance": _lib_array(d_self)}
            valid = _lib_array(self._checker.validate(q))
            d_scene, d_self = self._checker.get_scene_self_collision_distance_from_joints(q)
            return {"valid": valid, "scene_distance": _lib_array(d_scene), "self_distance": _lib_array(d_self)}

    def _update_world(self, obstacles_base: list[dict[str, Any]] | None) -> None:
        self._last_lib_scene_key = None
        scene = self._build_scene(obstacles_base)
        self._planner.update_world(scene)
        if hasattr(self._planner, "reset_seed"):
            self._planner.reset_seed()
        if getattr(self, "_checker", None) is not None:
            self._checker.update_world(scene)

    def compute_fk(
        self,
        q: list[float] | np.ndarray,
        *,
        arm: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del arm
        q_arr = np.asarray(q, dtype=np.float32).reshape(-1)[: self.dof]
        with _CUDA_PLANNER_LOCK, self._lock:
            t_q = self._torch.tensor([q_arr.tolist()], device="cuda", dtype=self._torch.float32)
            js = self._JointState.from_position(t_q, joint_names=self.joint_names)
            st = self._kin.compute_kinematics(js)
            tp = st.tool_poses[self.tool_frame]
            return _fk_pose_arrays(tp, "position", "quaternion")

    def check_self_collision(
        self,
        q: list[float] | np.ndarray,
        *,
        arm: str | None = None,
    ) -> tuple[bool, float]:
        del arm
        q_arr = np.asarray(q, dtype=np.float32).reshape(-1)[: self.dof]
        with _CUDA_PLANNER_LOCK, self._lock:
            t_q = self._torch.tensor([[q_arr.tolist()]], device="cuda", dtype=self._torch.float32)
            _, d_self = self._checker.get_scene_self_collision_distance_from_joints(t_q)
            self_cost = float(d_self.detach().cpu().max().item())
            return self_cost <= 1e-6, self_cost

    def _check_trajectory_self_collision(self, traj: np.ndarray) -> tuple[bool, bool, int, float]:
        def _eval(dense: np.ndarray) -> np.ndarray:
            if "check_self_collision" not in self.__dict__ and getattr(self, "_checker", None) is not None and getattr(self, "_torch", None) is not None:
                with _CUDA_PLANNER_LOCK, self._lock:
                    t_q = self._torch.tensor([dense.tolist()], device="cuda", dtype=self._torch.float32)
                    _, d_self = self._checker.get_scene_self_collision_distance_from_joints(t_q)
                    raw = np.asarray(d_self.detach().cpu().numpy(), dtype=np.float64)
                    if raw.size >= len(dense) and raw.size % len(dense) == 0:
                        return np.max(raw.reshape(len(dense), -1), axis=1)
            return np.array([float(self.check_self_collision(pt)[1]) for pt in dense], dtype=np.float64)

        return _eval_trajectory_self_collision(traj, self.dof, _eval)

    def check_scene_collision(
        self,
        q_seq: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, float]:
        arr = np.asarray(q_seq, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = arr[:, : self.dof]
        with _CUDA_PLANNER_LOCK, self._lock:
            self._update_world(obstacles_base)
            t_q = self._torch.tensor(arr[None, :, :].tolist(), device="cuda", dtype=self._torch.float32)
            d_scene, d_self = self._checker.get_scene_self_collision_distance_from_joints(t_q)
            max_pen = float(max(d_scene.detach().cpu().max().item(), d_self.detach().cpu().max().item()))
            return max_pen <= 1e-6, max_pen

    def _solve_ik_once_locked(
        self,
        *,
        target_pos_base: np.ndarray,
        target_quat_wxyz_base: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None,
        seed_q: np.ndarray | None,
        t0: float,
    ) -> dict[str, Any]:
        orig_seed = (
            None if seed_q is None else np.asarray(seed_q, dtype=np.float64).reshape(-1)[: self.dof]
        )
        local_seed = None if orig_seed is None else self._wrap_periodic_q(orig_seed)[0]
        self._last_colliding_links = {}
        start_coll = self._colliding_obstacle_names(local_seed, obstacles_base)
        start_links = self._pop_colliding_links(start_coll)
        goal_coll: list[str] = []
        goal_links: dict[str, list[str]] = {}
        self._update_world(obstacles_base)
        goal, p_list, q_list = self._goal_tool_pose(target_pos_base, target_quat_wxyz_base)
        res = self._solve_pose_ik_locked(goal, local_seed)
        ok = bool(res is not None and res.success.any())
        q_sol = None
        fk_pos_err = None
        fk_ori_err = None
        self_ok: bool | None = None
        err_msg: str | None = None
        if ok:
            q_t = res.js_solution.position.reshape(-1, res.js_solution.position.shape[-1])[0, : self.dof]
            q_arr = q_t.detach().cpu().numpy().astype(np.float64)
            if not np.all(np.isfinite(q_arr)):
                return self._non_finite_failure("solve_ik", t0)
            q_sol, fk_pos_err, fk_ori_err, self_ok = self._ik_solution_metrics(
                q_arr, p_list, q_list, reference_q=orig_seed,
            )
        else:
            detail = _native_plan_failure_detail(
                res,
                explain_feasibility=True,
                ik_dof=self.dof,
                reference_q=orig_seed,
                periodic_mask=self._periodic_mask_or_none(),
            )
            q_free = self._solve_unconstrained_ik_q_locked((target_pos_base, target_quat_wxyz_base), local_seed)
            if q_free is not None:
                self._last_colliding_links = {}
                goal_coll = self._colliding_obstacle_names(q_free, obstacles_base)
                goal_links = self._pop_colliding_links(goal_coll)
            err_msg = _format_curobo_failure_error(
                op="solve_ik",
                start_coll=[],
                goal_coll=goal_coll,
                fallback=f"cuRobo IK found no solution meeting pose tolerances and modeled constraints{detail}.",
                obstacles_base=obstacles_base,
                diagnostic_goal=True,
                goal_links=goal_links,
                tool_frame=self.tool_frame,
                has_gripper=getattr(self, "_embodiment_id", "") not in ("franka_panda_wiper", "franka_panda_stick"),
            )
        return {
            "success": ok,
            "q_solution": q_sol,
            "fk_pos_err_m": round(fk_pos_err, 6) if fk_pos_err is not None and math.isfinite(fk_pos_err) else None,
            "fk_ori_err_rad": round(fk_ori_err, 6) if fk_ori_err is not None and math.isfinite(fk_ori_err) else None,
            "self_collision_free": self_ok,
            "start_colliding_obstacles": start_coll,
            "goal_colliding_obstacles": goal_coll,
            **({"start_colliding_links": start_links} if start_links else {}),
            **({"goal_colliding_links": goal_links} if goal_links else {}),
            "solver_backend": getattr(self, "backend_name", "curobo_v0.9"),
            "solve_time_s": round(time.monotonic() - t0, 4),
            "tool_frame": self.tool_frame,
            "error": err_msg,
        }

    def _plan_motion_once_locked(
        self,
        *,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        start_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None,
        max_waypoints: int,
        max_attempts: int,
        t0: float,
        attached_spheres: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        with self._with_attached_spheres_locked(attached_spheres):
            return self._plan_motion_once_with_world_locked(
                target_poses_base=target_poses_base,
                start_q=start_q,
                obstacles_base=obstacles_base,
                max_waypoints=max_waypoints,
                max_attempts=max_attempts,
                t0=t0,
            )

    def _plan_motion_once_with_world_locked(
        self,
        *,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        start_q: np.ndarray,
        obstacles_base: list[dict[str, Any]] | None,
        max_waypoints: int,
        max_attempts: int,
        t0: float,
    ) -> dict[str, Any]:
        orig_start_q = np.asarray(start_q, dtype=np.float64).reshape(-1)
        local_start_q, periodic_offset = self._wrap_periodic_q(orig_start_q)
        s_arr = self._clamp_q(local_start_q)
        self._last_colliding_links = {}
        start_coll, allow_retreat, plan_obs = self._colliding_obstacle_details(
            s_arr, obstacles_base, for_start=True
        )
        start_links = self._pop_colliding_links(start_coll)
        if start_coll and not allow_retreat:
            result = _plan_result(
                getattr(self, "backend_name", "curobo_v0.9"), self.tool_frame, t0,
                contacts=(start_coll, None), contact_links=(start_links, None),
            )
            result["error"] = _format_curobo_failure_error(
                op="plan_motion",
                start_coll=start_coll,
                goal_coll=[],
                fallback="Start configuration is in collision with obstacles.",
                obstacles_base=obstacles_base,
                start_links=start_links,
                tool_frame=self.tool_frame,
                has_gripper=getattr(self, "_embodiment_id", "") not in ("franka_panda_wiper", "franka_panda_stick"),
            )
            return result

        self._update_world(obstacles_base)
        start_js = self._JointState.from_position(
            self._torch.tensor([s_arr.tolist()], device="cuda", dtype=self._torch.float32),
            joint_names=self.joint_names,
        )
        # Precheck in the original scene. A miss leaves feasibility open for the bounded motion planner.
        precheck_miss = ""
        precheck_miss_idx: int | None = None
        ik_solver = getattr(self._planner, "ik_solver", None)
        if ik_solver is not None and target_poses_base:
            cur_ik_js = (
                start_js.clone()
                if hasattr(start_js, "clone")
                else self._JointState.from_position(
                    self._torch.tensor([s_arr.tolist()], device="cuda", dtype=self._torch.float32),
                    joint_names=self.joint_names,
                )
            )
            t_seed = self._torch.tensor([s_arr.tolist()], device="cuda", dtype=self._torch.float32)
            seed_cfg = t_seed.unsqueeze(1)
            for idx_seg, (p_b, q_b) in enumerate(target_poses_base):
                goal, _, _ = self._goal_tool_pose(p_b, q_b)
                ik_res = ik_solver.solve_pose(goal, current_state=cur_ik_js, seed_config=seed_cfg)
                if ik_res is None or not bool(ik_res.success.any()):
                    precheck_miss_idx = idx_seg
                    precheck_miss = f"cuRobo goal IK precheck did not converge for target {idx_seg} (0-indexed: target_poses[{idx_seg}]). "
                    break
                js_sol = getattr(ik_res, "js_solution", None)
                pos_sol = getattr(js_sol, "position", None) if js_sol is not None else None
                if pos_sol is not None:
                    try:
                        q_seg_arr = (
                            pos_sol.reshape(-1, pos_sol.shape[-1])[0, : self.dof]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                        if np.all(np.isfinite(q_seg_arr)):
                            t_seg = self._torch.tensor([q_seg_arr.tolist()], device="cuda", dtype=self._torch.float32)
                            cur_ik_js = self._JointState.from_position(t_seg, joint_names=self.joint_names)
                            seed_cfg = t_seg.unsqueeze(1)
                    except Exception:
                        pass
        if allow_retreat and plan_obs is not None:
            self._update_world(plan_obs)
        # Recreate start_js fresh from s_arr so upstream GoalManager buffer reuse in ik_solver cannot alias start_js.
        cur_js = self._JointState.from_position(
            self._torch.tensor([s_arr.tolist()], device="cuda", dtype=self._torch.float32),
            joint_names=self.joint_names,
        )
        single_target = len(target_poses_base) == 1
        backend_name = getattr(self, "backend_name", "curobo_v0.9")
        retreat_contacts = start_coll if allow_retreat else []
        retreat_links = start_links if allow_retreat else {}
        all_wps: list[np.ndarray] = []
        segment_endpoints: list[int] = []
        cur_q_seed = s_arr
        for idx_seg, (p_b, q_b) in enumerate(target_poses_base):
            goal, _, _ = self._goal_tool_pose(p_b, q_b)
            res = self._planner.plan_pose(goal, cur_js, max_attempts=max(1, int(max_attempts)))
            if res is None or not bool(res.success.any()):
                detail = _native_plan_failure_detail(res)
                self._last_colliding_links = {}
                goal_coll = self._diagnose_plan_goal_collision_locked(
                    (p_b, q_b), cur_q_seed, obstacles_base, idx_seg
                )
                goal_links = self._pop_colliding_links(goal_coll)
                fallback = (
                    f"cuRobo MotionPlanner.plan_pose found no trajectory meeting its planning constraints{detail}"
                    if single_target
                    else f"multi-waypoint segment {idx_seg} planning failed{detail}"
                )
                seg_precheck = (
                    precheck_miss
                    if idx_seg == precheck_miss_idx
                    else ""
                )
                result = _plan_result(
                    backend_name, self.tool_frame, t0, contacts=(retreat_contacts, goal_coll),
                    contact_links=(retreat_links, goal_links),
                )
                result["error"] = seg_precheck + _format_curobo_failure_error(
                    op="plan_motion", start_coll=[], goal_coll=goal_coll, fallback=fallback,
                    obstacles_base=obstacles_base, goal_target_idx=None if single_target else idx_seg,
                    diagnostic_goal=True, goal_links=goal_links, tool_frame=self.tool_frame,
                    has_gripper=getattr(self, "_embodiment_id", "") not in ("franka_panda_wiper", "franka_panda_stick"),
                )
                return result
            pos = res.get_interpolated_plan().position
            q_seg = pos.reshape(-1, pos.shape[-1])[:, : self.dof].detach().cpu().numpy()
            if single_target:
                # The single-target finalizer checks drift after quantization.
                traj = q_seg
                break
            if not np.all(np.isfinite(q_seg)) or len(q_seg) == 0:
                return self._non_finite_failure("plan_motion", t0)
            ref_q = local_start_q if idx_seg == 0 and local_start_q.size == self.dof else cur_q_seed
            seg_drift = float(np.max(np.abs(q_seg[0] - ref_q)))
            if seg_drift > 0.05:
                return _start_drift_planner_failure(
                    backend_name=backend_name, tool_frame=self.tool_frame,
                    solve_time_s=round(time.monotonic() - t0, 4), drift_rad=seg_drift,
                    seg_idx=idx_seg, start_coll=retreat_contacts,
                )
            cur_q_seed = _append_plan_segment(all_wps, segment_endpoints, q_seg)
            cur_js = self._JointState.from_position(
                self._torch.tensor([cur_q_seed.tolist()], device="cuda", dtype=self._torch.float32),
                joint_names=self.joint_names,
            )
            if idx_seg == 0 and allow_retreat:
                self._update_world(obstacles_base)
        else:
            traj = np.vstack(all_wps) if all_wps else np.zeros((0, self.dof))
        return self._finalize_plan_motion_traj_locked(
            traj=traj,
            target_poses_base=target_poses_base,
            obstacles_base=obstacles_base,
            allow_retreat=allow_retreat,
            start_coll=start_coll,
            start_links=start_links,
            max_waypoints=max_waypoints,
            t0=t0,
            start_q=orig_start_q,
            periodic_offset=periodic_offset,
            segment_endpoints=None if single_target else segment_endpoints,
            precheck_miss=precheck_miss,
        )

    def _finalize_plan_motion_traj_locked(
        self,
        *,
        traj: np.ndarray,
        target_poses_base: list[tuple[np.ndarray, np.ndarray]],
        obstacles_base: list[dict[str, Any]] | None,
        allow_retreat: bool,
        start_coll: list[str],
        max_waypoints: int,
        t0: float,
        start_links: dict[str, list[str]] | None = None,
        start_q: np.ndarray | None = None,
        periodic_offset: np.ndarray | None = None,
        segment_endpoints: list[int] | None = None,
        precheck_miss: str = "",
    ) -> dict[str, Any]:
        backend_name = getattr(self, "backend_name", "curobo_v0.9")
        verify_pose = segment_endpoints is not None or bool(precheck_miss)
        if len(traj) == 0 or not np.all(np.isfinite(traj)):
            return self._non_finite_failure("plan_motion", t0)
        if segment_endpoints is None:
            traj = _subsample_trajectory(traj, max_waypoints)
            segment_endpoints = [len(traj) - 1]
        else:
            min_waypoints = 1 + len(target_poses_base)
            if max_waypoints < min_waypoints:
                return _waypoint_budget_planner_failure(
                    min_waypoints, backend_name=backend_name, tool_frame=self.tool_frame, t0=t0,
                    start_coll=start_coll if allow_retreat else (),
                )
            traj, segment_endpoints = _subsample_segmented_trajectory(traj, segment_endpoints, max_waypoints)
        if len(traj) == 0 or not np.all(np.isfinite(traj)):
            return self._non_finite_failure("plan_motion", t0)
        q_lo = getattr(self, "_q_lo", None)
        q_hi = getattr(self, "_q_hi", None)
        if periodic_offset is not None:
            eff_lo = None if q_lo is None else (np.asarray(q_lo, dtype=np.float64) + periodic_offset)
            eff_hi = None if q_hi is None else (np.asarray(q_hi, dtype=np.float64) + periodic_offset)
            traj_out = _quantize_plan_traj_4dp(traj + periodic_offset, eff_lo, eff_hi)
            traj_check = traj_out - periodic_offset
        else:
            traj_out = _quantize_plan_traj_4dp(traj, q_lo, q_hi)
            traj_check = traj_out
        if start_q is not None:
            s_ref = np.asarray(start_q, dtype=np.float64).reshape(-1)
            if s_ref.size == traj_out.shape[1]:
                traj_drift = float(np.max(np.abs(traj_out[0] - s_ref)))
                if traj_drift > 0.05:
                    return _start_drift_planner_failure(
                        backend_name=backend_name,
                        tool_frame=self.tool_frame,
                        solve_time_s=round(time.monotonic() - t0, 4),
                        drift_rad=traj_drift,
                        start_coll=start_coll if allow_retreat else [],
                    )
        check_act_dist_m = 0.005 if allow_retreat else 0.0
        path_bad = self._validate_retreat_trajectory_against_original_obstacles(
            traj_check,
            obstacles_base,
            activation_dist_m=check_act_dist_m,
            allow_near_surface_tip_retreat=allow_retreat,
        )
        self._last_colliding_links = {}
        end_bad = sorted(set(
            self._colliding_obstacle_names(traj_check[-1], obstacles_base, activation_dist_m=check_act_dist_m)
        ))
        end_links = self._pop_colliding_links(end_bad)
        eff_start_links = (start_links or {}) if allow_retreat else {}
        if end_bad or path_bad:
            eff_start_coll = start_coll if allow_retreat else []
            if end_bad:
                error = _format_curobo_failure_error(
                    op="plan_motion",
                    start_coll=eff_start_coll,
                    goal_coll=end_bad,
                    fallback="Trajectory endpoint collided with obstacles.",
                    obstacles_base=obstacles_base,
                    start_links=eff_start_links,
                    goal_links=end_links,
                    tool_frame=self.tool_frame,
                    has_gripper=getattr(self, "_embodiment_id", "") not in ("franka_panda_wiper", "franka_panda_stick"),
                )
            else:
                error = (
                    f"cuRobo swept-path collision across {len(traj_out)} waypoints with obstacles {path_bad}. "
                    "Increase max_waypoints or add an intermediate detour waypoint."
                )
            return _plan_result(
                backend_name, self.tool_frame, t0, contacts=(eff_start_coll, end_bad),
                contact_links=(eff_start_links, end_links),
                error=precheck_miss + error,
            )
        cfg = getattr(getattr(getattr(self, "_planner", None), "trajopt_solver", None), "config", None)
        # Match MotionPlannerCfg defaults when the solver does not expose its config.
        pos_tol = getattr(cfg, "position_tolerance", 0.005)
        ori_tol = getattr(cfg, "orientation_tolerance", 0.05)
        fk_pos_err, fk_ori_err, error = _plan_target_pose_errors(
            traj_check, segment_endpoints, target_poses_base, self.compute_fk,
            verify_pose=verify_pose, pos_tol=pos_tol, ori_tol=ori_tol,
        )
        self_ok, error = self._resolve_traj_self_collision(traj_check, error)
        return _plan_result(
            backend_name, self.tool_frame, t0, traj=traj_out if error is None else None,
            fk_pos_err=fk_pos_err, fk_ori_err=fk_ori_err, self_ok=self_ok,
            contacts=(start_coll if allow_retreat else [], []),
            contact_links=(eff_start_links, None),
            error=error,
        )

    def destroy(self) -> None:
        with _CUDA_PLANNER_LOCK, self._lock:
            self._destroy_lib_ik_locked()
            self._last_lib_scene_key = None
            for variant in self._finger_variants.values():
                try:
                    variant.destroy()
                except Exception as exc:
                    _record_curobo_error("v09_destroy_error", "Failed to destroy finger variant backend", exc)
            self._finger_variants.clear()
            for tmp_p in self._variant_tmp_files:
                tmp_p.unlink(missing_ok=True)
            self._variant_tmp_files.clear()
            if hasattr(self, "_planner") and self._planner is not None:
                try:
                    self._planner.destroy()
                except Exception as exc:
                    _record_curobo_error("v09_destroy_error", "Failed to destroy cuRobo v0.9 planner", exc)
                self._planner = None
            if hasattr(self, "_checker"):
                self._checker = None
            if hasattr(self, "_kin"):
                self._kin = None
            if hasattr(self, "_torch") and self._torch is not None:
                try:
                    if self._torch.cuda.is_available():
                        self._torch.cuda.empty_cache()
                except Exception as exc:
                    _record_curobo_error("v09_destroy_error", "CUDA empty_cache failed during v0.9 destroy", exc)


def _is_protected_support_obstacle(name: str) -> bool:
    return name == "table_collision" or name.startswith("support_")


def _format_curobo_failure_error(
    *,
    op: str,
    start_coll: list[str],
    goal_coll: list[str],
    fallback: str,
    obstacles_base: Sequence[Mapping[str, Any]] | None = None,
    goal_target_idx: int | None = None,
    diagnostic_goal: bool = False,
    start_links: Mapping[str, Sequence[str]] | None = None,
    goal_links: Mapping[str, Sequence[str]] | None = None,
    tool_frame: str | None = None,
    has_gripper: bool = True,
) -> str:
    static_names = {
        str(o.get("name") or "")
        for o in (obstacles_base or ())
        if isinstance(o, Mapping) and o.get("is_static_support")
    }
    seed_kw = "seed_q" if op == "solve_ik" else "start_q"

    def _coll_part(
        label: str,
        names: list[str],
        *,
        is_start: bool,
        links_map: Mapping[str, Sequence[str]] | None = None,
    ) -> str:
        prot = [n for n in names if str(n) in static_names or _is_protected_support_obstacle(str(n))]
        exempt = [n for n in names if str(n) not in static_names and not _is_protected_support_obstacle(str(n))]
        hints: list[str] = []
        if links_map:
            link_bits = [
                f"{n}:[{', '.join(str(ln) for ln in links_map[n])}]"
                for n in dict.fromkeys(names)
                if n in links_map and links_map[n]
            ]
            if link_bits:
                hints.append(f"colliding links: {', '.join(link_bits)}")
        if prot:
            action = (
                f"adjust {seed_kw}/orientation or move clear of the support"
                if is_start
                else "raise target z, adjust orientation, or move clear of the support"
            )
            hints.append(f"static support {prot} cannot be ignored via ignore_obstacles ({action})")
        sib = [n for n in exempt if str(n).startswith("sibling_")]
        obj = [n for n in exempt if not str(n).startswith("sibling_")]
        if sib:
            _distal_obs = ("_gripper", "_tcp", "_hand", "_finger")
            _distal_link = ("gripper", "finger", "hand", "tcp", "link6", "link7", "ee", "attached")
            sib_all_distal = all(any(str(s).lower().endswith(sfx) for sfx in _distal_obs) for s in sib)
            sib_links = [
                str(ln).lower()
                for s in sib
                for ln in (links_map.get(s) if links_map else ())
            ]
            links_all_distal = (not sib_links) or all(any(tok in ln for tok in _distal_link) for ln in sib_links)
            if sib_all_distal and links_all_distal:
                hints.append(f"move clear of {sib} (other arm), or for close bimanual handoff pass in ignore_obstacles")
            else:
                hints.append(f"move clear of {sib} (other arm)")
        if obj:
            no_gripper = (not has_gripper) or str(tool_frame or "") in ("wiper_tip", "stick_tip")
            if is_start:
                hints.append(
                    f"move clear of {obj} first"
                    if no_gripper
                    else f"move clear of {obj} first, or if intentionally holding {obj}, omit from obstacles_world or pass in ignore_obstacles"
                )
            else:
                hints.append(
                    f"adjust target pose clear of {obj}"
                    if no_gripper
                    else f"adjust target pose clear of {obj}, or if intentionally grasping {obj}, pass in ignore_obstacles"
                )
        return f"{label} {names} ({'; '.join(hints)})" if hints else f"{label} {names}"

    parts: list[str] = []
    if start_coll:
        parts.append(_coll_part("start configuration collides with obstacles", start_coll, is_start=True, links_map=start_links))
    if goal_coll:
        goal_label = "goal IK candidate" if diagnostic_goal else "goal pose"
        if goal_target_idx is not None:
            goal_label += f" for target {goal_target_idx} (0-indexed: target_poses[{goal_target_idx}])"
        parts.append(_coll_part(f"{goal_label} collides with obstacles", goal_coll, is_start=False, links_map=goal_links))
    if parts:
        if diagnostic_goal and not start_coll:
            return f"{fallback.rstrip('.')} (diagnostic {'; '.join(parts)})."
        return f"cuRobo {op} blocked: " + "; ".join(parts)
    return fallback
