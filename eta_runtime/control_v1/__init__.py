"""Closed-loop agentic robot control SDK and runtime package.

Everyday workspace Python façade (``import robot_sdk as sdk``):
- ``read_latest_state()``: atomic latest state, active controller, and safety snapshot.
- ``read_segment(segment)``: immutable NumPy trace archive for an executed segment.
- ``gripper_world_bounds(state_or_pos, ...)``: exact CAD world-frame gripper bounds.
- ``unproject_capture(capture_id, camera, coords=None, *, normalized=True)``: RGB-D unprojection.
- ``world_to_base(world_xyz, base_to_world)``: world-to-base coordinate transform.

Advanced controller primitives live in ``robot_sdk.control_math`` (pure NumPy)
and ``robot_sdk._robotwin_control``. Read-only host runtime reference source
lives under ``robot_sdk/_runtime/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .control_math import (
    base_to_world_points,
    camera_ray,
    gripper_world_bounds,
    intersect_plane,
    matrix_to_pose,
    pose_to_matrix,
    project_points,
    quat_from_axes,
    quat_mul_wxyz,
    quat_wxyz_from_xyzw,
    quat_wxyz_to_rot,
    quat_wxyz_to_rpy_xyz,
    quat_wxyz_to_xyzw,
    rot_to_quat_wxyz,
    rpy_xyz_to_quat_wxyz,
    self_occlusion_mask,
    signed_plane_rotation_rad,
    transform_points,
    transform_pose,
    transform_vectors,
    triangulate_rays,
    unproject_capture,
    unproject_pixels,
    world_to_base,
    wrench_base_to_world,
)
from .vision import (
    Frame,
    Region,
    fit_circle_2d,
    load_all,
    load_capture,
    project_check,
    triangulate,
)

# Preserve package imports such as robot_sdk.schemas after staging moves the source.
_runtime_dir = Path(__file__).with_name("_runtime")
if _runtime_dir.is_dir():
    __path__.append(str(_runtime_dir))

SCHEMA_VERSION = "eta.control.v1"
_DUAL_MOTION_FIELDS = (
    "left_pose",
    "right_pose",
    "left_q_target",
    "right_q_target",
    "left_q_waypoints",
    "right_q_waypoints",
)


def read_latest_state(state_path: str | Path = "obs/state.json") -> dict[str, Any]:
    """Read the latest atomically published state, controller, and safety snapshot."""
    with Path(state_path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_segment(
    segment: int, *, metadata_path: str | Path = "obs/episode_metadata.json",
) -> dict[str, np.ndarray]:
    """Load the immutable trace for a positive segment index, relative to the episode desk.

    The scalar Unicode array ``summary_json`` holds segment-level diagnostics
    (execution outcome, tracking residuals, capability-gated force
    stats, and cumulative episode safety counters).
    """
    if segment <= 0:
        raise FileNotFoundError(f"no trace for segment {segment} (segments are 1-indexed, starting at 1)")
    metadata_path = Path(metadata_path)
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    trace_dir = metadata.get("trace_dir")
    if not trace_dir:
        raise FileNotFoundError(f"trace_dir missing in {metadata_path}")
    path = metadata_path.parent.parent / trace_dir / f"trace_{segment:04d}.npz"
    with np.load(path, allow_pickle=False) as trace:
        return {name: trace[name] for name in trace.files}


__all__ = [
    "SCHEMA_VERSION",
    "Frame",
    "Region",
    "base_to_world_points",
    "camera_ray",
    "fit_circle_2d",
    "gripper_world_bounds",
    "intersect_plane",
    "load_all",
    "load_capture",
    "matrix_to_pose",
    "pose_to_matrix",
    "project_check",
    "project_points",
    "quat_from_axes",
    "quat_mul_wxyz",
    "quat_wxyz_from_xyzw",
    "quat_wxyz_to_rot",
    "quat_wxyz_to_rpy_xyz",
    "quat_wxyz_to_xyzw",
    "read_latest_state",
    "read_segment",
    "rot_to_quat_wxyz",
    "rpy_xyz_to_quat_wxyz",
    "self_occlusion_mask",
    "signed_plane_rotation_rad",
    "transform_points",
    "transform_pose",
    "transform_vectors",
    "triangulate",
    "triangulate_rays",
    "unproject_capture",
    "unproject_pixels",
    "world_to_base",
    "wrench_base_to_world",
]
